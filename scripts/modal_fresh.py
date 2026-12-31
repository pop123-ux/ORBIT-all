"""One fresh campaign, one GPU invocation. No recovery, checkpoint or old volume."""
import sys, time, subprocess, hashlib, json, os, uuid, math
from pathlib import Path
import modal

ROOT=Path(__file__).resolve().parents[1]
REMOTE=Path("/opt/study")
if os.name!="nt" and (REMOTE/"scripts/fresh_study.py").exists():ROOT=REMOTE
sys.path[:0]=[str(ROOT/"scripts"),str(ROOT/"src")]
FILES=["scripts/"+n+".py" for n in ("modal_fresh","fresh_study","fresh_report","qwen_muont","qwen_manuscript_plan")]
FILES+=["src/orbit_all/"+n+".py" for n in ("__init__","optimizer","geometry","model","v2")]
TONER="90a2a6775c89aee0ccd71b8cc446788fab6853ac"
DATA="87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"
TOKENIZER="607a30d783dfa663caf39e06633721c8d4cfcd7e"
app=modal.App("orbit-fresh-v3")
volume=modal.Volume.from_name("orbit-fresh-v3",create_if_missing=True)
locks=modal.Dict.from_name("orbit-fresh-v3-once",create_if_missing=True)
image=(modal.Image.debian_slim(python_version="3.11").apt_install("git")
 .run_commands("pip install torch==2.11.0+cu130 --index-url https://download.pytorch.org/whl/cu130",
               "pip install --no-deps git+https://github.com/mohamad-amin/Toner.git@"+TONER)
 .pip_install("datasets==4.0.0","transformers==4.56.2","numpy==2.2.6","matplotlib==3.10.3"))
for f in FILES:image=image.add_local_file(str(ROOT/f),"/opt/study/"+f,copy=True)


def hashes():
    return {f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in FILES}


def write(root,name,obj):
    tmp=root/(name+".tmp")
    tmp.write_text(json.dumps(obj,allow_nan=False,indent=2))
    tmp.replace(root/name)
    volume.commit()


def metadata():
    import importlib.metadata as md, torch
    return dict(python=sys.version,packages=sorted((d.metadata["Name"],d.version) for d in md.distributions()),
                cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),toner=TONER)


def prepare(root):
    import numpy as np
    from datasets import load_dataset
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained("openai-community/gpt2",revision=TOKENIZER)
    ds=load_dataset("HuggingFaceFW/fineweb-edu","sample-10BT",revision=DATA,split="train",streaming=True)
    sizes=dict(train=2000000,val=100000,test=100000)
    buf={k:[] for k in sizes}
    for doc in ds:
        x=doc["text"]
        b=int.from_bytes(hashlib.sha256(x.encode()).digest()[:8],"big")%10000
        k="val" if b<400 else "test" if b<800 else "train"
        if len(buf[k])<sizes[k]:
            buf[k].extend(tok.encode(x,add_special_tokens=False,verbose=False)+[tok.eos_token_id])
        if all(len(buf[k])>=sizes[k] for k in sizes):break
    result={}
    for k,n in sizes.items():
        if len(buf[k])<n:raise RuntimeError("insufficient data")
        raw=np.array(buf[k][:n],dtype="<i4").tobytes()
        (root/(k+".bin")).write_bytes(raw)
        result[k]=hashlib.sha256(raw).hexdigest()
    write(root,"corpus.json",dict(dataset=DATA,tokenizer=TOKENIZER,sizes=sizes,hashes=result))
    return result


@app.function(image=image,gpu="A100-80GB",cpu=(4,4),memory=(24576,24576),
              timeout=10800,retries=0,max_containers=1,scaledown_window=2,volumes={"/results":volume})
def worker(run,expected,files):
    start=time.monotonic()
    if not locks.put(run+"-gpu",True,skip_if_exists=True):raise RuntimeError("duplicate invocation")
    import numpy as np, torch
    from fresh_study import study
    volume.reload()
    root=Path("/results")/run
    if files!=hashes():raise RuntimeError("source mismatch")
    torch.backends.cuda.matmul.allow_tf32=False
    name=torch.cuda.get_device_name()
    if "A100" not in name or not torch.cuda.is_bf16_supported():raise RuntimeError(name)
    write(root,"hardware.json",dict(**metadata(),gpu=name,driver=subprocess.check_output(
        ["nvidia-smi","--query-gpu=driver_version","--format=csv,noheader"],text=True).strip()))
    data={}
    for k,h in expected.items():
        raw=(root/(k+".bin")).read_bytes()
        if hashlib.sha256(raw).hexdigest()!=h:raise RuntimeError("data mismatch")
        data[k]=torch.from_numpy(np.frombuffer(raw,dtype="<i4").copy())
    def save(rows):
        write(root,"rows.json",rows)
    try:
        study(data,save,start+10200)
        return "complete"
    except TimeoutError:return "partial-time-limit"


@app.function(image=image,cpu=2,memory=12288,timeout=16200,retries=0,max_containers=1,volumes={"/results":volume})
def coordinate(run,meta):
    if not locks.put("active",run,skip_if_exists=True):raise RuntimeError("another campaign locked")
    root=Path("/results")/run
    try:
        volume.reload()
        root.mkdir(exist_ok=False)
        if hashes()!=meta["files"]:raise RuntimeError("source mismatch")
        write(root,"manifest.json",dict(**meta,cpu=metadata(),run=run))
        from fresh_study import preflight
        preflight()
        expected=prepare(root)
        state=worker.remote(run,expected,meta["files"])
        return state
    except Exception as e:
        state="blocked: "+str(e)
        raise
    finally:
        try:
            volume.reload()
            if root.exists():
                write(root,"status.json",dict(state=locals().get("state","interrupted")))
                if (root/"rows.json").exists():
                    from fresh_report import report
                    report(root)
                    volume.commit()
        finally:
            if locks.get("active")==run:locks.pop("active",None)


@app.local_entrypoint()
def main(prior:float=-1.,launch:bool=False,cap_confirmed:bool=False):
    if not math.isfinite(prior) or not 0<=prior<=23:
        raise ValueError("Provide verified cumulative ORBIT usage in USD, max 23 for this profile")
    # 3h at $4/h + $5 nonworker reserve. No automatic retries or resumption.
    print("Estimated combined reservation USD",prior+17,flush=True)
    if not launch:return
    if not cap_confirmed:raise ValueError("Confirm provider usage limit covering remaining ORBIT allowance")
    git=["git","-C",str(ROOT)]
    sha=subprocess.check_output(git+["rev-parse","HEAD"],text=True).strip()
    if subprocess.check_output(git+["status","--porcelain","--",*FILES]):raise ValueError("modified experiment files")
    run="fresh-"+uuid.uuid4().hex[:12]
    print("RUN ID",run,flush=True)
    print(coordinate.remote(run,dict(git=sha,files=hashes(),prior_usd=prior,reservation_usd=17)))
