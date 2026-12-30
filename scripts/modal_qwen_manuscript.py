"""Detached, budget-bounded Qwen3 base continued-pretraining campaign."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path, PurePosixPath
import modal

REMOTE=PurePosixPath("/opt/orbit-qwen-manuscript")
CONTAINER=Path(str(REMOTE))
LOCAL=Path(__file__).resolve().parent.parent
BUNDLE=CONTAINER if os.name!="nt" and (CONTAINER/"scripts/qwen_manuscript_plan.py").is_file() else LOCAL
FILES=("scripts/modal_qwen_manuscript.py","scripts/qwen_manuscript_plan.py","scripts/qwen_orbit_adapter.py",
       "scripts/orbit_scale_plan.py","scripts/orbit_scale_train.py","scripts/migrate_qwen_budget.py",
       "tests/test_qwen_budget_plan.py","tests/test_qwen_adapter.py",
       "scripts/qwen_budget_plan.py","scripts/qwen_muont.py","scripts/render_manuscript.py",
       "tests/test_manuscript_plan.py","tests/test_muont_adapter.py","tests/test_manuscript_render.py",
       "configs/manuscript_architecture_protocol.json")
sys.path.insert(0,str(BUNDLE/"scripts"))
import qwen_manuscript_plan as plan
import orbit_scale_train as upstream

VOLUME_NAME="orbit-all-qwen-manuscript-v2"
MOUNT="/qwen"
volume=modal.Volume.from_name(VOLUME_NAME,create_if_missing=True)
locks=modal.Dict.from_name("orbit-all-qwen-manuscript-v2-locks",create_if_missing=True)
app=modal.App("orbit-all-qwen-manuscript-v2")
image=(modal.Image.debian_slim(python_version="3.11").apt_install("git")
       .run_commands("python -m pip install 'torch==2.11.0+cu130' --index-url https://download.pytorch.org/whl/cu130")
       .pip_install("numpy==2.2.6","scipy==1.15.3","datasets==4.0.0","transformers==4.56.2",
                    "huggingface_hub==0.34.4","pytest==8.4.2","safetensors==0.6.2","matplotlib==3.10.3")
       .run_commands(f"python -m pip install --no-deps git+https://github.com/mohamad-amin/Toner.git@{plan.TONER_SHA}"))
for path in FILES:
    image=image.add_local_file(str(BUNDLE/path),(REMOTE/path).as_posix(),copy=True)

CACHE={}


def root_for(run_id):
    plan.need(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,62}",run_id),"invalid run ID")
    return Path(MOUNT)/"campaigns"/run_id


def source_meta():
    files={p:plan.sha_file(BUNDLE/p) for p in FILES}
    sha=None; dirty=None
    try:
        sha=subprocess.check_output(["git","-C",str(LOCAL),"rev-parse","HEAD"],text=True,stderr=subprocess.DEVNULL).strip()
        dirty=bool(subprocess.check_output(["git","-C",str(LOCAL),"status","--porcelain"],text=True).strip())
    except (OSError,subprocess.CalledProcessError):
        pass
    return {"files":files,"digest":plan.digest(files),"local_git_sha":sha,"local_git_dirty":dirty,
            "source_sha":plan.SOURCE_SHA,"core_sha":plan.CORE_SHA}


def check_source(meta):
    files={p:plan.sha_file(BUNDLE/p) for p in FILES}
    plan.need(files==meta["files"] and plan.digest(files)==meta["digest"],"source bundle mismatch")
    upstream.checkout()


def runtime(gpu):
    import torch
    packages=[list(x) for x in sorted({(d.metadata.get("Name","unknown").lower(),d.version)
                                    for d in importlib.metadata.distributions()})]
    r={"python":sys.version,"platform":platform.platform(),"packages":packages,"torch":str(torch.__version__),
       "cuda":torch.version.cuda,"cudnn":torch.backends.cudnn.version(),"gpu":None,"driver":None}
    plan.need(r["torch"]=="2.11.0+cu130","torch differs")
    import json as _json
    dist=importlib.metadata.distribution("toner-optim")
    direct=_json.loads(dist.read_text("direct_url.json") or "{}")
    plan.need(dist.version==plan.TONER_VERSION and direct.get("vcs_info",{}).get("commit_id")==plan.TONER_SHA,
              "Toner version/commit mismatch")
    r["toner"]={"version":dist.version,"commit":plan.TONER_SHA}
    if gpu:
        plan.need(torch.cuda.is_available(),"CUDA unavailable")
        pr=torch.cuda.get_device_properties(0)
        r["gpu"]={"name":pr.name,"memory_bytes":pr.total_memory,
                  "capability":list(torch.cuda.get_device_capability()),"sms":pr.multi_processor_count}
        plan.need("A100" in pr.name and pr.total_memory>=70*1024**3
                  and torch.cuda.get_device_capability()==(8,0) and torch.cuda.is_bf16_supported(),
                  f"unexpected GPU: {r['gpu']}")
        try:
            r["driver"]=subprocess.check_output(["nvidia-smi","--query-gpu=driver_version",
                                                 "--format=csv,noheader"],text=True).strip()
        except (OSError,subprocess.CalledProcessError):
            r["driver"]="unavailable"
    r["cohort_digest"]=plan.digest({k:r[k] for k in ("python","packages","torch","cuda","cudnn","gpu","driver","toner")})
    return r


def persist(root,path,data):
    plan.write(root/path,data)
    volume.commit()


def status(root,state,**kw):
    persist(root,"progress.json",{"state":state,"utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),**kw})
    print(json.dumps({"state":state,**kw},sort_keys=True),flush=True)


def assets_verify(root,manifest):
    plan.need(manifest["model"]==plan.MODEL and manifest["revision"]==plan.REVISION
              and manifest["dataset"]==plan.DATASET and manifest["dataset_revision"]==plan.DATA_REVISION,
              "wrong pinned assets")
    plan.need(manifest["token_counts"]==plan.DATA_TOKENS,"wrong corpus token counts")
    for path,sha in manifest["files"].items():
        plan.need(plan.sha_file(root/path)==sha,f"asset checksum mismatch: {path}")


def prepare_assets(root):
    import numpy as np
    from datasets import load_dataset
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer
    asset=root/"assets"; manifest_path=asset/"manifest.json"
    if manifest_path.exists():
        manifest=plan.read(manifest_path); assets_verify(asset,manifest); return manifest
    asset.mkdir(parents=True,exist_ok=True)
    modeldir=asset/"model"
    snapshot_download(repo_id=plan.MODEL,revision=plan.REVISION,local_dir=str(modeldir),
                      allow_patterns=["*.json","*.safetensors","*.txt","*.model"])
    tok=AutoTokenizer.from_pretrained(modeldir,local_files_only=True,trust_remote_code=False)
    cfg=plan.read(modeldir/"config.json")
    expected={"model_type":"qwen3","hidden_size":2048,"num_hidden_layers":28,"num_attention_heads":16,
              "num_key_value_heads":8,"head_dim":128,"intermediate_size":6144,"vocab_size":151936,
              "tie_word_embeddings":True}
    plan.need(all(cfg.get(k)==v for k,v in expected.items()),"unexpected Qwen architecture")
    plan.need(len(tok)<=cfg["vocab_size"],"tokenizer exceeds padded model vocabulary")
    data=asset/"data"; data.mkdir(exist_ok=True)
    streams={k:(data/f"{k}.bin.part").open("wb") for k in plan.DATA_TOKENS}
    counts={k:0 for k in streams}
    docs=0
    try:
        ds=load_dataset(plan.DATASET,"sample-10BT",split="train",streaming=True,revision=plan.DATA_REVISION)
        batch=[]
        def consume(items):
            nonlocal docs
            if not items: return
            enc=tok([x[1] for x in items],add_special_tokens=False,return_attention_mask=False)["input_ids"]
            for (split,_),ids in zip(items,enc):
                if counts[split]>=plan.DATA_TOKENS[split]: continue
                ids=list(ids)+([tok.eos_token_id] if tok.eos_token_id is not None else [])
                arr=np.asarray(ids[:plan.DATA_TOKENS[split]-counts[split]],dtype="<i4")
                if arr.size:
                    plan.need(int(arr.min())>=0 and int(arr.max())<cfg["vocab_size"],"out-of-range token")
                    streams[split].write(arr.tobytes());counts[split]+=len(arr);docs+=1
        for row in ds:
            txt=row.get("text")
            if not isinstance(txt,str) or not txt.strip():continue
            n=int.from_bytes(hashlib.sha256(txt.encode("utf-8",errors="ignore")).digest()[:8],"big")%10000
            split="val" if n<400 else "test" if n<800 else "train"
            if counts[split]<plan.DATA_TOKENS[split]: batch.append((split,txt))
            if len(batch)>=128:
                consume(batch);batch=[]
                if docs%2048<128: print("tokens",counts,flush=True)
                if counts==plan.DATA_TOKENS:break
        consume(batch)
    finally:
        for f in streams.values(): f.close()
    plan.need(counts==plan.DATA_TOKENS,"dataset ended early")
    for k in counts: (data/f"{k}.bin.part").replace(data/f"{k}.bin")
    files={str(f.relative_to(asset)):plan.sha_file(f) for folder in (modeldir,data)
           for f in folder.iterdir() if f.is_file()}
    plan.need("model/model.safetensors" in files,"missing pinned checkpoint")
    manifest={"model":plan.MODEL,"revision":plan.REVISION,"dataset":plan.DATASET,
              "dataset_revision":plan.DATA_REVISION,"tokenizer_length":len(tok),"token_counts":counts,
              "documents":docs,"files":files,"architecture":expected}
    plan.write(manifest_path,manifest)
    volume.commit()
    return manifest


def local_assets(root,manifest):
    key=plan.digest(manifest)
    if key not in CACHE:
        dst=Path(tempfile.mkdtemp(prefix="qwen-assets-"))
        for path in manifest["files"]:
            target=dst/path;target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(root/"assets"/path,target)
        assets_verify(dst,manifest)
        CACHE[key]=dst
    return CACHE[key]


def train(root,t,manifest,attempt,base):
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM
    from qwen_orbit_adapter import QwenOrbitModel,build_optimizer
    from orbit_all.experiment import seed_everything
    seed_everything(t["seed"])
    torch.backends.cuda.matmul.allow_tf32=False
    torch.cuda.empty_cache()
    local=local_assets(root,manifest)
    native=AutoModelForCausalLM.from_pretrained(local/"model",local_files_only=True,
                 trust_remote_code=False,torch_dtype=torch.float32,attn_implementation="sdpa")
    native.config.use_cache=False
    model=QwenOrbitModel(native)
    params=sum(p.numel() for p in model.parameters())
    plan.need(params==plan.PARAMETERS,f"wrong parameter count {params}")
    ih=hashlib.sha256()
    for name,p in model.named_parameters():
        ih.update(name.encode()+b"\0"+str(tuple(p.shape)).encode()+b"\0")
        ih.update(memoryview(p.detach().contiguous().numpy()).cast("B"))
    init_hash=ih.hexdigest()
    device=torch.device("cuda")
    model=model.to(device)
    is_muont=t["method"]=="muont"
    if is_muont:
        from qwen_muont import QwenMuonT
        opt=QwenMuonT(model,t["hp"])
    else: opt=build_optimizer(model,t["method"],t["hp"],plan.SHARED)
    base_lrs=[g["lr"] for g in opt.param_groups]
    synthetic=t["phase"]=="smoke"
    split="synthetic" if synthetic else "val" if t["phase"]=="tune" else "test"
    tr=None if synthetic else np.memmap(local/"data/train.bin",dtype="<i4",mode="r")
    ev=None if synthetic else np.memmap(local/f"data/{split}.bin",dtype="<i4",mode="r")
    tr_gen=torch.Generator().manual_seed(t["seed"]*10003+17)
    train_hash=hashlib.sha256()
    evaluation_seed=t["seed"]*20011+29
    def batch(arr,gen,h):
        if arr is None:
            v=torch.randint(0,manifest["tokenizer_length"],(1,plan.CONTEXT),generator=gen)
            h.update(v.numpy().astype("<i8").tobytes())
        else:
            start=int(torch.randint(0,len(arr)-plan.CONTEXT-1,(1,),generator=gen).item())
            h.update(start.to_bytes(8,"little"))
            v=torch.from_numpy(np.array(arr[start:start+plan.CONTEXT],dtype=np.int64))[None,:]
        return v.to(device)
    spectra={}
    @torch.no_grad()
    def evaluate(geometry_stage=None):
        model.eval(); gen=torch.Generator().manual_seed(evaluation_seed); h=hashlib.sha256(); vals=[]
        handles=[]; captured={}
        if geometry_stage and not synthetic:
            # Same held-out first batch, token positions, and three layers for every method.
            # CPU eigenspectrum of the 128-row dual Gram; positive eigenvalues agree
            # with the sampled uncentered input Gram, not the full training EMA.
            layers=model.native.model.layers
            def capture(layer,args):
                if layer in captured:return
                x=args[0].detach().reshape(-1,args[0].shape[-1]).float()
                idx=torch.linspace(0,x.shape[0]-1,128,device=x.device).long()
                x=x[idx].cpu().double()
                gram=x@x.T
                eig=torch.linalg.eigvalsh(gram).clamp_min(0).flip(0)
                mass=eig.sum()
                plan.need(bool(torch.isfinite(eig).all()) and float(mass)>0,"invalid common input spectrum")
                normalized=eig/mass
                captured[layer]={"sample_rows":128,"input_width":x.shape[-1],"trace":float(mass/128),
                    "effective_rank":float(torch.exp(-(normalized*normalized.clamp_min(1e-30).log()).sum())),
                    "eigenvalue_fractions":normalized.tolist()}
            for i in (0,len(layers)//2,len(layers)-1):
                handles.append(layers[i].self_attn.q_proj.register_forward_pre_hook(lambda mod,args,i=i:capture(str(i),args)))
        try:
            for _ in range(1 if synthetic else plan.VALIDATION_TOKENS//plan.CONTEXT):
                b=batch(ev,gen,h)
                with torch.autocast("cuda",dtype=torch.bfloat16): loss=model(b,b).loss
                v=float(loss.detach().float().cpu())
                if not math.isfinite(v):return None,h.hexdigest()
                vals.append(v)
            if geometry_stage and not synthetic:
                plan.need(len(captured)==3,"common geometry hooks inactive")
                spectra[geometry_stage]=captured
            return statistics.mean(vals),h.hexdigest()
        finally:
            for handle in handles:handle.remove()
            model.train()
    torch.cuda.reset_peak_memory_stats(device)
    begin=time.monotonic(); optimizer_s=0.; update_s=0.; recent=[]; curve=[]; steps=0
    initial,eval_hash=evaluate("initial")
    loss=initial; divergence=None if initial is not None else "nonfinite initialization"
    opt.zero_grad(set_to_none=True)
    for i in range(t["steps"]):
        if divergence:break
        update_start=time.monotonic()
        for g,lr in zip(opt.param_groups,base_lrs):g["lr"]=lr*min(1,(i+1)/4)
        running=0.
        for _ in range(plan.ACCUM):
            b=batch(tr,tr_gen,train_hash)
            if is_muont:opt.begin_microbatch()
            try:
                with torch.autocast("cuda",dtype=torch.bfloat16): l=model(b,b).loss/plan.ACCUM
            finally:
                if is_muont:opt.end_microbatch()
            l.backward();running+=float(l.detach().float().cpu())
        norms=[torch.linalg.vector_norm(p.grad.detach()) for p in model.parameters() if p.grad is not None]
        norm=float(torch.linalg.vector_norm(torch.stack(norms)).cpu())
        if not math.isfinite(running) or not math.isfinite(norm):
            divergence="nonfinite train loss or gradient";break
        s=time.monotonic()
        if is_muont: opt.step(plan.ACCUM)
        else: opt.step()
        opt.zero_grad(set_to_none=True);torch.cuda.synchronize()
        optimizer_s+=time.monotonic()-s;update_s+=time.monotonic()-update_start
        steps=i+1;recent=(recent+[running])[-20:]
        if steps==t["steps"] or steps%10==0:
            loss,eval_hash=evaluate("final" if steps==t["steps"] else None)
            if loss is None:divergence="nonfinite evaluation"
        if steps%10==0 or steps==t["steps"] or divergence:
            curve.append({"step":steps,"train_loss":statistics.mean(recent),"grad_norm":norm,
                          "eval_loss":loss if steps%10==0 or steps==t["steps"] else None,
                          "lr":opt.param_groups[0]["lr"],"seconds":time.monotonic()-begin,
                          "peak_vram_gib":torch.cuda.max_memory_allocated()/(1024**3)})
            plan.write(attempt,{**base,"status":"running","updates":steps,"curve":curve,
                                 "initial_weights_sha256":init_hash,"initial_loss":initial,
                                 "training_seconds":update_s,"optimizer_seconds":optimizer_s,"activation_spectra":spectra})
            volume.commit()
            print(t["id"],curve[-1],flush=True)
    if not divergence and t["method"] in ("orbit_qk","orbit_all"):
        # Fail closed if hooks silently stop collecting intended function statistics.
        plan.need(all(int(x.q_seen.item())>0 and int(x.k_seen.item())>0 for x in model.attn_stats),
                  "Q/K hooks did not observe every layer")
        if t["method"]=="orbit_all":
            plan.need(all(int(x.v_seen.item())>0 and int(x.context_seen.item())>0 for x in model.attn_stats)
                      and all(int(x.stats_seen.item())>0 for x in model.mlp_stats)
                      and int(model.token_stats_seen.item())>0,"ORBIT-all family hooks inactive")
    diag=getattr(opt,"diagnostics",lambda:{})()
    if is_muont:opt.close()
    return {"status":"diverged" if divergence else "finished","divergence_reason":divergence,
            "parameters":params,"updates":steps,"tokens":steps*plan.TOKENS_PER_UPDATE,
            "loss_target_tokens":steps*plan.ACCUM*(plan.CONTEXT-1),"evaluation_split":split,
            "initial_loss":initial,"final_loss":None if divergence else loss,"curve":curve,
            "initial_weights_sha256":init_hash,"train_index_sha256":train_hash.hexdigest(),
            "eval_index_sha256":eval_hash,"training_seconds":update_s,"optimizer_seconds":optimizer_s,
            "peak_vram_gib":torch.cuda.max_memory_allocated()/(1024**3),
            "activation_spectra":spectra,
            "diagnostics":{k:float(v) if math.isfinite(float(v)) else None for k,v in diag.items()}}


@app.function(image=image,gpu=plan.GPU,cpu=4,memory=24576,timeout=1200,
              max_containers=2,retries=0,scaledown_window=2,volumes={MOUNT:volume})
def trial(run_id,t,meta,campaign,attempt_id):
    start=time.monotonic();volume.reload();root=root_for(run_id);check_source(meta)
    manifest=plan.read(root/"assets/manifest.json")
    plan.need(plan.digest(manifest)==campaign["assets_digest"],"asset manifest mismatch")
    rt=runtime(True)
    # First smoke establishes the GPU/software cohort and is the only cohort-bootstrap worker.
    if campaign["cohort_digest"] is not None:
        plan.need(rt["cohort_digest"]==campaign["cohort_digest"],"mixed runtime cohort")
    else:
        plan.need(t==plan.tasks(campaign["profile"],"smoke")[0],"unexpected cohort bootstrap")
    base={"task":t,"task_id":t["id"],"campaign_digest":campaign["digest"],
          "source_sha":plan.SOURCE_SHA,"core_sha":plan.CORE_SHA,"bundle_digest":meta["digest"],
          "git_sha":meta["local_git_sha"],"assets_digest":campaign["assets_digest"],"runtime":rt,"attempt_id":attempt_id}
    dest=root/"runs"/t["phase"]/f"{t['id']}.json"
    attempt=root/"attempts"/t["phase"]/f"{t['id']}__{attempt_id}.json"
    try:
        if dest.exists():
            row=plan.read(dest)
        else:
            plan.write(attempt,{**base,"status":"starting","updates":0});volume.commit()
            row={**base,**train(root,t,manifest,attempt,base),"worker_seconds":time.monotonic()-start}
            verified={**campaign,"cohort_digest":rt["cohort_digest"]}
            plan.validate_row(row,t,verified)
            plan.write(dest,row);plan.write(attempt,row);volume.commit()
        return {"id":t["id"],"worker_seconds":time.monotonic()-start,"cohort_digest":rt["cohort_digest"]}
    except Exception as exc:
        persist(root,f"failures/{t['id']}__{attempt_id}.json",{"task":t,"runtime":rt,"error":str(exc)})
        raise


def inventory(root,ts,campaign):
    rows={}
    for t in ts:
        f=root/"runs"/t["phase"]/f"{t['id']}.json"
        if f.exists():
            r=plan.read(f);plan.validate_row(r,t,campaign);rows[t["id"]]=r
    return rows


@app.function(image=image,cpu=2,memory=12288,timeout=21600,retries=0,max_containers=1,
              volumes={MOUNT:volume})
def orchestrate(run_id,prior,profile,meta,archive):
    root=root_for(run_id);plan.need(profile==plan.select_profile(prior),"profile/budget mismatch")
    owner=uuid.uuid4().hex;plan.need(locks.put(run_id,owner,skip_if_exists=True),"campaign locked; no duplicate launch")
    try:
        volume.reload();root.mkdir(parents=True,exist_ok=True);check_source(meta)
        req={"already_spent_usd":prior,"profile":profile,"protocol":plan.protocol(profile),
             "bundle":meta,"archive":archive}
        if (root/"request.json").exists():
            print("Existing run preserved; use status/render instead.",flush=True)
            return {"status":"existing-run-preserved"}
        else:persist(root,"request.json",req)
        ledger=plan.read(root/"budget_ledger.json") if (root/"budget_ledger.json").exists() else {}
        status(root,"cpu-preflight",profile=profile,prior_usd=prior)
        for pattern in ("test_qwen*.py","test_muont_adapter.py","test_manuscript*.py"):
            subprocess.run([sys.executable,"-m","unittest","discover","-s",str(BUNDLE/"tests"),"-p",pattern,"-v"],check=True)
        persist(root,"cpu_runtime.json",runtime(False))
        status(root,"preparing pinned Qwen checkpoint and fresh corpus")
        manifest=prepare_assets(root)
        vals={"profile":profile,"protocol_digest":plan.digest(plan.protocol(profile)),"bundle_digest":meta["digest"],
              "assets_digest":plan.digest(manifest),"run_id":run_id}
        camp={**vals,"digest":plan.digest(vals),"cohort_digest":None}
        if (root/"campaign.json").exists():
            existing=plan.read(root/"campaign.json")
            plan.need(all(existing[k]==v for k,v in vals.items()) and existing["digest"]==camp["digest"],"campaign mismatch")
            camp=existing
        else:persist(root,"campaign.json",camp)
        excluded={}
        def execute(phase,ts):
            if not ts:return {}
            limit=plan.PROFILES[profile]["timeouts"][phase]
            worker=trial.with_options(timeout=limit,max_containers=2,volumes={MOUNT:volume})
            failures={}
            while True:
                volume.reload()
                # Recover bootstrap row if interruption occurred between worker commit and coordinator commit.
                if camp["cohort_digest"] is None:
                    f=root/"runs"/"smoke"/f"{ts[0]['id']}.json"
                    if f.exists():
                        first=plan.read(f);camp["cohort_digest"]=first["runtime"]["cohort_digest"];persist(root,"campaign.json",camp)
                rows=inventory(root,ts,camp)
                pending=[t for t in ts if t["id"] not in rows and t["method"] not in excluded]
                status(root,phase,completed=len(rows),total=len(ts),
                       worker_accounted_usd=float(plan.dollars(plan.reserved_seconds(ledger))),
                       estimated_combined_usd=float(plan.Decimal(str(prior))+plan.NON_WORKER_RESERVE+
                                                    plan.dollars(plan.reserved_seconds(ledger))))
                if not pending:return rows
                n=plan.batch_count(prior,ledger,limit,len(pending),1 if camp["cohort_digest"] is None else 2)
                plan.need(n>0,"budget-paused: cannot reserve another worker without exceeding ceiling")
                batch=pending[:n];bid=uuid.uuid4().hex
                ledger[bid]={"tasks":[t["id"] for t in batch],"reserved_seconds":n*limit,"time":time.time()}
                persist(root,"budget_ledger.json",ledger)
                charged=0.;returned=0;errors=[]
                try:
                    for t,out in zip(batch,worker.starmap([(run_id,t,meta,camp,bid) for t in batch],return_exceptions=True,order_outputs=True)):
                        returned+=1
                        if isinstance(out,BaseException):
                            charged+=limit;errors.append(str(out));failures[t["id"]]=failures.get(t["id"],0)+1
                            if t["method"]=="muont":
                                excluded["muont"]={"phase":phase,"task":t["id"],"error":str(out),"reason":"runtime/resource failure; not a loss measurement"}
                                persist(root,"excluded_methods.json",excluded)
                        else:
                            plan.need(out["id"]==t["id"],"worker identity mismatch")
                            charged+=limit  # retain full reservation; do not recycle unverified billing savings
                            if camp["cohort_digest"] is None:
                                camp["cohort_digest"]=out["cohort_digest"];persist(root,"campaign.json",camp)
                    plan.need(returned==len(batch),"partial map results")
                except Exception as exc:
                    charged=n*limit;errors.append(str(exc))
                ledger[bid].update(charged_seconds=charged,errors=errors)
                persist(root,"budget_ledger.json",ledger)
                plan.need(returned==len(batch),"infrastructure map failed")
                plan.need(not any(v>=2 for v in failures.values()),"repeated infrastructure failures; preserved")
        smoke=execute("smoke",plan.tasks(profile,"smoke"))
        if any(r["task"]["method"]=="muont" and r["status"]!="finished" for r in smoke.values()):
            excluded["muont"]={"phase":"smoke","reason":"nonfinite smoke; no scientific trials for MuonT"}
            persist(root,"excluded_methods.json",excluded)
        plan.need(all(r["status"]=="finished" or r["task"]["method"]=="muont" for r in smoke.values()),"smoke failed; no scientific trials")
        eligible=[m for m in plan.METHODS if m not in excluded]
        tune=execute("tune",plan.tasks(profile,"tune",eligible=eligible))
        if profile!="pilot" and "muont" not in excluded and not any(r["task"]["method"]=="muont" and r["status"]=="finished" for r in tune.values()):
            excluded["muont"]={"phase":"tune","reason":"no finite MuonT recipe"}
            persist(root,"excluded_methods.json",excluded)
        eligible=[m for m in plan.METHODS if m not in excluded]
        frozen=plan.freeze(profile,{k:r for k,r in tune.items() if r["task"]["method"] in eligible},eligible=eligible)
        if (root/"frozen_recipes.json").exists():plan.need(plan.read(root/"frozen_recipes.json")==frozen,"changed frozen recipes")
        else:persist(root,"frozen_recipes.json",frozen)
        confirm=execute("confirm",plan.tasks(profile,"confirm",frozen,eligible=eligible))
        summary={"profile":profile,"prior_usd":prior,"worker_accounted_usd":float(plan.dollars(plan.reserved_seconds(ledger))),
                 "non_worker_reserve_usd":float(plan.NON_WORKER_RESERVE),"campaign":camp,
                 "frozen":frozen,"tuning":list(tune.values()),"confirmation":list(confirm.values()),
                 "excluded_methods":excluded,"paired":plan.paired(list(confirm.values())),"qualification":plan.protocol(profile)["claim"]}
        persist(root,"final_summary.json",summary);status(root,"rendering-manuscript")
        from render_manuscript import render
        render(root,root/"manuscript_figures",version="v2")
        volume.commit();status(root,"complete")
        return {"status":"complete","paired":summary["paired"]}
    except Exception as exc:
        status(root,"blocked",error=str(exc))
        if (root/"campaign.json").exists():
            try:
                from render_manuscript import render
                render(root,root/"manuscript_figures",version="v2");volume.commit()
            except Exception as render_exc: print("Partial render unavailable:",render_exc,flush=True)
        raise
    finally:
        if locks.get(run_id)==owner:locks.pop(run_id,None)


@app.function(image=image,cpu=1,memory=1024,timeout=300,volumes={MOUNT:volume})
def inspect(run_id):
    volume.reload();root=root_for(run_id)
    return {"progress":plan.read(root/"progress.json") if (root/"progress.json").exists() else None,
            "terminal_counts":{k:len(list((root/"runs"/k).glob("*.json"))) for k in ("smoke","tune","confirm")},
            "coordinator_lock_present":locks.get(run_id) is not None,
            "final_summary":plan.read(root/"final_summary.json") if (root/"final_summary.json").exists() else None}


@app.local_entrypoint()
def main(run_id:str="qwen3-1b7-manuscript-v2", already_spent_usd:float=-1, archive_manifest:str="",
         workspace_budget_confirmed:bool=False, prior_campaign_stopped_confirmed:bool=False, action:str="run"):
    if action=="status":
        print(json.dumps(inspect.remote(run_id),indent=2));return
    plan.need(action=="run" and workspace_budget_confirmed and prior_campaign_stopped_confirmed,
              "confirm $40 gross workspace budget AND all previous campaigns stopped")
    plan.need(archive_manifest and Path(archive_manifest).is_file(),"verified old-campaign archive manifest required")
    archive=plan.read(archive_manifest)
    plan.need(archive["old_app_stopped"] and archive["old_volume_preserved"] and archive["archive_verified"],
              "old campaign archive is not verified")
    plan.need(float(archive["already_spent_usd"])<=already_spent_usd,"current gross spend is below last archived amount")
    profile=plan.select_profile(already_spent_usd)
    meta=source_meta()
    print(json.dumps({"profile":profile,"planned_first_attempt_worker_usd":float(plan.dollars(plan.first_attempt_seconds(profile))),
                      "prior_usd":already_spent_usd,"source":meta},indent=2))
    print(json.dumps(orchestrate.remote(run_id,already_spent_usd,profile,meta,
                                        {"manifest_sha256":plan.sha_file(archive_manifest),"old_app_id":archive["old_app_id"],
                                         "archive_path":archive["archive_path"]}),indent=2))
