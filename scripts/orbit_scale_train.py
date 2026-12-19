"""New BF16 H100 training harness. Upstream optimizer and model source stays pinned."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import os
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from orbit_scale_plan import SOURCE_SHA, CORE_SHA, digest, file_sha, need, read, write, estimated_params

REMOTE = "https://github.com/pop123-ux/ORBIT-all.git"
BRANCH = "production-optimizer-benchmarks-v1"
TORCH_VERSION = "2.11.0+cu130"
CHECKOUT = None
DATA_CACHE = {}


def checkout():
    global CHECKOUT
    if CHECKOUT is None:
        need(shutil.which("git"), "git is missing from Modal image")
        parent = Path(tempfile.mkdtemp(prefix="orbit-scale-source-"))
        repo = parent/"source"
        subprocess.run(["git","clone","--no-checkout","--branch",BRANCH,REMOTE,str(repo)],check=True)
        subprocess.run(["git","-C",str(repo),"checkout","--detach",SOURCE_SHA],check=True)
        CHECKOUT = repo
    sha = subprocess.check_output(["git","-C",str(CHECKOUT),"rev-parse","HEAD"],text=True).strip()
    need(sha == SOURCE_SHA, "wrong upstream revision")
    subprocess.run(["git","-C",str(CHECKOUT),"diff","--quiet","HEAD","--"],check=True)
    subprocess.run(["git","-C",str(CHECKOUT),"diff","--quiet",CORE_SHA,"HEAD","--",
                    "src/orbit_all/geometry.py","src/orbit_all/model.py",
                    "src/orbit_all/optimizer.py","src/orbit_all/experiment.py",
                    "configs/protocol.json"],check=True)
    src = str(CHECKOUT/"src")
    sys.path.insert(0,src)
    os.environ["PYTHONPATH"] = os.pathsep.join(x for x in (src,os.environ.get("PYTHONPATH","")) if x)
    os.chdir(CHECKOUT)
    return CHECKOUT


def runtime(gpu=False):
    import torch
    packages = [list(x) for x in sorted({(d.metadata.get("Name","unknown").lower(), d.version)
                       for d in importlib.metadata.distributions()})]
    need(torch.__version__ == TORCH_VERSION, f"torch differs: {torch.__version__}")
    values = {"python":sys.version,"platform":platform.platform(),"packages":packages,
              "torch":str(torch.__version__),"cuda_build":torch.version.cuda,
              "cudnn":torch.backends.cudnn.version(),"gpu":None,"gpu_driver":None}
    if gpu:
        need(torch.cuda.is_available(),"CUDA unavailable")
        prop=torch.cuda.get_device_properties(0)
        values["gpu"]={"name":prop.name,"total_memory_bytes":prop.total_memory,
                       "capability":list(torch.cuda.get_device_capability()),
                       "multiprocessors":prop.multi_processor_count}
        need("H100" in prop.name and prop.total_memory >= 70*(1024**3)
             and torch.cuda.get_device_capability()==(9,0), f"unexpected H100 device: {values['gpu']}")
        need(torch.cuda.is_bf16_supported(),"BF16 unsupported")
        try:
            values["gpu_driver"]=subprocess.check_output(
                ["nvidia-smi","--query-gpu=driver_version","--format=csv,noheader"],
                text=True).strip()
        except (OSError,subprocess.CalledProcessError):
            values["gpu_driver"]="unavailable"
    # Package names + versions exclude driver (host-specific and explicitly logged).
    stable={k:values[k] for k in ("python","packages","torch","cuda_build","cudnn","gpu")}
    values["cohort_digest"]=digest(stable)
    return values


def prepare_corpus(root, p, log=print):
    """Prepare a fresh deterministic corpus at immutable dataset/tokenizer revisions."""
    import numpy as np
    from datasets import load_dataset
    from transformers import AutoTokenizer

    spec=p["dataset"]
    root=Path(root)
    data=root/"data"
    data.mkdir(parents=True,exist_ok=True)
    manifest_path=data/"manifest.json"
    if manifest_path.exists():
        manifest=read(manifest_path)
        verify_corpus(data,manifest,p)
        return manifest
    # Manifest is the atomic completion marker; partial temporary files never qualify for training.
    tok=AutoTokenizer.from_pretrained(spec["tokenizer"],revision=spec["tokenizer_revision"],
                                      use_fast=True,trust_remote_code=False)
    need(len(tok)==p["models"]["dense"]["vocab_size"],"tokenizer vocabulary mismatch")
    stream=load_dataset(spec["dataset"],spec["subset"],split="train",streaming=True,
                        revision=spec["revision"])
    count={k:0 for k in ("train","val","test")}
    targets={k:spec[f"{k}_tokens"] for k in count}
    h={k:hashlib.sha256() for k in count}
    docs=0
    start=time.monotonic()
    tempfiles={k:data/f"{k}.bin.part" for k in count}
    with tempfiles["train"].open("wb") as tr, tempfiles["val"].open("wb") as va, tempfiles["test"].open("wb") as te:
        streams={"train":tr,"val":va,"test":te}
        batch=[]
        def consume(items):
            nonlocal docs
            if not items:
                return
            enc=tok([x[1] for x in items],add_special_tokens=False,
                    return_attention_mask=False,return_token_type_ids=False)["input_ids"]
            for (split,_),ids in zip(items,enc):
                if count[split]>=targets[split]:
                    continue
                ids=list(ids)
                if tok.eos_token_id is not None:
                    ids.append(tok.eos_token_id)
                arr=np.asarray(ids[:targets[split]-count[split]],dtype="<i4")
                raw=arr.tobytes()
                streams[split].write(raw)
                h[split].update(raw)
                count[split]+=len(arr)
                docs+=1
        for row in stream:
            txt=row.get("text")
            if not isinstance(txt,str) or not txt.strip():
                continue
            key=hashlib.sha256(txt.encode("utf-8",errors="ignore")).digest()
            bucket=int.from_bytes(key[:8],"big")%10000
            split=("val" if bucket<spec["val_buckets"] else
                   "test" if bucket<spec["val_buckets"]+spec["test_buckets"] else "train")
            if count[split]<targets[split]:
                batch.append((split,txt))
            if len(batch)>=128:
                consume(batch); batch=[]
                if docs%8192<128:
                    log(f"corpus documents={docs} train={count['train']:,} val={count['val']:,} test={count['test']:,}")
                    write(root/"preparation_progress.json",{"documents":docs,"counts":count,
                                                          "wall_seconds":time.monotonic()-start})
                if count==targets:
                    break
        consume(batch)
    need(count==targets,f"corpus stream ended early: {count}")
    for k,path in tempfiles.items():
        path.replace(data/f"{k}.bin")
    manifest={"spec":spec,"documents_tokenized":docs,"token_counts":count,
              "sha256":{f"{k}.bin": h[k].hexdigest() for k in count},
              "bytes":{f"{k}.bin":count[k]*4 for k in count},
              "tokenizer_vocab_size":len(tok),"tokenizer_eos":tok.eos_token_id,
              "wall_seconds":time.monotonic()-start}
    write(manifest_path,manifest)
    verify_corpus(data,manifest,p)
    return manifest


def verify_corpus(data,manifest,p):
    data=Path(data)
    need(manifest["spec"]==p["dataset"],"corpus spec does not match frozen protocol")
    for s in ("train","val","test"):
        name=f"{s}.bin"
        path=data/name
        need(path.stat().st_size==manifest["bytes"][name]==p["dataset"][f"{s}_tokens"]*4,
             f"corpus size mismatch {name}")
        need(file_sha(path)==manifest["sha256"][name],f"corpus checksum mismatch {name}")


def local_corpus(root, manifest, p, evaluation_split):
    import numpy as np
    key=digest(manifest)
    if key not in DATA_CACHE:
        # Keep a verified local copy per container, not repeated 1GB volume reads for every run.
        target=Path(tempfile.mkdtemp(prefix="orbit-scale-data-"))
        for name in ("train.bin","val.bin","test.bin"):
            shutil.copyfile(Path(root)/"data"/name,target/name)
        verify_corpus(target,manifest,p)
        DATA_CACHE[key]=target
    target=DATA_CACHE[key]
    return (np.memmap(target/"train.bin",dtype="<i4",mode="r"),
            np.memmap(target/f"{evaluation_split}.bin",dtype="<i4",mode="r"))


def finite_number(x):
    return float(x) if math.isfinite(float(x)) else None


def train(p,t,corpus_root,corpus_manifest,progress):
    import numpy as np
    import torch
    from orbit_all.experiment import seed_everything
    from orbit_all.model import ModelConfig,ResearchLM
    from orbit_all.optimizer import OrbitAll
    from orbit_all.production_optimizers import (build_production_optimizer,optimizer_diagnostics,
                                                optimizer_base_lr,set_optimizer_lr)

    model_spec=p["models"][t["model"]]
    micro,acc=int(model_spec["batch_size"]),int(model_spec["grad_accum"])
    conf=ModelConfig(**{k:v for k,v in model_spec.items() if k not in ("batch_size","grad_accum")})
    seq=conf.block_size
    nominal=micro*acc*seq
    need(nominal==p["training"]["nominal_tokens_per_update"],"nominal batch mismatch")
    seed_everything(t["seed"])
    torch.backends.cuda.matmul.allow_tf32=p["training"]["tf32"]
    torch.backends.cudnn.allow_tf32=p["training"]["tf32"]
    device=torch.device("cuda")
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)
    model=ResearchLM(conf)
    # Verify identical initialized weights across methods on paired trials (not only the seed).
    initialization_hash=hashlib.sha256()
    for name,param in model.named_parameters():
        initialization_hash.update(name.encode("utf-8")+b"\0")
        initialization_hash.update(str(tuple(param.shape)).encode("ascii")+b"\0")
        initialization_hash.update(memoryview(param.detach().contiguous().numpy()).cast("B"))
    model=model.to(device)
    parameter_count=sum(x.numel() for x in model.parameters())
    need(parameter_count==estimated_params(model_spec),"parameter count differs from protocol")
    opt_name=t["optimizer"]
    hp=t["hparams"]
    shared=p["optimizer_shared"]
    implementation_mode=p["legacy_recipe"]["implementation_mode"] if opt_name==p["legacy_recipe"]["label"] else opt_name
    is_core=implementation_mode in set(p["core_optimizers"])|set(p["ablations"])
    if is_core:
        optimizer=OrbitAll(model,mode=implementation_mode,matrix_lr=hp["matrix_lr"],aux_lr=hp["aux_lr"],
                          weight_decay=hp["weight_decay"],momentum=shared["momentum"],
                          ns_steps=shared["ns_steps"],functional_power=shared["functional_power"],
                          metric_eps=shared["metric_eps"],metric_condition_cap=shared["metric_condition_cap"])
        base_lr=hp["matrix_lr"]
    else:
        optimizer=build_production_optimizer(model,opt_name,hp,shared)
        base_lr=optimizer_base_lr(opt_name,hp)
    evaluation_split=("synthetic" if t["synthetic"] else "val" if t["phase"] in ("discovery","tune","tune_verify") else "test")
    train_data,val_data=(None,None) if t["synthetic"] else local_corpus(corpus_root,corpus_manifest,p,evaluation_split)
    rng=torch.Generator(device="cpu").manual_seed(t["seed"]*10003+17)
    train_hash=hashlib.sha256()
    eval_seed=t["seed"]*20011+29
    eval_batches=max(1,p["training"]["validation_nominal_tokens"]//(micro*seq)) if not t["synthetic"] else 1

    def batch(tokens,gen,index_hash):
        if tokens is None:
            v=torch.randint(0,conf.vocab_size,(micro,seq),generator=gen)
            index_hash.update(v.numpy().astype("<i8",copy=False).tobytes())
        else:
            starts=torch.randint(0,len(tokens)-seq-1,(micro,),generator=gen)
            index_hash.update(starts.numpy().astype("<i8",copy=False).tobytes())
            v=torch.from_numpy(np.stack([tokens[i:i+seq] for i in starts.tolist()]).astype(np.int64))
        return v.to(device)

    @torch.no_grad()
    def evaluate():
        model.eval()
        gen=torch.Generator(device="cpu").manual_seed(eval_seed)
        ih=hashlib.sha256()
        values=[]
        try:
            for _ in range(eval_batches):
                b=batch(val_data,gen,ih)
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    loss=model(b,b).loss
                v=float(loss.detach().float().cpu())
                if not math.isfinite(v):
                    return None,ih.hexdigest()
                values.append(v)
            return statistics.mean(values),ih.hexdigest()
        finally:
            model.train()

    torch.cuda.reset_peak_memory_stats(device)
    begin=time.monotonic()
    train_seconds=0.0
    optimizer_seconds=0.0
    updates=0
    recent=[]
    curve=[]
    divergence=None
    validation=None
    validation_hash=None
    model.train()
    optimizer.zero_grad(set_to_none=True)
    initial_val,initial_hash=evaluate()
    curve.append({"step":0,"validation_loss":initial_val,"wall_seconds":time.monotonic()-begin})
    if initial_val is None:
        divergence="nonfinite initialization validation loss"
    warmup=max(1,int(t["steps"]*p["training"]["warmup_ratio"]))
    for step in range(t["steps"]):
        if divergence:
            break
        update_start=time.monotonic()
        if step<warmup:
            multiplier=(step+1)/warmup
        else:
            frac=min(1.,(step-warmup)/max(1,t["steps"]-warmup-1))
            floor=p["training"]["decay_floor"]
            multiplier=floor+(1-floor)*0.5*(1+math.cos(math.pi*frac))
        if is_core:
            optimizer.param_groups[0]["lr"]=base_lr*multiplier
        else:
            set_optimizer_lr(optimizer,opt_name,base_lr,multiplier)
        accum_loss=torch.zeros((),device=device,dtype=torch.float32)
        for _ in range(acc):
            b=batch(train_data,rng,train_hash)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                loss=model(b,b).loss/acc
            loss.backward()
            accum_loss+=loss.detach().float()
        train_loss=float(accum_loss.cpu())
        grad_norms=[torch.linalg.vector_norm(x.grad.detach()) for x in model.parameters() if x.grad is not None]
        grad_norm=float(torch.linalg.vector_norm(torch.stack(grad_norms)).cpu())
        if not math.isfinite(train_loss) or not math.isfinite(grad_norm):
            divergence=f"nonfinite train loss or gradient norm before update {step+1}"
            optimizer.zero_grad(set_to_none=True)
            break
        optimizer_start=time.monotonic()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize(device)
        optimizer_seconds+=time.monotonic()-optimizer_start
        updates+=1
        train_seconds+=time.monotonic()-update_start
        recent=(recent+[train_loss])[-50:]
        # Validation sampling fixed across all checkpoints and methods.
        if updates==t["steps"] or (not t["synthetic"] and updates%150==0):
            validation,validation_hash=evaluate()
            if validation is None:
                divergence=f"nonfinite validation loss after update {updates}"
        if updates%p["training"]["progress_every_steps"]==0 or updates==t["steps"] or divergence:
            record={"step":updates,"train_loss_50":statistics.mean(recent),"grad_norm":grad_norm,
                    "lr":base_lr*multiplier,"validation_loss":validation if
                    updates==t["steps"] or updates%150==0 else None,
                    "wall_seconds":time.monotonic()-begin,
                    "tokens_processed":updates*nominal,
                    "optimizer_seconds":optimizer_seconds,
                    "peak_allocated_gib":torch.cuda.max_memory_allocated(device)/(1024**3),
                    "peak_reserved_gib":torch.cuda.max_memory_reserved(device)/(1024**3)}
            curve.append(record)
            progress({"completed_updates":updates,"curve":curve,"divergence_reason":divergence})
    torch.cuda.synchronize(device)
    elapsed=time.monotonic()-begin
    diagnostics=optimizer_diagnostics(optimizer)
    return {"status":"diverged" if divergence else "finished","divergence_reason":divergence,
            "optimizer_implementation":implementation_mode,"evaluation_split":evaluation_split,
            "completed_updates":updates,"parameter_count":parameter_count,"model_config":model_spec,
            "initial_parameter_sha256":initialization_hash.hexdigest(),
            "initial_validation_loss":initial_val,"initial_validation_index_sha256":initial_hash,
            "validation_loss":None if divergence else validation,"validation_index_sha256":validation_hash,
            "final_train_loss":statistics.mean(recent) if recent else None,
            "train_index_sha256":train_hash.hexdigest(),"curve":curve,
            "nominal_tokens_processed":updates*nominal,"loss_target_tokens":updates*micro*acc*(seq-1),
            "wall_seconds":elapsed,"training_update_seconds":train_seconds,
            "optimizer_seconds":optimizer_seconds,
            "nominal_tokens_per_second":updates*nominal/train_seconds if train_seconds>0 else None,
            "peak_allocated_gib":torch.cuda.max_memory_allocated(device)/(1024**3),
            "peak_reserved_gib":torch.cuda.max_memory_reserved(device)/(1024**3),
            "optimizer_diagnostics":{str(k):finite_number(v) for k,v in diagnostics.items()},
            "numerical_policy":{"autocast":"bfloat16","master_weights":"float32","grad_scaler":False,
                               "tf32":p["training"]["tf32"],"deterministic_algorithms":torch.are_deterministic_algorithms_enabled()}}
