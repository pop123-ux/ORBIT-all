"""One-command fresh H100 campaign. Runs remotely through every phase after smoke."""
from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
import time
import uuid
from pathlib import Path, PurePosixPath

import modal

# Modal's remote destinations and volume mounts are Linux paths, even when
# the CLI runs on Windows. Do not construct them with the host's Path class.
REMOTE_BUNDLE = PurePosixPath("/opt/orbit-scale-v2")
CONTAINER_BUNDLE = Path(str(REMOTE_BUNDLE))
SCRIPTS = Path(__file__).resolve().parent
LOCAL_ROOT = SCRIPTS.parent
FILES = ("scripts/modal_scale_v2.py","scripts/orbit_scale_plan.py",
         "scripts/orbit_scale_train.py","configs/scale_protocol_v2.json","tests/test_scale_plan.py")
if os.name != "nt" and (CONTAINER_BUNDLE/"scripts/orbit_scale_plan.py").is_file():
    BUNDLE = CONTAINER_BUNDLE
else:
    BUNDLE = LOCAL_ROOT
sys.path.insert(0,str(BUNDLE/"scripts"))
import orbit_scale_plan as plan
import orbit_scale_train as trainer

VOLUME_NAME = "orbit-all-h100-scale-v2"
MOUNT = "/scale"
app = modal.App("orbit-all-h100-scale-v2")
volume = modal.Volume.from_name(VOLUME_NAME,create_if_missing=True)
locks = modal.Dict.from_name("orbit-all-h100-scale-v2-coordinator-locks",create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .run_commands("python -m pip install 'torch==2.11.0+cu130' --index-url https://download.pytorch.org/whl/cu130")
    .pip_install("numpy==2.2.6","scipy==1.15.3","datasets==4.0.0",
                 "transformers==4.56.2","huggingface_hub==0.34.4","pytest==8.4.2")
)
for path in FILES:
    image=image.add_local_file(str(BUNDLE/path),(REMOTE_BUNDLE/path).as_posix(),copy=True)

# Invocation time limits. Actual successful worker time replaces the reservation;
# missing/crashed responses are charged at the reserved upper bound.
LIMITS = plan.TIMEOUTS
PROBE_LIMIT = plan.PROBE_LIMIT
ROTATE_AFTER = 20*3600


def bundle_hashes():
    return {path:plan.file_sha(BUNDLE/path) for path in FILES}


def checked_bundle(source):
    actual=bundle_hashes()
    plan.need(actual==source["files"],"runner, training harness, or protocol differs from launch bytes")
    plan.need(plan.digest(actual)==source["source_bundle_digest"],"source bundle digest mismatch")
    p=plan.validate_protocol(plan.read(BUNDLE/"configs/scale_protocol_v2.json"))
    plan.need(plan.digest(p)==source["protocol_digest"],"protocol digest mismatch")
    return p


def local_source():
    hashes=bundle_hashes()
    p=plan.validate_protocol(plan.read(BUNDLE/"configs/scale_protocol_v2.json"))
    git_sha=None
    dirty=None
    try:
        git_sha=subprocess.check_output(["git","-C",str(LOCAL_ROOT),"rev-parse","HEAD"],
                                        text=True,stderr=subprocess.DEVNULL).strip()
        dirty=bool(subprocess.check_output(["git","-C",str(LOCAL_ROOT),"status","--porcelain"],text=True).strip())
    except (OSError,subprocess.CalledProcessError):
        pass
    return {"orchestrator_git_sha":git_sha,"orchestrator_git_dirty":dirty,
            "source_bundle_digest":plan.digest(hashes),"protocol_digest":plan.digest(p),
            "files":hashes,"scientific_source_sha":plan.SOURCE_SHA,"frozen_core_sha":plan.CORE_SHA}


def root_for(run_id):
    plan.need(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,62}",run_id),"invalid run id")
    return Path(MOUNT)/"campaigns"/run_id


def ledger_for(root):
    path=root/"budget_ledger.json"
    return plan.read(path) if path.exists() else {}


def persist(root,path,value):
    plan.write(root/path,value)
    volume.commit()


def status(root,phase,state,**details):
    ledger=ledger_for(root)
    record={"phase":phase,"state":state,"utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),
            "gpu_accounted_hours":round(plan.budget_used(ledger)/3600,4),**details}
    persist(root,"progress.json",record)
    print(json.dumps(record,sort_keys=True),flush=True)


def reserve(root,ledger,batch_id,tasks,timeout,cap):
    reserved=timeout*len(tasks)
    plan.need(plan.budget_used(ledger)+reserved<=cap+1e-6,"GPU-hour reservation would exceed cap")
    ledger[batch_id]={"task_ids":tasks,"timeout_seconds_each":timeout,"reserved_seconds":reserved,
                      "time":time.time(),"status":"reserved"}
    persist(root,"budget_ledger.json",ledger)


def settle(root,ledger,batch_id,charged,errors):
    entry=ledger[batch_id]
    plan.need(0<=charged<=entry["reserved_seconds"]+1e-6,"invalid budget settlement")
    entry.update(charged_seconds=charged,status="settled",errors=errors)
    persist(root,"budget_ledger.json",ledger)


def immutable(root,path,value):
    dst=root/path
    if dst.exists():
        plan.need(plan.read(dst)==value,f"immutable decision differs: {path}")
    else:
        persist(root,path,value)


@app.function(image=image,gpu="H100!",cpu=8,memory=32768,timeout=PROBE_LIMIT,max_containers=1,retries=0)
def probe(source):
    t0=time.monotonic()
    checked_bundle(source)
    trainer.checkout()
    r=trainer.runtime(gpu=True)
    return {"runtime":r,"worker_seconds":time.monotonic()-t0}


@app.function(image=image,gpu="H100!",cpu=8,memory=32768,timeout=3600,
              max_containers=8,retries=0,volumes={MOUNT:volume},scaledown_window=2)
def gpu_task(run_id,t,source,campaign,attempt_id):
    start=time.monotonic()
    volume.reload()
    p=checked_bundle(source)
    root=root_for(run_id)
    path=root/"runs"/t["phase"]/f"{t['id']}.json"
    attempt=root/"attempts"/t["phase"]/t["id"]/f"{attempt_id}.json"
    try:
        # Validate the immutable campaign as seen from the durable volume.
        stored=plan.read(root/"campaign.json")
        plan.need(stored==campaign,"campaign differs from committed manifest")
        if path.exists():
            plan.validate_row(plan.read(path),t,campaign)
            return {"task_id":t["id"],"status":"already complete","worker_seconds":time.monotonic()-start}
        trainer.checkout()
        rt=trainer.runtime(gpu=True)
        plan.need(rt["cohort_digest"]==campaign["cohort_digest"],
                  "GPU/software cohort differs from probe; do not merge")
        corpus_manifest=None if t["synthetic"] else plan.read(root/"corpus"/"data"/"manifest.json")
        if corpus_manifest is not None:
            plan.need(plan.digest(corpus_manifest)==campaign["corpus"]["manifest_digest"],
                      "corpus manifest differs from frozen campaign")
        base={"task":t,"task_id":t["id"],"attempt_id":attempt_id,"campaign_digest":campaign["campaign_digest"],
              "source_sha":plan.SOURCE_SHA,"frozen_core_sha":plan.CORE_SHA,
              "orchestrator_git_sha":source["orchestrator_git_sha"],
              "source_bundle_digest":source["source_bundle_digest"],"protocol_digest":source["protocol_digest"],
              "cohort_digest":rt["cohort_digest"],"runtime":rt,
              "corpus":None if t["synthetic"] else campaign["corpus"]}
        def progress(update):
            plan.write(attempt,{**base,**update,"status":"running"})
            volume.commit()
            print(json.dumps({"task_id":t["id"],"step":update["completed_updates"],
                              "last":update["curve"][-1]},sort_keys=True),flush=True)
        plan.write(attempt,{**base,"status":"starting","completed_updates":0})
        volume.commit()
        result=trainer.train(p,t,root/"corpus",corpus_manifest,progress)
        row={**base,**result,"worker_seconds":time.monotonic()-start}
        plan.validate_row(row,t,campaign)
        plan.write(path,row)
        plan.write(attempt,row)
        volume.commit()
        return {"task_id":t["id"],"status":row["status"],"validation_loss":row["validation_loss"],
                "worker_seconds":time.monotonic()-start}
    except Exception as exc:
        # Keep infrastructure failures distinct from terminal mathematical divergence.
        plan.write(root/"failures"/t["phase"]/t["id"]/f"{attempt_id}.json",
                   {"task_id":t["id"],"attempt_id":attempt_id,"type":type(exc).__name__,
                    "message":str(exc),"worker_seconds":time.monotonic()-start})
        volume.commit()
        raise


def execute_phase(root,run_id,phase,tasks,source,campaign,ledger,cap,parallelism,started):
    expected={t["id"]:t for t in tasks}
    attempts={}
    worker=None
    while True:
        volume.reload()
        rows=plan.inventory(root,tasks,campaign)
        pending=sorted(set(expected)-set(rows),key=lambda k:plan.digest(["dispatch-order",k]))
        status(root,phase,"running",complete=len(rows),total=len(tasks),remaining=len(pending),
               diverged=sum(r["status"]=="diverged" for r in rows.values()))
        if not pending:
            return rows,None
        if time.monotonic()-started+LIMITS[phase]+600>=ROTATE_AFTER:
            return None,"rotate"
        size=plan.batch_size(cap-plan.budget_used(ledger),LIMITS[phase],parallelism,len(pending))
        if not size:
            status(root,phase,"budget-paused",complete=len(rows),total=len(tasks),remaining=len(pending),
                   max_gpu_hours=cap/3600,next_task_reservation_hours=LIMITS[phase]/3600)
            return None,"budget-paused"
        batch=pending[:size]
        batch_id=uuid.uuid4().hex
        reserve(root,ledger,batch_id,batch,LIMITS[phase],cap)
        errors=[]; charged=0.0; returned=0
        if worker is None:
            worker=gpu_task.with_options(timeout=LIMITS[phase],max_containers=parallelism,volumes={MOUNT:volume})
        inputs=[(run_id,expected[k],source,campaign,f"{batch_id}-{i}") for i,k in enumerate(batch)]
        try:
            for k,out in zip(batch,worker.starmap(inputs,return_exceptions=True,order_outputs=True)):
                returned+=1
                if isinstance(out,BaseException):
                    errors.append({"task_id":k,"error":str(out)})
                    charged+=LIMITS[phase]
                    attempts[k]=attempts.get(k,0)+1
                else:
                    plan.need(out["task_id"]==k,"worker result order mismatch")
                    charged+=min(LIMITS[phase],max(1.0,float(out["worker_seconds"])))
                    print(json.dumps(out,sort_keys=True),flush=True)
            plan.need(returned==len(batch),"incomplete map response")
        except Exception as exc:
            # Unknown or partially submitted work: reserve all of it conservatively.
            errors.append({"batch":batch_id,"error":str(exc)})
            settle(root,ledger,batch_id,ledger[batch_id]["reserved_seconds"],errors)
            raise
        settle(root,ledger,batch_id,charged,errors)
        volume.reload()
        valid=plan.inventory(root,tasks,campaign)
        repeated=[k for k in batch if attempts.get(k,0)>=2 and k not in valid]
        plan.need(not repeated,f"repeat infrastructure failures; preserved for inspection: {repeated}")


def phase_report(root,p,phase,rows):
    import scipy.stats as stats
    rs=list(rows.values())
    out={"phase":phase,"terminal_rows":len(rs),"diverged_tasks":[r["task_id"] for r in rs if r["status"]=="diverged"],
         "rows":rs,"paired_comparisons":[]}
    if phase in ("confirm","family_ablation","architecture_transfer","context_transfer","horizon"):
        for model in sorted({r["task"]["model"] for r in rs}):
            opts=sorted({r["task"]["optimizer"] for r in rs if r["task"]["model"]==model})
            for ref in opts:
                if ref=="orbit_all":
                    continue
                summary=plan.paired_summary(rs,"orbit_all",ref,model)
                n=summary["finite_pairs"]
                if n>1 and summary["complete_coverage"]:
                    se=summary["paired_sd"]/math.sqrt(n)
                    margin=float(stats.t.ppf(.975,n-1))*se
                    summary["ci95"]=[summary["mean_delta"]-margin,summary["mean_delta"]+margin]
                else:
                    summary["ci95"]=None
                    summary["qualification"]="incomplete/divergent paired coverage; no complete-set inferential interval"
                out["paired_comparisons"].append(summary)
            if phase=="confirm" and "orbit_paper_recipe" in opts:
                s=plan.paired_summary(rs,"orbit_qk","orbit_paper_recipe",model)
                s["qualification"]="retuning contribution; fixed legacy recipe versus retuned Q/K"
                out["paired_comparisons"].append(s)
    # Aggregate only finite losses and expose divergence counts and hardware cost.
    out["cells"]=[]
    for model in sorted({r["task"]["model"] for r in rs}):
        for opt in sorted({r["task"]["optimizer"] for r in rs if r["task"]["model"]==model}):
            cell=[r for r in rs if r["task"]["model"]==model and r["task"]["optimizer"]==opt]
            finite=[r["validation_loss"] for r in cell if r["status"]=="finished"]
            out["cells"].append({"model":model,"optimizer":opt,"runs":len(cell),"finite":len(finite),
                                 "mean_validation_loss":sum(finite)/len(finite) if finite else None,
                                 "mean_training_seconds":sum(r["training_update_seconds"] for r in cell)/len(cell),
                                 "mean_peak_allocated_gib":sum(r["peak_allocated_gib"] for r in cell)/len(cell),
                                 "mean_optimizer_seconds":sum(r["optimizer_seconds"] for r in cell)/len(cell)})
    persist(root,Path("analysis")/f"{phase}.json",out)


@app.function(image=image,cpu=8,memory=32768,timeout=86400,max_containers=1,
              retries=0,volumes={MOUNT:volume})
def orchestrate(run_id, max_gpu_hours, parallelism, source, continuation=None):
    """Server-side controller; does not depend on the launching Windows terminal."""
    root=root_for(run_id)
    plan.need(math.isfinite(max_gpu_hours) and 0<max_gpu_hours<=plan.MAX_GPU_HOURS,"invalid GPU cap")
    plan.need(1<=parallelism<=8,"parallelism must be 1..8")
    owner=continuation or uuid.uuid4().hex
    if continuation:
        plan.need(locks.get(run_id)==owner,"continuation lock lost")
    else:
        plan.need(locks.put(run_id,owner,skip_if_exists=True),
                  "another coordinator owns this run ID; do not launch twice")
    handoff=False
    started=time.monotonic()
    cap=float(max_gpu_hours)*3600
    try:
        volume.reload()
        p=checked_bundle(source)
        root.mkdir(parents=True,exist_ok=True)
        request={"protocol_digest":source["protocol_digest"],"source_bundle_digest":source["source_bundle_digest"],
                 "source_sha":plan.SOURCE_SHA,"run_id":run_id}
        immutable(root,"request.json",request)
        plan.write(root/"launches"/f"{owner}-{time.time_ns()}.json",
                   {"source":source,"max_gpu_hours":max_gpu_hours,"parallelism":parallelism})
        volume.commit()
        ledger=ledger_for(root)
        plan.need(cap>=plan.budget_used(ledger),"new cap is below already accounted GPU time")
        if (root/"campaign.json").exists():
            campaign=plan.read(root/"campaign.json")
            plan.need(campaign["protocol_digest"]==source["protocol_digest"] and
                      campaign["source_bundle_digest"]==source["source_bundle_digest"],
                      "different scientific runner; choose a fresh run ID")
        else:
            status(root,"preflight","CPU correctness tests")
            trainer.checkout()
            rt=trainer.runtime(gpu=False)
            subprocess.run([sys.executable,"-m","unittest","discover","-s",str(BUNDLE/"tests"),"-v"],check=True)
            subprocess.run([sys.executable,"-m","pytest","-q"],cwd=trainer.checkout(),check=True)
            persist(root,"cpu_preflight.json",rt)
            status(root,"preflight","GPU environment probe")
            batch_id=uuid.uuid4().hex
            reserve(root,ledger,batch_id,["probe"],PROBE_LIMIT,cap)
            try:
                result=probe.remote(source)
                settle(root,ledger,batch_id,min(PROBE_LIMIT,max(1.0,result["worker_seconds"])),[])
            except Exception as exc:
                settle(root,ledger,batch_id,PROBE_LIMIT,[str(exc)])
                raise
            campaign={**request,"cohort_digest":result["runtime"]["cohort_digest"],
                      "cohort_runtime":result["runtime"],"model_specs":p["models"],"corpus":None}
            campaign["campaign_digest"]=plan.digest({k:campaign[k] for k in
                ("protocol_digest","source_bundle_digest","source_sha","run_id","cohort_digest")})
            persist(root,"campaign.json",campaign)
            persist(root,"protocol.json",p)

        def stop_or_rotate(reason):
            nonlocal handoff
            if reason=="rotate":
                status(root,"controller","continuing on next CPU coordinator")
                orchestrate.spawn(run_id,max_gpu_hours,parallelism,source,owner)
                handoff=True
            return {"run_id":run_id,"state":reason}

        smoke,reason=execute_phase(root,run_id,"smoke",plan.smoke_tasks(p),source,campaign,
                                   ledger,cap,parallelism,started)
        if reason:
            return stop_or_rotate(reason)
        plan.need(all(r["status"]=="finished" for r in smoke.values()),
                  "full-model BF16 smoke failed; no scientific GPU runs launched")
        status(root,"smoke","passed",complete=len(smoke))

        status(root,"corpus","preparing or validating pinned dataset")
        manifest=trainer.prepare_corpus(root/"corpus",p)
        fingerprint={"manifest_digest":plan.digest(manifest),"sha256":manifest["sha256"],
                     "spec":manifest["spec"]}
        if campaign["corpus"] is None:
            campaign["corpus"]=fingerprint
            persist(root,"campaign.json",campaign)
        else:
            plan.need(campaign["corpus"]==fingerprint,"frozen corpus changed")

        finalists=None
        frozen=None
        tuning=None
        for phase in plan.PHASES:
            tasks=plan.tasks_for(p,phase,finalists,frozen)
            rows,reason=execute_phase(root,run_id,phase,tasks,source,campaign,
                                      ledger,cap,parallelism,started)
            if reason:
                return stop_or_rotate(reason)
            phase_report(root,p,phase,rows)
            if phase=="discovery":
                # Empirical dense throughput estimates, not a quoted bill or promised completion time.
                projection={r["task"]["optimizer"]:{
                    "observed_seconds_per_update":r["training_update_seconds"]/r["completed_updates"],
                    "estimated_standard_run_train_seconds":p["phases"]["tune"]["steps"]*r["training_update_seconds"]/r["completed_updates"],
                    "estimated_horizon_train_seconds":p["phases"]["horizon"]["steps"]*r["training_update_seconds"]/r["completed_updates"]}
                    for r in rows.values() if r["status"]=="finished" and r["completed_updates"]>0}
                persist(root,"analysis/throughput_projection.json",projection)
            if phase=="tune":
                tuning=rows
                finalists=plan.finalists(p,tuning)
                immutable(root,"frozen/finalists.json",finalists)
            if phase=="tune_verify":
                frozen=plan.freeze(p,tuning,rows)
                immutable(root,"frozen/recipes.json",frozen)
                status(root,phase,"recipes frozen",boundary_warnings=[k for k,v in frozen.items()
                                                                      if v["outer_lr_boundary_warning"]])
            status(root,phase,"complete",terminal=len(rows))
        summary={"run_id":run_id,"state":"complete","campaign_digest":campaign["campaign_digest"],
                 "source_sha":plan.SOURCE_SHA,"protocol_digest":source["protocol_digest"],
                 "source_bundle_digest":source["source_bundle_digest"],
                 "gpu_accounted_hours":plan.budget_used(ledger)/3600,
                 "reports":[f"analysis/{phase}.json" for phase in plan.PHASES],
                 "frozen_recipes":frozen,"corpus":campaign["corpus"],
                 "qualification":p["policies"]["claim"]}
        persist(root,"final_summary.json",summary)
        status(root,"complete","complete")
        return summary
    except Exception as exc:
        status(root,"controller","blocked",error=type(exc).__name__,message=str(exc))
        raise
    finally:
        if not handoff and locks.get(run_id)==owner:
            locks.pop(run_id,None)


@app.function(image=image,cpu=1,memory=2048,timeout=300,volumes={MOUNT:volume})
def inspect_run(run_id):
    volume.reload()
    root=root_for(run_id)
    path=root/"progress.json"
    runs={phase:len(list((root/"runs"/phase).glob("*.json"))) for phase in ("smoke",*plan.PHASES)}
    recent=[]
    for f in sorted((root/"attempts").glob("*/*/*.json"),key=lambda x:x.stat().st_mtime,reverse=True)[:20]:
        row=plan.read(f)
        recent.append({"task_id":row["task_id"],"status":row["status"],
                       "completed_updates":row.get("completed_updates",0),
                       "latest_metric":row["curve"][-1] if row.get("curve") else None})
    return {"terminal_runs":runs,"recent_attempts":recent,"progress":plan.read(path) if path.exists() else None,
            "coordinator_lock_present":locks.get(run_id) is not None,
            "budget_accounted_hours":plan.budget_used(ledger_for(root))/3600,
            "final_summary":plan.read(root/"final_summary.json") if (root/"final_summary.json").exists() else None}


@app.local_entrypoint()
def main(run_id:str="h100-1b-v2",max_gpu_hours:float=50.0,parallelism:int=8,action:str="run"):
    if action=="status":
        print(json.dumps(inspect_run.remote(run_id),indent=2)); return
    plan.need(action=="run","unknown action")
    plan.need(math.isfinite(max_gpu_hours) and 0<max_gpu_hours<=plan.MAX_GPU_HOURS,"--max-gpu-hours must be greater than zero and at most 50")
    plan.need(1<=parallelism<=8,"parallelism must be 1..8")
    root_for(run_id)
    meta=local_source()
    print(json.dumps({"launch":run_id,"max_gpu_hours":max_gpu_hours,"parallelism":parallelism,
                      "maximum_first_attempt_hours":plan.maximum_first_attempt_hours(plan.read(BUNDLE/"configs/scale_protocol_v2.json")),
                      "provenance":meta},indent=2))
    # Spawn in a detached app; the local terminal need not remain open.
    call=orchestrate.spawn(run_id,max_gpu_hours,parallelism,meta)
    print(json.dumps({"submitted":run_id,"function_call_id":call.object_id,
                      "note":"Run with --detach; monitor the Modal app and persistent status."},indent=2))
