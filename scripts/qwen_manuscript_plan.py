"""Immutable Qwen continued-pretraining protocol and conservative USD dispatch accounting."""
from __future__ import annotations

import hashlib
import json
import math
from decimal import Decimal
from pathlib import Path

MODEL = "Qwen/Qwen3-1.7B-Base"
REVISION = "ea980cb0a6c2ae4b936e82123acc929f1cec04c1"
SOURCE_SHA = "3e5f3209017284634b87e851ff6201c1ae7b314a"
CORE_SHA = "e804674c1169740d83fc3a13225aa36bf4d16df1"
DATASET = "HuggingFaceFW/fineweb-edu"
DATA_REVISION = "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"
PARAMETERS = 1720574976
GPU = "A100-80GB"
MAX_USD = Decimal("40")
# Modal public 2026-12-19 rate: GPU 0.000747/s, CPU 0.0000131/core/s,
# memory 0.00000222/GiB/s. 4 cores + 24 GiB => ~$3.07/h.
# Reserve $3.60/h (25-ish percent above GPU-only, 17% above configured compute).
WORKER_RATE = Decimal("3.60")
NON_WORKER_RESERVE = Decimal("5")
METHODS = ("adamw", "muon", "orbit_qk", "orbit_all", "muont")
TONER_SHA = "90a2a6775c89aee0ccd71b8cc446788fab6853ac"
TONER_VERSION = "0.3.0"
TONER_CONFIG = dict(inner_strength=.5, outer_strength=.125, statistic_momentum=.95,
                    damping=.001, momentum=.95, ns_steps=10, ns_mode="tpu")
CONTEXT = 1024
ACCUM = 2
TOKENS_PER_UPDATE = CONTEXT * ACCUM
VALIDATION_TOKENS = 16384
DATA_TOKENS = {"train": 12000000, "val": 500000, "test": 500000}
SHARED = dict(momentum=.95, ns_steps=5, functional_power=1.0, metric_eps=1e-5,
              metric_condition_cap=100.0)
# Deliberately conservative continued-pretraining rates; original scratch rates are NOT reused.
GRIDS = {
    "adamw": [{"id":"lo","lr":1e-5,"weight_decay":.01}, {"id":"hi","lr":3e-5,"weight_decay":.01}],
    **{m: [{"id":"lo","matrix_lr":.0005,"aux_lr":1e-5,"weight_decay":.01},
           {"id":"hi","matrix_lr":.0015,"aux_lr":3e-5,"weight_decay":.01}]
       for m in METHODS if m != "adamw"}
}
# Profile selected using only the reported available budget BEFORE any scientific data.
PROFILES = {
    "full": {"smoke_steps":2,"tune_steps":20,"confirm_steps":60,"seeds":[3100,3101],
             "timeouts":{"smoke":420,"tune":600,"confirm":1200}},
    "compact": {"smoke_steps":2,"tune_steps":15,"confirm_steps":30,"seeds":[3100,3101],
                "timeouts":{"smoke":420,"tune":420,"confirm":720}},
    "pilot": {"smoke_steps":2,"tune_steps":0,"confirm_steps":20,"seeds":[3100,3101],
              "timeouts":{"smoke":420,"tune":0,"confirm":600}},
}


def need(ok, message):
    if not ok:
        raise RuntimeError(message)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",",":"), allow_nan=False).encode()).hexdigest()


def sha_file(path):
    with open(path,"rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    part=path.with_suffix(path.suffix+".part")
    part.write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+"\n",encoding="utf-8")
    part.replace(path)


def dollars(seconds):
    return Decimal(str(seconds))*WORKER_RATE/Decimal(3600)


def available(prior):
    n=Decimal(str(prior))
    need(n.is_finite() and 0<=n<=MAX_USD,"prior billed gross compute must be in [0,40]")
    return MAX_USD-n-NON_WORKER_RESERVE


def first_attempt_seconds(profile):
    p=PROFILES[profile]
    return (len(METHODS)*p["timeouts"]["smoke"] +
            (len(METHODS)*2*p["timeouts"]["tune"] if p["tune_steps"] else 0) +
            len(METHODS)*len(p["seeds"])*p["timeouts"]["confirm"])


def select_profile(prior):
    budget=available(prior)
    for name in PROFILES:
        if dollars(first_attempt_seconds(name))<=budget:
            return name
    raise RuntimeError("Insufficient remaining budget even for the paired fixed-recipe pilot.")


def task(phase, method, hp, seed, steps):
    return {"id":f"{phase}__{method}__{hp['id']}__s{seed}","phase":phase,"method":method,
            "hp":hp,"seed":seed,"steps":steps}


def tasks(profile, phase, frozen=None, eligible=None):
    methods=tuple(m for m in METHODS if eligible is None or m in eligible)
    p=PROFILES[profile]
    if phase=="smoke":
        return [task(phase,m,GRIDS[m][0],2999,p["smoke_steps"]) for m in methods]
    if phase=="tune":
        return [task(phase,m,h,3000,p["tune_steps"]) for m in methods for h in GRIDS[m]] if p["tune_steps"] else []
    need(phase=="confirm" and frozen is not None and set(frozen)==set(methods),"missing frozen recipes")
    return [task(phase,m,frozen[m],s,p["confirm_steps"]) for m in methods for s in p["seeds"]]


def freeze(profile, rows, eligible=None):
    methods=tuple(m for m in METHODS if eligible is None or m in eligible)
    ts=tasks(profile,"tune",eligible=methods)
    if not ts:
        return {m:GRIDS[m][0] for m in methods}
    need(set(rows)=={t["id"] for t in ts},"tuning is incomplete")
    out={}
    for m in methods:
        rs=[x for x in rows.values() if x["task"]["method"]==m and x["status"]=="finished"]
        need(rs, f"all recipes diverged: {m}; no confirmation")
        out[m]=min(rs,key=lambda r:(r["final_loss"],r["task"]["hp"]["id"]))["task"]["hp"]
    return out


def reserved_seconds(ledger):
    return sum(v.get("charged_seconds",v["reserved_seconds"]) for v in ledger.values())


def batch_count(prior, ledger, seconds, pending, parallelism):
    remaining=available(prior)-dollars(reserved_seconds(ledger))
    return max(0,min(pending,parallelism,int(remaining//dollars(seconds))))


def protocol(profile):
    return {"model":MODEL,"revision":REVISION,"parameters":PARAMETERS,"source":SOURCE_SHA,"core":CORE_SHA,
            "initialization":"pretrained_base","dataset":DATASET,"dataset_revision":DATA_REVISION,
            "data_tokens":DATA_TOKENS,"data_split":"sha256 text; buckets 0..399 val,400..799 test,rest train",
            "context":CONTEXT,"accum":ACCUM,"token_budget":TOKENS_PER_UPDATE,"validation_tokens":VALIDATION_TOKENS,
            "profile":profile,"matrix":PROFILES[profile],"grids":GRIDS,"shared":SHARED,
            "muont":{"source_sha":TONER_SHA,"version":TONER_VERSION,"backend":"official reference, full input Gram, exact roots",
                     "config":TONER_CONFIG,"auxiliary":"AdamW betas .9/.95; tied embedding decay; norm vectors no decay"},
            "failure_policy":"MuonT resource or runtime failure: preserve attempt, exclude method from further phases; no substitute; other smoke failures block",
            "schedule":"fixed base LR after 4-update linear warmup; no decay or adaptive retuning",
            "numerics":"BF16 autocast / FP32 weights & optimizer; TF32 matmul disabled; native Qwen SDPA; no checkpointing",
            "diagnostic":"initial and final first held-out batch; 128 fixed evenly spaced tokens; sampled uncentered input Gram spectrum at q_proj layers 0,14,27; double precision CPU; all methods",
            "geometry":"Qwen half-split RoPE coordinate adapter; Q/K moments post learned RMSNorm; approximate metric ignores full normalization Jacobian; no learned RoPE/MoE",
            "ledger_policy":"retain full timeout reservation even for successful jobs; no inferred billing refund",
            "worker_rate_upper_estimate_usd_per_hour":str(WORKER_RATE),"non_worker_reserve_usd":str(NON_WORKER_RESERVE),
            "claim":"Short-horizon full-parameter continued pretraining, not long-horizon or independent of historical pretraining data."}


def validate_row(r,t,campaign):
    need(r["task"]==t and r["task_id"]==t["id"] and r["campaign_digest"]==campaign["digest"],"run identity mismatch")
    need(r["source_sha"]==SOURCE_SHA and r["core_sha"]==CORE_SHA,"source revision mismatch")
    need(r["runtime"]["cohort_digest"]==campaign["cohort_digest"],"mixed hardware/software cohort")
    need(r["assets_digest"]==campaign["assets_digest"] and r["bundle_digest"]==campaign["bundle_digest"],"mixed assets/source bundle")
    need(r["parameters"]==PARAMETERS and r["status"] in ("finished","diverged"),"invalid model/outcome")
    need(r["evaluation_split"]==("synthetic" if t["phase"]=="smoke" else "val" if t["phase"]=="tune" else "test"),"wrong split")
    updates=r["updates"]
    need(0<=updates<=t["steps"] and r["tokens"]==updates*TOKENS_PER_UPDATE,"update/token mismatch")
    if r["status"]=="finished":
        need(updates==t["steps"] and math.isfinite(r["final_loss"]) and r["final_loss"]>0,"invalid final loss")
        for field in ("initial_weights_sha256","train_index_sha256","eval_index_sha256"):
            need(len(r[field])==64,"invalid sampling or initialization fingerprint")
    else:
        need(r["final_loss"] is None and r["divergence_reason"],"divergence not explicit")


def paired(rows):
    results=[]
    for baseline in ("adamw","muon","orbit_qk","muont"):
        a={r["task"]["seed"]:r for r in rows if r["task"]["method"]=="orbit_all"}
        b={r["task"]["seed"]:r for r in rows if r["task"]["method"]==baseline}
        pairs=[]; unavailable=[]
        for seed in sorted(set(a)|set(b)):
            x,y=a.get(seed),b.get(seed)
            if not x or not y or x["status"]!="finished" or y["status"]!="finished":
                unavailable.append(seed); continue
            for key in ("initial_weights_sha256","train_index_sha256","eval_index_sha256"):
                need(x[key]==y[key],f"paired input mismatch {baseline}/{seed}/{key}")
            pairs.append({"seed":seed,"orbit_all":x["final_loss"],"baseline":y["final_loss"],
                          "delta":x["final_loss"]-y["final_loss"]})
        results.append({"reference":baseline,"pairs":pairs,"unavailable":unavailable,
                        "mean_delta":sum(p["delta"] for p in pairs)/len(pairs) if pairs else None,
                        "qualification":"descriptive; only two seeds; no superiority claim from this alone"})
    return results


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description="Offline USD budget preview (no Modal calls)")
    parser.add_argument("--already-spent-usd",type=float,required=True)
    args=parser.parse_args()
    prior=Decimal(str(args.already_spent_usd))
    profile=select_profile(prior)
    p=PROFILES[profile]
    secs=first_attempt_seconds(profile)
    print(json.dumps({"profile":profile,"matrix":p,"methods":METHODS,
        "max_first_attempt_gpu_hours":secs/3600,"estimated_worker_usd":float(dollars(secs)),
        "prior_gross_usd":float(prior),"non_worker_reserve_usd":float(NON_WORKER_RESERVE),
        "estimated_combined_ceiling_usd":float(prior+NON_WORKER_RESERVE+dollars(secs)),
        "hard_workspace_budget_required_usd":float(MAX_USD)},indent=2))
