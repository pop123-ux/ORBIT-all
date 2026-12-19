"""Pure-stdlib campaign planning, validation, freezing, and budget accounting."""
from __future__ import annotations

import hashlib
import json
import math
import os
import statistics
from pathlib import Path

PHASES = ("discovery", "tune", "tune_verify", "confirm", "family_ablation",
          "architecture_transfer", "context_transfer", "horizon")
SOURCE_SHA = "3e5f3209017284634b87e851ff6201c1ae7b314a"
CORE_SHA = "e804674c1169740d83fc3a13225aa36bf4d16df1"
TIMEOUTS = {"smoke":600,"discovery":600,"tune":1800,"tune_verify":1800,"confirm":1800,
            "family_ablation":1800,"architecture_transfer":2400,"context_transfer":2400,"horizon":3600}
PROBE_LIMIT = 600
MAX_GPU_HOURS = 50



def need(condition, message):
    if not condition:
        raise RuntimeError(message)


def digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def file_sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def validate_protocol(p):
    need(p["scientific_source_sha"] == SOURCE_SHA and p["frozen_core_sha"] == CORE_SHA,
         "unexpected scientific revisions")
    need(set(p["phases"]) == set(PHASES), "unexpected campaign phases")
    need(set(p["grids"]) == {"muon","orbit_qk","orbit_all","muon_moonlight","adamw"}, "baseline coverage mismatch")
    for opt, grid in p["grids"].items():
        need(len(grid) == 3 and len({h["id"] for h in grid}) == 3,
             f"unequal or duplicate candidates: {opt}")
        need(all(h["weight_decay"] >= 0 and h.get("matrix_lr",h.get("lr",0)) > 0 for h in grid),
             f"invalid grid: {opt}")
    need(p["grids"]["muon"] == p["grids"]["orbit_qk"] == p["grids"]["orbit_all"],
         "core methods must have matched grid")
    legacy=p["legacy_recipe"]
    need(legacy["label"]=="orbit_paper_recipe" and legacy["implementation_mode"]=="orbit_qk"
         and legacy["source_sha"]=="a6abbfc22cfcb3f874ce7bac6b36efebd3105629"
         and legacy["hparams"]=={"id":"orbit-paper-shared-04","matrix_lr":0.0181771645661641,
                                  "aux_lr":0.008917991355665525,"weight_decay":0.005835070036773646},
         "unexpected fixed historical recipe")
    need(p["hardware"]["budget_cap_gpu_hours"]==MAX_GPU_HOURS,"GPU budget ceiling changed")
    need(set(p["models"])=={"dense","gqa","ctx_2048"},"unexpected model coverage")
    need(estimated_params(p["models"]["dense"])>=1_000_000_000,"dense model is smaller than requested")
    for model, spec in p["models"].items():
        need(spec["n_embd"] % spec["n_head"] == 0 and spec["n_head"] % spec["n_kv_head"] == 0,
             f"invalid head divisibility: {model}")
        need(spec["batch_size"] * spec["block_size"] * spec["grad_accum"]
             == p["training"]["nominal_tokens_per_update"], f"token budget mismatch: {model}")
    seed_sets = [{p["phases"][k]["seed"]} if "seed" in p["phases"][k] else set(p["phases"][k]["seeds"])
                 for k in PHASES]
    need(sum(map(len,seed_sets)) == len(set().union(*seed_sets)), "development and evaluation seed leakage")
    need(maximum_first_attempt_hours(p)<=MAX_GPU_HOURS,"planned first attempts exceed GPU ceiling")
    return p


def task(phase, model, opt, hp, seed, steps, synthetic=False):
    key = f"{phase}__{model}__{opt}__{hp['id']}__s{seed}"
    return dict(id=key, phase=phase, model=model, optimizer=opt, hparams=hp,
                seed=seed, steps=steps, synthetic=synthetic)


def dense_grid(p, phase):
    spec = p["phases"][phase]
    rs = []
    for opt, grid in sorted(p["grids"].items()):
        # Discovery's center is fixed before any observation and never eliminates candidates.
        hs = [grid[len(grid)//2]] if phase == "discovery" else grid
        for hp in hs:
            rs.append(task(phase,"dense",opt,hp,spec["seed"],spec["steps"]))
    return rs


def smoke_tasks(p):
    # Cover every full-model optimizer/architecture execution path; no evidence or real corpus.
    pairs = {(model,opt) for model in p["models"]
             for opt in (p["grids"] if model == "dense" else p["core_optimizers"])}
    pairs |= {("dense",opt) for opt in p["ablations"]}
    return [task("smoke",model,opt,p["grids"].get(opt,p["grids"]["orbit_all"])[1],
                 1999,p["training"]["smoke_steps"],True) for model,opt in sorted(pairs)] + [
        task("smoke","dense",p["legacy_recipe"]["label"],p["legacy_recipe"]["hparams"],1999,p["training"]["smoke_steps"],True)]


def validate_row(r, t, campaign):
    need(r["task"] == t and r["task_id"] == t["id"], "task identity mismatch")
    need(r["campaign_digest"] == campaign["campaign_digest"], "mixed campaign digest")
    need(r["source_sha"] == SOURCE_SHA and r["frozen_core_sha"]==CORE_SHA, "wrong upstream revision")
    need(r["optimizer_implementation"]==("orbit_qk" if t["optimizer"]=="orbit_paper_recipe" else t["optimizer"]),
         "wrong optimizer implementation")
    need(r["source_bundle_digest"] == campaign["source_bundle_digest"], "source bundle mismatch")
    need(r["protocol_digest"] == campaign["protocol_digest"], "mixed protocol")
    need(r["cohort_digest"] == campaign["cohort_digest"] == r["runtime"]["cohort_digest"], "mixed runtime cohort")
    model=campaign["model_specs"][t["model"]]
    need(r["model_config"]==model and r["parameter_count"]==estimated_params(model),"model mismatch")
    nominal=model["batch_size"]*model["grad_accum"]*model["block_size"]
    need(r["nominal_tokens_processed"]==r["completed_updates"]*nominal,"token count mismatch")
    need(r["loss_target_tokens"]==r["completed_updates"]*model["batch_size"]*model["grad_accum"]*(model["block_size"]-1),
         "loss target count mismatch")
    split="synthetic" if t["synthetic"] else "val" if t["phase"] in ("discovery","tune","tune_verify") else "test"
    need(r["evaluation_split"]==split,"evaluation split mismatch")
    if t["synthetic"]:
        need(r["corpus"] is None, "synthetic row unexpectedly uses real corpus")
    else:
        need(r["corpus"] == campaign["corpus"], "mixed corpus")
    need(r["status"] in ("finished","diverged"), "not a terminal scientific outcome")
    need(0 <= r["completed_updates"] <= t["steps"], "invalid completed update count")
    if r["status"] == "finished":
        need(r["completed_updates"] == t["steps"], "short completed run")
        for field in ("initial_parameter_sha256","initial_validation_index_sha256","train_index_sha256","validation_index_sha256"):
            need(isinstance(r[field],str) and len(r[field])==64, f"invalid {field}")
        need(isinstance(r["validation_loss"], (int,float)) and math.isfinite(r["validation_loss"])
             and r["validation_loss"] > 0, "finished run without a valid loss")
        need(isinstance(r["final_train_loss"], (int,float)) and math.isfinite(r["final_train_loss"]),
             "finished run without finite training loss")
    else:
        need(r["validation_loss"] is None and r["divergence_reason"], "divergence must be explicit")
    return r


def inventory(root, tasks, campaign):
    expected = {t["id"]: t for t in tasks}
    rows = {}
    if not tasks:
        return rows
    phase = tasks[0]["phase"]
    for path in sorted((Path(root)/"runs"/phase).glob("*.json")):
        need(path.stem in expected, f"unexpected row {path.name}")
        r = read(path)
        validate_row(r, expected[path.stem], campaign)
        need(path.stem not in rows, f"duplicate row {path.stem}")
        rows[path.stem] = r
    return rows


def complete(root, tasks, campaign):
    rows = inventory(root,tasks,campaign)
    need(set(rows) == {t["id"] for t in tasks}, f"phase {tasks[0]['phase']} not complete")
    return rows


def finalists(p, tune_rows):
    res = {}
    for opt in sorted(p["grids"]):
        valid = [r for r in tune_rows.values()
                 if r["task"]["optimizer"] == opt and r["status"] == "finished"]
        valid.sort(key=lambda r:(r["validation_loss"],r["task"]["hparams"]["id"]))
        need(valid, f"every tuning recipe diverged: {opt}; confirmation blocked")
        res[opt] = [r["task"]["hparams"] for r in valid[:p["phases"]["tune_verify"]["top_k"]]]
    return res


def freeze(p, tune_rows, verify_rows):
    result = {}
    for opt,hps in finalists(p,tune_rows).items():
        candidates = []
        for hp in hps:
            selected = [r for r in (*tune_rows.values(),*verify_rows.values())
                        if r["task"]["optimizer"] == opt and r["task"]["hparams"] == hp]
            need(len(selected) == 2, f"two development observations required for {opt}/{hp['id']}")
            if all(r["status"] == "finished" for r in selected):
                candidates.append((statistics.mean(r["validation_loss"] for r in selected),hp["id"],hp))
        need(candidates, f"no finite recipe on both development seeds: {opt}")
        loss,_,hp = min(candidates,key=lambda x:(x[0],x[1]))
        lr_key = "matrix_lr" if "matrix_lr" in hp else "lr"
        lrs = [r[lr_key] for r in p["grids"][opt]]
        result[opt] = {"hparams":hp,"mean_development_loss":loss,
                       "outer_lr_boundary_warning":hp[lr_key] in (min(lrs),max(lrs)),
                       "finite_two_seed_candidates":len(candidates)}
    return result


def tasks_for(p, phase, finalists_=None, frozen=None):
    if phase in ("discovery","tune"):
        return dense_grid(p,phase)
    spec = p["phases"][phase]
    if phase == "tune_verify":
        need(finalists_ is not None, "finalists not frozen")
        return [task(phase,"dense",opt,hp,spec["seed"],spec["steps"])
                for opt,hps in sorted(finalists_.items()) for hp in hps]
    need(frozen is not None and set(frozen) == set(p["grids"]), "recipes not frozen")
    if phase == "confirm":
        models,opts = ["dense"], sorted(p["grids"])
    elif phase == "family_ablation":
        models,opts = ["dense"], p["ablations"]
    elif phase in ("architecture_transfer","context_transfer"):
        models,opts = spec["models"],p["core_optimizers"]
    elif phase == "horizon":
        models,opts = ["dense"],p["core_optimizers"]
    else:
        raise ValueError(phase)
    result = [task(phase,model,opt,frozen["orbit_all" if phase=="family_ablation" else opt]["hparams"],
                 seed,spec["steps"]) for model in models for opt in opts for seed in spec["seeds"]]
    if phase=="confirm":
        # Same held-out seeds permit the predeclared fixed legacy recipe comparison.
        result += [task(phase,"dense",p["legacy_recipe"]["label"],p["legacy_recipe"]["hparams"],seed,spec["steps"])
                   for seed in spec["seeds"]]
    return result


def maximum_first_attempt_hours(p):
    finals={opt:grid[:p["phases"]["tune_verify"]["top_k"]] for opt,grid in p["grids"].items()}
    frozen={opt:{"hparams":grid[len(grid)//2]} for opt,grid in p["grids"].items()}
    counts={phase:len(tasks_for(p,phase,finals,frozen)) for phase in PHASES}
    counts["smoke"]=len(smoke_tasks(p))
    return (PROBE_LIMIT+sum(counts[k]*TIMEOUTS[k] for k in counts))/3600


def budget_used(ledger):
    return sum(item.get("charged_seconds",item["reserved_seconds"]) for item in ledger.values())


def batch_size(remaining_seconds, timeout, parallelism, pending):
    return max(0,min(parallelism,pending,int(max(0,remaining_seconds)//timeout)))


def paired_summary(rows, candidate, reference, model):
    # Return explicit unavailable pairs instead of silently treating divergence as success.
    cand = {r["task"]["seed"]:r for r in rows if r["task"]["model"]==model and r["task"]["optimizer"]==candidate}
    ref = {r["task"]["seed"]:r for r in rows if r["task"]["model"]==model and r["task"]["optimizer"]==reference}
    seeds = sorted(set(cand)|set(ref))
    pairs, missing = [],[]
    for seed in seeds:
        c,b = cand.get(seed),ref.get(seed)
        if c and b and c["status"]==b["status"]=="finished":
            need(c["initial_parameter_sha256"] == b["initial_parameter_sha256"],"paired initialization differs")
            need(c["initial_validation_index_sha256"] == b["initial_validation_index_sha256"],"paired initial validation stream differs")
            need(c["train_index_sha256"] == b["train_index_sha256"],"paired training stream differs")
            need(c["validation_index_sha256"] == b["validation_index_sha256"],"paired validation stream differs")
            pairs.append({"seed":seed,"candidate_loss":c["validation_loss"],"reference_loss":b["validation_loss"],
                          "delta":c["validation_loss"]-b["validation_loss"]})
        else:
            missing.append(seed)
    vals=[r["delta"] for r in pairs]
    return {"model":model,"candidate":candidate,"reference":reference,
            "expected_pairs":len(seeds),"finite_pairs":len(vals),"missing_or_divergent_seeds":missing,
            "paired_deltas":pairs,"mean_delta":statistics.mean(vals) if vals else None,
            "paired_sd":statistics.stdev(vals) if len(vals)>1 else None,
            "wins":sum(v<0 for v in vals),"ties":sum(v==0 for v in vals),
            "complete_coverage":not missing}


def estimated_params(m):
    # Tied embeddings, bias-free attention and SwiGLU, two RMSNorms/layer and final RMSNorm.
    d,h,kv,ff,L = m["n_embd"],m["n_head"],m["n_kv_head"],m["mlp_hidden"],m["n_layer"]
    experts=max(1,m["moe_experts"])
    layer = 2*d*d+2*d*(d//h)*kv + 3*d*ff*experts+2*d
    if experts>1:
        layer += d*experts
    if m["rope_mode"]=="learned_log_frequency":
        layer += (d//h)//2
    return m["vocab_size"]*d + L*layer + d
