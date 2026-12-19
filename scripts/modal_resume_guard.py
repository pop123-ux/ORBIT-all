"""Pure-stdlib integrity checks for the immutable ORBIT-all production v1 campaign."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

BENCH_SHA = "3e5f3209017284634b87e851ff6201c1ae7b314a"
CORE_SHA = "e804674c1169740d83fc3a13225aa36bf4d16df1"
DATA_SHA = "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"
PROTOCOL_DIGEST = "1cd3c59a8f29092c1006a8734ba47bf5049c38cb15f65f23168e95da11548092"
TORCH_VERSION = "2.11.0+cu130"
GPU_NAME = "Tesla T4"
CUDA_VERSION = "13.0"
CORPUS_HASHES = {
    "train.bin": "f831b09df55b31cb0276240328cd80885977e58b8b7ab6661b73e146c2e1dc9c",
    "val.bin": "2ad457b2f742e640aef1de6700634bb59682cc81716f0a5497d08a13cb6f8a14",
}
CORPUS_SIZES = {"train.bin": 200_000_000, "val.bin": 8_000_000}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def verify_protocol(protocol):
    require(digest(protocol) == PROTOCOL_DIGEST, "wrong production v1 protocol digest")
    require(protocol["core_base_sha"] == CORE_SHA, "wrong core SHA")


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_corpus(data_dir):
    data_dir = Path(data_dir)
    require((data_dir / "manifest.json").is_file(), "missing original corpus manifest")
    manifest = json.loads((data_dir / "manifest.json").read_text())
    expected = dict(dataset="HuggingFaceFW/fineweb-edu", subset="sample-10BT",
                    revision=DATA_SHA, tokenizer="gpt2", dtype="int32",
                    train_tokens=50_000_000, val_tokens=2_000_000,
                    val_permille=400, paper_mode=True)
    require(all(manifest.get(k) == v for k, v in expected.items()), "corpus manifest differs")
    for name, size in CORPUS_SIZES.items():
        path = data_dir / name
        require(path.stat().st_size == size, f"incorrect size: {name}")
        require(file_sha(path) == CORPUS_HASHES[name], f"original corpus SHA-256 mismatch: {name}")
    return dict(CORPUS_HASHES)


def expected_tasks(protocol, phase, best=None):
    verify_protocol(protocol)
    require(phase in ("tune", "confirm"), "not an evidence phase")
    tasks = {}
    spec = protocol["phases"][phase]
    if phase == "confirm":
        require(best is not None and set(best) == set(protocol["optimizers"]), "no valid frozen recipes")
    for optimizer in protocol["optimizers"]:
        recipes = protocol["grids"][optimizer] if phase == "tune" else [best[optimizer]["hparams"]]
        for recipe in recipes:
            require(recipe in protocol["grids"][optimizer], f"out-of-grid recipe: {optimizer}")
            for seed in ([spec["seed"]] if phase == "tune" else spec["seeds"]):
                task_id = f"production_{phase}__{optimizer}__{recipe['id']}__s{seed}"
                tasks[task_id] = dict(phase=phase, optimizer=optimizer, hparams=recipe, seed=seed,
                                      candidate_id=recipe["id"], steps=spec["steps"], task_id=task_id)
    return tasks


def validate_row(row, task, protocol):
    require(isinstance(row, dict), "not a JSON object")
    for k, v in task.items():
        require(row.get(k) == v, f"task field mismatch: {k}")
    expected = dict(schema=1, project=protocol["name"], core_base_sha=CORE_SHA,
                    git_sha=BENCH_SHA, protocol_digest=PROTOCOL_DIGEST,
                    torch_version=TORCH_VERSION, cuda_version=CUDA_VERSION, gpu_name=GPU_NAME,
                    device="cuda", batch_size=4, grad_accum=2, tokens_per_update=4096,
                    synthetic=False)
    for k,v in expected.items():
        require(row.get(k) == v, f"row provenance/setting mismatch: {k}")
    config = {k:v for k,v in protocol["model"].items() if k not in ("batch_size", "grad_accum")}
    require(row.get("model_config") == config, "model configuration mismatch")
    require(row.get("parameter_count") == 123_551_232, "parameter count mismatch")
    for k in ("wall_seconds", "peak_cuda_gib"):
        v = row.get(k)
        require(isinstance(v, (int,float)) and not isinstance(v,bool) and math.isfinite(v) and v > 0,
                f"invalid finite positive metric: {k}")
    for k in ("final_val_loss", "final_train_loss_50"):
        v = row.get(k)
        require(isinstance(v,(int,float)) and not isinstance(v,bool) and (not math.isfinite(v) or v > 0),
                f"missing or invalid loss: {k}")
    if "revival_corpus_hashes" in row:
        require(row["revival_corpus_hashes"] == CORPUS_HASHES, "row corpus checksum mismatch")


def divergent(row):
    return not all(math.isfinite(row[k]) for k in ("final_val_loss", "final_train_loss_50"))


def audit(work_dir, protocol, phase, best=None):
    tasks = expected_tasks(protocol, phase, best)
    rows, invalid = {}, {}
    root = Path(work_dir) / "runs" / phase
    for path in sorted(root.glob("*.json")):
        try:
            require(path.stem in tasks, "unexpected filename/task")
            row = json.loads(path.read_text())
            validate_row(row, tasks[path.stem], protocol)
            rows[path.stem] = row
        except (RuntimeError, ValueError, TypeError, OSError, KeyError) as exc:
            invalid[path.name] = str(exc)
    return {"phase":phase, "expected":len(tasks), "valid":len(rows),
            "missing":sorted(set(tasks)-set(rows)), "invalid":invalid,
            "divergent":sorted(k for k,r in rows.items() if divergent(r))}, rows


def complete(work_dir, protocol, phase, best=None):
    status, rows = audit(work_dir, protocol, phase, best)
    require(not status["invalid"] and not status["missing"], f"incomplete or invalid phase: {status}")
    return rows


def select_best(rows, protocol):
    best = {}
    for optimizer in protocol["optimizers"]:
        # Match upstream merger's deterministic filename ordering, even on ties.
        eligible = [rows[k] for k in sorted(rows) if rows[k]["optimizer"] == optimizer and not divergent(rows[k])]
        require(bool(eligible), f"all recipes diverged: {optimizer}; stop before confirmation")
        winner = min(eligible, key=lambda row: row["final_val_loss"])
        best[optimizer] = {k:winner[k] for k in ("candidate_id", "hparams", "final_val_loss",
                                                  "git_sha", "protocol_digest")}
        best[optimizer]["selection"] = "minimum final validation loss on the predeclared tuning seed"
    return best


def frozen_best(work_dir, protocol):
    rows = complete(work_dir, protocol, "tune")
    expected = select_best(rows, protocol)
    actual = json.loads((Path(work_dir) / "merged" / "production_best_configs.json").read_text())
    require(actual == expected, "frozen recipes do not exactly match the complete tuning set")
    return actual


def boundary_review(rows, protocol, best):
    result = {}
    for name, winner in best.items():
        points = [r for r in rows.values() if r["optimizer"] == name]
        points.sort(key=lambda r: r["candidate_id"])
        lr_key = "matrix_lr" if "matrix_lr" in winner["hparams"] else "lr"
        lr_values = [r["hparams"][lr_key] for r in points]
        w_lr = winner["hparams"][lr_key]
        result[name] = {
            "winner": winner,
            "outer_lr_boundary_warning": len(set(lr_values)) > 1 and w_lr in (min(lr_values), max(lr_values)),
            "all_candidates": [{"id":r["candidate_id"], "hparams":r["hparams"],
                                "final_val_loss":None if divergent(r) else r["final_val_loss"],
                                "divergent":divergent(r)} for r in points],
        }
    return result

CORE_PROTOCOL_DIGEST = "e3073a5dd61d08e2ecd7df74ef5f22a87e1a137797dba6398ec8da567cd5c886"


def core_frozen(work_dir, protocol):
    require(digest(protocol) == CORE_PROTOCOL_DIGEST, "wrong original protocol")
    merged = Path(work_dir) / "merged"
    rows = json.loads((merged / "matched_tune.json").read_text())
    spec = protocol["phases"]["matched_tune"]
    tasks = {(o, h["id"]):h for o in spec["optimizers"] for h in protocol["matched_search_grid"]}
    require(len(rows) == len(tasks), "original matched tune coverage incomplete")
    seen = set()
    for r in rows:
        key = (r["optimizer"],r["candidate_id"])
        require(key in tasks and key not in seen and r["hparams"] == tasks[key], "invalid original tune task")
        seen.add(key)
        require(r["git_sha"] == CORE_SHA and r["protocol_digest"] == CORE_PROTOCOL_DIGEST
                and r["seed"] == spec["seed"] and r["steps"] == spec["steps"]
                and r["synthetic"] is False and not divergent(r), "invalid original tune provenance/loss")
    frozen = json.loads((merged / "best_configs.json").read_text())
    require(set(frozen) == set(spec["optimizers"]), "original frozen recipe coverage incomplete")
    for opt, f in frozen.items():
        w = min((r for r in rows if r["optimizer"] == opt), key=lambda r:r["final_val_loss"])
        require(all(f[k] == w[k] for k in ("candidate_id","git_sha","protocol_digest","hparams"))
                and f["validation_loss"] == w["final_val_loss"] and f["tuning_seed"] == w["seed"],
                "original frozen recipes disagree with verified tuning rows")
    return frozen


def horizon_tasks(protocol, frozen):
    require(digest(protocol) == CORE_PROTOCOL_DIGEST, "wrong original protocol")
    spec = protocol["phases"]["horizon"]
    result = {}
    for opt in spec["optimizers"]:
        h = frozen[opt]["hparams"]
        for seed in spec["seeds"]:
            task_id = f"horizon__{spec['model']}__{opt}__{h['id']}__s{seed}"
            result[task_id] = dict(task_id=task_id, phase="horizon", model_name=spec["model"],
                                  seed=seed, steps=spec["steps"], optimizer=opt, hparams=h,
                                  candidate_id=h["id"], block_size_override=None)
    return result


def validate_horizon(row, task, protocol):
    for k,v in task.items():
        require(row.get(k) == v, f"horizon task mismatch: {k}")
    expected = dict(git_sha=CORE_SHA, protocol_digest=CORE_PROTOCOL_DIGEST,
                    torch_version=TORCH_VERSION, cuda_version=CUDA_VERSION, gpu_name=GPU_NAME,
                    device="cuda", schema=1, project=protocol["name"], synthetic=False,
                    batch_size=4, grad_accum=2, parameter_count=123_551_232, tokens_per_update=4096)
    for k,v in expected.items():
        require(row.get(k) == v, f"horizon provenance mismatch: {k}")
    for k,v in protocol["model"]["dense_124m"].items():
        if k not in ("batch_size","grad_accum"):
            require(row["model_config"].get(k) == v, f"horizon model mismatch: {k}")
    for k in ("final_val_loss","final_train_loss_50"):
        v = row.get(k)
        require(isinstance(v,(int,float)) and not isinstance(v,bool) and (not math.isfinite(v) or v > 0),
                f"invalid horizon loss: {k}")
    for k in ("wall_seconds","peak_cuda_gib"):
        v = row.get(k)
        require(isinstance(v,(int,float)) and math.isfinite(v) and v > 0, f"invalid horizon metric: {k}")


def audit_horizon(work, protocol):
    frozen = core_frozen(work, protocol)
    tasks = horizon_tasks(protocol, frozen)
    rows, invalid = {}, {}
    for path in sorted((Path(work)/"runs"/"horizon").glob("*.json")):
        try:
            require(path.stem in tasks, "unexpected horizon task")
            row = json.loads(path.read_text())
            validate_horizon(row,tasks[path.stem],protocol)
            rows[path.stem] = row
        except (RuntimeError, ValueError, TypeError, OSError, KeyError) as exc:
            invalid[path.name] = str(exc)
    return (dict(phase="horizon", expected=len(tasks), valid=len(rows), invalid=invalid,
                 missing=sorted(set(tasks)-set(rows)),
                 divergent=sorted(k for k,r in rows.items() if divergent(r))), rows)
