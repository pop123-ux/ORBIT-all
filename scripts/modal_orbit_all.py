"""Modal orchestration only. The training checkout remains on the original evidence SHA."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import sys
import time
from pathlib import Path

import modal

# Locally the guard lives beside this script; in Modal it is mounted outside the immutable checkout.
GUARD_PATH = Path(__file__).with_name("modal_resume_guard.py")
sys.path.insert(0, str(GUARD_PATH.parent))
sys.path.insert(0, "/opt/orbit-revival")
import modal_resume_guard as guard

VOLUME_NAME = "orbit-all-revival-v1"
ROOT = Path("/orbit")
WORK = ROOT / "production-v1"
DATA = ROOT / "corpus"
REPO = Path("/srv/orbit-all-frozen")
PROTOCOL = REPO / "configs/production_optimizer_protocol.json"
BRANCH = "production-optimizer-benchmarks-v1"
REMOTE = "https://github.com/pop123-ux/ORBIT-all.git"

def build_image(sha):
    return (
        modal.Image.debian_slim(python_version="3.11")
        .apt_install("git")
        .run_commands(
            f"git clone --branch {BRANCH} {REMOTE} {REPO}",
            f"cd {REPO} && git checkout --detach {sha}",
            f"cd {REPO} && test \"$(git rev-parse HEAD)\" = {sha}",
            f"python -m pip install 'torch=={guard.TORCH_VERSION}' --index-url https://download.pytorch.org/whl/cu130",
            f"cd {REPO} && python -m pip install -e '.[dev]'",
            f"cd {REPO} && python -c \"import orbit_all, torch; assert torch.__version__ == '{guard.TORCH_VERSION}'\"",
        )
        .add_local_file(str(GUARD_PATH), "/opt/orbit-revival/modal_resume_guard.py", copy=True)
        .run_commands(
            f"test -d {REPO}/.git && test \"$(git -C {REPO} rev-parse HEAD)\" = {sha}",
            f"test -f {REPO}/configs/protocol.json && test -f /opt/orbit-revival/modal_resume_guard.py",
            f"printf '%s\\n' {sha} > /srv/orbit-all-image-sha",
        )
    )

image = build_image(guard.BENCH_SHA)
core_image = build_image(guard.CORE_SHA)
app = modal.App("orbit-all-revival-v1")
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


def require_checkout(expected_sha):
    global REPO, PROTOCOL, CORE_PROTOCOL
    guard.require(expected_sha in (guard.BENCH_SHA, guard.CORE_SHA),
                  "unrecognized frozen scientific revision")
    guard.require(shutil.which("git") is not None, "Git missing from Modal image")
    if not (REPO / ".git").is_dir():
        # Some runtime filesystems omit image-built checkout directories or VCS metadata.
        # Recover outside the evidence Volume and do not overwrite any partial checkout.
        original = REPO
        checkout = Path(tempfile.mkdtemp(prefix="orbit-all-frozen-")) / "checkout"
        print(f"Image checkout {original} unavailable; fetching immutable {expected_sha}", flush=True)
        subprocess.run(["git", "clone", "--no-checkout", "--branch", BRANCH,
                        REMOTE, str(checkout)], check=True)
        subprocess.run(["git", "-C", str(checkout), "checkout",
                        "--detach", expected_sha], check=True)
        REPO = checkout
        PROTOCOL = REPO / "configs/production_optimizer_protocol.json"
        CORE_PROTOCOL = REPO / "configs/protocol.json"
    actual = subprocess.check_output(
        ["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()
    guard.require(actual == expected_sha, f"wrong scientific checkout: {actual}")
    subprocess.run(["git", "-C", str(REPO), "diff", "--quiet", "HEAD", "--"], check=True)
    guard.require((REPO / "src/orbit_all").is_dir(), "frozen checkout missing package source")
    # Prefer the verified checkout over any stale editable package path in the image.
    source = str(REPO / "src")
    sys.path.insert(0, source)
    sys.path.insert(0, str(REPO / "scripts"))
    previous = os.environ.get("PYTHONPATH", "")
    os.environ["PYTHONPATH"] = os.pathsep.join(x for x in (source, previous) if x)
    os.chdir(REPO)
    return actual


def checked_protocol():
    require_checkout(guard.BENCH_SHA)
    sys.path.insert(0, str(REPO / "scripts"))
    current = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    guard.require(current == guard.BENCH_SHA, "wrong scientific checkout")
    subprocess.run(["git", "diff", "--quiet", "HEAD", "--"], check=True)
    import production_optimizer_campaign as campaign
    campaign.assert_frozen_core(guard.CORE_SHA)
    protocol = json.loads(PROTOCOL.read_text())
    guard.verify_protocol(protocol)
    return protocol, campaign


def runtime_check():
    import torch
    guard.require(torch.cuda.is_available(), "CUDA unavailable; evidence run blocked")
    guard.require(torch.cuda.get_device_name(0) == guard.GPU_NAME, "unexpected GPU type")
    guard.require(torch.__version__ == guard.TORCH_VERSION, "unexpected PyTorch build")
    guard.require(torch.version.cuda == guard.CUDA_VERSION, "unexpected CUDA toolkit")
    return torch


def cmd(script, *args):
    subprocess.run([sys.executable, str(REPO / "scripts" / script), *map(str, args)],
                   cwd=REPO, check=True)


@app.function(image=image, volumes={str(ROOT): volume}, cpu=4, memory=8192, timeout=3600)
def control(action: str, phase: str = "tune"):
    if action == "diagnose":
        import platform
        import importlib.util
        marker = Path("/srv/orbit-all-image-sha")
        original_checkout = str(REPO)
        original_exists = (REPO / ".git").is_dir()
        git_sha = None
        git_error = None
        try:
            git_sha = require_checkout(guard.BENCH_SHA)
        except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
            git_error = str(exc)
        torch_version = None
        torch_error = None
        try:
            import torch
            torch_version = torch.__version__
        except Exception as exc:
            torch_error = str(exc)
        return {
            "platform": platform.platform(),
            "python": sys.version,
            "cwd": os.getcwd(),
            "original_checkout_path": original_checkout,
            "original_checkout_has_git": original_exists,
            "checkout_path": str(REPO),
            "checkout_exists": REPO.is_dir(),
            "git_sha": git_sha,
            "git_error": git_error,
            "expected_sha": guard.BENCH_SHA,
            "image_marker": marker.read_text().strip() if marker.is_file() else None,
            "protocol_exists": PROTOCOL.is_file(),
            "guard_exists": Path("/opt/orbit-revival/modal_resume_guard.py").is_file(),
            "torch_available": importlib.util.find_spec("torch") is not None,
            "torch_version": torch_version,
            "expected_torch_version": guard.TORCH_VERSION,
            "torch_error": torch_error,
            "git_available": shutil.which("git") is not None,
            "corpus_manifest_exists": (DATA / "data" / "manifest.json").is_file(),
        }
    volume.reload()
    p, _ = checked_protocol()
    if action == "cpu-smoke":
        subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=REPO, check=True)
        cmd("production_optimizer_campaign.py", "--phase", "smoke", "--device", "cpu",
            "--steps-override", 2, "--work-dir", ROOT / "smoke-cpu", "--data-work-dir", DATA)
        volume.commit()
        return {"status": "CPU tests and seven synthetic optimizer smoke runs passed"}
    if action == "audit":
        hashes = guard.verify_corpus(DATA / "data")
        best = guard.frozen_best(WORK, p) if phase == "confirm" else None
        status, _ = guard.audit(WORK, p, phase, best)
        return {**status, "corpus_hashes": hashes}
    if action == "freeze":
        guard.verify_corpus(DATA / "data")
        rows = guard.complete(WORK, p, "tune")
        # The old merger's min() is unsafe when candidates return NaN.
        # Preserve every terminal row; freeze only the minimum finite candidate.
        from orbit_all.experiment import write_result_atomic
        best = guard.select_best(rows, p)
        best_path = WORK / "merged" / "production_best_configs.json"
        if best_path.exists():
            guard.require(json.loads(best_path.read_text()) == best,
                          "existing frozen recipes differ; stop, never refreeze silently")
        write_result_atomic(WORK / "merged" / "production_tune.json", [rows[k] for k in sorted(rows)])
        if not best_path.exists():
            write_result_atomic(best_path, best)
        best = guard.frozen_best(WORK, p)
        review = guard.boundary_review(rows, p, best)
        path = WORK / "merged" / "tune_review.json"
        path.write_text(json.dumps(review, indent=2, sort_keys=True) + "\n")
        volume.commit()
        return review
    if action == "report":
        guard.verify_corpus(DATA / "data")
        best = guard.frozen_best(WORK, p)
        rows = guard.complete(WORK, p, "confirm", best)
        diverged = [k for k,r in rows.items() if guard.divergent(r)]
        if diverged:
            from orbit_all.experiment import write_result_atomic
            write_result_atomic(WORK / "analysis" / "confirmation_divergences.json",
                                {"divergent_tasks": diverged, "reason": "full finite-pair report undefined"})
            volume.commit()
            return {"status": "confirmation complete, divergence retained; no finite-pair ranking",
                    "divergent_tasks": diverged}
        cmd("production_optimizer_merge.py", "--phase", "confirm", "--work-dir", WORK)
        cmd("production_optimizer_report.py", "--work-dir", WORK)
        volume.commit()
        return {"report": "production-v1/analysis/production_optimizer_comparison.json"}
    raise ValueError(f"unknown control action: {action}")


@app.function(image=image, volumes={str(ROOT): volume}, gpu="T4", cpu=4, memory=8192,
              timeout=3600, max_containers=4, retries=0)
def run_one(phase: str, task_id: str, approve_confirmation: bool = False):
    volume.reload()
    p, campaign = checked_protocol()
    torch = runtime_check()
    from orbit_all.experiment import write_result_atomic
    from orbit_all.production_benchmark import run_production_training

    if phase == "smoke":
        # Separate namespace: never produce evidence rows from synthetic runs.
        task = campaign.build_tasks("smoke", p, WORK)[0]
        result = run_production_training(protocol=p, optimizer_name=task.optimizer,
                                         hparams=task.hparams, seed=task.seed, steps=2,
                                         data_work_dir=DATA, device_name="cuda", synthetic=True)
        guard.require(result["synthetic"] is True, "smoke unexpectedly non-synthetic")
        guard.require(float(result["final_val_loss"]) > 0 and
                      float(result["final_val_loss"]) < float("inf"), "nonfinite smoke")
        path = ROOT / "smoke-gpu" / f"{task.task_id}.json"
        write_result_atomic(path, result)
        volume.commit()
        return {"phase": "smoke", "gpu": torch.cuda.get_device_name(), "val": result["final_val_loss"]}

    guard.require(phase in ("tune", "confirm"), "invalid phase")
    if phase == "confirm":
        guard.require(approve_confirmation, "review all 55 tuning rows and acknowledge first")
    hashes = guard.verify_corpus(DATA / "data")
    best = guard.frozen_best(WORK, p) if phase == "confirm" else None
    status, _ = guard.audit(WORK, p, phase, best)
    guard.require(not status["invalid"], f"invalid rows must be preserved outside active runs: {status['invalid']}")
    expected = guard.expected_tasks(p, phase, best)
    guard.require(task_id in expected, f"unknown task: {task_id}")
    out = WORK / "runs" / phase / f"{task_id}.json"
    if out.exists():
        guard.validate_row(json.loads(out.read_text()), expected[task_id], p)
        return {"task_id": task_id, "status": "already complete"}
    tasks = {t.task_id: t for t in campaign.build_tasks(phase, p, WORK)}
    guard.require(set(tasks) == set(expected), "upstream task matrix differs")
    task = tasks[task_id]
    start = time.time()
    print(f"Starting {task_id}", flush=True)
    try:
        # Use the exact original training routine; no changed hyperparameters, step overrides or RNG.
        result = run_production_training(
            protocol=p, optimizer_name=task.optimizer, hparams=task.hparams, seed=task.seed,
            steps=task.steps, data_work_dir=DATA, device_name="cuda", synthetic=False,
        )
        result.update(phase=task.phase, task_id=task.task_id, candidate_id=task.hparams["id"],
                      revival_corpus_hashes=hashes)
        guard.validate_row(result, expected[task_id], p)
        write_result_atomic(out, result)
        volume.commit()
        return dict(task_id=task_id, status="diverged" if guard.divergent(result) else "complete",
                    loss=None if guard.divergent(result) else result["final_val_loss"],
                    wall_seconds=result["wall_seconds"])
    except Exception as exc:
        # Errors are durable and do not masquerade as run JSON. Retry only after inspecting.
        path = WORK / "failures" / phase / f"{task_id}-{time.time_ns()}.json"
        write_result_atomic(path, {"task_id":task_id, "type":type(exc).__name__,
                                  "message":str(exc), "elapsed":time.time()-start})
        volume.commit()
        raise


CORE_WORK = ROOT / "core"
CORE_PROTOCOL = REPO / "configs/protocol.json"


def checked_core():
    require_checkout(guard.CORE_SHA)
    sys.path.insert(0, str(REPO / "scripts"))
    current = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    guard.require(current == guard.CORE_SHA, "wrong primary scientific checkout")
    subprocess.run(["git", "diff", "--quiet", "HEAD", "--"], check=True)
    p = json.loads(CORE_PROTOCOL.read_text())
    guard.require(guard.digest(p) == guard.CORE_PROTOCOL_DIGEST, "wrong original protocol")
    return p


@app.function(image=core_image, volumes={str(ROOT): volume}, cpu=4, memory=8192, timeout=3600)
def horizon_control(action: str):
    volume.reload()
    p = checked_core()
    guard.verify_corpus(DATA / "data")
    status, rows = guard.audit_horizon(CORE_WORK, p)
    if action == "audit":
        return status
    guard.require(action == "report", "unknown horizon action")
    guard.require(not status["invalid"] and not status["missing"], f"incomplete horizon: {status}")
    if status["divergent"]:
        return {"status": "horizon contains divergent attempts; no complete finite paired report", **status}
    cmd("merge.py", "--phase", "horizon", "--work-dir", CORE_WORK)
    for ref in ("muon", "orbit_qk"):
        cmd("analyze.py", "--phase", "horizon", "--candidate", "orbit_all",
            "--reference", ref, "--work-dir", CORE_WORK)
    volume.commit()
    return {"reports": ["core/analysis/horizon__orbit_all_vs_muon.json",
                         "core/analysis/horizon__orbit_all_vs_orbit_qk.json"]}


@app.function(image=core_image, volumes={str(ROOT): volume}, gpu="T4", cpu=4, memory=8192,
              timeout=7200, max_containers=4, retries=0)
def run_horizon(task_id: str):
    volume.reload()
    p = checked_core()
    runtime_check()
    from orbit_all.experiment import run_training, write_result_atomic
    hashes = guard.verify_corpus(DATA / "data")
    status, _ = guard.audit_horizon(CORE_WORK, p)
    guard.require(not status["invalid"], f"invalid horizon rows: {status['invalid']}")
    task = guard.horizon_tasks(p, guard.core_frozen(CORE_WORK,p))[task_id]
    out = CORE_WORK / "runs" / "horizon" / f"{task_id}.json"
    if out.exists():
        return {"task_id":task_id, "status":"already complete"}
    # Original trainer expects data/ below work-dir. It can read the original corpus
    # directly: all result writing remains in CORE_WORK, separate from data.
    try:
        result = run_training(protocol=p, model_name=task["model_name"],
                              optimizer_mode=task["optimizer"], hparams=task["hparams"],
                              seed=task["seed"], steps=task["steps"], work_dir=DATA,
                              device_name="cuda", synthetic=False)
        result.update(phase="horizon", task_id=task_id, candidate_id=task["candidate_id"],
                      block_size_override=None, revival_corpus_hashes=hashes)
        guard.validate_horizon(result,task,p)
        write_result_atomic(out,result)
        volume.commit()
        return {"task_id":task_id, "status":"diverged" if guard.divergent(result) else "complete",
                "loss":None if guard.divergent(result) else result["final_val_loss"]}
    except Exception as exc:
        write_result_atomic(CORE_WORK/"failures"/"horizon"/f"{task_id}-{time.time_ns()}.json",
                            {"task_id":task_id,"type":type(exc).__name__,"message":str(exc)})
        volume.commit()
        raise


@app.local_entrypoint()
def main(action: str = "audit", phase: str = "tune", limit: int = 1,
         approve_confirmation: bool = False):
    if action in ("horizon-audit", "horizon-report"):
        print(json.dumps(horizon_control.remote(action.split("-")[1]), indent=2))
        return
    if action == "horizon":
        guard.require(limit > 0, "positive explicit task limit required")
        status = horizon_control.remote("audit")
        guard.require(not status["invalid"], str(status["invalid"]))
        tasks = status["missing"][:limit]
        print(f"horizon: {status['valid']}/{status['expected']} valid; submitting {len(tasks)}")
        failed = []
        for task_id, outcome in zip(tasks, run_horizon.map(tasks, return_exceptions=True)):
            print(task_id, outcome)
            if isinstance(outcome, BaseException):
                failed.append(task_id)
        print(json.dumps(horizon_control.remote("audit"), indent=2))
        guard.require(not failed, f"horizon failures: {failed}; inspect and resume")
        return
    if action in ("diagnose", "cpu-smoke", "audit", "freeze", "report"):
        print(json.dumps(control.remote(action, phase), indent=2))
        return
    if action == "gpu-smoke":
        print(run_one.remote("smoke", "smoke"))
        return
    guard.require(action in ("tune", "confirm"), "invalid action")
    guard.require(limit > 0, "positive explicit task limit required")
    if action == "confirm":
        guard.require(approve_confirmation, "inspect tune_review.json before passing --approve-confirmation")
    status = control.remote("audit", action)
    guard.require(not status["invalid"], f"invalid rows: {status['invalid']}")
    pending = status["missing"][:limit]
    print(f"{action}: {status['valid']}/{status['expected']} valid; submitting {len(pending)}")
    if not pending:
        return
    failures = []
    for task_id, outcome in zip(pending, run_one.starmap(
        [(action, task_id, approve_confirmation) for task_id in pending],
        order_outputs=True, return_exceptions=True,
    )):
        if isinstance(outcome, BaseException):
            failures.append(task_id)
            print(f"FAILED {task_id}: {outcome}")
        else:
            print(outcome)
    status = control.remote("audit", action)
    print(json.dumps(status, indent=2))
    if failures:
        raise RuntimeError(f"{len(failures)} tasks failed; inspect failures/ and resume missing tasks")
