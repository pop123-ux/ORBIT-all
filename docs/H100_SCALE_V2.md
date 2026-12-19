# ORBIT-all — 1.059B H100 scale campaign (v2)

This is a new, point-zero benchmark, not a continuation of the historical T4 evidence.
No previously trained weights, corpus files, tuning winners or result rows are imported.
The scientific implementations are frozen at ORBIT-all source commit
`3e5f3209017284634b87e851ff6201c1ae7b314a` with the core algorithms/model checked against
`e804674c1169740d83fc3a13225aa36bf4d16df1`.
The historical paper LR/aux LR/weight decay are also transferred (unchanged) into the
ORBIT-QK implementation for a distinct, fixed-recipe control. This is not a replay
of the older ORBIT codebase. The optimizer itself is not changed by this campaign.

## Launch once from Windows (PowerShell)

Use a fresh directory, separate from the recovery checkout.

```powershell
cd E:\ORBIT-all
git clone --branch modal-scale-v2 https://github.com/pop123-ux/ORBIT-all.git ORBIT-all-h100
cd ORBIT-all-h100
python -m modal run --detach scripts/modal_scale_v2.py --run-id h100-1b-v2 --max-gpu-hours 50 --parallelism 8
```

If Git is unavailable, download/extract the **modal-scale-v2** branch ZIP instead and
run the last command inside the extracted repository. A ZIP has no local .git SHA;
the launch records SHA-256 for every execution file and the combined source-bundle digest
regardless. Use the same exact Git commit/bytes if resuming. Use an up-to-date Modal SDK
supporting Function.with_options and detach. The previously configured Modal credentials
are reused; no manual corpus upload is necessary. A started function call ID is
printed. Use `--detach` as shown; the server-side coordinator keeps running when the
local entrypoint exits. It automatically runs CPU preflight, GPU environment probe,
15 full-size synthetic smokes, fresh corpus preparation, all research stages and
the final report. No manual freeze, phase launch, or upload commands are required.

## Hardware and model

- Up to eight independent H100 workers (strict H100, at least 70 GiB visible VRAM,
  compute capability 9.0); one GPU per trial, not an eight-GPU distributed model.
- Each GPU worker: 8 CPU cores, 32 GiB host memory.
- 1,058,761,728 trainable parameters, 32 layers, width 1536, 24 heads, tied GPT-2
  vocabulary embedding, SwiGLU FFN width 4608, RoPE, RMSNorm; gradient checkpointing.
- Matched GQA transfer: six KV heads, FFN width 5376, identical parameter count.
- Dense/GQA 1,024 context, microbatch 1, accumulation 8; context transfer
  2,048 context, microbatch 1, accumulation 4. Constant 8,192 nominal tokens/update;
  loss-target token counts recorded because the next-token shift differs by context.
- BF16 autocast, FP32 master parameters and optimizer state, TF32 allowed.
- PyTorch 2.11.0+cu130, Python 3.11, NumPy 2.2.6, SciPy 1.15.3,
  Datasets 4.0.0, Transformers 4.56.2, Hugging Face Hub 0.34.4, pytest 8.4.2.
  All installed package versions (including transitive dependencies) and actual Python,
  CUDA, cuDNN, GPU and driver information are captured at runtime; incompatible
  GPU/software cohorts are rejected. The Nvidia driver is logged but not fixed by us.
- Fresh FineWeb-Edu sample-10BT at pinned dataset revision
  `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`; GPT-2 tokenizer revision
  `607a30d783dfa663caf39e06633721c8d4cfcd7e`. A document text-hash split
  creates disjoint train (250M tokens), development validation (5M) and held-out
  test (5M) files, with exact byte counts and SHA-256 checksums. Near duplicates
  are not removed; old evidence remains separate.

## Automatically executed stages

| Stage | Maximum runs | Updates/run | Purpose |
| --- | ---: | ---: | --- |
| Synthetic full-model smoke | 15 | 3 | Every in-matrix implementation / architecture / context path; no research results |
| Discovery | 5 | 30 | Measure dense real-data speed, initial stability; cannot eliminate candidates |
| Tuning | 15 | 300 | Three preregistered LR candidates per method, identical core grid |
| Independent tuning verification | 10 | 300 | Best two finite candidates per method on second development seed |
| Held-out confirmation | 18 | 300 | Five freshly tuned methods plus fixed paper recipe, three paired seeds |
| Family ablation | 8 | 300 | ORBIT-all and minus-QK, minus-SwiGLU, minus-embedding at same recipe, two seeds |
| GQA transfer | 6 | 300 | Muon, ORBIT-QK, ORBIT-all, two seeds; no retuning |
| Context transfer | 6 | 300 | Same three methods at 2,048 tokens, two seeds; no retuning |
| Longer horizon | 6 | 750 | Same three methods, dense, two independent seeds |

Maximum 74 real trials + 15 smokes, one GPU environment probe. Five tuned optimizer
implementations: plain Muon, ORBIT-QK, ORBIT-all, Moonshot-style Muon and AdamW.
The sixth confirmation control is the historical ORBIT paper recipe applied to
the new ORBIT-QK harness; its source and exact hyperparameters are in the protocol.
The Moonshot variant is a same-harness implementation, not a reproduction of the
production model. The tuning budget is intentionally smaller and fixes weight
decay/auxiliary LR policy within each grid. Every method uses both development seeds
for the same finalists. After tuning, the frozen recipe file is immutable. Boundary
winners are flagged; no held-out retuning or post-hoc grid expansion. Held-out
comparisons use separate test documents and seeds; each paired cell must match initial
parameter hash, index streams and context. Divergences are recorded rather than
excluded without notice. Intervals are unadjusted descriptive paired t intervals,
with incomplete coverage explicitly flagged.

Nominal processed tokens: approximately 2.46M per normal 300-update trial,
6.14M per 750-update trial; maximum 192,921,600 in aggregate across independent
trials. This is a scale/stability/relative-optimization benchmark, not sufficient
to establish performance after full 1B model pretraining. Three confirmation seeds
and two transfer/ablation seeds limit statistical precision.

## 50 GPU-hour allowance

The launch defaults to 50 GPU worker-hours and rejects anything higher; the
complete first-attempt plan reserves 43.0 worker-hours at its timeout bounds,
leaving 7 hours of first-attempt worst-case headroom for failures. Each batch
reserves the full invocation timeout before dispatch; successful calls settle
to measured worker execution time and unknown failures remain conservatively
charged at their limit. Outstanding and failed reservations are retained.
The controller will stop at the cap, stop before evidence if smoke fails, or
block on two infrastructure failures or invalid provenance. Mathematical
divergences are scientific results, not retried. When discovery completes, actual
throughput projections are written to the volume. Actual execution can be far
below the timeout bounds, but neither a fixed completion time nor a monetary
bill is promised. Modal billing can include startup, idle containers, CPU, storage,
network, and other overhead not counted in the invocation ledger; use your Modal
workspace budget controls if a strict cash limit is required.

This is a per-campaign cap; do not launch multiple run IDs if your total allowance
is 50 GPU-hours. If restarting after an infrastructure failure, rerun the same launch
command with exactly the same run ID/commit. Valid terminal rows are skipped; a
failed/incomplete trial starts from its original seed. There is no model-weight
checkpoint archive (it would be large); the persistent metrics and terminal rows
are retained. Never clear a coordinator lock while any previous invocation may
still be active. A stale lock after forcibly terminating the whole app requires
confirming all workers stopped before administrative repair; it fails closed.

## Optional monitoring and download

```powershell
python -m modal run scripts/modal_scale_v2.py --action status --run-id h100-1b-v2
python -m modal volume get orbit-all-h100-scale-v2 /campaigns/h100-1b-v2 ./h100-results
```

Neither command is required to advance experiments. The first reports the phase,
committed trial counts, recent attempt metrics, accounted GPU hours, lock presence,
and final summary (if finished). You can also follow the detached app in the Modal
dashboard. Results are stored in the dedicated `orbit-all-h100-scale-v2` volume,
independent of `orbit-all-revival-v1`.

## Durable evidence

Inside `/campaigns/h100-1b-v2/`:
- `request.json`, `campaign.json`, `protocol.json`, `launches/`: exact source/core
  SHAs, launch Git SHA/dirty state if available, per-source-file SHA-256, source-bundle
  and protocol digest, runtime cohort fingerprint, model specs and corpus fingerprint.
- `cpu_preflight.json`, `corpus/data/manifest.json`: CPU dependencies, pinned
  dataset/tokenizer, checksums and token counts.
- `budget_ledger.json`, `progress.json`: dispatch reservations, settlements,
  state transitions, progress and blocks.
- `attempts/`, `runs/`, `failures/`: unique task and attempt IDs, model/optimizer/
  hyperparameters, seeds, initial weight SHA-256, sample-index SHA-256, training and
  held-out losses, gradient norms, learning rates, optimizer diagnostic metrics,
  training/optimizer time, throughput, VRAM and full runtime versions. Each attempt
  updates every 25 optimizer steps; validation every 150 steps and at the final step.
- `frozen/finalists.json`, `frozen/recipes.json`: immutable two-stage tuning decisions.
- `analysis/`: per-stage outcomes and paired comparisons (ORBIT-all minus other methods),
  hardware/time summaries and discovery speed projection.
- `final_summary.json`: final manifest and links to all phase reports.

Offline checks: `python -m unittest discover -s tests -p test_scale_plan.py -v`.
The new planner has been locally tested without CUDA; the actual CPU/GPU smoke,
dataset download and live remote behavior must be validated by the first Modal launch.
