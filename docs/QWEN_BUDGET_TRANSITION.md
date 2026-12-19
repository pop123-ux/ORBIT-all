# ORBIT-all Qwen3-1.7B-Base: budget-controlled transition

This is a new, distinct, short-horizon continued-pretraining benchmark. It does not
replace, overwrite or scientifically merge the H100 scratch-model campaign.

## Stop, archive, then launch

The original detached app is `ap-3B0pVY2u9zYV2tWi8FigqM`. If it is still running,
stop it immediately from the authenticated Windows machine:

```powershell
python -m modal app stop --yes ap-3B0pVY2u9zYV2tWi8FigqM
```

Stopping an app terminates its workers, not its persistent named volume. Because
the prior design did not archive complete model checkpoints, only committed
results/attempt metrics/provenance/corpus files can be recovered. The last
uncommitted training interval and every in-memory model weight/optimizer state
are not recoverable. The old volume is never deleted or written by this transition.

Download the new branch into a separate checkout.

```powershell
cd E:\ORBIT-all
git clone --branch modal-qwen-budget-v1 https://github.com/pop123-ux/ORBIT-all.git ORBIT-all-qwen
cd ORBIT-all-qwen
```

**Before launching** use Modal's Usage & Billing page to set a gross workspace
usage budget (not the out-of-pocket spend limit) that enforces the maximum
combined gross spend of $40, before credits. If there has been unrelated
billing-cycle use, a $40 workspace budget is more conservative and may stop
earlier; review existing usage and do not confuse gross usage with credit balance.
A workspace budget applies to all workspace workloads. The user must confirm this
control; the script cannot set or independently verify it. Official docs:
https://modal.com/docs/guide/budgets

The reported prior spend is $8 (update if the actual dashboard has changed).
Use one command to stop the known app, collect recent logs and billing report,
recursively download all committed old campaign files, hash the archive, verify
any completed original corpus manifest, and launch the new campaign:

```powershell
python scripts/migrate_qwen_budget.py --already-spent-usd 8 --workspace-budget-confirmed --launch
```

If you only want the backup, omit `--workspace-budget-confirmed --launch`.
The archive goes to `E:\ORBIT-all\orbit-all-h100-archives\<UTC timestamp>\`
by default (or choose `--archive-dir`). The original persistent volume
`orbit-all-h100-scale-v2` remains intact. If stop cannot be verified or volume
download fails, the transition aborts rather than launch. If the stop command
reports that the app is already stopped but the CLI cannot confirm state, inspect
the actual dashboard and only then pass `--old-app-stopped-confirmed`. Review any
other old-campaign apps reported by the script. It does not stop unrelated apps.

The script does not use any saved old model state. There is no model-weight transfer
from the H100 experiment into Qwen; the old scientific results are archival.

## Budget and workload

The reported $8 leaves $32 combined headroom. The configured A100-80GB price on the
Modal public pricing page is $0.000747/s, with CPU and RAM charged separately.
At 4 requested CPU cores and 24 GiB host RAM, the published rates imply about
$3.07/hour. We deliberately account at $3.60 per execution hour plus a separate
$5 buffer for CPU prep, coordinator, cold starts, storage/overhead and rate/report
uncertainty. The code refuses further dispatch if another complete worker
timeout reservation would exhaust the remaining budget. A workspace gross usage
cap is necessary for an actual billing limit; this script's estimate cannot
guarantee the invoice.

With $8 prior usage, the preselected full profile reserves:

| Phase | Runs | Updates/run | Timeout/worker |
|---|---:|---:|---:|
| Synthetic smoke | 4 | 2 | 6 min |
| Tuning, development seed | 8 | 40 | 10 min |
| Held-out confirmation | 12 | 120 | 20 min |

5.7333 aggregate GPU worker-hours at first-attempt timeout bounds × $3.60 =
$20.64 estimated upper worker reservation. $8 + $20.64 + $5 = $33.64,
leaving $6.36 of estimated headroom for retries. Successful responses settle
to measured worker time; unknown/crashed work remains charged at its reservation.
The planner chooses a smaller preregistered profile before any scientific run if
prior spend rises. It never uses held-out losses to choose a profile or learning
rate. If less than the smallest paired pilot fits, it refuses to launch.

Parallelism: 2 independent A100-80GB workers, 4 CPU cores and 24 GiB host RAM each.
Coordinator: 2 cores and 12 GiB. Maximum coordinator invocation six hours.
Actual time and spend depend on throughput, checkpoint download, runtime and
availability; the dollar reserve is not a predicted bill.

## Actual Qwen model and science

- **Qwen/Qwen3-1.7B-Base**, immutable Hugging Face revision
  `ea980cb0a6c2ae4b936e82123acc929f1cec04c1`; 1,720,574,976 trainable parameters
  (padded vocabulary 151,936, tied input/output weights).
- Native Hugging Face `Qwen3ForCausalLM` forward, standard SDPA, all parameters
  trainable. BF16 autocast, FP32 master parameters and optimizer, fixed pretrained
  weights at each trial start. This is base-model continued pretraining rather
  than instruction tuning, random-init training, LoRA or a transplanted head.
- Native Qwen tokenizer, 1,024 context, 2 sequences/update (2,048 nominal tokens).
  Short full-profile confirmation uses 245,760 nominal tokens per trial.
- Frozen ORBIT-all source `3e5f3209017284634b87e851ff6201c1ae7b314a`; core SHA
  `e804674c1169740d83fc3a13225aa36bf4d16df1`. All installed package versions, exact
  source byte hashes, local launch SHA, checkpoint and corpus checksums, initial
  parameter SHA, seeds and data-index hashes, loss/gradient curves, optimizer
  times, peak VRAM, diagnostic metrics and failures retained.
- Four methods: AdamW, matched Muon, ORBIT-QK, ORBIT-all. Two learning-rate
  recipes per method, one development seed; select minimum finite validation
  loss, freeze settings, then run all four across 3 paired held-out seeds. The
  same core grid and auxiliary rates are used for Muon/QK/all. Conservative
  continued-pretraining rates are not claimed to be globally optimized.
- Fresh FineWeb-Edu sample-10BT pinned at
  `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`. Document hash split creates 12M
  train, 0.5M development validation and 0.5M held-out test tokens, using native
  Qwen tokenizer. The held-out split is independent of our continuation corpus,
  but Qwen's original pretraining data may overlap. Semantic near-duplicates
  are not removed.
- Qwen3 uses half-split rotary coordinates, so the Q/K optimizer transforms
  pack row i with row i+head_dim/2, then restore the native order. Post-Q/K RMSNorm
  moments are captured through hooks, V/O and SwiGLU metrics use the upstream
  functional geometry, and the tied embedding uses token-frequency statistics.
  Q/K normalization introduces a non-linear Jacobian not explicitly modeled
  by the moment approximation. Qwen has no learned RoPE or MoE in this variant.
  Native forward passes are not rewritten. This is an explicitly labeled
  Qwen adaptation, not an identical implementation of the old adjacent-pair geometry.
- CPU preflight includes tiny actual Qwen forwards, coordinate-pair regression
  and all optimizer smoke updates; full GPU smoke must pass before tuning.
  No claim of live model or GPU validation until the actual remote run succeeds.

## Optional monitoring

```powershell
python -m modal run scripts/modal_qwen_budget.py --action status --run-id qwen3-1b7-budget-v1
python -m modal volume get orbit-all-qwen-budget-v1 /campaigns/qwen3-1b7-budget-v1 ./qwen-results
```

The dedicated volume keeps requests, pinned snapshot/corpus assets, provenance,
budget ledger, progress every 10 updates, runs, failures, recipes and final_summary.
No full post-training model/optimizer checkpoints are stored. Failure is fail-closed;
do not launch a new run ID to bypass the ledger or stale lock. One dashboard
workspace gross cap must cover both campaigns.
