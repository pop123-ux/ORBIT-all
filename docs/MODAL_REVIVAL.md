# ORBIT-all revival: complete the frozen campaigns on Modal

This orchestration branch does not change any experiment equations, training code, protocol,
or original commit. The image checks out a detached scientific revision under /srv/orbit-all-frozen
with the Git history present (required by the original provenance checks). The orchestration
itself is outside that checkout; don't run the experiment runner from this branch's HEAD.

## Recovered state (2026-12-19)

- Production v1: commit 3e5f3209017284634b87e851ff6201c1ae7b314a; 55 tuning tasks on seed 900.
  26 unique terminal rows recovered from Drive: 24 finite, two Lion divergences (NaN), 29 absent.
  Keep divergences; never select them as winners. A prior chat reported 28, but the live files
  accessible in Drive contained 26. No held-out production confirmation rows were recovered.
- Production confirmation: seven optimizers (ORBIT-all, Moonlight-style Muon, Kimi-style MuonClip,
  AdamW, Lion, PaLM-style Adafactor and Adam), ten seeds (910–919), 900 steps each.
  Complete tuning before opening those seeds. It is secondary evidence, not the primary result.
- Original core: commit e804674c1169740d83fc3a13225aa36bf4d16df1.
  Matched tuning and dense confirmation (30 each), 48 family ablation rows,
  15 unique rows per architecture transfer, and 18 context rows recovered as merged results.
  GQA contains 16 rows representing 15 unique tasks: two different ORBIT-all seed 700 runs.
  Original analysis selected one based on row order. Preserve both; use
  scripts/audit_core_evidence.py to report both possible paired effects.
- Original long horizon: 2700 steps, seeds 800–802, Muon, ORBIT-QK and ORBIT-all;
  one row recovered, eight absent. No larger-model protocol was frozen; do not make up one
  after seeing results. MoE was a completed but inconclusive secondary experiment.
- Frozen corpus: FineWeb-Edu sample-10BT, dataset revision
  87f09149ef4734204d70ed1d046ddc9ca3f2b8f9, GPT-2 tokenizer, 50M train and 2M validation tokens.
  Two Drive copies of train.bin and val.bin were byte-identical. The guard checks their exact
  SHA-256 and manifest. Historical rows did not record corpus hashes so their use of these exact
  bytes is based on the original Drive work-directory provenance, not retroactively proved.
- All recovered terminal production and horizon rows record Tesla T4, torch 2.11.0+cu130,
  CUDA 13.0. Use that GPU and build rather than introducing a hardware confound. Other historical
  Python / NumPy / environment versions weren't recorded. Timings are descriptive across hosts;
  new containers do not reconstruct an identical Colab host.

## Run locally (PowerShell or shell)

Download the private recovery bundle supplied separately and extract it. It contains the original
token bytes and result files, kept out of this public repository.

    git clone --branch modal-revival-v1 https://github.com/pop123-ux/ORBIT-all.git
    cd ORBIT-all
    python -m pip install modal
    modal setup
    python scripts/modal_upload_recovered.py --bundle /path/to/orbit-all-recovered --dry-run
    python scripts/modal_upload_recovered.py --bundle /path/to/orbit-all-recovered

The one-time uploader uses a named persistent Volume orbit-all-revival-v1, with exact paths:

    /corpus/data/{train.bin,val.bin,manifest.json}
    /production-v1/runs/tune/<task>.json
    /core/runs/horizon/<task>.json
    /core/merged/
    /core/analysis/

It does **not** overwrite any existing remote file. If you have other valid historical rows,
keep a backup and add only distinct, validated task files into the correct namespace; no mixing
of code/protocol revisions. Do not initialize a second simultaneous launcher or mutate the corpus
while GPU workers are running. Results commit individually, so interrupted runs resume at task
boundaries. There is no mid-training checkpoint: an interrupted unfinished task restarts at step 0.

## Preflight (no scientific evidence is generated)

    python -m unittest discover -s tests -p test_modal_resume_guard.py
    python -m modal run scripts/modal_orbit_all.py --action diagnose
    python -m modal run scripts/modal_orbit_all.py --action audit
    python -m modal run scripts/modal_orbit_all.py --action horizon-audit
    modal run scripts/modal_orbit_all.py --action cpu-smoke
    modal run scripts/modal_orbit_all.py --action gpu-smoke

CPU smoke runs upstream unit tests and the seven synthetic optimizer smoke runs. GPU smoke checks
CUDA and ORBIT-all on the full model with two synthetic steps, separately saved. Neither is evidence.

Expect 26/55 terminal tune rows and 1/9 horizon, unless you recovered additional files. Any stale,
unknown, malformed, or incompatible row blocks launch. Preserve suspect files outside the active
runs directory; never delete them or silently rewrite them.

## Stage A — finish the production tuning

Start with one missing task to measure real Modal runtime. Limit is a maximum number of new tasks,
not an optimizer/step change. At most four single-T4 containers run concurrently.

    modal run --detach scripts/modal_orbit_all.py --action tune --limit 1
    modal run --detach scripts/modal_orbit_all.py --action tune --limit 28

If additional rows were found or a task failed, audit and repeat with the actual outstanding count.
Inspect failures/ if needed. No automatic exception retry; a completed mathematical divergence
is a valid terminal outcome, not a missing run.

    modal run scripts/modal_orbit_all.py --action audit
    modal run scripts/modal_orbit_all.py --action freeze
    modal volume get orbit-all-revival-v1 /production-v1/merged/tune_review.json tune_review.json

The freeze requires all 55 distinct task IDs. Both NaN tuning rows remain in the merged raw evidence.
Winner selection excludes nonfinite outcomes (the old min() could be poisoned by NaN). If all recipes
for an optimizer diverged, stop. Review every baseline's LR bracket and flagged outer-boundary
winners; if a bracket is clearly inadequate, stop and predefine a new protocol before confirmation,
rather than stretching a grid after looking at held-out seeds. The flag is not an automatic rule
to tune until ORBIT-all wins. Never replace frozen winners after seeing confirm outcomes.

## Stage B — held-out production benchmark

Only after reviewing tuning and deciding the frozen v1 comparison is defensible:

    modal run --detach scripts/modal_orbit_all.py --action confirm --limit 1 --approve-confirmation
    modal run --detach scripts/modal_orbit_all.py --action confirm --limit 69 --approve-confirmation
    modal run scripts/modal_orbit_all.py --action audit --phase confirm
    modal run scripts/modal_orbit_all.py --action report

A report requires all 70 task identities, exact frozen recipes and consistent provenance.
If any confirm run diverges, retain its terminal row and report divergent task identities rather than
silently dropping it or calculating a misleading complete-pair ranking.
The normal report contains paired deltas, Student-t confidence intervals, wins, loss, time,
memory and optimizer provenance, using the original reporter.

## Stage C — finish the core 2700-step horizon

Run separately, not concurrently with production calls unless explicitly budgeting both.

    modal run --detach scripts/modal_orbit_all.py --action horizon --limit 1
    modal run --detach scripts/modal_orbit_all.py --action horizon --limit 7
    modal run scripts/modal_orbit_all.py --action horizon-audit
    modal run scripts/modal_orbit_all.py --action horizon-report

Only after all nine runs are present does the original analyzer report the two paired differences.
Three pairs are a modest descriptive transfer test, not a second high-powered primary claim.

## Retrieve outputs and inspect core evidence

    modal volume get orbit-all-revival-v1 /production-v1 ./production-results
    modal volume get orbit-all-revival-v1 /core ./core-results
    python scripts/audit_core_evidence.py --core ./core-results --out core-evidence-audit.json

Back up the volume before changing anything. Don't publish only wins: the MoE null result,
divergences, GQA duplicate sensitivity, wall-time overhead and every held-out paired observation
belong in the eventual report. Larger-model scaling and production model superiority remain
unproven; there is no need to change the frozen protocols to finish the planned experiments.

## Budget and validation

The historical medians suggest about 4.1 T4-GPU hours for remaining tuning, 11.3 for confirmation,
and ~6.2 for eight horizon runs at the observed 2700-step duration. These are estimates, not
reserved time or spend limits; cold starts, data hashing, CPU time, failures and current Modal
billing can add overhead. Check your credits/billing before submitting batches. The script does
not automatically submit a full campaign: explicit per-call --limit is required to scale beyond
one task. Four containers limit concurrency, not total billing.

The recovery guard was tested locally against the exact protocol JSON, actual recovered rows,
corpus hashes, and the original frozen recipes. No Modal account or GPU execution was used while
building this branch; remote image availability, installation and actual execution have to pass
the staged preflight. If the matching Torch wheel / T4 isn't available, stop rather than
silently accepting a new hardware/software environment.
