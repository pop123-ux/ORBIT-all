# Fresh ORBIT study

Use a clean checkout of orbit-fresh-v3. The launch uses no previous archive, checkpoint, result, model weights, or cached volume. Existing cloud resources remain untouched. Each invocation gets a new directory in orbit-fresh-v3. Only launch once. It regenerates FineWeb-Edu tokens with GPT-2 and initializes every model from scratch. No intermediate weights or optimizer states are saved. It retains corpus, source fingerprints, runtime versions, outcomes and figures for this study.

## Windows PowerShell

    python -m pip install modal==1.7.1
    python -m modal billing report --for "this month" --show-resources
    $prior = Read-Host "Verified total prior ORBIT gross USD across billing periods"
    python -m modal run --detach scripts/modal_fresh.py --prior $prior --launch --cap-confirmed

Only supply --cap-confirmed after setting the workspace gross usage limit to allow at most the remaining $40 minus prior ORBIT cost above current workspace usage. Account for billing-cycle reset, credits and unrelated jobs. Do not span the reset without adjusting limits. This CLI cannot set or verify provider billing. One A100-80GB, 3 hour execution timeout, 170 minute internal deadline, $4 per worker hour planning rate and $5 reserve, refuses prior above $23. Estimates exclude unrelated activity and are not guarantees. --prior requires a number with decimal point if needed, no currency symbol. A failed trial or interruption can leave partial results. Recalculate spend before any new launch. The coordinator lock prevents concurrent campaigns, and the per-run GPU lock prevents repeat study execution. If a hard kill leaves an active lock, check for active workers before clearing that key in Modal.

    python -m modal volume ls orbit-fresh-v3
    $run = Read-Host "Exact fresh-... directory name printed by launch"
    New-Item -ItemType Directory -Path $run
    python -m modal volume get orbit-fresh-v3 "/$run" ".\$run"

## Interpretation

All 140 trial slots are planned, subject to time. Dense control has 6 layers, width 384, 8 heads, 1024 FFN, 256 context, tied GPT-2 vocabulary. Batch 2 (512 input tokens). CPU preflight includes exact original vs fast update checks and tiny official MuonT. GPU smoke uses real data. The fixed scale screen uses 64 updates per method. Development tuning uses 96 updates per candidate with scales 1 and 4 for each of six finalists. Base matrix and auxiliary LR 0.008 and 0.0036, decay .006, AdamW .0006 and .1. MuonT uses the official reference with its own NS rule, and the same limited matrix grid. Short warmup with cosine decay. Dense validation winner within each method is frozen for all test runs. Three new seeds, 192 updates each. This estimates short-horizon recipe transfer. The small test sample and two-rate grid limit inference. Do not claim general superiority.

The five transfer variants use GQA 8/2, QK norm, alternating attention and gated causal convolution, four-head MHA, or top-1 four-expert MoE. Models differ in parameters and FLOPs. Compare within architecture and use paired.csv for the interaction with dense. No SSM, MLA or Qwen training here. Test curves are reporting only. Missing trials are excluded from pair plots. Inspect status.json and figures/coverage.json before interpreting output.

Fast variants defer diagnostics transfers. Pre and sandwich change QK only relative to full ORBIT. Adaptive gates use joint correction size and warmup. Trust caps relative correction at .25 in a QK block metric or Euclidean norm for other roles. This is a local proxy, not a proven bound on model outputs. V2 combines adaptive and trust with sampled stats every four updates, cached QK factors and ordinary AdamW on the tied embedding. Pre/sandwich remain separate hypotheses. No learned cross-family controller, fused GPU kernels, or invariance guarantee. CPU integration test scripts/check_fresh.py uses random tokens and two steps per cell, requires torch and pinned toner-optim from the Modal image. The cloud preflight runs the shorter numerical checks.
