# ORBIT-all — manuscript evidence protocol (v2)

This branch is additive. The older H100 and Qwen v1 runners and persistent volumes are unmodified. No GPU work is dispatched by checking out this branch or running offline tests. A new campaign requires the latest **combined gross Modal spend**, explicit confirmation that previous campaigns are stopped and that the $40 workspace usage cap is set, and the original verified H100 archive manifest. A new run ID may never overwrite an existing request. The old archive's historical cost is not treated as the current bill. Archive and inspect old applications separately; uncommitted in-memory progress cannot be recovered.

## Running

From Windows PowerShell, check out `modal-manuscript-v2` and use the python module form. Before starting, stop any still-running old campaign through Modal (use the actual app ID, not a guessed one). Keep both old volumes. To make a local copy of the old Qwen campaign, after it has stopped:

```powershell
python -m modal volume get orbit-all-qwen-budget-v1 /campaigns/qwen3-1b7-budget-v1 .\archive-qwen-v1
```

The CPU-only renderer can extract existing committed v1 figures with no GPU training. To avoid a new CPU charge, download the campaign and render locally instead:

```powershell
python -m modal run scripts/modal_render_manuscript.py --version v1 --output qwen-v1-figures.zip
# Or after volume download: locate the downloaded folder containing campaign.json
python -m pip install matplotlib numpy
python scripts/render_manuscript.py --campaign .\archive-qwen-v1 --output .\qwen-v1-figures --version v1
```

Check the exact folder containing `request.json` and `campaign.json` in the archive; Modal CLI download directory nesting may vary. Legacy H100 evidence is preserved, but its different schema is not accepted by this Qwen renderer.

### Budgeted new run

Set a workspace gross usage cap in your Modal dashboard; stop all prior GPU campaigns, check the most recent gross spend and use the earlier verified archive manifest. **Replace 8 only if that is still the actual total.** Do not reuse the run ID for retries.

```powershell
python -m modal run --detach scripts/modal_qwen_manuscript.py --already-spent-usd 8 --archive-manifest "E:\path\to\archive_manifest.json" --workspace-budget-confirmed --prior-campaign-stopped-confirmed
```

The runner pins Qwen3-1.7B-Base, tokenizer, FineWeb-Edu revision, data and experiment source SHAs; fingerprints all bundle files, checkpoint/corpus files, library versions, Python/CUDA/GPU/driver and initial weights and sampled indices. Each phase writes evidence to the new volume `orbit-all-qwen-manuscript-v2`. CPU preflight includes real tiny GQA optimizer tests; GPU smoke must pass before scientific phases (MuonT alone may explicitly be excluded on resource/runtime failure). Tuning uses dev, confirmation uses test. Every trial starts at identical pretrained weights, with identical sampled token streams by paired seed. BF16 autocast / FP32 master parameters; TF32 matmul disabled across all methods. No LoRA. No upstream checkpoint from the old training runs is continued here.

At $8 already used, full profile has 5 synthetic smoke trials (2 updates), 10 development trials (20 updates), 10 confirmation trials (60 updates; 2 seeds), nominal 2,048 input tokens/update. The maximum first-attempt GPU worker reservation is 20,100 seconds (5.583 GPU-hours, estimated $20.10 at $3.60/hour worker rate). Add $5 CPU/build/storage/other reserve → $33.10 estimated combined including the historical $8. This is intentionally a pessimistic scheduling estimate, not guaranteed provider billing. The ledger retains full timeout reservations even on successful completion and avoids refunding estimated costs. If actual prior spend is higher the plan selects compact ($13.50 worker reservation) or pilot ($8.10 worker reservation) before seeing losses; insufficient funding aborts. The provider-side workspace cap, which the script cannot query or set, is essential; Modal may charge startup, storage, billing lag and other services. Keep the whole-workspace cap in force. Two A100-80GB workers at most, not two GPUs per trial.

MuonT uses the **official reference** from Toner (commit `90a2a6775c89aee0ccd71b8cc446788fab6853ac`, version 0.3.0). Reference exact eigendecomposition, full uncentered input Gram, half/eighth geometry, shaped decay, 10 NS iterations. FastMuonT explicitly rejects GQA, so we do not use it for Qwen or substitute a diagonal approximation. Reference cost scales poorly with matrix dimension (notably 6144-wide MLP down projections). It may time out or OOM; if so we report resource failure, omit subsequent MuonT tasks, and do not claim a MuonT loss comparison. All other methods retain their original frozen ORBIT source. Baseline auxiliary policy uses AdamW with beta (.9,.95), tied embeddings decayed, normalizations not. Shared LR grid is intentionally limited; robust large-batch Toner reproduction and thorough optimizer-specific tuning are future work. The exact native-Qwen 1.7B GPU path has not yet been tested.

## Paper figures

At successful completion (or blockage where committed row files exist), the CPU coordinator renders into `/campaigns/qwen3-1b7-manuscript-v2/manuscript_figures`.

```powershell
python -m modal volume get orbit-all-qwen-manuscript-v2 /campaigns/qwen3-1b7-manuscript-v2/manuscript_figures .\manuscript_figures
# Regenerate any time from the read-only evidence (no GPU):
python -m modal run scripts/modal_render_manuscript.py --version v2 --output qwen-v2-figures.zip
```

Outputs: vector PDF + editable-text SVG + 300-DPI PNG, CSV plotting data, neutral figure notes, full protocol and hash manifest. By design, missing/unavailable outcomes have coverage markers, not artificial loss values. No chart gets fabricated from smoke or presumed results.

- Fig. 00: scope and trial outcomes, by phase.
- Fig. 01: per-seed heldout NLL vs tokens and elapsed loop time.
- Fig. 02: paired ORBIT-all minus baseline NLL (negative is better); dots/min-max/mean, not an inferential confidence interval.
- Fig. 03: final NLL vs update-loop seconds and PyTorch peak allocated VRAM.
- Fig. 04: update time decomposition. Gram hooks are included in other update time, root calculation is included in optimizer time.
- Fig. 05: developer-set LR selection; not test curves.
- Fig. 06: sampled uncentered input Gram eigenspectrum for layer 14 at initial/final checkpoints, same first eval batch and 128 fixed token positions per seed; report layers 0/14/27 and effective rank in CSV. This is a comparable diagnostic across optimizers, not the full MuonT covariance EMA; it is not causal evidence.

The paper's central plot should be a controlled **architecture × optimizer interaction**, not just one short Qwen run. The separate `configs/manuscript_architecture_protocol.json` specifies experiments and controls; it is NOT a paid dispatch manifest. No hybrid or output-head variants are currently implemented. A future study starts with a small native ResearchLM, controls the head-count, GQA/MQA, normalization, learned RoPE and top-1 MoE factors, then adds explicit gated attention, SSM hybrid layers and output-head variants only after routing/unit tests. Include plain MHA control and attention-free negative control. For MoE compare both total vs active compute matching. Measure functional role coverage and report where a role is structurally absent. The hypothesis is *relative benefit varies with functional structure and anisotropy*, not that bigger or more complex always wins.

### Literature and rationale

- [Toner (MuonT/AdamT)](https://arxiv.org/abs/2612.47176) supplies useful examples of token/batch sweeps, input spectra, exponent sensitivity and runtime/memory plots; [official code](https://github.com/mohamad-amin/Toner/tree/90a2a6775c89aee0ccd71b8cc446788fab6853ac). Their large-batch experiments and result magnitudes cannot be assumed for this continuation run at 2,048 tokens/update.
- [MALT/MALTER](https://arxiv.org/abs/2608.05088) is the highest-priority later lightweight two-sided curvature baseline.
- [AdaMuon](https://arxiv.org/abs/2507.11005) tests element-wise adaptivity independent of functional roles; [SOAP](https://arxiv.org/abs/2409.11321) tests eigenbasis curvature; [FISMO](https://arxiv.org/abs/2601.21750) tests Fisher-structured orthogonalization. These are research candidates, not installed or tested here.
- [Fantastic Pretraining Optimizers](https://arxiv.org/abs/2509.02046) motivates equal method-specific tuning, horizon and scale transfer tests, and caution about intermediate loss.
- [Gated Attention](https://arxiv.org/abs/2505.06708) and [Jamba](https://arxiv.org/abs/2403.19887) motivate gating and attention/SSM hybrids. Their results are not predictions for ORBIT-all.

## Local validation

```powershell
python -m unittest discover -s tests -p "test_manuscript*.py" -v
```

Render tests use synthetic fixtures in temporary directories only, to verify plotting and integrity rejection, not as evidence. Actual Torch/Toner GQA integration tests run in CPU Modal preflight and the real full-model smoke is still required. The Qwen study is short-horizon continued pretraining: 60 updates (122,880 nominal tokens per confirmation seed at full profile) are insufficient to establish broad superiority, long-context benefits or convergence at large horizon. Do not present a manuscript as if these results were a large-scale independent pretraining benchmark.
