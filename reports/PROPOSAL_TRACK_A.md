# Track A — Experiment Proposal

> This proposal sets out the hypotheses and selection criteria for Experiments 1–2. The [experiment ledger](#experiment-ledger) reports measured outcomes and costs. The [full-scale report](../final_3b/REPORT.md) covers Hubble, Hubble ISO and Webb.

- **Team / authors:** MiniPLE Track A team
- **Primary track (A/B/C/D/E/F; specify D objective or F starting condition):** **Track A — Quality at equal tokens** (lower fixed held-out full-vocabulary next-token cross-entropy at the exact `2,999,910,400`-token budget, starting from random weights).
- **One-sentence research question:** Starting from random initialization (`seed = 1337`) on the canonical Ultra-FineWeb 3B corpus, can a controlled combination of optimization refinements (elevated Muon/AdamW peak learning rates and curved WSD cooldown schedules) and parameter-budget-compliant architectural modifications (post-SDPA Gated Attention $G_1$, cross-layer Value Residual / `x0` residual pathways, and legal MLP width expansion up to `d_ff = 3696`) achieve strictly lower frozen full-vocabulary next-token validation cross-entropy than the supplied 3B MiniPLE control (`3.0082439556717873`) at the exact same token exposure (`2,999,910,400` predicted tokens)?
- **Hypothesis and mechanism:**
  Our research program proceeds in four sequential, evidence-driven stages where each stage's empirical outcome directly determines the next (see **Section 1: Complete Line of Thought & Evolution of the Experimental Plan** below for the full mechanistic derivation):
  1. **Experiment 1 (Architecture — Gated Attention $G_1$, Qiu et al., arXiv:2505.06708):** Replacing MiniPLE's `144` learned zero-value attention sinks with a post-SDPA, query-dependent elementwise sigmoid gate $Y_t \odot \sigma(h_t W_g)$ introduces non-linearity between $W_V$ and $W_O$ and input-dependent attention sparsity. *Outcome (measured at 300M, `1.0×` LR):* Falsified at iso-parameter (`+0.0092` nats worse when trimming `d_ff: 3072 → 2816`) and neutral at full MLP (`+0.0006` nats tie at `+4.03%` parameters), demonstrating that MiniPLE's existing `144` sinks + QK-Norm already mitigate sink pathology while MLP width is strongly load-bearing.
  2. **Experiment 1B (Optimization × Architecture — `1.5×` Peak LR):** Because MiniPLE combines QK-Norm with Moonlight-scaled Newton-Schulz Muon orthogonalization on all hidden matrices, default learning rates (`AdamW 6e-4 / Muon 8e-4`) may under-drive learning. Raising peak LRs by `1.5×` (`9e-4 / 1.2e-3`, preserving the `4/3` ratio) tests both (a) whether stock MiniPLE benefits directly from higher LR and (b) whether $G_1$ unlocks greater stability/gain at elevated LR. *Outcome (measured at 300M):* Stock Control improves by **`-0.0615` nats** (`3.5070 → 3.4455`, perplexity `33.35 → 31.36`) at **zero extra parameters**, zero FP16 skips, and *lower* final gradient norm (`0.170` vs `0.209`). The matched `v3_lr15x_g1_2A` arm (`+4.03%` params) completes at **`3.443005`** (`ppl 31.28`, only `-0.0025` nats over `v3_lr15x_control`), confirming that 96% of the gain comes from elevated LR alone.
  3. **Experiment 2 — Phase A (Four Orthogonal Single-Factor Ablation Families over the `1.5×` Working Baseline `3.4455`, 8 Isolated 300M Pilots):** Holding `1.5×` LR (`9e-4 / 1.2e-3`) as our calibrated working pilot baseline so every mechanism is tested in the competitive optimization regime (while preserving the immutable `1.0×` Control as the formal Track A reference), we isolate four orthogonal levers:
     - **Family 1 — WSD Cooldown Geometry (`1 - sqrt(t)` and `cosine` vs `linear`, Hägele et al., arXiv:2405.18392):** Curving the 30% cooldown schedule decays the high `1.5×` LR more smoothly in the critical early-cooldown transition (for `sqrt`) or avoids the abrupt linear slope at the onset of decay (for `cosine`). Tested via **exact Stage-1 branching** from `runs/pilot_300m_v3_lr15x_control/stage1_end.pt` (`step = 1282`), which is mathematically bit-for-bit equivalent to training from step 0 because `wsd_lr()` is identical over `[0, stage1_steps)`.
     - **Family 2 — Peak LR Ceiling & Optimizer Decoupling (`2.0×` symmetric `1.2e-3 / 1.6e-3` AND asymmetric `9e-4 / 1.8e-3`):** Tests whether the Muon orthogonalized hidden-matrix group can sustain even higher LR (`1.8e-3`, `2.25×` stock) independently of the AdamW embedding/PLE/norm group (`9e-4`), versus pushing both groups symmetrically to `2.0×`.
     - **Family 3 — Zero-Overhead Cross-Layer Residual Pathways (`--value-residual` ResFormer, arXiv:2410.17897, `+34` scalars AND `--x0-residual` modded-nanoGPT, `+36` scalars, tested separately):** Alleviates deep-layer value rank collapse (blending layer-0 $V^{(0)}$ into layers `1..17` via learned per-KV-head sigmoid gates) and residual-stream drift from input embeddings $x_0$ (via identity-initialized per-layer affine skip scalars `x_resid_scale=1.0`, `x0_resid_scale=0.0`), both automatically routed to AdamW with `weight_decay = 0.0`.
     - **Family 4 — Legal MLP Capacity Scaling (`d_ff = 3648` at `+9.06%` AND `d_ff = 3696` at `+9.81%`):** Because Exp 1 showed MiniPLE is highly sensitive to MLP width (`-256` neurons cost `+0.0086` nats), expanding ReLU² MLP capacity right up to the Track A `+10%` parameter ceiling (`161,145,617` unique parameters) tests how much quality gain is available from dense FFN capacity without violating the size band (noting that `d_ff = 3712` would equal `161,241,616`, exceeding the cap by `95,999` parameters and is therefore explicitly excluded and unit-tested as illegal).
  4. **Experiment 2 — Phase B and full-scale training.** We select the best stable candidate in each family if it reduces CE by at least 5 mN relative to `v3_lr15x_control`. The combined pilot pairs the symmetric `2.0×` learning rate with `--x0-residual` and `d_ff = 3696`. It scores `3.390537` CE at 300M. At 3B, Hubble scores `2.956198` and Hubble ISO scores `2.978672` with the original FFN width.
- **Primary metric and exact success criterion:**
  - **Primary metric:** Mean full-vocabulary ordinary next-token cross-entropy (in nats) over the first `128 × 2048 = 262,144` targets of the frozen validation file `baselines/validation/val_l2.bin` (`SHA256: cd9b0e5cbf20e45922905d249a1dfe397d66abe886aa622d2632eaeb604e81a8`), verified independently with `scripts/evaluate_loss.py`.
  - **Pilot screening criterion (300M tokens):** Beat our working baseline `pilot_300m_v3_lr15x_control` (`3.4455`) by at least **`-0.005` nats** (and beat our local `1.0×` FP16 control `3.5070` by `> 0.065` nats) with `0` training instability. A change yielding `> -0.003` nats is treated as noise/null and rejected to preserve architectural parsimony.
  - **Final Track A success criterion (3B tokens):** Strictly **`CE < 3.0082439556717873`** at the exact `2,999,910,400`-token checkpoint, corroborated by `scripts/evaluate_loss.py`, plus full zero-shot 4-task evaluation (`scripts/evaluate.py` without `--limit`: HellaSwag `acc_norm`, PIQA `acc`, ARC-Easy `acc`, ARC-Challenge `acc_norm`) to confirm general capability rather than validation overfitting.
- **Control and treatment (what changes, what is held fixed):**
  - **Held strictly fixed across every control, treatment, and ablation:**
    - Canonical pretokenized corpus `data/ultrafineweb_3b/` (`6/6` SHA256 match against `baselines/3b/data.sha256`).
    - Frozen nanochat tokenizer (`32,768` vocab) and frozen `val_l2.bin` (`128 × 2048`).
    - Random initialization `seed = 1337`.
    - Exact effective batch size `163,840` tokens/update (`20 × 4 × 2048`), logical source order (`100% L2 → 75/12.5/12.5 → 50/25/25`), and exact PR #360 sampled-softmax candidate sets (preserved bit-for-bit on 8 GB VRAM via `--physical-micro-batch 5`, logical `20×4` / physical `5×16`).
    - Precision & kernels on the local RTX 2070 workstation: FP16 autocast + `GradScaler` + fixed Liger fused cross-entropy (`reduction="sum", accum_dtype=torch.float32` divided by `BT`), SDPA attention, `torch.compile(mode="default")`.
    - The Experiments 1–2 design specifies no replay, auxiliary losses or external teacher data.
  - **Changed (strictly one factor per pilot run):**
    - Exp 1: `use_attention_sink`, `attn_gate`, `d_ff` (`2816` vs `3072`).
    - Exp 1B: `--lr` and `--muon-lr` (`1.5×`).
    - Exp 2 Phase A (8 isolated runs against `v3_lr15x_control`): (1) `--cooldown-schedule sqrt`, (2) `--cooldown-schedule cosine`, (3) `--lr 1.2e-3 --muon-lr 1.6e-3`, (4) `--lr 9e-4 --muon-lr 1.8e-3`, (5) `--value-residual`, (6) `--x0-residual`, (7) `--d-ff 3648`, (8) `--d-ff 3696`.
- **Parameters: total / trainable / active / auxiliary; expected peak VRAM:**
  All models are dense (100% parameters active per token; `0` auxiliary heads; `0` frozen weights; tied token embedding/LM head counted once). Every candidate sits strictly inside the Track A ±10% band **`[131,846,415, 161,145,617]`**:

  | Configuration | Unique Total | Trainable | Active / Token | Auxiliary | Deployed | Δ vs `146,496,016` | Within ±10%? | Expected / Measured Peak VRAM (RTX 2070) |
  |---|---:|---:|---:|---:|---:|---:|---|---:|
  | Control (`d_ff=3072`, 144 sinks) | `146,496,016` | `146,496,016` | `146,496,016` | `0` | `146,496,016` | `0.00%` | Yes (exact ref) | `6.47 / 6.50 GiB` *(measured, 4 MLP ckpt)* |
  | `G1-2B` (`d_ff=2816`, no sink, elem gate) | `146,495,872` | `146,495,872` | `146,495,872` | `0` | `146,495,872` | `-0.0001%` | Yes | `6.69 / 6.72 GiB` *(measured, 4 MLP ckpt)* |
  | `G1-2A` (`d_ff=3072`, no sink, elem gate) | `152,394,112` | `152,394,112` | `152,394,112` | `0` | `152,394,112` | `+4.03%` | Yes | `6.54 / 6.56 GiB` *(measured, 6 MLP ckpt)* |
  | `v4_cooldown_sqrt` / `cosine` / `lr20x` / `lr_asym` | `146,496,016` | `146,496,016` | `146,496,016` | `0` | `146,496,016` | `0.00%` | Yes | `6.47 / 6.50–6.52 GiB` *(measured, 4 MLP ckpt)* |
  | `v4_value_residual` (`+34` scalars) | `146,496,050` | `146,496,050` | `146,496,050` | `0` | `146,496,050` | `+0.00002%` | Yes | `6.12 / 6.14 GiB` *(measured, 6 MLP ckpt)* |
  | `v4_x0_residual` (`+36` scalars) | `146,496,052` | `146,496,052` | `146,496,052` | `0` | `146,496,052` | `+0.00002%` | Yes | `6.32 / 6.34 GiB` *(measured, 6 MLP ckpt)* |
  | `v4_dff3648` (`d_ff=3648`, mult of 64) | `159,767,056` | `159,767,056` | `159,767,056` | `0` | `159,767,056` | `+9.06%` | Yes (`1.38M` margin) | `5.74 / 5.77 GiB` *(measured, 10 MLP ckpt)* |
  | `v4_dff3696` (`d_ff=3696`, mult of 16) | `160,872,976` | `160,872,976` | `160,872,976` | `0` | `160,872,976` | `+9.81%` | Yes (`272k` margin) | `5.77 / 5.81 GiB` *(measured, 10 MLP ckpt)* |
  | *Rejected: `d_ff=3712`* | *`161,241,616`* | — | — | — | — | *`+10.07%`* | **NO (+95,999 over cap)** | *Explicitly excluded* |

- **Starting seed or checkpoint SHA256 and inherited training budget:**
  - Every full training run starts from random initialization with **`seed = 1337`**, `base_checkpoint_sha256 = null`, `inherited_training_tokens = 0`.
  - For the two Phase A cooldown-branch ablations (`pilot_300m_v4_cooldown_sqrt` and `pilot_300m_v4_cooldown_cosine`), we resume from our own scratch-trained Stage-1 checkpoint `runs/pilot_300m_v3_lr15x_control/stage1_end.pt` at step `1282` (`210,042,880` scratch tokens from `seed = 1337`), inheriting zero external/pretrained tokens and completing the exact `300,154,880` total scratch-token trajectory.
- **Data sources/revisions, tokenizer, splits, mixture, planned repeat exposure:**
  - `openbmb/Ultra-FineWeb` (revision `02c85641e3d19a854be2e09139c25adaa9518063`, split `en`, L2 stage-1 and L2 decay stream).
  - `openbmb/Ultra-FineWeb-L3` (revision `bc3b1ba986fcaef6871b9790a413b16267c2de0f`, configs `Ultra-FineWeb-L3-en-QA-Synthetic` and `Ultra-FineWeb-L3-en-Multi-Style-Synthetic`).
  - Frozen tokenizer: `baselines/validation/tokenizer.json` (`32,768` vocab, `SHA256: 78025606dd6a505cd74f4b187866bf5540ee83239131aa2f1ddefdfd2e104272`).
  - Document-disjoint splits (`split_documents_across_output_files=false`), verified `6/6` SHA256 against `baselines/3b/data.sha256`.
  - Mixture schedule: 100% L2 (`0%–50%` of tokens) → 75% L2 / 12.5% QA / 12.5% Style (`50%–70%`) → 50% L2 / 25% QA / 25% Style (`70%–100%`, full softmax).
  - **Token accounting.** The plan allows no replay. Completed pilots retain `300,154,880` targets and full runs retain `2,999,910,400`. Hubble and Hubble ISO meet the exact exposure budget. [Webb](../README.md#webb-restart-and-token-accounting) repeats `10,321,920` exposures (`+0.344%`). The [Experiment 4 ledger](../esperimento_4/results/ledger.md) records at least `341` repeated pilot steps (`55,869,440` exposures).
- **Training token budget, evaluation grid, learning-rate schedule:**
  - **300M screening pilots (`--allow-pilot-subset`):** Exact `300,154,880` predicted tokens (`1,832` optimizer steps = `916` L2 + `366` stable mix + `550` cooldown decay; `warmup = 5,000,000` tokens = `31` steps; evaluation every `125` steps = `20,480,000` tokens plus exact final step `1,832`; `save_interval = 250`).
  - **Final 3B Track A run:** Exact `2,999,910,400` predicted tokens (`18,310` optimizer steps = `9,155` L2 + `3,662` stable mix + `5,493` cooldown decay; `warmup = 10,000,000` tokens = `62` steps; evaluation every `250` steps = `40,960,000` tokens plus exact final step `18,310`; `save_interval = 1,000`).
  - **LR schedules tested:** WSD (Warmup → Stable → Decay to `0.0`) with `--cooldown-schedule {linear, sqrt, cosine}` across peak LRs `(6e-4, 8e-4)`, `(9e-4, 1.2e-3)`, `(1.2e-3, 1.6e-3)`, and `(9e-4, 1.8e-3)`.
- **Hardware and GPU-hours**
  - **Pilot hardware.** Experiments 1–2 Phase A and Experiment 4 use an RTX 2070 with FP16 for screening. The additional Experiment 1 baseline and Experiment 2 Phase B use an RTX 3070 Ti. In [Experiment 3](../esperimento_3/README.md), hard MTP uses the RTX 2070 in FP16 and the other three candidates use the RTX 3070 Ti in BF16.
  - **Compute by experiment** ([run logs](gpu_hours.csv), [accounting method](README.md#compute-accounting))
    - One-time CPU/network data prep: `1.558 h` (`5,609 s`, complete; excluded from GPU-hour totals).
    - Experiment 1 (smokes, pre-fix failures, 100-step sanity, `v2` pilots on RTX 2070 = `18.16` h, plus `pilot_baseline_300m_rtx3070ti` = `2.06` h): **`20.22` GPU-hours**.
    - Experiment 1B (`v3_lr15x_control` `3.27` h + `v3_lr15x_g1_2A` `3.47` h, RTX 2070): **`6.74` GPU-hours**.
    - Experiment 2 Phase A (8 isolated RTX 2070 runs: `2 × 1.13 h` cooldown branches via Stage-1 branching + `4 × 3.27–3.39 h` standard width + `2 × 3.84–3.85 h` wide MLP): **`23.26` GPU-hours** (original plan estimate: `~22.3` GPU-hours).
    - Experiment 2 Phase B (`pilot_300m_v5_combined`, RTX 3070 Ti BF16): **`2.51` GPU-hours**.
    - Experiment 3 uses `12.07` GPU-hours across four candidates. Experiment 4 uses `155.02` GPU-hours across 26 completed pilots and a compiler abort. A separate configuration error produces no training events.
    - The three final RTX 3090 BF16 runs use **`42.55` training GPU-hours**. Hubble accounts for `12.04`, Hubble ISO for `11.35` and Webb for `19.16`. Evaluation and plotting add approximately `0.22` GPU-hours.
    - The campaign totals **`262.35` training GPU-hours** and approximately **`262.57` GPU-hours** including evaluation and plotting. Totals combine devices without speed normalization.
- **Pilot, correctness check, and ablation:**
  - **Static & artifact checks:** `scripts/check_starter.py` and `scripts/verify_artifacts.py --checkpoints none` must pass before any run.
  - **Automated unit & CUDA correctness suite (`tests/`):** Experiment 2 adds `tests/test_exp2_features.py` alongside `test_evaluate_loss.py`, `test_physical_chunking.py`, and `test_gated_attention.py` (`99` tests at Experiment 2 launch), verifying:
    1. Exact parameter counts for `value_residual` (`+34`), `x0_residual` (`+36`), `d_ff=3648` (`159,767,056`), `d_ff=3696` (`160,872,976`), and verifying `d_ff=3712` exceeds the `+10%` cap.
    2. Backward compatibility of stock v2 checkpoints with default `use_value_residual=False, use_x0_residual=False`.
    3. Exact bit-for-bit initialization identity of `--x0-residual` at step 0 (`x_resid_scale=1.0`, `x0_resid_scale=0.0`).
    4. Strict causal invariance under future-token perturbations for both `--value-residual` and `--x0-residual` (CPU & CUDA).
    5. Exact equivalence of `grad_ckpt_mode="block"` and `grad_ckpt_mode="mlp"` with `--value-residual` and `--x0-residual` (gradients on `v_res_logit`, `x_resid_scale`, `x0_resid_scale`, and all weights).
    6. CUDA `torch.compile` + `MuonAdamW` parameter routing (`v_res_logit` & `x0` scales routed to AdamW with `weight_decay=0.0`, expanded `d_ff` matrices routed to Muon) and finite loss descent.
    7. Exact closed-form values and monotonicity of `wsd_lr()` for `linear`, `sqrt`, and `cosine` (identical on `[0, stage1_steps)`, `1.0` at `stage1_steps`, `0.0` at `total_steps - 1`).
    8. Resume safety guards: rejecting mismatched `use_value_residual` / `use_x0_residual` / `cooldown_schedule` without `--allow-cooldown-branch`, rejecting `--allow-cooldown-branch` past `stage1_steps`, and allowing clean branching at `step == stage1_steps`.
- **Stopping conditions and target-checkpoint saving:**
  - Automatic fail-fast if forward loss is non-finite (`NaN`/`Inf`) or if FP16 `GradScaler` encounters `≥ 10` consecutive skipped steps.
  - Fault-tolerant queue (`scripts/run_exp2_phase_a_queue.sh`): if any single Phase A run diverges or OOMs (e.g., `2.0×` LR instability), its log and checkpoints are preserved intact and the queue continues automatically to the remaining isolated ablations.
  - Atomic saves of `latest.pt`, `mix_start.pt`, `stage1_end.pt`, and `final_l3_mix.pt`; post-run `scripts/evaluate_loss.py` writes `validation.json` and `loss_plots.py` renders curves.
  - **Planned promotion gate to 3B:** Launch a full 3B run only if `v5_combined` beats `v3_lr15x_control` (`3.4455`) cleanly with zero stability warnings and verified parameter compliance. *Outcome:* `v5_combined` cleared the gate at `3.390537` CE (`0` skips) and advanced to 3B training on `1× RTX 3090`.
- **Final evaluation / untouched test plan:**
  - Independent full-vocabulary frozen CE evaluation via `scripts/evaluate_loss.py` (`val_l2.bin`, `262,144` targets, disclosing exact dtype/batch size/backend; cross-checking against matched batch size where VRAM allows).
  - Full zero-shot 4-task benchmark evaluation via `scripts/evaluate.py` **without `--limit`**: HellaSwag (`acc_norm`), PIQA (`acc`), ARC-Easy (`acc`), ARC-Challenge (`acc_norm`), reporting both raw and normalized accuracy where available.
  - All claims remain explicitly labelled as **development-set results** on `val_l2.bin` unless/until an instructor-held-out test set is evaluated.
- **Primary references and code revisions:**
  - MiniPLE assignment starter v1.1.0 (`baselines/3b/reference.json` commit `ab78ea34b49edc000e8dc05128857ce6b036c721`; PR #360 sampled softmax; MuonAdamW v1).
  - Qiu et al. (NeurIPS 2025), *Gated Attention for Large Language Models: Non-linearity, Sparsity, and Attention-Sink-Free*, [arXiv:2505.06708](https://arxiv.org/abs/2505.06708).
  - Jordan et al. (2024) & Liu et al. (2025), *Muon* & *Muon is Scalable for LLM Training (Moonlight)*, [arXiv:2502.16982](https://arxiv.org/abs/2502.16982).
  - Hägele et al. (2024), *Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations* (WSD `1 - sqrt(t)` cooldown), [arXiv:2405.18392](https://arxiv.org/abs/2405.18392).
  - Zhou et al. (2024), *Value Residual Learning for Alleviating Attention Concentration in Transformers (ResFormer)*, [arXiv:2410.17897](https://arxiv.org/abs/2410.17897).
  - Keller Jordan et al., *Modded-NanoGPT* (`x0` residual skip concept — studied strictly as a single isolated mechanism, explicitly excluding out-of-budget n-gram tables and H100-only kernels per `docs/READING.md` §2).
- **Known risks or uncertainties:**
  1. **300M → 3B Horizon Transfer Risk (Critical):** Shorter horizons (`1,832` steps) often prefer higher peak LR than `10×` longer horizons (`18,310` steps), so 300M peak LR choices require stability checks at 3B rather than assuming direct transfer. In the completed 3B runs, `2.0×` LR transferred stably for **Hubble** and **Hubble ISO** (`0` skips), and `2.5×` LR was used in the later Experiment 4 run **Webb**.
  2. **Single-Seed Variance (`seed = 1337`):** All 300M pilots and final 3B runs use single seed `1337`; small deltas (`< 0.003` nats) cannot be separated from run-to-run noise and are therefore rejected rather than over-interpreted.
  3. **Hardware & Precision Difference vs Supplied 3090 Control:** Local Experiment 1–2 Phase A pilots ran on an 8 GB Turing RTX 2070 (`FP16 + GradScaler + fixed Liger sum/BT + SDPA`), whereas the supplied 3B reference ran on a 24 GB Ampere RTX 3090 (`BF16 + FlashAttention-2 + stock Liger`). Experiment 2 Phase B (`v5_combined`) ran on an RTX 3070 Ti (`BF16`), and all three final 3B runs ran on `1× RTX 3090` (`BF16 + FlashAttention-2 + Liger`), matching the supplied 3B precision stack.
  4. **VRAM Margin on Wide MLP (`d_ff = 3648 / 3696`):** Wider FFN activations increase peak memory; the plan mitigated this with MLP gradient checkpointing (`--grad-ckpt-layers 8` planned; `10` layers used in Phase A on RTX 2070, measuring `5.74–5.81 GiB` peak VRAM).

---

## Section 1: Complete Line of Thought & Evolution of the Experimental Plan

This section documents *how* we arrived at the Experiment 2 design — recording every engineering diagnosis, every negative result, every methodological pivot, and the exact causal reasoning linking one decision to the next (as required by `docs/DELIVERABLES.md` and `docs/READING.md` §9).

### 1.1 Starting Point: Anatomy of MiniPLE and Hardware Constraints (Phase 0)

Before modifying a single hyperparameter or layer, we audited `model.py`, `train.py`, `muon.py`, `attention_sinks.py`, and `sampled_softmax.py` to understand what makes MiniPLE different from a vanilla GPT-2/Llama baseline:
- **Hybrid Local/Global Attention (`18` layers, `GGLLLGLLLGLLLGLLLG`):** `12` sliding-window local layers (`W = 256`, RoPE) and `6` global layers (NoPE), with `8Q / 2KV` GQA (`head_dim = 64`), **QK-Norm** (`RMSNorm` on Q and K), and **`144` learned zero-value attention sinks** (1 scalar per query head per layer).
- **Per-Layer Embeddings (`ple_dim = 64`):** Token-conditioned low-rank gated residual injections (`32,768 × 18 × 64` table) mixed into every block after the ReLU² MLP (`d_ff = 3072`).
- **Hybrid Optimizer (`MuonAdamW`):** All 2D hidden matrices (QKV split per Q/K/V, output projection, MLP `fc1/fc2`, PLE projections) receive 5-step quintic Newton-Schulz orthogonalized Nesterov updates with Moonlight scaling `0.2 * sqrt(max(shape))` (`muon_lr = 8e-4`, `wd = 0.1`); embeddings, RMSNorms, and 1D scalars receive fused AdamW (`lr = 6e-4`, `wd = 0.0`).
- **PR #360 Sampled Softmax + WSD Schedule:** Stage 1 (`70%` of tokens) uses sampled softmax over active/recent/random candidates, switching to exact full-vocabulary softmax during the `30%` linear cooldown decay while shifting the data mixture from `100% L2 → 75/12.5/12.5 → 50/25/25`.

**Hardware adaptation without breaking protocol parity:** Our local RTX 2070 has `8 GB` VRAM (`7.60 GiB` usable) and Turing `sm_75` (no native BF16 Tensor Cores, no FlashAttention-2). Naive microbatch reduction (`20×4 → 10×8`) would violate `docs/PROTOCOL.md` ("changing `20×4` to `10×8` changes which source examples share an optimizer update") and alter PR #360 sampled-softmax candidate sets. We therefore implemented **logical `20×4` / physical `5×16` sub-chunking (`--physical-micro-batch 5`)**: each logical microbatch of 20 sequences is sampled once from the exact same data source and candidate set, then evaluated in 4 physical sub-chunks of 5 sequences whose gradients accumulate identically. Combined with selective MLP-only gradient checkpointing (`--grad-ckpt-mode mlp`), this fits cleanly under `6.50 GiB` while preserving bit-for-bit logical batch & data-order parity.

### 1.2 The Scientific Detour: Discovering & Fixing the Stock Liger FP16 Underflow Bug

When we launched our first overnight 300M pilots on RTX 2070 FP16, all three runs (`control`, `g1_2B`, `g1_2A`) silently diverged after ~step 60 to validation CE `19.26–20.09` — **with `0` FP16 `GradScaler` skipped steps**. Rather than blaming the model or tweaking learning rates blindly, we investigated the exact gradient numerics and uncovered a subtle upstream bug in `liger-kernel==0.8.4`:
- `LigerFusedLinearCrossEntropyLoss(reduction="mean")` computes the softmax gradient `(p_v - 1{v=y}) / (B*T)` **in FP16 inside `forward()`** *before* PyTorch's `GradScaler(65536)` scales the loss.
- At our real microbatch scale (`BT = 5 × 2048 = 10,240`, `V = 10,240..32,768`), typical negative-class gradients are `p_v / BT ≈ 1 / (10,240 × 10,240) ≈ 9.5 × 10^-9`, which is **below the FP16 subnormal minimum (`5.96 × 10^-8`)**.
- Consequently, `94.6%` of negative-class probability mass rounded to exact `0.0` in FP16 (`sum_err = 7.21` instead of `0.0`), leaving only the positive-class `-1/BT` term intact — an uncancelled gradient bias that pushed all logits toward $+\infty$ until softmax saturated, without ever producing a `NaN` or `Inf` to trigger `GradScaler`.
- **Surgical fix (`model.py`):** Switch Liger to `reduction="sum", accum_dtype=torch.float32` and divide the scalar loss by `hidden.size(0)` *outside* the kernel (plus keeping sampled-softmax weights in FP32 under FP16+Liger). Because the kernel no longer divides by `10,240` in FP16, `p_v` stays well inside normal FP16 range (`~1e-4`), cutting negative-class gradient error by **`12,300×`** (`94.6% → 0.0077%`) with zero throughput loss. We locked this fix with a permanent real-scale CUDA regression test (`test_cuda_fp16_liger_real_scale_no_negative_class_underflow`), verified recovery in a 100-step sanity check (`6.2921`, `0` skips), and re-ran all pilots cleanly (`v2`).

### 1.3 Experiment 1 (`G1` Gated Attention) — What an Informative Negative Result Taught Us

With clean FP16 numerics verified, we ran our first controlled architectural experiment (`v2` series, `300,154,880` tokens, `1.0×` LR `6e-4 / 8e-4`):
- **`pilot_300m_v2_control`** (`146,496,016` params, `d_ff=3072`, 144 sinks): **`3.506998`**
- **`pilot_300m_v2_g1_2B_isoparam`** (`146,495,872` params, `d_ff=2816`, no sink, elementwise $G_1$): **`3.516203`** (**`+0.0092` worse**)
- **`pilot_300m_v2_g1_2A_fullmlp`** (`152,394,112` params, `d_ff=3072`, `+4.03%`, no sink, elementwise $G_1$): **`3.507568`** (**`+0.0006` statistical tie**)

**Why did this happen? Two crucial insights emerged directly from the `2B` vs `2A` ablation:**
1. **MiniPLE is NOT a vanilla sink-prone Transformer:** In Qiu et al. (arXiv:2505.06708), $G_1$ dramatically outperforms vanilla GPT/Llama architectures that lack sinks and waste attention mass on the BOS token. MiniPLE *already* possesses `144` explicit learned zero-value attention sinks (`attention_sinks.py`) plus **QK-Norm** across all 18 layers. Removing the sinks and paying `5.9M` parameters for a post-SDPA gate merely broke even (`3.5076` vs `3.5070`) at `1.0×` LR.
2. **MLP width (`d_ff`) is load-bearing in MiniPLE:** Comparing `G1-2B` (`d_ff=2816`) against `G1-2A` (`d_ff=3072`) held the entire attention mechanism fixed and changed only `-256` FFN hidden units, costing **`+0.0086` nats**. This motivated a key hypothesis for Experiment 2: *if losing 256 FFN neurons hurts by `+0.0086` nats, what happens when expanding `d_ff` upward to the legal Track A `+10%` parameter cap (`d_ff = 3648` / `3696`)?*

### 1.4 Experiment 1B (`1.5×` LR) — Adopting the `1.5×` Working Pilot Baseline

Qiu et al. (arXiv:2505.06708) also reported that gated attention tolerates higher learning rates than standard attention. Before discarding $G_1$, we designed Experiment 1B (`v3` series): raise both learning rates by **`1.5×`** (`AdamW: 6e-4 → 9e-4`, `Muon: 8e-4 → 1.2e-3`, preserving the `4/3` ratio) on **both** stock Control and `G1-2A` so the comparison remained strictly controlled.

The Experiment 1B results shifted the optimization baseline:
- **`pilot_300m_v3_lr15x_control`** (`146,496,016` params, **zero extra parameters**): **`3.445494`** (`ppl = 31.36`) — a **`-0.0615`-nat improvement** over `v2_control` (`3.5070`).
- Stability also improved: **`0` skipped steps**, no loss spikes, and a *lower* final gradient norm (`0.170` vs `0.209` at `1.0×` LR).
- The completed **`pilot_300m_v3_lr15x_g1_2A`** arm finished at **`3.443005`** (`ppl = 31.28`, `-0.0025` nats vs `v3_lr15x_control` for `+4.03%` parameters), confirming that 96% of the gain came from **under-driven Muon+AdamW optimization on QK-Norm MiniPLE**, not from $G_1$.

**Why we promote `pilot_300m_v3_lr15x_control` (`3.4455`) as our working baseline for Experiment 2 (while keeping `1.0×` Control as the immutable formal Track A baseline):**
1. **Eliminating interaction confounders:** Testing architectural or schedule changes at `1.0×` LR (`3.5070`) tests them in an under-optimized regime where the final 3B model is not trained. A change that gives `-0.015` nats at `1.0×` LR simply by increasing effective gradient step size can vanish (or destabilize) once LR is tuned to `1.5×`.
2. **Every remaining lever must prove marginal value *on top of* `1.5×` LR:** By setting `v3_lr15x_control = 3.4455` as the zero-point for all 8 Phase A runs, any promoted factor (`Δ ≤ -0.005` nats) is genuinely additive to the `1.5×` LR gain.
3. **Controls.** We compare pilot results with the local `1.0×` control (`3.506998` CE) and full runs with the supplied 3B baseline (`3.008244` CE).

### 1.5 Experiment 2 — Phase A: Detailed Rationale, Math, and Falsification Criteria for All 8 Isolated Pilots

Following `docs/TRACKS.md` ("start with one mechanism... isolate one change") and `docs/READING.md` §9, we organized Experiment 2 Phase A into **four orthogonal mechanism families** (`8` isolated runs, each changing **exactly one factor** relative to `pilot_300m_v3_lr15x_control = 3.4455`):

> See the [standalone Phase A design](../esperimento_2/README.md) and [run ledger](../esperimento_2/README.md) for the implemented checkpoint indices, launcher settings, and evidence status.

#### Family 1: WSD Cooldown Schedule Curvature (`v4_cooldown_sqrt`, `v4_cooldown_cosine`)
- **Thinking process:** Under WSD (Warmup–Stable–Decay), the final 30% cooldown (`550` steps at 300M; `5,493` steps at 3B) is where validation CE drops sharpest (from `~3.80` down to `3.4455`). When peak LR is elevated (`1.5×`), stock linear decay $f_{\text{lin}}(u) = 1 - u$ ($u \in [0, 1]$) keeps the LR high for a long portion of early cooldown and then drops steeply near zero. Hägele et al. (arXiv:2405.18392) reported empirically across multiple scales that the convex **`1 - sqrt(u)`** cooldown $f_{\text{sqrt}}(u) = 1 - \sqrt{u}$ drops LR faster right after leaving the stable plateau (reducing noise quickly as full-softmax + L3 50/25/25 mixture begins) while spending more steps in the low-LR fine-settling basin. By contrast, **`cosine`** $f_{\text{cos}}(u) = \frac{1}{2}(1 + \cos(\pi u))$ starts gently (zero initial slope), decays smoothly through the middle, and also tapers softly near zero. Testing *both* brackets both sides of linear decay.
- **The Exact Stage-1 Branching Mechanism (Zero-Approximation Compute Savings):** Because `wsd_lr(step, ..., cooldown_schedule)` returns the **exact same float** (`warmup` then `1.0`) for every `step < stage1_steps` (`0..1281`) regardless of `cooldown_schedule`, any run trained from step 0 with `sqrt` or `cosine` reaches `step = 1282` in the **bit-for-bit identical state** as `pilot_300m_v3_lr15x_control/stage1_end.pt` (identical FP32 weights, Muon momentum buffers, AdamW `m/v` moments, `GradScaler` scale, PyTorch/NumPy/Python/CUDA RNG states, and data-loader cursors). We therefore added `--allow-cooldown-branch`, which enforces strict `start_step <= stage1_steps` safety (refusing any mid-cooldown schedule switch) and branches directly from `stage1_end.pt`. This reduced the two cooldown runs to `2 × 1.13 h` (`2.25 h` total) instead of `~6.5 h` and eliminated Stage-1 numerical drift between `linear`, `sqrt`, and `cosine`.
- **Hypothesis and results:** Expected `-0.005` to `-0.015` nats from `sqrt` (and possibly `cosine`) at `0` extra parameters and `0` throughput overhead; falsified if `CE ≥ 3.4425` (`Δ > -0.003` nats vs `3.4455`). *Outcome:* Both falsified (`sqrt`: `3.451458`, `+5.96 mN`; `cosine`: `3.453430`, `+7.94 mN`); stock `linear` cooldown retained.

#### Family 2: Peak LR Frontier & Muon/AdamW Decoupling (`v4_lr20x_sym`, `v4_lr_asym_muon18`)
- **Thinking process:** Jumping from `1.0×` (`6e-4 / 8e-4`) to `1.5×` (`9e-4 / 1.2e-3`) gave `-0.0615` nats with zero signs of stress (`0` skips, lower `grad_norm = 0.170`), indicating that `1.5×` sits below the instability boundary. However, MiniPLE uses **two distinct optimizers**:
  - `AdamW` on token embeddings, PLE tables, RMSNorms, and scalar sinks (`lr`),
  - `Muon` with Newton-Schulz orthogonalization + Moonlight `0.2 * sqrt(max(shape))` scaling on all 2D hidden matrices (`muon_lr`).
  If we only tested symmetric `2.0×` (`1.2e-3 / 1.6e-3`) and it regressed or spiked, we could not tell whether `AdamW` (embeddings/PLE) or `Muon` (hidden matrices) reached its stability limit first. Testing **both**:
  1. `v4_lr20x_sym`: symmetric `2.0×` (`lr = 1.2e-3`, `muon_lr = 1.6e-3`, ratio `4/3`), and
  2. `v4_lr_asym_muon18`: asymmetric decoupled (`lr = 9e-4` held at `1.5×`, `muon_lr = 1.8e-3` = `2.25×` stock, ratio `2.0`)
  separates the Muon LR limit from the AdamW LR limit.
- **Hypothesis and results:** Expected `-0.010` to `-0.025` nats at 300M if below the optimum; falsified if loss spikes, `GradScaler` skip rate rises, or final CE fails to beat `3.4405` (`Δ > -0.005`). *3B transfer check:* inspect mid-training loss variance and gradient norms before carrying peak LRs to `18,310` steps. *Outcome:* Both beat the threshold (`v4_lr20x_sym`: `3.421972`, `-23.52 mN`; `v4_lr_asym_muon18`: `3.428127`, `-17.37 mN`, `0` skips); symmetric `2.0×` promoted.

#### Family 3: Zero-Overhead Cross-Layer Residual Pathways (`v4_value_residual`, `v4_x0_residual`)
- **Thinking process:** Testing **Value Residual** and **`x0` Residual** as two separate isolated runs rather than bundling them isolates two distinct depth-degradation mechanisms in an 18-layer Transformer at negligible parameter cost (`+34` and `+36` scalars, `+0.00002%` of budget) and establishes which mechanism helps MiniPLE given its existing PLE per-layer token injections:
  - **Value Residual (`--value-residual`, ResFormer, Zhou et al., arXiv:2410.17897):** In deep attention stacks, token representations smooth out across layers, causing deeper value vectors $V^{(\ell)}$ to lose fine-grained lexical specificity ("attention/value concentration"). On layers $\ell \in \{1, \dots, 17\}$, we blend layer-0 raw values $V^{(0)}$ (captured *before* attention/RoPE/KV-cache) into $V^{(\ell)}$ using a learned per-KV-head sigmoid gate:
    $$V^{(\ell)} \leftarrow (1 - \lambda_\ell) V^{(\ell)}_{\text{raw}} + \lambda_\ell V^{(0)}, \quad \lambda_\ell = \sigma(\theta_\ell), \quad \theta_\ell \in \mathbb{R}^{n_{\text{kv}}} \text{ initialized to } \mathbf{0} \implies \lambda_\ell(0) = 0.5.$$
    Cost: `17 × 2 = 34` scalars (`1D` parameters → automatically routed to AdamW with `weight_decay = 0.0`), zero extra matmuls.
  - **`x0` Residual Skip (`--x0-residual`, modded-nanoGPT):** MiniPLE already injects token-specific PLE channels (`ple_dim = 64`) at each layer, which is a *learned low-rank* token skip. Does a direct full-width (`d_model = 640`) affine skip from the initial token embedding $x_0$ add complementary benefit, or is it redundant with PLE? Testing `--x0-residual` in isolation answers this question. Before each block $\ell \in \{0, \dots, 17\}$:
    $$x \leftarrow \alpha_\ell x + \beta_\ell x_0, \quad \alpha_\ell(0) = 1.0, \; \beta_\ell(0) = 0.0.$$
    Cost: `18 × 2 = 36` scalars (`1D` → AdamW `weight_decay = 0.0`, preventing weight decay from shrinking $\alpha_\ell$), **exact bit-for-bit identity at step 0**, zero extra matmuls.
- **Hypothesis and results.** We expect CE reductions of 5–15 mN for `--value-residual` and 3–10 mN for `--x0-residual`. A gain under 3 mN fails the hypothesis test. Phase B requires at least 5 mN. The initial residual reduces CE by 12.82 mN to `3.432672` and advances to Phase B. The value residual reduces CE by 3.24 mN to `3.442257` and misses the selection threshold.

#### Family 4: Legal MLP Width Expansion (`v4_dff3648`, `v4_dff3696`)
- **Thinking process:** Track A explicitly permits any architecture within `±10%` of `146,496,016` unique parameters (`[131,846,415, 161,145,617]`), and `docs/TRACKS.md` lists *"Rebalance depth, width, FFN size, PLE dimensions"* as a first-class Track A direction. Because each ReLU² MLP block adds `2 × d_model × d_ff = 1,280 × d_ff` parameters across `18` layers (`23,040` params per unit of `d_ff`), the exact legal limits are:
  - Stock `d_ff = 3072`: `146,496,016` (`0.00%`)
  - **`d_ff = 3648`**: `146,496,016 + 18 × 1,280 × 576 = 159,767,056` (**`+9.06%`**, exact multiple of `64` for Tensor Core tile alignment, `1,378,561` params below the cap)
  - **`d_ff = 3696`**: `146,496,016 + 18 × 1,280 × 624 = 160,872,976` (**`+9.81%`**, multiple of `16`, `272,641` params below the cap)
  - *Disqualified `d_ff = 3712`*: `161,241,616` (`+10.07%`, **exceeds cap by `95,999`** — explicitly excluded and tested as illegal in `tests/test_exp2_features.py`).
  Testing **both** `3648` and `3696` measures (a) how much quality `+9.06%` / `+9.81%` dense FFN capacity delivers at `1.5×` LR, and (b) whether the extra `+1.11M` params of `3696` outweigh any Tensor Core alignment penalty vs `3648` (multiple of `64`). Both Phase A runs used `--grad-checkpointing --grad-ckpt-layers 10 --grad-ckpt-mode mlp` on RTX 2070 (`5.74–5.81 GiB` peak VRAM).
- **Hypothesis and results:** Extrapolating from Exp 1 (`-256` FFN neurons cost `+0.0086` nats), adding `+576` to `+624` FFN neurons (`+18.8%` to `+20.3%` FFN width) was expected to yield **`-0.015` to `-0.025` nats** at 300M and a larger absolute gain at 3B; falsified if `Δ > -0.005` nats vs `3.4455`. *Outcome:* Both passed (`v4_dff3648`: `3.432016`, `-13.48 mN`; `v4_dff3696`: `3.431357`, `-14.14 mN`); `d_ff = 3696` promoted.

---

## Experiment ledger

The ledger uses [logged training hours](gpu_hours.csv), [pilot validation results](pilot_comparisons.md) and [3B results](../final_3b/REPORT.md). The [pilot comparisons](pilot_comparisons.md) also cover Experiments 3–4.

| Run | Change / hypothesis | Seed | Tokens | GPU-hours | Result / status | Decision |
|---|---|---:|---:|---:|---|---|
| `exp1_smoke_2B_isoparam` | Phase 0 / Exp 1 20-step smoke (`2B`, 0 ckpt) | 1337 | `3.28M` | `0.098` | Complete (`val 8.5798`, `7.37 GiB`) | Verified `2B` VRAM & speed |
| `exp1_smoke_2B_isoparam_resumed` | Checkpoint resume equivalence step 10→20 | 1337 | `3.28M` | `0.042` | Complete (`val 8.5798`, exact match) | Resume verified |
| `exp1_smoke_2A_fullmlp` | 20-step smoke (`2A`, 0 ckpt) | 1337 | `0.16M` | `0.019` | **Failed OOM step 2** (`+24 MiB` over `7.60 GiB`) | Added selective MLP-only ckpt |
| `exp1_smoke_2A_fullmlp_ckpt3mlp` | 20-step smoke (`2A`, 3 MLP ckpt) | 1337 | `3.28M` | `0.106` | Complete (`val 8.5581`, `7.12 GiB`) | Headroom verified |
| `pilot_300m_control` | Pre-fix Control (`1.0×` LR, stock Liger `mean`) | 1337 | `300.15M` | `3.282` | **Failed (diverged to `19.2642`)** | Diagnosed stock Liger FP16 underflow |
| `pilot_300m_g1_2B_isoparam` | Pre-fix `G1-2B` (`1.0×` LR, stock Liger `mean`) | 1337 | `300.15M` | `3.336` | **Failed (diverged to `20.0898`)** | Same stock Liger FP16 bug |
| `pilot_300m_g1_2A_fullmlp` | Pre-fix `G1-2A` (`1.0×` LR, stock Liger `mean`) | 1337 | `81.92M` | `0.895` | **Stopped at step 500** (`8.9650`) | Patched `model.py` (`reduction="sum"/BT`) |
| `sanity_100step_liger_fp16_fix` | Post-fix 100-step verification (Control) | 1337 | `16.38M` | `0.223` | **PASS** (`val 6.2921`, `0` skips) | Re-launched clean `v2` pilots |
| `pilot_300m_v2_control` | **Formal Local `1.0×` Control** (`6e-4 / 8e-4`, `146.5M`) | 1337 | `300.15M` | `3.292` | **Complete (`val 3.506998`, `ppl 33.35`)** | Formal local baseline for Exp 1 & 1B |
| `pilot_300m_v2_g1_2B_isoparam` | Exp 1: `G1-elem`, `d_ff=2816` (`1.0×` LR, iso-param) | 1337 | `300.15M` | `3.354` | Complete (`val 3.516203`, **`+9.21 mN`**) | Falsified at iso-param `1.0×` LR |
| `pilot_300m_v2_g1_2A_fullmlp` | Exp 1: `G1-elem`, `d_ff=3072` (`1.0×` LR, `+4.03%`) | 1337 | `300.15M` | `3.516` | Complete (`val 3.507568`, **`+0.57 mN`** tie, `evaluate_loss.py` verified) | Confirmed tie at `1.0×` LR |
| `pilot_300m_v3_lr15x_control` | **Exp 1B: Control @ `1.5×` LR (`9e-4 / 1.2e-3`, `146.5M`)** | 1337 | `300.15M` | `3.268` | **Complete (`val 3.445494`, `-61.50 mN`, `ppl 31.36`)** | **Promoted to Exp 2 working baseline** |
| `pilot_300m_v3_lr15x_g1_2A` | Exp 1B: `G1-2A` @ `1.5×` LR (`9e-4 / 1.2e-3`, `152.4M`) | 1337 | `300.15M` | `3.469` | **Complete (`val 3.443005`, `-2.49 mN` vs `v3_ctrl`, `ppl 31.28`)** | Marginal `-2.49 mN` for `+4.03%` params; kept Control for Exp 2 |
| `pilot_300m_v4_cooldown_sqrt` | Exp 2A-1: WSD `1 - sqrt(t)` branch from `stage1_end.pt` | 1337 | `300.15M` *(90M branch)* | `1.126` | Complete (`val 3.451458`, `+5.96 mN`, `ppl 31.55`) | Rejected (`linear` wins) |
| `pilot_300m_v4_cooldown_cosine` | Exp 2A-2: WSD `cosine` branch from `stage1_end.pt` | 1337 | `300.15M` *(90M branch)* | `1.126` | Complete (`val 3.453430`, `+7.94 mN`, `ppl 31.61`) | Rejected (`linear` wins) |
| `pilot_300m_v4_lr20x_sym` | Exp 2A-3: `2.0×` symmetric LR (`1.2e-3 / 1.6e-3`) | 1337 | `300.15M` | `3.274` | **Complete (`val 3.421972`, `-23.52 mN`, `ppl 30.63`)** | **Promoted (Family 2 winner)** |
| `pilot_300m_v4_lr_asym_muon18` | Exp 2A-4: Asymmetric Muon LR (`9e-4 / 1.8e-3`) | 1337 | `300.15M` | `3.272` | Complete (`val 3.428127`, `-17.37 mN`, `ppl 30.82`) | Not promoted (trailed `2.0×` symmetric) |
| `pilot_300m_v4_value_residual` | Exp 2A-5: ResFormer `--value-residual` (`+34` scalars) | 1337 | `300.15M` | `3.383` | Complete (`val 3.442257`, `-3.24 mN`, `ppl 31.26`) | Rejected (gain under 5 mN) |
| `pilot_300m_v4_x0_residual` | Exp 2A-6: `--x0-residual` skip (`+36` scalars) | 1337 | `300.15M` | `3.392` | **Complete (`val 3.432672`, `-12.82 mN`, `ppl 30.96`)** | **Promoted (Family 3 winner)** |
| `pilot_300m_v4_dff3648` | Exp 2A-7: Wide MLP `d_ff=3648` (`159.77M`, `+9.06%`) | 1337 | `300.15M` | `3.848` | Complete (`val 3.432016`, `-13.48 mN`, `ppl 30.94`) | Not promoted (trailed `d_ff=3696`) |
| `pilot_300m_v4_dff3696` | Exp 2A-8: Wide MLP `d_ff=3696` (`160.87M`, `+9.81%`) | 1337 | `300.15M` | `3.841` | **Complete (`val 3.431357`, `-14.14 mN`, `ppl 30.92`)** | **Promoted (Family 4 winner)** |
| `pilot_300m_v5_combined` | Exp 2B: Combined Phase A winners (`LR 2.0×` + `x0` + `d_ff=3696`, RTX 3070 Ti BF16) | 1337 | `300.15M` | `2.507` | **Complete (`val 3.390537`, `-54.96 mN`, `ppl 29.68`)** | **Promoted to 3B (`Hubble` & `Hubble ISO`)** |
| `track_a_3b_v5_combined` | **Hubble** (Exp 2 3B candidate, `1× RTX 3090` BF16) | 1337 | `2,999.91M` | `12.036` | **Complete (`val 2.956198`, `-52.05 mN` vs 3B ctrl, `ppl 19.22`)** | Verified exact-budget Track A candidate |
| `track_a_3b_v5_iso` | **Hubble ISO** (Exp 2 3B iso-param ablation, `1× RTX 3090` BF16) | 1337 | `2,999.91M` | `11.354` | **Complete (`val 2.978672`, `-29.57 mN` vs 3B ctrl, `ppl 19.66`)** | Isolates `LR 2.0× + x0` (`56.82%` of Hubble gain) |
| `track_a_3b_v8_mhc4_no_x0` | **Webb** (Exp 4 3B run, `1× RTX 3090` BF16) | 1337 | `2,999.91M` *(3,010.23M w/ replay)* | `19.156` *(active)* | **Complete (`val 2.890307`, `-117.94 mN` vs 3B ctrl, `ppl 18.00`)** | Lowest observed CE; exceeds strict exposure budget (`+0.344%` replay) |

## Pilot selection and full-scale results

The [comparison table](pilot_comparisons.md) reports the results behind each selection. Hardware and precision vary across experiments.

1. **Parameter allocation.** Neither causal bigram embeddings nor multi-token prediction improves on Hubble by more than 5 mN. Experiment 4 tests whether shifting parameters from lookup tables to shared transformations reduces validation CE.
2. **Residual streams.** Each completed pilot uses 300,154,880 targets and seed 1337. In the 20-layer model with 768 embedding dimensions and PLE width 16, four dynamic mHC streams with FFN width 2,928 reduce CE by 26.61 mN relative to the single-stream control with FFN width 3,024. Removing the initial residual reduces CE by another 5.26 mN. We keep standard Muon because the alternative optimizer improves CE by only 2.99 mN without that residual.
3. **Full-scale evaluation.** Hubble, Hubble ISO and Webb train from random initialization. On the frozen 128 × 2048 validation set, Webb scores 2.890307 CE with 10,321,920 repeated exposures above the 2,999,910,400 target budget. Hubble scores 2.956198 at the exact budget. See the [restart record](../README.md#webb-restart-and-token-accounting), [full-scale results](../final_3b/REPORT.md) and [compute ledger](gpu_hours.csv).

### Experiment 4 commits

The results are archived in `1c323b1` (A), `0240a16` (B–C), `376161d` (D–E and v8), `2d8bc8d` (v9) and `712ac8b` (v9–v11, partial v11).
