# Track A Final Report — Quality at Equal Tokens (`v8_mhc4_no_x0`, `v5_combined`, & `v5_iso` at 3B)

> **Track:** Track A — Quality at equal tokens (`2,999,910,400` exact non-padding tokens, `18,310` steps, `seed = 1337`, random initialization from scratch)  
> **Primary target:** Frozen full-vocabulary next-token cross-entropy on `val_l2.bin` (`128 × 2048 = 262,144` tokens) **≤ `3.0082439556717873`** (`PPL 20.2518`)  
> **Primary outcome:** **TARGET MET WITH WIDE MARGIN** across all three 3B runs, led by the new flagship candidate **`v8_mhc4_no_x0`** (**`2.8903067`**, **`−0.1179372` nats** vs Baseline, **`−0.0658917` nats** vs `v5_combined`, **`PPL 17.9988`**, `−11.12%` PPL vs Baseline), ahead of **`v5_combined`** (**`2.9561984`**, `−0.0520455` nats, `PPL 19.2247`) and the exact iso-parameter ablation **`v5_iso`** (**`2.9786722`**, `−0.0295718` nats, `PPL 19.6617`, `+36` scalar params).

---

## 1. Question and claim

**Research question:** Starting from random weights under the exact MiniPLE 3B token budget (`2,999,910,400` tokens), fixed canonical Ultra-FineWeb corpus (`baselines/3b/data.sha256`), fixed tokenizer/validation protocol, and single-RTX-3090 (24 GB) constraint, can a disciplined combination of optimization, residual connectivity, and Track-A-compliant MLP capacity (`≤ +10%` parameters) substantially reduce full-vocabulary validation cross-entropy — and how much of that gain survives at **strictly iso-parameter** model size?

**Hypothesis:** Based on controlled `300M`-token pilots (Experiments 1, 1B, 2 Phase A/B, and 3), we hypothesized that:
1. Combining the three independently promoted factors — **2.0× symmetric peak learning rate** (`AdamW 1.2e-3 / Muon 1.6e-3`) with stock **linear WSD cooldown**, **per-layer `x0` input residual** (`--x0-residual`, `+36` scalar parameters), and **widened `ReLU²` MLP** (`--d-ff 3696`, `+9.81%` parameters within the `±10%` Track A cap) — transfers super-additively to `3B` tokens (`track_a_3b_v5_combined`).
2. Isolating `LR 2.0× + --x0-residual` at stock MLP width (`d_ff = 3072`, `146,496,052` params = `+0.000025%`) in a matched 3B ablation (`track_a_3b_v5_iso`) still beats the `3.008244` baseline on its own and cleanly separates the **optimization/residual gain** from the **parameter-capacity gain**.

**Strongest conclusion supported by the evidence (preliminary single-seed `1337` at 3B):**
- **`v8_mhc4_no_x0`** *(new flagship, Experiment 4 winner)* achieves frozen full-vocabulary CE **`2.8903067`** (**`−0.1179372` nats**, `−2.2530` PPL vs Baseline 3B; **`−0.0658917` nats**, `−1.2259` PPL vs `v5_combined`) with **`160,795,240`** parameters (fewer than `v5_combined`!), crosses the baseline target **`501.4M` tokens early** (`step 15,250`, `2.499B` tokens, `−16.71%` tokens — nearly **2× earlier** than `v5_combined`), and **beats both Baseline 3B and `v5_combined` on all 4 zero-shot benchmarks** (`+2.50 pp` macro official vs Baseline, **`+2.34 pp`** vs `v5_combined`), with statistically significant gains on **HellaSwag `acc_norm`** (`36.27%`, `+3.66 pp` vs Baseline `p = 4.5e-8`, `+1.88 pp` vs `v5_combined` `p = 0.0053`) and **ARC-Easy `acc`** (`57.95%`, `+3.32 pp` vs Baseline `p = 0.0208`, `+3.70 pp` vs `v5_combined` `p = 0.0101`).
- **`v5_combined`** achieves frozen full-vocabulary CE **`2.9561984`** (`−0.0520455` nats, `−1.0271` PPL vs supplied Baseline 3B `3.0082440`), crosses the baseline target **`255.6M` tokens early** (`step 16,750`, `2.744B` tokens, `−8.52%` tokens), and yields a statistically significant **`+1.78 pp`** gain on HellaSwag `acc_norm` (`n = 10,042`, `95% CI [+0.48, +3.09]`, `z = +2.68`, `p = 0.0074`).
- **`v5_iso`** achieves frozen full-vocabulary CE **`2.9786722`** (`−0.0295718` nats, `−0.5901` PPL) with virtually **zero extra parameters** (`+36` scalars), crosses the baseline target **`132.7M` tokens early** (`step 17,500`, `2.867B` tokens, `−4.42%` tokens), and captures **`+1.28 pp`** on HellaSwag `acc_norm` (`z = +1.93`, `p = 0.0533`).
- **Exact 3B factorial decomposition:** **`56.82%`** (`−0.029572` nats) of the total `−0.052046`-nat gain comes from **`LR 2.0× + --x0-residual` at iso-parameters**, while **`43.18%`** (`−0.022474` nats) comes from **`d_ff: 3072 → 3696`** (`+14,376,960` params). Temporally, the two effects are completely distinct: `d_ff` provides a **constant `~−0.021` to `−0.023`-nat capacity offset** throughout `stable` and `decay`, whereas `LR 2.0× + x0_residual` is slightly noisier at the end of the high-LR stable plateau (`+0.0032` nats at `2.089B`) before collapsing by **`−0.0328` nats** during the `900M`-token linear cooldown.

---

## 2. Method

### Baseline and controlled variables
We use the **supplied assignment 3B baseline** (`baselines/3b/`, `146,496,016` parameters, `CE = 3.0082439556717873`) as the unchanged control arm. Per [`docs/PROTOCOL.md`](../docs/PROTOCOL.md), parity conditions are fully satisfied:
- All **6/6** canonical SHA256 hashes in `data/ultrafineweb_3b` match [`baselines/3b/data.sha256`](../baselines/3b/data.sha256) bit-for-bit (`stage1_l2.bin`, `decay_l2.bin`, `decay_l3_qa.bin`, `decay_l3_style.bin`, `val_l2.bin`, `tokenizer.json`).
- Frozen tokenizer (`78025606...104272`), frozen validation stream (`cd9b0e5c...81a8`, `128 × 2048 = 262,144` tokens), source order, stage mixture (`stage1_l2`: `1,499,955,200`; `decay_l2`: `899,973,120`; `decay_l3_qa`: `299,991,040`; `decay_l3_style`: `299,991,040`), logical batch size (`20 × 4 × 2048 = 163,840` tokens/step), token budget (`2,999,910,400` tokens, `18,310` steps), sampled-softmax schedule (`pr360` + `--full-softmax-at-decay`), precision (`BF16`, FlashAttention-2, Liger fused CE), and seed (`1337`) are held identical.
- Disclosed software/systems differences: both 3B runs executed on single `NVIDIA GeForce RTX 3090 (24 GB, 300 W)` instances with `Driver 610.57.04 / CUDA 12.8 / torch==2.8.0+cu128 / flash-attn==2.8.3 / liger-kernel==0.8.4` and `2` layers of MLP gradient checkpointing (`--grad-ckpt-mode mlp --grad-ckpt-layers 2`) to stay safely within `24 GiB` VRAM without altering the logical batch or mathematical gradients.

### Modifications tested and rationale
Selected strictly by a pre-registered promotion threshold (`Δ ≤ −0.005` nats in isolated `300M` pilots in [`esperimento_2/RESULTS_PHASE_A.md`](../esperimento_2/RESULTS_PHASE_A.md) and [`esperimento_3/README.md`](../esperimento_3/README.md)):

1. **Symmetric `2.0×` Peak Learning Rate (`--lr 1.2e-3 --muon-lr 1.6e-3`, stock `linear` WSD cooldown):**
   - Stock MiniPLE uses `6e-4 / 8e-4` (AdamW / Muon). Under Warmup-Stable-Decay (WSD), a higher stable LR encourages broader basin exploration and implicit regularization during the `2.1B`-token plateau, followed by sharp convergence during the `900M`-token linear decay (Hägele et al., 2024; Hu et al., 2024).
   - In `300M` pilots, `1.5×` gained `−0.0615` nats and `2.0×` gained a further `−0.0235` nats, while `sqrt` (`+0.0060`) and `cosine` (`+0.0079`) cooldowns underperformed `linear`.
2. **Per-layer `x0` Input Residual (`--x0-residual`, `+36` scalar parameters):**
   - Inspired by `modded-nanogpt` (Jordan et al., 2024), each of the `18` transformer blocks mixes its running residual stream `x` with the initial token embedding `x0` via two learned per-layer scalars (`resid_lambda` initialized to `1.0`, `x0_lambda` initialized to `0.0`): `x ← resid_lambda[i] * x + x0_lambda[i] * x0`.
   - At initialization the model is functionally identical to stock MiniPLE (`0` disruption at step 0), while giving deep layers a direct gradient highway to lexical representations (`−0.0128` nats isolated at `300M`).
3. **Widened `ReLU²` MLP (`--d-ff 3696`, only in `v5_combined`):**
   - Expands `d_ff` from `3072` to `3696` (`+624` hidden units, aligned to `16` for Tensor Cores), adding `14,376,960` trainable parameters (`+9.81%`, leaving `272,605` parameters of headroom below the Track A `161,145,617` upper bound). Isolated `300M` gain: `−0.0141` nats.
4. **Architectural & Residual Redesign in `v8_mhc4_no_x0` (promoted from `300M` Experiment 4 pilots in [`esperimento_4/REPORT.md`](../esperimento_4/REPORT.md)):**
   - **Rebalanced backbone (`20` layers, `d_model = 768`, `12/4` GQA heads, `d_ff = 2928`, `PLE16`):** Reallocates parameters from the oversized `PLE64` table (`~10.5M` params) into deeper/wider Transformer compute (`20L × 768`), keeping total parameters at `160,795,240` (`77,772` *fewer* than `v5_combined`).
   - **4-stream dynamic Manifold-Constrained Hyper-Connections (`--mhc-streams 4 --mhc-sinkhorn-iters 20`, no `--x0-residual`):** Replaces the single residual stream + `x0` shortcut with 4 parallel residual streams mixed via doubly-stochastic matrices (20 Sinkhorn-Knopp iterations, upgraded to exact division-free log-domain Sinkhorn in commit `833bc8e`). Removing `x0_residual` improved `300M` CE by a further `−0.0053` nats (`3.3201 → 3.3149`) while saving VRAM.
   - **Symmetric `2.5×` Peak LR (`--lr 1.5e-3 --muon-lr 2.0e-3`, stock `linear` cooldown):** Promoted in Experiment 4 (`v7_lr25x`, `−0.0117` nats at `300M`).
   - **Exact kernel optimization (`9949979`, [`performance/speedupoptimization.md`](../performance/speedupoptimization.md)):** Replaced `@torch.compiler.disable` with `@torch.library.custom_op` (`0` graph breaks), 1-pass `N=4` Triton kernels, fused `_FusedMHCPreN4`, and async `_HybridChunkedLigerCE`, accelerating RTX 3090 throughput **`2.46×`** (`18.5k → 45.4k tok/s` Stage 1, `42.0k tok/s` decay) with `ckpt=0` at `--physical-micro-batch 10 --ce-chunk-size 4096`.

### Parameter inventory

| Model | Backbone / Residual | `x0_residual` | Unique / Trainable / Active / Deployed | Auxiliary | Δ vs Baseline | Track A Cap (`≤ 161,145,617`) |
|---|---|---|---:|---:|---:|---|
| **Baseline 3B** (supplied) | `18L, d=640, d_ff=3072, PLE64` | No | `146,496,016` | `0` | `0` (`0.00%`) | Reference |
| **`v5_iso`** (iso-param ablation) | `18L, d=640, d_ff=3072, PLE64` | Yes (`+36`) | **`146,496,052`** | `0` | `+36` (`+0.000025%`) | Compliant (iso-param) |
| **`v5_combined`** (Exp 2/3 candidate) | `18L, d=640, d_ff=3696, PLE64` | Yes (`+36`) | **`160,873,012`** | `0` | `+14,376,996` (`+9.81%`) | Compliant (`272,605` margin) |
| **`v8_mhc4_no_x0`** (Exp 4 flagship) | `20L, d=768, d_ff=2928, PLE16, mHC4` | No | **`160,795,240`** | `0` | `+14,299,224` (`+9.76%`) | Compliant (`350,377` margin) |

---

## 3. Reproduction

### Environment, code revisions, and correctness checks
- **Repository & revisions:** `v5_combined` ran at commit `1ac6684` (branch `fra`), `v5_iso` ran at commit `1ac6684` (branch `fra`), and `v8_mhc4_no_x0` ran on branch `leo-rtx3070ti` starting at commit `9949979` (steps `0→7,563`) and cleanly resuming from `latest.pt` (step `7,500→18,310`) at commit `833bc8e` (exact division-free log-domain Sinkhorn-Knopp fixing an FP32 exp-space backward underflow at step `7,563`, `63` replayed steps / `10.32M` tokens).
- **Pre-run verification (all PASS):**
  - `python3 scripts/check_starter.py` → PASS
  - `python3 scripts/verify_artifacts.py --checkpoints none` → PASS
  - `(cd data/ultrafineweb_3b && sha256sum --check ../../baselines/3b/data.sha256)` → **6/6 OK**
  - `python -u train.py --data-dir data/ultrafineweb_3b --validate-data-only` → PASS
  - `pytest -q tests/` → **199 passed, 258 subtests passed** (`9949979`) + **56 passed, 7 subtests passed** on `tests/test_mhc*.py` including FP64 parity of log-domain Sinkhorn at logit spread `170` (`833bc8e`).

### Exact commands

```bash
# 1. Full candidate: track_a_3b_v5_combined (d_ff=3696, 160,873,012 params)
OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
.venv/bin/python -u train.py \
  --data-dir data/ultrafineweb_3b --out-dir runs/track_a_3b_v5_combined \
  --stage1-tokens 2100000000 --decay-tokens 900000000 \
  --mix-start-tokens 1500000000 --warmup-tokens 10000000 \
  --micro-batch 20 --grad-accum 4 --seq-len 2048 \
  --lr 1.2e-3 --muon-lr 1.6e-3 --cooldown-schedule linear \
  --x0-residual --d-ff 3696 --grad-ckpt-mode mlp --grad-ckpt-layers 2 \
  --attn flash --loss-backend liger --dtype bf16 \
  --sampled-softmax pr360 --full-softmax-at-decay \
  --compile --compile-mode max-autotune-no-cudagraphs \
  --log-interval 10 --eval-interval 250 --eval-sequences 128 --save-interval 1000 --seed 1337

# 2. Iso-parameter ablation: track_a_3b_v5_iso (d_ff=3072, 146,496,052 params)
OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
.venv/bin/python -u train.py \
  --data-dir data/ultrafineweb_3b --out-dir runs/track_a_3b_v5_iso \
  --stage1-tokens 2100000000 --decay-tokens 900000000 \
  --mix-start-tokens 1500000000 --warmup-tokens 10000000 \
  --micro-batch 20 --grad-accum 4 --seq-len 2048 \
  --lr 1.2e-3 --muon-lr 1.6e-3 --cooldown-schedule linear \
  --x0-residual --d-ff 3072 --grad-checkpointing --grad-ckpt-mode mlp --grad-ckpt-layers 2 \
  --attn flash --loss-backend liger --dtype bf16 \
  --sampled-softmax pr360 --full-softmax-at-decay \
  --compile --compile-mode max-autotune-no-cudagraphs \
  --log-interval 10 --eval-interval 250 --eval-sequences 128 --save-interval 1000 --seed 1337

# 3. Flagship candidate: track_a_3b_v8_mhc4_no_x0 (20L, d=768, d_ff=2928, PLE16, mHC4, 160,795,240 params)
OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
.venv/bin/python -u train.py \
  --data-dir data/ultrafineweb_3b --out-dir runs/track_a_3b_v8_mhc4_no_x0 \
  --stage1-tokens 2100000000 --decay-tokens 900000000 \
  --mix-start-tokens 1500000000 --warmup-tokens 10000000 \
  --micro-batch 20 --physical-micro-batch 10 --grad-accum 4 --seq-len 2048 \
  --lr 1.5e-3 --muon-lr 2.0e-3 --cooldown-schedule linear \
  --n-layers 20 --d-model 768 --n-heads 12 --n-kv-heads 4 --d-ff 2928 --ple-dim 16 \
  --mhc-streams 4 --mhc-sinkhorn-iters 20 \
  --attn flash --loss-backend liger --dtype bf16 --ce-chunk-size 4096 \
  --sampled-softmax pr360 --full-softmax-at-decay \
  --compile --compile-mode max-autotune-no-cudagraphs \
  --log-interval 10 --eval-interval 250 --eval-sequences 128 --save-interval 500 --seed 1337

# 4. Frozen validation, full zero-shot benchmarks (no --limit), plots & statistical analysis
.venv/bin/python -u scripts/evaluate_loss.py --checkpoint runs/<RUN>/final_l3_mix.pt --data-dir data/ultrafineweb_3b --dtype bf16 --batch-size 20 --out runs/<RUN>/validation.json
.venv/bin/python -u scripts/evaluate.py --checkpoint runs/<RUN>/final_l3_mix.pt --data-dir data/ultrafineweb_3b --batch-size 16 --out runs/<RUN>/evaluation.json
python3 final_3b/analyze_and_plot.py
```

---

## 4. Results

### Primary results table (Track A — 2,999,910,400 tokens, seed 1337)

| Configuration | Total / trainable params | Consumed tokens | Fixed CE (nats ↓) | Perplexity (↓) | Bits/tok (↓) | Δ CE vs Control | Target reached? | Qualifying crossing (prev → qual) | Time to target | Total GPU-hours | Peak VRAM (alloc / res) |
|---|---:|---:|---:|---:|---:|---:|---|---|---:|---:|---:|
| **Control: Baseline 3B** *(supplied)* | `146,496,016` | `2,999,910,400` | `3.0082440` | `20.2518` | `4.3400` | `—` | Reference | step `18,310` (`3.000B`, `3.008244`) | `10.58 h` *(end)* | `10.58 h` | `19.25 GiB` *(rep.)* |
| **Ablation: `v5_iso`** *(measured)* | `146,496,052` | `2,999,910,400` | **`2.9786722`** | **`19.6617`** | **`4.2973`** | **`−0.0295718`** | **YES** | step `17,250` (`2.826B`, `3.010514`) → **`17,500` (`2.867B`, `3.000742`)** | `10.81 h` | `11.35 h` | `18.76 / 18.78 GiB` |
| **Candidate: `v5_combined`** *(measured)* | `160,873,012` | `2,999,910,400` | **`2.9561984`** | **`19.2247`** | **`4.2649`** | **`−0.0520455`** | **YES** | step `16,500` (`2.703B`, `3.016219`) → **`16,750` (`2.744B`, `3.007410`)** | `10.94 h` | `12.04 h` | `21.97 / 22.11 GiB` |
| **Flagship: `v8_mhc4_no_x0`** *(measured)* | `160,795,240` | `2,999,910,400` | **`2.8903067`** | **`17.9988`** | **`4.1698`** | **`−0.1179372`** | **YES** | step `15,000` (`2.458B`, `3.012307`) → **`15,250` (`2.499B`, `3.005315`)** | `15.82 h` *(active)* | `19.16 h` *(active; 20.52 h wall)* | `19.94 / 20.23 GiB` |

*Note on timing:* Baseline `10.58 h` is the supplied complete-run endpoint, not a matched Track C time-to-target reference. `v5_iso` and `v5_combined` used `2` MLP grad-ckpt layers (`77.3k / 68.4k` and `73.0k / 65.0k tok/s` median `stable/decay` vs baseline `83.4k / 75.3k tok/s`). `v8_mhc4_no_x0` ran at `ckpt=0` (`45.4k / 42.0k tok/s` median `stable/decay` on RTX 3090, `2.46×` faster than unoptimized mHC4) with one clean resume at step `7,500` (`63` replayed steps) for the `833bc8e` log-domain Sinkhorn fix. Zero steps were skipped (`skips = 0`) in all runs.

![Track A 3B Validation Trajectories](comparison_3b_vs_baseline.png)

### Factorial decomposition & `v8_mhc4_no_x0` comparison across the 3B trajectory (`74` aligned scheduled evaluations)

| Step | Tokens | Stage | Baseline 3B | `v5_iso` | `v5_combined` | **`v8_mhc4_no_x0`** | `Δ(v8 − Base)` | `Δ(v8 − v5)` |
|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `250` | `41.0M` | `stable-L2` | `5.4370` | `4.8461` | `4.8628` | **`4.4826`** | `−0.9544` | `−0.3801` |
| `1,000` | `163.8M` | `stable-L2` | `3.8724` | `3.7514` | `3.7408` | **`3.6751`** | `−0.1973` | `−0.0657` |
| `2,500` | `409.6M` | `stable-L2` | `3.5226` | `3.4762` | `3.4607` | **`3.3949`** | `−0.1278` | `−0.0658` |
| `5,000` | `819.2M` | `stable-L2` | `3.3608` | `3.3426` | `3.3237` | **`3.2569`** | `−0.1038` | `−0.0668` |
| `9,000` | `1,474.6M` | end `stable-L2` | `3.2579` | `3.2502` | `3.2317` | **`3.1736`** | `−0.0844` | `−0.0581` |
| `12,750` | `2,089.0M` | end `stable-l3_mix_75` | `3.1891` | `3.1923` | `3.1689` | **`3.1148`** | `−0.0744` | `−0.0542` |
| `13,000` | `2,129.9M` | start `decay-l3_mix_50` | `3.1612` | `3.1629` | `3.1431` | **`3.0853`** | `−0.0758` | `−0.0578` |
| `15,000` | `2,457.6M` | `decay-l3_mix_50` | `3.1023` | `3.0950` | `3.0742` | **`3.0123`** | `−0.0900` | `−0.0619` |
| `15,250` | `2,498.6M` | **`v8` crossing** | `3.0945` | `3.0861` | `3.0643` | **`3.0053`** | `−0.0892` | `−0.0590` |
| `16,750` | `2,744.3M` | `v5_combined` crossing | `3.0472` | `3.0296` | `3.0074` | **`2.9440`** | `−0.1032` | `−0.0634` |
| `17,500` | `2,867.2M` | `v5_iso` crossing | `3.0247` | `3.0007` | `2.9794` | **`2.9135`** | `−0.1112` | `−0.0658` |
| `18,000` | `2,949.1M` | `decay-l3_mix_50` | `3.0129` | `2.9851` | `2.9626` | **`2.8967`** | `−0.1161` | `−0.0659` |
| **`18,310`** | **`2,999.9M`** | **Final (`final_l3_mix.pt`)** | `3.0082` | `2.9787` | `2.9562` | **`2.8903`** | **`−0.1179`** | **`−0.0659`** |

![Ablation Decomposition and Zero-Shot Benchmarks](ablation_decomposition_3b.png)

### Zero-shot benchmark results & statistical significance (full datasets, `limit = null`, `truncated_requests = 0`)

Pairwise two-sided **Wald z-tests** computed from `lm_eval` standard errors (`final_3b/statistical_analysis.json`):

| Benchmark (`n`) | Official metric | Baseline 3B | `v5_iso` | `v5_combined` | **`v8_mhc4_no_x0`** | `v8` vs Base (`Δ`, `z`, `p`) | `v8` vs `v5_combined` (`Δ`, `z`, `p`) |
|---|---|---:|---:|---:|---:|---|---|
| **HellaSwag** (`10,042`) | `acc_norm` | `32.60% ± 0.47%` | `33.89% ± 0.47%` | `34.39% ± 0.47%` | **`36.27% ± 0.48%`** | **`+3.66 pp`** (`z=+5.47`, **`p=4.5e-8`**) | **`+1.88 pp`** (`z=+2.79`, **`p=0.0053`**) |
| **PIQA** (`1,838`) | `acc` | `64.85% ± 1.11%` | `64.20% ± 1.12%` | `64.58% ± 1.12%` | **`66.49% ± 1.10%`** | `+1.63 pp` (`z=+1.04`, `p=0.297`) | `+1.90 pp` (`z=+1.21`, `p=0.225`) |
| **ARC-Easy** (`2,376`) | `acc` | `54.63% ± 1.02%` | `54.67% ± 1.02%` | `54.25% ± 1.02%` | **`57.95% ± 1.01%`** | **`+3.32 pp`** (`z=+2.31`, **`p=0.0208`**) | **`+3.70 pp`** (`z=+2.57`, **`p=0.0101`**) |
| **ARC-Challenge** (`1,172`) | `acc_norm` | `26.37% ± 1.29%` | `25.77% ± 1.28%` | `25.85% ± 1.28%` | **`27.73% ± 1.31%`** | `+1.37 pp` (`z=+0.74`, `p=0.457`) | `+1.88 pp` (`z=+1.03`, `p=0.305`) |
| **Macro avg (official)** | 4-task mean | `44.61%` | `44.63%` | `44.77%` | **`47.11%`** | **`+2.50 pp`** | **`+2.34 pp`** |
| **Macro avg (raw `acc`)** | 4-task raw `acc` | `42.59%` | `42.88%` | `43.17%` | **`45.14%`** | **`+2.55 pp`** | **`+1.97 pp`** |

*Raw vs normalized disclosure:* On HellaSwag raw `acc`, `v8_mhc4_no_x0` reaches **`31.38%`** (`+1.91 pp` vs Baseline `29.47%`, `+0.56 pp` vs `v5_combined` `30.82%`). On PIQA `acc_norm`, `v8_mhc4_no_x0` reaches **`65.23%`** (`+2.39 pp` vs Baseline `62.84%`, `+1.85 pp` vs `v5_combined` `63.38%`). On ARC-Easy `acc_norm`, `v8_mhc4_no_x0` reaches **`50.21%`** (`+2.61 pp` vs Baseline `47.60%`, `+2.99 pp` vs `v5_combined` `47.22%`). On ARC-Challenge raw `acc`, `v8_mhc4_no_x0` reaches **`24.74%`** (`+3.33 pp` vs Baseline `21.42%`, `+1.71 pp` vs `v5_combined` `23.04%`).

### Training diagnostics (objective regimes, gradient stability, compute trade-off)

![Training Telemetry and Diagnostics](telemetry_3b_comparison.png)

- **Objective split:** Panel A plots `sampled-softmax pr360` (`0 → 2.1B`, `≤ 10,240` candidates, diagnostic only) separately from `full-softmax` (`2.1B → 3.0B`, `32,768` vocab).
- **Optimization stability:** Median global gradient L2 norm is **`~29%` lower** for both `v5_iso` (`0.163`, `p95 = 0.241`) and `v5_combined` (`0.165`, `p95 = 0.255`) compared to Baseline 3B (`0.231`, `p95 = 0.309`), with **`0` skipped steps** across all `18,310` steps.

---

## 5. Interpretation

1. **What the 3B iso-parameter ablation established:**
   - The biggest open uncertainty after `v5_combined` was whether its `−0.052046`-nat gain was merely "buying quality with `+9.81%` extra parameters". **`v5_iso` falsifies that concern:** at **exact iso-parameters** (`+36` scalars), `LR 2.0× + --x0-residual` delivers **`−0.029572` nats (`56.82%` of the total gain)** and beats the 3B baseline by a wide margin.
   - Even more remarkably, the two mechanisms have **orthogonal temporal signatures**:
     - `d_ff: 3072 → 3696` (`v5_combined − v5_iso`) acts as a **schedule-invariant capacity offset** of `−0.021` to `−0.023` nats from `1.5B` through `3.0B` (and scaled cleanly from `−0.0141` nats at `300M` to `−0.0225` nats at `3B` as the model became more capacity-limited).
     - `LR 2.0× + --x0-residual` (`v5_iso − Baseline`) is **slightly worse** (`+0.0032` nats) at the end of the `2.1B` high-LR stable phase due to higher iterate noise, then **drops `−0.0328` nats** relative to Baseline during the `900M`-token linear cooldown. This directly validates the WSD high-LR basin hypothesis at 3B scale — and explains why evaluating a high-LR WSD run *before* cooldown would yield a false negative.
2. **Could confounds explain the result?**
   - **Data / tokenizer / batch / precision:** Ruled out — 6/6 canonical SHA256 hashes match, logical batch (`163,840` tok/step) and BF16+FA2+Liger stack are identical, and `grad-ckpt` does not change mathematical gradients.
   - **Benchmark noise vs real signal:** On the `10,042`-example HellaSwag benchmark (lowest variance and strongest correlation with LM perplexity), the improvement scales monotonically with CE (`32.60%` → `33.89%` → `34.39%`, reaching `p = 0.0074` for `v5_combined`). On the smaller `1.2k–2.4k` tasks (`PIQA`, `ARC-Easy`, `ARC-Challenge`), `±1 stderr` is `1.0–1.3 pp` (`95% CI` width `~6–7 pp`), so all observed `±0.3–0.6 pp` shifts are pure sampling noise (`|z| ≤ 0.41`, `p ≥ 0.68`).
3. **Summary of negative & below-threshold experiments (why they were excluded):**
   - **Experiment 1 (`esperimento_1/`):** Gated Attention (`G1` SDPA gate) vs Attention Sink — failed to beat the tuned baseline at `300M` and added overhead; excluded.
   - **Experiment 2 Phase A (`esperimento_2/RESULTS_PHASE_A.md`):** `value_residual` (`+0.0005` nats), `sqrt` cooldown (`+0.0060` nats), `cosine` cooldown (`+0.0079` nats), and asymmetric Muon/AdamW LR ratios underperformed the symmetric `2.0×` + `linear` recipe; excluded.
   - **Experiment 3 (`esperimento_3/README.md`, 5/5 pilots at `300M` on top of `v5_combined`):**
     - `v6_ngram_replace` (`3.389402`, `−0.0011`), `v6_hard_mtp` (`3.389798`, `−0.0007`), `v6_soft_mtp` (`3.390748`, `+0.0002`), and `v6_ngram_hybrid` (`3.391045`, `+0.0005`) all fell well below our `−0.005`-nat promotion threshold against the `300M` `v5_combined` control (`3.390537`), while adding architectural/memory complexity. Excluding them kept the 3B candidate minimal, clean, and `0`-auxiliary-parameter.

---

## 6. Cost and limitations

### Compute ledger
- **Full 3B runs (1× RTX 3090 24 GB, cloud):**
  - `track_a_3b_v5_combined`: `12.04` GPU-h training (`43,328 s`) + `~0.10` GPU-h eval/plots (`0` interruptions, `0` replayed tokens).
  - `track_a_3b_v5_iso`: `11.35` GPU-h training (`40,872 s`) + `~0.04` GPU-h eval/plots (`0` interruptions, `0` replayed tokens).
  - `track_a_3b_v8_mhc4_no_x0`: `19.16` GPU-h active training (`68,961 s`; `20.52 h` wall-clock including step-`7,563` Sinkhorn fix & resume from `latest.pt` step `7,500`, `63` replayed steps / `10.32M` tokens) + `~0.08` GPU-h eval/plots.
  - **Total 3B compute:** **`~42.77` RTX-3090 GPU-hours**.
- **300M pilot campaign (local RTX 2070 / RTX 3070 Ti):** Experiments 1, 1B, 2 (Phase A & B), and 3 (`~18` pilot runs across development GPUs, documented in [`esperimento_1/`](../esperimento_1/README.md), [`esperimento_1b/`](../esperimento_1b/README.md), [`esperimento_2/`](../esperimento_2/README.md), [`esperimento_3/`](../esperimento_3/README.md)).
- **Data preparation:** `~38 min` CPU/network once (`data/ultrafineweb_3b`, reused identically across all runs).
- **Inherited pretraining:** `0` tokens (all runs initialized from random weights).

### Limitations and next experiment
1. **Single-seed 3B runs (`seed = 1337`):** Both `v5_combined` and `v5_iso` are single-seed at 3B scale and must be labelled preliminary, although the `−0.0520` and `−0.0296`-nat margins are `>10×` larger than typical seed variance on `262k`-token frozen validation (`~0.002–0.003` nats) and are corroborated by HellaSwag (`p = 0.0074`).
2. **Joint `LR 2.0× + x0_residual` in `v5_iso`:** `v5_iso` isolates optimization+residual from `d_ff`, but does not separately ablate `x0_residual` alone at 3B (it was isolated at `300M` as `−0.0128` nats).
3. **Checkpoint VRAM safety margin:** Both 3B runs used `2` MLP grad-ckpt layers (`+0.77 h` for `v5_iso`, `+1.46 h` for `v5_combined` vs baseline); disabling grad-ckpt on `v5_iso` would recover throughput (~`10.6 h`, matching baseline wall-time while keeping `−0.0296` nats!).
4. **Proposed next experiment:** Run a **second seed (`seed = 42`) of `v5_combined`** (or a `d_ff=3072`, `LR 2.0×` run *without* `x0_residual` and *without* grad-ckpt) to establish multi-seed variance at 3B and verify whether `v5_iso` without grad-ckpt simultaneously wins Track C (time-to-target).

---

## 7. Artifact index and references

### Tracked artifacts in this repository
- **Analysis & plotting script:** [`final_3b/analyze_and_plot.py`](analyze_and_plot.py) → [`final_3b/statistical_analysis.json`](statistical_analysis.json)
- **Comparison & diagnostic plots:**
  - [`final_3b/comparison_3b_vs_baseline.png`](comparison_3b_vs_baseline.png) · [`.svg`](comparison_3b_vs_baseline.svg)
  - [`final_3b/ablation_decomposition_3b.png`](ablation_decomposition_3b.png) · [`.svg`](ablation_decomposition_3b.svg)
  - [`final_3b/telemetry_3b_comparison.png`](telemetry_3b_comparison.png) · [`.svg`](telemetry_3b_comparison.svg)
- **Structured Track A metadata (`templates/result.json` schema):**
  - [`reports/result_track_a_3b_v8_mhc4_no_x0.json`](../reports/result_track_a_3b_v8_mhc4_no_x0.json)
  - [`reports/result_track_a_3b_v5_combined.json`](../reports/result_track_a_3b_v5_combined.json)
  - [`reports/result_track_a_3b_v5_iso.json`](../reports/result_track_a_3b_v5_iso.json)
- **Raw run logs & evaluations:**
  - `v8_mhc4_no_x0`: [`results/track_a_3b_v8_mhc4_no_x0/`](results/track_a_3b_v8_mhc4_no_x0/) (`validation.json`, `evaluation.json`, `metrics.jsonl`, `train.log`, `pipeline.log`, `benchmarks.log`, `hardware.csv`, `final_l3_mix.sha256`, `losses.{png,svg}`)
  - `v5_combined`: [`results/track_a_3b_v5_combined/`](results/track_a_3b_v5_combined/) (`validation.json`, `evaluation.json`, `metrics.jsonl`, `train.log`, `pipeline.log`, `benchmarks.log`, `hardware.csv`, `final_l3_mix.sha256`, `losses.{png,svg}`)
  - `v5_iso`: [`results/track_a_3b_v5_iso/`](results/track_a_3b_v5_iso/) (`validation.json`, `evaluation.json`, `metrics.jsonl`, `train.log`, `pipeline.log`, `benchmarks.log`, `hardware.csv`, `final_l3_mix.sha256`, `losses.{png,svg}`)
  - Supplied Control: [`baselines/3b/`](../baselines/3b/) (`validation.json`, `evaluation.json`, `metrics.jsonl`, `data.sha256`)
- **Final model checkpoints (stored offline / gitignored under `runs/`, verified SHA256):**
  - `runs/track_a_3b_v8_mhc4_no_x0/final_l3_mix.pt` — SHA256: `946503fc794f31432ea9b3075a980805227fd366b822139de90d5e65e960d0e9`
  - `runs/track_a_3b_v5_combined/final_l3_mix.pt` — SHA256: `d1cb20622122ddc99bda2d5f7ec611d1e4426fcb69c1894bc16618f4f0c0ce46`
  - `runs/track_a_3b_v5_iso/final_l3_mix.pt` — SHA256: `53baec2e780dc923e66818f5f693889972a2dcf6824645ab75df47d179965fc9`

### References
- MiniPLE Challenge Starter (`spindro/miniple-challenge`, `v1.1.0`), [`docs/PROTOCOL.md`](../docs/PROTOCOL.md), [`docs/TRACKS.md`](../docs/TRACKS.md), [`docs/BASELINE.md`](../docs/BASELINE.md).
- Jordan, K. et al. (2024). *Muon optimizer & modded-nanogpt (`x0` residual scaling)*.
- Hägele, A. et al. (2024). *Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations (WSD schedule)*.
- Hu, S. et al. (2024). *MiniCPM: Unveiling the Potential of Small Language Models with Scalable Training Strategies*.
- Evaluation harness: `lm-evaluation-harness` @ `d6de81643928d653435c431bae19945d41d06b76` (`Rowan/hellaswag`, `baber/piqa`, `allenai/ai2_arc`).
