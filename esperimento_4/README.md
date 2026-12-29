# Experiment 4 — Parameter Reallocation (`PLE → Backbone`), `mHC4` & Routing/Optimizer Screening (`Webb` Candidate)

> **Budget:** `300,154,880` targets per pilot (`1,832 × 163,840`, `seed = 1337`, random init) · **Entry Control:** `v5_combined` (`Hubble`, `3.390537` CE) · **Selected Architecture (`v8_mhc4_no_x0` / Webb):** **`3.314870` CE (`−75.7 mN` vs Hubble, `−192.1 mN` vs stock `1×` ctrl)** · **3B Outcome:** Verified at full `3B` scale → **`2.890307` CE (`−117.9 mN` vs Baseline)** in [`final_3b/REPORT.md`](../final_3b/REPORT.md).

![Experiment 4 Phase A–C Screening Summary](results/exp4_screening_summary.png)

---

## 1. Question & Hypothesis

Experiments 1–3 and the `3B` Hubble factorial ablation (`v5_iso` vs `v5_combined`) revealed that dense Transformer capacity scales strongly (`1.6×` amplification from `300M` to `3B`), whereas **`37.75M` parameters (`25.8%` of the baseline)** sit inside the sparse `ple_embedding` lookup table (`ple_dim = 64`), where each row receives a direct gradient only when its token occurs.

Experiment 4 tests a staged sequence of hypotheses (26 completed `300M` endpoints, one failed configuration and one compiler abort, `155.02` logged GPU-hours on RTX 2070 FP16):
- **Phase A (Screening, 8 pilots):** Halve `ple_dim: 64 → 32` (freeing `18.87M` params) and compare three parameter-matched reinvestments — wider FFN (`D1A`), deeper `22L` (`D1C`), or wider `d_model=768` with `12/4` GQA (`D1D`) — alongside full-softmax Stage 1 (`D2`), `LR 2.5×` (`D3A`), `45%` cooldown (`D3C`), iso-param `SwiGLU` (`D4A`), and `wd=0.05` (`D4B`).
- **Phases B–D (Backbone refinement):** Combine `D1D + D3A` (`v7_combined`), test `ple_dim=16`, wider `d_model=896`, depth `20L` vs `22L`, AdamW betas `(0.85, 0.99)`, extra global attention, and Muon variants (`Cautious WD`, `NorMuon`).
- **Phase E & `v8` (Manifold-Constrained Hyper-Connections, Xie et al., arXiv:2512.24880):** Replace the single residual stream with `4` parallel residual streams mixed via Sinkhorn-Knopp doubly-stochastic matrices (`mHC4`, `20` iters), then ablate `x0_residual`, EMA, value embeddings, and `Polar Express + NorMuon`.
- **`v9`–`v11` (Routing cost, `x0 × optimizer` factorial, & weight-tied depth):** Test whether `mHC2` (`v9.1`), static residual mixing (`v9.2`), `Polar Express + NorMuon` without `x0` (`v10`), or repeating middle blocks `8..11` (`v11`) improve the quality–compute frontier, plus frozen-checkpoint stream-collapse probes.

## 2. Protocol & Controlled Setup

- **Invariants:** `seed = 1337`, `300,154,880` logical targets (`1,832 × 163,840`, `916` L2 / `366` stable mix / `550` decay unless noted), canonical corpus (`baselines/3b/data.sha256` `6/6 OK`), total parameters `≤ 161,145,617` (`0` auxiliary params).
- **Hardware & Evaluation:** All 26 completed screening runs use `1× RTX 2070` (`8 GB`, `FP16 + GradScaler + SDPA + Liger`, logical `20 × 4`). We evaluate each completed checkpoint independently on frozen `val_l2.bin` (`128 × 2048`) via `scripts/evaluate_loss.py`.
- **Decision thresholds:** Primary promotion threshold `Δ ≤ −5 mN` against the stage's direct parent control; intermediate refinement steps (`PLE16`, `20L`) used a `−3 mN` continuation rule and are explicitly disclosed as sub-`5 mN` steps.

## 3. Results

### 3.1 Phase A — Eight Screening Pilots vs. `v5_combined` (`3.390537` CE)

| Arm | Modification vs. `v5_combined` (`160.87M`) | Unique Params | Frozen Val CE ↓ | Δ vs `v5` | Decision |
|---|---|---:|---:|---:|---|
| **`D1D`** | **`ple_dim=32, d_model=768, 12/4 heads, d_ff=3152`** | `160,871,484` | **`3.361672`** | **`−28.86 mN`** | **Promoted (#1)** |
| `D1C` | `ple_dim=32, n_layers=22, d_ff=3456` | `160,782,492` | `3.376517` | `−14.02 mN` | Promoted (2nd) |
| **`D3A`** | **`Peak LR 2.5× (AdamW 1.5e-3 / Muon 2.0e-3)`** | `160,873,012` | **`3.378852`** | **`−11.68 mN`** | **Promoted (#2)** |
| `D1A` | `ple_dim=32, d_ff=4560` (wider FFN only) | `160,798,708` | `3.388007` | `−2.53 mN` | Below threshold |
| `D4A` | Iso-param `SwiGLU` (`d_ff=2464`) | `160,873,012` | `3.391701` | `+1.16 mN` | Rejected |
| `D2` | Full-vocab softmax from step 1 (`--sampled-softmax off`) | `160,873,012` | `3.392631` | `+2.09 mN` | Rejected |
| `D4B` | Muon `weight_decay = 0.05` | `160,873,012` | `3.392681` | `+2.14 mN` | Rejected |
| `D3C` | `45%` linear cooldown (`1008 + 824` steps) | `160,873,012` | `3.393755` | `+3.22 mN` | Rejected |

### 3.2 Phases B–E — Backbone Refinement & `mHC4` Breakthrough

| Step | Run (`pilot_300m_`) | Change vs. Direct Parent | Unique Params | Frozen Val CE ↓ | Δ vs Parent | Decision |
|---|---|---|---:|---:|---:|---|
| B0 | `v7_combined` | `D1D + D3A` (`d=768, 18L, PLE32, LR 2.5×`) | `160,871,484` | `3.352985` | `−8.69 mN` (vs `D1D`) | New baseline |
| B1 | `v7b_ple16_dm768` | `ple_dim: 32 → 16` (`d_ff=3520`) | `160,944,924` | `3.349838` | `−3.15 mN` (vs `B0`) | Continued (`>3 mN`) |
| B2 | `v7b_dm896_l16_ple32` | `d_model=896, 16L, PLE32` | `160,872,960` | `3.364637` | `+11.65 mN` (vs `B0`) | Rejected |
| C1 | `v7c_ple16_dm768_l20` | `n_layers: 18 → 20` (`d_ff=3024`) | `160,794,200` | `3.346738` | `−3.10 mN` (vs `B1`) | Continued (`>3 mN`) |
| C2 | `v7c_adamw_b185_b299` | AdamW `(0.85, 0.99)` on `B1` | `160,944,924` | `3.350857` | `+1.02 mN` (vs `B1`) | Rejected |
| C3 | `v7c_more_global_attn` | `8G / 10L` global attention on `B1` | `160,944,924` | `3.349440` | `−0.40 mN` (vs `B1`) | Rejected |
| D1 | `v7d_ple16_dm768_l22` | `n_layers: 20 → 22` (`d_ff=2624`) | `160,840,084` | `3.348898` | `+2.16 mN` (vs `C1`) | Rejected |
| D2 | `v7d_cautious_wd` | Muon `--cautious-wd` on `C1` | `160,794,200` | `3.350323` | `+3.59 mN` (vs `C1`) | Rejected |
| D3 | `v7d_normuon` | `--normuon` on `C1` | `160,794,200` | `3.345884` | `−0.85 mN` (vs `C1`) | Below threshold |
| **E1** | **`v7e_mhc4`** | **4-stream dynamic `mHC4` (`+1,080` params) on `C1`** | `160,795,280` | **`3.320129`** | **`−26.61 mN` (vs `C1`)** | **Promoted (Major)** |

![Experiment 4 Pareto & Decomposition (Phases A–C)](results/exp4_pareto_and_decomposition.png)

### 3.3 Phases `v8`–`v11` — `x0` Ablation, Routing Cost, Optimizer `2 × 2` & Weight-Tied Depth

| Run (`pilot_300m_`) | Change vs. `E1` (`3.320129`) / `v8_no_x0` (`3.314870`) | Unique Params | Frozen Val CE ↓ | Δ vs Ref | tok/s (2070) | Decision |
|---|---|---:|---:|---:|---:|---|
| **`v8_mhc4_no_x0` (Webb)** | **Remove `--x0-residual` from `E1` (`−40` scalars)** | **`160,795,240`** | **`3.314870`** | **`−5.26 mN` vs `E1`** | `8,340` | **SELECTED FOR 3B** |
| `v8_mhc4_ema` | Weight averaging (EMA) from `E1` | `160,795,280` | `3.320314` | `+0.18 mN` vs `E1` | `7,643` | Rejected |
| `v8_mhc4_vembed` | Per-layer value embeddings on `E1` | `160,795,280` | `3.322662` | `+2.53 mN` vs `E1` | `7,928` | Rejected |
| `v8_mhc4_polar_normuon_retry1` | `Polar Express + β-warmup + NorMuon` (with `x0`) | `160,795,280` | `3.311819` | `−8.31 mN` vs `E1` | `7,946` | Tested without `x0` in `v10` |
| `v9_mhc2_dff3008` | `4 → 2` streams, `d_ff: 2928 → 3008` (no `x0`) | `160,794,600` | `3.336956` | `+22.09 mN` vs `v8_no_x0` | `9,591` (`+15%`) | Rejected (fails quality & speed) |
| `v9_mhc4_static_res_dff2928` | Static residual mixing matrix `M` (no `x0`) | `158,829,120` | `3.329908` | `+15.04 mN` vs `v8_no_x0` | `8,510` (`+1.9%`) | Rejected |
| `v10_mhc4_no_x0_polar_normuon` | `Polar Express + β-warmup + NorMuon` (no `x0`) | `160,795,240` | `3.311879` | `−2.99 mN` vs `v8_no_x0` | `8,351` | Below `5 mN` threshold (keep plain Muon) |
| `v11_mhc4_no_x0_repeat8to11` | Repeat blocks `8..11` twice (`24` effective blocks) | `160,795,240` | `3.322440` | `+7.57 mN` vs `v8_no_x0` | `7,074` | Rejected |

![v9 Routing Comparison](results/v9_summary.png)
![v10 and v11 Comparison](results/v10_v11_summary.png)

## 4. Analysis & Ablations

- **Why `PLE → d_model=768` (`D1D`) dominates `PLE → FFN` (`D1A`):** Halving `ple_dim` frees `18.87M` sparse lookup parameters. Reinvesting them into `d_model=768` with `12/4` GQA (`12 × 64 = 768` full-width attention) outperforms widening only the FFN (`D1A`) by **`26.34 mN`** (`−28.86` vs `−2.53 mN`). Pushing further to `d_model=896` at `16L` (`B2`) regresses by `+11.65 mN`, while `20L / d=768 / PLE16` (`C1`) hits the depth–width sweet spot before `22L` (`D1`, `+2.16 mN`) starves the FFN.
- **Sign reversal of `x0_residual` under `mHC4`:** On the 1-stream model (Experiment 2), `x0_residual` improved CE by `−12.82 mN`. On 4-stream `mHC4`, removing `x0_residual` *improved* CE by **`−5.26 mN`** (`3.3201 → 3.3149`) while cutting VRAM (`6.56 → 6.17 GiB`) and speeding up training (`7,978 → 8,340 tok/s`). Four doubly-stochastic streams already preserve initial token representations across depth; adding the same `x0` broadcast to all 4 streams perturbs routing.
- **Why 4 dynamic streams are load-bearing (`v9` & frozen stream-collapse probe):** Cutting streams from `4 → 2` (`mHC2`, compensating with `d_ff=3008`) loses **`+22.09 mN`**, and replacing token-dependent mixing `M` with a static learned matrix (`v9.2`) loses **`+15.04 mN`** for only `+1.9%` speedup. Independently, collapsing the 4 streams to their mean at block 10 on frozen checkpoints costs **`+103.40 mN`** (`+161.18 mN` for `mHC2`) and `0.00 mN` at block 20, proving the streams carry distinct information through depth.
- **Sub-additive `x0 × optimizer` interaction (`v10`):** The `Polar Express + β-warmup + NorMuon` package gained `−8.31 mN` *with* `x0` (`E1 → v8_retry1`) but only `−2.99 mN` *without* `x0` (`v8_no_x0 → v10`, ending within `0.06 mN` of each other: `3.311819` vs `3.311879`). Because `−2.99 mN` fell short of the `−5 mN` threshold on a single seed, we selected the simpler **`v8_mhc4_no_x0` (Webb)** with standard Muon for the final `3B` run.

## 5. Limitations & Negative Findings

- **Compute & replay accounting:** The complete generated ledger ([`results/ledger.md`](results/ledger.md)) sums **`155.02` logged GPU-hours** across 26 endpoints and 1 compiler abort (`v8_mhc4_polar_normuon`). The configuration failure (`v7_decay45pct_failed_cfg`) produces no trainer events. The ledger records at least `341` replayed steps (`55,869,440` discarded exposures across restarts; never credited toward logical token counts).
- **Single seed (`1337`) on public `val_l2`:** Repeated screening decisions on the public validation holdout can introduce selection bias; `PLE16` (`−3.15 mN`) and `20L` (`−3.10 mN`) fell below `5 mN` individually. The combined selection **`v8_mhc4_no_x0` (Webb)** was therefore validated end-to-end from scratch at full `3B` tokens (`2.890307` CE, `−117.9 mN` vs Baseline, `+2.50 pp` macro accuracy across 4 zero-shot benchmarks) in [`final_3b/REPORT.md`](../final_3b/REPORT.md).

## 6. Artifacts & Reproduction

Each of the 28 run directories contains a trainer log. The [v11 checkpoint](results/pilot_300m_v11_mhc4_no_x0_repeat8to11/validation.json) scores **3.322440 CE** at step 1,832. The [Git commits](../reports/PROPOSAL_TRACK_A.md#experiment-4-commits) identify the archived results.

- **Complete ledger & matched-step tables:** [`results/ledger.md`](results/ledger.md), [`results/v8_matched_1500.md`](results/v8_matched_1500.md), [`results/v9_matched.md`](results/v9_matched.md), [`results/v10_v11_matched.md`](results/v10_v11_matched.md), [`results/summary_stats_exp4.json`](results/summary_stats_exp4.json), [`results/summary.txt`](results/summary.txt).
- **Analysis, audit & probe scripts:** [`analyze_exp4.py`](analyze_exp4.py), [`audit.py`](audit.py), [`probe_mhc.py`](probe_mhc.py), [`probe_streams.py`](probe_streams.py), plus [`scripts/analyze_runs.py`](../scripts/analyze_runs.py) and [`scripts/plot_runs.py`](../scripts/plot_runs.py).
- **Re-running offline audits and plots (CPU, no training):**
  ```bash
  CUDA_VISIBLE_DEVICES="" .venv/bin/python -m esperimento_4.audit
  CUDA_VISIBLE_DEVICES="" .venv/bin/python esperimento_4/analyze_exp4.py
  ```
- **Code & tests:** [`model.py`](../model.py), [`mhc_kernels.py`](../mhc_kernels.py), [`muon.py`](../muon.py), [`tests/test_exp4_features.py`](../tests/test_exp4_features.py), [`tests/test_mhc.py`](../tests/test_mhc.py), [`tests/test_mhc_static.py`](../tests/test_mhc_static.py), [`tests/test_mhc_fused_pre.py`](../tests/test_mhc_fused_pre.py), [`tests/test_phase_d_muon.py`](../tests/test_phase_d_muon.py), [`tests/test_v8_optimizations.py`](../tests/test_v8_optimizations.py).
