# Experiment 2 — Optimization, Residual Connectivity & MLP Capacity (`Hubble` Candidate)

> **Budget:** `300,154,880` targets (`1,832 × 163,840`, `seed = 1337`, random init) · **Control:** `v3_lr15x_control` (`1.5×` LR) → `3.445494` CE · **Phase A:** 8 isolated pilots across 4 orthogonal families (`−5 mN` promotion threshold) · **Phase B (`v5_combined` / Hubble):** **`3.390537` CE (`−55.0 mN` vs `1.5×` ctrl, `−116.5 mN` vs `1.0×` ctrl)** · **Decision:** Promote `v5_combined` and its iso-parameter ablation `v5_iso` to full 3B validation ([`final_3b/`](../final_3b/README.md)).

![Experiment 2 Phase A — 8 Isolated Pilots vs 1.5x Control](results/v4_phase_a_comparison.png)

---

## 1. Question & Hypothesis

Starting from the calibrated `1.5×` LR working baseline (`v3_lr15x_control`, `3.445494`), we systematically isolated four orthogonal levers in **Phase A** (8 pilots, one main factor at a time) before combining only promoted winners (`Δ ≤ −5 mN`) in **Phase B**:

1. **Family 1 — WSD Cooldown Geometry (`1 - sqrt(t)` and `cosine` vs. stock `linear`):** Following Hägele et al. (arXiv:2405.18392), test whether curved cooldown schedules outperform linear decay under elevated LR. Tested via exact Stage-1 branching from `v3_lr15x_control/stage1_end.pt` (`step 1,282`), which is bit-for-bit identical to training from step 0 because `wsd_lr()` is identical over `[0, stage1_steps)`.
2. **Family 2 — Peak LR Ceiling (`2.0×` symmetric vs. asymmetric Muon `2.25×`):** Test whether both AdamW (`1.2e-3`) and Muon (`1.6e-3`) benefit from doubling LR, or whether pushing only Muon (`9e-4 / 1.8e-3`) performs better.
3. **Family 3 — Zero-Overhead Cross-Layer Residuals (`--value-residual` vs. `--x0-residual`):** Compare ResFormer-style value blending from layer 0 ($V^{(0)}$ via `+34` sigmoid scalars, arXiv:2410.17897) against modded-nanoGPT per-layer affine mixing with the initial token embedding $x_0$ ($x'_\ell = \alpha_\ell x_\ell + \beta_\ell x_0$, `+36` scalars, identity-initialized $\alpha_\ell=1, \beta_\ell=0$, AdamW `wd=0`).
4. **Family 4 — Legal MLP Width Expansion (`d_ff = 3648` and `3696`):** Following Experiment 1's finding that MLP width is load-bearing, expand `ReLU²` FFN width up to the Track A `+10%` cap (`161,145,617` parameters).

## 2. Protocol & Controlled Setup

- **Invariants:** `seed = 1337`, `300,154,880` targets (`1,832 × 163,840`), canonical corpus (`baselines/3b/data.sha256` `6/6 OK`), `916` L2 + `366` stable mix + `550` decay mix (`pr360` Stage 1 → full vocab in decay).
- **Hardware:** Phase A (8 pilots) ran on `1× RTX 2070` (`FP16 + GradScaler + SDPA + Liger`, `23.262` total GPU-hours, `0` skips); Phase B (`v5_combined`) ran on `1× RTX 3070 Ti` (`BF16 + FA2 + Liger`, `2.507` GPU-hours, `0` skips).
- **Pre-launch Safety Gate Finding:** An initial Phase A queue launch aborted *before* training started during CUDA verification tests due to a `torch.compile` Dynamo specialization limit in `muon.py`. The root cause was fixed and locked behind `103/103` passing tests before relaunching (full report in [`reports/experiment_02_failure.md`](../reports/experiment_02_failure.md)).

## 3. Results

### Phase A — Eight Isolated Pilots (RTX 2070 FP16, `0` skips)

| Family | Run (`pilot_300m_`) | Key Change | Unique Params | Frozen Val CE ↓ | Δ vs `v3_ctrl` (`1.5×`) | Δ vs `v2_ctrl` (`1.0×`) | PPL ↓ | GPU-h | SHA256 `final_l3_mix.pt` | Decision |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---|
| Ref `1.0×` | `v2_control` | Stock `6e-4 / 8e-4` | `146,496,016` | `3.506998` | `+61.50 mN` | `0.00 mN` | `33.35` | `3.277` | — | Formal `1×` ctrl |
| **Ctrl `1.5×`** | **`v3_lr15x_control`** | `9e-4 / 1.2e-3`, `linear` | `146,496,016` | **`3.445494`** | **`0.00 mN`** | `−61.50 mN` | `31.36` | `3.268` | `058ceeaeb5a0...` | **Phase A Baseline** |
| F1 Cooldown | `v4_cooldown_sqrt` | `1 - sqrt(t)` (from step 1282) | `146,496,016` | `3.451458` | `+5.96 mN` | `−55.54 mN` | `31.55` | `1.126*` | `b19345174e55...` | Rejected (`linear` wins) |
| F1 Cooldown | `v4_cooldown_cosine` | `cosine` (from step 1282) | `146,496,016` | `3.453430` | `+7.94 mN` | `−53.57 mN` | `31.61` | `1.126*` | `bd7addabcc75...` | Rejected (`linear` wins) |
| **F2 Peak LR** | **`v4_lr20x_sym`** | **`1.2e-3 / 1.6e-3` (`2.0×`)** | `146,496,016` | **`3.421972`** | **`−23.52 mN`** | **`−85.03 mN`** | **`30.63`** | `3.274` | `4e0c605b1bf8...` | **PROMOTED (#1)** |
| F2 Peak LR | `v4_lr_asym_muon18` | `9e-4 / 1.8e-3` (Muon `2.25×`) | `146,496,016` | `3.428127` | `−17.37 mN` | `−78.87 mN` | `30.82` | `3.272` | `58eb1655ea5e...` | 2nd in F2 |
| F3 Residual | `v4_value_residual` | `--value-residual` (`+34`) | `146,496,050` | `3.442257` | `−3.24 mN` | `−64.74 mN` | `31.26` | `3.383` | `98397e27c0fe...` | Below threshold |
| **F3 Residual** | **`v4_x0_residual`** | **`--x0-residual` (`+36`)** | `146,496,052` | **`3.432672`** | **`−12.82 mN`** | **`−74.33 mN`** | **`30.96`** | `3.392` | `3a7291a0d843...` | **PROMOTED (#3)** |
| F4 MLP Width | `v4_dff3648` | `--d-ff 3648` (`+9.06%`) | `159,767,056` | `3.432016` | `−13.48 mN` | `−74.98 mN` | `30.94` | `3.848` | `26b25837653f...` | 2nd in F4 |
| **F4 MLP Width** | **`v4_dff3696`** | **`--d-ff 3696` (`+9.81%`)** | `160,872,976` | **`3.431357`** | **`−14.14 mN`** | **`−75.64 mN`** | **`30.92`** | `3.841` | `a35a2432a685...` | **PROMOTED (#2)** |

*\* Branched from `runs/pilot_300m_v3_lr15x_control/stage1_end.pt` (`SHA256: f2a7ff50d079...`, `90,112,000` decay tokens).*

### Phase B — Combined Candidate (`v5_combined` / Hubble, RTX 3070 Ti BF16)

| Run | Combined Factors | Unique Params | Frozen Val CE ↓ | Δ vs `v3_ctrl` | Δ vs `v2_ctrl` | PPL ↓ | GPU-h | Final Grad | Skips | SHA256 `final_l3_mix.pt` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`pilot_300m_v5_combined`** | `linear` + `LR 2.0×` + `--x0-residual` + `--d-ff 3696` | `160,873,012` (`+9.81%`) | **`3.390537`** | **`−54.96 mN`** | **`−116.46 mN`** | **`29.68`** | `2.507` | `0.1416` | `0` | `c302233a9a85...` |

## 4. Analysis & Ablations

1. **Linear cooldown wins at the finish line:** `1 - sqrt(t)` led by up to `−28 mN` mid-cooldown (`steps 1375–1625`), but its flat tail prevented final convergence over the last `82` steps (`1750 → 1832`), where `linear` overtook both `sqrt` (`−6.0 mN`) and `cosine` (`−7.9 mN`).
2. **Symmetric `2.0×` LR beats asymmetric Muon:** Doubling both AdamW and Muon (`1.2e-3 / 1.6e-3`) beats raising only Muon to `1.8e-3` by `−6.16 mN` (`3.4220` vs `3.4281`) and finishes with the lowest gradient norm (`0.1473`), confirming that embeddings/PLE also benefit from higher LR.
3. **`x0` residual beats Value Residual by `4×`:** Direct per-layer affine mixing with the full-width input embedding $x_0$ (`−12.82 mN`, `+36` scalars) outperforms layer-0 value mixing (`−3.24 mN`, `+34` scalars).
4. **Super-additive combination in Phase B:** Summing the three isolated gains predicted `−50.48 mN` (`~3.395`); the measured combined run `v5_combined` reached **`3.390537`** (`−54.96 mN`, `PPL 29.68`). This candidate (**Hubble**) and its iso-parameter ablation (**Hubble ISO**) were subsequently verified at full `3B` tokens in [`final_3b/`](../final_3b/README.md).

## 5. Limitations & Negative Findings

- `1 - sqrt(t)` cooldown, `cosine` cooldown, and `--value-residual` failed the `−5 mN` promotion threshold and were discarded.
- Phase A ran on RTX 2070 FP16 whereas Phase B ran on RTX 3070 Ti BF16; both use identical logical batches (`20 × 4`), corpus hashes, and frozen validation protocol, and `v5_combined` was verified at full `3B` scale on RTX 3090 BF16.

## 6. Artifacts & Reproduction

- **Aggregated stats & plots:** [`results/summary_stats.json`](results/summary_stats.json), [`results/summary.txt`](results/summary.txt), [`results/v4_phase_a_comparison.png`](results/v4_phase_a_comparison.png).
- **Per-run raw logs (`metrics.jsonl`, `validation.json`, `train.log`, `losses.png`/`.svg`):** [`results/`](results/).
- **Code & tests:** [`model.py`](../model.py), [`train.py`](../train.py), [`muon.py`](../muon.py), [`tests/test_exp2_features.py`](../tests/test_exp2_features.py), [`reports/experiment_02_failure.md`](../reports/experiment_02_failure.md).
- **Reproduction:** Launch `.venv/bin/python train.py` with the exact flags logged in the `start` event of each run's `results/<run_name>/metrics.jsonl`.
