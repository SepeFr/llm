# Final Track A 3B Runs — `Webb` (`v8_mhc4_no_x0`), `Hubble` (`v5_combined`), and `Hubble ISO` (`v5_iso`)

> **Retained schedule:** `2,999,910,400` predicted next-token targets (`18,310 × 163,840`, `seed = 1337`, random init, `1× RTX 3090 24 GB`, `BF16 + FA2 + Liger`, `6/6` canonical data hashes OK, `0` skipped steps) · **Target:** Frozen `val_l2` CE `≤ 3.008244` · **Flagship Result (`Webb`):** **`2.890307` CE (`−117.9 mN`, `PPL 18.00`, `+2.50 pp` macro 4-task accuracy)**.
> **Exposure budget:** Hubble and Hubble ISO meet the exact budget. Webb replayed 10,321,920 targets for 3,010,232,320 total exposures (+0.344%). See [restart accounting](../README.md#webb-restart-and-token-accounting).
>
> **Full Reports:** Extended technical report ([`REPORT.md`](REPORT.md)) · Final 2-page CVPR report ([`report/main.pdf`](../report/main.pdf)).

![Final 3B Summary — Val CE Δ and Trajectory vs Baseline 3B](results/final_3b_summary.png)
![3B Validation CE Curves — Baseline vs Hubble ISO vs Hubble vs Webb](../report/figures/curves_3b.png)

---

## 1. Question & Hypothesis

Can the architecture and optimization improvements screened at `300M` tokens ([Experiments 1–4](../README.md)) transfer cleanly to the full Track A `3B` budget (`2,999,910,400` targets) within the `±10%` parameter band (`≤ 161,145,617` parameters), beating the supplied assignment control (`3.008244` CE) on both frozen validation cross-entropy and full zero-shot benchmarks — and how much of the gain survives at strict iso-parameter size?

We completed three full `3B` runs from random initialization:
1. **`Hubble` (`track_a_3b_v5_combined`):** `LR 2.0×` + `--x0-residual` + widened `ReLU²` FFN (`d_ff = 3696`, `160.87M` params).
2. **`Hubble ISO` (`track_a_3b_v5_iso`):** Exact iso-parameter ablation isolating `LR 2.0×` + `--x0-residual` at stock `d_ff = 3072` (`146.50M` params = `+36` scalars).
3. **`Webb` (`track_a_3b_v8_mhc4_no_x0`, flagship):** Reallocated backbone (`20L, d_model=768, 12/4 GQA, PLE16, d_ff=2928`) + 4-stream dynamic `mHC4` (`20` log-domain Sinkhorn iters, no `x0`) + `LR 2.5×` (`160.80M` params).

## 2. Protocol & Controlled Setup

- **Canonical Data & Validation:** `data/ultrafineweb_3b` verified `6/6 OK` against [`baselines/3b/data.sha256`](../baselines/3b/data.sha256); immutable `val_l2.bin` (`128 × 2048 = 262,144` targets) and `tokenizer.json` verified via `scripts/verify_artifacts.py --checkpoints none`.
- **Precision & Kernels:** All three runs trained on `1× NVIDIA RTX 3090 (24 GB)` in `BF16 + FlashAttention-2 + Liger`. For **Webb**, custom `@torch.library.custom_op` Triton kernels (`0` graph breaks, `_FusedMHCPreN4`, async `_HybridChunkedLigerCE`, commit `9949979`) accelerated training `2.46×` (`18.5k → 45.4k tok/s`), allowing `ckpt = 0` at `--physical-micro-batch 10`.
- **Interruption Disclosure (Webb):** At step `7,563`, extreme logit spread (`[-95, +76]`) caused FP32 exp-space Sinkhorn backward underflow/NaN. After deploying exact division-free log-domain Sinkhorn-Knopp (commit `833bc8e`, FP64 parity `< 1e-7`), training resumed cleanly from `latest.pt` (step `7,500`, `63` replayed steps / `10.32M` tokens, explicitly logged in `reports/result_track_a_3b_v8_mhc4_no_x0.json`) and finished at step `18,310` with `0` skips.

## 3. Results

| Metric | Baseline 3B *(supplied)* | **Hubble ISO** (`v5_iso`) | **Hubble** (`v5_combined`) | **Webb** (`v8_mhc4_no_x0`) |
|---|---:|---:|---:|---:|
| **Architecture & LR** | Stock (`18L, d=640, PLE64, d_ff=3072, LR 1×`) | `d_ff=3072, LR 2.0×, x0` | `d_ff=3696, LR 2.0×, x0` | `20L, d=768, 12/4, PLE16, d_ff=2928, mHC4, LR 2.5×` |
| **Unique / Deployed Params** | `146,496,016` | `146,496,052` (`+36`) | `160,873,012` (`+9.81%`) | **`160,795,240`** (`+9.76%`, cap `≤ 161.15M`) |
| **Auxiliary Params** | `0` | `0` | `0` | `0` |
| **Frozen Val CE ↓ (`val_l2`, BF16 b=20)** | `3.0082440` | `2.9786722` | `2.9561984` | **`2.8903067`** |
| **Δ CE vs. Baseline (nats)** | `—` | `−0.0295718` | `−0.0520455` | **`−0.1179372`** |
| **Frozen Val Perplexity ↓** | `20.2518` | `19.6617` (`−2.91%`) | `19.2247` (`−5.07%`) | **`17.9988`** (`−11.12%`) |
| **1st Target Crossing (`≤ 3.008244`)** | step `18,310` (`3.000B`) | step `17,500` (`2.867B`) | step `16,750` (`2.744B`) | **step `15,250` (`2.499B`, `3.0053`)** |
| **Active GPU-hours (1× RTX 3090)** | `10.58 h` *(endpoint)* | `11.35 h` (`2` MLP ckpt) | `12.04 h` (`2` MLP ckpt) | `19.16 h` (`ckpt=0`, `1` resume @7500) |
| **Peak VRAM (alloc / res)** | `19.25 GiB` | `18.76 / 18.78 GiB` | `21.97 / 22.11 GiB` | `19.94 / 20.23 GiB` |
| **HellaSwag `acc_norm` (`n=10,042`)** | `32.60%` | `33.89%` (`+1.28 pp`) | `34.39%` (`+1.78 pp`) | **`36.27%`** (`+3.66 pp`, `p=4.5×10⁻⁸`) |
| **PIQA `acc` (`n=1,838`)** | `64.85%` | `64.20%` | `64.58%` | **`66.49%`** (`+1.63 pp`) |
| **ARC-Easy `acc` (`n=2,376`)** | `54.63%` | `54.67%` | `54.25%` | **`57.95%`** (`+3.32 pp`, `p=0.021`) |
| **ARC-Challenge `acc_norm` (`n=1,172`)** | `26.37%` | `25.77%` | `25.85%` | **`27.73%`** (`+1.37 pp`) |
| **Official 4-Task Macro Avg ↑** | `44.61%` | `44.63%` | `44.77%` | **`47.11%`** (**`+2.50 pp`**) |

## 4. Analysis & Ablations

- **Hubble Factorial Decomposition (`Hubble ISO` vs. `Hubble`):** At strict iso-parameter size (`+36` scalars), `LR 2.0× + x0` captures **`56.82%`** of Hubble's gain (`−29.6 mN`). Notably, `Hubble ISO` trails the baseline by `+3.2 mN` at the end of the high-LR stable plateau (`2.09B` tokens) and then drops `−32.8 mN` during linear cooldown. Widening `d_ff: 3072 → 3696` contributes an orthogonal, constant offset of `−22.5 mN` (`43.18%`).
- **Webb Leap (`−65.9 mN` over Hubble at matched size):** Reallocating `PLE64 → PLE16` into `20L / d=768 / 12-4 GQA`, adding 4-stream dynamic `mHC4` (removing `x0`), and pushing LR to `2.5×` yields **`−117.9 mN`** over the baseline (`−11.1%` perplexity), crosses the baseline's final CE `501M` tokens early (`−16.7%` budget), and delivers statistically significant downstream gains on HellaSwag (`+3.66 pp`, `p = 4.5×10⁻⁸`) and ARC-Easy (`+3.32 pp`, `p = 0.021`).

![Hubble Factorial Decomposition & Zero-Shot Benchmarks](ablation_decomposition_3b.png)
![Hubble Telemetry Comparison](telemetry_3b_comparison.png)

## 5. Limitations & Negative Findings

- Single seed (`1337`) evaluated on the public frozen `val_l2` development holdout and public zero-shot benchmarks.
- While Hubble's `−52.0 mN` gain is decomposed at `3B` via `Hubble ISO`, the `−65.9 mN` jump from Hubble to Webb combines `PLE → backbone` reallocation, `LR 2.5×`, and `mHC4` (no `x0`); their individual contributions are isolated at `300M` in [Experiment 4](../esperimento_4/README.md) rather than separately at `3B`.
- The three runs used 42.55 active training GPU-hours plus about 0.22 GPU-hours for evaluation and plots. See [campaign costs](../reports/README.md#compute-accounting).

## 6. Artifacts & Reproduction

- **Extended Technical Report:** [`REPORT.md`](REPORT.md) · **Analysis Script & Stats:** [`analyze_and_plot.py`](analyze_and_plot.py), [`statistical_analysis.json`](statistical_analysis.json).
- **Structured `result.json` metadata:**
  - [`reports/result_track_a_3b_v8_mhc4_no_x0.json`](../reports/result_track_a_3b_v8_mhc4_no_x0.json) (`SHA256: 946503fc794f31432ea9b3075a980805227fd366b822139de90d5e65e960d0e9`)
  - [`reports/result_track_a_3b_v5_combined.json`](../reports/result_track_a_3b_v5_combined.json) (`SHA256: d1cb20622122ddc99bda2d5f7ec611d1e4426fcb69c1894bc16618f4f0c0ce46`)
  - [`reports/result_track_a_3b_v5_iso.json`](../reports/result_track_a_3b_v5_iso.json) (`SHA256: 53baec2e780dc923e66818f5f693889972a2dcf6824645ab75df47d179965fc9`)
- **Raw logs, plots & evaluations:** [`results/track_a_3b_v8_mhc4_no_x0/`](results/track_a_3b_v8_mhc4_no_x0/), [`results/track_a_3b_v5_combined/`](results/track_a_3b_v5_combined/), [`results/track_a_3b_v5_iso/`](results/track_a_3b_v5_iso/).
- **Exact reproduction commands:** Documented in the root [`README.md`](../README.md) and in [`REPORT.md`](REPORT.md).
