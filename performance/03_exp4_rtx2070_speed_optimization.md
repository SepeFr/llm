# MiniPLE Exp 4 — Iterative Speed Optimization Campaign (RTX 2070 8 GB, Turing `sm_75`)

**Date:** 2026-12-07  
**Hardware:** `NVIDIA GeForce RTX 2070` (`8,192 MiB` VRAM, Turing `sm_75`, `200 W` factory max power limit, Persistence Mode ON) + Intel `i5-9600K` (`performance` governor) inside `miniple-ubuntu:24.04` Docker (`CUDA 12.8`, `torch==2.8.0`, `torch.compile(default)`, `Liger 0.8.4`, FP16 + `GradScaler`).  
**Strict Invariants:**
- **Zero architecture / mathematical changes:** exact logical batch `20 × 4 × 2048 = 163,840` tok/step, identical weights/optimizer/data/seed, 100% checkpoint compatibility.
- **Verification gate:** **`131/131` unit/CUDA/fuzz tests PASS** (`68.4s`), including **60 new mathematical equivalence & fuzz tests** in [`tests/test_opt9_opt10_equivalence.py`](../tests/test_opt9_opt10_equivalence.py) verified against FP64/FP32 exact references!

---

## 1. Deep Profiling Diagnosis (Faithful `train.py` Emulation)

Running [`performance/deep_profile_training.py`](deep_profile_training.py) (real `MemmapTokenLoader`, `CandidateBuilder.build` + pinned H2D, `torch.compile`, `GradScaler`, `clip_grad_norm_`, `MuonAdamW`) on `v5_combined` (`160.87M`, `d_ff=3696`) and `d4a_swiglu` (`160.87M`, `d_ff=2464`):

- **Zero CPU/data bottleneck:** `data_and_cand_ms = 1.4 – 3.9 ms` (`0.0–0.1%`), `unscale_clip_ms = 9.0 ms` (`0.1%`), `opt_step_ms = 103 ms` (`1.5%`), **`fwd_bwd_ms = 98.2–98.5%`**.
- **Top 4 CUDA Hotspots discovered:**
  1. **Decay / Full-Softmax `aten::add_` + `aten::copy_` explosion (`+713 ms/step`, `9.2%` of Decay!):** `LigerFusedLinearCrossEntropyLoss` splits `BT=8192` into ~32–52 tiny micro-chunks when `V=32,768`, accumulating the `84 MB` FP32 `grad_weight` (`[32768×640]`) and casting `weight` on every micro-chunk (`84.95 ms/chunk = 1,699 ms/step`).
  2. **SwiGLU 2-GEMM overhead (`+1,120` `aten::mm` calls/step = `+190 ms/step`):** separate `fc1(h)` and `fc_up(h)` linear calls read `h` twice from HBM (`9.65 ms/layer`).
  3. **Unused VRAM (`1.5 GiB` idle at `pm=4, mlp_ckpt=2/18`):** `v5_combined` and `d4a_swiglu` only used `6.50–6.63 GiB`, still recomputing `2/18` MLPs unnecessarily.
  4. **`ReLU2MLP` `_to_copy` suspicion (`267.6 ms/step`):** tested explicit `norm.to(dtype) + relu(h)*relu(h)` → `8.92 vs 8.93 ms/layer` (no gain; rejected honestly!).

---

## 2. Accepted & Rejected Optimizations (Opt 9–11)

| Opt | Target Hotspot | Implementation | Micro-bench Gain | Math Equivalence (vs FP64/FP32) | Decision |
|---|---|---|---|---|---|
| **Opt 9** | `SwiGLUMLP` 2 separate GEMMs (`model.py`) | Fused `w13 = torch.cat((fc1.weight, fc_up.weight), dim=0)` + single `F.linear(h, w13).chunk(2, -1)` (keeps `fc1`/`fc_up` separate for Muon!) | `9.65 → 8.93 ms/layer` (**`−260 ms/step`**, `−7.5%`) | `Forward max_abs_diff = 0.00e+00`; 30 CPU fuzz + CUDA compiled PASS | **ACCEPTED** |
| **Opt 10** | `LigerFusedLinearCrossEntropyLoss` micro-chunk HBM thrashing (`model.py`) | `_HybridChunkedLigerCE`: large-chunk (`ce_chunk_size=2048`) FP16 TensorCore GEMM + Liger's single-pass in-place Triton `liger_cross_entropy_kernel` (`1×` weight cast, `4×` FP32 `dw` adds instead of `52×`, `torch.zeros` for `ignore_index=-100`) | **Decay `V=32,768`:** `84.95 → 42.70 ms` (**`2.00×`**, **`−845 ms/step`**)<br>**Stage 1 `V=10,240`:** `20.68 → 13.10 ms` (**`1.58×`**, **`−152 ms/step`**) | `loss_err ≤ 1.91e-6`, `dh_err ≤ 2.65e-8`, `dw_err ≤ 1.92e-7` (**more accurate than stock Liger**); 30 CUDA fuzz cases + full step PASS | **ACCEPTED** |
| **Opt 11A** | Idle VRAM (`1.5 GiB` free on `pm=4`) | Start OOM failsafe ladder at **`mlp_ckpt=0/18`** (`0 → 2 → 6 → 12 → 18`) in `scripts/run_exp4_rtx2070_queue.sh` | `−111 ms/step` Stage 1, `−113 ms/step` Decay (`0` recompute) | Exact (`torch.utils.checkpoint` disabled) | **ACCEPTED** |
| **Opt 11B** | `ReLU2MLP` `norm.to(dtype) + h*h` | Replace `F.relu(h).square()` | `8.92 → 8.93 ms/layer` (`0.0%`) | `0.00e+00` | **REJECTED** |
| **Opt 12A** | `nn.RMSNorm` (`1,080` calls/step) | Replace with `LigerRMSNorm` | `0.521 → 0.571 ms/call` (`−9.6%` slower; Inductor already fuses `nn.RMSNorm` with residuals) | `1.95e-3` | **REJECTED** |
| **Opt 12B** | TorchInductor autotune / CUDA Graphs | `coordinate_descent_tuning=True` / `reduce-overhead` on `_decoder` | `coord_descent`: `+0.5%` (`26,602 → 26,742 tok/s`, 2× compile time); `reduce-overhead`: CUDAGraph buffer overwrite across `grad_accum` chunks | Exact | **REJECTED** |

### Round-2 Roofline Verdict (`v5_combined`, `26,711 tok/s`, `6,133.8 ms/step`, `200 W / 200 W`)
Post-Opt 9/10/11, **`96.1%`** of wall-time is pure hardware-saturated compute: **TensorCore FP16 GEMM (`60.5%`, `3,710 ms`) + CUTLASS FMHA (`18.4%`, `1,129 ms`) + Inductor-fused Triton elementwise/norms (`17.2%`, `1,056 ms`)**, with **`0.0%` GPU idle bubble**, **`0.6%` CE (`36.8 ms`)**, **`1.7%` MuonAdamW (`103 ms`)**, and **`0.1%` CPU data (`3.8 ms`)**. Further double-digit gains are only possible via architectural/training trade-offs (not lossless systems tweaks).

---

## 3. End-to-End Measured Speedup (Faithful `train.py` Loop, RTX 2070 8 GB, `200 W`)

| Configuration (`160.87M` params, `163,840` tok/step) | Before (Exp 2 / Initial Exp 4) | After Opt 9 + 10 + 11 (`pm=4, ckpt=0/18`) | Net Speedup | Peak VRAM (alloc / res) | Est. 300M Pilot |
|---|---:|---:|---:|---:|---:|
| **`v5_combined` Stage 1 (`P=10,240`)** | `23,623 tok/s` *(Exp 2)* / `25,346` *(pm=4,c=2)* | **`26,666 tok/s`** (`6,144 ms/step`) | **`+12.9%`** vs Exp 2 (`+5.2%` vs pm=4,c=2) | `6.79 / 6.83 GiB` | **`~3.22 h`** *(was `3.84 h`)* |
| **`v5_combined` Decay (`V=32,768`)** | `19,754 tok/s` *(Exp 2)* / `21,047` *(pm=4,c=2)* | **`24,203 tok/s`** (`6,770 ms/step`) | **`+22.5%`** vs Exp 2 (**`+15.0%`** vs pm=4,c=2!) | `7.01 / 7.07 GiB` | *(saves `−1,015 ms/step`!)* |
| **`d4a_swiglu` Stage 1 (`P=10,240`)** | `24,622 tok/s` *(pm=4,c=2)* | **`26,448 tok/s`** (`6,195 ms/step`) | **`+7.4%`** (`−459 ms/step`) | `6.80 / 6.85 GiB` | **`~3.26 h`** |
| **`d4a_swiglu` Decay (`V=32,768`)** | `~20,400 tok/s` *(est. stock Liger)* | **`24,094 tok/s`** (`6,800 ms/step`) | **`~+18%`** | `7.01 / 7.05 GiB` | *(matches ReLU² within 0.45%!)* |

*(Even `d4a_swiglu` at 160.87M now matches `ReLU2MLP` within 0.8% — `26,448` vs `26,666 tok/s`!)*

---

## 4. Verification & Reproducibility Artifacts
- Deep profiler: [`performance/deep_profile_training.py`](deep_profile_training.py)
- Micro-benchmarks: [`performance/bench_opt9_hypotheses.py`](bench_opt9_hypotheses.py) · [`performance/bench_opt10_ce.py`](bench_opt10_ce.py) · [`performance/bench_opt10b_hybrid_liger.py`](bench_opt10b_hybrid_liger.py)
- Equivalence + fuzz test suite: [`tests/test_opt9_opt10_equivalence.py`](../tests/test_opt9_opt10_equivalence.py) (`131/131` total tests PASS in `68.4s`)
