# MiniPLE — In-Depth Systems Profiling & Optimization Analysis (Turing `sm_75`)

**Date**: 2026-11-26  
**Target Model**: `MiniPLE` v2 (`146,496,016` parameters, 18 layers, `d_model=640`, `d_ff=3072`, GQA `8/2`, `head_dim=64`, pattern `GGLLLGLLLGLLLGLLLG`, `local_window=256`, `ple_dim=64`, `vocab_size=32,768`, `seq_len=2048`)  
**Constraint**: Strictly systems/implementation optimizations — **zero architecture changes, zero parameter-count changes, 100% checkpoint compatibility, and full mathematical/gradient equivalence verified by 68 unit/GPU tests + 230 randomized fuzzing cases**.

---

## 1. Executive Summary

Starting from the unmodified MiniPLE exam codebase on two Turing (`sm_75`) environments — the university Slurm cluster (`Quadro RTX 6000` 24 GB) and a local workstation (`NVIDIA GeForce RTX 2070` 8 GB inside Ubuntu 24.04 Docker) — we executed an iterative **profile → verify → optimize → re-profile** engineering campaign.

| Milestone (RTX 2070 8 GB, Effective Batch = `163,840` tok/step) | Stage 1 (`P=4096`) | Decay (`V=32,768`) | Peak VRAM | Speedup vs Eager | Est. 500M tok | Est. 3B tok |
|---|---:|---:|---:|---:|---:|---:|
| **0. Initial Eager Baseline** (`chunked`, `16×5`, `gc=True`) | `9,236 tok/s` | `8,595 tok/s` | `5.78 GiB` | `1.00×` | `~15.5 h` | `~93.0 h` |
| **1. Docker + `torch.compile(default)` + `liger`** (0 code changes) | `14,935 tok/s` | `13,847 tok/s` | `5.33 GiB` | `1.62×` | `9.81 h` | `58.85 h` |
| **2. + Opt 1** (Selective Grad Ckpt `12/18`, `10×8`) | `15,609 tok/s` | — | `6.43 GiB` | `1.69×` | — | — |
| **3. + Opt 2B** (Batched Chunked Local SDPA, `16×5, 18/18`) | `18,763 tok/s` | `17,211 tok/s` | `5.72 GiB` | `2.03×` | `7.71 h` | `46.2 h` |
| **4. + Opt 3** (Turing `sm_75` FP16 Muon NS + `compile_ns=True`) | `20,544 tok/s` | `18,216 tok/s` | `6.96 GiB` | `2.22×` | `7.05 h` | `42.30 h` |
| **5. + Opt 4** (GQA Pad/Unfold-Before-Expand) | `20,783 tok/s` | `18,328 tok/s` | `6.96 GiB` | `2.25×` | `6.97 h` | `41.80 h` |
| **6. + Opt 5 & 6** (Smart Local-Before-Global Ckpt + Env flags) | `20,896 tok/s` | `18,334 tok/s` | `7.10 GiB` | `2.26×` | `6.93 h` | `41.60 h` |
| **7. + Hardware Tuning** (GPU Power Limit `175 W → 200 W`, `59 °C`) | `21,521 tok/s` | — | `7.10 GiB` | `2.33×` | — | — |
| **8. + Opt 7 (Sub-block MLP Ckpt: `4×20, mlp=2/18`)** | `24,162 tok/s` | `20,171 tok/s` | `7.08 GiB` | `2.62×` / `2.35×` | `6.15 h` | `36.90 h` |
| **9. + Opt 8 (Zero-`dbias` LSE-Sink: `20×4` EXACT, `block=14/18`)** | **`26,564 tok/s`** | **`23,765 tok/s`** | **`7.07 GiB`** | **`2.88×` / `2.76×`** | **`5.41 h`** | **`32.49 h`** |
| **10. + Opt 8 (`5×16, 0/18` no recomputation)** | **`29,666 tok/s`** | **`23,686 tok/s`** | **`7.00 / 7.16 GiB`** | **`3.21×` / `2.76×`** | **`4.98 h`** | **`29.90 h`** |

**Headline takeaways**:
1. **3.21× total throughput gain** on the RTX 2070 8 GB (`9,236 → 29,666 tok/s`, **~30.1% MFU**, comparable to the RTX 3090's ~32.5% MFU with FlashAttention-2), reducing an estimated full 3B-token run from **~93 hours** to **29.9 hours** (~1.25 days uninterrupted) and a 500M-token pilot to **4.98 hours**.
2. Preserving the **exact `20×4` exam microbatch geometry** (`block=14/18`) reaches **`26,564` / `23,765 tok/s`** (**32.5 hours** for 3B tokens, **5.41 hours** for 500M tokens).
3. The optimized **8 GB RTX 2070** in Docker runs **+82% faster** than the university cluster's **24 GB Quadro RTX 6000** running unmodified eager code (`29.7k` vs `16.3k tok/s`), with **68/68 tests and 230 fuzzing cases passing**.
4. Because both GPUs are **Turing `sm_75`**, all code optimizations transfer **1-to-1** to the university cluster.

---

## 2. Environment Comparison: University Cluster vs. Local Workstation (Docker)

| Dimension | University Cluster (Slurm `students`) | Local Workstation (Docker) |
|---|---|---|
| **GPU** | `Quadro RTX 6000` (`sm_75`, `21.97 GiB` usable) | `GeForce RTX 2070` (`sm_75`, `7.60 GiB` usable, `200 W`) |
| **CPU / RAM** | 64 vCPU, 257 GB RAM (shared) | Intel i5-9600K (6c/6t, `performance` governor), 15 GiB RAM |
| **Scheduling & Limits** | Max **30 min/job**, `MaxJobsPU=1`, shared with higher-priority queues | Dedicated 24/7, zero queue, zero restarts |
| **Storage & I/O** | Shared `/home` on NFS: `import torch` = **`62.4 s`**, ckpt save/load = **`32.5 s / 35.1 s`**; some nodes degraded to `0.3–0.6 MB/s` during concurrent multi-node jobs | Local SSD (`/home` 310 GB free): `import torch` = **`0.98 s`**, ckpt save/load = **`1.45 s / 0.69 s`** (**35× faster**) |
| **`torch.compile`** | **Broken on host** (`fatal error: Python.h: No such file or directory`) | **Works natively** inside `miniple-ubuntu:24.04` (`python3.12-dev` + `gcc` + `ninja-build`) with persistent `.cache/inductor` |
| **Container Design** | N/A (Singularity available if needed) | Lean `ubuntu:24.04` image on `/` + `.venv`, caches, data, and runs bind-mounted on workspace (`--gpus all --ipc=host -u uid:gid`) |

---

## 3. Verification & Regression Safety Net (Built Before Optimizing)

Before modifying any core file, we built a regression test suite in `tests/` and measured **line + branch coverage** on the RTX 2070 inside Docker:

* **68/68 tests pass in `23.7 s`** after each optimization, including `scripts/check_starter.py` and `scripts/verify_artifacts.py --checkpoints none`.
* **230 randomized fuzzing cases** (`tests/test_fuzz_and_gpu_invariants.py`):
  * 40 random CPU `(B, H, T, D, window, sink_logits)` + **20 random CUDA FP16 global & local LSE-sink** attention cases verified forward + backward (`dq, dk, dv, dsink`) against an independent **FP64 reference** (detecting CUTLASS's 32-aligned `lse` padding on `T=48`).
  * 100 random `CandidateBuilder` target distributions (uniform, constant, boundary, Zipf-skewed, expansion, full-vocab fallback) verifying strict sorting, uniqueness, and exact remapping `candidates[target_pos] == targets`.
  * 50 random `orthogonalize` matrix shapes/scales (`1e-4` to `1e3`) verifying finiteness and bounded spectral norms.
  * 20 random `MiniPLE` architectures verifying strict causality and exact `gradient_checkpointing` equivalence.
* **Real GPU CUDA equivalence tests**: `chunked` == `liger` == dense FP32 CE, `gradient_checkpointing` (both `block` and `mlp` modes, partial & full) == no checkpointing, `eager` == `torch.compile(default)`, and multi-step `MuonAdamW` + `GradScaler` loss descent.
* **Measured Branch+Line Coverage**: `validation_reference.py` **94%**, `model.py` **86%**, `muon.py` **86%**, `sampled_softmax.py` **79%**, `attention_sinks.py` **100% of SDPA path** (46% total; remaining 54% is Ampere-only FlashAttention-2).

---

## 4. What Worked (Accepted Optimizations — Root Causes & Measured Gains)

### 4.1 Containerized `torch.compile(mode="default")` + `liger` (0 code changes)
* **Root cause (Round-1 Profiler)**: In eager mode on Turing `sm_75`, unfused elementwise operations (`aten::copy_` 14.7%, `aten::mul` 13.1%, `aten::pow` 3.7%, `aten::sum` 2.6%) consumed **~35% of CUDA time** and issued **7,061 `cudaLaunchKernel` calls per microbatch** (`Command Buffer Full` = 43.6% of CPU time).
* **Fix**: Ubuntu 24.04 Docker container with `python3.12-dev`, `build-essential`, `ninja-build`, persistent `TORCHINDUCTOR_CACHE_DIR` & `TRITON_CACHE_DIR`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, `--attn sdpa --loss-backend liger --dtype fp16 --compile --compile-mode default`.
* **Measured gain**: `9,236 → 14,935 tok/s` (**+61.7%**) in Stage 1, `8,595 → 13,847 tok/s` (**+61.1%**) in Decay, **-0.50 GiB VRAM** (`5.78 → 5.33 GiB`), and warm restart time of `12.2 s`.

### 4.2 Opt 2B — Batched Chunked Local-Window SDPA (`attention_sinks.py`, `model.py`)
* **Root cause**: `MiniPLE`'s attention pattern `GGLLLGLLLGLLLGLLLG` has **12 local layers out of 18** with `local_window=256`. On Turing `sm_75` (no FlashAttention-2), `sdpa_attention_with_sink` passed a dense `2048×2049` bias mask to `F.scaled_dot_product_attention`, performing $O(T^2)$ work (`35.46 ms/layer`, **26.4%** of total CUDA time).
* **Fix**: Added `sdpa_local_attention_with_sink` for `T > 2 * W` and `T % W == 0`. Splits `T=2048` into `N = 8` chunks of `W = 256` queries, unfolds K/V into `N` overlapping windows of `2W = 512` keys + 1 sink key, and executes a **single batched** `F.scaled_dot_product_attention` call (`[B*N, H, 256, 513]`) on the hand-tuned `fmha_cutlass_sm75` kernel (~4× fewer attention FLOPs). Automatically falls back to dense SDPA for short/non-divisible sequences.
* **Measured gain**:
  * Per-layer micro-benchmark: `35.46 ms → 17.63 ms` (**2.01× speedup**).
  * End-to-end training (isolated): `14,935 → 18,763 tok/s` (**+25.6%**) Stage 1, `13,847 → 17,211 tok/s` (**+24.3%**) Decay.
  * Correctness: **`out_diff = 0.00e+00`** (bit-exact forward), `dsink_diff = 0.0`, `dq/dk/dv <= 1.95e-3`.

### 4.3 Opt 3 — Turing `sm_75` FP16 Newton-Schulz in `muon.py`
* **Root cause**: `orthogonalize()` cast matrices to `torch.bfloat16` on all CUDA devices. On Turing `sm_75`, Inductor skipped compilation (`RTX 2070 does not support bfloat16 compilation natively, skipping`) and cuBLAS fell back to software-emulated `magma_sgemmEx_kernel<float, __nv_bfloat16>`, costing **`324.4 ms/step`** (70% of `MuonAdamW.step()`).
* **Fix**: Select `torch.bfloat16 if compute_capability >= (8, 0) else torch.float16` in `muon.py` (since matrices are normalized by Frobenius norm to `[-1, 1]` before the polynomial loop, FP16 has zero overflow risk).
* **Measured gain**:
  * `MuonAdamW.step()`: `324.4 ms → 90.8 ms` eager (`3.57×`) → **`72.9 ms`** with `compile_ns=True` (**4.45× faster**).
  * End-to-end: `+700 tok/s` (`19,844 → 20,544 tok/s`).
  * **Numerical accuracy**: Mean absolute error vs exact FP32 Newton-Schulz drops from `0.00032` (BF16) to **`0.00004` (FP16)** (**8.4× lower error**).

### 4.4 Opt 4 — GQA Pad/Unfold-Before-Expand (`attention_sinks.py`, `model.py`)
* **Root cause (Round-2 Compiled Profiler)**: After compiling, `triton_poi_fused__to_copy_constant_pad_nd` + `stack` consumed ~330 ms/step because `GQAAttention` duplicated K/V 4× (`H_kv=2 → H_q=8`) via `repeat_interleave(4)` *before* padding and unfolding.
* **Fix**: Pass unexpanded `[B, H_kv, T, D]` K/V into `sdpa_attention_with_sink` and `sdpa_local_attention_with_sink`, performing `F.pad` and `unfold` on the 2 KV heads first (4× less memory traffic) and expanding to 8 heads right before SDPA.
* **Measured gain**: Local layer micro-benchmark `19.51 ms → 15.38 ms` (**-21.2%**, **2.30×** faster than original dense SDPA); end-to-end `20,544 → 20,783 tok/s`, **`out_diff = 0.00`**.

### 4.5 Opt 1, 5, 7 — Selective, Local-Before-Global, and Sub-Block MLP-Only Checkpointing (`model.py`, `train.py`)
* **Root cause**: Whole-block `gradient_checkpointing=True` on all 18 layers recomputed every layer's attention + MLP + PLE during backward (making backward **74.7%** of step time), even while leaving `2.3 GiB` of VRAM unused. Worse, checkpointing `GQAAttention` threw away `fmha_cutlass`'s $O(T)$-memory outputs and recomputed expensive attention (`15–34 ms/layer`), whereas `ReLU2MLP` (`d_ff=3072 = 4.8× d_model`) was responsible for most activation VRAM.
* **Fix**:
  1. Added `--grad-ckpt-layers K` (prioritizing cheaper local layers before expensive global layers in `block` mode).
  2. Added `--grad-ckpt-mode mlp` (checkpoints **only `MLP + PLE`**; attention is not recomputed).
* **Measured gain**:
  * Block selective (`10×8, 12/18`): `14,492 → 15,609 tok/s` (+7.7% isolated).
  * Sub-block MLP-only (`4×20, mlp=2/18`, at 200 W): **`24,162 tok/s`** Stage 1 / **`20,171 tok/s`** Decay (`7.08 GiB` VRAM, within budget across both stages).
  * **Memory headroom**: Because Opt 2B, Opt 4, and `torch.compile` substantially reduce activation memory, `mb=4×20` fits with **0/18 checkpointed layers** in `7.35 GiB`, reaching **`24,551 tok/s`**.

### 4.6 Hardware & Runtime Environment Tuning (Local RTX 2070)
* **Root cause (Live Telemetry)**: At `20,896 tok/s`, `nvidia-smi` showed `GPU Util = 100%`, `Temp = 51 °C`, `Power = 174.51 W / 175.00 W`, **`sw_power_cap = Active`** (clock throttled to `1845 MHz`).
* **Fix**: Raised GPU power limit to its factory max `200 W` (`sudo nvidia-smi -pl 200`), confirmed CPU governor `performance`, enabled `TORCHINDUCTOR_AGGRESSIVE_FUSION=1` in `docker/run.sh`, `cudnn.benchmark = True`, `set_float32_matmul_precision("high")`.
* **Measured gain**: `+625 tok/s` (+3.0%, `20,896 → 21,521 tok/s` on identical config), GPU running cool at `59 °C` (`192–197 W`).

### 4.7 Opt 8 — Zero-`dbias` LSE-Sink Attention (`_EfficientAttentionWithSink` in `attention_sinks.py`)
* **Root cause (Inductor Generated Code Inspection)**: Inspecting the Inductor backward call revealed `torch.ops.aten._scaled_dot_product_efficient_attention_backward(..., [True, True, True, True])`. Concatenating the 8 scalar `sink_logits` into the `attn_mask=bias` tensor forced `fmha_cutlassB` to **allocate and write a `258 MiB` `dbias` tensor per layer** just to sum its last column into 8 scalar `dsink` gradients — preventing native `is_causal=True` (2× wasted upper-triangle FLOPs on all 6 global layers) and forcing unaligned `513`-column padding on all 12 local layers.
* **Fix**: Implemented `_EfficientAttentionWithSink(torch.autograd.Function)` calling `aten._scaled_dot_product_efficient_attention` / `_backward` directly with `grad_mask=[True, True, True, False]` (**zero `dbias`**) and applying the exact same LSE sink normalizer as `_FlashAttentionWithSink` (including handling CUTLASS's 32-aligned `lse` padding width, detected by the `T=48` fuzz test):
  * **6 Global layers**: `is_causal=True, attn_mask=None` → **`16.84 ms → 5.37 ms`** (**`3.14×` faster**).
  * **12 Local layers**: block 0 runs pure `is_causal=True` (`attn_mask=None`); blocks `1..7` unfold directly from K/V (**zero left-pad, zero `+1` sink-pad**) and share **one 256 KB `[1, 1, 256, 512]` L2-cached non-differentiable broadcast bias** → **`7.91 ms → 4.59 ms`** (**`1.72×` faster than Opt 4**, **~`4.0×` faster than original dense SDPA**).
* **Measured gain**:
  * **Zero checkpointing (`mb=5×16, 0/18`)**: **`29,666 tok/s`** Stage 1 (`5.52 s/step`, `7.00 GiB`) / **`23,686 tok/s`** Decay (`6.92 s/step`, `7.16 GiB`) — **`-1.34 GiB` VRAM saved** and **`+21%` higher end-to-end throughput** over Opt 7.
  * **Exact `20×4` exam geometry (`block=14/18`)**: **`26,564 tok/s`** Stage 1 / **`23,765 tok/s`** Decay (`7.07 GiB`).
  * **Verification**: **68/68 tests pass** including 20 CUDA FP16 vs FP64 reference fuzz tests covering forward + `dq, dk, dv, dsink` on both global and local paths.

---

## 5. What Did NOT Work (Preserved Negative Results)

| Attempted Idea | Measured Result | Root Cause | Decision |
|---|---|---|---|
| **`torch.nn.attention.flex_attention`** sliding window (`W=256`) on Turing `sm_75` | Default tiles: **OOM** (`65536` B > `64 KB` shared mem). Tuned `64×32, num_stages=1`: **`240.39 ms/layer`** vs `35.92 ms` SDPA (**`0.15×` = 6.7× slower**) | Turing's 64 KB SM shared memory forces tiny `num_stages=1` tiles and `score_mod` sink atomics crush occupancy vs hand-tuned `fmha_cutlass_sm75` | **Rejected**; replaced with Batched Chunked Local SDPA (`2.30×` faster) |
| **PyTorch 2.8 `SDPA(..., enable_gqa=True)`** with custom `attn_mask` | **`108.74 ms/layer`** vs `34.13 ms` with `repeat_interleave` (**3.2× slower**) | PyTorch 2.8's `enable_gqa=True` combined with an explicit float `attn_mask` (needed for attention sinks) falls back to the unfused math SDPA kernel | **Rejected**; replaced with Pad/Unfold-Before-Expand (`-21.2%` layer latency) |
| **`bf16` autocast** on Turing `sm_75` (both RTX 2070 & Quadro RTX 6000) | **OOM** (extra 1.25 GiB) + emulated `magma_sgemmEx_kernel` + Inductor skips BF16 compilation | Turing `sm_75` lacks native BF16 Tensor Cores (introduced in Ampere `sm_80`) | **Rejected**; use `fp16` + `GradScaler` (native Turing Tensor Cores) |
| **`torch.compile(mode="max-autotune-no-cudagraphs")`** on RTX 2070 | `14,637` vs `14,553 tok/s` (**+0.6%**) for **2.6× longer compile** (`197s` vs `76s`) | Inductor logs `Not enough SMs to use max_autotune_gemm mode` on RTX 2070 (36 SMs) | **Rejected**; use `--compile-mode default` |
| **`@functools.lru_cache`** on static mask helper inside Dynamo-traced function | Dynamo emits `UserWarning` and traces through the wrapper anyway | Inductor already constant-folds deterministic mask expressions | **Removed** cleanly |
| **University Cluster NFS** during concurrent multi-node jobs | NFS `/home` read speed collapsed to **`0.3–0.6 MB/s`** (vs `475 MB/s` healthy), stalling `import torch` > 15 min | Shared NFS saturated by concurrent multi-node jobs | Documented; exclude degraded nodes when needed, or run locally on SSD |
| **`torch.compile`** on university cluster host | **`InductorError: fatal error: Python.h: No such file or directory`** | Compute nodes lack `python3.12-dev` | Requires Singularity container on cluster; works natively in Docker locally |

---

## 6. Deep Profiler Evolution (Compute-Bound Saturation)

* **Round 1 (Eager, `9,236 tok/s`)**: ~35% unfused elementwise kernels, 7,061 kernel launches/microbatch, `Command Buffer Full` = 43.6% CPU time, `MuonAdamW.step` = 324 ms (emulated BF16 MAGMA), dense $O(T^2)$ local attention = 35.5 ms/layer, 100% of 18 layers recomputed.
* **Round 2 (Compiled + Opt 1–4, `20,783 tok/s`)**: **78.1% pure GPU compute** (`47.5%` FP16 Tensor Core GEMMs `turing_fp16_s1688gemm` + `30.6%` CUTLASS FMHA), data loading + `CandidateBuilder` = **< 0.05%**, GPU util = **100%**.
* **Round 3 (200 W + Opt 7 `4×20, mlp=2/18`, `24,162 tok/s`)**: Eliminated attention recomputation, revealing via Inductor code inspection the `258 MiB` `dbias` backward bottleneck.
* **Final (200 W + Opt 8 Zero-`dbias` LSE-Sink, `5×16, 0/18`, `29,666 tok/s` Stage 1 / `23,686 tok/s` Decay)**: **Zero activation recomputation (`0/18`), zero `dbias` writes, native `is_causal=True` on all 6 global layers, 256 KB L2-cached mask on all 12 local layers, ~30.1% MFU** (comparable to the RTX 3090's ~32.5% MFU with FlashAttention-2), 100% GPU utilization at `197 W / 200 W` (`59 °C`). At this configuration, compute and memory bandwidth dominate Stage 1 step time; larger gains require changes to the **model architecture or training algorithm** (Track A/B/C research), while Decay-stage cross-entropy micro-chunking is addressed separately in Opt 9–11 (`03_exp4_rtx2070_speed_optimization.md`).

---

## 7. Exact Recommended Commands (Inside Docker on RTX 2070)

### Option A — Maximum Speed with Exact Logical `20×4` Parity (`scripts/train_rtx2070.sh` / `--physical-micro-batch 5`)
*(Zero gradient checkpointing. Preserves exact `20×4` `DecayMixtureLoader` source order and `CandidateBuilder` pools while executing physical chunks of 5 sequences at ~29.7k tok/s.)*
```bash
bash docker/run.sh /workspace/.venv/bin/python -u train.py \
  --data-dir data/ultrafineweb_3b --out-dir runs/my_run \
  --micro-batch 20 --grad-accum 4 --physical-micro-batch 5 --seq-len 2048 \
  --lr 6e-4 --muon-lr 8e-4 --warmup-tokens 10000000 \
  --attn sdpa --loss-backend liger --dtype fp16 \
  --sampled-softmax pr360 --full-softmax-at-decay \
  --compile --compile-mode default \
  --log-interval 10 --eval-interval 250 --eval-sequences 128 --save-interval 500 --seed 1337
```

### Option B — Direct `20×4` Geometry without Sub-Chunking (`26,564` / `23,765 tok/s`, `7.07 GiB`, ~32.5h for 3B, ~5.41h for 500M)
```bash
bash docker/run.sh /workspace/.venv/bin/python -u train.py \
  --data-dir data/ultrafineweb_3b --out-dir runs/my_run_20x4 \
  --micro-batch 20 --grad-accum 4 --seq-len 2048 \
  --lr 6e-4 --muon-lr 8e-4 --warmup-tokens 10000000 \
  --attn sdpa --loss-backend liger --dtype fp16 \
  --grad-checkpointing --grad-ckpt-mode block --grad-ckpt-layers 14 \
  --sampled-softmax pr360 --full-softmax-at-decay \
  --compile --compile-mode default \
  --log-interval 10 --eval-interval 250 --eval-sequences 128 --save-interval 500 --seed 1337
```
