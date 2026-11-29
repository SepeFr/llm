# Experiment 2 Pre-Launch Verification Failure — Root-Cause Analysis, Fix, and Intensive Fuzz-Testing Report

> **Date:** `2026-11-28`
>
> **Scope:** Pre-launch verification gate failure in `scripts/run_exp2_phase_a_queue.sh` (`runs/exp2_phase_a/queue.log`), root-cause diagnosis in `muon.py`, permanent fix, intensive fuzzing expansion (`103/103` CPU+CUDA tests), and real-scale RTX 2070 FP16+`torch.compile` VRAM verification prior to relaunching Experiment 2 Phase A.
>
> **Compliance:** Preserves all failed/aborted logs honestly per `docs/PROTOCOL.md`, `docs/DELIVERABLES.md`, and `AGENTS.md`.

---

## 1. Executive Summary — What Happened and Why Our Safety Gate Worked

Immediately after `pilot_300m_v3_lr15x_g1_2A` finished cleanly on the local RTX 2070 workstation (`final_l3_mix.pt`, **`val CE = 3.443005`**, `ppl = 31.28`, `SHA256: 8f2844c01ce63c034953c33b41681b15207cff2773141e0ce2bd0434e5a18f64`), the queued Experiment 2 Phase A runner (`scripts/run_exp2_phase_a_queue.sh`) woke up, successfully backfilled `runs/pilot_300m_v2_g1_2A_fullmlp/validation.json` (`val CE = 3.507568`, `SHA256: 54c318c5b701ef564f0e7454b649c5d39cc9576dad9b7e0ae6023bc62ef8def5`), passed `scripts/check_starter.py` and `scripts/verify_artifacts.py --checkpoints none`, and executed the full `99`-test `unittest` gate on CUDA.

The gate **aborted cleanly before launching Job 1/8** (`0` wasted training GPU-hours!) with **`98/99 PASS, 1 ERROR`**:
- **All `9/9` new Experiment 2 tests** in `tests/test_exp2_features.py` (including both CUDA tests) **PASSED**.
- The single error occurred in the pre-existing test `tests/test_gated_attention.py::TestGatedAttention::test_muon_grouping_bucketing_and_steps (device='cuda')`:
  ```text
  W1128 02:19:14.045000 ... function: 'update_bucket' (/workspace/muon.py:34)
  W1128 02:19:14.045000 ... last reason: 1/7: len(buffers) == 6
  torch._dynamo.exc.FailOnRecompileLimitHit: recompile_limit reached with one_graph=True.
  ```

---

## 2. Root-Cause Diagnosis (`muon.py` + PyTorch Dynamo `cache_size_limit = 8`)

Inspecting `muon.py` lines 109–121 revealed a genuine latent fragility in how `MuonAdamW` compiled `update_bucket`:

```python
self._update_bucket = (
    torch.compile(update_bucket, fullgraph=True, dynamic=False)
    if compile_ns else update_bucket
)
```

1. **Global per-function Dynamo cache:** `torch.compile(update_bucket, fullgraph=True, dynamic=False)` attaches compiled specializations to the **module-level function `update_bucket`**, governed by PyTorch Dynamo's default `torch._dynamo.config.cache_size_limit = 8`.
2. **Stock MiniPLE already sits at `8/8` of the cache limit:** A single 18-layer stock MiniPLE has **8 distinct 2D matrix bucket shapes** (`q_proj` `(512,640)`, `k/v_proj` `(128,640)`, `out_proj` `(640,512)`, `fc1` `(d_ff,640)`, `fc2` `(640,d_ff)`, `ple_context_proj` `(1152,640)`, `ple.proj_in` `(64,640)`, `ple.proj_out` `(640,64)`).
   - Any model with a **9th** distinct 2D projection shape (such as `attn_gate="headwise"`, which adds `(8, 640)`) would crash on step 1 in real compiled training with `FailOnRecompileLimitHit`!
   - In our unified `unittest` process, `tests/test_exp2_features.py` (discovered alphabetically before `tests/test_gated_attention.py`) compiled `update_bucket` for its 4-layer model buckets first, consuming `6` of the `8` cache entries; when `tests/test_gated_attention.py` subsequently compiled a different 3-layer `G1-elementwise` model (`len(buffers) == 6`), entry #9 exceeded `cache_size_limit = 8` and threw `FailOnRecompileLimitHit`.

---

## 3. Surgical Fix Applied

1. **Production fix in `muon.py` (`MuonAdamW.__init__`):**
   - Build `self._buckets` *before* wrapping `update_bucket`, and when `compile_ns=True`, automatically raise `torch._dynamo.config.cache_size_limit` to at least `max(16, len(self._buckets) * 2)`.
   - Zero runtime overhead; protects both multi-model processes and any future architecture with `>8` distinct 2D matrix shapes (e.g., `headwise` gating or extra projections).
2. **Test-isolation hygiene in `tests/test_exp2_features.py` and `tests/test_gated_attention.py`:**
   - Call `torch._dynamo.reset()` around compiled CUDA tests so unit tests never leak Dynamo frame cache entries into unrelated test files.

---

## 4. Intensive Fuzz-Testing Suite Added (`tests/test_exp2_features.py`)

Before relaunching any GPU training, we expanded `tests/test_exp2_features.py` from `9` to **`13` tests** (bringing the full repository suite to **`103` tests**), adding four intensive randomized fuzzing and regression suites:

| New Test / Fuzz Suite | Coverage | Verified Result (RTX 2070) |
|---|---|---|
| `test_cuda_muon_multi_model_and_gt8_buckets_no_recompile_limit` | Reproduces exact `FailOnRecompileLimitHit` across 3 sequential compiled CUDA `MuonAdamW` models including `attn_gate="headwise"` (`>8` buckets) + FP16 `GradScaler` | **PASS** |
| `test_intensive_fuzzing_60_cases` | **60 randomized CUDA FP16 cases** varying `n_layers`, `d_model`, `d_ff` (mult of 16 & 64), `n_heads`, `n_kv_heads`, `attention_pattern` (all-G, all-L, mixed), `use_value_residual`, `use_x0_residual`, `use_attention_sink`, `attn_gate`, `grad_ckpt_mode` (`block`/`mlp`), `grad_ckpt_layers`, and `seq_len` (`< W`, `= W`, `> 2W` div & non-div). Verifies finite loss, non-null finite gradients on every param, `MuonAdamW` routing (`ndim < 2 → AdamW wd=0.0`), and 20 strict causality checks | **PASS (60/60)** |
| `test_prefix_incremental_equivalence_fuzzing_20_cases` | **20 randomized configs** (`value_residual`, `x0_residual`, both) × 3 random cut positions verifying exact prefix-vs-full-sequence logit equivalence (`atol=1e-5`), proving token-wise causality and incremental decode consistency | **PASS (20/20)** |
| `test_cooldown_branch_checkpoint_roundtrip_fuzzing_25_cases` | **25 randomized WSD schedules** verifying bit-exact Stage-1 identity across `{linear, sqrt, cosine}`, monotonic decay to `0.0`, all illegal resume guards (`ValueError`), plus a real `stage1_end.pt` save/reload roundtrip proving bit-exact `linear` continuity and distinct valid `sqrt` / `cosine` branches | **PASS (25/25)** |

**Full repository verification gate on the local RTX 2070 workstation:**
- `scripts/check_starter.py` → **PASS** (`18` Python files, shell syntax, 3B defaults & guards)
- `scripts/verify_artifacts.py --checkpoints none` → **PASS** (`3/3` frozen references)
- `python -m unittest discover -s tests -v` → **`103/103 PASS` in `47.210s`**

---

## 5. Real-Scale `stage1_end.pt` Compatibility & Compiled RTX 2070 VRAM Stress Check

To guarantee zero OOMs or resume errors across all 8 Phase A runs on our 8 GB (`7.60 GiB` usable) RTX 2070:

1. **Exact `stage1_end.pt` branch dry-run:** Loaded `runs/pilot_300m_v3_lr15x_control/stage1_end.pt` and verified `MiniPLEConfig.from_checkpoint()`, `validate_resume_model_config()`, and `validate_cooldown_resume(..., allow_cooldown_branch=True)` for both `sqrt` and `cosine`:
   - `stage1_end.pt OK: step=1282, stage1_steps=1282, lr=0.0009` → **PASS**.
2. **Real-scale (`B=5, T=2048`, FP16 + Liger + `torch.compile(mode="default")` + `MuonAdamW(compile_ns=True)`) VRAM stress check:**
   - *Eager (uncompiled) discovery:* Without `torch.compile`, eager `ReLU2MLP` (`F.relu(h).square()`) retains an extra 60 MiB activation per layer and hit `7.40 GiB` OOM at `4` MLP ckpt layers. Under real `torch.compile(mode="default")`, Inductor fuses ReLU² and saves `> 2.5 GiB`!
   - *Measured compiled peak VRAM (RTX 2070, `7.60 GiB` usable):*
     - `value_residual` (`6` MLP ckpt): `146,496,050` params → **`4.80 / 4.80 GiB`** (`PASS`)
     - `x0_residual` (`6` MLP ckpt): `146,496,052` params → **`5.01 / 5.02 GiB`** (`PASS`)
     - `d_ff = 3648` (`10` MLP ckpt): `159,767,056` params → **`4.33 / 4.33 GiB`** (`PASS`)
     - `d_ff = 3696` (`10` MLP ckpt): `160,872,976` params → **`4.35 / 4.37 GiB`** (`PASS`)

Based on these exact measurements, `scripts/run_exp2_phase_a_queue.sh` was updated to use `--grad-ckpt-layers 6` for `value_residual` / `x0_residual` and `--grad-ckpt-layers 10` for `d_ff = 3648` / `3696`, preserving `> 1.0 GiB` safety headroom on the 8 GB RTX 2070 even during full-vocabulary cooldown. The failed attempt-1 log was preserved intact at `runs/exp2_phase_a/queue_attempt1_dynamo_fail.log` before relaunching the queue.
