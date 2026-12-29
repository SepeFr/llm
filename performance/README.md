# Performance & Systems Optimization Reports

This folder documents the mathematically equivalent kernel and memory optimizations developed to run `300M` pilots efficiently on local 8 GB GPUs (`RTX 2070` / `RTX 3070 Ti`) and the final `3B` **Webb** (`v8_mhc4_no_x0`) run on `1× RTX 3090`, without altering model mathematics, logical batching (`20 × 4`), or checkpoint compatibility.

| Report | Target Hardware | Main Outcome |
|---|---|---|
| [`speedupoptimization.md`](speedupoptimization.md) | **RTX 3090 / RTX 3070 Ti (`sm_86`, BF16)** | `@torch.library.custom_op` `N=4` Triton `mHC` kernels (`0` graph breaks, `_FusedMHCPreN4`, async `_HybridChunkedLigerCE`, **`2.46×` speedup** on RTX 3090) and exact log-domain Sinkhorn-Knopp fix |
| [`FINAL_SYSTEMS_OPTIMIZATION_ANALYSIS.md`](FINAL_SYSTEMS_OPTIMIZATION_ANALYSIS.md) | RTX 2070 / Quadro RTX 6000 (`sm_75`) | Complete Opt 1–8 analysis on Turing (`9.2k → 29.7k tok/s`, `3.22×` vs eager baseline) |
| [`03_exp4_rtx2070_speed_optimization.md`](03_exp4_rtx2070_speed_optimization.md) | RTX 2070 (`sm_75`, FP16) | Opt 9–11 speedups developed for Experiment 4 screening |
