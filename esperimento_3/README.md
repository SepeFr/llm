# Experiment 3 — Causal N-Gram PLE & Multi-Token Prediction (Hard / Soft MTP)

> **Budget:** `300,154,880` targets (`1,832 × 163,840`, `seed = 1337`, random init) · **Control:** `v5_combined` (`Hubble`) → `3.390537` CE · **Outcome:** All 4 candidates stayed within `[−1.1, +0.5] mN` (below the `−5 mN` promotion threshold) · **Decision:** Reject both families; diagnose parameter allocation bottleneck in [Experiment 4](../esperimento_4/README.md).

![Experiment 3 Summary — Final Val CE Δ and Trajectory](results/exp3_summary.png)

---

## 1. Question & Hypothesis

Building on `pilot_300m_v5_combined` (`3.390537` CE, `160,873,012` params), we tested two orthogonal architectural additions from the course reading list (`docs/READING.md`) under the strict `161,145,617`-parameter Track A cap:

1. **Family 1 — Causal N-Gram PLE (`ngram_embeddings.py`, Roy et al., arXiv:2207.06366):** MiniPLE's `ple_embedding` (`37.75M` params) stores pure unigram features of $x_t$, partially redundant with `token_embedding` and `--x0-residual`. Replacing all `64` PLE channels (`replace`) or splitting `32/32` (`hybrid`) with a hashed causal bigram table over $(x_{t-1}, x_t)$ (`32,768` buckets, `bos_token_id` at $t=0$, overflow-free `int64` hashing) injects local bigram memory at **`+0` net parameters** while keeping `d_ff = 3696`.
2. **Family 2 — Multi-Token Prediction `K = 1` (`mtp.py`, Hard-MTP & Soft-MTP):** Adding a compact tied-`lm_head` `MTPProjectionHead` (`1,639,680` auxiliary params; `d_ff` trimmed `3696 → 3632` via `--auto-max-dff` to stay under cap at `161,038,132` total params) supervises $x_{t+2}$ from $h_t$:
   - **Hard-MTP (`λ = 0.2`):** $L_{\text{total}} = L_{\text{ntp}} + \lambda L_{\text{mtp}}(h^{\text{mtp}}_{0:T-2}, y_{1:T-1})$.
   - **Soft-MTP (`λ = 0.2, α = 0.5`):** Exact straight-through gradient routing (`_SoftMTPRoute`) matching $L_{\text{soft}} = (1-\alpha)\,\text{CE}(W h_{\text{mtp}}^{(t)}, y_{t+1}) + \alpha\,\text{KL}(\text{sg}(p_T^{(t+1)}) \| p_S^{(t)})$ to FP64 precision (`max_diff < 1e-12`) without materializing `[B, T, V]` logits, using two Liger fused CE calls over identical candidate sets.

## 2. Protocol & Controlled Setup

- **Invariants:** `seed = 1337`, `300,154,880` logical next-token targets (`1,832 × 163,840`, `--lr 1.2e-3 --muon-lr 1.6e-3`, `linear` cooldown, `--x0-residual`, logical `20 × 4` via `--physical-micro-batch 5`), canonical corpus `6/6` SHA256 verified.
- **Honest Accounting & Evaluation:** For MTP runs, underlying input exposures remain `300,154,880`; auxiliary `t+2` targets (`300,008,320` total) and `ntp_loss` / `mtp_loss` are logged separately. Validation (`scripts/evaluate_loss.py`) disables the MTP head completely and measures pure full-vocabulary next-token CE on frozen `val_l2.bin`.
- **Hardware:** `v5_combined`, `v6_ngram_replace`, `v6_ngram_hybrid`, and `v6_soft_mtp` ran on `1× RTX 3070 Ti` (`BF16 + FA2 + Liger`); `v6_hard_mtp` ran on `1× RTX 2070` (`FP16 + GradScaler + SDPA + Liger`). All 5 pilots completed with `0` skipped steps.

## 3. Results

| Run (`pilot_300m_`) | Family & Config | `d_ff` | Total / Aux Params | GPU | Frozen Val CE ↓ | Δ vs `v5_combined` | PPL ↓ | GPU-h | Skips | SHA256 `final_l3_mix.pt` |
|---|---|---:|---|---|---:|---:|---:|---:|---:|---|
| **`v5_combined`** *(ctrl)* | Exp 2B (`PLE 64`) | `3696` | `160,873,012 / 0` | 3070 Ti | `3.390537` | `0.00 mN` | `29.68` | `2.507` | `0` | `c302233a9a85...` |
| `v6_ngram_replace` | F1: `--ngram-mode replace` (`32k`) | `3696` | `160,873,012 / 0` | 3070 Ti | **`3.389402`** | **`−1.14 mN`** | **`29.65`** | `2.488` | `0` | `e72c12226e3b...` |
| `v6_ngram_hybrid` | F1: `--ngram-mode hybrid` (`32/32`) | `3696` | `160,873,012 / 0` | 3070 Ti | `3.391045` | `+0.51 mN` | `29.70` | `2.466` | `0` | `1b124f691960...` |
| `v6_hard_mtp` | F2: `--mtp-mode hard` (`λ=0.2`) | `3632` | `161,038,132 / 1,639,680` | 2070 | `3.389798` | `−0.74 mN` | `29.66` | `4.354` | `0` | `6c11f17dd8e6...` |
| `v6_soft_mtp` | F2: `--mtp-mode soft` (`λ=0.2, α=0.5`) | `3632` | `161,038,132 / 1,639,680` | 3070 Ti | `3.390748` | `+0.21 mN` | `29.69` | `2.758` | `0` | `65e9f01c260d...` |

## 4. Analysis & Ablations

- **Causal N-Gram PLE (`−1.14 mN` / `+0.51 mN`):** Replacing the entire unigram PLE table with hashed causal bigrams slightly improved CE (`−1.14 mN`) at identical parameter count and slightly higher throughput (`35.2k` vs `35.0k tok/s`), confirming that unigram PLE is largely redundant when `x0_residual` is present — yet Zipf sparsity and hash collisions keep the gain well below `−5 mN` at 300M tokens.
- **Hard & Soft MTP (`−0.74 mN` / `+0.21 mN`):** Both converged cleanly (`ntp_loss ≈ 3.092`, `mtp_loss ≈ 4.755`, `grad_norm ≈ 0.165`) but tied the control while adding `10–15%` compute overhead and costing `64` MLP neurons (`d_ff: 3696 → 3632`) to pay for the `1.64M`-parameter auxiliary head.
- **Strategic takeaway:** Across Experiments 1–3, adding extra lookup tables or auxiliary heads failed because MiniPLE already spends **`41.1%` of its baseline parameters (`~60.2M / 146.5M`) in sparse embedding tables (`token_embedding` + `ple_embedding`)** and is bottlenecked by dense Transformer backbone capacity. This directly motivated **Experiment 4**.

## 5. Limitations & Negative Findings

- All four variants failed the pre-registered `−5 mN` threshold and were rejected.
- Single seed (`1337`) at `300M` tokens; it remains an open hypothesis whether `v6_ngram_replace` would widen its `−1.14 mN` edge at `3B` tokens with `10×` more bigram exposures.

## 6. Artifacts & Reproduction

- **Aggregated stats & raw logs:** [`results/summary_stats_3070ti.json`](results/summary_stats_3070ti.json), [`results/summary_stats_mtp.json`](results/summary_stats_mtp.json), [`results/summary_3070ti.txt`](results/summary_3070ti.txt), and per-run directories in [`results/`](results/).
- **Code & correctness tests:** [`ngram_embeddings.py`](../ngram_embeddings.py), [`mtp.py`](../mtp.py), [`tests/test_causal_ngram.py`](../tests/test_causal_ngram.py) (strict causality, incremental == full equivalence, CPU == CUDA determinism), [`tests/test_mtp.py`](../tests/test_mtp.py) (FP64 Soft-MTP gradient identity `< 1e-12`, zero future leakage).
- **Reproduction:** Launch `.venv/bin/python train.py` with the exact flags recorded in the `start` event of each run's `results/<run_name>/metrics.jsonl`.
