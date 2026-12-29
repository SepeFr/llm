# Experiment 1 — Gated Attention ($G_1$) vs. Attention Sinks

> **Budget:** `300,154,880` targets (`1,832 × 163,840`, `seed = 1337`, random init) · **Control:** Stock MiniPLE (`146,496,016` params, `144` learned attention sinks, `1.0×` LR) → `3.506998` CE · **Outcome:** Falsified (`2B` iso-param `+9.2 mN`, `2A` full-MLP `+0.6 mN`) · **Decision:** Keep native attention sinks; test higher peak LR in [Experiment 1B](../esperimento_1b/README.md).

![Experiment 1 Summary — Final Val CE Δ and Trajectory](results/exp1_summary.png)

---

## 1. Question & Hypothesis

MiniPLE uses `144` learned attention sinks (`18` layers × `8` query heads) alongside QK-Norm to absorb excess attention mass without corrupting value vectors. Following Qiu et al. (*Gated Attention for Large Language Models*, arXiv:2505.06708), we tested whether replacing these sinks with a post-SDPA, query-dependent elementwise sigmoid gate $Y_t \odot \sigma(h_t W_g)$ adds useful non-linearity and input-dependent sparsity between $W_V$ and $W_O$.

To separate architectural value from parameter count within the Track A `±10%` band (`131.85M–161.15M`), we designed two matched arms:
- **`G1-2B` (strict iso-parameter):** removes the `144` sinks and trims `ReLU²` MLP width (`d_ff: 3072 → 2816`) to pay for the `18` `gate_proj` matrices (`+5.90M` params), matching the baseline at `146,495,872` parameters.
- **`G1-2A` (full-MLP):** removes the `144` sinks while keeping `d_ff = 3072` (`152,394,112` parameters, `+4.03%`).

## 2. Protocol & Controlled Setup

- **Phase 0 Data & Logical Batch Parity:** Canonical `data/ultrafineweb_3b` reconstructed and verified `6/6 OK` against [`baselines/3b/data.sha256`](../baselines/3b/data.sha256). Implemented `--physical-micro-batch 5` (logical `20 × 4` preserved via `5 × 16` physical accumulation), keeping exact data-source ordering, sampled-softmax `pr360` candidate sets, RNG progression, and resume compatibility on an 8 GB GPU (`1× RTX 2070`, `FP16 + GradScaler + SDPA + Liger`).
- **Pre-fix FP16 Divergence Discovery:** Initial `pilot_300m_*` runs diverged after step 60 due to FP16 negative-class gradient underflow in stock `LigerFusedLinearCrossEntropyLoss(reduction="mean")`. Switching to `reduction="sum"` with FP32 denominator scaling (`1 / (B·T)`) eliminated the bug (`0` skipped steps; full root-cause analysis in [`reports/FINDINGS_FP16_LIGER_AND_TURING_FIXES.md`](../reports/FINDINGS_FP16_LIGER_AND_TURING_FIXES.md)). Pre-fix failed runs are preserved in `results/`.
- **Scoring:** Frozen full-vocabulary (`32,768`) next-token CE on `baselines/validation/val_l2.bin` (`128 × 2048 = 262,144` targets) via `scripts/evaluate_loss.py`. Training loss uses sampled softmax (`pr360`) in Stage 1 and is never compared directly against frozen validation CE.

## 3. Results

| Run (`pilot_300m_`) | Variant | Unique Params | Frozen Val CE ↓ | Δ vs `v2_control` | PPL ↓ | GPU-h (RTX 2070) | Skips | Status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`v2_control`** | Stock (`144` sinks, `d_ff=3072`) | `146,496,016` | **`3.506998`** | `0.000000` | **`33.35`** | `3.277` | `0` | Control |
| `v2_g1_2B_isoparam` | `G1-elem` (no sink, `d_ff=2816`) | `146,495,872` | `3.516203` | `+0.009205` (`+9.2 mN`) | `33.66` | `3.310` | `0` | Falsified |
| `v2_g1_2A_fullmlp` | `G1-elem` (no sink, `d_ff=3072`) | `152,394,112` | `3.507568` | `+0.000570` (`+0.6 mN`) | `33.37` | `3.516` | `0` | Neutral |

*(Historical reference: a matched stock 300M control on RTX 3070 Ti BF16 + FA2 is also archived in `results/pilot_baseline_300m_rtx3070ti/`.)*

![v2 Control Losses](results/pilot_300m_v2_control/losses.png)
![v2 G1-2B Iso-Param Losses](results/pilot_300m_v2_g1_2B_isoparam/losses.png)

**G1 full-width pilot.** The [final checkpoint](results/pilot_300m_v2_g1_2A_fullmlp/train.log) achieves [3.507568 validation CE](results/pilot_300m_v2_g1_2A_fullmlp/validation.json) at [step 1,832](results/pilot_300m_v2_g1_2A_fullmlp/metrics.jsonl). The launcher exits with code 2 because of an [unmatched quote](results/pilot_300m_v2_g1_2A_fullmlp/queue_tail.log) after the checkpoint save.

## 4. Analysis & Ablations

- **Sinks already cover the sink mechanism:** MiniPLE's `144` learned sinks combined with QK-Norm already handle attention-sink behavior at negligible parameter cost. Replacing them with `5.90M` gate parameters yields no net gain at `1.0×` LR (`+0.57 mN` even without trimming the MLP).
- **MLP width is strongly load-bearing:** Comparing `v2_g1_2B` (`d_ff=2816`) against `v2_g1_2A` (`d_ff=3072`) isolates the cost of removing `256` MLP neurons: **`+8.64 mN`** (`3.516203` vs `3.507568`). This directly motivated testing MLP width expansion within the `+10%` Track A cap in [Experiment 2](../esperimento_2/README.md).

## 5. Limitations & Negative Findings

- **Single seed (`1337`) at `300M` tokens in FP16:** Both `G1` arms failed to beat the stock control at default LR (`6e-4 / 8e-4`). Because Qiu et al. also reported improved high-LR stability for gated attention, we tested `G1-2A` vs Control at `1.5×` peak LR in [Experiment 1B](../esperimento_1b/README.md) before closing the direction.
- **Preserved failed & smoke runs:** The three pre-fix diverged pilots (`pilot_300m_control`, `pilot_300m_g1_2B_isoparam`, `pilot_300m_g1_2A_fullmlp`), the 100-step Liger FP16 sanity check, and 20-step smoke/resume equivalence checks are all archived in [`results/`](results/).

## 6. Artifacts & Reproduction

- **Aggregated stats & raw logs:** [`results/summary_stats.json`](results/summary_stats.json), [`results/pilot_300m_v2_control/`](results/pilot_300m_v2_control/), [`results/pilot_300m_v2_g1_2B_isoparam/`](results/pilot_300m_v2_g1_2B_isoparam/), [`results/pilot_300m_v2_g1_2A_fullmlp/`](results/pilot_300m_v2_g1_2A_fullmlp/).
- **Code & verification tests:** [`model.py`](../model.py), [`attention_sinks.py`](../attention_sinks.py), [`tests/test_gated_attention.py`](../tests/test_gated_attention.py), [`tests/test_physical_chunking.py`](../tests/test_physical_chunking.py).
- **FP16 root-cause report:** [`reports/FINDINGS_FP16_LIGER_AND_TURING_FIXES.md`](../reports/FINDINGS_FP16_LIGER_AND_TURING_FIXES.md).
- **Exact CLI flags:** Archived in the `start` event of each run's `results/<run_name>/metrics.jsonl`.
