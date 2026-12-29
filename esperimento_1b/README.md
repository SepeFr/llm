# Experiment 1B — Peak Learning Rate (`1.5×`) on Control vs. Gated Attention ($G_1$)

> **Budget:** `300,154,880` targets (`1,832 × 163,840`, `seed = 1337`, random init) · **Control:** `v2_control` (`1.0×` LR = `6e-4 / 8e-4`) → `3.506998` CE · **Best:** `v3_lr15x_control` (`1.5×` LR = `9e-4 / 1.2e-3`, `0` extra params) → **`3.445494` CE (`−61.5 mN`)** · **Decision:** Promote `1.5×` LR as the new working baseline; reject `G1-2A`.

![Experiment 1B Summary — Final Val CE Δ and Trajectory](results/exp1b_summary.png)

---

## 1. Question & Hypothesis

Experiment 1 showed that Gated Attention ($G_1$) did not outperform native attention sinks at the stock learning rates (`AdamW 6e-4 / Muon 8e-4`). However, because MiniPLE combines QK-Norm with Moonlight-scaled Newton-Schulz Muon orthogonalization on all hidden matrices, the default learning rates might be overly conservative. We designed a `2 × 2` factorial comparison crossing architecture (`Control` with sinks vs. `G1-2A` without sinks, both `d_ff=3072`) with peak LR (`1.0×` vs. `1.5×`, preserving the `4/3` Muon/AdamW ratio) to answer two questions:
1. Does raising peak LR to `1.5×` (`AdamW 9e-4 / Muon 1.2e-3`) improve stock MiniPLE at **zero extra parameters**?
2. Does `G1-2A` unlock a meaningful additional advantage in the higher-LR regime?

## 2. Protocol & Controlled Setup

- **Shared invariants:** Random initialization (`seed = 1337`), `300,154,880` targets (`1,832 × 163,840`), canonical Ultra-FineWeb corpus (`baselines/3b/data.sha256` verified `6/6 OK`), stock linear WSD cooldown (`1,282` stable + `550` decay steps), `1× RTX 2070` (`FP16 + GradScaler + SDPA + Liger`, logical `20 × 4` via `--physical-micro-batch 5`).
- **Factor changed:** Peak LR scaled symmetrically by `1.5×` (`--lr 9e-4 --muon-lr 1.2e-3`), evaluated independently on the frozen `128 × 2048` `val_l2.bin` set via `scripts/evaluate_loss.py`.
- **Stage-1 checkpoint saved:** `v3_lr15x_control` saved `stage1_end.pt` at step `1,282` (`SHA256: f2a7ff50d07972fdfde21fe6d355a66462ad7ee8f5f521441be8a57fd9a20e95`) to enable exact, bit-equivalent Stage-1 branching for the cooldown geometry tests in [Experiment 2](../esperimento_2/README.md).

## 3. Results

| Run (`pilot_300m_`) | Peak LR (`AdamW / Muon`) | Unique Params | Frozen Val CE ↓ | Δ vs `v2_control` | PPL ↓ | GPU-h (RTX 2070) | Final Grad Norm | Skips | SHA256 `final_l3_mix.pt` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `v2_control` *(Exp 1)* | `1.0×` (`6e-4 / 8e-4`) | `146,496,016` | `3.506998` | `0.000000` | `33.35` | `3.277` | `0.2090` | `0` | — |
| `v2_g1_2A_fullmlp` *(Exp 1)* | `1.0×` (`6e-4 / 8e-4`) | `152,394,112` | `3.507568` | `+0.000570` | `33.37` | `3.516` | — | `0` | — |
| **`v3_lr15x_control`** | **`1.5×` (`9e-4 / 1.2e-3`)** | **`146,496,016`** | **`3.445494`** | **`−0.061504` (`−61.5 mN`)** | **`31.36`** | `3.268` | `0.1705` | `0` | `058ceeaeb5a0...` |
| `v3_lr15x_g1_2A` | `1.5×` (`9e-4 / 1.2e-3`) | `152,394,112` | `3.443005` | `−0.063993` (`−64.0 mN`) | `31.28` | `3.469` | `0.1595` | `0` | `8f2844c01ce6...` |

## 4. Analysis & Ablations

- **Major optimization breakthrough (`−61.5 mN` at 0 extra parameters):** Raising the peak LR on the untouched stock architecture drops validation CE from `3.506998` to `3.445494` (`PPL 33.35 → 31.36`) with **zero FP16 skips** and a *lower* final gradient norm (`0.1705` vs `0.2090`). The stock `6e-4 / 8e-4` schedule significantly under-drove learning under QK-Norm + Muon.
- **Minimal `G1-2A` interaction (`−2.49 mN`):** At `1.5×` LR, `G1-2A` improves over the matched `1.5×` control by only `−0.002488` nats (`interaction = −3.06 mN`), which is below the `5 mN` promotion threshold while costing `+5.90M` parameters (`+4.03%`) and `+6%` wall time. Over `96%` of the gain comes from peak LR alone.

## 5. Limitations & Negative Findings

- Single seed (`1337`) at `300M` tokens in FP16 on RTX 2070.
- `G1-2A` is rejected on cost-benefit grounds; `v3_lr15x_control` (`3.445494`) becomes the calibrated working baseline for [Experiment 2](../esperimento_2/README.md) (while keeping `v2_control` and the supplied `3B` baseline as the formal Track A references).

## 6. Artifacts & Reproduction

- **Aggregated stats & raw logs:** [`results/summary_stats.json`](results/summary_stats.json), [`results/pilot_300m_v3_lr15x_control/`](results/pilot_300m_v3_lr15x_control/), [`results/pilot_300m_v3_lr15x_g1_2A/`](results/pilot_300m_v3_lr15x_g1_2A/).
- **Full checkpoint SHA256s:**
  - `stage1_end.pt` (`v3_lr15x_control`): `f2a7ff50d07972fdfde21fe6d355a66462ad7ee8f5f521441be8a57fd9a20e95`
  - `final_l3_mix.pt` (`v3_lr15x_control`): `058ceeaeb5a0d13396ee8548fb1aa72ee9682b53ce7bd775e3cba3a6460aff7e`
  - `final_l3_mix.pt` (`v3_lr15x_g1_2A`): `8f2844c01ce63c034953c33b41681b15207cff2773141e0ce2bd0434e5a18f64`
- **Reproduction:** Prepare and verify `data/ultrafineweb_3b` per [`docs/SETUP.md`](../docs/SETUP.md) and launch `train.py` with the exact flags logged in the `start` event of each run's `metrics.jsonl`.
