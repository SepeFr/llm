# Reusable Run Analysis & Plotting Utilities

Use these utilities for all routine run inspections, matched-step comparisons, and report plots instead of writing one-off Python scripts by hand.

## 1. `scripts/analyze_runs.py` (stdlib-only CLI + Python helpers)

Works on any host Python (no third-party dependencies). Accepts explicit directory paths or bare run names (auto-searched under `runs/`, `esperimento_*/results/`, and `baselines/`), deduplicates repeated steps on resumed runs, and handles both completed and in-progress runs.

### Common CLI commands

```bash
# Summary table vs a reference run (Val CE, Δ mN, tok/s, grad_med, w_rms_end, skips, VRAM)
python3 scripts/analyze_runs.py --ref pilot_300m_v7c_ple16_dm768_l20 \
  pilot_300m_v7d_ple16_dm768_l22 pilot_300m_v7d_cautious_wd

# Add aligned validation trajectory (--traj) and matched-step comparison (--matched)
# --matched auto-caps at the shortest/running run's current step (override with --up-to STEP)
python3 scripts/analyze_runs.py --ref pilot_300m_v7c_ple16_dm768_l20 \
  pilot_300m_v7d_ple16_dm768_l22 pilot_300m_v7d_normuon --traj --matched

# Machine-readable JSON output for pipelines or ledgers
python3 scripts/analyze_runs.py --ref pilot_300m_v7c_ple16_dm768_l20 \
  pilot_300m_v7d_normuon --matched --json
```

### Importable Python primitives

```python
from scripts.analyze_runs import (
    load_run,              # -> dict with train, val, val_json, start, complete
    summarize,             # -> val_ce, delta_mn, pre_cooldown_ce, cooldown_drop, grad/tok_s/w_rms/u_rms/skips/vram
    val_trajectory,        # -> aligned validation checkpoints + Δ mN vs ref
    matched_train_windows, # -> windowed train loss + Δ mN up to shortest run or up_to_step
    interp_val_at,         # -> piecewise-linear Val CE interpolation at any token count
)
```

## 2. `scripts/plot_runs.py` (standard PNG + SVG figures)

Built on `scripts/analyze_runs.py` (requires `matplotlib`). Generates the standard figures used in experiment reports:
- `<prefix>_summary.{png,svg}`: (A) Final Val CE Δ bars vs `--ref`, (B) Validation trajectory Δ vs `--ref`.
- `<prefix>_pareto.{png,svg}`: (A) Speed-vs-Quality Pareto frontier, (B) Stage-1 vs Cooldown gain decomposition.
- `<prefix>_train.{png,svg}` (with `--train`): Matched-step training loss Δ vs `--ref` for live/partial runs.

```bash
python3 scripts/plot_runs.py --ref pilot_300m_v7c_ple16_dm768_l20 \
  pilot_300m_v7d_ple16_dm768_l22 pilot_300m_v7d_cautious_wd \
  --out-dir esperimento_4/results --prefix phase_d --train
```

For complete logs, `wall_h` sums each start-to-last-event interval, including repeated work and excluding gaps between segments. It omits unlogged tails and external evaluation. Use the full log for costs. A truncated window is only a diagnostic for a single segment. Training telemetry can stop before the final evaluation. Check the completion event and validation JSON for the endpoint.
