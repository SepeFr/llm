#!/usr/bin/env python3
"""Reusable plotting CLI + helpers for MiniPLE runs (built on scripts/analyze_runs.py).

Usage:
  python3 scripts/plot_runs.py --ref pilot_300m_v7c_ple16_dm768_l20 \
      pilot_300m_v7d_ple16_dm768_l22 pilot_300m_v7d_cautious_wd \
      --out-dir esperimento_4/results --prefix phase_d
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import analyze_runs as ar

PALETTE = ["#007C99", "#4F46E5", "#C26A1B", "#0D9488", "#BE185D", "#64748B", "#0284C7", "#9CA3AF"]


def _style() -> None:
    plt.rcParams.update({
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })


def _save(fig: plt.Figure, out_dir: Path, stem: str) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in ("png", "svg"):
        p = out_dir / f"{stem}.{ext}"
        fig.savefig(p, dpi=180, bbox_inches="tight")
        paths.append(p)
    plt.close(fig)
    return paths


def plot_summary(runs: list[dict], ref: dict, out_dir: Path, prefix: str, threshold_mn: float = -5.0) -> list[Path]:
    """2-panel figure: (A) Final Val CE delta bars vs ref, (B) Val CE delta trajectory."""
    _style()
    ref_sum = ar.summarize(ref)
    ref_ce = ref_sum["val_ce"]
    ref_short = ar._short(ref["name"])

    completed = [(r, ar.summarize(r, ref_val=ref_ce)) for r in runs]
    completed = [(r, s) for r, s in completed if s["delta_mn"] is not None]
    completed.sort(key=lambda rs: rs[1]["val_ce"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, max(4.8, 0.42 * max(len(completed), 6) + 2.0)),
                                   gridspec_kw={"width_ratios": [1.05, 1.25]})

    # Panel A: Horizontal delta bars
    if completed:
        labels = [ar._short(s["name"]) for _, s in completed][::-1]
        deltas = [s["delta_mn"] for _, s in completed][::-1]
        colors = ["#007C99" if d <= threshold_mn else ("#64748B" if d < 0 else "#C53030") for d in deltas]
        y = list(range(len(labels)))
        bars = ax1.barh(y, deltas, color=colors, height=0.62, alpha=0.92)
        ax1.axvline(0.0, color="#0F172A", linewidth=1.1)
        ax1.axvline(threshold_mn, color="#007C99", linestyle="--", linewidth=1.1, label=f"Threshold ({threshold_mn:+.1f} mN)")
        ax1.set_yticks(y)
        ax1.set_yticklabels(labels, fontsize=9)
        ax1.set_xlim(min(deltas + [threshold_mn]) - 5.0, max(deltas + [0.0]) + 4.5)
        for bar, v in zip(bars, deltas):
            ax1.text(v + (-0.6 if v < 0 else 0.6), bar.get_y() + bar.get_height() / 2,
                     f"{v:+.2f}", va="center", ha="right" if v < 0 else "left", fontsize=8.5, fontweight="bold")
        ax1.legend(loc="lower left", fontsize=8.5, frameon=True)
    ax1.set_xlabel(f"Δ Final Val CE vs {ref_short} (mNats, lower is better)")
    ax1.set_title("A. Final Val CE Delta")

    # Panel B: Val CE delta trajectory vs tokens
    for idx, r in enumerate(runs):
        xs, ys = [], []
        for p in r["val"]:
            if "tokens" not in p or "loss" not in p:
                continue
            ref_y = ar.interp_val_at(ref, float(p["tokens"]))
            if ref_y is not None:
                xs.append(float(p["tokens"]) / 1e6)
                ys.append((float(p["loss"]) - ref_y) * 1000.0)
        if xs:
            s = ar.summarize(r, ref_val=ref_ce)
            tag = f"{ar._short(r['name'])} ({s['delta_mn']:+.1f})" if s["delta_mn"] is not None else f"{ar._short(r['name'])} (live)"
            ax2.plot(xs, ys, label=tag, color=PALETTE[idx % len(PALETTE)], linewidth=2.0, marker="o", markersize=3.0)
    ax2.axhline(0.0, color="#0F172A", linestyle="--", linewidth=1.1, label=f"{ref_short} (0.0)")
    ax2.set_xlabel("Training tokens (M)")
    ax2.set_ylabel(f"Val CE − {ref_short} (mNats)")
    ax2.set_title("B. Validation Trajectory Δ vs Reference")
    ax2.legend(loc="best", fontsize=8.0, frameon=True)

    fig.tight_layout()
    return _save(fig, out_dir, f"{prefix}_summary")


def plot_pareto(runs: list[dict], ref: dict, out_dir: Path, prefix: str, threshold_mn: float = -5.0) -> list[Path]:
    """2-panel figure: (A) Speed-Quality Pareto frontier, (B) Stage-1 vs Cooldown gain decomposition."""
    _style()
    ref_sum = ar.summarize(ref)
    ref_ce, ref_pre = ref_sum["val_ce"], ref_sum["pre_cooldown_ce"]
    ref_short = ar._short(ref["name"])

    items = [(r, ar.summarize(r, ref_val=ref_ce)) for r in runs]
    items = [(r, s) for r, s in items if s["val_ce"] is not None and s["tok_s_med"] is not None]
    items.sort(key=lambda rs: rs[1]["val_ce"])
    if not items:
        return []

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.2))

    # Panel A: Pareto
    xs = [s["tok_s_med"] / 1000.0 for _, s in items]
    ys = [s["val_ce"] for _, s in items]
    cs = ["#007C99" if (s["delta_mn"] or 0) <= threshold_mn else ("#64748B" if (s["delta_mn"] or 0) < 0 else "#C53030") for _, s in items]
    ax1.scatter(xs, ys, c=cs, s=75, zorder=4, edgecolors="#FFFFFF", linewidths=1.2)
    if ref_ce is not None:
        ax1.axhline(ref_ce, color="#0F172A", linestyle="--", linewidth=1.1, label=f"{ref_short} ({ref_ce:.4f})")

    order = sorted(range(len(items)), key=lambda i: (-xs[i], ys[i]))
    best, front = float("inf"), []
    for i in order:
        if ys[i] < best:
            best = ys[i]
            front.append((xs[i], ys[i]))
    front.sort()
    if len(front) >= 2:
        ax1.plot([p[0] for p in front], [p[1] for p in front], "--", color="#007C99", linewidth=1.5, label="Pareto frontier")

    for (_, s), x0, y0 in zip(items, xs, ys):
        ax1.annotate(ar._short(s["name"]), (x0, y0), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=8)
    ax1.set_xlabel("Median Throughput (k tok/s)")
    ax1.set_ylabel("Final Frozen Val CE (nats, lower is better)")
    ax1.set_title("A. Speed vs Quality Pareto")
    ax1.legend(loc="best", fontsize=8.5, frameon=True)

    # Panel B: Stage-1 vs Cooldown decomposition (top 6 with pre_cooldown_ce)
    decomp = [(r, s) for r, s in items if s["pre_cooldown_ce"] is not None and ref_pre is not None][:6]
    if decomp:
        names = [ar._short(s["name"]) for _, s in decomp]
        pre_d = [(s["pre_cooldown_ce"] - ref_pre) * 1000.0 for _, s in decomp]
        cool_d = [s["delta_mn"] - pd for (_, s), pd in zip(decomp, pre_d)]
        xb = list(range(len(names)))
        w = 0.36
        ax2.bar([x - w / 2 for x in xb], pre_d, width=w, color="#4F46E5", label="Δ at last pre-decay evaluation")
        ax2.bar([x + w / 2 for x in xb], cool_d, width=w, color="#007C99", label="Δ change to endpoint")
        ax2.axhline(0.0, color="#0F172A", linewidth=1.0)
        ax2.set_xticks(xb)
        ax2.set_xticklabels(names, rotation=16, ha="right", fontsize=8.5)
        ax2.legend(loc="best", fontsize=8.5, frameon=True)
    ax2.set_ylabel(f"Δ vs {ref_short} (mNats, negative = better)")
    ax2.set_title("B. Gain Decomposition: Stage 1 vs Cooldown")

    fig.tight_layout()
    return _save(fig, out_dir, f"{prefix}_pareto")


def plot_matched_train(runs: list[dict], ref: dict, out_dir: Path, prefix: str, up_to_step: int | None = None) -> list[Path]:
    """Single-panel matched-step training loss Δ vs ref (useful for live/partial runs)."""
    _style()
    windows = ar.matched_train_windows(runs, ref=ref, up_to_step=up_to_step)
    if not windows:
        return []
    ref_short = ar._short(ref["name"])
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    for idx, r in enumerate(runs):
        xs = [w["hi"] for w in windows if r["name"] in w["runs"] and w["runs"][r["name"]]["delta_mn"] is not None]
        ys = [w["runs"][r["name"]]["delta_mn"] for w in windows if r["name"] in w["runs"] and w["runs"][r["name"]]["delta_mn"] is not None]
        if xs:
            ax.plot(xs, ys, label=ar._short(r["name"]), color=PALETTE[idx % len(PALETTE)], linewidth=2.0, marker="o", markersize=3.5)
    ax.axhline(0.0, color="#0F172A", linestyle="--", linewidth=1.1, label=f"{ref_short} (0.0)")
    ax.set_xlabel("Training step")
    ax.set_ylabel(f"Train loss − {ref_short} (mNats, lower is better)")
    ax.set_title(f"Matched-Step Train Loss Δ vs {ref_short} (up to step {windows[-1]['hi']})")
    ax.legend(loc="best", fontsize=8.5, frameon=True)
    fig.tight_layout()
    return _save(fig, out_dir, f"{prefix}_train")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Generate standard MiniPLE comparison plots (PNG + SVG).")
    p.add_argument("runs", nargs="+", help="Run names or directories to plot")
    p.add_argument("--ref", required=True, help="Reference run name or directory")
    p.add_argument("--out-dir", type=Path, required=True, help="Output directory for figures")
    p.add_argument("--prefix", default="comparison", help="Filename prefix (default: comparison)")
    p.add_argument("--threshold", type=float, default=-5.0, help="Promotion threshold in mNats (default: -5.0)")
    p.add_argument("--train", action="store_true", help="Also plot matched-step train loss delta")
    p.add_argument("--up-to", type=int, default=None, help="Explicit step cap for --train")
    args = p.parse_args(argv)

    ref = ar.load_run(args.ref)
    runs = [ar.load_run(r) for r in args.runs]
    written = plot_summary(runs, ref, args.out_dir, args.prefix, threshold_mn=args.threshold)
    written += plot_pareto(runs, ref, args.out_dir, args.prefix, threshold_mn=args.threshold)
    if args.train:
        written += plot_matched_train(runs, ref, args.out_dir, args.prefix, up_to_step=args.up_to)
    for path in written:
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
