#!/usr/bin/env python3
"""
Statistical analysis and publication-quality plotting for Track A 3B experiments:
  - Baseline 3B (supplied control, 146,496,016 params)
  - track_a_3b_v5_iso (iso-parameter ablation, 146,496,052 params, LR 2.0x + x0_residual)
  - track_a_3b_v5_combined (full candidate, 160,873,012 params, LR 2.0x + x0_residual + d_ff=3696)

Outputs:
  - final_3b/statistical_analysis.json
  - final_3b/comparison_3b_vs_baseline.{png,svg}
  - final_3b/ablation_decomposition_3b.{png,svg}
  - final_3b/telemetry_3b_comparison.{png,svg}
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_miniple")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = Path(__file__).resolve().parent

RUNS = {
    "baseline": {
        "label": "Baseline 3B (supplied, 146.50M)",
        "short": "Baseline 3B",
        "dir": ROOT / "baselines/3b",
        "params": 146_496_016,
        "color": "#5C677D",
        "ls": "--",
        "lw": 2.0,
    },
    "v5_iso": {
        "label": "v5_iso (146.50M, +36 | LR 2× + x0)",
        "short": "v5_iso",
        "dir": OUT_DIR / "results/track_a_3b_v5_iso",
        "params": 146_496_052,
        "color": "#1D7874",
        "ls": "-",
        "lw": 2.2,
    },
    "v5_combined": {
        "label": "v5_combined (160.87M | + d_ff=3696)",
        "short": "v5_combined",
        "dir": OUT_DIR / "results/track_a_3b_v5_combined",
        "params": 160_873_012,
        "color": "#D95D39",
        "ls": "-",
        "lw": 2.4,
    },
}

TARGET_CE = 3.0082439556717873
OFFICIAL_METRICS = {
    "hellaswag": ("acc_norm,none", "acc_norm_stderr,none", "acc_norm"),
    "piqa": ("acc,none", "acc_stderr,none", "acc"),
    "arc_easy": ("acc,none", "acc_stderr,none", "acc"),
    "arc_challenge": ("acc_norm,none", "acc_norm_stderr,none", "acc_norm"),
}


def load_run(run_dir: Path) -> dict[str, Any]:
    val_json = json.loads((run_dir / "validation.json").read_text())
    eval_json = json.loads((run_dir / "evaluation.json").read_text())
    rows = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines() if line.strip()]
    start_row = next((r for r in rows if r.get("event") == "start"), None)
    train_rows = [r for r in rows if r.get("event") == "train"]
    val_rows = [r for r in rows if r.get("event") == "validation"]
    return {
        "validation": val_json,
        "evaluation": eval_json,
        "start": start_row,
        "train": train_rows,
        "val": val_rows,
    }


def wald_test(p1: float, se1: float, p0: float, se0: float) -> dict[str, float]:
    diff = p1 - p0
    se_diff = math.sqrt(se1 * se1 + se0 * se0)
    z = diff / se_diff if se_diff > 0 else 0.0
    p_val = math.erfc(abs(z) / math.sqrt(2.0))
    return {
        "diff_pp": diff * 100.0,
        "se_diff_pp": se_diff * 100.0,
        "ci95_low_pp": (diff - 1.959963984540054 * se_diff) * 100.0,
        "ci95_high_pp": (diff + 1.959963984540054 * se_diff) * 100.0,
        "z": z,
        "p_two_sided": p_val,
    }


def find_target_crossing(val_rows: list[dict[str, Any]], target: float = TARGET_CE) -> dict[str, Any]:
    prev = None
    for row in val_rows:
        if row["loss"] <= target:
            return {
                "reached": True,
                "preceding": prev,
                "qualifying": row,
            }
        prev = row
    return {"reached": False, "preceding": prev, "qualifying": None}


def summarize_telemetry(data: dict[str, Any]) -> dict[str, Any]:
    train = data["train"]
    start_t = data["start"]["time_unix"] if data["start"] else train[0]["time_unix"]
    end_t = max(
        train[-1]["time_unix"],
        data["val"][-1]["time_unix"] if data["val"] else 0.0,
    )
    elapsed_s = end_t - start_t

    stable_rows = [r for r in train if r["step"] > 62 and r["step"] <= 12817]
    decay_rows = [r for r in train if r["step"] > 12817]

    tps_stable = float(np.median([r["tokens_per_second"] for r in stable_rows]))
    tps_decay = float(np.median([r["tokens_per_second"] for r in decay_rows]))

    gn_all = np.array([r["grad_norm"] for r in train], dtype=float)
    gn_stable = np.array([r["grad_norm"] for r in stable_rows], dtype=float)
    gn_decay = np.array([r["grad_norm"] for r in decay_rows], dtype=float)

    peak_alloc = max((r.get("peak_allocated_gib", 0.0) for r in train), default=0.0)
    peak_res = max((r.get("peak_reserved_gib", 0.0) for r in train), default=0.0)
    skips = max((r.get("skipped_steps", 0) for r in train), default=0)

    crossing = find_target_crossing(data["val"])
    time_to_target_s = None
    if crossing["reached"] and crossing["qualifying"] is not None:
        time_to_target_s = crossing["qualifying"]["time_unix"] - start_t

    return {
        "elapsed_seconds": elapsed_s,
        "gpu_hours": elapsed_s / 3600.0,
        "time_to_target_seconds": time_to_target_s,
        "time_to_target_hours": (time_to_target_s / 3600.0) if time_to_target_s else None,
        "median_tps_stable": tps_stable,
        "median_tps_decay": tps_decay,
        "peak_allocated_gib": peak_alloc,
        "peak_reserved_gib": peak_res,
        "skipped_steps": skips,
        "grad_norm_median_all": float(np.median(gn_all)),
        "grad_norm_p95_all": float(np.percentile(gn_all, 95)),
        "grad_norm_max_all": float(np.max(gn_all)),
        "grad_norm_median_stable": float(np.median(gn_stable)),
        "grad_norm_median_decay": float(np.median(gn_decay)),
        "target_crossing": crossing,
    }


def rolling_median(arr: np.ndarray, window: int = 15) -> np.ndarray:
    half = window // 2
    out = np.empty_like(arr)
    n = len(arr)
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        out[i] = np.median(arr[lo:hi])
    return out


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "legend.frameon": True,
        "legend.framealpha": 0.92,
        "legend.edgecolor": "#D0D7DE",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def plot_comparison_curves(loaded: dict[str, dict[str, Any]], stats: dict[str, Any]) -> None:
    fig, (ax, axz) = plt.subplots(1, 2, figsize=(14.5, 5.6), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Left panel: Full 0 -> 3.0B trajectory
    for key in ["baseline", "v5_iso", "v5_combined"]:
        cfg = RUNS[key]
        vals = loaded[key]["val"]
        tok_b = np.array([v["tokens"] / 1e9 for v in vals])
        ce = np.array([v["loss"] for v in vals])
        final_ce = loaded[key]["validation"]["loss"]
        ax.plot(
            tok_b, ce,
            color=cfg["color"], linestyle=cfg["ls"], linewidth=cfg["lw"],
            label=f"{cfg['label']}  →  {final_ce:.4f}",
            zorder=3 if key != "baseline" else 2,
        )

    ax.axhline(TARGET_CE, color="#495057", linestyle=":", linewidth=1.3, label=f"Baseline 3B target ({TARGET_CE:.4f})", zorder=1)
    ax.axvline(1.5, color="#8D99AE", linestyle="-.", linewidth=1.1, alpha=0.8)
    ax.axvline(2.1, color="#6C757D", linestyle="-.", linewidth=1.2, alpha=0.9)
    ax.text(1.52, 3.56, "L3 mix 75/25\n(1.50B)", fontsize=8.3, color="#5C677D", va="top")
    ax.text(2.12, 3.56, "Linear decay +\nfull softmax\n(2.10B)", fontsize=8.3, color="#495057", va="top")

    ax.set_xlim(0.0, 3.05)
    ax.set_ylim(2.93, 3.92)
    ax.set_xlabel("Consumed Training Tokens (Billions)")
    ax.set_ylabel("Frozen Full-Vocab Validation CE (nats ↓)")
    ax.set_title("A. Full 3B Validation Trajectory (0 → 3.0B Tokens)")
    ax.legend(loc="upper right", fontsize=8.3)

    # Right panel: Zoomed Decay Phase (2.1B -> 3.0B) with exact target crossings
    for key in ["baseline", "v5_iso", "v5_combined"]:
        cfg = RUNS[key]
        vals = loaded[key]["val"]
        tok_b = np.array([v["tokens"] / 1e9 for v in vals])
        ce = np.array([v["loss"] for v in vals])
        mask = tok_b >= 2.08
        axz.plot(tok_b[mask], ce[mask], color=cfg["color"], linestyle=cfg["ls"], linewidth=cfg["lw"] + 0.2, zorder=3)

    axz.axhline(TARGET_CE, color="#495057", linestyle=":", linewidth=1.4, zorder=1)
    axz.text(2.10, TARGET_CE + 0.003, f"Target = {TARGET_CE:.4f}", fontsize=8.2, color="#495057", va="bottom")

    # Mark target crossings cleanly
    cross_specs = [
        ("v5_combined", (2.22, 2.972)),
        ("v5_iso", (2.42, 3.058)),
    ]
    for key, text_xy in cross_specs:
        cross = stats["telemetry"][key]["target_crossing"]
        if cross["reached"]:
            q = cross["qualifying"]
            x = q["tokens"] / 1e9
            y = q["loss"]
            axz.scatter([x], [y], color=RUNS[key]["color"], s=65, zorder=5, edgecolor="white", linewidth=1.1)
            axz.annotate(
                f"{RUNS[key]['short']} crosses target\n@ {x:.3f}B (CE {y:.4f})",
                xy=(x, y),
                xytext=text_xy,
                fontsize=8.3,
                fontweight="bold",
                color=RUNS[key]["color"],
                arrowprops=dict(arrowstyle="->", color=RUNS[key]["color"], lw=1.2),
                bbox=dict(boxstyle="round,pad=0.28", fc="white", ec=RUNS[key]["color"], alpha=0.95),
            )

    # Annotate final endpoints
    for key, dy in [("baseline", 0.004), ("v5_iso", -0.001), ("v5_combined", -0.005)]:
        final_ce = loaded[key]["validation"]["loss"]
        axz.scatter([3.0], [final_ce], color=RUNS[key]["color"], s=45, zorder=5)
        axz.text(3.015, final_ce + dy, f"{final_ce:.4f}", fontsize=8.4, fontweight="bold", color=RUNS[key]["color"], va="center")

    axz.set_xlim(2.08, 3.10)
    axz.set_ylim(2.945, 3.205)
    axz.set_xlabel("Consumed Training Tokens (Billions)")
    axz.set_ylabel("Frozen Full-Vocab Validation CE (nats ↓)")
    axz.set_title("B. Cooldown Zoom (2.1B → 3.0B) & Target Crossings")

    fig.suptitle("Track A 3B Validation: Baseline vs Iso-Parameter (v5_iso) vs Full Candidate (v5_combined)", fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(OUT_DIR / f"comparison_3b_vs_baseline.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_ablation_decomposition(loaded: dict[str, dict[str, Any]], stats: dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), gridspec_kw={"width_ratios": [1.35, 1.0, 1.35]})

    # Panel A: Decomposed Delta CE over tokens
    ax = axes[0]
    decomp = stats["trajectory_decomposition"]
    tok_b = np.array([d["tokens"] / 1e9 for d in decomp])
    d_opt = np.array([d["delta_opt_x0"] for d in decomp])
    d_dff = np.array([d["delta_dff"] for d in decomp])
    d_tot = np.array([d["delta_total"] for d in decomp])

    mask = tok_b >= 0.40  # after early steep transient for readability
    ax.axhline(0.0, color="#495057", linewidth=1.0)
    ax.axvline(1.5, color="#8D99AE", linestyle="-.", linewidth=1.0, alpha=0.7)
    ax.axvline(2.1, color="#6C757D", linestyle="-.", linewidth=1.1, alpha=0.85)

    ax.fill_between(tok_b[mask], 0, d_opt[mask], color="#1D7874", alpha=0.28, label="LR 2× + x0_residual (iso-param)")
    ax.fill_between(tok_b[mask], d_opt[mask], d_tot[mask], color="#D95D39", alpha=0.28, label="d_ff: 3072 → 3696 (+14.38M params)")
    ax.plot(tok_b[mask], d_opt[mask], color="#1D7874", linewidth=2.0)
    ax.plot(tok_b[mask], d_tot[mask], color="#D95D39", linewidth=2.2, label="Total gain (v5_combined − Baseline)")
    ax.plot(tok_b[mask], d_dff[mask], color="#7A3E9D", linestyle=":", linewidth=1.7, label="Marginal d_ff alone (v5_comb − v5_iso)")

    ax.text(2.12, -0.003, "Decay\nstart", fontsize=8, color="#495057", va="top")
    ax.set_xlim(0.40, 3.04)
    ax.set_ylim(-0.070, 0.008)
    ax.set_xlabel("Consumed Training Tokens (Billions)")
    ax.set_ylabel("Δ Validation CE vs Baseline 3B (nats, lower = better)")
    ax.set_title("A. Factor Decomposition Across Training")
    ax.legend(loc="lower left", fontsize=7.8)

    # Panel B: Final 3B Waterfall / Attribution
    ax = axes[1]
    base_ce = loaded["baseline"]["validation"]["loss"]
    iso_ce = loaded["v5_iso"]["validation"]["loss"]
    comb_ce = loaded["v5_combined"]["validation"]["loss"]
    gain_opt = base_ce - iso_ce
    gain_dff = iso_ce - comb_ce
    gain_tot = base_ce - comb_ce

    bars_x = np.arange(3)
    labels = ["LR 2× + x0\n(iso-param\n+36 scalars)", "d_ff 3072→3696\n(+14.38M params\n+9.81%)", "Total Gain\n(v5_combined\nvs Baseline)"]
    vals_nats = [gain_opt, gain_dff, gain_tot]
    colors = ["#1D7874", "#7A3E9D", "#D95D39"]
    bars = ax.bar(bars_x, vals_nats, color=colors, width=0.58, edgecolor="white", linewidth=1.2)

    pcts = [gain_opt / gain_tot * 100.0, gain_dff / gain_tot * 100.0, 100.0]
    for bar, val, pct in zip(bars, vals_nats, pcts):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 0.0014,
            f"−{val:.5f}\n({pct:.1f}%)",
            ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#222222",
        )

    ax.set_xticks(bars_x)
    ax.set_xticklabels(labels, fontsize=8.4)
    ax.set_ylim(0, 0.064)
    ax.set_ylabel("Validation CE Improvement (nats gained ↑)")
    ax.set_title("B. Final 3B Gain Attribution")

    # Panel C: Zero-Shot Benchmarks with ±1 stderr
    ax = axes[2]
    tasks = ["hellaswag", "piqa", "arc_easy", "arc_challenge"]
    task_labels = ["HellaSwag\n(acc_norm)\nn=10,042", "PIQA\n(acc)\nn=1,838", "ARC-Easy\n(acc)\nn=2,376", "ARC-Chall.\n(acc_norm)\nn=1,172"]
    x = np.arange(len(tasks))
    w = 0.25

    for idx, key in enumerate(["baseline", "v5_iso", "v5_combined"]):
        means = []
        errs = []
        for t in tasks:
            m_key, se_key, _ = OFFICIAL_METRICS[t]
            r = loaded[key]["evaluation"]["results"][t]
            means.append(r[m_key] * 100.0)
            errs.append(r[se_key] * 100.0)
        offset = (idx - 1) * w
        ax.bar(
            x + offset, means, width=w, yerr=errs, capsize=3,
            color=RUNS[key]["color"], alpha=0.92,
            label=RUNS[key]["short"], edgecolor="white", linewidth=0.8,
            error_kw={"elinewidth": 1.1, "ecolor": "#2B2D42"},
        )

    # Mark HellaSwag significance without overlap
    hs_comb_p = stats["benchmark_tests"]["v5_combined_vs_baseline"]["hellaswag"]["official"]["p_two_sided"]
    hs_iso_p = stats["benchmark_tests"]["v5_iso_vs_baseline"]["hellaswag"]["official"]["p_two_sided"]
    ax.text(-0.08, 35.6, f"† p={hs_iso_p:.3f}", ha="center", va="bottom", fontsize=7.5, color="#1D7874", fontweight="bold")
    ax.text(0.32, 38.2, f"** p={hs_comb_p:.3f}", ha="center", va="bottom", fontsize=7.7, color="#D95D39", fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(task_labels, fontsize=8.4)
    ax.set_ylim(18, 71)
    ax.set_ylabel("Zero-Shot Accuracy (%) ± 1 stderr")
    ax.set_title("C. Zero-Shot Benchmarks (Full, No --limit)")
    ax.legend(loc="upper right", fontsize=8.2)

    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(OUT_DIR / f"ablation_decomposition_3b.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_telemetry(loaded: dict[str, dict[str, Any]], stats: dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9))

    # Panel A: Training loss split by objective (sampled pr360 vs full softmax)
    ax = axes[0]
    for key in ["baseline", "v5_iso", "v5_combined"]:
        cfg = RUNS[key]
        tr = loaded[key]["train"]
        tok_b = np.array([r["tokens"] / 1e9 for r in tr])
        loss = np.array([r["loss"] for r in tr])
        cand = np.array([r.get("candidate_max", 32768) for r in tr])

        sampled = (cand < 32768) & (tok_b >= 0.05)
        full = (cand >= 32768) & (tok_b >= 2.09)

        if np.any(sampled):
            ax.plot(tok_b[sampled], rolling_median(loss[sampled], 11), color=cfg["color"], ls=cfg["ls"], lw=1.7, label=f"{cfg['short']}")
        if np.any(full):
            ax.plot(tok_b[full], rolling_median(loss[full], 11), color=cfg["color"], ls=cfg["ls"], lw=2.0)

    ax.axvline(2.1, color="#495057", linestyle="-.", linewidth=1.2)
    ax.text(1.05, 4.18, "Sampled Softmax (pr360, ≤10,240 cand.)\n[diagnostic only — not comparable to CE]", ha="center", fontsize=7.8, color="#5C677D",
            bbox=dict(boxstyle="round,pad=0.25", fc="#F8F9FA", ec="#DEE2E6"))
    ax.text(2.55, 3.65, "Full Softmax\n(32,768 vocab)", ha="center", fontsize=7.8, color="#495057",
            bbox=dict(boxstyle="round,pad=0.25", fc="#F8F9FA", ec="#DEE2E6"))
    ax.set_xlim(0.05, 3.03)
    ax.set_ylim(2.55, 4.35)
    ax.set_xlabel("Consumed Training Tokens (Billions)")
    ax.set_ylabel("Training Loss (rolling median, split by objective)")
    ax.set_title("A. Training Loss by Objective Regime")
    ax.legend(loc="lower left", fontsize=8.2)

    # Panel B: Gradient norm stability
    ax = axes[1]
    for key in ["baseline", "v5_iso", "v5_combined"]:
        cfg = RUNS[key]
        tr = loaded[key]["train"]
        tok_b = np.array([r["tokens"] / 1e9 for r in tr])
        gn = np.array([r["grad_norm"] for r in tr])
        mask = tok_b >= 0.05
        ax.plot(tok_b[mask], rolling_median(gn[mask], 19), color=cfg["color"], ls=cfg["ls"], lw=1.9, label=f"{cfg['short']} (med={np.median(gn):.2f})")
    ax.axvline(2.1, color="#6C757D", linestyle="-.", linewidth=1.1, alpha=0.8)
    ax.axhline(1.0, color="#E63946", linestyle=":", linewidth=1.1, alpha=0.7, label="Grad clip (1.0)")
    ax.set_xlim(0.05, 3.03)
    ax.set_ylim(0.10, 0.72)
    ax.set_xlabel("Consumed Training Tokens (Billions)")
    ax.set_ylabel("Global Gradient L2 Norm (rolling median)")
    ax.set_title("B. Optimization Stability (0 Skips All Runs)")
    ax.legend(loc="upper right", fontsize=8.0)

    # Panel C: Quality vs Compute (GPU-hours & Peak VRAM)
    ax = axes[2]
    for key in ["baseline", "v5_iso", "v5_combined"]:
        cfg = RUNS[key]
        hrs = stats["telemetry"][key]["gpu_hours"]
        ce = loaded[key]["validation"]["loss"]
        vram = stats["telemetry"][key]["peak_reserved_gib"] or 19.25
        ax.scatter([hrs], [ce], s=140, color=cfg["color"], edgecolor="white", linewidth=1.4, zorder=4)
        dx = -0.05 if key == "v5_combined" else 0.04
        ha = "right" if key == "v5_combined" else "left"
        dy = 0.004 if key == "baseline" else (-0.005 if key == "v5_combined" else 0.004)
        ax.annotate(
            f"{cfg['short']}\nCE {ce:.4f} | {hrs:.2f}h\nVRAM {vram:.2f} GiB",
            xy=(hrs, ce),
            xytext=(hrs + dx, ce + dy),
            ha=ha, va="center", fontsize=8.2, fontweight="bold", color=cfg["color"],
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=cfg["color"], alpha=0.9),
        )
    ax.axhline(TARGET_CE, color="#495057", linestyle=":", linewidth=1.1)
    ax.set_xlim(10.2, 12.5)
    ax.set_ylim(2.942, 3.024)
    ax.set_xlabel("Total Training Wall-Time on 1× RTX 3090 (GPU-hours)")
    ax.set_ylabel("Final Frozen Validation CE (nats ↓)")
    ax.set_title("C. Quality–Compute Trade-off (3B Tokens)")

    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(OUT_DIR / f"telemetry_3b_comparison.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    setup_style()
    loaded = {k: load_run(v["dir"]) for k, v in RUNS.items()}

    # 1. Telemetry summaries
    telemetry = {k: summarize_telemetry(loaded[k]) for k in RUNS}

    # 2. Trajectory decomposition aligned by step
    by_step = {
        k: {r["step"]: r for r in loaded[k]["val"]}
        for k in RUNS
    }
    common_steps = sorted(set(by_step["baseline"]) & set(by_step["v5_iso"]) & set(by_step["v5_combined"]))
    traj_decomp = []
    for s in common_steps:
        b = by_step["baseline"][s]
        iso = by_step["v5_iso"][s]
        comb = by_step["v5_combined"][s]
        d_opt = iso["loss"] - b["loss"]
        d_dff = comb["loss"] - iso["loss"]
        d_tot = comb["loss"] - b["loss"]
        traj_decomp.append({
            "step": s,
            "tokens": b["tokens"],
            "baseline_ce": b["loss"],
            "v5_iso_ce": iso["loss"],
            "v5_combined_ce": comb["loss"],
            "delta_opt_x0": d_opt,
            "delta_dff": d_dff,
            "delta_total": d_tot,
            "share_opt_x0_pct": (d_opt / d_tot * 100.0) if abs(d_tot) > 1e-9 else None,
            "share_dff_pct": (d_dff / d_tot * 100.0) if abs(d_tot) > 1e-9 else None,
        })

    # 3. Final CE & bits-per-token decomposition
    b_ce = loaded["baseline"]["validation"]["loss"]
    i_ce = loaded["v5_iso"]["validation"]["loss"]
    c_ce = loaded["v5_combined"]["validation"]["loss"]
    ln2 = math.log(2.0)

    final_summary = {
        "baseline_ce": b_ce,
        "v5_iso_ce": i_ce,
        "v5_combined_ce": c_ce,
        "baseline_ppl": loaded["baseline"]["validation"]["perplexity"],
        "v5_iso_ppl": loaded["v5_iso"]["validation"]["perplexity"],
        "v5_combined_ppl": loaded["v5_combined"]["validation"]["perplexity"],
        "baseline_bpt": b_ce / ln2,
        "v5_iso_bpt": i_ce / ln2,
        "v5_combined_bpt": c_ce / ln2,
        "delta_iso_vs_base_nats": i_ce - b_ce,
        "delta_comb_vs_base_nats": c_ce - b_ce,
        "delta_comb_vs_iso_nats": c_ce - i_ce,
        "share_opt_x0_pct": (i_ce - b_ce) / (c_ce - b_ce) * 100.0,
        "share_dff_pct": (c_ce - i_ce) / (c_ce - b_ce) * 100.0,
        "ppl_reduction_iso_pct": (1.0 - loaded["v5_iso"]["validation"]["perplexity"] / loaded["baseline"]["validation"]["perplexity"]) * 100.0,
        "ppl_reduction_comb_pct": (1.0 - loaded["v5_combined"]["validation"]["perplexity"] / loaded["baseline"]["validation"]["perplexity"]) * 100.0,
    }

    # 4. Statistical significance tests on zero-shot benchmarks
    pairs = [
        ("v5_combined_vs_baseline", "v5_combined", "baseline"),
        ("v5_iso_vs_baseline", "v5_iso", "baseline"),
        ("v5_combined_vs_v5_iso", "v5_combined", "v5_iso"),
    ]
    bench_tests: dict[str, Any] = {}
    for pname, k1, k0 in pairs:
        bench_tests[pname] = {}
        r1 = loaded[k1]["evaluation"]["results"]
        r0 = loaded[k0]["evaluation"]["results"]
        for task, (m_key, se_key, m_name) in OFFICIAL_METRICS.items():
            bench_tests[pname][task] = {
                "official_metric": m_name,
                "official": wald_test(r1[task][m_key], r1[task][se_key], r0[task][m_key], r0[task][se_key]),
                "raw_acc": wald_test(r1[task]["acc,none"], r1[task]["acc_stderr,none"], r0[task]["acc,none"], r0[task]["acc_stderr,none"]),
            }

    # Macro averages (official and raw)
    macro = {}
    for key in RUNS:
        res = loaded[key]["evaluation"]["results"]
        off_vals = [res[t][OFFICIAL_METRICS[t][0]] * 100.0 for t in OFFICIAL_METRICS]
        raw_vals = [res[t]["acc,none"] * 100.0 for t in OFFICIAL_METRICS]
        macro[key] = {
            "official_macro_avg_pct": float(np.mean(off_vals)),
            "raw_acc_macro_avg_pct": float(np.mean(raw_vals)),
        }

    stats = {
        "final_summary": final_summary,
        "telemetry": telemetry,
        "macro_benchmarks": macro,
        "benchmark_tests": bench_tests,
        "trajectory_decomposition": traj_decomp,
    }

    (OUT_DIR / "statistical_analysis.json").write_text(json.dumps(stats, indent=2) + "\n")

    # 5. Generate plots
    plot_comparison_curves(loaded, stats)
    plot_ablation_decomposition(loaded, stats)
    plot_telemetry(loaded, stats)

    # Print crisp console summary
    print("=== FINAL 3B COMPARISON ===")
    print(f"Baseline 3B  : CE={b_ce:.7f} | PPL={final_summary['baseline_ppl']:.4f} | BPT={final_summary['baseline_bpt']:.4f}")
    print(f"v5_iso       : CE={i_ce:.7f} | PPL={final_summary['v5_iso_ppl']:.4f} | BPT={final_summary['v5_iso_bpt']:.4f} | dCE={final_summary['delta_iso_vs_base_nats']:+.7f} ({final_summary['share_opt_x0_pct']:.2f}%)")
    print(f"v5_combined  : CE={c_ce:.7f} | PPL={final_summary['v5_combined_ppl']:.4f} | BPT={final_summary['v5_combined_bpt']:.4f} | dCE={final_summary['delta_comb_vs_base_nats']:+.7f} (d_ff={final_summary['delta_comb_vs_iso_nats']:+.7f}, {final_summary['share_dff_pct']:.2f}%)")
    print("\n=== TARGET CROSSINGS (<= 3.0082439557) ===")
    for k in ["v5_iso", "v5_combined"]:
        c = telemetry[k]["target_crossing"]
        p, q = c["preceding"], c["qualifying"]
        print(f"{k:12s}: prev step={p['step']} ({p['tokens']/1e9:.3f}B, CE={p['loss']:.6f}) -> qual step={q['step']} ({q['tokens']/1e9:.3f}B, CE={q['loss']:.6f}), time={telemetry[k]['time_to_target_hours']:.2f}h")
    print("\n=== TELEMETRY ===")
    for k in ["baseline", "v5_iso", "v5_combined"]:
        t = telemetry[k]
        print(f"{k:12s}: {t['gpu_hours']:.3f}h ({t['elapsed_seconds']:.1f}s) | stable={t['median_tps_stable']:.0f} tok/s | decay={t['median_tps_decay']:.0f} tok/s | VRAM={t['peak_allocated_gib']:.2f}/{t['peak_reserved_gib']:.2f} GiB | gn_med={t['grad_norm_median_all']:.3f} (p95={t['grad_norm_p95_all']:.3f}, max={t['grad_norm_max_all']:.3f}) | skips={t['skipped_steps']}")
    print("\n=== BENCHMARK WALD Z-TESTS (OFFICIAL METRICS) ===")
    for pname in bench_tests:
        print(f"-- {pname} --")
        for task, vals in bench_tests[pname].items():
            o = vals["official"]
            print(f"  {task:14s} ({vals['official_metric']:8s}): diff={o['diff_pp']:+6.2f} pp (95% CI [{o['ci95_low_pp']:+.2f}, {o['ci95_high_pp']:+.2f}]), z={o['z']:+.2f}, p={o['p_two_sided']:.4f}")
    print("\n=== MACRO AVERAGES ===")
    for k, m in macro.items():
        print(f"  {k:12s}: official={m['official_macro_avg_pct']:.2f}% | raw_acc={m['raw_acc_macro_avg_pct']:.2f}%")
    print("\n=== KEY TRAJECTORY MILESTONES ===")
    milestones = {250, 1000, 2500, 5000, 9000, 12750, 13000, 15000, 16500, 16750, 17000, 17250, 17500, 18000, 18310}
    for d in traj_decomp:
        if d["step"] in milestones:
            print(f"  step {d['step']:5d} ({d['tokens']/1e6:6.1f}M): base={d['baseline_ce']:.4f} | iso={d['v5_iso_ce']:.4f} ({d['delta_opt_x0']:+.4f}) | comb={d['v5_combined_ce']:.4f} ({d['delta_total']:+.4f}) | d_ff={d['delta_dff']:+.4f}")


if __name__ == "__main__":
    main()
