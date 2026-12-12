"""Reproducible statistical analysis and plotting for Experiment 4 (300M Track A screening).

Reads frozen validation.json and metrics.jsonl from esperimento_4/results/ alongside the
verified 300M controls (pilot_300m_v5_combined and pilot_baseline_300m_rtx3070ti),
computes exact statistics, writes esperimento_4/results/summary_stats_exp4.json,
and generates publication-ready SVG/PNG figures.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from statistics import median
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "esperimento_4" / "results"

PILOTS = [
    # Phase C
    ("pilot_300m_v7c_ple16_dm768_l20",     "C1: ple=16, dm=768, L=20, d_ff=3024",  "Phase C (Depth)"),
    ("pilot_300m_v7c_more_global_attn",    "C3: ple=16, dm=768, 8G/10L attn",      "Phase C (Attn)"),
    ("pilot_300m_v7c_adamw_b185_b299",     "C2: ple=16, dm=768, AdamW(0.85,0.99)", "Phase C (AdamW)"),
    # Phase B
    ("pilot_300m_v7b_ple16_dm768",         "B1: ple=16, dm=768, L=18, d_ff=3520",  "Phase B (PLE=16)"),
    ("pilot_300m_v7_combined",             "Gate: ple=32, dm=768 + LR 2.5x",       "Phase B (Gate)"),
    ("pilot_300m_v7b_dm896_l16_ple32",     "B2: ple=32, dm=896, L=16, d_ff=2928",  "Phase B (Width)"),
    # Phase A
    ("pilot_300m_v7_ple32_dm768_dff3152",  "D1D: ple=32, dm=768, d_ff=3152",       "Phase A (Width)"),
    ("pilot_300m_v7_ple32_l22_dff3456",    "D1C: ple=32, L=22, d_ff=3456",         "Phase A (Depth)"),
    ("pilot_300m_v7_lr25x",                "D3A: Peak LR 2.5x (1.5e-3/2.0e-3)",    "Phase A (LR)"),
    ("pilot_300m_v7_ple32_dff4560",        "D1A: ple=32, d_ff=4560",               "Phase A (FFN)"),
    ("pilot_300m_v7_swiglu_iso",           "D4A: SwiGLU iso-param (d_ff=2464)",    "Phase A (MLP)"),
    ("pilot_300m_v7_full_softmax",         "D2:  Full-vocab softmax (step 1)",     "Phase A (Softmax)"),
    ("pilot_300m_v7_wd005",                "D4B: Muon weight_decay=0.05",          "Phase A (WD)"),
    ("pilot_300m_v7_decay45pct",           "D3C: Linear cooldown 45% (1008+824)",  "Phase A (Decay)"),
]

V5_CONTROL_DIR = ROOT / "esperimento_2" / "results" / "pilot_300m_v5_combined"
BASE_300M_DIR = ROOT / "esperimento_1" / "results" / "pilot_baseline_300m_rtx3070ti"
PARAM_CAP = 161_145_617
PROMOTION_THRESHOLD_NATS = -0.005


def pct(sorted_vals: list[float], q: float) -> float | None:
    if not sorted_vals:
        return None
    idx = (len(sorted_vals) - 1) * q
    lo = int(math.floor(idx))
    hi = min(len(sorted_vals) - 1, lo + 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (idx - lo)


def load_run(run_dir: Path) -> dict[str, Any]:
    metrics_path = run_dir / "metrics.jsonl"
    val_path = run_dir / "validation.json"
    start_rec: dict[str, Any] = {}
    complete_rec: dict[str, Any] = {}
    train_pts: list[dict[str, Any]] = []
    val_pts: list[dict[str, Any]] = []

    if metrics_path.exists():
        for line in metrics_path.read_text(errors="replace").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            ev = rec.get("event")
            if ev == "start":
                start_rec = rec
            elif ev == "train":
                train_pts.append(rec)
            elif ev == "validation":
                val_pts.append(rec)
            elif ev == "complete":
                complete_rec = rec

    train_pts = list({p["step"]: p for p in train_pts}.values())
    val_pts = list({p["step"]: p for p in val_pts}.values())
    val_json = json.loads(val_path.read_text()) if val_path.exists() else {}

    def finite_vals(pts: list[dict[str, Any]], key: str) -> list[float]:
        return sorted(
            float(p[key]) for p in pts
            if isinstance(p.get(key), (int, float)) and math.isfinite(p[key])
        )

    grads = finite_vals(train_pts, "grad_norm")
    tps = finite_vals(train_pts, "tokens_per_second")
    s1_tps = finite_vals([p for p in train_pts if str(p.get("stage", "")).startswith("stable")], "tokens_per_second")
    dec_tps = finite_vals([p for p in train_pts if str(p.get("stage", "")).startswith("decay")], "tokens_per_second")
    allocs = finite_vals(train_pts, "peak_allocated_gib")
    resvs = finite_vals(train_pts, "peak_reserved_gib")
    skips = max((int(p.get("skipped_steps", 0) or 0) for p in train_pts), default=0)

    # Estimate active GPU hours by integrating d_tokens / tok_s (immune to pause/resume)
    fallback_tp = median(tps) if tps else 0.0
    prev_tok, active_sec = 0.0, 0.0
    for p in train_pts:
        tok = p.get("tokens")
        if not isinstance(tok, (int, float)) or tok <= prev_tok:
            continue
        spd = p.get("tokens_per_second")
        rate = float(spd) if isinstance(spd, (int, float)) and spd > 0 else fallback_tp
        if rate > 0:
            active_sec += (float(tok) - prev_tok) / rate
            prev_tok = float(tok)

    # Find validation CE closest to ~204.8M tokens (pre-cooldown end of Stage 1)
    pre_cool_pt = min(
        (p for p in val_pts if isinstance(p.get("tokens"), (int, float)) and isinstance(p.get("loss"), (int, float))),
        key=lambda p: abs(p["tokens"] - 204_800_000),
        default=None,
    )
    final_ce = val_json.get("loss")
    if final_ce is None and complete_rec and val_pts:
        final_ce = val_pts[-1].get("loss")
    final_ppl = val_json.get("perplexity") or (math.exp(final_ce) if final_ce is not None else None)

    pb = start_rec.get("parameter_breakdown", {})
    mc = start_rec.get("model_config", {})
    sched = start_rec.get("schedule", {})
    return {
        "name": run_dir.name,
        "final_val_ce": final_ce,
        "final_val_ppl": final_ppl,
        "checkpoint_sha256": val_json.get("checkpoint_sha256"),
        "training_tokens": val_json.get("training_tokens") or complete_rec.get("tokens") or sched.get("total_scheduled_tokens"),
        "total_steps": val_json.get("step") or complete_rec.get("step") or sched.get("total_steps"),
        "parameters_total": pb.get("total"),
        "parameters_deployed": pb.get("deployed", pb.get("total")),
        "parameters_auxiliary": pb.get("auxiliary", 0),
        "cap_margin": (PARAM_CAP - pb["total"]) if isinstance(pb.get("total"), int) else None,
        "model_config": {
            "d_model": mc.get("d_model"),
            "n_layers": mc.get("n_layers"),
            "n_heads": mc.get("n_heads"),
            "n_kv_heads": mc.get("n_kv_heads"),
            "d_ff": mc.get("d_ff"),
            "ple_dim": mc.get("ple_dim"),
            "mlp_type": mc.get("mlp_type", "relu2"),
            "x0_residual": mc.get("use_x0_residual"),
        },
        "schedule": {
            "stage1_tokens": sched.get("stage1_scheduled_tokens"),
            "decay_tokens": sched.get("decay_scheduled_tokens"),
            "mix_start_tokens": sched.get("mix_start_scheduled_tokens"),
        },
        "pre_cooldown_tokens": pre_cool_pt["tokens"] if pre_cool_pt else None,
        "pre_cooldown_val_ce": pre_cool_pt["loss"] if pre_cool_pt else None,
        "cooldown_drop_nats": (pre_cool_pt["loss"] - final_ce) if (pre_cool_pt and final_ce is not None) else None,
        "skipped_steps": skips,
        "grad_norm": {
            "p10": pct(grads, 0.10),
            "median": median(grads) if grads else None,
            "p90": pct(grads, 0.90),
            "max": max(grads) if grads else None,
        },
        "throughput_tok_s": {
            "overall_median": median(tps) if tps else None,
            "stage1_median": median(s1_tps) if s1_tps else None,
            "decay_median": median(dec_tps) if dec_tps else None,
        },
        "vram_gib": {
            "max_allocated": max(allocs) if allocs else None,
            "max_reserved": max(resvs) if resvs else None,
        },
        "active_gpu_hours": round(active_sec / 3600.0, 3) if active_sec > 0 else None,
        "val_curve": [
            {"step": p.get("step"), "tokens": p.get("tokens"), "loss": p.get("loss")}
            for p in val_pts
            if isinstance(p.get("tokens"), (int, float)) and isinstance(p.get("loss"), (int, float))
        ],
    }


def interp_curve(curve: list[dict[str, Any]], tok: float) -> float | None:
    pts = sorted(curve, key=lambda p: p["tokens"])
    if not pts or tok < pts[0]["tokens"] or tok > pts[-1]["tokens"]:
        return None
    for i in range(len(pts) - 1):
        a, b = pts[i], pts[i + 1]
        if a["tokens"] <= tok <= b["tokens"]:
            if b["tokens"] == a["tokens"]:
                return a["loss"]
            t = (tok - a["tokens"]) / (b["tokens"] - a["tokens"])
            return a["loss"] + t * (b["loss"] - a["loss"])
    return pts[-1]["loss"]


def main() -> None:
    v5 = load_run(V5_CONTROL_DIR)
    base = load_run(BASE_300M_DIR)
    v5_ce = v5["final_val_ce"]
    base_ce = base["final_val_ce"]

    rows: list[dict[str, Any]] = []
    for name, label, family in PILOTS:
        r = load_run(RESULTS_DIR / name)
        delta_v5 = r["final_val_ce"] - v5_ce
        delta_base = r["final_val_ce"] - base_ce
        delta_pre = (
            r["pre_cooldown_val_ce"] - v5["pre_cooldown_val_ce"]
            if (r["pre_cooldown_val_ce"] is not None and v5["pre_cooldown_val_ce"] is not None)
            else None
        )
        if delta_v5 <= PROMOTION_THRESHOLD_NATS and r["skipped_steps"] == 0:
            verdict = "PASS VS V5"
        elif delta_v5 < 0:
            verdict = "MARGINAL (BELOW THRESHOLD)"
        else:
            verdict = "WORSE THAN V5"
        r.update({
            "label": label,
            "family": family,
            "delta_vs_v5_nats": delta_v5,
            "delta_vs_v5_mnats": delta_v5 * 1000.0,
            "delta_vs_baseline_nats": delta_base,
            "delta_pre_cooldown_vs_v5_nats": delta_pre,
            "verdict": verdict,
        })
        rows.append(r)

    rows.sort(key=lambda r: r["final_val_ce"])

    summary = {
        "experiment": "Experiment 4 — Breakthrough Screening above v5_combined (300M, Track A)",
        "control_v5_combined": v5,
        "baseline_300m": base,
        "promotion_threshold_nats": PROMOTION_THRESHOLD_NATS,
        "param_cap_track_a": PARAM_CAP,
        "pilots": rows,
        "passes_vs_v5": [r["name"] for r in rows if r["verdict"] == "PASS VS V5"],
        "failed_attempts": [
            {
                "name": "pilot_300m_v7_decay45pct_failed_cfg",
                "reason": "ValueError at startup: stage1=1007, mix_start=916 -> stable_mix=91 (odd), 91*20 % 8 != 0; fixed to 1008+824 (stable_mix=92 even) and re-run cleanly.",
            }
        ],
    }

    out_json = RESULTS_DIR / "summary_stats_exp4.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Wrote {out_json}")

    # Print clean console summary table
    print("\nRank | Pilot | Final CE | dV5 (mN) | @205M dV5 (mN) | CoolDrop | GradMed | Tok/s | VRAM | Verdict")
    for idx, r in enumerate(rows, 1):
        dpre = f"{r['delta_pre_cooldown_vs_v5_nats']*1000:+.1f}" if r["delta_pre_cooldown_vs_v5_nats"] is not None else "-"
        print(
            f"{idx:2d} | {r['name']:34s} | {r['final_val_ce']:.6f} | {r['delta_vs_v5_mnats']:+6.2f} | "
            f"{dpre:>7s} | {r['cooldown_drop_nats']:.4f} | {r['grad_norm']['median']:.3f} | "
            f"{r['throughput_tok_s']['overall_median']:7.0f} | {r['vram_gib']['max_allocated']:.2f}G | {r['verdict']}"
        )

    # --- Figure 1: Screening Delta Bars + Matched-Token Delta Curves ---
    plt.rcParams.update({
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.8), gridspec_kw={"width_ratios": [1.1, 1.25]})

    labels = [r["label"] for r in rows][::-1]
    deltas = [r["delta_vs_v5_mnats"] for r in rows][::-1]
    colors = [
        "#007C99" if r["verdict"] == "PASS VS V5"
        else ("#64748B" if r["delta_vs_v5_mnats"] < 0 else "#C53030")
        for r in rows
    ][::-1]

    y = np.arange(len(labels))
    bars = ax1.barh(y, deltas, color=colors, height=0.62, alpha=0.92)
    ax1.axvline(0.0, color="#0F172A", linewidth=1.1)
    ax1.axvline(-5.0, color="#007C99", linestyle="--", linewidth=1.2, label="Threshold vs v5 (-5.0 mNats)")
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=9)
    ax1.set_xlabel("Δ Frozen Val CE vs v5_combined (mNats, lower is better)")
    ax1.set_title("A. Exp 4 Screening Outcome (300M tokens, seed=1337)")
    ax1.set_xlim(min(deltas) - 6.5, max(deltas) + 5.0)
    for bar, val in zip(bars, deltas):
        offset = -0.8 if val < 0 else 0.7
        ha = "right" if val < 0 else "left"
        ax1.text(val + offset, bar.get_y() + bar.get_height() / 2, f"{val:+.1f}", va="center", ha=ha, fontsize=8.5, fontweight="bold")
    ax1.legend(loc="lower left", fontsize=8.5, frameon=True)

    palette = ["#007C99", "#4F46E5", "#C26A1B", "#0D9488", "#BE185D", "#64748B", "#0284C7", "#9CA3AF"]
    for idx, r in enumerate(rows):
        xs, ys = [], []
        for p in r["val_curve"]:
            ref_y = interp_curve(v5["val_curve"], p["tokens"])
            if ref_y is not None:
                xs.append(p["tokens"] / 1e6)
                ys.append((p["loss"] - ref_y) * 1000.0)
        is_top = idx < 4
        short = r["name"].replace("pilot_300m_", "")
        ax2.plot(
            xs, ys,
            label=f"{short} ({r['delta_vs_v5_mnats']:+.1f})" if (is_top or idx in (6, 7, 8, 13)) else None,
            color=palette[idx % len(palette)],
            linewidth=2.3 if is_top else 1.0,
            alpha=0.98 if is_top else 0.35,
            marker="o" if is_top else None,
            markersize=3.2,
        )
    ax2.axhline(0.0, color="#0F172A", linestyle="--", linewidth=1.1, label="v5_combined control (0.0)")
    ax2.axvline(210.0, color="#64748B", linestyle=":", linewidth=1.1)
    ax2.text(212, ax2.get_ylim()[1] * 0.82 if ax2.get_ylim()[1] > 0 else 8, "v5 decay (210M)", fontsize=8, color="#475569")
    ax2.set_xlabel("Training tokens (M)")
    ax2.set_ylabel("Val CE − v5_combined (mNats)")
    ax2.set_title("B. Trajectory Δ vs v5_combined over 300M Tokens")
    ax2.legend(loc="lower right", fontsize=7.8, ncol=2, frameon=True)

    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(RESULTS_DIR / f"exp4_screening_summary.{ext}", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # --- Figure 2: Speed-Quality Pareto + Stage 1 vs Cooldown Decomposition ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.2))

    xs_p = [r["throughput_tok_s"]["overall_median"] / 1000.0 for r in rows]
    ys_p = [r["final_val_ce"] for r in rows]
    cs_p = ["#007C99" if r["verdict"] == "PASS VS V5" else ("#64748B" if r["delta_vs_v5_mnats"] < 0 else "#C53030") for r in rows]
    ax1.scatter(xs_p, ys_p, c=cs_p, s=75, zorder=4, edgecolors="#FFFFFF", linewidths=1.2)
    ax1.axhline(v5_ce, color="#0F172A", linestyle="--", linewidth=1.1, label=f"v5_combined CE ({v5_ce:.4f})")

    # Pareto frontier (higher tok/s, lower CE)
    order = sorted(range(len(rows)), key=lambda i: (-xs_p[i], ys_p[i]))
    best_ce = float("inf")
    front = []
    for i in order:
        if ys_p[i] < best_ce:
            best_ce = ys_p[i]
            front.append((xs_p[i], ys_p[i]))
    front.sort()
    if len(front) >= 2:
        ax1.plot([p[0] for p in front], [p[1] for p in front], linestyle="--", color="#007C99", linewidth=1.5, label="Pareto frontier")

    for r, x0, y0 in zip(rows, xs_p, ys_p):
        short = r["label"].split(":")[0]
        offsets = {"C1": (0, -13), "C2": (12, 8), "C3": (-16, 5), "B1": (8, -14),
                   "D3C": (-11, 9), "D4B": (13, 5), "D4A": (-4, -17)}
        ax1.annotate(short, (x0, y0), xytext=offsets.get(short, (0, 7)),
                     textcoords="offset points", ha="center", fontsize=8)
    ax1.margins(y=0.11)
    ax1.set_xlabel("Median Throughput on RTX 2070 (k tok/s)")
    ax1.set_ylabel("Final Frozen Val CE (nats, lower is better)")
    ax1.set_title("A. Speed vs Quality Pareto Frontier (RTX 2070 FP16)")
    ax1.legend(loc="lower right", fontsize=8.5, frameon=True)

    # Panel B: Pre-cooldown delta (@205M) vs Additional Cooldown gain (@300M - @205M)
    top_rows = rows[:5]
    names_b = [r["name"].replace("pilot_300m_", "") for r in top_rows]
    pre_d = [r["delta_pre_cooldown_vs_v5_nats"] * 1000.0 for r in top_rows]
    cool_d = [(r["delta_vs_v5_nats"] - r["delta_pre_cooldown_vs_v5_nats"]) * 1000.0 for r in top_rows]
    xb = np.arange(len(names_b))
    w = 0.36
    ax2.bar(xb - w / 2, pre_d, width=w, color="#4F46E5", label="Δ at 204.8M")
    ax2.bar(xb + w / 2, cool_d, width=w, color="#007C99", label="Δ change from 204.8M to final")
    ax2.axhline(0.0, color="#0F172A", linewidth=1.0)
    ax2.set_xticks(xb)
    ax2.set_xticklabels(names_b, rotation=16, ha="right", fontsize=8.5)
    ax2.set_ylabel("Δ vs v5_combined (mNats, negative = better)")
    ax2.set_title("B. Gain Decomposition: 204.8M vs Final (Top 5)")
    ax2.legend(loc="lower right", fontsize=8.5, frameon=True)

    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(RESULTS_DIR / f"exp4_pareto_and_decomposition.{ext}", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("Generated figures in esperimento_4/results/")


if __name__ == "__main__":
    main()
