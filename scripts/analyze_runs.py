#!/usr/bin/env python3
"""Reusable stdlib-only analyzer for MiniPLE runs (CLI + importable helpers).

Usage:
  python3 scripts/analyze_runs.py --ref pilot_300m_v7c_ple16_dm768_l20 pilot_300m_v7d_*
  python3 scripts/analyze_runs.py --ref C1_dir runA runB --traj --matched
  python3 scripts/analyze_runs.py --ref C1_dir runA --json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]


def resolve_run_dir(spec: str | Path, root: Path = REPO_ROOT) -> Path:
    """Resolve an explicit path or bare run name under runs/, esperimento_*/results/, baselines/."""
    p = Path(spec).expanduser()
    if p.is_dir():
        return p
    for base in [root / "runs", *sorted(root.glob("esperimento_*/results")), root / "baselines"]:
        cand = base / spec
        if cand.is_dir():
            return cand
    raise FileNotFoundError(f"Run directory not found: {spec}")


def load_run(spec: str | Path, root: Path = REPO_ROOT) -> dict:
    """Load metrics.jsonl (deduplicated by latest step on resume) + validation.json."""
    run_dir = resolve_run_dir(spec, root=root)
    train_by_step: dict[int, dict] = {}
    val_by_step: dict[int, dict] = {}
    start, complete = None, None
    segment_start = None
    logged_seconds = 0.0
    segment_end = None

    mpath = run_dir / "metrics.jsonl"
    if mpath.exists():
        for line in mpath.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            ev = row.get("event")
            if ev == "train" and "step" in row:
                train_by_step[int(row["step"])] = row
            elif ev == "validation" and "step" in row:
                val_by_step[int(row["step"])] = row
            elif ev == "start":
                if segment_start is not None:
                    logged_seconds += segment_end - segment_start
                segment_start = segment_end = row.get("time_unix")
                start = row
            elif ev == "complete":
                complete = row
            if segment_start is not None and "time_unix" in row:
                segment_end = max(segment_end, row["time_unix"])

    vpath = run_dir / "validation.json"
    val_json = json.loads(vpath.read_text()) if vpath.exists() else None
    train = [train_by_step[s] for s in sorted(train_by_step)]
    val = [val_by_step[s] for s in sorted(val_by_step)]
    return {
        "name": run_dir.name,
        "dir": str(run_dir),
        "train": train,
        "val": val,
        "val_json": val_json,
        "start": start,
        "complete": complete,
        "logged_seconds": logged_seconds + (segment_end - segment_start if segment_start is not None else 0),
    }


def _med(xs: list[float]) -> float | None:
    return statistics.median(xs) if xs else None


def _p95(xs: list[float]) -> float | None:
    if not xs:
        return None
    s = sorted(xs)
    return s[min(len(s) - 1, int(0.95 * len(s)))]


def interp_val_at(run: dict, tokens: float) -> float | None:
    """Linearly interpolate validation CE at a given token count."""
    pts = [(float(r["tokens"]), float(r["loss"])) for r in run["val"] if "tokens" in r and "loss" in r]
    if not pts:
        return None
    if tokens <= pts[0][0]:
        return pts[0][1]
    if tokens >= pts[-1][0]:
        return pts[-1][1]
    for (t0, l0), (t1, l1) in zip(pts, pts[1:]):
        if t0 <= tokens <= t1:
            return l0 if t1 == t0 else l0 + (l1 - l0) * (tokens - t0) / (t1 - t0)
    return pts[-1][1]


def summarize(run: dict, ref_val: float | None = None, up_to_step: int | None = None) -> dict:
    """Compute core quality, stability, weight/update RMS, cooldown drop, and throughput stats."""
    tr = [r for r in run["train"] if up_to_step is None or r["step"] <= up_to_step]
    vj = run["val_json"]
    final_val = None
    if up_to_step is None:
        if vj and ("loss" in vj or "val_loss" in vj):
            final_val = float(vj["loss"] if "loss" in vj else vj["val_loss"])
        elif run["complete"] and run["val"]:
            final_val = float(run["val"][-1]["loss"])
    else:
        matching_v = [r for r in run["val"] if r["step"] <= up_to_step]
        final_val = float(matching_v[-1]["loss"]) if matching_v else None

    grads = [float(r["grad_norm"]) for r in tr if r.get("grad_norm") is not None]
    tps = [float(r["tokens_per_second"]) for r in tr if r.get("tokens_per_second") is not None]
    w_rms = [float(r["muon_weight_rms"]) for r in tr if r.get("muon_weight_rms") is not None]
    u_rms = [float(r["muon_update_rms"]) for r in tr if r.get("muon_update_rms") is not None]

    # Pre-cooldown val CE (last val checkpoint before decay starts) and cooldown drop
    sched = (run["start"] or {}).get("schedule") or {}
    stage1_tok = sched.get("stage1_scheduled_tokens") or sched.get("stage1_tokens") or (sched.get("total_tokens", 0) * 0.7)
    pre_vals = [float(r["loss"]) for r in run["val"] if (up_to_step is None or r["step"] <= up_to_step) and stage1_tok and r.get("tokens", 0) <= stage1_tok]
    pre_cool_ce = pre_vals[-1] if pre_vals else None
    cool_drop = (pre_cool_ce - final_val) if (pre_cool_ce is not None and final_val is not None) else None

    # Full logs include replayed segments through their last event, excluding pauses.
    t0 = run["start"]["time_unix"] if run["start"] else (tr[0]["time_unix"] if tr else None)
    t1 = run["complete"]["time_unix"] if (up_to_step is None and run["complete"]) else (tr[-1]["time_unix"] if tr else None)
    wall_h = (t1 - t0) / 3600.0 if (t0 is not None and t1 is not None and t1 >= t0) else None

    if up_to_step is None and run.get("logged_seconds"):
        wall_h = run["logged_seconds"] / 3600.0
    last_step = tr[-1]["step"] if tr else 0
    total_steps = run["start"].get("total_steps") if run["start"] else None
    return {
        "name": run["name"],
        "state": "complete" if (up_to_step is None and (run["complete"] or vj)) else "running",
        "step": last_step,
        "total_steps": total_steps,
        "tokens": tr[-1].get("tokens", 0) if tr else 0,
        "val_ce": final_val,
        "delta_mn": (final_val - ref_val) * 1000.0 if (final_val is not None and ref_val is not None) else None,
        "pre_cooldown_ce": pre_cool_ce,
        "cooldown_drop": cool_drop,
        "tok_s_med": _med(tps),
        "wall_h": wall_h,
        "grad_med": _med(grads),
        "grad_p95": _p95(grads),
        "grad_max": max(grads) if grads else None,
        "w_rms_start": w_rms[0] if w_rms else None,
        "w_rms_end": w_rms[-1] if w_rms else None,
        "u_rms_med": _med(u_rms),
        "skips": int(tr[-1].get("skipped_steps", 0)) if tr else 0,
        "vram_gib": max((float(r.get("peak_allocated_gib", 0.0)) for r in tr), default=0.0),
    }


def val_trajectory(runs: list[dict], ref: dict | None = None) -> list[dict]:
    """Aligned validation CE trajectory across runs (with mN deltas vs ref)."""
    ref_map = {r["step"]: float(r["loss"]) for r in ref["val"]} if ref else {}
    run_maps = {r["name"]: {v["step"]: float(v["loss"]) for v in r["val"]} for r in runs}
    all_steps = sorted(set(ref_map) | {s for m in run_maps.values() for s in m})
    rows = []
    for step in all_steps:
        ref_v = ref_map.get(step)
        entry = {"step": step, "ref": ref_v, "runs": {}}
        for name, m in run_maps.items():
            if step in m:
                v = m[step]
                entry["runs"][name] = {
                    "val_ce": v,
                    "delta_mn": (v - ref_v) * 1000.0 if ref_v is not None else None,
                }
        rows.append(entry)
    return rows


def matched_train_windows(runs: list[dict], ref: dict | None = None, up_to_step: int | None = None, window: int = 20) -> list[dict]:
    """Compare windowed train loss up to up_to_step (defaults to shortest run's last step)."""
    all_runs = ([ref] if ref else []) + runs
    max_step = up_to_step or min((r["train"][-1]["step"] for r in all_runs if r["train"]), default=0)
    if max_step <= 0:
        return []
    stride = max(50, (max_step // 7 // 50) * 50) if max_step >= 100 else max(10, max_step // 4)
    cps = list(range(stride, max_step, stride)) + [max_step]
    out = []
    for cp in cps:
        lo = max(1, cp - window)
        ref_vals = [float(r["loss"]) for r in ref["train"] if lo <= r["step"] <= cp] if ref else []
        ref_m = statistics.mean(ref_vals) if ref_vals else None
        row = {"lo": lo, "hi": cp, "ref": ref_m, "runs": {}}
        for run in runs:
            vals = [float(r["loss"]) for r in run["train"] if lo <= r["step"] <= cp]
            if vals:
                m = statistics.mean(vals)
                row["runs"][run["name"]] = {
                    "loss": m,
                    "delta_mn": (m - ref_m) * 1000.0 if ref_m is not None else None,
                }
        out.append(row)
    return out


def _short(name: str) -> str:
    return name.removeprefix("pilot_300m_")


def _fmt(v: float | None, spec: str, suffix: str = "") -> str:
    return f"{v:{spec}}{suffix}" if v is not None else "—"


def print_markdown(summaries: list[dict], traj: list[dict] | None, matched: list[dict] | None, matched_sums: list[dict] | None, ref_name: str | None) -> None:
    hdr = f"Δ vs {_short(ref_name)}" if ref_name else "Δ"
    print(f"| Run | Step | Val CE | {hdr} | tok/s | grad_med | w_rms_end | Skips | VRAM |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for s in summaries:
        st = f"{s['step']}/{s['total_steps']}" if s["total_steps"] else str(s["step"])
        print(
            f"| `{_short(s['name'])}` | {st} | {_fmt(s['val_ce'], '.6f')} | {_fmt(s['delta_mn'], '+.2f', ' mN')} "
            f"| {_fmt(s['tok_s_med'], ',.0f')} | {_fmt(s['grad_med'], '.4f')} | {_fmt(s['w_rms_end'], '.4f')} "
            f"| {s['skips']} | {_fmt(s['vram_gib'], '.2f', 'G')} |"
        )

    if traj:
        names = [s["name"] for s in summaries if s["name"] != ref_name]
        print("\n### Validation Trajectory (mN vs ref)")
        cols = " | ".join(f"`{_short(n)}`" for n in names)
        print(f"| Step | Ref | {cols} |")
        print("|---:|---:|" + "---:|" * len(names))
        for row in traj:
            cells = []
            for n in names:
                d = row["runs"].get(n)
                cells.append(f"{d['val_ce']:.4f} ({d['delta_mn']:+.2f})" if (d and d["delta_mn"] is not None) else (f"{d['val_ce']:.4f}" if d else "—"))
            print(f"| {row['step']} | {_fmt(row['ref'], '.6f')} | " + " | ".join(cells) + " |")

    if matched:
        names = [s["name"] for s in summaries if s["name"] != ref_name]
        print(f"\n### Matched-Step Train Loss (up to step {matched[-1]['hi']})")
        cols = " | ".join(f"`{_short(n)}`" for n in names)
        print(f"| Window | Ref | {cols} |")
        print("|---|---:|" + "---:|" * len(names))
        for row in matched:
            cells = []
            for n in names:
                d = row["runs"].get(n)
                cells.append(f"{d['loss']:.4f} ({d['delta_mn']:+.1f})" if (d and d["delta_mn"] is not None) else (f"{d['loss']:.4f}" if d else "—"))
            print(f"| `{row['lo']}–{row['hi']}` | {_fmt(row['ref'], '.4f')} | " + " | ".join(cells) + " |")

    if matched_sums:
        print(f"\n### Matched-Step Diagnostics (steps 1–{matched[-1]['hi']})")
        print("| Run | tok/s | grad_med | w_rms_end | u_rms_med |")
        print("|---|---:|---:|---:|---:|")
        for s in matched_sums:
            print(
                f"| `{_short(s['name'])}` | {_fmt(s['tok_s_med'], ',.0f')} | {_fmt(s['grad_med'], '.4f')} "
                f"| {_fmt(s['w_rms_end'], '.4f')} | {_fmt(s['u_rms_med'], '.5f')} |"
            )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Analyze and compare MiniPLE runs.")
    p.add_argument("runs", nargs="+", help="Run names or directory paths to analyze")
    p.add_argument("--ref", help="Reference run name or path for Δ mN comparisons")
    p.add_argument("--traj", action="store_true", help="Include aligned validation CE trajectory")
    p.add_argument("--matched", action="store_true", help="Include matched-step train loss & diagnostics (auto-caps at shortest run)")
    p.add_argument("--up-to", type=int, default=None, help="Explicit step cap for --matched")
    p.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON instead of Markdown")
    args = p.parse_args(argv)

    ref = load_run(args.ref) if args.ref else None
    runs = [load_run(r) for r in args.runs]
    ordered = ([ref] if ref and all(r["name"] != ref["name"] for r in runs) else []) + runs

    ref_sum = summarize(ref) if ref else None
    ref_val = ref_sum["val_ce"] if ref_sum else None
    summaries = [summarize(r, ref_val=ref_val) for r in ordered]

    traj = val_trajectory(runs, ref=ref) if args.traj else None
    matched = matched_train_windows(runs, ref=ref, up_to_step=args.up_to) if args.matched else None
    matched_sums = (
        [summarize(r, ref_val=None, up_to_step=matched[-1]["hi"]) for r in ordered]
        if matched else None
    )

    if args.as_json:
        json.dump(
            {"ref": ref["name"] if ref else None, "summaries": summaries, "trajectory": traj, "matched": matched, "matched_diagnostics": matched_sums},
            sys.stdout,
            indent=2,
        )
        print()
    else:
        print_markdown(summaries, traj, matched, matched_sums, ref["name"] if ref else None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
