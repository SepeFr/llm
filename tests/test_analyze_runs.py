"""Unit tests for scripts/analyze_runs.py."""
from __future__ import annotations

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import analyze_runs as ar
from scripts import plot_runs as pr


def _write_fake_run(d: Path, val_final: float | None, steps: int = 100, offset: float = 0.0) -> None:
    d.mkdir(parents=True, exist_ok=True)
    rows = [{"event": "start", "time_unix": 1000.0, "total_steps": 100, "schedule": {"stage1_tokens": 70000, "total_tokens": 100000}}]
    for s in range(10, steps + 1, 10):
        rows.append({
            "event": "train", "step": s, "tokens": s * 1000, "loss": 5.0 - 0.01 * s + offset,
            "grad_norm": 0.25, "tokens_per_second": 20000.0, "muon_weight_rms": 0.05,
            "muon_update_rms": 0.18, "skipped_steps": 0, "peak_allocated_gib": 7.3,
            "time_unix": 1000.0 + s,
        })
    # Duplicate step 20 to verify resume deduplication keeps latest
    rows.append({
        "event": "train", "step": 20, "tokens": 20000, "loss": 4.8 + offset,
        "grad_norm": 0.25, "tokens_per_second": 20000.0, "muon_weight_rms": 0.05,
        "muon_update_rms": 0.18, "skipped_steps": 0, "peak_allocated_gib": 7.3,
        "time_unix": 1025.0,
    })
    rows.append({"event": "validation", "step": 50, "tokens": 50000, "loss": 4.0 + offset})
    if val_final is not None:
        rows.append({"event": "validation", "step": steps, "tokens": steps * 1000, "loss": val_final})
        rows.append({"event": "complete", "time_unix": 4600.0, "step": steps})
        (d / "validation.json").write_text(json.dumps({"loss": val_final}))
    (d / "metrics.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")


def test_load_summarize_trajectory_and_matched(tmp_path: Path, capsys):
    ref_dir = tmp_path / "runs" / "ref_run"
    cand_dir = tmp_path / "runs" / "cand_run"
    done_dir = tmp_path / "runs" / "done_run"
    _write_fake_run(ref_dir, val_final=3.350, steps=100, offset=0.0)
    _write_fake_run(cand_dir, val_final=None, steps=60, offset=-0.01)
    _write_fake_run(done_dir, val_final=3.340, steps=100, offset=-0.01)

    ref = ar.load_run("ref_run", root=tmp_path)
    cand = ar.load_run("cand_run", root=tmp_path)
    assert len(ref["train"]) == 10  # duplicate step 20 deduplicated
    assert ref["train"][1]["time_unix"] == 1025.0
    assert abs(ar.interp_val_at(ref, 75000.0) - 3.675) < 1e-6

    s_ref = ar.summarize(ref)
    s_cand = ar.summarize(cand, ref_val=s_ref["val_ce"])
    assert s_ref["state"] == "complete" and s_ref["val_ce"] == 3.350
    assert abs(s_ref["cooldown_drop"] - 0.650) < 1e-6
    assert s_cand["state"] == "running" and s_cand["step"] == 60

    traj = ar.val_trajectory([cand], ref=ref)
    assert traj[0]["step"] == 50 and abs(traj[0]["runs"]["cand_run"]["delta_mn"] - (-10.0)) < 1e-6

    matched = ar.matched_train_windows([cand], ref=ref)
    assert matched[-1]["hi"] == 60
    assert abs(matched[-1]["runs"]["cand_run"]["delta_mn"] - (-10.0)) < 1e-6

    rc = ar.main(["--ref", str(ref_dir), str(cand_dir), "--traj", "--matched", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ref"] == "ref_run" and len(payload["summaries"]) == 2

    out_dir = tmp_path / "figs"
    rc_plot = pr.main(["--ref", str(ref_dir), str(done_dir), str(cand_dir), "--out-dir", str(out_dir), "--prefix", "t", "--train"])
    assert rc_plot == 0
    for name in ("t_summary.png", "t_summary.svg", "t_pareto.png", "t_pareto.svg", "t_train.png", "t_train.svg"):
        assert (out_dir / name).stat().st_size > 0


def test_replayed_cost_and_scheduled_boundary(tmp_path):
    rows = [
        dict(event="start", time_unix=0),
        dict(event="train", step=10, time_unix=20),
        dict(event="start", time_unix=500, schedule={"stage1_scheduled_tokens": 70}),
        dict(event="train", step=10, time_unix=510),
        dict(event="validation", step=6, tokens=60, loss=4.0),
        dict(event="validation", step=8, tokens=80, loss=3.8),
        dict(event="complete", step=10, time_unix=540),
    ]
    (tmp_path / "metrics.jsonl").write_text("\n".join(map(json.dumps, rows)))
    run = ar.load_run(tmp_path)
    assert len(run["train"]) == 1
    assert ar.summarize(run)["wall_h"] == 60 / 3600
    assert ar.summarize(run)["pre_cooldown_ce"] == 4.0
    assert ar.summarize(run, up_to_step=5)["pre_cooldown_ce"] is None
