"""Audit the archived screening logs. Run python -m esperimento_4.audit."""
from pathlib import Path
import json
from statistics import median

from scripts.analyze_runs import load_run, summarize

ROOT = Path(__file__).parent / "results"
CONTROL = "pilot_300m_v8_mhc4_no_x0"


def main():
    ref = load_run(ROOT / CONTROL)
    frozen = ref["val_json"]
    print("| Run | Ultimo step | CE finale | Parametri | Ore log | Segmenti | Step ripetuti¹ | GiB alloc./ris. |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for path in sorted(ROOT.glob("pilot_300m_v*")):
        if not (path / "metrics.jsonl").exists():
            continue
        run = load_run(path)
        stats = summarize(run)
        start = run["start"]
        params = start["parameter_breakdown"]
        assert start["args"]["seed"] == 1337 and params["total"] <= 161145617
        assert params["auxiliary"] == 0 and params["total"] == params["deployed"]
        assert stats["skips"] == 0
        assert start["schedule"]["data_fingerprint"] == ref["start"]["schedule"]["data_fingerprint"]
        v = run["val_json"]
        if v:
            assert run["complete"]["step"] == v["step"] == 1832
            assert run["complete"]["tokens"] == v["training_tokens"] == 300154880
            assert v["full_vocabulary"] and v["sequences"] == 128 and v["sequence_length"] == 2048
            for key in ("validation_sha256", "tokenizer_sha256"):
                assert v[key] == frozen[key]
            assert abs(run["val"][-1]["loss"] - v["loss"]) < 1e-5
        else:
            assert not run["complete"]
        segments = repeated = last = 0
        for row in map(json.loads, (path / "metrics.jsonl").read_text().splitlines()):
            if row["event"] == "start":
                segments += 1
                repeated += max(0, last - row["step"])
            last = row.get("step", last)
        reserved = max(t["peak_reserved_gib"] for t in run["train"])
        score = f'{v["loss"]:.6f}' if v else "—"
        print(f'| [{path.name[11:]}]({path.name}/metrics.jsonl) | {v["step"] if v else stats["step"]} | {score} | {params["total"]} | {stats["wall_h"]:.3f} | {segments} | {repeated} | {stats["vram_gib"]:.2f} / {reserved:.2f} |')
    print("\n¹ Minimo osservato prima delle riprese, in aggiornamenti da 163.840 target. Le code fra due eventi possono restare invisibili.")
    print("\n| v9 | Step | N | Controllo tok/s | Variante tok/s | Δ |")
    print("|---|---|---:|---:|---:|---:|")
    for path in sorted(ROOT.glob("pilot_300m_v9*")):
        run = load_run(path)
        assert run["start"]["schedule"] == ref["start"]["schedule"]
        for end in (910, 1800):
            if run["train"][-1]["step"] < end:
                continue
            speeds = []
            for arm in (ref, run):
                rows = [r for r in arm["train"] if 100 <= r["step"] <= end and not r["step_skipped"]]
                assert [r["step"] for r in rows] == list(range(100, end+1, 10))
                speeds.append(median(r["tokens_per_second"] for r in rows))
            a, b = speeds
            print(f"| {path.name[11:]} | 100–{end} | {len(rows)} | {a:.1f} | {b:.1f} | {b/a-1:+.2%} |")


if __name__ == "__main__":
    main()
