"""Rebuild the Track A campaign ledger and cost figure from archived runs."""
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from analyze_runs import REPO_ROOT, load_run

GROUPS = {
    "esperimento_1": "1   Attention & setup",
    "esperimento_1b": "1b   Learning rate",
    "esperimento_2": "2   Hubble",
    "esperimento_3": "3   N-grams & MTP",
    "esperimento_4": "4   Allocation & mHC",
    "final_3b": "3B   Final training",
}
# External to the training logs. See reports/PROPOSAL_TRACK_A.md and
# final_3b/REPORT.md, section 6. The partial pilot log ends at step 840.
GATED = "pilot_300m_v2_g1_2A_fullmlp"
EVAL_HOURS = {"track_a_3b_v5_combined": .10, "track_a_3b_v5_iso": .04,
              "track_a_3b_v8_mhc4_no_x0": .08}


def main():
    out = REPO_ROOT / "reports"
    totals = defaultdict(float)
    logged = 0.0
    with (out / "gpu_hours.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["metrics", "complete_event", "logged_hours",
                         "training_hours_used", "estimated_eval_hours", "source"])
        for group in GROUPS:
            for path in sorted((REPO_ROOT / group / "results").glob("*/metrics.jsonl")):
                run = load_run(path.parent)
                hours = run["logged_seconds"] / 3600
                logged += hours
                partial = run["name"] == GATED and not run["complete"]
                used = 3.489 if partial else hours
                totals[group] += used
                writer.writerow([path.relative_to(REPO_ROOT), bool(run["complete"]),
                                 f"{hours:.6f}", f"{used:.6f}", EVAL_HOURS.get(run["name"], 0),
                                 "proposal ledger" if partial else "metrics"])
    total = sum(totals.values())
    print(f"Logged {logged:.4f}, pilots and checks {total-totals['final_3b']:.4f}, "
          f"training {total:.4f}, including evaluation ~{total+sum(EVAL_HOURS.values()):.4f}")
    fig, ax = plt.subplots(figsize=(9, 3.65))
    fig.subplots_adjust(left=.26, right=.97, top=.79, bottom=.15)
    for i, (group, label) in enumerate(GROUPS.items()):
        h = totals[group]
        print(group, round(h, 4))
        color = "#146959" if group == "final_3b" else "#315c93"
        ax.barh(i, h, height=.59, color=color)
        ax.text(h + 2, i, f"{h:.2f}", va="center", color=color, weight="bold")
    ax.set_yticks(range(len(GROUPS)), GROUPS.values())
    ax.invert_yaxis()
    ax.set_xlim(0, max(totals.values()) * 1.17)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#e2e8ee")
    ax.tick_params(length=0, pad=7, colors="#24384c")
    ax.spines[:].set_visible(False)
    fig.text(.035, .89, "Training GPU-hours by experiment", fontsize=16, weight="bold")
    fig.text(.035, .815, f"Estimated total: {total:.2f} GPU-hours across GPU models, including failed and partial runs")
    fig.text(.035, .02, "Source: archived trainer logs and one ledger substitution. Separate final evaluations excluded.", fontsize=9)
    fig.savefig(out / "gpu_hours.png", dpi=160)


if __name__ == "__main__":
    main()
