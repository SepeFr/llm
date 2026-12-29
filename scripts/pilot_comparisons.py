"""Rebuild the descriptive pilot comparison table using archived final validation."""
from math import exp
from statistics import mean, median

from plot_runs import plt, PALETTE
from analyze_runs import REPO_ROOT, load_run

# Each reference is the control at that point in the screening campaign.
CONTROLS = {
    "v2": "v2_control",
    "v3": "v3_lr15x_control",
    "v4": "v3_lr15x_control",
    "v5": "v3_lr15x_control",
    "v6": "v5_combined",
    "v7": "v5_combined",
    "v7b": "v7_combined",
    "v7c": "v7b_ple16_dm768",
    "v7d": "v7c_ple16_dm768_l20",
    "v7e": "v7c_ple16_dm768_l20",
    "v8": "v7e_mhc4",
    "v9": "v8_mhc4_no_x0",
    "v10": "v8_mhc4_no_x0",
    "v11": "v8_mhc4_no_x0",
}
EXCEPTIONS = {"v3_lr15x_control": "v2_control", "v7_combined": "v7_ple32_dm768_dff3152"}


def main():
    files = sorted(REPO_ROOT.glob("esperimento_*/results/pilot_300m_v*/validation.json"))
    scores = {}
    links = {}
    hours = {}
    groups = {}
    for path in files:
        name = path.parent.name.removeprefix("pilot_300m_")
        if name.split("_")[0] not in CONTROLS:
            continue
        run = load_run(path.parent)
        v = run["val_json"]
        assert name not in scores and v["step"] == 1832 and v["training_tokens"] == 300154880
        assert v["full_vocabulary"] and v["sequences"] == 128 and v["sequence_length"] == 2048
        assert run["start"]["args"]["seed"] == 1337
        scores[name] = v["loss"]
        hours[name] = run["logged_seconds"] / 3600
        groups[name] = path.relative_to(REPO_ROOT).parts[0].split("_")[-1].upper()
        links[name] = f"[`{name}`](../{path.relative_to(REPO_ROOT)})"
    controls = {n: EXCEPTIONS.get(n, CONTROLS[n.split("_")[0]])
                for n in scores if n != "v2_control"}
    delta = {n: 1000 * (scores[n] - scores[c]) for n, c in controls.items()}
    ranked = sorted(delta, key=delta.get)
    by_exp = {g: [n for n in ranked if groups[n] == g] for g in sorted(set(groups.values()))}
    draw_plots(scores, delta, ranked, by_exp)
    print("# Pilot comparisons\n")
    print(f"Of {len(delta)} candidates, **{sum(d < -5 for d in delta.values())} improve** on their control "
          f"by more than 5 mN, **{sum(abs(d) <= 5 for d in delta.values())} fall within ±5 mN** "
          f"and **{sum(d > 5 for d in delta.values())} score worse** by more than 5 mN.\n")
    print("Each comparison uses full-vocabulary validation CE at step 1,832 "
          "(300,154,880 targets, seed 1337, 128 sequences of 2,048 tokens). "
          "ΔCE equals 1,000 × (candidate CE − control CE). Negative values favor the candidate.\n")
    print("## Validation loss by experiment\n")
    print("![Candidate CE by experiment with group medians](pilot_loss.png)\n")
    print("Each dot represents one candidate. Experiments use different controls, hardware and precision. "
          "Shared controls and a single seed limit the conclusions we can draw from group averages.\n")
    print("| Experiment | Candidates | Improved | Within ±5 | Worse | Mean ΔCE | Median ΔCE | Min to max ΔCE | GPU-hours |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for group, names in [*by_exp.items(), ("**All**", ranked)]:
        ds = [delta[n] for n in names]
        print(f"| {group} | {len(ds)} | {sum(d < -5 for d in ds)} | {sum(abs(d) <= 5 for d in ds)} "
              f"| {sum(d > 5 for d in ds)} | {mean(ds):+.2f} | {median(ds):+.2f} "
              f"| {min(ds):+.2f} to {max(ds):+.2f} | {sum(hours[n] for n in names):.2f} |")
    print("\nAll differences are in millinats (mN). [GPU-hours](gpu_hours.csv) count each candidate’s "
          "logged training time once, including restarts. The totals exclude the standalone v2 control, "
          "smoke tests, pre-fix runs and failed attempts without a final score.\n")
    print("## Change relative to each control\n")
    print("![All candidates ranked by change in validation CE](pilot_deltas.png)\n")
    best = min(ranked, key=scores.get)
    print(f"The largest reduction comes from {links[ranked[0]]} ({delta[ranked[0]]:+.2f} mN "
          f"against {links[controls[ranked[0]]]}). The lowest absolute CE is **{scores[best]:.6f}** "
          f"for {links[best]} ({delta[best]:+.2f} mN against {links[controls[best]]}).\n")
    print("## Validation results\n")
    print("The table applies the same ±5 mN band to every comparison, including pilots with a 3 mN "
          "selection threshold. Classification uses unrounded values. Perplexity equals exp(CE). "
          "Each model name links to its validation file.\n")
    print("| Exp. | Candidate | Control | CE | Control CE | PPL | ΔCE (mN) | GPU-hours | Outcome |")
    print("|---|---|---|---:|---:|---:|---:|---:|---|")
    for n in ranked:
        c = controls[n]
        print(f"| {groups[n]} | {links[n]} | {links[c]} | {scores[n]:.6f} | {scores[c]:.6f} "
              f"| {exp(scores[n]):.2f} | {delta[n]:+.2f} | {hours[n]:.2f} | {outcome(delta[n])} |")
    print("\n## Reproduction\n\nRun from the repository root.\n\n```bash\n"
          "python3 scripts/pilot_comparisons.py > reports/pilot_comparisons.md\n```")


def outcome(d):
    return "Improved" if d < -5 else "Worse" if d > 5 else "Within"


def draw_plots(scores, delta, ranked, by_exp):
    colors = {"Improved": PALETTE[0], "Within": PALETTE[5], "Worse": PALETTE[2]}
    ink = "#162b40"

    def canvas(height, title, caption, left):
        fig, ax = plt.subplots(figsize=(11, height))
        fig.subplots_adjust(left=left, right=.95, top=1-.93/height, bottom=.48/height)
        fig.text(.035, 1-.36/height, title, fontsize=17, weight="bold", color=ink)
        fig.text(.035, 1-.69/height, caption, fontsize=11, color="#475569")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7, colors=ink)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e2e8f0")
        return fig, ax

    def save(fig, name):
        fig.savefig(REPO_ROOT / "reports" / name, dpi=165, facecolor="white")
        plt.close(fig)

    fig, ax = canvas(5.5, "Validation cross-entropy by experiment",
                     "Lower is better. Each dot is a candidate. Vertical marks show the median.", .23)
    labels = {"1": "Gated attention", "1B": "Learning rate", "2": "Hubble",
              "3": "N-grams & MTP", "4": "Allocation & mHC"}
    for i, names in enumerate(by_exp.values()):
        values = sorted(scores[n] for n in names)
        # Stack nearby observations without changing the horizontal CE coordinate.
        lanes = {}
        for x in values:
            lane = next(k for k in (0, 1, -1, 2, -2, 3, -3, 4, -4)
                        if x - lanes.get(k, -1) > .0035)
            lanes[lane] = x
            ax.scatter(x, i + lane*.17, color=PALETTE[0], s=32, zorder=3)
        ax.vlines(median(values), i-.39, i+.39, color=ink, lw=2, zorder=4)
        ax.axhline(i+.5, color="#eef2f6")
    ax.set_yticks(range(len(by_exp)), [f"{g}   {labels[g]}" for g in by_exp])
    ax.set_ylim(len(by_exp)-.45, -.5)
    save(fig, "pilot_loss.png")

    fig, ax = canvas(14.9, "Change in validation CE relative to each control",
                     "Millinats per token   /   Left favors the candidate. Shading marks ±5 mN.", .33)
    ax.axvspan(-5, 5, color="#edf2f7")
    ax.axvline(0, color=ink, lw=1)
    for i, n in enumerate(ranked):
        d = delta[n]
        color = colors[outcome(d)]
        ax.barh(i, d, height=.54, color=color)
        ax.text(d + (1 if d >= 0 else -1), i, f"{d:+.2f}", va="center",
                ha="left" if d >= 0 else "right", color=ink, fontsize=9)
    ax.set_yticks(range(len(ranked)), ranked, fontsize=10)
    ax.set_xlim(-73, 33)
    ax.set_ylim(len(ranked)-.45, -.55)
    fig.subplots_adjust(top=1-1.22/fig.get_figheight())
    ax.tick_params(axis="x", top=True, labeltop=True)
    save(fig, "pilot_deltas.png")


if __name__ == "__main__":
    main()
