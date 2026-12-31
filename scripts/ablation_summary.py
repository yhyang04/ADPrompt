"""Ablation tables, paired tests and figure (ADPrompt, without AFR, without AMC).

The runs of a setting are pooled over the given directories, so that every variant has the same seeds.
The full model is compared with each variant by a two-sided Wilcoxon signed-rank test on the paired
per-seed differences of the fairness gap (dSP + dEO) / 2, over all settings and per pre-training strategy.

Example:
    python scripts/ablation_summary.py --results results/main_results results/ablation results/ablation_s10_29 \\
        --figure logs/ablation/ablation.pdf
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from adprompt.utils import load_json  # noqa: E402

DATASETS = ["credit", "german", "pokec_n", "pokec_z"]
PRETRAINS = ["infomax", "graphcl", "gae", "bgrl"]
VARIANTS = [("adprompt_lam50", "ADPrompt", "#AED0BC"),
            ("adprompt-noAFR_lam50", "ADPrompt without AFR", "#8FB1DC"),
            ("adprompt-noAMC_lam50", "ADPrompt without AMC", "#DDAA80")]


def load(dirs, name):
    """Array [seed, (ACC, dEO, dSP, gap)] in % and the list of seeds."""
    runs = sorted((r for d in dirs if (d / name).exists() for r in load_json(d / name)["runs"]), key=lambda r: r["seed"])
    a = 100 * np.array([[r["test_acc"], r["test_deo"], r["test_dsp"], (r["test_deo"] + r["test_dsp"]) / 2] for r in runs])
    return a, [r["seed"] for r in runs]


def plot(mean, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.weight": "bold", "axes.labelweight": "bold", "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 2.3), sharey=True)
    for c, (name, arrow, lim) in enumerate([("Accuracy", "↑", (50, 75)), ("ΔEO", "↓", (0, 8)), ("ΔSP", "↓", (0, 8))]):
        ax = axes[c]
        ax.set_facecolor("#F3F3F3")
        ax.set_axisbelow(True)
        ax.grid(axis="x", linestyle="--", color="#CFCFCF", linewidth=0.8)
        for j, (key, label, color) in enumerate(VARIANTS):
            v = mean[key][c]
            ax.barh(j, v, height=0.78, color=color, edgecolor="#1F2A36", linewidth=0.8, label=label)
            ax.text(v + (lim[1] - lim[0]) * 0.012, j, f"{v:.2f}", va="center", ha="left", fontsize=9.5,
                    fontweight="bold" if j == 0 else "normal")
        ax.set_xlim(*lim)
        ax.set_ylim(2.65, -0.65)
        ax.set_yticks([])
        ax.tick_params(axis="x", labelsize=9)
        ax.set_title(f"{name} ({arrow})", fontsize=11.5, fontweight="bold")
        ax.set_xlabel(f"{name} (%)", fontsize=10)
    axes[0].set_ylabel("Average", fontsize=11.5, labelpad=10)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles[::-1], labels[::-1], loc="upper center", ncol=3, frameon=False, fontsize=10, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    fig.savefig(out, bbox_inches="tight")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, nargs="+", required=True, help="directories with the runs of the three variants")
    p.add_argument("--figure", type=Path, help="output file of the figure (.pdf or .png)")
    args = p.parse_args()

    data, seeds = {}, None
    for d in DATASETS:
        for t in PRETRAINS:
            for key, _, _ in VARIANTS:
                data[d, t, key], found = load(args.results, f"{d}_binary_gcn_{t}_{key}_50shot.json")
                seeds = seeds or found
                if found != seeds or len(set(found)) != len(found):
                    sys.exit(f"{d} / {t} / {key}: seeds {found}, expected {seeds}")

    print(f"Mean over {len(seeds)} seeds ({min(seeds)}-{max(seeds)}), in %; gap = (ΔSP+ΔEO)/2.\n")
    print("| Dataset | Pre-train | " + " | ".join(f"{label} {m}" for _, label, _ in VARIANTS for m in ("ACC", "ΔEO", "ΔSP", "gap")) + " |")
    print("|" + "---|" * (2 + 4 * len(VARIANTS)))
    rows = [(d, t, [(d, t)]) for d in DATASETS for t in PRETRAINS]
    rows += [(d, "average", [(d, t) for t in PRETRAINS]) for d in DATASETS]
    rows += [("average", t, [(d, t) for d in DATASETS]) for t in PRETRAINS]
    rows += [("average", "average", [(d, t) for d in DATASETS for t in PRETRAINS])]
    for d, t, settings in rows:
        cells = [f"{v:.2f}" for key, _, _ in VARIANTS for v in np.mean([data[s + (key,)].mean(0) for s in settings], axis=0)]
        print(f"| {d} | {t} | " + " | ".join(cells) + " |")

    print("\n| Settings | Compared variant | gap diff | settings with a smaller gap | p-value |")
    print("|---|---|---|---|---|")
    for scope in ["all"] + PRETRAINS:
        settings = [(d, t) for d in DATASETS for t in PRETRAINS if scope in ("all", t)]
        for key, label, _ in VARIANTS[1:]:
            diff = np.array([data[s + (VARIANTS[0][0],)][:, 3] - data[s + (key,)][:, 3] for s in settings])
            print(f"| {scope} | {label} | {diff.mean():+.2f} | {(diff.mean(1) < 0).sum()}/{len(settings)} | {wilcoxon(diff.ravel()).pvalue:.4f} |")
    print("\ndiff = ADPrompt − variant; p-value: two-sided Wilcoxon signed-rank test over settings × seeds.")
    if args.figure:
        plot({key: np.mean([data[d, t, key].mean(0) for d in DATASETS for t in PRETRAINS], axis=0) for key, _, _ in VARIANTS}, args.figure)


if __name__ == "__main__":
    main()
