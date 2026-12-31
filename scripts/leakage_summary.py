"""Tables and tests of the leakage of the sensitive attribute through the predictions.

ADPrompt is compared with every other method by a two-sided Wilcoxon signed-rank test on the means over
the seeds (one pair per setting); the p-values of the compared methods are Holm-corrected.  The
no-leakage level is the leakage AUC of random scores on the same test nodes.

Example:
    python scripts/leakage_summary.py --results results/pred_leakage
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from adprompt.data import load_dataset, make_split  # noqa: E402
from adprompt.utils import load_json  # noqa: E402

DATASETS = ["credit", "german", "pokec_n", "pokec_z"]
PRETRAINS = ["infomax", "graphcl", "gae", "bgrl"]
OURS = "adprompt_lam50"
ABLATIONS = ["adprompt-noAFR_lam50", "adprompt-noAMC_lam50"]
COMPARED = ["cls_only-kshot", "adv_learning-kshot", "graphprompt", "gpf", "gpf_plus", "selfpro", "fprompt"]
METRICS = [("leak_auc", "Leakage AUC"), ("leak_auc_pos", "Leakage AUC (y=1)"), ("leak_ks", "max. ΔSP"),
           ("test_acc", "ACC"), ("test_deo", "ΔEO"), ("test_dsp", "ΔSP")]


def no_leakage_level(seeds, repeats: int = 100) -> float:
    rng, values = np.random.default_rng(0), []
    for dataset in DATASETS:
        data = load_dataset(dataset)
        for seed in seeds:
            s = data.s.numpy()[make_split(data, seed)["test"].numpy()]
            n1, n0 = int((s == 1).sum()), int((s != 1).sum())
            for _ in range(repeats):                    # AUC of a random ranking from the rank sum
                ranks = rng.permutation(n0 + n1)[:n1] + 1
                auc = (ranks.sum() - n1 * (n1 + 1) / 2) / (n0 * n1)
                values.append(max(auc, 1 - auc))
    return float(np.mean(values))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, required=True, help="directory with the result files of all methods")
    args = p.parse_args()

    settings, means, seeds = [(d, t) for d in DATASETS for t in PRETRAINS], {}, None
    for method in COMPARED + ABLATIONS + [OURS]:
        rows = []
        for d, t in settings:
            runs = load_json(args.results / f"{d}_binary_gcn_{t}_{method}_50shot.json")["runs"]
            seeds = seeds or [r["seed"] for r in runs]
            if [r["seed"] for r in runs] != seeds:
                sys.exit(f"{d} / {t} / {method}: different seeds")
            rows.append([100 * np.mean([r[key] for r in runs]) for key, _ in METRICS])
        means[method] = np.array(rows)                  # [setting, metric]

    print(f"Mean over {len(settings)} settings and {len(seeds)} seeds, in %.\n")
    print("| Method | " + " | ".join(label for _, label in METRICS) + " |\n" + "|" + "---|" * (1 + len(METRICS)))
    for method, m in means.items():
        print(f"| {method} | " + " | ".join(f"{v:.2f}" for v in m.mean(0)) + " |")
    print(f"| no-leakage level | {100 * no_leakage_level(seeds):.2f} |" + " - |" * (len(METRICS) - 1))

    def compare(method):
        diff = means[OURS][:, 0] - means[method][:, 0]
        return diff.mean(), int((diff < 0).sum()), wilcoxon(diff).pvalue

    tests, holm, running = {m: compare(m) for m in COMPARED + ABLATIONS}, {}, 0.0
    for i, m in enumerate(sorted(COMPARED, key=lambda m: tests[m][2])):
        running = max(running, min(1.0, tests[m][2] * (len(COMPARED) - i)))
        holm[m] = running
    print("\n| Compared with | Leakage AUC diff | settings with lower leakage | p-value | Holm |\n|---|---|---|---|---|")
    for m, (diff, wins, pvalue) in tests.items():
        print(f"| {m} | {diff:+.2f} | {wins}/{len(settings)} | {pvalue:.5f} | {f'{holm[m]:.5f}' if m in holm else '-'} |")
    print("\ndiff = ADPrompt − method; p-value: two-sided Wilcoxon signed-rank test over the settings.\n")

    order = [OURS] + ABLATIONS + COMPARED
    print("| Dataset | Pre-train | " + " | ".join(order) + " |\n|" + "---|" * (2 + len(order)))
    for i, (d, t) in enumerate(settings):
        print(f"| {d} | {t} | " + " | ".join(f"{means[m][i, 0]:.2f}" for m in order) + " |")


if __name__ == "__main__":
    main()
