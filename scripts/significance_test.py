"""Significance test of the main results over the dataset / pre-training settings.

For every setting found in ``--results`` and every metric, the mean over the seeds is computed
for each method.  ADPrompt is then compared with each of the other methods by a two-sided
Wilcoxon signed-rank test on the paired differences of these means (one pair per setting).

Example:
    python scripts/significance_test.py --results results/main_results
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from adprompt.utils import load_json  # noqa: E402

METRICS = [("test_acc", "ACC↑", +1), ("test_deo", "ΔEO↓", -1), ("test_dsp", "ΔSP↓", -1)]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, required=True, help="directory with the result files of all methods")
    p.add_argument("--ours", default="adprompt_lam50", help="method name of ADPrompt in the result files")
    args = p.parse_args()

    means = {}  # method -> (dataset, pretrain) -> metric -> mean over the seeds (in %)
    for path in sorted(args.results.glob("*.json")):
        res = load_json(path)
        cfg = res["config"]
        prefix = "_".join([cfg["dataset"], cfg["task"], cfg["backbone"], cfg["pretrain"]]) + "_"
        method = res["name"][len(prefix):].replace(f"_{cfg['shots']}shot", "")
        means.setdefault(method, {})[cfg["dataset"], cfg["pretrain"]] = {
            key: 100 * float(np.mean([r[key] for r in res["runs"]])) for key, _, _ in METRICS}
    if args.ours not in means:
        sys.exit(f"no result files of {args.ours} in {args.results}")

    ours = means[args.ours]
    print("| Compared method | " + " | ".join(f"{label} diff | wins | p-value" for _, label, _ in METRICS) + " |")
    print("|---" * (1 + 3 * len(METRICS)) + "|")
    for method in sorted(m for m in means if m != args.ours):
        settings = sorted(set(ours) & set(means[method]))
        cells = []
        for key, _, sign in METRICS:
            diff = np.array([ours[s][key] - means[method][s][key] for s in settings])
            wins = int(np.sum(sign * diff > 0))
            cells.append(f"{diff.mean():+.2f} | {wins}/{len(settings)} | {wilcoxon(diff).pvalue:.4f}")
        print(f"| {method} | " + " | ".join(cells) + " |")
    print("\ndiff = ADPrompt − compared method (in %), mean over the settings; wins = settings in which "
          "ADPrompt is better;\np-value: two-sided Wilcoxon signed-rank test over the settings.")


if __name__ == "__main__":
    main()
