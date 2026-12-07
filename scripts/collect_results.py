"""Aggregate the result files written by ``main.py`` into a markdown table.

Examples:
    python scripts/collect_results.py                           # ACC / dEO / dSP, 50-shot
    python scripts/collect_results.py --shots 10
    python scripts/collect_results.py --std                     # mean±std over seeds
    python scripts/collect_results.py --task multiclass
    python scripts/collect_results.py --metrics time_s gpu_mem_gb num_trainable --raw   # efficiency
    python scripts/collect_results.py --metrics probe_auc probe_bal_acc                 # probing
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from adprompt.utils import RESULT_ROOT, load_json  # noqa: E402

DATASETS = ["credit", "german", "pokec_n", "pokec_z"]
HEADERS = {"test_acc": "ACC", "test_auc": "AUC", "test_deo": "ΔEO", "test_dsp": "ΔSP",
           "probe_auc": "Probe AUC", "probe_bal_acc": "Probe bal. acc", "time_s": "Time (s)",
           "gpu_mem_gb": "GPU (GB)", "num_trainable": "Params"}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, default=RESULT_ROOT)
    p.add_argument("--shots", type=int, default=50)
    p.add_argument("--task", default="binary")
    p.add_argument("--backbone", default="gcn")
    p.add_argument("--metrics", nargs="+", default=["test_acc", "test_deo", "test_dsp"])
    p.add_argument("--std", action="store_true", help="report mean±std instead of the mean")
    p.add_argument("--raw", action="store_true", help="do not scale values by 100 (time, memory, counts)")
    args = p.parse_args()

    table = {}  # (pretrain, method) -> dataset -> summary
    for path in sorted(args.results.glob("*.json")):
        res = load_json(path)
        cfg = res["config"]
        if (cfg["shots"], cfg["task"], cfg["backbone"]) != (args.shots, args.task, args.backbone):
            continue
        # name = dataset_task_backbone_pretrain_<method...>_<k>shot[_tag]
        prefix = "_".join([cfg["dataset"], cfg["task"], cfg["backbone"], cfg["pretrain"]]) + "_"
        method = res["name"][len(prefix):].replace(f"_{cfg['shots']}shot", "")
        table.setdefault((cfg["pretrain"], method), {})[cfg["dataset"]] = res["summary"]
    if not table:
        sys.exit(f"no matching result files in {args.results}")

    scale = 1.0 if args.raw else 100.0

    def cell(summary, key):
        if summary is None or key not in summary:
            return "-"
        mean, std = scale * summary[key]["mean"], scale * summary[key]["std"]
        return f"{mean:.2f}±{std:.2f}" if args.std else f"{mean:.2f}"

    datasets = [d for d in DATASETS if any(d in row for row in table.values())]
    header = ["Pre-train", "Variant"] + [f"{d} {HEADERS.get(m, m)}" for d in datasets for m in args.metrics]
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for (pretrain, method), row in sorted(table.items()):
        cells = [cell(row.get(d), m) for d in datasets for m in args.metrics]
        print("| " + " | ".join([pretrain, method] + cells) + " |")


if __name__ == "__main__":
    main()
