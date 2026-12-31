"""Aggregate result files into a markdown table (mean over the seeds of each run).

Examples:
    python scripts/collect_results.py --results results/main_results --std        # ACC / dEO / dSP, mean±std
    python scripts/collect_results.py --results results/ten_shot --shots 10
    python scripts/collect_results.py --results results/runtime --metrics time_s gpu_mem_gb --raw
    python scripts/collect_results.py --results results/main_results --method adprompt --pretrains gae

Besides the entries of the result files, two derived metrics are available:
``val_score`` = validation ACC + AUC - (dSP + dEO), the model-selection criterion, and
``fairness_gap`` = (dSP + dEO) / 2 on the test set.
"""

import argparse
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from adprompt.utils import load_json  # noqa: E402

DATASETS = ["credit", "german", "pokec_n", "pokec_z"]
PRETRAINS = ["infomax", "graphcl", "gae", "bgrl"]
HEADERS = {"test_acc": "ACC", "test_auc": "AUC", "test_deo": "ΔEO", "test_dsp": "ΔSP",
           "probe_auc": "Probe AUC", "probe_bal_acc": "Probe bal. acc", "leak_auc": "Leakage AUC",
           "time_s": "Time (s)",
           "gpu_mem_gb": "GPU (GB)", "num_trainable": "Params", "val_score": "Val. score",
           "fairness_gap": "(ΔSP+ΔEO)/2", "gate_sensitive": "Sensitive",
           "gate_nonsensitive": "Non-sensitive (avg.)"}
DERIVED = {
    "val_score": lambda r: r["val_acc"] + r["val_auc"] - r["val_dsp"] - r["val_deo"],
    "fairness_gap": lambda r: (r["test_dsp"] + r["test_deo"]) / 2,
}


def natural(text: str):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", text)]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, nargs="+", required=True, help="directories with result files")
    p.add_argument("--shots", type=int, default=50)
    p.add_argument("--task", default="binary")
    p.add_argument("--backbone", default="gcn")
    p.add_argument("--method", default="", help="only methods whose name starts with this prefix")
    p.add_argument("--datasets", nargs="+", default=DATASETS)
    p.add_argument("--pretrains", nargs="+", default=PRETRAINS)
    p.add_argument("--metrics", nargs="+", default=["test_acc", "test_deo", "test_dsp"])
    p.add_argument("--std", action="store_true", help="report mean±std instead of the mean")
    p.add_argument("--raw", action="store_true", help="do not scale values by 100 (time, memory, counts)")
    args = p.parse_args()

    table = {}  # (pretrain, method) -> dataset -> runs
    for path in sorted(f for d in args.results for f in d.glob("*.json")):
        res = load_json(path)
        cfg = res["config"]
        if (cfg["shots"], cfg["task"], cfg["backbone"]) != (args.shots, args.task, args.backbone):
            continue
        if cfg["dataset"] not in args.datasets or cfg["pretrain"] not in args.pretrains:
            continue
        # name = dataset_task_backbone_pretrain_<method>_<k>shot
        prefix = "_".join([cfg["dataset"], cfg["task"], cfg["backbone"], cfg["pretrain"]]) + "_"
        method = res["name"][len(prefix):].replace(f"_{cfg['shots']}shot", "")
        if method.startswith(args.method):
            table.setdefault((cfg["pretrain"], method), {})[cfg["dataset"]] = res["runs"]
    if not table:
        sys.exit(f"no matching result files in {', '.join(map(str, args.results))}")

    scale = 1.0 if args.raw else 100.0

    def cell(runs, key):
        if runs is None:
            return "-"
        values = [DERIVED[key](r) if key in DERIVED else r.get(key) for r in runs]
        if any(v is None for v in values):
            return "-"
        mean, std = scale * np.mean(values), scale * np.std(values)
        return f"{mean:.2f}±{std:.2f}" if args.std else f"{mean:.2f}"

    datasets = [d for d in args.datasets if any(d in row for row in table.values())]
    header = ["Pre-train", "Method"] + [f"{d} {HEADERS.get(m, m)}" for d in datasets for m in args.metrics]
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for (pretrain, method), row in sorted(table.items(), key=lambda kv: (args.pretrains.index(kv[0][0]), natural(kv[0][1]))):
        cells = [cell(row.get(d), m) for d in datasets for m in args.metrics]
        print("| " + " | ".join([pretrain, method] + cells) + " |")


if __name__ == "__main__":
    main()
