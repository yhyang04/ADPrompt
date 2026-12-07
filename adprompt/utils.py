"""Small helpers shared by the command-line tools."""

import json
import random
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np
import torch

RESULT_ROOT = Path(__file__).resolve().parent.parent / "results"
REPORTED = ("test_acc", "test_auc", "test_deo", "test_dsp")


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch (initialization, pre-training, sampling)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_device(name: str = "auto") -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def summarize(runs: List[Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    """Mean and (population) standard deviation of every numeric entry over the seeds."""
    keys = [k for k, v in runs[0].items() if isinstance(v, (int, float)) and k != "seed"]
    summary = {}
    for k in keys:
        values = np.array([r[k] for r in runs], dtype=float)
        summary[k] = {"mean": float(values.mean()), "std": float(values.std())}
    return summary


def format_summary(summary: Dict[str, Dict[str, float]], keys: Iterable[str] = REPORTED) -> str:
    names = {"test_acc": "ACC", "test_auc": "AUC", "test_deo": "dEO", "test_dsp": "dSP"}
    return "  ".join(
        f"{names.get(k, k)} {100 * summary[k]['mean']:.2f}±{100 * summary[k]['std']:.2f}" for k in keys
    )


def save_json(obj, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def load_json(path: Path):
    with open(path) as f:
        return json.load(f)
