"""Dataset loading, preprocessing and data splits.

All four benchmarks are stored as a node table (``.csv``) plus an edge list
(``.txt``).  ``load_dataset`` returns a :class:`torch_geometric.data.Data`
object with

* ``x``           standardized node attributes (the sensitive attribute is one
                  of the input features, at column ``sens_idx``),
* ``edge_index``  undirected, de-duplicated edges without self-loops,
* ``y``           task labels (``-1`` for unlabeled nodes),
* ``s``           binary sensitive attribute of every node.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data
from torch_geometric.utils import coalesce, remove_self_loops, to_undirected

DATA_ROOT = Path(__file__).resolve().parent.parent / "data"

# Age groups used for the multi-class task on Pokec: 0-18, 19-35, 36-55, >55.
POKEC_AGE_BINS = [-np.inf, 18, 35, 55, np.inf]


@dataclass
class DatasetSpec:
    """Static description of one benchmark."""

    nodes: str                       # node table, relative to the data root
    edges: str                       # edge list, relative to the data root
    sensitive: str                   # sensitive attribute column
    label: str                       # binary task label column
    multiclass_label: str            # label column of the multi-class task
    # How node ids in the edge list are interpreted: "row" means 0-based row
    # indices of the node table, "id" means values of the ``id_col`` column.
    edge_ids: str = "row"
    id_col: str = "user_id"
    drop: List[str] = field(default_factory=list)   # columns never used as features


DATASETS: Dict[str, DatasetSpec] = {
    "credit": DatasetSpec(
        nodes="credit/credit.csv",
        edges="credit/credit_edges.txt",
        sensitive="Age",
        label="NoDefaultNextMonth",
        multiclass_label="TotalOverdueCounts",
        drop=["Single"],
    ),
    "german": DatasetSpec(
        nodes="german/german.csv",
        edges="german/german_edges.txt",
        sensitive="Gender",
        label="GoodCustomer",
        multiclass_label="LoanRateAsPercentOfIncome",
        drop=["OtherLoansAtStore", "PurposeOfLoan"],
    ),
    "pokec_z": DatasetSpec(
        nodes="pokec/region_job.csv",
        edges="pokec/region_job_relationship.txt",
        sensitive="region",
        label="I_am_working_in_field",
        multiclass_label="AGE",
        edge_ids="id",
    ),
    "pokec_n": DatasetSpec(
        nodes="pokec/region_job_2.csv",
        edges="pokec/region_job_2_relationship.txt",
        sensitive="region",
        label="I_am_working_in_field",
        multiclass_label="AGE",
        edge_ids="id",
    ),
}


def _binary_labels(name: str, values: np.ndarray) -> np.ndarray:
    """Binary task label; ``-1`` marks unlabeled nodes."""
    y = values.astype(np.int64)
    if name.startswith("pokec"):
        # Working field: -1 = unknown, 0 = first field, >=1 = any other field.
        y = np.where(y > 1, 1, y)
    return y


def _multiclass_labels(name: str, values: np.ndarray) -> np.ndarray:
    """Four-class task label (dataset table of the paper)."""
    if name.startswith("pokec"):
        return pd.cut(values, bins=POKEC_AGE_BINS, labels=False).astype(np.int64)
    # Credit / German: re-index the distinct values as 0..K-1.
    _, y = np.unique(values, return_inverse=True)
    return y.astype(np.int64)


def _standardize(features: pd.DataFrame, keep_raw: List[str]) -> np.ndarray:
    """Z-score every non-binary column; binary columns are left unchanged."""
    x = features.to_numpy(dtype=np.float32, copy=True)
    for k, col in enumerate(features.columns):
        if col in keep_raw:
            continue
        values = x[:, k]
        if np.isin(values, (0.0, 1.0)).all():
            continue
        std = values.std()
        x[:, k] = (values - values.mean()) / std if std > 0 else 0.0
    return x


def _load_edges(spec: DatasetSpec, nodes: pd.DataFrame, root: Path) -> torch.Tensor:
    raw = pd.read_csv(root / spec.edges, sep=r"\s+", header=None).to_numpy()
    raw = raw[:, :2].astype(np.int64)
    if spec.edge_ids == "id":
        index = pd.Series(np.arange(len(nodes)), index=nodes[spec.id_col].to_numpy())
        keep = np.isin(raw, index.index.to_numpy()).all(axis=1)
        raw = index.loc[raw[keep].ravel()].to_numpy().reshape(-1, 2)
    elif raw.min() < 0 or raw.max() >= len(nodes):
        raise ValueError(f"edge list {spec.edges} does not index the rows of {spec.nodes}")
    edge_index = torch.from_numpy(raw.T.copy())
    edge_index, _ = remove_self_loops(edge_index)
    edge_index = to_undirected(edge_index, num_nodes=len(nodes))
    return coalesce(edge_index, num_nodes=len(nodes))


def load_dataset(name: str, task: str = "binary", root: Optional[Path] = None) -> Data:
    """Load one benchmark.

    Args:
        name: one of ``credit``, ``german``, ``pokec_z``, ``pokec_n``.
        task: ``binary`` (main experiments) or ``multiclass`` (multi-class experiment).
        root: directory holding the data files (defaults to ``./data``).
    """
    if name not in DATASETS:
        raise KeyError(f"unknown dataset '{name}', choose from {sorted(DATASETS)}")
    if task not in ("binary", "multiclass"):
        raise ValueError("task must be 'binary' or 'multiclass'")
    spec = DATASETS[name]
    root = Path(root) if root is not None else DATA_ROOT

    nodes = pd.read_csv(root / spec.nodes)
    sens = nodes[spec.sensitive]
    if sens.dtype == object:  # e.g. "Female" / "Male" in the raw German table
        sens = (sens == sens.unique()[0]).astype(int)
    nodes[spec.sensitive] = sens.astype(int)

    if task == "binary":
        label_col = spec.label
        y = _binary_labels(name, nodes[label_col].to_numpy())
    else:
        label_col = spec.multiclass_label
        y = _multiclass_labels(name, nodes[label_col].to_numpy())

    # The binary target is never an input feature; the multi-class label column is an
    # ordinary attribute in the binary task and is removed only when it is the target.
    excluded = {spec.id_col, spec.label, label_col, *spec.drop}
    feature_cols = [c for c in nodes.columns if c not in excluded]
    x = _standardize(nodes[feature_cols], keep_raw=[spec.sensitive])

    data = Data(
        x=torch.from_numpy(x),
        edge_index=_load_edges(spec, nodes, root),
        y=torch.from_numpy(y),
        s=torch.from_numpy(nodes[spec.sensitive].to_numpy(dtype=np.int64)),
    )
    data.name = name
    data.task = task
    data.feature_names = feature_cols
    data.sens_idx = feature_cols.index(spec.sensitive)
    data.num_classes = int(y.max()) + 1
    return data


def make_split(
    data: Data,
    seed: int,
    shots: int = 50,
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
) -> Dict[str, torch.Tensor]:
    """Random 60/20/20 split of the labeled nodes plus a class-balanced k-shot set.

    The k-shot set contains ``shots`` nodes in total (``shots / num_classes``
    per class) drawn from the training split.  Everything is re-drawn per seed.
    """
    rng = np.random.default_rng(seed)
    y_all = data.y.cpu()
    labeled = torch.nonzero(y_all >= 0).view(-1).numpy()
    labeled = rng.permutation(labeled)
    n_train = int(train_ratio * len(labeled))
    n_val = int(val_ratio * len(labeled))
    train, val, test = np.split(labeled, [n_train, n_train + n_val])

    y_train = y_all[train].numpy()
    per_class = max(shots // data.num_classes, 1)
    few_shot = []
    for c in range(data.num_classes):
        candidates = rng.permutation(train[y_train == c])
        few_shot.append(candidates[:per_class])
    few_shot = np.concatenate(few_shot)

    as_tensor = lambda idx: torch.from_numpy(np.sort(idx)).long()
    return {
        "train": as_tensor(train),
        "val": as_tensor(val),
        "test": as_tensor(test),
        "shots": as_tensor(few_shot),
    }


def describe(data: Data) -> str:
    """One-line summary used by the command-line tools."""
    labeled = int((data.y >= 0).sum())
    return (
        f"{data.name} [{data.task}]: {data.num_nodes} nodes ({labeled} labeled), "
        f"{data.edge_index.size(1) // 2} undirected edges, {data.num_features} features, "
        f"{data.num_classes} classes, sensitive='{data.feature_names[data.sens_idx]}'"
    )
