"""Utility and group-fairness metrics (Section 3.2).

All metrics are returned as fractions in [0, 1]; the reporting scripts
multiply them by 100.
"""

from typing import Dict

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def select_threshold(y_true: np.ndarray, prob: np.ndarray) -> float:
    """Decision threshold maximizing ``TPR - FPR`` (Youden's J) on ``(y_true, prob)``.

    The returned value lies strictly between two adjacent scores, so that the
    rule ``y_hat = 1[p > tau]`` realizes exactly the selected operating point.
    It must be computed on the validation set and reused unchanged on the test
    set.
    """
    if len(np.unique(y_true)) < 2:
        return 0.5
    fpr, tpr, thresholds = roc_curve(y_true, prob)
    best = int(np.argmax(tpr - fpr))
    if not np.isfinite(thresholds[best]):       # degenerate ROC: no better than chance
        return 0.5
    lower = prob[prob < thresholds[best]]
    floor = lower.max() if lower.size else thresholds[best] - 1e-6
    return float((thresholds[best] + floor) / 2.0)


def _rate(mask: np.ndarray, pred: np.ndarray) -> float:
    return float(pred[mask].mean()) if mask.any() else float("nan")


def _gap(a: float, b: float) -> float:
    return abs(a - b) if not (np.isnan(a) or np.isnan(b)) else float("nan")


def binary_metrics(y_true: np.ndarray, prob: np.ndarray, sens: np.ndarray, threshold: float) -> Dict[str, float]:
    """ACC, AUC, Delta_SP (Eq. 2) and Delta_EO (Eq. 3) for ``y_hat = 1[p > threshold]``."""
    pred = (prob > threshold).astype(np.int64)
    s0, s1 = sens == 0, sens == 1
    pos = y_true == 1
    dsp = _gap(_rate(s1, pred), _rate(s0, pred))
    deo = _gap(_rate(s1 & pos, pred), _rate(s0 & pos, pred))
    auc = roc_auc_score(y_true, prob) if len(np.unique(y_true)) > 1 else float("nan")
    return {
        "acc": float((pred == y_true).mean()),
        "auc": float(auc),
        "dsp": float(np.nan_to_num(dsp)),
        "deo": float(np.nan_to_num(deo)),
    }


def prediction_leakage(y_true: np.ndarray, prob: np.ndarray, sens: np.ndarray) -> Dict[str, float]:
    """How well the sensitive attribute can be inferred from the predicted probability alone.

    ``leak_auc`` is ``max(A, 1 - A)``, where ``A`` is the AUC of the predicted probability of the task
    label as a score for the sensitive attribute; ``leak_ks`` is the largest Delta_SP over all decision
    thresholds.  Neither needs a classifier or a threshold.  The ``_pos`` versions use only the nodes
    with ``y = 1``.  Without any leakage ``leak_auc`` is slightly above 0.5, since the sample is finite.
    """
    result = {}
    for suffix, mask in (("", np.ones(len(sens), dtype=bool)), ("_pos", y_true == 1)):
        p, s = prob[mask], sens[mask]
        if len(np.unique(s)) < 2:
            result[f"leak_auc{suffix}"] = result[f"leak_ks{suffix}"] = float("nan")
            continue
        auc = roc_auc_score(s, p)
        fpr, tpr, _ = roc_curve(s, p, drop_intermediate=False)
        result[f"leak_auc{suffix}"] = float(max(auc, 1 - auc))
        result[f"leak_ks{suffix}"] = float(np.abs(tpr - fpr).max())
    return result


def multiclass_metrics(y_true: np.ndarray, prob: np.ndarray, sens: np.ndarray) -> Dict[str, float]:
    """Multi-class metrics: per-class disparities averaged over the K classes.

    ``Delta_SP = 1/K sum_c |P(y_hat=c | s=1) - P(y_hat=c | s=0)|`` and
    ``Delta_EO = 1/K sum_c |P(y_hat=c | y=c, s=1) - P(y_hat=c | y=c, s=0)|``.
    Classes for which one group has no member with ``y = c`` are skipped in
    the Delta_EO average.
    """
    num_classes = prob.shape[1]
    pred = prob.argmax(axis=1)
    s0, s1 = sens == 0, sens == 1
    dsp, deo = [], []
    for c in range(num_classes):
        hit = (pred == c).astype(np.float64)
        dsp.append(_gap(_rate(s1, hit), _rate(s0, hit)))
        deo.append(_gap(_rate(s1 & (y_true == c), hit), _rate(s0 & (y_true == c), hit)))
    try:
        auc = roc_auc_score(y_true, prob, multi_class="ovr", labels=np.arange(num_classes))
    except ValueError:                          # a class is absent from this split
        auc = float("nan")
    return {
        "acc": float((pred == y_true).mean()),
        "auc": float(auc),
        "dsp": float(np.nan_to_num(np.nanmean(dsp))),
        "deo": float(np.nan_to_num(np.nanmean(deo))) if not np.all(np.isnan(deo)) else 0.0,
    }


def selection_score(metrics: Dict[str, float]) -> float:
    """Validation criterion for model selection: ``ACC + AUC - (Delta_SP + Delta_EO)``."""
    auc = 0.0 if np.isnan(metrics["auc"]) else metrics["auc"]
    return metrics["acc"] + auc - (metrics["dsp"] + metrics["deo"])
