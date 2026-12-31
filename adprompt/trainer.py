"""Prompt optimization (Section 4.3, Algorithm 1) and evaluation protocol."""

import copy
import time
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from adprompt.encoders import Graph
from adprompt.metrics import (binary_metrics, multiclass_metrics, prediction_leakage, select_threshold,
                              selection_score)
from adprompt.model import ADPrompt


@dataclass
class TrainConfig:
    epochs: int = 300
    lr: float = 1e-3
    weight_decay: float = 1e-4
    lam: float = 50.0           # trade-off of the adversarial term; 0 disables it
    eval_every: int = 5         # validation period (epochs) for model selection


def confusion_loss(adv_logits: torch.Tensor) -> torch.Tensor:
    """Cross-entropy between the adversary's prediction and the uniform distribution.

    This is the bounded form of the prompt-side adversarial term.  Maximizing
    the adversary's loss ``L_adv`` directly is unbounded: the prompts can make
    the adversary confidently wrong by inflating the representations instead of
    removing the sensitive information.  The confusion loss attains its minimum
    ``ln 2`` exactly when the adversary outputs 0.5 for every node, i.e. when
    it cannot do better than random guessing.
    """
    return F.binary_cross_entropy_with_logits(adv_logits, torch.full_like(adv_logits, 0.5))


def supervised_loss(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Cross-entropy of Eq. (8); binary tasks use a single logit."""
    if logits.dim() == 1:
        return F.binary_cross_entropy_with_logits(logits, y.float())
    return F.cross_entropy(logits, y)


@torch.no_grad()
def predict(model: ADPrompt, data, graph: Graph):
    """Predicted probabilities (numpy) and final representations of all nodes."""
    model.eval()
    logits, h = model(data.x, graph)
    prob = torch.sigmoid(logits) if logits.dim() == 1 else torch.softmax(logits, dim=-1)
    return prob.cpu().numpy(), h


def evaluate(prob: np.ndarray, data, idx: torch.Tensor, threshold: Optional[float] = None) -> Dict[str, float]:
    """Metrics on the nodes ``idx``.

    For binary tasks, ``threshold=None`` selects the threshold on ``idx``
    itself (only ever done on the validation set).
    """
    idx = idx.cpu().numpy()
    y, s = data.y.cpu().numpy()[idx], data.s.cpu().numpy()[idx]
    if prob.ndim == 2:
        return multiclass_metrics(y, prob[idx], s)
    if threshold is None:
        threshold = select_threshold(y, prob[idx])
    metrics = binary_metrics(y, prob[idx], s, threshold)
    metrics["threshold"] = threshold
    return metrics


def leakage(prob: np.ndarray, data, idx: torch.Tensor) -> Dict[str, float]:
    """Leakage of the sensitive attribute through the predictions on the nodes ``idx`` (binary tasks only)."""
    if prob.ndim == 2:
        return {}
    idx = idx.cpu().numpy()
    return prediction_leakage(data.y.cpu().numpy()[idx], prob[idx], data.s.cpu().numpy()[idx])


def sensitive_probe(h: torch.Tensor, data, split) -> Dict[str, float]:
    """Linear probe of the sensitive attribute from frozen representations (sensitive-attribute probing).

    A logistic-regression probe is fitted on the training nodes and evaluated
    on the test nodes; 0.5 corresponds to random guessing.
    """
    h = h.detach().cpu().numpy()
    s = data.s.cpu().numpy()
    train, test = split["train"].cpu().numpy(), split["test"].cpu().numpy()
    mean, std = h[train].mean(0), h[train].std(0) + 1e-8
    probe = LogisticRegression(max_iter=2000).fit((h[train] - mean) / std, s[train])
    score = probe.predict_proba((h[test] - mean) / std)[:, 1]
    return {
        "probe_auc": float(roc_auc_score(s[test], score)),
        "probe_bal_acc": float(balanced_accuracy_score(s[test], score > 0.5)),
    }


def fit(model: ADPrompt, data, graph: Graph, split, cfg: TrainConfig) -> Dict[str, float]:
    """Tune the prompts of ``model`` and evaluate it once on the test set.

    Each epoch performs one alternating step of the adversarial game:

    1. the prompt generators and the predictor descend
       ``L_sup + lam * L_conf`` with the adversary fixed, where ``L_conf``
       (:func:`confusion_loss`) pushes the adversary's prediction of the
       sensitive attribute towards 0.5;
    2. the linear adversary ``omega`` descends its cross-entropy ``L_adv`` on
       detached representations.

    ``L_sup`` uses the task labels of the k-shot nodes only; ``L_conf`` and
    ``L_adv`` use all nodes.  The checkpoint with the best validation score
    ``ACC + AUC - (Delta_SP + Delta_EO)`` is kept; the decision threshold is
    selected on the validation set and applied unchanged to the test set.
    """
    device = data.x.device
    params = list(model.trainable_parameters())
    optimizer = torch.optim.Adam(params, lr=cfg.lr, weight_decay=cfg.weight_decay)

    use_adv = cfg.lam > 0
    adversary = opt_adv = None
    if use_adv:
        adversary = nn.Linear(model.encoder.out_dim, 1).to(device)  # adversary omega
        opt_adv = torch.optim.Adam(adversary.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    num_trainable = sum(p.numel() for p in params)
    num_trainable += sum(p.numel() for p in adversary.parameters()) if use_adv else 0

    shots, y, s = split["shots"], data.y, data.s.float()
    best = {"score": -float("inf"), "epoch": 0, "state": copy.deepcopy(model.state_dict())}
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        logits, h = model(data.x, graph)
        loss = supervised_loss(logits[shots], y[shots])
        if use_adv:
            loss = loss + cfg.lam * confusion_loss(adversary(h).squeeze(-1))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if use_adv:  # adversary step on detached representations
            adv_loss = F.binary_cross_entropy_with_logits(adversary(h.detach()).squeeze(-1), s)
            opt_adv.zero_grad()
            adv_loss.backward()
            opt_adv.step()

        is_last = epoch == cfg.epochs
        if epoch % cfg.eval_every == 0 or is_last:
            prob, _ = predict(model, data, graph)
            score = selection_score(evaluate(prob, data, split["val"]))
            if score > best["score"]:
                best = {"score": score, "epoch": epoch, "state": copy.deepcopy(model.state_dict())}

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start
    peak_mem = torch.cuda.max_memory_allocated(device) / 1024**3 if device.type == "cuda" else None

    # Final evaluation: threshold from the validation set, test set touched once.
    model.load_state_dict(best["state"])
    prob, h = predict(model, data, graph)
    val = evaluate(prob, data, split["val"])
    test = evaluate(prob, data, split["test"], threshold=val.get("threshold"))

    result = {f"val_{k}": v for k, v in val.items()}
    result.update({f"test_{k}": v for k, v in test.items() if k != "threshold"})
    result.update(
        best_epoch=best["epoch"],
        time_s=elapsed,
        gpu_mem_gb=peak_mem,
        num_trainable=num_trainable,
        **sensitive_probe(h, data, split),
        **leakage(prob, data, split["test"]),
    )
    return result
