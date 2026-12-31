"""Compared methods, implemented on the same frozen-encoder pipeline as ADPrompt.

The prompting methods subclass :class:`PromptModel`, so that they adapt exactly the
same frozen pre-trained encoder as ADPrompt, are tuned on the same k-shot nodes with
the same optimizer, and are selected and evaluated with the same protocol
(``adprompt.trainer.fit``).

* ``gpf`` / ``gpf_plus``  -- Fang et al., NeurIPS 2023
* ``graphprompt``         -- Liu et al., WWW 2023; Yu et al., TKDE 2024
* ``selfpro``             -- Gong et al., ECML-PKDD 2024
* ``fprompt``             -- Li et al., WWW 2025 (fairness-aware)
* ``cls_only`` / ``adv_learning`` -- non-prompting linear-probe baselines

These are re-implementations from the method descriptions, not the authors' code.
"""

from typing import Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression

from adprompt.encoders import Encoder, Graph, freeze
from adprompt.trainer import evaluate, leakage, sensitive_probe


class PromptModel(nn.Module):
    """A frozen pre-trained encoder plus trainable prompt parameters.

    ``forward`` returns ``(logits, h)`` like :class:`adprompt.model.ADPrompt`,
    so that ``adprompt.trainer.fit`` can be used unchanged.
    """

    def __init__(self, encoder: Encoder, num_classes: int):
        super().__init__()
        self.encoder = freeze(encoder)
        self.num_classes = num_classes
        self.out_channels = 1 if num_classes == 2 else num_classes

    def train(self, mode: bool = True):
        super().train(mode)
        self.encoder.eval()
        return self

    def setup(self, data, graph: Graph, split) -> None:
        """Called once before training by methods that need the data (e.g. prototypes)."""

    def trainable_parameters(self):
        return (p for p in self.parameters() if p.requires_grad)

    def _squeeze(self, logits: torch.Tensor) -> torch.Tensor:
        return logits.squeeze(-1) if self.out_channels == 1 else logits


def _prototype_logits(z: torch.Tensor, support: torch.Tensor, y_support: torch.Tensor,
                      num_classes: int, tau: float) -> torch.Tensor:
    """Cosine similarity of every node to the class prototypes of the support set."""
    onehot = F.one_hot(y_support, num_classes).float()
    prototypes = (onehot.t() @ z[support]) / onehot.sum(0).clamp(min=1).unsqueeze(-1)
    logits = F.normalize(z, dim=-1) @ F.normalize(prototypes, dim=-1).t() / tau
    # Binary tasks use a single logit so that sigmoid(logit) = softmax prob. of class 1.
    return logits[:, 1] - logits[:, 0] if num_classes == 2 else logits


class _SupportMixin:
    """Stores the k-shot support set used to build class prototypes."""

    def setup(self, data, graph, split):
        self.register_buffer("support", split["shots"].clone(), persistent=False)
        self.register_buffer("y_support", data.y[split["shots"]].clone(), persistent=False)


class GPF(PromptModel):
    """GPF: one learnable vector added to the features of every node."""

    def __init__(self, encoder: Encoder, num_classes: int = 2):
        super().__init__(encoder, num_classes)
        self.prompt = nn.Parameter(torch.empty(1, encoder.input_dims[0]))
        nn.init.xavier_uniform_(self.prompt)
        self.head = nn.Linear(encoder.out_dim, self.out_channels)

    def prompted(self, x):
        return x + self.prompt

    def forward(self, x, graph):
        h = self.encoder(self.prompted(x), graph)
        return self._squeeze(self.head(h)), h


class GPFPlus(GPF):
    """GPF-plus: node-specific prompts as attentive combinations of ``num_basis`` vectors."""

    def __init__(self, encoder: Encoder, num_classes: int = 2, num_basis: int = 5):
        super().__init__(encoder, num_classes)
        in_dim = encoder.input_dims[0]
        self.prompt = nn.Parameter(torch.empty(num_basis, in_dim))
        nn.init.xavier_uniform_(self.prompt)
        self.attention = nn.Linear(in_dim, num_basis)

    def prompted(self, x):
        return x + torch.softmax(self.attention(x), dim=-1) @ self.prompt


class GraphPrompt(_SupportMixin, PromptModel):
    """GraphPrompt: a learnable prompt vector re-weights the subgraph readout.

    A node is represented by the readout of its 1-hop subgraph; the prompt is
    multiplied element-wise into the readout and nodes are classified by their
    similarity to the class prototypes of the k-shot set.
    """

    def __init__(self, encoder: Encoder, num_classes: int = 2, tau: float = 0.2):
        super().__init__(encoder, num_classes)
        self.prompt = nn.Parameter(torch.ones(1, encoder.out_dim))
        self.tau = tau

    def forward(self, x, graph):
        h = self.encoder(x, graph)
        readout = graph.aggregate(h[graph.src], graph.mean_weight) + h
        z = readout * self.prompt
        return _prototype_logits(z, self.support, self.y_support, self.num_classes, self.tau), z


class SelfPro(_SupportMixin, PromptModel):
    """Self-Pro: a self-adapter on the frozen embeddings, tuned with the pretext template.

    The adapter is trained so that adapted nodes match the adapted prototype
    of their class.  The official implementation reuses the projector of its
    own (GraphACL) pre-training as the adapter; with the generic pre-training
    strategies used here no such projector exists, so the adapter is
    initialized to the identity.
    """

    def __init__(self, encoder: Encoder, num_classes: int = 2, tau: float = 0.8):
        super().__init__(encoder, num_classes)
        self.adapter = nn.Linear(encoder.out_dim, encoder.out_dim)
        nn.init.eye_(self.adapter.weight)
        nn.init.zeros_(self.adapter.bias)
        self.tau = tau

    def forward(self, x, graph):
        z = self.adapter(self.encoder(x, graph))
        return _prototype_logits(z, self.support, self.y_support, self.num_classes, self.tau), z


class FPrompt(PromptModel):
    """FPrompt: hybrid (fixed + learnable) prompts with edge modification.

    * fixed prompt: the prototypes of the two sensitive groups are added to
      every node, weighted by the node's similarity to each prototype, so that
      each node carries information of both groups;
    * learnable prompt: a shared vector added to the node features;
    * edge modification: ``edge_ratio * |E|`` random inter-group edges are
      added to increase sensitive heterophily.

    It is trained with the same adversarial objective as ADPrompt
    (``lam > 0`` in the trainer).
    """

    def __init__(self, encoder: Encoder, num_classes: int = 2, edge_ratio: float = 0.1):
        super().__init__(encoder, num_classes)
        self.prompt = nn.Parameter(torch.empty(1, encoder.input_dims[0]))
        nn.init.xavier_uniform_(self.prompt)
        self.head = nn.Linear(encoder.out_dim, self.out_channels)
        self.edge_ratio = edge_ratio
        self.fair_graph = None

    def setup(self, data, graph, split):
        x, s = data.x, data.s
        protos = torch.stack([x[s == 0].mean(0), x[s == 1].mean(0)])            # [2, Dx]
        coeff = torch.softmax(F.normalize(x, dim=-1) @ F.normalize(protos, dim=-1).t(), dim=-1)
        self.register_buffer("fixed", coeff @ protos, persistent=False)

        num_new = int(self.edge_ratio * graph.src.size(0) / 2)
        idx0, idx1 = (torch.nonzero(s == k).view(-1) for k in (0, 1))
        a = idx0[torch.randint(len(idx0), (num_new,)).to(x.device)]
        b = idx1[torch.randint(len(idx1), (num_new,)).to(x.device)]
        edge_index = torch.cat([torch.stack([graph.src, graph.dst]), torch.stack([a, b]), torch.stack([b, a])], 1)
        edge_index = torch.unique(edge_index, dim=1)
        self.fair_graph = Graph(edge_index, graph.num_nodes)

    def forward(self, x, graph):
        h = self.encoder(x + self.fixed + self.prompt, self.fair_graph)
        return self._squeeze(self.head(h)), h


PROMPT_BASELINES = {
    "gpf": GPF,
    "gpf_plus": GPFPlus,
    "graphprompt": GraphPrompt,
    "selfpro": SelfPro,
    "fprompt": FPrompt,
}
# Baselines that receive the sensitive attributes during adaptation.
FAIRNESS_AWARE = {"fprompt"}


@torch.no_grad()
def linear_probe(encoder: Encoder, data, graph: Graph, split) -> Dict[str, float]:
    """"Cls. only" / "Adv. learning": logistic regression on frozen embeddings.

    The classifier is fitted on the same k-shot nodes as the prompting methods
    (equal label budget).  No prompt and no sensitive attribute are used.
    Passing an FGSM-pre-trained encoder gives the "Adv. learning" baseline.
    """
    h = encoder.eval()(data.x, graph)
    feats = h.cpu().numpy()
    y = data.y.cpu().numpy()
    train = split["train"].cpu().numpy()
    mean, std = feats[train].mean(0), feats[train].std(0) + 1e-8
    feats = (feats - mean) / std
    fit_idx = split["shots"].cpu().numpy()
    clf = LogisticRegression(max_iter=2000).fit(feats[fit_idx], y[fit_idx])
    prob = np.zeros((feats.shape[0], data.num_classes))
    prob[:, clf.classes_] = clf.predict_proba(feats)      # classes absent from the split keep 0
    prob = prob[:, 1] if data.num_classes == 2 else prob

    val = evaluate(prob, data, split["val"])
    test = evaluate(prob, data, split["test"], threshold=val.get("threshold"))
    result = {f"val_{k}": v for k, v in val.items()}
    result.update({f"test_{k}": v for k, v in test.items() if k != "threshold"})
    result.update(best_epoch=0, time_s=None, gpu_mem_gb=None,
                  num_trainable=int(np.prod(clf.coef_.shape) + clf.intercept_.size),
                  **sensitive_probe(h, data, split), **leakage(prob, data, split["test"]))
    return result
