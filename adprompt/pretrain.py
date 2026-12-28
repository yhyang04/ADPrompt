"""Self-supervised pre-training strategies (appendix "Pre-training Strategies").

Four pretext tasks are provided: ``infomax`` (DGI), ``graphcl``, ``gae`` and
``bgrl``.  Pre-training uses the attributes and structure of all nodes but no
task labels and no sensitive-attribute supervision.  The checkpoint with the
lowest self-supervised loss is kept.
"""

import copy
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import negative_sampling

from adprompt.encoders import Encoder, Graph

CHECKPOINT_ROOT = Path(__file__).resolve().parent.parent / "checkpoints"


def _augment(x: torch.Tensor, graph: Graph, feat_mask: float, edge_drop: float) -> Dict[str, Any]:
    """Random view: feature masking + (undirected) edge dropping."""
    keep_feat = (torch.rand_like(x) >= feat_mask).float()
    src, dst = graph.src, graph.dst
    forward = src < dst                                   # one entry per undirected edge
    keep = forward & (torch.rand(src.size(0), device=x.device) >= edge_drop)
    kept = torch.stack([src[keep], dst[keep]])
    edge_index = torch.cat([kept, kept.flip(0)], dim=1)
    return {"feat": keep_feat, "graph": Graph(edge_index, graph.num_nodes)}


class Pretext(nn.Module):
    """A pretext task: ``plan`` draws the randomness (views, negative samples),
    ``loss`` is deterministic given it."""

    def __init__(self, encoder: Encoder):
        super().__init__()
        self.encoder = encoder

    def plan(self, x: torch.Tensor, graph: Graph) -> Dict[str, Any]:
        raise NotImplementedError

    def loss(self, x: torch.Tensor, graph: Graph, plan: Dict[str, Any]) -> torch.Tensor:
        raise NotImplementedError

    def after_step(self) -> None:
        """Called after every optimizer step (e.g. momentum updates)."""


class InfoMax(Pretext):
    """Deep Graph Infomax (Velickovic et al., 2019)."""

    def __init__(self, encoder: Encoder):
        super().__init__(encoder)
        # Bilinear discriminator D(h, s) = h^T W s.
        self.weight = nn.Parameter(torch.empty(encoder.out_dim, encoder.out_dim))
        nn.init.xavier_uniform_(self.weight)

    def plan(self, x, graph):
        return {"perm": torch.randperm(x.size(0), device=x.device)}

    def loss(self, x, graph, plan):
        pos = self.encoder(x, graph)
        neg = self.encoder(x[plan["perm"]], graph)        # row-shuffled features
        summary = torch.sigmoid(pos.mean(dim=0))          # graph-level readout
        logits = torch.cat([pos, neg]) @ (self.weight @ summary)
        target = torch.cat([torch.ones(pos.size(0)), torch.zeros(neg.size(0))]).to(x.device)
        return F.binary_cross_entropy_with_logits(logits, target)


class GraphCL(Pretext):
    """Node-level graph contrastive learning with augmentations (You et al., 2020)."""

    def __init__(self, encoder: Encoder, feat_mask=0.2, edge_drop=0.2, tau=0.5, batch_size=4096):
        super().__init__(encoder)
        d = encoder.out_dim
        self.projector = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, d))
        self.feat_mask, self.edge_drop, self.tau, self.batch_size = feat_mask, edge_drop, tau, batch_size

    def plan(self, x, graph):
        views = [_augment(x, graph, self.feat_mask, self.edge_drop) for _ in range(2)]
        # NT-Xent is evaluated on a random node batch to stay O(B^2) on large graphs.
        batch = torch.randperm(x.size(0), device=x.device)[: self.batch_size]
        return {"views": views, "batch": batch}

    def loss(self, x, graph, plan):
        z1, z2 = (
            F.normalize(self.projector(self.encoder(x * v["feat"], v["graph"])[plan["batch"]]), dim=-1)
            for v in plan["views"]
        )
        logits = z1 @ z2.t() / self.tau
        target = torch.arange(z1.size(0), device=x.device)
        return 0.5 * (F.cross_entropy(logits, target) + F.cross_entropy(logits.t(), target))


class GAE(Pretext):
    """Graph auto-encoder with an inner-product decoder (Kipf & Welling, 2016)."""

    def plan(self, x, graph):
        pos = torch.stack([graph.src, graph.dst])
        neg = negative_sampling(pos, num_nodes=graph.num_nodes, num_neg_samples=pos.size(1))
        return {"neg": neg}

    def loss(self, x, graph, plan):
        z = self.encoder(x, graph)
        pos = (z[graph.src] * z[graph.dst]).sum(-1)
        neg = (z[plan["neg"][0]] * z[plan["neg"][1]]).sum(-1)
        return F.binary_cross_entropy_with_logits(pos, torch.ones_like(pos)) + \
            F.binary_cross_entropy_with_logits(neg, torch.zeros_like(neg))


class BGRL(Pretext):
    """Bootstrapped graph latents (Thakoor et al., 2021)."""

    def __init__(self, encoder: Encoder, feat_mask=0.2, edge_drop=0.2, momentum=0.99):
        super().__init__(encoder)
        d = encoder.out_dim
        self.target = copy.deepcopy(encoder).requires_grad_(False)
        self.predictor = nn.Sequential(nn.Linear(d, d), nn.PReLU(), nn.Linear(d, d))
        self.feat_mask, self.edge_drop, self.momentum = feat_mask, edge_drop, momentum

    def plan(self, x, graph):
        return {"views": [_augment(x, graph, self.feat_mask, self.edge_drop) for _ in range(2)]}

    def loss(self, x, graph, plan):
        v1, v2 = plan["views"]
        online = [self.predictor(self.encoder(x * v["feat"], v["graph"])) for v in (v1, v2)]
        with torch.no_grad():
            target = [self.target(x * v["feat"], v["graph"]) for v in (v2, v1)]
        return sum(2 - 2 * F.cosine_similarity(q, t, dim=-1).mean() for q, t in zip(online, target)) / 2

    @torch.no_grad()
    def after_step(self):
        for online, target in zip(self.encoder.parameters(), self.target.parameters()):
            target.mul_(self.momentum).add_(online.detach(), alpha=1 - self.momentum)


PRETEXTS = {"infomax": InfoMax, "graphcl": GraphCL, "gae": GAE, "bgrl": BGRL}


def pretrain(
    data,
    graph: Graph,
    method: str = "infomax",
    backbone: str = "gcn",
    hidden_dim: int = 128,
    num_layers: int = 2,
    epochs: int = 100,
    lr: float = 1e-3,
    weight_decay: float = 1e-5,
    verbose: bool = False,
) -> Encoder:
    """Pre-train an encoder on ``data`` and return it (best self-supervised loss)."""
    if method not in PRETEXTS:
        raise KeyError(f"unknown pre-training strategy '{method}', choose from {sorted(PRETEXTS)}")
    encoder = Encoder(data.num_features, hidden_dim, num_layers, backbone)
    task = PRETEXTS[method](encoder).to(data.x.device)
    optimizer = torch.optim.Adam((p for p in task.parameters() if p.requires_grad), lr=lr, weight_decay=weight_decay)

    best_loss, best_state = float("inf"), None
    for epoch in range(1, epochs + 1):
        task.train()
        loss = task.loss(data.x, graph, task.plan(data.x, graph))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        task.after_step()

        if loss.item() < best_loss:
            best_loss, best_state = loss.item(), copy.deepcopy(encoder.state_dict())
        if verbose and (epoch % 10 == 0 or epoch == 1):
            print(f"  [pretrain:{method}] epoch {epoch:3d}  loss {loss.item():.4f}")

    encoder.load_state_dict(best_state)
    return encoder


def checkpoint_path(dataset: str, task: str, method: str, backbone: str, seed: int,
                    root: Optional[Path] = None) -> Path:
    root = Path(root) if root is not None else CHECKPOINT_ROOT
    return root / f"{dataset}_{task}_{backbone}_{method}_seed{seed}.pt"


def load_or_pretrain(data, graph: Graph, path: Path, **kwargs) -> Encoder:
    """Load the encoder stored at ``path``; pre-train and save it if it is missing."""
    if path.exists():
        ckpt = torch.load(path, map_location=data.x.device)
        encoder = Encoder(data.num_features, ckpt["hidden_dim"], ckpt["num_layers"], ckpt["backbone"])
        encoder.load_state_dict(ckpt["state_dict"])
        return encoder.to(data.x.device)
    encoder = pretrain(data, graph, **kwargs)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": encoder.state_dict(),
            "backbone": encoder.backbone,
            "hidden_dim": encoder.out_dim,
            "num_layers": len(encoder.layers),
        },
        path,
    )
    return encoder
