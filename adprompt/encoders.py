"""GNN backbones whose message passing accepts structure prompts.

Every layer implements the prompted update of Eq. (6):

    h_i^(l) = AGG( h_i^(l-1), { h_j^(l-1) + e_ij^(l-1) : v_j in N(v_i) } )

When no structure projector is passed, a layer reduces to the plain
GCN / GraphSAGE / GAT / GIN layer, so the same classes are used for pre-training
(without prompts) and for prompt tuning (frozen weights, with prompts).
Self-loops never carry a prompt.
"""

from typing import List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import softmax as segment_softmax


class Graph:
    """Edge list with the pre-computed aggregation weights of each backbone.

    ``src[k] -> dst[k]`` is a message from neighbor ``v_j`` (source) to node
    ``v_i`` (target).  The edge list must not contain self-loops; they are
    handled explicitly by the layers.
    """

    def __init__(self, edge_index: torch.Tensor, num_nodes: int):
        self.num_nodes = num_nodes
        self.src, self.dst = edge_index[0], edge_index[1]
        deg = torch.zeros(num_nodes, device=edge_index.device)
        deg.scatter_add_(0, self.dst, torch.ones_like(self.dst, dtype=torch.float))
        # GCN: symmetric normalization of A + I.
        inv_sqrt = (deg + 1.0).pow(-0.5)
        self.gcn_weight = inv_sqrt[self.src] * inv_sqrt[self.dst]
        self.gcn_self_weight = 1.0 / (deg + 1.0)
        # GraphSAGE: mean over the neighbors.
        self.mean_weight = (1.0 / deg.clamp(min=1.0))[self.dst]

    def aggregate(self, messages: torch.Tensor, weight: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Sum the (weighted) edge messages into their target nodes."""
        if weight is not None:
            messages = messages * weight.unsqueeze(-1)
        out = messages.new_zeros(self.num_nodes, messages.size(-1))
        return out.index_add_(0, self.dst, messages)


class GCNLayer(nn.Module):
    """GCN layer: ``h_i = (sum_j a_ij (h_j + e_ij) + a_ii h_i) W + b``."""

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.lin = nn.Linear(in_dim, out_dim)

    def forward(self, h: torch.Tensor, graph: Graph, projector: Optional[nn.Module] = None) -> torch.Tensor:
        agg = graph.aggregate(h[graph.src], graph.gcn_weight)
        agg = agg + graph.gcn_self_weight.unsqueeze(-1) * h
        if projector is not None:
            agg = agg + projector.aggregate(h, graph, graph.gcn_weight)
        return self.lin(agg)


class SAGELayer(nn.Module):
    """GraphSAGE (mean) layer: ``h_i = h_i W_s + mean_j (h_j + e_ij) W_n + b``."""

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.lin_self = nn.Linear(in_dim, out_dim)
        self.lin_neigh = nn.Linear(in_dim, out_dim, bias=False)

    def forward(self, h: torch.Tensor, graph: Graph, projector: Optional[nn.Module] = None) -> torch.Tensor:
        agg = graph.aggregate(h[graph.src], graph.mean_weight)
        if projector is not None:
            agg = agg + projector.aggregate(h, graph, graph.mean_weight)
        return self.lin_self(h) + self.lin_neigh(agg)


class GATLayer(nn.Module):
    """Single-head GAT layer; attention is computed on the prompted messages."""

    def __init__(self, in_dim: int, out_dim: int, negative_slope: float = 0.2):
        super().__init__()
        self.lin = nn.Linear(in_dim, out_dim, bias=False)
        self.att_src = nn.Parameter(torch.empty(out_dim))
        self.att_dst = nn.Parameter(torch.empty(out_dim))
        self.bias = nn.Parameter(torch.zeros(out_dim))
        self.negative_slope = negative_slope
        nn.init.xavier_uniform_(self.att_src.view(1, -1))
        nn.init.xavier_uniform_(self.att_dst.view(1, -1))

    def forward(self, h: torch.Tensor, graph: Graph, projector: Optional[nn.Module] = None) -> torch.Tensor:
        z = self.lin(h)                                   # transformed node states
        msg = z[graph.src]
        if projector is not None:
            msg = msg + self.lin(projector(h, graph))     # (h_j + e_ij) W
        msg = torch.cat([msg, z], dim=0)                  # neighbor messages + self-loops
        loops = torch.arange(graph.num_nodes, device=h.device)
        dst = torch.cat([graph.dst, loops], dim=0)
        score = (msg * self.att_src).sum(-1) + (z * self.att_dst).sum(-1)[dst]
        alpha = segment_softmax(F.leaky_relu(score, self.negative_slope), dst, num_nodes=graph.num_nodes)
        out = z.new_zeros(graph.num_nodes, z.size(-1))
        out.index_add_(0, dst, alpha.unsqueeze(-1) * msg)
        return out + self.bias


class GINLayer(nn.Module):
    """GIN layer (eps = 0): ``h_i = MLP(h_i + sum_j (h_j + e_ij))`` with a two-layer MLP."""

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.lin = nn.Linear(in_dim, out_dim)
        self.lin_out = nn.Linear(out_dim, out_dim)

    def forward(self, h: torch.Tensor, graph: Graph, projector: Optional[nn.Module] = None) -> torch.Tensor:
        agg = graph.aggregate(h[graph.src])
        if projector is not None:
            agg = agg + projector.aggregate(h, graph, None)
        return self.lin_out(F.relu(self.lin(h + agg)))


LAYERS = {"gcn": GCNLayer, "sage": SAGELayer, "gin": GINLayer, "gat": GATLayer}


class Encoder(nn.Module):
    """L-layer GNN backbone (default: the 2-layer GCN with hidden size 128)."""

    def __init__(self, in_dim: int, hidden_dim: int = 128, num_layers: int = 2, backbone: str = "gcn"):
        super().__init__()
        if backbone not in LAYERS:
            raise KeyError(f"unknown backbone '{backbone}', choose from {sorted(LAYERS)}")
        self.backbone = backbone
        dims = [in_dim] + [hidden_dim] * num_layers
        self.layers = nn.ModuleList(LAYERS[backbone](dims[l], dims[l + 1]) for l in range(num_layers))

    @property
    def input_dims(self) -> List[int]:
        """Input dimension ``D_{l-1}`` of every layer ``l = 1..L``."""
        first = self.layers[0]
        lin = first.lin_self if isinstance(first, SAGELayer) else first.lin
        return [lin.in_features] + [self.out_dim] * (len(self.layers) - 1)

    @property
    def out_dim(self) -> int:
        last = self.layers[-1]
        lin = last.lin_self if isinstance(last, SAGELayer) else last.lin
        return lin.out_features

    def forward(
        self,
        x: torch.Tensor,
        graph: Graph,
        projectors: Optional[Sequence[Optional[nn.Module]]] = None,
    ) -> torch.Tensor:
        h = x
        for l, layer in enumerate(self.layers):
            projector = projectors[l] if projectors is not None else None
            h = layer(h, graph, projector)
            if l < len(self.layers) - 1:
                h = F.relu(h)
        return h


def freeze(module: nn.Module) -> nn.Module:
    """Freeze all parameters of a pre-trained module and switch it to eval mode."""
    for p in module.parameters():
        p.requires_grad_(False)
    return module.eval()
