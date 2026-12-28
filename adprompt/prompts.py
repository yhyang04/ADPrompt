"""The two prompt generators of ADPrompt.

* :class:`AttributeProjector` -- Adaptive Feature Rectification (AFR), Eq. (5)
* :class:`StructureProjector` -- Adaptive Message Calibration (AMC), Eq. (7)
"""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class AttributeProjector(nn.Module):
    """Self-gating attribute prompt ``m_i = sigmoid(ReLU(x_i U1) U2)`` in [0, 1]^Dx.

    The prompted attributes are ``x~_i = m_i * x_i`` (Eq. 4).  The projector is
    shared by all nodes and has ``2 Dx Du + Du + Dx`` parameters.
    """

    def __init__(self, in_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, in_dim),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return the attribute prompts ``m`` (one gate per node and dimension)."""
        return self.net(x)


class StructureProjector(nn.Module):
    """Edge-wise structure prompt ``e_ij = LeakyReLU([h_i || h_j] W1) W2``.

    ``e_ij`` is added to the message that node ``v_i`` receives from its
    neighbor ``v_j`` (Eq. 6).  One projector is used per GNN layer; ``W1`` has
    shape ``2 D x Dw`` and ``W2`` has shape ``Dw x D`` (no biases).
    """

    def __init__(self, dim: int, hidden_dim: int = 64, negative_slope: float = 0.01):
        super().__init__()
        self.dim = dim
        self.w1 = nn.Linear(2 * dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, dim, bias=False)
        self.negative_slope = negative_slope

    def _hidden(self, h: torch.Tensor, graph) -> torch.Tensor:
        # [h_i || h_j] W1 = h_i W1[:D] + h_j W1[D:], evaluated per node first so
        # that the 2D-dimensional concatenation is never materialized per edge.
        target = F.linear(h, self.w1.weight[:, : self.dim])
        source = F.linear(h, self.w1.weight[:, self.dim :])
        return F.leaky_relu(target[graph.dst] + source[graph.src], self.negative_slope)

    def forward(self, h: torch.Tensor, graph) -> torch.Tensor:
        """Structure prompts of all edges, shape ``[num_edges, D]``."""
        return self.w2(self._hidden(h, graph))

    def aggregate(self, h: torch.Tensor, graph, weight: Optional[torch.Tensor]) -> torch.Tensor:
        """``sum_j weight_ij * e_ij`` for every target node, shape ``[N, D]``.

        Because ``W2`` is linear, the weighted sum is taken over the
        ``Dw``-dimensional hidden activations before ``W2`` is applied.  This is
        mathematically identical to aggregating ``forward(h, graph)`` but needs
        ``O(|E| Dw)`` instead of ``O(|E| D)`` memory.
        """
        return self.w2(graph.aggregate(self._hidden(h, graph), weight))
