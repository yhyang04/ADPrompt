"""ADPrompt: Adaptive Dual Prompting on top of a frozen pre-trained GNN."""

from typing import Iterable, Optional, Tuple

import torch
import torch.nn as nn

from adprompt.encoders import Encoder, Graph, freeze
from adprompt.prompts import AttributeProjector, StructureProjector


class ADPrompt(nn.Module):
    """Adaptive Dual Prompting (Algorithm 1).

    Wraps a frozen pre-trained encoder and maps the input graph to
    ``(logits, h)``, where ``h`` is the final prompted node representation and
    ``logits`` has shape ``[N]`` for binary tasks and ``[N, K]`` otherwise.

    Args:
        encoder: pre-trained GNN, frozen inside this module.
        num_classes: number of task classes.
        use_afr: enable Adaptive Feature Rectification (attribute prompts).
        use_amc: enable Adaptive Message Calibration (structure prompts).
        amc_layers: 1-based indices of the layers that receive structure
            prompts; ``None`` means all layers.
        attr_hidden: hidden size ``Du`` of the attribute projector.
        struct_hidden: hidden size ``Dw`` of the structure projectors.
    """

    def __init__(
        self,
        encoder: Encoder,
        num_classes: int = 2,
        use_afr: bool = True,
        use_amc: bool = True,
        amc_layers: Optional[Iterable[int]] = None,
        attr_hidden: int = 64,
        struct_hidden: int = 64,
    ):
        super().__init__()
        self.encoder = freeze(encoder)
        self.num_classes = num_classes
        self.out_channels = 1 if num_classes == 2 else num_classes
        dims = encoder.input_dims
        self.attribute_projector = AttributeProjector(dims[0], attr_hidden) if use_afr else None

        layers = set(range(1, len(dims) + 1)) if amc_layers is None else set(amc_layers)
        if not layers <= set(range(1, len(dims) + 1)):
            raise ValueError(f"amc_layers must be within 1..{len(dims)}")
        if not use_amc:
            layers = set()
        # ``None`` entries are kept so that list positions match layer indices.
        self.structure_projectors = nn.ModuleList(
            StructureProjector(dims[l], struct_hidden) if (l + 1) in layers else None
            for l in range(len(dims))
        )
        self.predictor = nn.Linear(encoder.out_dim, self.out_channels)

    def train(self, mode: bool = True):
        super().train(mode)
        self.encoder.eval()  # the pre-trained GNN stays frozen
        return self

    def trainable_parameters(self) -> Iterable[nn.Parameter]:
        return (p for p in self.parameters() if p.requires_grad)

    def rectify(self, x: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """AFR: return the prompted attributes ``x~ = m * x`` and the gates ``m``."""
        if self.attribute_projector is None:
            return x, None
        gates = self.attribute_projector(x)
        return gates * x, gates

    def embed(self, x: torch.Tensor, graph: Graph) -> torch.Tensor:
        """Final prompted representation ``h~^(L)`` of every node."""
        x_tilde, _ = self.rectify(x)
        return self.encoder(x_tilde, graph, self.structure_projectors)

    def forward(self, x: torch.Tensor, graph: Graph) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.embed(x, graph)
        logits = self.predictor(h)
        return (logits.squeeze(-1) if self.out_channels == 1 else logits), h
