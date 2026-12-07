"""ADPrompt: Adaptive Dual Prompting for fair adaptation of pre-trained GNNs."""

from adprompt.model import ADPrompt
from adprompt.prompts import AttributeProjector, StructureProjector

__all__ = ["ADPrompt", "AttributeProjector", "StructureProjector"]
__version__ = "1.0.0"
