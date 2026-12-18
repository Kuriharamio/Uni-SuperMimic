"""Visual-parkour subtask for the Uni-SuperMimic G1 application.

The package contains the analytic depth baseline, terrain geometry, visual
policy components and data contracts. Simulator-specific adapters are kept out
of these pure tensor modules so the analytic path is testable without UniLab.
"""

from .codec import GenCoordCodec
from .config import VisualParkourConfig
from .mdp import VisualParkourMdp

__all__ = ["GenCoordCodec", "VisualParkourConfig", "VisualParkourMdp"]
