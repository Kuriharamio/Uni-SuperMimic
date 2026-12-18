"""Explicit depth backend selection; unsupported backends fail closed."""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

import torch

from .analytic_depth import AnalyticDepthCamera


class DepthBackend(Protocol):
    """Common metric/normalized depth interface used by physics and imagination."""

    def __call__(
        self,
        aux_state: torch.Tensor,
        joint_pos: torch.Tensor,
        terrain_ids: torch.Tensor,
        episode_noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return normalized depth with shape ``(B, H*W)``."""
        ...


class HybridDepthBackend:
    """Take the nearer rendered and analytic depth before preprocessing."""

    def __init__(self, rendered: DepthBackend, analytic: AnalyticDepthCamera):
        self.rendered = rendered
        self.analytic = analytic
        self.num_pixels = analytic.num_pixels

    def __call__(self, aux_state, joint_pos, terrain_ids, episode_noise=None):
        rendered = self.rendered(aux_state, joint_pos, terrain_ids, episode_noise)
        analytic = self.analytic(aux_state, joint_pos, terrain_ids, episode_noise)
        return torch.minimum(rendered, analytic)


def build_depth_backend(
    name: str,
    analytic: AnalyticDepthCamera,
    *,
    unilab_factory: Callable[[], DepthBackend] | None = None,
) -> DepthBackend:
    """Build ``analytic``, ``unilab`` or ``hybrid`` without silent fallback."""
    if name == "analytic":
        return analytic
    if name == "unilab":
        if unilab_factory is None:
            raise RuntimeError(
                "depth.backend='unilab' was requested, but no UniLab CameraImage/BatchRenderer "
                "adapter was provided; refusing to fall back to analytic depth"
            )
        return unilab_factory()
    if name == "hybrid":
        if unilab_factory is None:
            raise RuntimeError(
                "depth.backend='hybrid' requires a UniLab renderer adapter; refusing to fall back"
            )
        return HybridDepthBackend(unilab_factory(), analytic)
    raise ValueError(f"unknown depth backend: {name!r}")


__all__ = ["DepthBackend", "HybridDepthBackend", "build_depth_backend"]
