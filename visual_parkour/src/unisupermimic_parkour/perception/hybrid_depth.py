"""Compose UniLab CameraImage depth with analytic dynamic-obstacle depth."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn as nn

from .depth_noise import DepthNoise, DepthNoiseConfig, image_offset


@dataclass(frozen=True)
class HybridDepthConfig:
    """Metric-depth layout and post-composition noise contract."""

    height: int = 58
    width: int = 87
    channels: int = 4
    depth_channel: int = 3
    near: float = 0.3
    far: float = 3.0
    noise: DepthNoiseConfig = field(default_factory=DepthNoiseConfig)


class HybridDepthComposer(nn.Module):
    """Take the nearest z-depth before applying the reference depth noise.

    ``camera_image`` is UniLab ``CameraImage`` output in flattened row-major
    ``(H, W, C)`` layout. ``dynamic_depth`` is metric optical-axis depth for
    analytic dynamic boxes rendered from the exact same camera pose. Static
    robot/floor geometry therefore comes from UniRaster while boxes can keep
    per-environment sizes without violating the renderer's pinned geometry.
    """

    def __init__(self, config: HybridDepthConfig | None = None) -> None:
        super().__init__()
        self.config = config or HybridDepthConfig()
        cfg = self.config
        if cfg.height <= 0 or cfg.width <= 0 or cfg.channels <= 0:
            raise ValueError("hybrid depth image dimensions and channels must be positive")
        if not 0 <= cfg.depth_channel < cfg.channels:
            raise ValueError("hybrid depth_channel is outside the camera image channels")
        if not 0.0 <= cfg.near < cfg.far:
            raise ValueError("hybrid depth requires 0 <= near < far")
        self.num_pixels = cfg.height * cfg.width
        self.noise = (
            DepthNoise(cfg.noise, cfg.far, (cfg.height, cfg.width)) if cfg.noise.enabled else None
        )

    def camera_depth(self, camera_image: torch.Tensor) -> torch.Tensor:
        """Extract metric z-depth from flattened UniLab RGB-D observations."""
        expected = self.num_pixels * self.config.channels
        if camera_image.ndim != 2 or camera_image.shape[-1] != expected:
            raise ValueError(f"camera_image must have shape (B, {expected})")
        image = camera_image.reshape(
            camera_image.shape[0],
            self.config.height,
            self.config.width,
            self.config.channels,
        )
        depth = image[..., self.config.depth_channel].flatten(1)
        valid = torch.isfinite(depth) & (depth >= self.config.near)
        return torch.where(valid, depth, self.config.far)

    @torch.no_grad()
    def forward(
        self,
        camera_image: torch.Tensor,
        dynamic_depth: torch.Tensor,
        episode_noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return normalized hybrid optical-axis depth with shape ``(B, H*W)``."""
        static_depth = self.camera_depth(camera_image)
        if dynamic_depth.shape != static_depth.shape:
            raise ValueError(
                "dynamic_depth must match the CameraImage depth plane; "
                f"got {tuple(dynamic_depth.shape)} and {tuple(static_depth.shape)}"
            )
        depth = torch.minimum(static_depth, dynamic_depth).clamp(self.config.near, self.config.far)
        if self.noise is not None:
            if episode_noise is None:
                raise ValueError("a noisy hybrid depth composer needs episode_noise")
            depth = self.noise(
                depth.view(-1, self.config.height, self.config.width),
                image_offset(episode_noise),
            ).flatten(1)
        return (depth - self.config.near) / (self.config.far - self.config.near) - 0.5


__all__ = ["HybridDepthComposer", "HybridDepthConfig"]
