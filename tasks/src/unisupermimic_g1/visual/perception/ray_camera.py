"""RayCamera depth conversion and the visual sensor noise contract."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from .depth_noise import DepthNoise, DepthNoiseConfig, image_offset


@dataclass(frozen=True)
class RayCameraDepthConfig:
    """Fixed optical-depth and normalization parameters for the policy sensor."""

    height: int = 58
    width: int = 87
    near: float = 0.3
    far: float = 3.0
    noise: DepthNoiseConfig = DepthNoiseConfig()

    def __post_init__(self) -> None:
        if self.height <= 0 or self.width <= 0:
            raise ValueError("RayCamera image dimensions must be positive")
        if not 0.0 <= self.near < self.far:
            raise ValueError("RayCamera requires 0 <= near < far")


class RayCameraDepth(nn.Module):
    """Convert raw UniLab RayScan distances into normalized optical-axis depth.

    RayScan returns distances along unit rays.  The policy contract is optical
    axis ``z`` distance, so each raw distance is multiplied by the ray's cosine
    with the camera forward axis before clamping, noise, and normalization.
    """

    def __init__(
        self,
        ray_directions: torch.Tensor,
        optical_axis: torch.Tensor,
        config: RayCameraDepthConfig | None = None,
    ) -> None:
        super().__init__()
        self.config = config or RayCameraDepthConfig()
        if ray_directions.ndim != 2 or ray_directions.shape[-1] != 3:
            raise ValueError("ray_directions must have shape (pixels, 3)")
        if optical_axis.shape != (3,):
            raise ValueError("optical_axis must have shape (3,)")
        if ray_directions.shape[0] != self.config.height * self.config.width:
            raise ValueError("ray_directions do not match the configured image shape")
        axis = optical_axis.to(device=ray_directions.device, dtype=ray_directions.dtype)
        axis = axis / torch.linalg.vector_norm(axis)
        directions = ray_directions / torch.linalg.vector_norm(ray_directions, dim=-1, keepdim=True)
        ray_cos = directions @ axis
        if bool((ray_cos <= 0.0).any()):
            raise ValueError("all RayCamera rays must point into the optical hemisphere")
        self.num_pixels = self.config.height * self.config.width
        self.register_buffer("ray_cos", ray_cos, persistent=False)
        self.noise = (
            DepthNoise(self.config.noise, self.config.far, (self.config.height, self.config.width))
            if self.config.noise.enabled
            else None
        )

    def optical_axis_distance(self, raw_distance: torch.Tensor) -> torch.Tensor:
        """Convert raw unit-ray distance to clamped optical-axis distance in metres."""
        if raw_distance.ndim != 2 or raw_distance.shape[-1] != self.num_pixels:
            raise ValueError(
                f"raw RayScan distance must have shape (B, {self.num_pixels}), "
                f"got {tuple(raw_distance.shape)}"
            )
        return (raw_distance * self.ray_cos.to(raw_distance)).clamp(
            self.config.near, self.config.far
        )

    def process(
        self, raw_distance: torch.Tensor, episode_noise: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Return normalized ``(B, H*W)`` depth from a real RayScan sample."""
        depth = self.optical_axis_distance(raw_distance)
        if self.noise is not None:
            if episode_noise is None:
                raise ValueError("RayCamera noise requires episode_noise")
            depth = self.noise(
                depth.view(-1, self.config.height, self.config.width), image_offset(episode_noise)
            ).flatten(1)
        return (depth - self.config.near) / (self.config.far - self.config.near) - 0.5

    def forward(
        self, raw_distance: torch.Tensor, episode_noise: torch.Tensor | None = None
    ) -> torch.Tensor:
        return self.process(raw_distance, episode_noise)


__all__ = ["RayCameraDepth", "RayCameraDepthConfig"]
