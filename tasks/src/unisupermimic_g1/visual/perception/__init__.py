"""Depth observation backends and camera noise."""

from .analytic_depth import (
    AnalyticDepthCamera,
    DepthCameraConfig,
    cast_rays,
    cast_rays_at_capsules,
    cast_rays_to_boxes,
)
from .backends import DepthBackend, HybridDepthBackend, build_depth_backend
from .depth_noise import EPISODE_NOISE_DIM, DepthNoise, DepthNoiseConfig, image_offset
from .hybrid_depth import HybridDepthComposer, HybridDepthConfig
from .sensing import SensorHistory

__all__ = [
    "AnalyticDepthCamera",
    "DepthBackend",
    "DepthCameraConfig",
    "DepthNoise",
    "DepthNoiseConfig",
    "EPISODE_NOISE_DIM",
    "HybridDepthBackend",
    "HybridDepthComposer",
    "HybridDepthConfig",
    "SensorHistory",
    "build_depth_backend",
    "cast_rays",
    "cast_rays_at_capsules",
    "cast_rays_to_boxes",
    "image_offset",
]
