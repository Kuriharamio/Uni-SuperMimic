import pytest
import torch

from unisupermimic_g1.visual.perception.depth_noise import DepthNoiseConfig
from unisupermimic_g1.visual.perception.ray_camera import (
    RayCameraDepth,
    RayCameraDepthConfig,
)


def _camera(noise: bool = False) -> RayCameraDepth:
    config = RayCameraDepthConfig(
        height=1,
        width=3,
        near=1.0,
        far=5.0,
        noise=DepthNoiseConfig(enabled=noise),
    )
    # The first and last rays are 60 degrees from the optical axis.  Raw
    # unit-ray distances therefore map to their z distance by cos(60)=0.5.
    directions = torch.tensor([[0.5, -0.8660254, 0.0], [1.0, 0.0, 0.0], [0.5, 0.8660254, 0.0]])
    return RayCameraDepth(directions, torch.tensor([1.0, 0.0, 0.0]), config)


def test_raw_ray_distance_becomes_optical_axis_distance():
    camera = _camera()
    raw = torch.tensor([[4.0, 3.0, 6.0]])
    optical = camera.optical_axis_distance(raw)
    torch.testing.assert_close(optical, torch.tensor([[2.0, 3.0, 3.0]]))


def test_near_far_clamp_and_normalization():
    camera = _camera()
    raw = torch.tensor([[1.0, 1.0, 20.0]])
    normalized = camera.process(raw)
    # optical distances clamp to [1, 5], then map to [-0.5, 0.5].
    torch.testing.assert_close(normalized, torch.tensor([[-0.5, -0.5, 0.5]]))


def test_noise_requires_episode_contract():
    camera = _camera(noise=True)
    with pytest.raises(ValueError, match="episode_noise"):
        camera.process(torch.ones(2, 3))


def test_ray_camera_rejects_invalid_ray_shape():
    camera = _camera()
    with pytest.raises(ValueError, match="raw RayScan distance"):
        camera.process(torch.ones(1, 2))
