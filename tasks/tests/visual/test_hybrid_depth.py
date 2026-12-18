import pytest
import torch

from unisupermimic_g1.visual.perception.depth_noise import DepthNoiseConfig
from unisupermimic_g1.visual.perception.hybrid_depth import HybridDepthComposer, HybridDepthConfig


def _rgbd(depth: torch.Tensor) -> torch.Tensor:
    image = torch.zeros(depth.shape[0], depth.shape[1], 4)
    image[..., 3] = depth
    return image.flatten(1)


def test_hybrid_depth_takes_nearest_z_depth_before_normalizing():
    composer = HybridDepthComposer(
        HybridDepthConfig(
            height=2,
            width=3,
            near=0.3,
            far=3.0,
            noise=DepthNoiseConfig(enabled=False),
        )
    )
    static = torch.tensor([[0.0, 0.5, 1.0, 2.0, 2.5, 4.0]])
    dynamic = torch.tensor([[2.0, 0.4, 1.5, 1.0, 4.0, 2.0]])

    output = composer(_rgbd(static), dynamic)

    metric = torch.tensor([[2.0, 0.4, 1.0, 1.0, 2.5, 2.0]])
    expected = (metric - 0.3) / 2.7 - 0.5
    torch.testing.assert_close(output, expected)


def test_hybrid_depth_validates_camera_layout_and_dynamic_plane():
    composer = HybridDepthComposer(
        HybridDepthConfig(height=2, width=3, noise=DepthNoiseConfig(enabled=False))
    )
    with pytest.raises(ValueError, match="camera_image must have shape"):
        composer(torch.zeros(1, 6), torch.zeros(1, 6))
    with pytest.raises(ValueError, match="dynamic_depth must match"):
        composer(torch.zeros(1, 24), torch.zeros(1, 5))


def test_noisy_hybrid_depth_requires_episode_noise():
    composer = HybridDepthComposer(
        HybridDepthConfig(height=2, width=3, noise=DepthNoiseConfig(enabled=True))
    )
    with pytest.raises(ValueError, match="needs episode_noise"):
        composer(torch.zeros(1, 24), torch.ones(1, 6))
