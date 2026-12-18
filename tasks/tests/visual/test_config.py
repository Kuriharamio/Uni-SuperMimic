import pytest

from unisupermimic_g1.visual.config import VisualParkourConfig


def test_reference_timing_defaults():
    config = VisualParkourConfig()
    assert config.sim_dt * config.decimation == config.control_dt
    assert config.history_length == 10
    assert config.latent_bc_weight == 0.1


def test_invalid_depth_backend():
    with pytest.raises(ValueError):
        VisualParkourConfig(depth_backend="fallback")
