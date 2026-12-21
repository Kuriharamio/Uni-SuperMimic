import pytest

from unisupermimic_g1.visual.config import (
    VisualParkourConfig,
    iterations_for_vector_steps,
    vector_steps_for_iterations,
    visual_utd,
)
from unisupermimic_g1.visual.scripts.train import build_visual_algorithm


def test_reference_timing_defaults():
    config = VisualParkourConfig()
    assert config.sim_dt * config.decimation == config.control_dt
    assert config.history_length == 10
    assert config.latent_bc_weight == 0.1


def test_visual_utd_counts_world_model_transitions():
    config = VisualParkourConfig()
    assert visual_utd(4096, config) == pytest.approx(4096 * 16 / (10 * 2048 * 7))


def test_visual_algorithm_uses_effective_window_in_learner_contract():
    class FakeEnv:
        num_envs = 4096

    algorithm, accounting = build_visual_algorithm(FakeEnv(), VisualParkourConfig())
    assert algorithm.wm_window == 7
    assert algorithm.utd == pytest.approx(4096 * 16 / (10 * 2048 * 7))
    assert accounting["num_envs"] == 4096


def test_official_vector_budget_rounds_to_at_least_target():
    config = VisualParkourConfig()
    utd = visual_utd(4096, config)
    iterations = iterations_for_vector_steps(90_000, utd)
    assert iterations == 41_143
    assert vector_steps_for_iterations(iterations, utd) >= 90_000
    assert vector_steps_for_iterations(iterations - 1, utd) < 90_000


def test_vector_step_accounting_matches_fractional_accumulator():
    assert iterations_for_vector_steps(90_000, 0.4) == 36_000
    assert vector_steps_for_iterations(1, 0.4) == 2
    assert vector_steps_for_iterations(1, 0.6) == 1
