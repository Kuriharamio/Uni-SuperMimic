"""Configuration constants for the visual parkour application."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class VisualParkourConfig:
    """Faithful PHP5/Parkour16 task-side defaults."""

    sim_dt: float = 0.005
    control_dt: float = 0.02
    decimation: int = 4
    history_length: int = 10
    proprio_dim: int = 93
    direction_dim: int = 15
    latent_dim: int = 32
    depth_feature_dim: int = 128
    actor_hidden_dims: tuple[int, ...] = (2048, 1024, 512, 256)
    critic_hidden_dims: tuple[int, ...] = (256, 128)
    wm_hidden_dims: tuple[int, ...] = (2048, 2048, 2048)
    wm_batch: int = 2048
    wm_batches: int = 10
    # The reference samples 8 frames and scores the 7 transitions between them.
    wm_window: int = 7
    horizon: int = 32
    gamma: float = 0.99
    lam: float = 0.95
    learning_rate: float = 2.0e-4
    replay_ratio: float = 16.0
    buffer_steps: int = 1000
    action_noise_std: float = 0.1
    latent_bc_weight: float = 0.1
    probe_reach: float = 0.25
    depth_backend: str = "analytic"

    def __post_init__(self) -> None:
        """Reject invalid dimensions and unsupported depth backends early."""
        if self.control_dt != self.sim_dt * self.decimation:
            raise ValueError("control_dt must equal sim_dt * decimation")
        if self.depth_backend not in {"analytic", "unilab", "hybrid"}:
            raise ValueError(f"unsupported depth backend: {self.depth_backend!r}")
        if self.history_length <= 0 or self.latent_dim <= 0 or self.direction_dim <= 0:
            raise ValueError("history_length, latent_dim and direction_dim must be positive")
        if self.latent_bc_weight < 0.0:
            raise ValueError("latent_bc_weight must be non-negative")


__all__ = ["VisualParkourConfig"]
