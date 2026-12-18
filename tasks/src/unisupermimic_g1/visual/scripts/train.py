"""Generic visual-parkour training entrypoint for an environment factory."""

from __future__ import annotations

import argparse
import importlib
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

from unisupermimic import RunConfig, SuperMimicConfig, SuperMimicLearner, SuperMimicLogger

from ..config import VisualParkourConfig
from ..models.factory import build_visual_actor


def _load_factory(spec: str) -> Callable[[], Any]:
    module_name, separator, attribute = spec.partition(":")
    if not separator or not module_name or not attribute:
        raise ValueError("factory must use the form module:function")
    factory = getattr(importlib.import_module(module_name), attribute)
    if not callable(factory):
        raise TypeError(f"factory {spec!r} is not callable")
    return cast(Callable[[], Any], factory)


def train_visual(
    env: Any,
    checkpoint_dir: str | Path,
    *,
    iterations: int,
    seed: int,
    settings: VisualParkourConfig | None = None,
) -> dict[str, float | int | bool]:
    """Train a visual policy on a constructed SuperMimic environment."""
    settings = settings or VisualParkourConfig()
    mdp = env.supermimic_mdp
    actor = build_visual_actor(
        obs_dim=mdp.obs_dim,
        action_dim=mdp.codec.action_dim,
        history_length=mdp.history_length,
        latent_dim=settings.latent_dim,
        hidden_dims=settings.actor_hidden_dims,
        latent_bc_weight=settings.latent_bc_weight,
        feature_dim=settings.depth_feature_dim,
        no_sync=True,
    )
    utd = env.num_envs * settings.replay_ratio / (settings.wm_batches * settings.wm_batch * 8)
    algorithm = SuperMimicConfig(
        buffer_steps=settings.buffer_steps,
        utd=utd,
        horizon=settings.horizon,
        # The formal 4096-env workload fits without activation recomputation on
        # RTX 6000D; retaining activations removes a second full imagination pass.
        imag_checkpoint=False,
        z_dim=settings.latent_dim,
        wm_hidden=settings.wm_hidden_dims,
        policy_hidden=settings.actor_hidden_dims,
        critic_hidden=settings.critic_hidden_dims,
        wm_window=settings.wm_window,
        wm_batches=settings.wm_batches,
        wm_batch=settings.wm_batch,
        pi_batch=4096,
        lr=settings.learning_rate,
        lr_schedule="constant",
        pi_opt="muon",
        wm_opt="muon",
        action_noise_std=settings.action_noise_std,
        gamma=settings.gamma,
        lam=settings.lam,
        normalize_values=False,
        amp="none",
        # Every learner graph has fixed-shape inputs at the formal workload. The
        # environment step/reset remains outside collect_graph; dynamic terrain
        # geometry therefore stays on its audited eager path.
        compile=True,
        wm_graph=True,
        policy_graph=True,
        optimizer_graph=True,
        collect_graph=True,
        stats_on_device=True,
        critic_update="graph",
    )
    learner = SuperMimicLearner(env, algorithm, checkpoint_dir, actor=actor, seed=seed)
    sink = SuperMimicLogger(
        env_name="VisualParkour",
        backend="mjwarp",
        num_envs=env.num_envs,
        log_dir=checkpoint_dir,
        console=False,
        tensorboard=True,
    )
    return learner.train(run=RunConfig(iterations=iterations), sink=sink)


def main(argv: list[str] | None = None) -> None:
    """Construct an environment from ``--env-factory`` and start training."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--env-factory", required=True, help="module:function returning a SuperMimicEnv"
    )
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    summary = train_visual(
        _load_factory(args.env_factory)(),
        args.checkpoint_dir,
        iterations=args.iterations,
        seed=args.seed,
    )
    print(summary)


if __name__ == "__main__":
    main()
