"""Generic visual-parkour training entrypoint for an environment factory."""

from __future__ import annotations

import argparse
import importlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

from unisupermimic import RunConfig, SuperMimicConfig, SuperMimicLearner, SuperMimicLogger

from ..config import VisualParkourConfig
from ..models.factory import build_visual_actor


def _load_factory(spec: str) -> Callable[..., Any]:
    module_name, separator, attribute = spec.partition(":")
    if not separator or not module_name or not attribute:
        raise ValueError("factory must use the form module:function")
    factory = getattr(importlib.import_module(module_name), attribute)
    if not callable(factory):
        raise TypeError(f"factory {spec!r} is not callable")
    return cast(Callable[..., Any], factory)


def train_visual(
    env: Any,
    checkpoint_dir: str | Path,
    *,
    iterations: int,
    seed: int,
    settings: VisualParkourConfig | None = None,
    wm_batch: int | None = None,
    wm_batches: int | None = None,
    pi_batch: int | None = None,
    horizon: int | None = None,
    log_backend: str = "tensorboard",
    log_every: int = 10,
    checkpoint_every: int = 2000,
) -> dict[str, float | int | bool]:
    """Train a visual policy on a constructed SuperMimic environment."""
    settings = settings or VisualParkourConfig()
    if log_backend not in {"tensorboard", "none", "no_print"}:
        raise ValueError("log_backend must be 'tensorboard', 'none' or 'no_print'")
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
    effective_wm_batch = settings.wm_batch if wm_batch is None else wm_batch
    effective_wm_batches = settings.wm_batches if wm_batches is None else wm_batches
    effective_pi_batch = 4096 if pi_batch is None else pi_batch
    effective_horizon = settings.horizon if horizon is None else horizon
    if min(effective_wm_batch, effective_wm_batches, effective_pi_batch, effective_horizon) <= 0:
        raise ValueError("batch sizes, wm_batches and horizon must be positive")
    utd = env.num_envs * settings.replay_ratio / (effective_wm_batches * effective_wm_batch * 8)
    algorithm = SuperMimicConfig(
        buffer_steps=settings.buffer_steps,
        utd=utd,
        horizon=effective_horizon,
        # The formal 4096-env workload fits without activation recomputation on
        # RTX 6000D; retaining activations removes a second full imagination pass.
        imag_checkpoint=False,
        z_dim=settings.latent_dim,
        wm_hidden=settings.wm_hidden_dims,
        policy_hidden=settings.actor_hidden_dims,
        critic_hidden=settings.critic_hidden_dims,
        wm_window=settings.wm_window,
        wm_batches=effective_wm_batches,
        wm_batch=effective_wm_batch,
        pi_batch=effective_pi_batch,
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
        console=log_backend != "no_print",
        tensorboard=log_backend == "tensorboard",
    )
    return learner.train(
        run=RunConfig(
            iterations=iterations,
            log_every=log_every,
            checkpoint_every=checkpoint_every,
        ),
        sink=sink,
    )


def main(argv: list[str] | None = None) -> None:
    """Construct an environment from ``--env-factory`` and start training."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--env-factory", default=None, help="optional module:function returning a SuperMimicEnv"
    )
    parser.add_argument("--dataset", choices=("php5", "parkour16"), default=None)
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--asset-root", type=Path, default=None)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--num-envs",
        type=int,
        default=None,
        help="override the environment factory's num_envs argument",
    )
    parser.add_argument("--wm-batch", type=int, default=None)
    parser.add_argument("--wm-batches", type=int, default=None)
    parser.add_argument("--pi-batch", type=int, default=None)
    parser.add_argument("--horizon", type=int, default=None)
    parser.add_argument(
        "--log-backend",
        choices=("tensorboard", "none", "no_print"),
        default="tensorboard",
        help="match the original task logger modes (default: tensorboard)",
    )
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--checkpoint-every", type=int, default=2000)
    args = parser.parse_args(argv)
    args.checkpoint_dir.expanduser().mkdir(parents=True, exist_ok=True)
    if args.env_factory is None:
        if args.dataset is None or args.data_root is None or args.asset_root is None:
            parser.error("use --dataset with --data-root and --asset-root, or provide --env-factory")
        factory_spec = f"unisupermimic_g1.visual.factories:build_{args.dataset}_ray_env"
        factory_kwargs: dict[str, Any] = {
            "data_root": args.data_root,
            "asset_root": args.asset_root,
        }
    else:
        factory_spec = args.env_factory
        factory_kwargs = {}
    if args.num_envs is not None:
        factory_kwargs["num_envs"] = args.num_envs
    run_config = {
        "run": {
            "algo": "visual_parkour",
            "dataset": args.dataset,
            "factory": factory_spec,
            "seed": args.seed,
            "backend": "mjwarp",
        },
        "config": {
            "data_root": None if args.data_root is None else str(args.data_root.expanduser().resolve()),
            "asset_root": None if args.asset_root is None else str(args.asset_root.expanduser().resolve()),
            "num_envs": args.num_envs,
            "wm_batch": args.wm_batch,
            "wm_batches": args.wm_batches,
            "pi_batch": args.pi_batch,
            "horizon": args.horizon,
            "iterations": args.iterations,
            "log_every": args.log_every,
            "checkpoint_every": args.checkpoint_every,
            "log_backend": args.log_backend,
        },
    }
    (args.checkpoint_dir.expanduser() / "run_config.json").write_text(
        json.dumps(run_config, indent=2) + "\n", encoding="utf-8"
    )
    factory = _load_factory(factory_spec)
    env = factory(**factory_kwargs)
    summary = train_visual(
        env,
        args.checkpoint_dir,
        iterations=args.iterations,
        seed=args.seed,
        wm_batch=args.wm_batch,
        wm_batches=args.wm_batches,
        pi_batch=args.pi_batch,
        horizon=args.horizon,
        log_backend=args.log_backend,
        log_every=args.log_every,
        checkpoint_every=args.checkpoint_every,
    )
    print(summary)


if __name__ == "__main__":
    main()
