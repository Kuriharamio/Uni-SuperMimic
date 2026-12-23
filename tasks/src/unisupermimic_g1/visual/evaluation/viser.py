"""Interactive Viser playback for one official visual parkour test clip."""

from __future__ import annotations

import math
import tempfile
import threading
from os import PathLike
from pathlib import Path
from typing import Any

import numpy as np
import torch

from unisupermimic import ActorRunner
from unisupermimic.contracts import STATE_KEY, TRANSITION_KEY

from .commander import CommanderCfg
from .rollout import (
    OFFICIAL_VARIANT,
    CommanderActorRunner,
    EvaluationData,
    _new_chunk,
    _reference_frames,
    _reset_to_variant,
    evaluation_data_from_env,
)


class _PlaybackEnvProxy:
    """Forward the environment contract with a clip-sized visual model."""

    def __init__(self, env: Any, model_path: Path) -> None:
        self._env = env
        self._model_path = str(model_path)

    def get_playback_model(self, env_index: int | None = None) -> str:
        del env_index
        return self._model_path

    def __getattr__(self, name: str) -> Any:
        return getattr(self._env, name)


class VisualParkourPlaybackSession:
    """One-clip clock or commander rollout for the UniLab Viser viewer."""

    def __init__(
        self,
        env: Any,
        playback_env: Any,
        data: EvaluationData,
        policy: Any,
        *,
        model_path: Path,
        clip_id: int,
        mode: str,
    ) -> None:
        if int(env.num_envs) != 1:
            raise ValueError("visual parkour Viser playback requires exactly one environment")
        if mode not in {"clock", "commander"}:
            raise ValueError("mode must be 'clock' or 'commander'")
        self._env = env
        self.env = playback_env
        self._data = data
        self._policy = policy
        self._model_path = model_path
        self._clip_id = clip_id
        self._requested_clip_id = clip_id
        self._clip_request_lock = threading.Lock()
        self._mode = mode
        self._device = torch.device(env.device)
        self._clip_ids = torch.tensor([clip_id], dtype=torch.long, device=self._device)
        self._chunk = _new_chunk(data, self._clip_ids, 1, self._device)
        self._current: dict[str, torch.Tensor] | None = None
        self._initial_snapshot: np.ndarray | None = None
        self._terminal_snapshot: np.ndarray | None = None
        self._step_count = 0
        self._pending_reset = False
        self._scene_dirty = False

    def shift_clip(self, offset: int) -> str:
        """Queue a wrapped clip change from the Viser controls."""
        with self._clip_request_lock:
            self._requested_clip_id = (self._requested_clip_id + int(offset)) % len(
                self._data.names
            )
            return self._data.names[self._requested_clip_id]

    def _apply_clip_request(self) -> None:
        with self._clip_request_lock:
            clip_id = self._requested_clip_id
        if clip_id == self._clip_id:
            return
        self._clip_id = clip_id
        self._clip_ids = torch.tensor([clip_id], dtype=torch.long, device=self._device)
        self._chunk = _new_chunk(self._data, self._clip_ids, 1, self._device)
        _save_variant8_model(self._env, self._data, clip_id, self._model_path)
        self.reset()
        self._scene_dirty = True

    def refresh_playback_scene(self) -> bool:
        """Tell the Viser loop to rebuild static meshes after a clip switch."""
        dirty = self._scene_dirty
        self._scene_dirty = False
        return dirty

    def _configure_policy(self) -> None:
        if self._mode != "commander":
            return
        frames = _reference_frames(self._data, self._clip_ids, self._device)
        self._policy.configure(
            self._data.reference_position.to(self._device)[frames, :2],
            self._data.reference_heading.to(self._device)[frames],
            self._data.directions.to(self._device)[frames].argmax(dim=-1),
            self._chunk.lengths,
            self._chunk.crossings.obstacles,
            self._chunk.starts,
        )

    def reset(self) -> dict[str, torch.Tensor]:
        """Reset the selected test clip to its official variant-8 first frame."""
        self._configure_policy()
        state = _reset_to_variant(
            self._env,
            self._chunk.starts,
            self._clip_ids,
            variant_count=self._data.terrain_boxes.shape[1],
        )
        self._current = state.info[STATE_KEY]
        self._policy.restart(self._current)
        self._initial_snapshot = np.asarray(
            self._env.get_physics_state_snapshot(), dtype=np.float32
        )[0].copy()
        self._terminal_snapshot = None
        self._step_count = 0
        self._pending_reset = False
        return self._current

    def _snapshot_from_transition(self, state: Any) -> np.ndarray:
        if self._initial_snapshot is None:
            raise RuntimeError("playback must be reset before stepping")
        flattened = state.detach().to(device="cpu").numpy().astype(np.float32, copy=False)
        layout = self._env.get_physics_state_layout()
        num_joints = int(layout.nq) - 7
        if flattened.shape != (13 + 2 * num_joints,):
            raise ValueError("transition state does not match the floating-base G1 layout")
        snapshot = self._initial_snapshot.copy()
        qpos = np.concatenate((flattened[:7], flattened[13 : 13 + num_joints]))
        qvel = np.concatenate((flattened[7:13], flattened[13 + num_joints :]))
        qpos_start = 1
        qvel_start = qpos_start + int(layout.nq)
        snapshot[0] += self._step_count * float(self._data.control_dt)
        snapshot[qpos_start:qvel_start] = qpos
        snapshot[qvel_start : qvel_start + int(layout.nv)] = qvel
        return snapshot[None, :]

    @torch.inference_mode()
    def step_once(self) -> None:
        if self._pending_reset:
            self.reset()
        if self._current is None:
            raise RuntimeError("playback session must be reset before stepping")
        action = self._policy.act(self._current)
        state = self._env.step(action.to(self._device))
        transition = state.info[TRANSITION_KEY]
        self._current = state.info[STATE_KEY]
        self._step_count += 1

        done = bool(transition["done"][0].item())
        frame = int(transition["f"][0].item())
        last = int((self._chunk.starts[0] + self._chunk.lengths[0] - 1).item())
        requested = min(frame + 1, last)
        if self._mode == "commander":
            limit = math.ceil(float(self._chunk.lengths[0].item()) * CommanderCfg().time_limit)
        else:
            limit = int(self._chunk.lengths[0].item()) - 1
        reached_end = requested >= last
        expired = self._step_count >= limit
        self._pending_reset = done or reached_end or expired
        self._terminal_snapshot = (
            self._snapshot_from_transition(transition["s1"][0]) if done else None
        )

    def advance(self, controls: Any) -> bool:
        self._apply_clip_request()
        if not controls.consume_step_permission():
            return False
        self.step_once()
        return True

    def physics_state(self) -> np.ndarray:
        if self._terminal_snapshot is not None:
            return self._terminal_snapshot.copy()
        return self._env.get_physics_state_snapshot()

    @property
    def info(self) -> dict[str, Any]:
        state = getattr(self._env, "state", None)
        info = getattr(state, "info", None)
        return info if isinstance(info, dict) else {}


def _save_variant8_model(env: Any, data: EvaluationData, clip_id: int, path: Path) -> None:
    import mujoco

    source = env.get_playback_model(0)
    if isinstance(source, (str, PathLike)):
        source_path = Path(source)
        if source_path.suffix.lower() == ".mjb":
            model = mujoco.MjModel.from_binary_path(str(source_path))
        else:
            model = mujoco.MjModel.from_xml_path(str(source_path))
    else:
        source_copy = path.with_name("source.mjb")
        mujoco.mj_saveModel(source, str(source_copy))
        model = mujoco.MjModel.from_binary_path(str(source_copy))

    boxes = data.terrain_boxes[clip_id, OFFICIAL_VARIANT].detach().to("cpu").numpy()
    for slot, box in enumerate(boxes):
        name = f"parkour_box_{slot:02d}"
        geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        if geom_id < 0:
            geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{name}/box")
        if geom_id < 0:
            raise ValueError(f"visual playback model has no geom for {name}")
        model.geom_size[geom_id, :3] = 0.5 * box[7:10]
    mujoco.mj_saveModel(model, str(path))


def run_visual_parkour_viser(
    env: Any,
    checkpoint: dict[str, Any],
    *,
    mode: str,
    clip: str,
    port: int = 8080,
    max_visible_envs: int = 1,
    display_mode: str = "single",
    render_spacing: float = 1.0,
    start_paused: bool = False,
    speed: float = 1.0,
) -> None:
    """Run Viser with a deployed visual actor on one held-out test clip."""
    from unilab.visualization.viser_playback import run_viser_playback

    from ..scripts.evaluate import build_deployed_actor

    data = evaluation_data_from_env(env)
    if clip in data.names:
        clip_id = data.names.index(clip)
    else:
        try:
            clip_id = int(clip)
        except ValueError as exc:
            raise ValueError(f"Viser clip {clip!r} is not a clip name or index") from exc
        if not 0 <= clip_id < len(data.names):
            raise ValueError(f"Viser clip index must be in [0, {len(data.names) - 1}]")

    actor = build_deployed_actor(env, checkpoint)
    action_clip = checkpoint["config"].get("action_clip")
    if mode == "clock":
        policy: Any = ActorRunner(
            actor,
            env.supermimic_mdp,
            env.num_envs,
            device=env.device,
            action_clip=action_clip,
        )
    elif mode == "commander":
        command = getattr(env, "visual_command", None)
        if command is None:
            raise TypeError("commander Viser playback requires env.visual_command")
        policy = CommanderActorRunner(
            actor,
            env.supermimic_mdp,
            command,
            env.num_envs,
            cfg=CommanderCfg(),
            device=env.device,
            action_clip=action_clip,
        )
    else:
        raise ValueError("mode must be 'clock' or 'commander'")

    with tempfile.TemporaryDirectory(prefix="unisupermimic-parkour-viser-") as temp_dir:
        model_path = Path(temp_dir) / "parkour_clip.mjb"
        _save_variant8_model(env, data, clip_id, model_path)
        playback_env = _PlaybackEnvProxy(env, model_path)
        session = VisualParkourPlaybackSession(
            env,
            playback_env,
            data,
            policy,
            model_path=model_path,
            clip_id=clip_id,
            mode=mode,
        )
        run_viser_playback(
            session,
            port=port,
            max_visible_envs=max_visible_envs,
            env_idx=0,
            display_mode=display_mode,
            render_spacing=render_spacing,
            start_paused=start_paused,
            speed=speed,
            entrypoint="unisupermimic-eval --viser (visual parkour)",
        )


__all__ = ["VisualParkourPlaybackSession", "run_visual_parkour_viser"]
