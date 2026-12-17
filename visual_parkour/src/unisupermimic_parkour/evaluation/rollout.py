"""Official PHP5/Parkour16 clock-mode rollout and crossing aggregation."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Protocol

import torch

from unisupermimic.contracts import STATE_KEY, TRANSITION_KEY
from unisupermimic.contracts.geometry import quat_to_mat

from ..terrain.crossing import Crossings, find_obstacles
from .score import crossed_all_on_feet

OFFICIAL_VARIANT = 8
CROSSING_GAP_SECONDS = 0.5
CROSSING_BEYOND_METRES = 0.5
GOAL_RADIUS_METRES = 0.5


class CommanderUnsupportedError(RuntimeError):
    """Raised when commander evaluation cannot satisfy the official contract."""


class EvaluationPolicy(Protocol):
    """Deterministic policy interface used by the rollout."""

    def restart(self, record: Mapping[str, torch.Tensor]) -> None: ...

    def act(self, record: Mapping[str, torch.Tensor]) -> torch.Tensor: ...


@dataclass(frozen=True)
class EvaluationData:
    """Public, tensor-only clip metadata needed by official scoring."""

    names: tuple[str, ...]
    starts: torch.Tensor
    lengths: torch.Tensor
    reference_position: torch.Tensor
    reference_rotation_zz: torch.Tensor
    terrain_boxes: torch.Tensor
    control_dt: float = 0.02
    split: str = "test"

    def __post_init__(self) -> None:
        clip_count = len(self.names)
        if self.split != "test":
            raise ValueError(
                f"official evaluation requires the held-out test split, got {self.split!r}"
            )
        if self.starts.shape != (clip_count,) or self.lengths.shape != (clip_count,):
            raise ValueError("clip names, starts and lengths must align")
        if self.reference_position.ndim != 2 or self.reference_position.shape[-1] != 3:
            raise ValueError("reference_position must have shape (frames, 3)")
        if self.reference_rotation_zz.shape != (self.reference_position.shape[0],):
            raise ValueError("reference_rotation_zz must have shape (frames,)")
        if self.terrain_boxes.ndim != 4 or self.terrain_boxes.shape[0] != clip_count:
            raise ValueError("terrain_boxes must have shape (clips, variants, boxes, 10)")
        if self.terrain_boxes.shape[-1] != 10:
            raise ValueError("terrain boxes must use the official 10-value representation")
        if self.terrain_boxes.shape[1] <= OFFICIAL_VARIANT:
            raise ValueError(f"terrain data does not contain official variant {OFFICIAL_VARIANT}")
        if bool((self.lengths < 2).any()):
            raise ValueError("every evaluation clip must contain at least two frames")
        expected = torch.cumsum(torch.cat((self.starts.new_zeros(1), self.lengths[:-1])), dim=0)
        if not torch.equal(self.starts.cpu(), expected.cpu()):
            raise ValueError("evaluation clips must form a contiguous frame partition")


@dataclass
class _ChunkState:
    crossings: Crossings
    starts: torch.Tensor
    lengths: torch.Tensor
    active: torch.Tensor
    strayed: torch.Tensor
    lost: torch.Tensor
    finished: torch.Tensor
    failed: torch.Tensor
    returns: torch.Tensor
    transitions: torch.Tensor
    distance: torch.Tensor
    requested_frame: torch.Tensor
    end_reason: list[str]


def evaluation_data_from_env(env: Any) -> EvaluationData:
    """Read official clip metadata through the task's public command surface."""
    supplied = getattr(env, "parkour_evaluation_data", None)
    if supplied is not None:
        if not isinstance(supplied, EvaluationData):
            raise TypeError("env.parkour_evaluation_data must be EvaluationData")
        return supplied

    command = getattr(env, "visual_command", None)
    if command is None:
        raise TypeError("environment does not expose visual_command or parkour_evaluation_data")
    terrain_command = getattr(command, "terrain_command", None)
    motion = getattr(command, "motion", None)
    if terrain_command is None or motion is None:
        raise TypeError("visual_command does not expose terrain_command and motion metadata")
    if not bool(getattr(command, "eval_mode", False)):
        raise ValueError("official evaluation requires an environment built with eval_mode=True")
    if bool(getattr(command, "reset_noise", True)):
        raise ValueError("official evaluation requires exact clip-first resets without reset noise")
    dataset = terrain_command.dataset
    names = tuple(dataset.names or tuple(motion.names))
    root = dataset.root_state.float()
    rotations = quat_to_mat(root[:, 3:7])
    terrain_dir = getattr(command.cfg, "terrain_dir", "")
    split = "test" if str(terrain_dir).rstrip("/").split("/")[-1] == "test" else "unknown"
    return EvaluationData(
        names=names,
        starts=dataset.clip_starts,
        lengths=dataset.clip_lengths,
        reference_position=root[:, :3],
        reference_rotation_zz=rotations[:, 2, 2],
        terrain_boxes=dataset.terrain_boxes,
        control_dt=0.02,
        split=split,
    )


def _state_after_reset(env: Any, result: Any) -> Any:
    if hasattr(result, "info"):
        return result
    state = getattr(env, "state", None)
    if state is None:
        raise RuntimeError("environment reset did not publish a state")
    return state


def _reset_to_variant(
    env: Any,
    frames: torch.Tensor,
    clip_ids: torch.Tensor,
    *,
    variant_count: int,
    max_attempts: int = 64,
) -> Any:
    """Reset rows to exact frames and retry only rows not assigned variant 8."""
    device = torch.device(env.device)
    rows = torch.arange(env.num_envs, dtype=torch.long, device=device)
    result = env.reset_to_frames(frames.to(device), env_ids=rows)
    state = _state_after_reset(env, result)
    expected = clip_ids.to(device) * variant_count + OFFICIAL_VARIANT
    for _ in range(max_attempts):
        record = state.info[STATE_KEY]
        terrain_id = record.get("terrain_id")
        if terrain_id is None:
            raise ValueError("evaluation state must publish terrain_id to verify variant 8")
        wrong = terrain_id != expected
        wrong_rows = wrong.nonzero().flatten()
        if wrong_rows.numel() == 0:
            return state
        result = env.reset_to_frames(frames.to(device)[wrong_rows], env_ids=wrong_rows)
        state = _state_after_reset(env, result)
    raise RuntimeError("could not assign official terrain variant 8 after 64 public resets")


def _reference_paths(
    data: EvaluationData, clip_ids: torch.Tensor, device: torch.device
) -> torch.Tensor:
    starts = data.starts.to(device)[clip_ids]
    lengths = data.lengths.to(device)[clip_ids]
    offsets = torch.arange(int(lengths.max().item()), device=device)
    frames = starts[:, None] + torch.minimum(offsets, lengths[:, None] - 1)
    return data.reference_position.to(device)[frames, :2]


def _official_off_feet(
    mdp: Any,
    state: tuple[torch.Tensor, ...],
    frames: torch.Tensor,
) -> torch.Tensor:
    tracking = getattr(mdp, "tracking_mdp", None)
    if tracking is None:
        raise TypeError("official on-feet scoring requires the tracking MDP thresholds")
    motion = tracking.motion
    reference_position, reference_rotation = motion.ref_state(frames)[:2]
    height = (reference_position[..., 2] - state[0][..., 2]).abs()
    tilt = (reference_rotation[..., 2, 2] - state[1][..., 2, 2]).abs()
    return (height > float(tracking.cfg.term_height)) | (tilt > float(tracking.cfg.term_tilt))


def _new_chunk(
    data: EvaluationData,
    clip_ids: torch.Tensor,
    valid_count: int,
    device: torch.device,
) -> _ChunkState:
    starts = data.starts.to(device)[clip_ids]
    lengths = data.lengths.to(device)[clip_ids]
    paths = _reference_paths(data, clip_ids, device)
    boxes = data.terrain_boxes.to(device)[clip_ids, OFFICIAL_VARIANT]
    gap = round(CROSSING_GAP_SECONDS / data.control_dt)
    obstacles = find_obstacles(paths, lengths, boxes, gap)
    count = clip_ids.numel()
    active = torch.arange(count, device=device) < valid_count
    zeros = torch.zeros(count, dtype=torch.bool, device=device)
    return _ChunkState(
        crossings=Crossings(obstacles, boxes, CROSSING_BEYOND_METRES),
        starts=starts,
        lengths=lengths,
        active=active,
        strayed=zeros.clone(),
        lost=zeros.clone(),
        finished=zeros.clone(),
        failed=zeros.clone(),
        returns=torch.zeros(count, device=device),
        transitions=torch.zeros(count, dtype=torch.long, device=device),
        distance=torch.zeros(count, device=device),
        requested_frame=starts.clone(),
        end_reason=["not_started"] * count,
    )


def _record_positions(mdp: Any, record: Mapping[str, torch.Tensor]) -> tuple[torch.Tensor, ...]:
    state: tuple[torch.Tensor, ...] = mdp.codec.unflatten(record["s"])
    return state


def _finalize_rows(
    chunk: _ChunkState,
    rows: torch.Tensor,
    off: torch.Tensor,
    positions: torch.Tensor,
    data: EvaluationData,
    clip_ids: torch.Tensor,
    requested: torch.Tensor,
    hard: torch.Tensor,
    env_done: torch.Tensor,
) -> None:
    if rows.numel() == 0:
        return
    last = chunk.starts + chunk.lengths - 1
    at_end = requested >= last
    reference_final = data.reference_position.to(positions.device)[last, :2]
    distance = (positions[:, :2] - reference_final).norm(dim=-1)
    completed = at_end & ~off & (distance < GOAL_RADIUS_METRES)
    chunk.finished[rows] = at_end[rows]
    chunk.failed[rows] = ~completed[rows]
    chunk.distance[rows] = distance[rows]
    chunk.lost[rows] = off[rows]
    for row in rows.tolist():
        if bool(at_end[row]):
            chunk.end_reason[row] = "clip_end"
        elif bool(hard[row]):
            chunk.end_reason[row] = "hard_termination"
        elif bool(env_done[row]):
            chunk.end_reason[row] = "timeout"
        else:
            chunk.end_reason[row] = "requested_frame_limit"
    chunk.active[rows] = False


@torch.no_grad()
def evaluate_clock(
    env: Any,
    policy: EvaluationPolicy,
    *,
    data: EvaluationData | None = None,
) -> dict[str, Any]:
    """Play each held-out clip once and return official crossing JSON data.

    The landing state is always read from transition ``s1``. This is essential
    because UniLab publishes the post-autoreset state under ``STATE_KEY`` on the
    same step that a clip ends.
    """
    data = evaluation_data_from_env(env) if data is None else data
    if data.split != "test":
        raise ValueError("official evaluation only accepts the held-out test split")
    if not hasattr(env, "reset_to_frames"):
        raise TypeError("clock evaluation requires public reset_to_frames support")
    mdp = env.supermimic_mdp
    device = torch.device(env.device)
    num_clips = len(data.names)
    num_envs = int(env.num_envs)
    if num_envs <= 0:
        raise ValueError("environment must contain at least one row")

    per_clip: dict[str, dict[str, Any]] = {}
    for lo in range(0, num_clips, num_envs):
        valid_count = min(num_envs, num_clips - lo)
        valid_ids = torch.arange(lo, lo + valid_count, dtype=torch.long, device=device)
        clip_ids = torch.cat((valid_ids, valid_ids[:1].expand(num_envs - valid_count)))
        chunk = _new_chunk(data, clip_ids, valid_count, device)
        state = _reset_to_variant(
            env,
            chunk.starts,
            clip_ids,
            variant_count=data.terrain_boxes.shape[1],
        )
        record = state.info[STATE_KEY]
        if not torch.equal(record["f"].to(device), chunk.starts):
            raise RuntimeError("environment did not reset to the requested clip-first frames")
        policy.restart(record)

        initial = _record_positions(mdp, record)
        initial_off = _official_off_feet(mdp, initial, chunk.starts)
        chunk.strayed |= chunk.active & initial_off
        chunk.lost.copy_(initial_off)
        chunk.crossings.update(initial[0][..., :2], chunk.active)

        max_transitions = int((chunk.lengths - 1).max().item())
        for _ in range(max_transitions):
            if not bool(chunk.active.any()):
                break
            current = state.info[STATE_KEY]
            expected = chunk.starts + chunk.transitions
            current_frames = current["f"].to(device)
            if not torch.equal(current_frames[chunk.active], expected[chunk.active]):
                raise RuntimeError("active evaluation row left its requested clip/frame")
            actions = policy.act(current)
            state = env.step(actions)
            transition = state.info.get(TRANSITION_KEY)
            if transition is None:
                raise ValueError("environment step did not publish the pre-autoreset transition")
            transition_frames = transition.get("f")
            if transition_frames is None:
                raise ValueError("transition must publish the requested pre-step frame")
            transition_frames = transition_frames.to(device)
            if not torch.equal(transition_frames[chunk.active], expected[chunk.active]):
                raise RuntimeError("transition frame does not match the requested rollout frame")

            step_active = chunk.active.clone()
            landing = mdp.codec.unflatten(transition["s1"])
            requested = torch.minimum(transition_frames + 1, chunk.starts + chunk.lengths - 1)
            off = _official_off_feet(mdp, landing, requested)
            chunk.crossings.update(landing[0][..., :2], step_active)
            chunk.strayed |= step_active & off
            chunk.lost.copy_(torch.where(step_active, off, chunk.lost))
            chunk.returns += torch.where(step_active, transition["r"].to(device), 0.0)
            chunk.transitions += step_active
            chunk.requested_frame.copy_(torch.where(step_active, requested, chunk.requested_frame))

            env_done = transition["done"].to(device).bool()
            hard = transition.get("term", torch.zeros_like(env_done)).to(device).bool()
            reached = requested >= chunk.starts + chunk.lengths - 1
            ending = step_active & (env_done | reached)
            rows = ending.nonzero().flatten()
            _finalize_rows(
                chunk,
                rows,
                off,
                landing[0],
                data,
                clip_ids,
                requested,
                hard,
                env_done,
            )

        remaining = chunk.active.nonzero().flatten()
        if remaining.numel():
            chunk.failed[remaining] = True
            chunk.end_reason = [
                "transition_limit" if index in remaining.tolist() else reason
                for index, reason in enumerate(chunk.end_reason)
            ]
            chunk.active[remaining] = False

        success = crossed_all_on_feet(
            chunk.crossings.crossed,
            chunk.crossings.count,
            ~chunk.lost,
        )
        for row, clip in enumerate(valid_ids.tolist()):
            name = data.names[clip]
            per_clip[name] = {
                "failed": bool(chunk.failed[row].item()),
                "finished": bool(chunk.finished[row].item()),
                "strayed": bool(chunk.strayed[row].item()),
                "lost": bool(chunk.lost[row].item()),
                "on_feet": bool((~chunk.lost[row]).item()),
                "end_reason": chunk.end_reason[row],
                "distance": float(chunk.distance[row].item()),
                "requested_frame": int(chunk.requested_frame[row].item()),
                "requested_clip_frame": int(
                    (chunk.requested_frame[row] - chunk.starts[row]).item()
                ),
                "first_frame": int(chunk.starts[row].item()),
                "last_frame": int((chunk.starts[row] + chunk.lengths[row] - 1).item()),
                "transitions": int(chunk.transitions[row].item()),
                "full_transitions": int((chunk.lengths[row] - 1).item()),
                "return": float(chunk.returns[row].item()),
                "obstacles": int(chunk.crossings.count[row].item()),
                "crossed": int(chunk.crossings.crossed[row].item()),
                "crossed_mask": int(chunk.crossings.crossed_mask[row].item()),
                "crossed_all": bool(
                    chunk.crossings.count[row].item() > 0
                    and chunk.crossings.crossed[row].item() == chunk.crossings.count[row].item()
                ),
                "crossed_all_on_feet": bool(success[row].item()),
            }

    obstacle_rows = [row for row in per_clip.values() if row["obstacles"] > 0]
    return {
        "mode": "clock",
        "interface": "vision",
        "vision_policy_fraction": 1.0,
        "split": "test",
        "variant": OFFICIAL_VARIANT,
        "num_clips": num_clips,
        "clips_with_obstacles": len(obstacle_rows),
        "crossed_all": sum(row["crossed"] == row["obstacles"] for row in obstacle_rows),
        "crossed_all_on_feet": sum(row["crossed_all_on_feet"] for row in obstacle_rows),
        "failed": sum(row["failed"] for row in per_clip.values()),
        "lost": sum(row["lost"] for row in per_clip.values()),
        "per_clip": per_clip,
    }


def evaluate_commander(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """Fail closed until robot-progress steering exists in the public MDP contract."""
    del args, kwargs
    raise CommanderUnsupportedError(
        "commander evaluation is unavailable: the current public MDP contract cannot replace "
        "direction commands and advance the scoring reference by robot progress without mutating "
        "task internals; refusing to report clock results as commander results"
    )


__all__ = [
    "CROSSING_BEYOND_METRES",
    "CROSSING_GAP_SECONDS",
    "CommanderUnsupportedError",
    "EvaluationData",
    "EvaluationPolicy",
    "GOAL_RADIUS_METRES",
    "OFFICIAL_VARIANT",
    "evaluate_clock",
    "evaluate_commander",
    "evaluation_data_from_env",
]
