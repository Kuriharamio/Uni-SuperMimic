from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch
from unisupermimic_parkour.evaluation import (
    CommanderUnsupportedError,
    EvaluationData,
    evaluate_clock,
    evaluate_commander,
)
from unisupermimic_parkour.terrain.boxes import padding_boxes

from unisupermimic.contracts import STATE_KEY, TRANSITION_KEY


class _Codec:
    action_dim = 1

    def unflatten(self, value: torch.Tensor) -> tuple[torch.Tensor, ...]:
        batch = value.shape[0]
        empty = value.new_zeros(batch, 1)
        return (
            value[:, :3],
            value[:, 3:12].reshape(batch, 3, 3),
            empty,
            empty,
            empty,
            empty,
        )


class _Motion:
    def __init__(self, data: EvaluationData) -> None:
        self.position = data.reference_position
        rotation = torch.eye(3).repeat(self.position.shape[0], 1, 1)
        rotation[:, 2, 2] = data.reference_rotation_zz
        self.rotation = rotation

    def ref_state(self, frames: torch.Tensor) -> tuple[torch.Tensor, ...]:
        empty = self.position.new_zeros(*frames.shape, 1)
        return (
            self.position[frames],
            self.rotation[frames],
            empty,
            empty,
            empty,
            empty,
        )


@dataclass
class _State:
    info: dict[str, object]


class _FakeEnv:
    def __init__(self, data: EvaluationData) -> None:
        self.device = torch.device("cpu")
        self.num_envs = 2
        tracking = SimpleNamespace(
            motion=_Motion(data), cfg=SimpleNamespace(term_height=0.2, term_tilt=0.2)
        )
        self.supermimic_mdp = SimpleNamespace(codec=_Codec(), tracking_mdp=tracking)
        self.parkour_evaluation_data = data
        self.frames = torch.zeros(self.num_envs, dtype=torch.long)
        self.clip_ids = torch.zeros(self.num_envs, dtype=torch.long)
        self.terrain_ids = torch.zeros(self.num_envs, dtype=torch.long)
        self.state: _State | None = None

    def _flat_state(self, frames: torch.Tensor, *, landing: bool = False) -> torch.Tensor:
        position = self.parkour_evaluation_data.reference_position[frames].clone()
        # The final clip crosses its obstacle but falls on its terminal landing state.
        final_clip_last = int(
            (
                self.parkour_evaluation_data.starts[-1]
                + self.parkour_evaluation_data.lengths[-1]
                - 1
            ).item()
        )
        if landing:
            position[frames == final_clip_last, 2] = 0.0
        rotation = torch.eye(3).repeat(frames.numel(), 1, 1).flatten(1)
        return torch.cat((position, rotation), dim=-1)

    def _current(self) -> _State:
        return _State(
            {
                STATE_KEY: {
                    "s": self._flat_state(self.frames),
                    "f": self.frames.clone(),
                    "terrain_id": self.terrain_ids.clone(),
                }
            }
        )

    def reset_to_frames(
        self, frames: torch.Tensor, env_ids: torch.Tensor | None = None
    ) -> tuple[dict[str, torch.Tensor], dict[str, object]]:
        assert env_ids is not None
        self.frames[env_ids] = frames
        ends = self.parkour_evaluation_data.starts + self.parkour_evaluation_data.lengths
        self.clip_ids[env_ids] = torch.bucketize(frames, ends, right=True)
        variants = self.parkour_evaluation_data.terrain_boxes.shape[1]
        self.terrain_ids[env_ids] = self.clip_ids[env_ids] * variants + 8
        self.state = self._current()
        return {}, self.state.info

    def step(self, actions: torch.Tensor) -> _State:
        assert actions.shape == (self.num_envs, 1)
        before = self.frames.clone()
        last = (
            self.parkour_evaluation_data.starts[self.clip_ids]
            + self.parkour_evaluation_data.lengths[self.clip_ids]
            - 1
        )
        landing_frames = torch.minimum(before + 1, last)
        s1 = self._flat_state(landing_frames, landing=True)
        reference_z = self.parkour_evaluation_data.reference_position[landing_frames, 2]
        term = (s1[:, 2] - reference_z).abs() > 0.2
        done = term | (landing_frames >= last)
        transition = {
            "s1": s1,
            "f": before,
            "r": torch.ones(self.num_envs),
            "term": term,
            "done": done,
        }
        self.frames.copy_(landing_frames)
        current = self._current()
        # Prove the evaluator consumes terminal s1, not the post-autoreset state.
        current_record = current.info[STATE_KEY]
        assert isinstance(current_record, dict)
        current_record["s"] = torch.where(
            done[:, None], torch.full_like(current_record["s"], -100.0), current_record["s"]
        )
        current.info[TRANSITION_KEY] = transition
        self.state = current
        return current


class _ZeroPolicy:
    def restart(self, record: object) -> None:
        del record

    def act(self, record: object) -> torch.Tensor:
        del record
        return torch.zeros(2, 1)


def _data() -> EvaluationData:
    lengths = torch.tensor([5, 3, 6])
    starts = torch.tensor([0, 5, 8])
    positions = []
    for length in lengths.tolist():
        x = torch.linspace(0.0, 2.0, length)
        positions.append(torch.stack((x, torch.zeros_like(x), torch.ones_like(x)), dim=-1))
    reference = torch.cat(positions)
    boxes = padding_boxes(1).repeat(3, 9, 1, 1)
    obstacle = torch.tensor([1.0, 0.0, 0.25, 1.0, 0.0, 0.0, 0.0, 0.5, 1.0, 0.5])
    boxes[0, 8, 0] = obstacle
    boxes[2, 8, 0] = torch.tensor([0.8, 0.0, 0.25, 1.0, 0.0, 0.0, 0.0, 0.3, 1.0, 0.5])
    return EvaluationData(
        names=("crosses", "flat", "crosses_then_falls"),
        starts=starts,
        lengths=lengths,
        reference_position=reference,
        reference_rotation_zz=torch.ones(reference.shape[0]),
        terrain_boxes=boxes,
    )


def test_clock_rollout_handles_lengths_autoreset_s1_and_zero_obstacle_exclusion() -> None:
    result = evaluate_clock(_FakeEnv(_data()), _ZeroPolicy())

    assert result["num_clips"] == 3
    assert result["clips_with_obstacles"] == 2
    assert result["crossed_all"] == 2
    assert result["crossed_all_on_feet"] == 1
    assert result["lost"] == 1
    assert result["per_clip"]["flat"]["obstacles"] == 0
    assert result["per_clip"]["crosses"]["transitions"] == 4
    assert result["per_clip"]["flat"]["transitions"] == 2
    fallen = result["per_clip"]["crosses_then_falls"]
    assert fallen["crossed"] == fallen["obstacles"] == 1
    assert fallen["finished"] and fallen["lost"] and not fallen["on_feet"]
    assert fallen["end_reason"] == "clip_end"
    assert fallen["requested_frame"] == fallen["last_frame"]


def test_commander_fails_closed_instead_of_reusing_clock() -> None:
    with pytest.raises(CommanderUnsupportedError, match="refusing to report clock"):
        evaluate_commander()
