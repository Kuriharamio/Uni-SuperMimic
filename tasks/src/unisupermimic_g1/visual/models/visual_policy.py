"""Multi-encoder visual actor with the reference latent-BC gradient boundary."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from unisupermimic.runtime import RunningNorm


def build_mlp(input_dim: int, hidden_dims: tuple[int, ...], output_dim: int) -> nn.Sequential:
    """Build the reference ``Linear -> LayerNorm -> GELU`` MLP."""
    layers: list[nn.Module] = []
    current = input_dim
    for width in hidden_dims:
        layers.extend((nn.Linear(current, width), nn.LayerNorm(width), nn.GELU()))
        current = width
    layers.append(nn.Linear(current, output_dim))
    return nn.Sequential(*layers)


class HistoryGoalEncoder(nn.Module):
    """Encoder split into a goal-only embedding and history-aware head.

    The latent-BC branch reuses the goal embedding from the policy forward. Its
    goal inputs must therefore be non-differentiable, as they are for the
    rendered visual task.
    """

    def embed(self, goal: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def head(self, embedding: torch.Tensor, history: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def forward(self, goal: torch.Tensor, history: torch.Tensor) -> torch.Tensor:
        return self.head(self.embed(goal), history)


class DepthEncoder(HistoryGoalEncoder):
    """Encode flattened depth + command together with proprioceptive history."""

    def __init__(
        self,
        image_shape: tuple[int, int],
        command_dim: int,
        obs_dim: int,
        history_length: int,
        hidden_dims: tuple[int, ...] = (2048, 1024, 512, 256),
        latent_dim: int = 32,
        feature_dim: int = 128,
    ) -> None:
        super().__init__()
        if min(image_shape) <= 0 or command_dim <= 0 or obs_dim <= 0 or history_length <= 0:
            raise ValueError("image shape and dimensions must be positive")
        self.image_shape = image_shape
        self.num_pixels = image_shape[0] * image_shape[1]
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 16, 5, stride=2, padding=2),
            nn.ELU(inplace=True),
            nn.Conv2d(16, 32, 3, stride=2, padding=1),
            nn.ELU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.ELU(inplace=True),
            nn.Flatten(),
        )
        with torch.no_grad():
            flat = int(self.cnn(torch.zeros(1, 1, *image_shape)).shape[-1])
        self.project = nn.Linear(flat, feature_dim)
        self.mlp = build_mlp(
            feature_dim + command_dim + history_length * obs_dim, hidden_dims, latent_dim
        )

    def embed(self, goal: torch.Tensor) -> torch.Tensor:
        if goal.ndim != 2 or goal.shape[-1] < self.num_pixels:
            raise ValueError("depth goal must be (B, pixels + command)")
        image = goal[:, : self.num_pixels].reshape(-1, 1, *self.image_shape)
        feature = F.elu(self.project(self.cnn(image)))
        return torch.cat((feature, goal[:, self.num_pixels :]), dim=-1)

    def head(self, embedding: torch.Tensor, history: torch.Tensor) -> torch.Tensor:
        return self.mlp(torch.cat((embedding, history.flatten(start_dim=1)), dim=-1))


@dataclass(frozen=True)
class VisualTaskSpec:
    """One actor goal slot and its encoder constructor."""

    name: str
    goal_dim: int
    build_encoder: Callable[[int, int, tuple[int, ...], int], nn.Module]
    normalize_goal: bool = False


class MultiEncoderAE(nn.Module):
    """Route contiguous task slots through encoders and a shared action decoder."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        task_specs: list[VisualTaskSpec],
        slot_mix: Mapping[str, float],
        latent_dim: int = 32,
        hidden_dims: tuple[int, ...] = (2048, 1024, 512, 256),
        latent_bc_weight: float = 0.1,
        history_length: int = 10,
        no_sync: bool = False,
    ) -> None:
        super().__init__()
        if not task_specs:
            raise ValueError("task_specs must be non-empty")
        self.obs_dim, self.history_length, self.latent_dim = obs_dim, history_length, latent_dim
        self.latent_bc_weight = latent_bc_weight
        self.task_specs = task_specs
        self._task_names = [spec.name for spec in task_specs]
        if len(set(self._task_names)) != len(self._task_names):
            raise ValueError("task names must be unique")
        self._anchor = self._task_names[0]
        self.obs_normalizer = RunningNorm(obs_dim, no_sync=no_sync)
        self.goal_normalizers = nn.ModuleDict(
            {
                spec.name: RunningNorm(spec.goal_dim, no_sync=no_sync)
                for spec in task_specs
                if spec.normalize_goal
            }
        )
        self.encoders = nn.ModuleDict(
            {
                spec.name: spec.build_encoder(obs_dim, history_length, hidden_dims, latent_dim)
                for spec in task_specs
            }
        )
        self.decoder = build_mlp(latent_dim + history_length * obs_dim, hidden_dims, action_dim)
        self._goal_dims = [spec.goal_dim for spec in task_specs]
        self._aux_loss = torch.zeros(0)
        self.set_slot_mix(dict(slot_mix))

    @property
    def muon_modules(self) -> tuple[nn.Module, ...]:
        """Expose shared decoder and encoders to the learner's Muon optimizer."""
        return tuple(self.encoders.values()) + (self.decoder,)

    def set_slot_mix(self, slot_mix: Mapping[str, float]) -> None:
        unknown = set(slot_mix) - set(self._task_names)
        if unknown:
            raise ValueError(f"slot_mix has unknown tasks {sorted(unknown)}")
        fractions = [float(slot_mix.get(name, 0.0)) for name in self._task_names]
        if any(fraction < 0.0 for fraction in fractions) or abs(sum(fractions) - 1.0) > 1.0e-6:
            raise ValueError(f"slot_mix must be non-negative and sum to 1: {slot_mix}")
        self._slot_fractions = fractions

    def slot_ranges(self, batch_size: int) -> list[tuple[int, int]]:
        ranges: list[tuple[int, int]] = []
        offset = 0
        for index, fraction in enumerate(self._slot_fractions):
            end = (
                batch_size
                if index == len(self._slot_fractions) - 1
                else offset + int(round(batch_size * fraction))
            )
            ranges.append((offset, end))
            offset = end
        return ranges

    def _goals(self, goal: torch.Tensor | Mapping[str, torch.Tensor]) -> Mapping[str, torch.Tensor]:
        """Split a concatenated goal tensor into the task-goal mapping."""
        if not isinstance(goal, torch.Tensor):
            return goal
        expected = sum(self._goal_dims)
        if goal.ndim != 2 or goal.shape[-1] != expected:
            raise ValueError(f"goal tensor must have shape (B, {expected})")
        parts = torch.split(goal, self._goal_dims, dim=-1)
        return dict(zip(self._task_names, parts, strict=True))

    def _goal(self, name: str, goals: Mapping[str, torch.Tensor], lo: int, hi: int) -> torch.Tensor:
        goal = goals[name][lo:hi]
        return self.goal_normalizers[name](goal) if name in self.goal_normalizers else goal

    def forward(
        self, obs_hist: torch.Tensor, goal: torch.Tensor | Mapping[str, torch.Tensor]
    ) -> torch.Tensor:
        """Route a concatenated goal tensor or an explicit task-goal mapping."""
        goals = self._goals(goal)
        slots = self.slot_ranges(obs_hist.shape[0])
        history = self.obs_normalizer(obs_hist)
        outputs: list[torch.Tensor] = []
        embeddings: dict[str, torch.Tensor] = {}
        for name, (lo, hi) in zip(self._task_names, slots, strict=True):
            if lo == hi:
                continue
            if name not in goals:
                raise KeyError(f"missing goal for active task {name!r}")
            encoder = self.encoders[name]
            goal_n = self._goal(name, goals, lo, hi)
            if isinstance(encoder, HistoryGoalEncoder):
                embeddings[name] = encoder.embed(goal_n)
                outputs.append(encoder.head(embeddings[name], history[lo:hi]))
            else:
                outputs.append(encoder(goal_n))
        self._aux_loss = self._compute_aux_loss(goals, slots, history, embeddings)
        latents = torch.cat([torch.tanh(output) for output in outputs], dim=0)
        return self.decoder(torch.cat((latents, history.flatten(start_dim=1)), dim=-1))

    def _compute_aux_loss(
        self,
        goals: Mapping[str, torch.Tensor],
        slots: list[tuple[int, int]],
        history: torch.Tensor,
        embeddings: Mapping[str, torch.Tensor],
    ) -> torch.Tensor:
        loss = torch.zeros(history.shape[0], device=history.device)
        anchor_lo, anchor_hi = slots[0]
        if (
            not self.training
            or not torch.is_grad_enabled()
            or self.latent_bc_weight == 0.0
            or anchor_lo == anchor_hi
        ):
            return loss
        anchor_goal = self._goal(self._anchor, goals, 0, history.shape[0]).detach()
        anchor_encoder = self.encoders[self._anchor]
        for name, (lo, hi) in zip(self._task_names, slots, strict=True):
            if name == self._anchor or lo == hi:
                continue
            encoder = self.encoders[name]
            task_goal = self._goal(name, goals, lo, hi).detach()
            detached_history = history[lo:hi].detach()
            if isinstance(encoder, HistoryGoalEncoder):
                latent = torch.tanh(encoder.head(embeddings[name], detached_history))
            else:
                latent = torch.tanh(encoder(task_goal))
            with torch.no_grad():
                target = torch.tanh(anchor_encoder(anchor_goal[lo:hi]))
            loss[lo:hi] = self.latent_bc_weight * (latent - target).square().mean(dim=-1)
        return loss

    def auxiliary_loss(self) -> torch.Tensor:
        return self._aux_loss

    def auxiliary_stats(self) -> dict[str, torch.Tensor]:
        return {} if self._aux_loss.numel() == 0 else {"bc_loss": self._aux_loss.mean().detach()}

    @torch.no_grad()
    def update_normalizers(
        self, obs_hist: torch.Tensor, goal: torch.Tensor | Mapping[str, torch.Tensor]
    ) -> None:
        latest_obs = obs_hist if obs_hist.ndim == 2 else obs_hist[:, -1]
        self.obs_normalizer.update(latest_obs)
        goals = self._goals(goal)
        for name, (lo, hi) in zip(
            self._task_names, self.slot_ranges(obs_hist.shape[0]), strict=True
        ):
            if lo != hi and name in self.goal_normalizers:
                self.goal_normalizers[name].update(goals[name][lo:hi])


__all__ = ["DepthEncoder", "HistoryGoalEncoder", "MultiEncoderAE", "VisualTaskSpec", "build_mlp"]
