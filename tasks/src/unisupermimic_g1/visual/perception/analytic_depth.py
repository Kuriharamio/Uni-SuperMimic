"""Pure-tensor analytic pinhole depth camera used as the faithful baseline."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

import torch
import torch.nn as nn

from unisupermimic.contracts.geometry import matvec, quat_to_mat

from .depth_noise import DepthNoise, DepthNoiseConfig, image_offset

_NO_HIT = 1.0e3
BodyPoseFn = Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]


@dataclass(frozen=True)
class DepthCameraConfig:
    """Camera intrinsics and mount parameters from the PHP student setup."""

    body_index: int = 0
    pos: tuple[float, float, float] = (0.01, 0.01, 0.44)
    pitch: float = math.radians(27.0)
    height: int = 58
    width: int = 87
    focal: tuple[float, float] = (47.464, 53.465)
    center: tuple[float, float] = (43.5, 28.0)
    near: float = 0.3
    far: float = 3.0
    sees_robot: bool = True
    noise: DepthNoiseConfig = field(default_factory=DepthNoiseConfig)


def _slab(
    origin: torch.Tensor, direction: torch.Tensor, half: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    inv = 1.0 / torch.where(direction.abs() < 1.0e-9, 1.0e-9, direction)
    first, second = (-half - origin) * inv, (half - origin) * inv
    return torch.minimum(first, second), torch.maximum(first, second)


def cast_rays_to_boxes(
    origin: torch.Tensor, directions: torch.Tensor, boxes: torch.Tensor
) -> torch.Tensor:
    """Return ray distances to the nearest yaw-only box, without a ground plane."""
    w, z = boxes[..., 3], boxes[..., 6]
    cos, sin = (w * w - z * z)[:, None], (2.0 * w * z)[:, None]
    rel = origin[:, None] - boxes[..., 0:3]
    origin_x = (cos[:, 0] * rel[..., 0] + sin[:, 0] * rel[..., 1])[:, None]
    origin_y = (-sin[:, 0] * rel[..., 0] + cos[:, 0] * rel[..., 1])[:, None]
    origin_z = rel[..., 2][:, None]
    dir_x = cos * directions[..., 0:1] + sin * directions[..., 1:2]
    dir_y = -sin * directions[..., 0:1] + cos * directions[..., 1:2]
    dir_z = directions[..., 2:3]
    half = 0.5 * boxes[..., 7:10]
    enter_x, leave_x = _slab(origin_x, dir_x, half[..., 0][:, None])
    enter_y, leave_y = _slab(origin_y, dir_y, half[..., 1][:, None])
    enter_z, leave_z = _slab(origin_z, dir_z, half[..., 2][:, None])
    enter = torch.maximum(torch.maximum(enter_x, enter_y), enter_z).clamp(min=0.0)
    leave = torch.minimum(torch.minimum(leave_x, leave_y), leave_z)
    return torch.where(leave >= enter, enter, _NO_HIT).amin(dim=-1)


def cast_rays(origin: torch.Tensor, directions: torch.Tensor, boxes: torch.Tensor) -> torch.Tensor:
    """Return ray distances to the nearest yaw-only box or ground plane."""
    to_box = cast_rays_to_boxes(origin, directions, boxes)
    down = directions[..., 2]
    to_ground = torch.where(
        down < -1.0e-6,
        (-origin[:, None, 2] / down.clamp(max=-1.0e-6)).clamp(min=0.0),
        _NO_HIT,
    )
    return torch.minimum(to_box, to_ground)


def cast_rays_at_capsules(
    origin: torch.Tensor,
    directions: torch.Tensor,
    start: torch.Tensor,
    end: torch.Tensor,
    radius: torch.Tensor,
) -> torch.Tensor:
    """Return distances to a batch of capsules, with a sphere at each endpoint."""
    ax, ay, az = [(end[..., i] - start[..., i])[:, None] for i in range(3)]
    ox, oy, oz = [(origin[:, None, i] - start[..., i])[:, None] for i in range(3)]
    dx, dy, dz = [directions[..., i : i + 1] for i in range(3)]
    radius_sq = (radius * radius)[None, None]
    axis_sq = ax * ax + ay * ay + az * az
    axis_origin = ax * ox + ay * oy + az * oz
    origin_sq = ox * ox + oy * oy + oz * oz
    axis_dir = ax * dx + ay * dy + az * dz
    origin_dir = ox * dx + oy * dy + oz * dz
    a = axis_sq - axis_dir * axis_dir
    b = axis_sq * origin_dir - axis_origin * axis_dir
    c = axis_sq * origin_sq - axis_origin * axis_origin - radius_sq * axis_sq
    discriminant = b * b - a * c
    t = (-b - discriminant.clamp(min=0.0).sqrt()) / a.clamp(min=1.0e-12)
    along = axis_origin + t * axis_dir
    on_side = (
        (discriminant >= 0.0)
        & (a > 1.0e-6 * axis_sq)
        & (t > 0.0)
        & (along > 0.0)
        & (along < axis_sq)
    )
    nearest = torch.where(on_side, t, _NO_HIT)
    end_dir = origin_dir - axis_dir
    end_sq = origin_sq - 2.0 * axis_origin + axis_sq
    for projection, distance_sq in (
        (origin_dir, origin_sq - radius_sq),
        (end_dir, end_sq - radius_sq),
    ):
        discriminant = projection * projection - distance_sq
        root = discriminant.clamp(min=0.0).sqrt()
        meets = (discriminant >= 0.0) & (root >= projection)
        nearest = torch.minimum(
            nearest, torch.where(meets, (-projection - root).clamp(min=0.0), _NO_HIT)
        )
    return nearest.amin(dim=-1)


_compiled_cast_rays = torch.compile(cast_rays)
_compiled_cast_rays_to_boxes = torch.compile(cast_rays_to_boxes)
_compiled_cast_rays_at_capsules = torch.compile(cast_rays_at_capsules)


def _cast(origin: torch.Tensor, directions: torch.Tensor, boxes: torch.Tensor) -> torch.Tensor:
    return (
        _compiled_cast_rays(origin, directions, boxes)
        if origin.is_cuda
        else cast_rays(origin, directions, boxes)
    )


def _cast_boxes(
    origin: torch.Tensor, directions: torch.Tensor, boxes: torch.Tensor
) -> torch.Tensor:
    return (
        _compiled_cast_rays_to_boxes(origin, directions, boxes)
        if origin.is_cuda
        else cast_rays_to_boxes(origin, directions, boxes)
    )


def _cast_capsules(
    origin: torch.Tensor,
    directions: torch.Tensor,
    start: torch.Tensor,
    end: torch.Tensor,
    radius: torch.Tensor,
) -> torch.Tensor:
    if origin.is_cuda:
        return _compiled_cast_rays_at_capsules(origin, directions, start, end, radius)
    return cast_rays_at_capsules(origin, directions, start, end, radius)


class AnalyticDepthCamera(nn.Module):
    """Batch analytic depth renderer independent of any simulator backend.

    ``body_pose`` returns world body positions and wxyz quaternions. It is kept
    as a callback so physics collection and imagined world-model states can use
    the same renderer without writing predictions back into the simulator.
    """

    def __init__(
        self,
        body_pose: BodyPoseFn,
        terrain_table: torch.Tensor,
        config: DepthCameraConfig | None = None,
        capsule_start: torch.Tensor | None = None,
        capsule_end: torch.Tensor | None = None,
        capsule_radius: torch.Tensor | None = None,
        capsule_body_indices: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.body_pose = body_pose
        self.config = config or DepthCameraConfig()
        cfg = self.config
        if terrain_table.ndim != 3 or terrain_table.shape[-1] != 10:
            raise ValueError(f"terrain_table must have shape (T,K,10), got {terrain_table.shape}")
        if cfg.sees_robot and (
            capsule_start is None or capsule_end is None or capsule_radius is None
        ):
            raise ValueError("sees_robot requires capsule_start, capsule_end, and capsule_radius")
        self.num_pixels = cfg.height * cfg.width
        (fx, fy), (cx, cy) = cfg.focal, cfg.center
        v, u = torch.meshgrid(
            torch.arange(cfg.height, dtype=torch.float32, device=terrain_table.device) + 0.5,
            torch.arange(cfg.width, dtype=torch.float32, device=terrain_table.device) + 0.5,
            indexing="ij",
        )
        rays = torch.stack((torch.ones_like(u), -(u - cx) / fx, -(v - cy) / fy), dim=-1).reshape(
            -1, 3
        )
        ray_cos = 1.0 / rays.norm(dim=-1)
        rays = rays * ray_cos[:, None]
        c, s = math.cos(cfg.pitch), math.sin(cfg.pitch)
        mount = torch.tensor(
            [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], device=terrain_table.device
        )
        self.register_buffer("rays", rays @ mount.T, persistent=False)
        self.register_buffer("ray_cos", ray_cos, persistent=False)
        self.register_buffer(
            "mount_pos", torch.tensor(cfg.pos, device=terrain_table.device), persistent=False
        )
        # Materialize camera constants before any learner CUDA graph capture. Creating
        # this tensor in ``forward`` performs a CPU-to-device copy that graph capture
        # rejects, even though its value and shape never change.
        self.register_buffer(
            "mount_tilt",
            torch.tensor(cfg.noise.mount_tilt, device=terrain_table.device),
            persistent=False,
        )
        self.register_buffer("terrain_table", terrain_table.to(torch.float32), persistent=False)
        if cfg.sees_robot:
            assert (
                capsule_start is not None and capsule_end is not None and capsule_radius is not None
            )
            self.register_buffer(
                "capsule_start", capsule_start.to(terrain_table.device), persistent=False
            )
            self.register_buffer(
                "capsule_end", capsule_end.to(terrain_table.device), persistent=False
            )
            self.register_buffer(
                "capsule_radius", capsule_radius.to(terrain_table.device), persistent=False
            )
            if capsule_body_indices is None:
                capsule_body_indices = torch.tensor(
                    [
                        index
                        for index in range(int(capsule_start.shape[0]) + 1)
                        if index != cfg.body_index
                    ],
                    dtype=torch.long,
                )
            if capsule_body_indices.shape != (capsule_start.shape[0],):
                raise ValueError("capsule_body_indices must name one body per capsule")
            self.register_buffer(
                "capsule_body_indices",
                capsule_body_indices.to(device=terrain_table.device, dtype=torch.long),
                persistent=False,
            )
            capsule_indices = tuple(
                int(index) for index in capsule_body_indices.detach().cpu().tolist()
            )
        else:
            capsule_indices = ()
        self._pose_indices = (int(cfg.body_index), *capsule_indices)
        self.noise = (
            DepthNoise(cfg.noise, cfg.far, (cfg.height, cfg.width)).to(terrain_table.device)
            if cfg.noise.enabled
            else None
        )

    def _body_poses(
        self, aux_state: torch.Tensor, joint_pos: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return camera pose followed by only the capsule bodies it can see."""
        selected = getattr(self.body_pose, "selected", None)
        if selected is None:
            body_pos, body_quat = self.body_pose(aux_state, joint_pos)
            camera_pos = body_pos[:, self.config.body_index]
            camera_quat = body_quat[:, self.config.body_index]
            if self.config.sees_robot:
                other_pos = body_pos[:, self.capsule_body_indices]
                other_quat = body_quat[:, self.capsule_body_indices]
            else:
                other_pos = body_pos[:, :0]
                other_quat = body_quat[:, :0]
        else:
            body_pos, body_quat = selected(aux_state, joint_pos, self._pose_indices)
            camera_pos, camera_quat = body_pos[:, 0], body_quat[:, 0]
            other_pos, other_quat = body_pos[:, 1:], body_quat[:, 1:]
        return camera_pos, camera_quat, other_pos, other_quat

    def pose(
        self, aux_state: torch.Tensor, joint_pos: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return camera world position and mounted body rotation."""
        camera_pos, camera_quat, _, _ = self._body_poses(aux_state, joint_pos)
        rotation = quat_to_mat(camera_quat)
        return camera_pos + matvec(rotation, self.mount_pos), rotation

    @torch.no_grad()
    def dynamic_box_depth(
        self, aux_state: torch.Tensor, joint_pos: torch.Tensor, terrain_ids: torch.Tensor
    ) -> torch.Tensor:
        """Render metric optical-axis depth for dynamic boxes only.

        This is the overlay plane for a static-geometry ``CameraImage`` render.
        Both inputs must describe the same nominal camera pose; mount and pixel
        noise are applied only after the two planes are composed.
        """
        origin, rotation = self.pose(aux_state, joint_pos)
        directions = self.rays @ rotation.transpose(1, 2)
        distance = _cast_boxes(origin, directions, self.terrain_table[terrain_ids])
        return (distance * self.ray_cos).clamp(self.config.near, self.config.far)

    @torch.no_grad()
    def robot_depth(self, aux_state: torch.Tensor, joint_pos: torch.Tensor) -> torch.Tensor:
        """Render metric optical-axis depth for analytic robot capsules only."""
        if not self.config.sees_robot:
            return aux_state.new_full((aux_state.shape[0], self.num_pixels), self.config.far)
        camera_pos, camera_quat, other_pos, other_quat = self._body_poses(aux_state, joint_pos)
        rotation = quat_to_mat(camera_quat)
        origin = camera_pos + matvec(rotation, self.mount_pos)
        directions = self.rays @ rotation.transpose(1, 2)
        other_rotation = quat_to_mat(other_quat)
        local_start = self.capsule_start.unsqueeze(0).expand(aux_state.shape[0], -1, -1)
        local_end = self.capsule_end.unsqueeze(0).expand(aux_state.shape[0], -1, -1)
        start = other_pos + matvec(other_rotation, local_start)
        end = other_pos + matvec(other_rotation, local_end)
        distance = _cast_capsules(origin, directions, start, end, self.capsule_radius)
        return (distance * self.ray_cos).clamp(self.config.near, self.config.far)

    @torch.no_grad()
    def hybrid_overlay_depth(
        self, aux_state: torch.Tensor, joint_pos: torch.Tensor, terrain_ids: torch.Tensor
    ) -> torch.Tensor:
        """Return the nearest analytic dynamic-box or robot-capsule z-depth."""
        return torch.minimum(
            self.dynamic_box_depth(aux_state, joint_pos, terrain_ids),
            self.robot_depth(aux_state, joint_pos),
        )

    def _metric_depth(
        self,
        aux_state: torch.Tensor,
        joint_pos: torch.Tensor,
        terrain_ids: torch.Tensor,
        episode_noise: torch.Tensor | None,
    ) -> torch.Tensor:
        """Render clamped metric depth without pixel noise or normalization."""
        camera_pos, camera_quat, other_pos, other_quat = self._body_poses(aux_state, joint_pos)
        rotation = quat_to_mat(camera_quat)
        mount_pos = self.mount_pos
        rays = self.rays
        if self.noise is not None:
            if episode_noise is None:
                raise ValueError("a noisy camera needs episode_noise")
            mount_pos = mount_pos + episode_noise[:, 0:3] * self.config.noise.mount_shift
            tilt = episode_noise[:, 3:6] * self.mount_tilt
            half = tilt * 0.5
            # XYZ Euler quaternion, matching quat_from_euler_xyz without an upstream dependency.
            cx, cy, cz = half.cos().unbind(-1)
            sx, sy, sz = half.sin().unbind(-1)
            quat = torch.stack(
                (
                    cx * cy * cz + sx * sy * sz,
                    sx * cy * cz - cx * sy * sz,
                    cx * sy * cz + sx * cy * sz,
                    cx * cy * sz - sx * sy * cz,
                ),
                -1,
            )
            rays = rays @ quat_to_mat(quat).transpose(1, 2)
        origin = camera_pos + matvec(rotation, mount_pos)
        directions = rays @ rotation.transpose(1, 2)
        distance = _cast(origin, directions, self.terrain_table[terrain_ids])
        if self.config.sees_robot:
            other_rotation = quat_to_mat(other_quat)
            local_start = self.capsule_start.unsqueeze(0).expand(aux_state.shape[0], -1, -1)
            local_end = self.capsule_end.unsqueeze(0).expand(aux_state.shape[0], -1, -1)
            start = other_pos + matvec(other_rotation, local_start)
            end = other_pos + matvec(other_rotation, local_end)
            distance = torch.minimum(
                distance,
                _cast_capsules(origin, directions, start, end, self.capsule_radius),
            )
        return (distance * self.ray_cos).clamp(self.config.near, self.config.far)

    def _normalize_depth(
        self, depth: torch.Tensor, episode_noise: torch.Tensor | None
    ) -> torch.Tensor:
        if self.noise is not None:
            assert episode_noise is not None
            depth = self.noise(
                depth.view(-1, self.config.height, self.config.width), image_offset(episode_noise)
            ).flatten(1)
        return (depth - self.config.near) / (self.config.far - self.config.near) - 0.5

    @torch.no_grad()
    def forward(
        self,
        aux_state: torch.Tensor,
        joint_pos: torch.Tensor,
        terrain_ids: torch.Tensor,
        episode_noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Render normalized optical-axis depth with shape ``(B, H*W)``."""
        return self._normalize_depth(
            self._metric_depth(aux_state, joint_pos, terrain_ids, episode_noise), episode_noise
        )

    @torch.no_grad()
    def render_suffix(
        self,
        aux_state: torch.Tensor,
        joint_pos: torch.Tensor,
        terrain_ids: torch.Tensor,
        episode_noise: torch.Tensor | None,
        start: int,
    ) -> torch.Tensor:
        """Render only ``[start:]`` while preserving full-batch depth-noise RNG semantics.

        Training routes a contiguous motion prefix and vision suffix through separate
        encoders. The motion encoder never reads depth, so its expensive ray casts can
        be skipped. Pixel noise is still drawn at the original full-batch shape: vision
        pixels and the CUDA generator position therefore exactly match a full render.
        """
        batch = aux_state.shape[0]
        if not 0 <= start <= batch:
            raise ValueError(f"start must be in [0, {batch}], got {start}")
        if joint_pos.shape[0] != batch or terrain_ids.shape != (batch,):
            raise ValueError("selected depth inputs must share one fixed batch")
        if episode_noise is not None and episode_noise.shape[0] != batch:
            raise ValueError("episode_noise must share the selected depth batch")
        if start == batch:
            if self.noise is not None:
                assert episode_noise is not None
                empty = aux_state.new_empty((0, self.config.height, self.config.width))
                self.noise.forward_suffix(empty, image_offset(episode_noise), start)
            return aux_state.new_empty((0, self.num_pixels))
        selected_noise = None if episode_noise is None else episode_noise[start:]
        depth = self._metric_depth(
            aux_state[start:], joint_pos[start:], terrain_ids[start:], selected_noise
        )
        if self.noise is not None:
            assert episode_noise is not None
            depth = self.noise.forward_suffix(
                depth.view(-1, self.config.height, self.config.width),
                image_offset(episode_noise),
                start,
            ).flatten(1)
        return (depth - self.config.near) / (self.config.far - self.config.near) - 0.5


__all__ = [
    "AnalyticDepthCamera",
    "BodyPoseFn",
    "DepthCameraConfig",
    "cast_rays",
    "cast_rays_at_capsules",
    "cast_rays_to_boxes",
]
