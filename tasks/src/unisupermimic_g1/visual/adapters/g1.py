"""Adapters from the existing Uni-SuperMimic G1 kinematics to visual sensors."""

from __future__ import annotations

from pathlib import Path

import torch

from unisupermimic.contracts.geometry import mat_to_quat

from ..terrain.probe import TerrainProbe


class G1BodyPose:
    """Callable body-pose bridge backed by the existing G1Kinematics implementation."""

    def __init__(self, mjcf_path: str | Path, device: str | torch.device):
        from unisupermimic_g1.kinematics import G1Kinematics

        self.kinematics = G1Kinematics(str(mjcf_path), device, tracked=())
        self.body_names = tuple(self.kinematics.body_names)

    def __call__(
        self, aux_state: torch.Tensor, joint_pos: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        positions, rotations = self.kinematics.poses(
            aux_state[..., :3],
            mat_to_quat_to_rotation(aux_state[..., 3:7]),
            joint_pos,
            all_bodies=True,
        )
        return positions, mat_to_quat(rotations)

    def selected(
        self,
        aux_state: torch.Tensor,
        joint_pos: torch.Tensor,
        body_indices: tuple[int, ...],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return only requested body poses using their FK ancestor closure."""
        positions, rotations = self.kinematics.poses_selected(
            aux_state[..., :3],
            mat_to_quat_to_rotation(aux_state[..., 3:7]),
            joint_pos,
            body_indices,
        )
        return positions, mat_to_quat(rotations)

    def to(self, device: str | torch.device) -> "G1BodyPose":
        """Move the FK tensors for a learner-side imagination copy."""
        import copy

        new = copy.copy(self)
        new.kinematics = self.kinematics.to(device)
        return new

    def body_index(self, name: str) -> int:
        try:
            return self.body_names.index(name)
        except ValueError as error:
            raise ValueError(f"G1 body {name!r} not found; available={self.body_names}") from error


def mat_to_quat_to_rotation(quat: torch.Tensor) -> torch.Tensor:
    from unisupermimic.contracts.geometry import quat_to_mat

    return quat_to_mat(quat)


def build_g1_terrain_probe(
    mjcf_path: str | Path,
    terrain_table: torch.Tensor,
    device: str | torch.device,
    reach: float = 0.25,
) -> TerrainProbe:
    """Build probe points from the G1 MJCF collision spheres/capsules."""
    import mujoco
    import numpy as np

    pose = G1BodyPose(mjcf_path, device)
    model = mujoco.MjModel.from_xml_path(str(mjcf_path))
    rows: list[int] = []
    local: list[np.ndarray] = []
    radii: list[float] = []
    for geom in range(model.ngeom):
        body_name = model.body(int(model.geom_bodyid[geom])).name
        if body_name not in pose.body_names or model.geom_contype[geom] == 0:
            continue
        kind = model.geom_type[geom]
        center, size = model.geom_pos[geom], model.geom_size[geom]
        if kind == mujoco.mjtGeom.mjGEOM_SPHERE:
            points = [center]
        elif kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
            matrix = np.zeros(9)
            mujoco.mju_quat2Mat(matrix, model.geom_quat[geom])
            axis = matrix.reshape(3, 3)[:, 2] * size[1]
            points = [center + axis, center - axis]
        else:
            continue
        row = pose.body_index(body_name)
        for point in points:
            rows.append(row)
            local.append(point.copy())
            radii.append(float(size[0]))
    if not local:
        raise ValueError("G1 MJCF has no supported collision sphere/capsule probes")
    return TerrainProbe(
        pose,
        terrain_table,
        torch.tensor(rows, dtype=torch.long, device=terrain_table.device),
        torch.tensor(np.stack(local), dtype=torch.float32, device=terrain_table.device),
        torch.tensor(radii, dtype=torch.float32, device=terrain_table.device),
        reach=reach,
    )


__all__ = ["G1BodyPose", "build_g1_terrain_probe"]
