"""RayCamera environment factories with configurable environment counts."""

from __future__ import annotations

import os
from pathlib import Path

from .unilab_env import build_visual_env_from_hydra


def _root(name: str, default: str) -> Path:
    return Path(os.environ.get(name, default)).expanduser().resolve()


def _build(terrain_dir: Path, motion_library: Path, *, num_envs: int, eval_mode: bool):
    assets = _root("SVM_ASSET_ROOT", "/home/csy/svm-assets") / "parkour_g1"
    return build_visual_env_from_hydra(
        terrain_dir,
        motion_library,
        assets / "scene_parkour_g1_boxes.xml",
        assets / "parkour_g1.xml",
        num_envs=num_envs,
        backend="mjwarp",
        write_geom_sizes=True,
        ray_camera=True,
        eval_mode=eval_mode,
    )


def build_php5_ray_env(*, num_envs: int = 4096):
    data = _root("SVM_DATA_ROOT", "/home/csy/svm-data-extracted") / "php5"
    return _build(
        data / "php_g1_npz_split" / "train",
        data / "php_g1_train.pt",
        num_envs=num_envs,
        eval_mode=False,
    )


def build_php5_ray_eval_env(*, num_envs: int = 30):
    data = _root("SVM_DATA_ROOT", "/home/csy/svm-data-extracted") / "php5"
    return _build(
        data / "php_g1_npz_split" / "test",
        data / "php_g1_test.pt",
        num_envs=num_envs,
        eval_mode=True,
    )


def build_parkour16_ray_env(*, num_envs: int = 4096):
    data = _root("SVM_DATA_ROOT", "/home/csy/svm-data-extracted") / "parkour16"
    return _build(
        data / "php_stage6_split" / "train",
        data / "parkour16_g1_train.pt",
        num_envs=num_envs,
        eval_mode=False,
    )


def build_parkour16_ray_eval_env(*, num_envs: int = 296):
    data = _root("SVM_DATA_ROOT", "/home/csy/svm-data-extracted") / "parkour16"
    return _build(
        data / "php_stage6_split" / "test",
        data / "parkour16_g1_test.pt",
        num_envs=num_envs,
        eval_mode=True,
    )
