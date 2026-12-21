"""Locate the G1 models shipped inside the application package."""

from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
G1_MODEL_DIR = PACKAGE_ROOT / "assets" / "robots" / "g1"
DEFAULT_SCENE = G1_MODEL_DIR / "scene_supermimic.xml"
DEFAULT_MODEL = G1_MODEL_DIR / "supermimic.xml"
DEFAULT_PARKOUR_SCENE = G1_MODEL_DIR / "scene_parkour_g1_boxes.xml"
DEFAULT_PARKOUR_MODEL = G1_MODEL_DIR / "parkour_g1.xml"
_REPOSITORY_MODEL_ROOT = "tasks/src/unisupermimic_g1/assets/robots/g1"


def _resolve_default(value: str, packaged: Path) -> str:
    normalized = value.replace("\\", "/")
    repository_path = f"{_REPOSITORY_MODEL_ROOT}/{packaged.name}"
    if normalized == repository_path or normalized.endswith(f"/{repository_path}"):
        return str(packaged)
    return value


def resolve_scene_path(value: str) -> str:
    """Resolve the default scene from a checkout to its installed package copy."""
    return _resolve_default(value, DEFAULT_SCENE)


def resolve_mjcf_path(value: str) -> str:
    """Resolve the default robot model from a checkout to its installed package copy."""
    return _resolve_default(value, DEFAULT_MODEL)


def resolve_visual_scene_path(value: str) -> str:
    """Resolve the packaged visual scene when a config carries its checkout path."""
    return _resolve_default(value, DEFAULT_PARKOUR_SCENE)


def resolve_visual_mjcf_path(value: str) -> str:
    """Resolve the packaged visual robot when a config carries its checkout path."""
    return _resolve_default(value, DEFAULT_PARKOUR_MODEL)
