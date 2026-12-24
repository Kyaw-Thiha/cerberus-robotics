"""Dataset manifest schema (pure python) and validation.

Every collected dataset must carry a manifest with the fields in ``REQUIRED_FIELDS``.  A dataset whose
``data_source`` is missing or not one of ``DATA_SOURCES`` is rejected with ``ManifestError`` (a ``ValueError``).
No heavy imports: ``yaml`` is pure-python and installed in the CPU env.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

DATA_SOURCES: tuple[str, ...] = ("scripted", "rl_teacher", "mimic", "external", "human_teleop")

REQUIRED_FIELDS: tuple[str, ...] = (
    "data_source",
    "skill",
    "task",
    "n_episodes",
    "camera_keys",
    "image_shape",
    "fps",
    "action_dim",
    "obs_dim",
    "success_only",
    "predicate_version",
    "created_with",
)

MANIFEST_FILENAMES: tuple[str, ...] = ("manifest.yaml", "manifest.yml", "manifest.json")


class ManifestError(ValueError):
    """Raised when a dataset manifest is missing fields or has invalid values."""


def _check_str(name: str, value: Any) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ManifestError(f"manifest field {name!r} must be a non-empty string, got {value!r}")


def _check_int(name: str, value: Any, *, minimum: int) -> None:
    # bool is an int subclass; reject it explicitly.
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ManifestError(f"manifest field {name!r} must be an int >= {minimum}, got {value!r}")


def validate_manifest(data: Mapping[str, Any]) -> None:
    """Validate a raw manifest mapping; raise ``ManifestError`` with a clear message on any problem."""
    if not isinstance(data, Mapping):
        raise ManifestError(f"dataset manifest must be a mapping, got {type(data).__name__}")

    missing = [field for field in REQUIRED_FIELDS if field not in data]
    if missing:
        raise ManifestError(f"dataset manifest is missing required field(s): {missing}")

    data_source = data["data_source"]
    if data_source is None or (isinstance(data_source, str) and not data_source.strip()):
        raise ManifestError("dataset manifest is missing data_source (required to pick a collection source)")
    if data_source not in DATA_SOURCES:
        raise ManifestError(
            f"dataset manifest has unknown data_source {data_source!r}; expected one of {list(DATA_SOURCES)}"
        )

    for field in ("skill", "task", "predicate_version", "created_with"):
        _check_str(field, data[field])

    _check_int("n_episodes", data["n_episodes"], minimum=1)
    _check_int("action_dim", data["action_dim"], minimum=1)
    _check_int("obs_dim", data["obs_dim"], minimum=1)

    fps = data["fps"]
    if isinstance(fps, bool) or not isinstance(fps, (int, float)) or fps <= 0:
        raise ManifestError(f"manifest field 'fps' must be a positive number, got {fps!r}")

    if not isinstance(data["success_only"], bool):
        raise ManifestError(f"manifest field 'success_only' must be a bool, got {data['success_only']!r}")

    camera_keys = data["camera_keys"]
    if isinstance(camera_keys, str) or not isinstance(camera_keys, Sequence):
        raise ManifestError(f"manifest field 'camera_keys' must be a list of strings, got {camera_keys!r}")
    for key in camera_keys:
        _check_str("camera_keys[]", key)
        if "global" in str(key).lower():
            raise ManifestError(
                f"legacy global/front camera key {key!r} in manifest camera_keys; policy cameras are ARM-mounted "
                "only now (wrist_cam_rgb); re-record the dataset with the selected arm camera"
            )

    image_shape = data["image_shape"]
    if isinstance(image_shape, str) or not isinstance(image_shape, Sequence):
        raise ManifestError(f"manifest field 'image_shape' must be a list of ints, got {image_shape!r}")
    for dim in image_shape:
        _check_int("image_shape[]", dim, minimum=1)
    if camera_keys and len(image_shape) != 3:
        raise ManifestError(
            f"manifest field 'image_shape' must be [H, W, C] when camera_keys is non-empty, got {image_shape!r}"
        )
    if image_shape and len(image_shape) != 3:
        raise ManifestError(f"manifest field 'image_shape' must be [H, W, C] or [], got {image_shape!r}")


@dataclass(frozen=True)
class DatasetManifest:
    """Typed dataset manifest. ``from_dict`` validates before constructing."""

    data_source: str
    skill: str
    task: str
    n_episodes: int
    camera_keys: tuple[str, ...]
    image_shape: tuple[int, ...]
    fps: float
    action_dim: int
    obs_dim: int
    success_only: bool
    predicate_version: str
    created_with: str

    def __post_init__(self) -> None:
        validate_manifest(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "data_source": self.data_source,
            "skill": self.skill,
            "task": self.task,
            "n_episodes": self.n_episodes,
            "camera_keys": list(self.camera_keys),
            "image_shape": list(self.image_shape),
            "fps": self.fps,
            "action_dim": self.action_dim,
            "obs_dim": self.obs_dim,
            "success_only": self.success_only,
            "predicate_version": self.predicate_version,
            "created_with": self.created_with,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DatasetManifest:
        validate_manifest(data)
        return cls(
            data_source=str(data["data_source"]),
            skill=str(data["skill"]),
            task=str(data["task"]),
            n_episodes=int(data["n_episodes"]),
            camera_keys=tuple(str(k) for k in data["camera_keys"]),
            image_shape=tuple(int(v) for v in data["image_shape"]),
            fps=float(data["fps"]),
            action_dim=int(data["action_dim"]),
            obs_dim=int(data["obs_dim"]),
            success_only=bool(data["success_only"]),
            predicate_version=str(data["predicate_version"]),
            created_with=str(data["created_with"]),
        )


def load_manifest(path: str | Path) -> DatasetManifest:
    """Read a YAML or JSON manifest file and validate it."""
    path = Path(path)
    text = path.read_text()
    if path.suffix == ".json":
        data = json.loads(text)
    else:
        data = yaml.safe_load(text)
    return DatasetManifest.from_dict(data)


def save_manifest(path: str | Path, manifest: DatasetManifest | Mapping[str, Any]) -> None:
    """Validate then write a manifest as YAML (``.yaml``/``.yml``) or JSON (``.json``)."""
    data = manifest.to_dict() if isinstance(manifest, DatasetManifest) else dict(manifest)
    validate_manifest(data)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".json":
        path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    else:
        path.write_text(yaml.safe_dump(data, sort_keys=True))


def resolve_manifest_path(dataset_path: str | Path) -> Path | None:
    """Find a manifest beside/inside a dataset path, or return ``None`` when there is none."""
    path = Path(dataset_path)
    candidates: list[Path] = []
    if path.is_dir():
        candidates.extend(path / name for name in MANIFEST_FILENAMES)
    elif path.suffix in (".yaml", ".yml", ".json") and ("manifest" in path.name.lower()):
        candidates.append(path)
    else:
        for name in MANIFEST_FILENAMES:
            candidates.append(path.parent / f"{path.stem}.{name}")
        candidates.extend(path.parent / name for name in MANIFEST_FILENAMES)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def load_manifest_for_dataset(
    dataset_path: str | Path, manifest: Mapping[str, Any] | DatasetManifest | None = None
) -> DatasetManifest:
    """Resolve and validate a manifest for a dataset path (explicit manifest wins over on-disk lookup)."""
    if manifest is not None:
        if isinstance(manifest, DatasetManifest):
            return manifest
        return DatasetManifest.from_dict(manifest)
    path = resolve_manifest_path(dataset_path)
    if path is None:
        raise ManifestError(
            f"dataset {str(dataset_path)!r} has no manifest; a manifest with data_source in "
            f"{list(DATA_SOURCES)} is required"
        )
    return load_manifest(path)
