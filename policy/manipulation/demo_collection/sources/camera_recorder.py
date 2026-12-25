"""Success-path camera recorder spec (pure logic; h5py lazy/injectable).

Records the selected arm wrist RGB-D (size from policy_camera.yaml unless overridden) and keeps
frames only for SUCCESSFUL episodes (success gate: unsuccessful episodes are discarded on ``finalize``).
Shape/dtype validation happens per frame; frames stack to ``(T, H, W, C)`` and are written under
``data/<episode_key>/camera_obs/<camera_key>``.

LABEL: camera observations on SUCCESSFUL episodes are UNPROVEN until a GPU run (only a failed-episode
diagnostic HDF5 was measured, docs/arena_spike/q5/REPORT.md).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from policy.manipulation.demo_collection.sources.base import (
    default_open_h5,
    validate_data_source,
)

_CONFIG_PATH = Path(__file__).with_name("camera_recorder.yaml")


@dataclass(frozen=True)
class CameraFrameSpec:
    key: str
    shape: tuple[int, int, int]
    dtype: str


def load_camera_config(config_path: str | Path | None = None) -> dict[str, Any]:
    path = _CONFIG_PATH if config_path is None else Path(config_path)
    with path.open() as f:
        cfg = yaml.safe_load(f) or {}
    if not isinstance(cfg, dict):
        raise ValueError(f"camera recorder config {path} must be a mapping")
    return cfg


def load_camera_specs(
    *,
    resolution: int | None = None,
    config_path: str | Path | None = None,
) -> dict[str, CameraFrameSpec]:
    """Build per-camera frame specs from config; ``resolution`` overrides the config default."""
    cfg = load_camera_config(config_path)
    if resolution is None:
        from policy.manipulation.datasets.obs_spec import selected_camera_resolution
        raw = cfg.get("resolution", "selected")
        res = selected_camera_resolution() if raw in (None, "selected", "camera") else int(raw)
    else:
        res = int(resolution)
    if res <= 0:
        raise ValueError(f"camera resolution must be positive, got {res}")
    cameras = cfg.get("cameras")
    if not isinstance(cameras, Mapping) or not cameras:
        raise ValueError("camera recorder config must define a non-empty 'cameras' mapping")
    specs: dict[str, CameraFrameSpec] = {}
    for key, entry in cameras.items():
        if not isinstance(entry, Mapping) or "channels" not in entry or "dtype" not in entry:
            raise ValueError(f"camera {key!r} must define 'channels' and 'dtype'")
        channels = int(entry["channels"])
        if channels < 1:
            raise ValueError(f"camera {key!r} channels must be positive, got {channels}")
        specs[str(key)] = CameraFrameSpec(
            key=str(key),
            shape=(res, res, channels),
            dtype=str(entry["dtype"]),
        )
    return specs


class SuccessPathCameraRecorder:
    """Buffers camera frames for one episode and emits them only when the episode succeeded."""

    def __init__(
        self,
        *,
        config_path: str | Path | None = None,
        resolution: int | None = None,
        max_buffer_frames: int | None = None,
    ) -> None:
        self._cfg = load_camera_config(config_path)
        self.specs = load_camera_specs(resolution=resolution, config_path=config_path)
        limit = self._cfg.get("max_buffer_frames", 2000) if max_buffer_frames is None else max_buffer_frames
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError(f"max_buffer_frames must be a positive int, got {limit!r}")
        self.max_buffer_frames = limit
        self.success_only = bool(self._cfg.get("success_only", True))
        self._frames: dict[str, list[np.ndarray]] = {}
        self._active = False
        self._success = False

    @property
    def active(self) -> bool:
        return self._active

    @property
    def buffered_frames(self) -> int:
        if not self._frames:
            return 0
        return len(next(iter(self._frames.values())))

    def begin_episode(self) -> None:
        self._frames = {key: [] for key in self.specs}
        self._active = True
        self._success = False

    def add_frame(self, frame: Mapping[str, Any]) -> None:
        """Validate and buffer one frame containing every configured camera key."""
        if not self._active:
            raise RuntimeError("no active episode; call begin_episode() first")
        if not isinstance(frame, Mapping):
            raise ValueError(f"frame must be a mapping, got {type(frame).__name__}")
        provided = set(frame)
        expected = set(self.specs)
        missing = sorted(expected - provided)
        extra = sorted(provided - expected)
        if missing or extra:
            raise ValueError(f"frame camera keys mismatch: missing={missing}, extra={extra}")
        if self.buffered_frames >= self.max_buffer_frames:
            raise ValueError(
                f"camera buffer overflow: max_buffer_frames={self.max_buffer_frames} reached"
            )
        validated: dict[str, np.ndarray] = {}
        for key, spec in self.specs.items():
            arr = np.asarray(frame[key])
            if tuple(arr.shape) != spec.shape:
                raise ValueError(
                    f"camera {key!r} frame shape {tuple(arr.shape)} != expected {spec.shape}"
                )
            if arr.dtype != np.dtype(spec.dtype):
                raise ValueError(f"camera {key!r} frame dtype {arr.dtype} != expected {np.dtype(spec.dtype)}")
            if np.issubdtype(arr.dtype, np.floating) and not np.all(np.isfinite(arr)):
                raise ValueError(f"camera {key!r} frame has non-finite values")
            validated[key] = arr.copy()
        for key, arr in validated.items():
            self._frames[key].append(arr)

    def mark_success(self, success: bool) -> None:
        if not self._active:
            raise RuntimeError("no active episode; call begin_episode() first")
        if not isinstance(success, bool):
            raise ValueError(f"success must be a bool, got {success!r}")
        self._success = success

    def finalize(self) -> dict[str, np.ndarray] | None:
        """End the episode: return stacked frames on success, else drop them and return ``None``."""
        if not self._active:
            raise RuntimeError("no active episode; call begin_episode() first")
        self._active = False
        frames = self._frames
        self._frames = {}
        if self.success_only and not self._success:
            return None
        if not frames:
            return None
        stacked: dict[str, np.ndarray] = {}
        for key, spec in self.specs.items():
            if not frames[key]:
                return None
            stacked[key] = np.stack(frames[key], axis=0)
            if stacked[key].shape[1:] != spec.shape:
                raise ValueError(
                    f"camera {key!r} stacked shape {stacked[key].shape} != expected (T, {spec.shape})"
                )
        return stacked

    def discard(self) -> None:
        self._active = False
        self._frames = {}
        self._success = False


def _get_or_create_group(parent: Any, name: str) -> Any:
    if name in parent:
        return parent[name]
    return parent.create_group(name)


def write_camera_frames_to_hdf5(
    path: str | Path,
    episode_key: str,
    frames: Mapping[str, Any],
    *,
    open_h5: Callable[[Path, str], Any] | None = None,
    config_path: str | Path | None = None,
    resolution: int | None = None,
) -> dict[str, Any]:
    """Write stacked ``(T,H,W,C)`` frames under ``data/<episode_key>/camera_obs/<key>``.

    Validates keys/shapes/dtypes against the configured camera specs; h5py imported lazily unless
    ``open_h5`` is injected.
    """
    specs = load_camera_specs(resolution=resolution, config_path=config_path)
    if not isinstance(frames, Mapping) or not frames:
        raise ValueError("frames must be a non-empty mapping of camera key -> (T,H,W,C) array")
    unknown = sorted(set(frames) - set(specs))
    if unknown:
        raise ValueError(f"unknown camera key(s) {unknown}; expected subset of {sorted(specs)}")
    stacks: dict[str, np.ndarray] = {}
    lengths = set()
    for key, value in frames.items():
        arr = np.asarray(value)
        spec = specs[key]
        if arr.ndim != 4 or arr.shape[0] < 1:
            raise ValueError(f"camera {key!r} frames must have shape (T,H,W,C) with T>=1, got {arr.shape}")
        if tuple(arr.shape[1:]) != spec.shape:
            raise ValueError(
                f"camera {key!r} frame tail shape {tuple(arr.shape[1:])} != expected {spec.shape}"
            )
        if arr.dtype != np.dtype(spec.dtype):
            raise ValueError(f"camera {key!r} frames dtype {arr.dtype} != expected {np.dtype(spec.dtype)}")
        lengths.add(arr.shape[0])
        stacks[key] = arr
    if len(lengths) != 1:
        raise ValueError(f"camera frame lengths differ across keys: {sorted(lengths)}")
    opener = default_open_h5 if open_h5 is None else open_h5
    with opener(Path(path), "a") as f:
        data = _get_or_create_group(f, "data")
        episode = _get_or_create_group(data, episode_key)
        camera_group = _get_or_create_group(episode, "camera_obs")
        for key, arr in stacks.items():
            if key in camera_group:
                del camera_group[key]
            camera_group.create_dataset(key, data=arr)
        episode.attrs["camera_keys"] = list(stacks.keys())
    return {
        "path": str(path),
        "episode_key": episode_key,
        "camera_shapes": {key: list(arr.shape) for key, arr in stacks.items()},
    }


__all__ = [
    "CameraFrameSpec",
    "SuccessPathCameraRecorder",
    "load_camera_config",
    "load_camera_specs",
    "validate_data_source",
    "write_camera_frames_to_hdf5",
]
