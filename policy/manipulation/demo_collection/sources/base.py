"""DemoSource ABC, episode HDF5 writer/stamper and manifest writer.

``write_episode_hdf5(path, obs, actions, data_source, success, predicate_version, camera_keys)`` writes
``data/<episode_key>/{obs/*, actions}`` with ``attrs["data_source"]`` on the episode group and refuses an
unknown ``data_source``.  ``h5py`` is imported lazily; a fake backend can be injected through ``open_h5``
(``open_h5(path, mode) -> file-like``) so pure-python tests run without h5py.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from policy.manipulation.datasets.schema import (
    DATA_SOURCES,
    DatasetManifest,
    save_manifest,
)

_CONFIG_PATH = Path(__file__).with_name("config.yaml")
DEFAULT_EPISODE_KEY = "demo_0"

OpenH5 = Callable[[Path, str], Any]


def load_sources_config() -> dict[str, Any]:
    with _CONFIG_PATH.open() as f:
        return yaml.safe_load(f) or {}


def validate_data_source(data_source: str) -> str:
    """Return ``data_source`` if known, else raise ``ValueError`` refusing it."""
    if data_source not in DATA_SOURCES:
        raise ValueError(f"unknown data_source {data_source!r}; expected one of {list(DATA_SOURCES)}")
    return data_source


def default_open_h5(path: str | Path, mode: str) -> Any:
    """Lazy h5py opener (only imported when actually writing a real HDF5 file)."""
    import h5py

    return h5py.File(path, mode)


def _resolve_open_h5(open_h5: OpenH5 | None) -> OpenH5:
    return default_open_h5 if open_h5 is None else open_h5


def _get_or_create_group(parent: Any, name: str) -> Any:
    if name in parent:
        return parent[name]
    return parent.create_group(name)


def write_episode_hdf5(
    path: str | Path,
    obs: Mapping[str, Any],
    actions: Any,
    data_source: str,
    success: bool,
    predicate_version: str,
    camera_keys: list[str] | tuple[str, ...],
    *,
    episode_key: str = DEFAULT_EPISODE_KEY,
    open_h5: OpenH5 | None = None,
) -> dict[str, Any]:
    """Write one episode group into an HDF5 dataset file (pure-python logic; h5py lazy/fake-injectable).

    Refuses unknown ``data_source`` and writes ``attrs["data_source"]`` on the episode group.
    """
    validate_data_source(data_source)
    if not isinstance(success, bool):
        raise ValueError(f"success must be a bool, got {success!r}")
    if not isinstance(predicate_version, str) or not predicate_version.strip():
        raise ValueError("predicate_version must be a non-empty string")
    actions_arr = np.asarray(actions)
    if actions_arr.ndim < 1 or actions_arr.shape[0] < 1:
        raise ValueError(f"actions must be a non-empty array, got shape {actions_arr.shape}")

    opener = _resolve_open_h5(open_h5)
    with opener(Path(path), "a") as f:
        data = _get_or_create_group(f, "data")
        episode = _get_or_create_group(data, episode_key)
        episode.attrs["data_source"] = data_source
        episode.attrs["success"] = bool(success)
        episode.attrs["predicate_version"] = predicate_version
        episode.attrs["camera_keys"] = list(camera_keys)
        if "obs" in episode:
            del episode["obs"]
        obs_group = episode.create_group("obs")
        obs_shapes: dict[str, list[int]] = {}
        for key, value in obs.items():
            arr = np.asarray(value)
            obs_group.create_dataset(key, data=arr)
            obs_shapes[key] = list(arr.shape)
        if "actions" in episode:
            del episode["actions"]
        episode.create_dataset("actions", data=actions_arr)
    return {
        "path": str(path),
        "episode_key": episode_key,
        "data_source": data_source,
        "success": bool(success),
        "predicate_version": predicate_version,
        "camera_keys": list(camera_keys),
        "actions_shape": list(actions_arr.shape),
        "obs_shapes": obs_shapes,
    }


def stamp_episode_data_source(
    path: str | Path,
    data_source: str,
    predicate_version: str,
    *,
    open_h5: OpenH5 | None = None,
) -> int:
    """Stamp ``attrs["data_source"]``/``predicate_version`` on every episode under ``data/``.

    Used after an external recorder (scripted/Arena Mimic) has written its own HDF5 so every episode
    carries the required ``data_source`` attr.  Returns the number of episodes stamped.
    """
    validate_data_source(data_source)
    path = Path(path)
    if not path.exists():
        return 0
    opener = _resolve_open_h5(open_h5)
    count = 0
    with opener(path, "a") as f:
        if "data" not in f:
            return 0
        data = f["data"]
        for key in list(data.keys()):
            episode = data[key]
            if not hasattr(episode, "attrs"):
                continue
            episode.attrs["data_source"] = data_source
            episode.attrs["predicate_version"] = predicate_version
            count += 1
    return count


def write_dataset_manifest(
    out_dir: str | Path,
    *,
    data_source: str,
    skill: str,
    task: str,
    n_episodes: int,
    predicate_version: str | None = None,
    suffix: str = "",
    camera_keys: list[str] | tuple[str, ...] | None = None,
    image_shape: list[int] | tuple[int, ...] | None = None,
    obs_dim: int | None = None,
    created_with: str | None = None,
) -> Path:
    """Write and validate the dataset manifest (shared defaults from ``sources/config.yaml``)."""
    validate_data_source(data_source)
    cfg = load_sources_config()
    defaults = cfg.get("manifest", {})
    predicate_version = predicate_version or defaults.get("predicate_version", "pick_place_strict_v1")
    manifest = DatasetManifest.from_dict(
        {
            "data_source": data_source,
            "skill": skill,
            "task": task,
            "n_episodes": int(n_episodes),
            "camera_keys": list(
                defaults.get("camera_keys", []) if camera_keys is None else camera_keys
            ),
            "image_shape": list(
                defaults.get("image_shape", []) if image_shape is None else image_shape
            ),
            "fps": defaults.get("fps", 20),
            "action_dim": defaults.get("action_dim", 7),
            "obs_dim": defaults.get("obs_dim", 70) if obs_dim is None else int(obs_dim),
            "success_only": bool(defaults.get("success_only", True)),
            "predicate_version": predicate_version,
            "created_with": str(
                defaults.get("created_with", "UNSPECIFIED_COMMIT")
                if created_with is None
                else created_with
            ),
        }
    )
    out = Path(out_dir)
    name = f"manifest{suffix}.yaml" if suffix else "manifest.yaml"
    path = out / name
    save_manifest(path, manifest)
    return path


def task_id_for_skill(skill: str) -> str:
    tasks = load_sources_config().get("tasks", {})
    if skill not in tasks:
        raise ValueError(f"no task id configured for skill {skill!r}; known: {sorted(tasks)}")
    return str(tasks[skill])


def format_cli_flags(flags: Mapping[str, Any] | None) -> list[str]:
    """Deterministically format a flag mapping (None -> presence flag) as argv tokens."""
    if not flags:
        return []
    argv: list[str] = []
    for key in sorted(flags):
        value = flags[key]
        if value is None:
            argv.append(f"--{key}")
        elif isinstance(value, bool):
            argv.append(f"--{key}={'true' if value else 'false'}")
        elif isinstance(value, (list, tuple)):
            argv.append(f"--{key}")
            argv.extend(str(item) for item in value)
        else:
            argv.append(f"--{key}={value}")
    return argv


def run_argv(argv: list[str], runner: Callable[..., Any] | None = None) -> Any:
    """Execute an argv with an injected runner, else lazy-subprocess (check=True)."""
    if runner is not None:
        return runner(argv)
    import subprocess

    return subprocess.run(argv, check=True)


class DemoSource(ABC):
    """Abstract demo source: ``name``, ``data_source`` and ``collect(skill, n, seed, out_dir)``."""

    name: str = ""
    data_source: str = ""

    def __init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError(f"{type(self).__name__} must define a non-empty name")
        validate_data_source(self.data_source)

    @abstractmethod
    def collect(self, skill: str, n: int, seed: int, out_dir: str | Path, **kwargs: Any) -> dict[str, Any]:
        """Collect demos and write episode HDF5 attrs + manifest; return a summary dict."""

    def describe(self) -> dict[str, Any]:
        return {"name": self.name, "data_source": self.data_source}
