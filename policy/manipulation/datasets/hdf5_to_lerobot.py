"""Thin wrapper around Arena's HDF5->LeRobot converter (``convert_hdf5_to_lerobot.py``).

What exists locally (MEASURED by reading MAIN ``third_party``):
- ``third_party/IsaacLab-Arena/isaaclab_arena_gr00t/lerobot/convert_hdf5_to_lerobot.py``
  CLI: ``python convert_hdf5_to_lerobot.py --yaml_file <Gr00tDatasetConfig yaml>``.
- Config class ``isaaclab_arena_gr00t.lerobot.config.dataset_config.Gr00tDatasetConfig`` (fields
  ``data_root``, ``hdf5_name``, ``language_instruction``, ``state_name_sim``, ``action_name_sim``,
  ``pov_cam_name_sim``, joint-space yaml paths, modality template, ...).

Documented gap (docs/arena_mimic_check.md, "HDF5 -> LeRobot: options compared"):
- Arena 0.4.0's converter writes LeRobot **v2.1** metadata (``embodiments/g1/info.json:2``); LeRobot 0.7.1
  requires **v3.0** and refuses v2.1. The fallback provided here is a thin command builder for LeRobot's
  own ``convert_dataset_v21_to_v30.py`` (upstream; not vendored in this repo).
- No Go2+ARX5 ``Gr00tDatasetConfig``/joint-space/modality template ships with Arena; this wrapper builds
  the config dict with our HDF5 key defaults from ``arena_converter.yaml`` but does not invent joint maps.

Heavy imports (subprocess) happen only inside ``run_conversion``; importing this module is pure python.
"""

from __future__ import annotations

import os
import subprocess
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

_CONFIG_PATH = Path(__file__).with_name("arena_converter.yaml")


def _load_wrapper_config() -> dict[str, Any]:
    with _CONFIG_PATH.open() as f:
        return yaml.safe_load(f) or {}


def resolve_converter_path(
    converter_path: str | Path | None = None,
    arena_root: str | Path | None = None,
    shell_python: str = "python",
) -> tuple[str, Path]:
    """Return ``(python, converter_path)`` for Arena's converter, from an explicit path or config.

    Looks at explicit ``converter_path``, then ``arena_root`` / ``$ISAACLAB_ARENA_ROOT``, then the
    configured relative path under the current working directory (repo root convention).  Raises
    ``FileNotFoundError`` with a clear message if none exists.  No absolute path is hardcoded.
    """
    cfg = _load_wrapper_config()
    relpath = cfg["converter_relpath"]
    candidates: list[Path] = []
    if converter_path is not None:
        candidates.append(Path(converter_path))
    else:
        roots: list[Path] = []
        if arena_root is not None:
            roots.append(Path(arena_root))
        env_arena = os.environ.get("ISAACLAB_ARENA_ROOT")
        if env_arena:
            roots.append(Path(env_arena))
        roots.append(Path.cwd())
        for root in roots:
            candidates.append(root / relpath)
            # allow arena_root to point directly at third_party/IsaacLab-Arena
            candidates.append(
                root
                / "isaaclab_arena_gr00t"
                / "lerobot"
                / "convert_hdf5_to_lerobot.py"
            )
    for candidate in candidates:
        if candidate.is_file():
            return shell_python, candidate
    raise FileNotFoundError(
        "Arena convert_hdf5_to_lerobot.py not found; looked at "
        f"{[str(c) for c in candidates]}. Pass converter_path= or set ISAACLAB_ARENA_ROOT to a "
        "checkout that has third_party/IsaacLab-Arena (gitignored, absent from worktrees)."
    )


def build_converter_config(
    hdf5_path: str | Path,
    language_instruction: str,
    *,
    overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a ``Gr00tDatasetConfig``-shaped dict for one HDF5 file (validated, pure)."""
    if not isinstance(language_instruction, str) or not language_instruction.strip():
        raise ValueError("language_instruction must be a non-empty string")
    hdf5_path = Path(hdf5_path)
    if hdf5_path.suffix != ".hdf5":
        raise ValueError(f"hdf5_path must end with .hdf5, got {hdf5_path}")
    cfg = dict(_load_wrapper_config().get("defaults", {}))
    cfg.update(
        {
            "data_root": str(hdf5_path.parent),
            "hdf5_name": hdf5_path.name,
            "language_instruction": language_instruction,
        }
    )
    if overrides:
        cfg.update(dict(overrides))
    validate_converter_config(cfg)
    return cfg


def validate_converter_config(cfg: Mapping[str, Any]) -> None:
    """Reject a converter config missing required fields (pure)."""
    if not isinstance(cfg, Mapping):
        raise ValueError(f"converter config must be a mapping, got {type(cfg).__name__}")
    required = list(_load_wrapper_config().get("required_fields", []))
    missing = [field for field in required if field not in cfg or cfg[field] is None]
    if missing:
        raise ValueError(f"converter config is missing required field(s): {missing}")
    pov = str(cfg.get("pov_cam_name_sim", ""))
    if "global" in pov.lower():
        raise ValueError(
            f"converter pov_cam_name_sim {pov!r} names a legacy global camera; policy cameras are ARM-mounted only "
            "(use wrist_cam_rgb)"
        )
    for field in ("data_root", "hdf5_name", "language_instruction"):
        value = cfg[field]
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"converter config field {field!r} must be a non-empty string, got {value!r}")
    fps = cfg["fps"]
    if isinstance(fps, bool) or not isinstance(fps, (int, float)) or fps <= 0:
        raise ValueError(f"converter config field 'fps' must be a positive number, got {fps!r}")


def write_converter_config(path: str | Path, cfg: Mapping[str, Any]) -> Path:
    """Validate then write a converter YAML config."""
    validate_converter_config(cfg)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(dict(cfg), sort_keys=True))
    return path


def build_arena_command(
    config_yaml: str | Path,
    *,
    converter_path: str | Path | None = None,
    arena_root: str | Path | None = None,
    python: str = "python",
) -> list[str]:
    """Pure argv builder for Arena's converter: ``[python, converter.py, --yaml_file, config.yaml]``."""
    if converter_path is None:
        _, resolved = resolve_converter_path(arena_root=arena_root, shell_python=python)
    else:
        resolved = Path(converter_path)
    return [python, str(resolved), "--yaml_file", str(Path(config_yaml))]


def build_v21_to_v30_command(
    dataset_dir: str | Path,
    *,
    script_path: str | Path | None = None,
    python: str = "python",
) -> list[str]:
    """Fallback command for the documented v2.1 -> v3.0 gap using LeRobot's upstream converter script."""
    cfg = _load_wrapper_config()
    if script_path is None:
        raise FileNotFoundError(
            "LeRobot's convert_dataset_v21_to_v30.py path is not known on CPU (lerobot not installed); "
            f"pass script_path= (expected relative path {cfg['v21_to_v30_script_relpath']!r}). "
            "Gap documented in docs/arena_mimic_check.md."
        )
    return [python, str(script_path), "--dataset_dir", str(Path(dataset_dir))]


def run_conversion(
    argv: list[str],
    *,
    run: Any = None,
    check: bool = True,
) -> subprocess.CompletedProcess:
    """Execute a conversion argv (subprocess imported lazily; tests inject ``run``)."""
    if run is None:
        import subprocess as _subprocess

        run = _subprocess.run
    return run(argv, check=check)
