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

import json
import os
import subprocess
from collections.abc import Mapping, Sequence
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


# --- skill demo HDF5 (skill_runner.write_episode_group layout) -> LeRobot v3 dataset ("timing only") ---


def _skill_contract_spec(skill: str, image_resolution: list[int] | None = None):
    from policy.manipulation.datasets.obs_spec import load_observation_spec

    return load_observation_spec(skill=skill, image_resolution=image_resolution)


def _roll_pitch_from_quat_xyzw(quat) -> tuple[np.ndarray, np.ndarray]:
    import numpy as np

    q = np.asarray(quat, dtype=np.float64)
    q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    roll = np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2.0 * (w * y - z * x), -1.0, 1.0))
    return roll, pitch


def _read_series(episode, path: str, n: int):
    import h5py
    import numpy as np

    node = episode
    for part in path.split("/"):
        if part not in node:
            return None
        node = node[part]
    if not isinstance(node, h5py.Dataset):
        return None
    arr = np.asarray(node[()], dtype=np.float64)
    if arr.ndim == 0:
        arr = arr.reshape(1)
    if arr.shape[0] == n:
        return arr
    if arr.shape[0] == 1:
        return np.repeat(arr, n, axis=0)
    if arr.shape[0] > n:
        return arr[:n]
    return None


def _recorded_body_state(episode, n: int) -> tuple[dict[str, "np.ndarray"], str]:
    """Body roll/pitch/height and base velocity from the HDF5; missing J6 root pose falls back honestly.

    J6 smoke demos record joint_pos/joint_vel/eef/gripper and one initial_state root_pose per episode;
    per-step root pose/velocity are absent, so height/roll/pitch use the initial pose and velocity is 0.
    """
    import numpy as np

    root_pose = _read_series(episode, "states/articulation/robot/root_pose", n)
    source = "states_per_step"
    if root_pose is None:
        root_pose = _read_series(episode, "initial_state/articulation/robot/root_pose", n)
        source = "initial_state_constant"
    if root_pose is None or root_pose.shape[1] < 7:
        raise ValueError("episode records no robot root_pose (states or initial_state)")
    pos = root_pose[:, :3]
    roll, pitch = _roll_pitch_from_quat_xyzw(root_pose[:, 3:7])
    height = root_pose[:, 2]
    lin = _read_series(episode, "states/articulation/robot/root_lin_vel_b", n)
    ang = _read_series(episode, "states/articulation/robot/root_ang_vel_b", n)
    if lin is None or lin.shape[1] < 2:
        lin = np.zeros((n, 2), dtype=np.float64)
    if ang is None or ang.shape[1] < 3:
        ang = np.zeros((n, 3), dtype=np.float64)
    return {
        "body_roll": roll,
        "body_pitch": pitch,
        "body_height": height,
        "base_lin_vel": lin[:, :2],
        "base_yaw_rate": ang[:, 2],
    }, source


def _precise_command_rows(spec, obs, body, n: int):
    """Build the PRECISE_BODY_COMMAND rows from recorded realised state (clipped to spec bounds)."""
    import numpy as np

    from common.cerberus_description.go2_arx5_spec import GRIPPER_OPEN_M
    from policy.manipulation.datasets.obs_spec import build_precise_state, command_spec_for

    command_spec = command_spec_for(spec)
    if command_spec is None:
        raise ValueError(f"skill spec {spec.get('skill')!r} has no command_spec")
    # gripper scalar: +1 fully open (0.044 m per finger), -1 closed.
    gripper = 2.0 * np.mean(obs["gripper_pos"], axis=1) / float(GRIPPER_OPEN_M) - 1.0
    gripper = np.clip(gripper, -1.0, 1.0)
    state = build_precise_state(
        spec, obs["joint_pos"], gripper, body["body_roll"], body["body_pitch"],
        body["body_height"], body["base_lin_vel"], body["base_yaw_rate"],
    )
    for field in command_spec.fields:
        sl = command_spec.slices[field.name]
        state[:, sl] = np.clip(state[:, sl], field.low, field.high)
    command_spec.validate(state)
    return state


def convert_skill_hdf5_to_lerobot(
    hdf5_paths: str | Path | Sequence[str | Path],
    root: str | Path,
    *,
    repo_id: str = "local/skill_timing",
    skill: str = "floor_pick",
    task: str | None = None,
    repeat_to: int | None = None,
    target_resolution: int | None = None,
    fps: float | None = None,
    robot_type: str = "go2_arx5",
    video_backend: str = "pyav",
) -> dict[str, Any]:
    """Convert skill_runner HDF5 demos into a LeRobot v3 dataset labelled 'timing only'.

    The J6 smoke demos carry hand-pose commands, not precise body commands; actions are therefore
    the realised PRECISE_BODY_COMMAND built from recorded state and the label says timing only.
    """
    import h5py
    import numpy as np
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    paths = [Path(p) for p in ([hdf5_paths] if isinstance(hdf5_paths, (str, Path)) else hdf5_paths)]
    if not paths:
        raise ValueError("convert_skill_hdf5_to_lerobot needs at least one HDF5 path")
    root = Path(root)
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"{root} exists and is not empty")
    target = int(target_resolution) if target_resolution is not None else None
    from policy.manipulation.datasets.obs_spec import selected_camera_resolution

    default_res = selected_camera_resolution()
    task_text = task or str(load_observation_spec_default_task(skill))
    episodes = []
    for path in paths:
        with h5py.File(path, "r") as f:
            if "data" not in f:
                raise ValueError(f"{path} has no 'data' group")
            data = f["data"]
            names = sorted((k for k in data if k.startswith("demo")), key=lambda s: int(s.rsplit("_", 1)[-1])
                           if s.rsplit("_", 1)[-1].isdigit() else 0)
            for name in names:
                ep = data[name]
                if not bool(ep.attrs.get("success", True)):
                    continue
                joint_pos = np.asarray(ep["obs/joint_pos"], dtype=np.float32)
                gripper_pos = np.asarray(ep["obs/gripper_pos"], dtype=np.float32)
                frames = np.asarray(ep["camera_obs/wrist_cam_rgb"], dtype=np.uint8)
                n = int(joint_pos.shape[0])
                if frames.ndim != 4 or frames.shape[0] != n or frames.shape[-1] != 3:
                    raise ValueError(f"{path}:{name} wrist_cam_rgb shape {frames.shape} invalid for T={n}")
                if frames.shape[1] != frames.shape[2]:
                    raise ValueError(f"{path}:{name} wrist_cam_rgb must be square, got {frames.shape[1:3]}")
                recorded_res = int(frames.shape[1])
                # Take the control rate from the file (J6 records at 25 Hz, dt 0.04 s).
                if "control_dt_s" not in ep.attrs and "control_rate_hz" not in ep.attrs:
                    raise ValueError(f"{path}:{name} records neither control_dt_s nor control_rate_hz")
                dt = float(ep.attrs["control_dt_s"]) if "control_dt_s" in ep.attrs else 1.0 / float(ep.attrs["control_rate_hz"])
                ep_fps = float(ep.attrs["control_rate_hz"]) if "control_rate_hz" in ep.attrs else 1.0 / dt
                if fps is not None and abs(float(fps) - ep_fps) > 1e-6:
                    raise ValueError(f"{path}:{name} recorded control_rate_hz {ep_fps} != requested fps {fps}; "
                                     "the converter takes the rate from the file")
                obs = {"joint_pos": joint_pos, "gripper_pos": gripper_pos}
                body, body_source = _recorded_body_state(ep, n)
                episodes.append({
                    "source": f"{path.name}:{name}",
                    "n": n, "obs": obs, "body": body, "body_source": body_source,
                    "frames": frames, "recorded_res": recorded_res, "fps": ep_fps, "dt": dt,
                    "env_id": str(ep.attrs.get("env_id", "")),
                    "predicate_version": str(ep.attrs.get("predicate_version", f"{skill}_v1")),
                    "data_source": str(ep.attrs.get("data_source", "scripted")),
                })
    if not episodes:
        raise ValueError("no successful episodes found in the HDF5 input")
    res = target if target is not None else episodes[0]["recorded_res"]
    if any(ep["recorded_res"] != res for ep in episodes) and target is None:
        raise ValueError("episodes have mixed image resolutions; pass target_resolution explicitly")
    if target is None and res != default_res:
        raise ValueError(
            f"recorded frames are {res}px but selected policy camera is {default_res}px; "
            "re-record at the selected size or pass target_resolution for a timing-only comparison"
        )
    if repeat_to is not None:
        if int(repeat_to) < len(episodes):
            episodes = episodes[: int(repeat_to)]
        elif int(repeat_to) > len(episodes):
            base = list(episodes)
            episodes = [base[i % len(base)] for i in range(int(repeat_to))]
    # Build the precise-body-command dataset for the chosen skill/size.
    spec = _skill_contract_spec(skill, [res, res])
    spec_rate = float(spec["env"]["control_rate_hz"])
    spec_dt = float(spec["env"]["control_dt_s"])
    rates = {round(float(ep["fps"]), 6) for ep in episodes}
    dts = {round(float(ep["dt"]), 6) for ep in episodes}
    if len(rates) != 1 or len(dts) != 1:
        raise ValueError(f"episodes mix control rates {sorted(rates)} / dt {sorted(dts)}")
    fps_value = episodes[0]["fps"]
    dt_value = episodes[0]["dt"]
    if abs(fps_value - spec_rate) > 1e-6 or abs(dt_value - spec_dt) > 1e-6:
        raise ValueError(
            f"recorded control rate {fps_value} Hz (dt {dt_value}) != skill {skill!r} spec "
            f"{spec_rate} Hz (dt {spec_dt}); record at the spec rate or update the spec"
        )
    scene = str(spec["env"].get("scene", "skill_demo"))
    from policy.manipulation.datasets.obs_spec import command_spec_for

    command_spec = command_spec_for(spec)
    features = {
        "observation.images.wrist": {"dtype": "video", "shape": (3, res, res),
                                     "names": ["channels", "height", "width"]},
        "observation.state": {"dtype": "float32", "shape": (command_spec.dim,), "names": None},
        "action": {"dtype": "float32", "shape": (command_spec.dim,), "names": None},
    }
    if abs(fps_value - round(fps_value)) > 1e-6:
        raise ValueError(f"fps must be an integer for LeRobot v3, got {fps_value}")
    ds = LeRobotDataset.create(
        repo_id=repo_id, fps=int(round(fps_value)), features=features, root=root,
        robot_type=robot_type, use_videos=True, video_backend=video_backend,
    )
    body_sources = sorted({ep["body_source"] for ep in episodes})
    env_ids = sorted({ep["env_id"] for ep in episodes if ep["env_id"]})
    predicate_version = episodes[0]["predicate_version"]
    data_source = episodes[0]["data_source"]
    total_frames = 0
    for ep in episodes:
        state = _precise_command_rows(spec, ep["obs"], ep["body"], ep["n"])
        frames = ep["frames"]
        if res != ep["recorded_res"]:
            idx = np.linspace(0, ep["recorded_res"] - 1, res).round().astype(int)
            frames = frames[:, idx][:, :, idx]
        for t in range(ep["n"]):
            ds.add_frame({
                "observation.images.wrist": np.ascontiguousarray(frames[t]),
                "observation.state": state[t],
                "action": state[t],
                "task": task_text,
            })
        ds.save_episode()
        total_frames += ep["n"]
    ds.finalize()
    contract = {
        "schema": 1,
        "skill": skill,
        "obs_variant": "vision",
        "env_id": env_ids[0] if len(env_ids) == 1 else "mixed",
        "scene": scene,
        "camera_mode": "arm",
        "camera_sensors": {"wrist": "wrist_cam"},
        "image_resolution": [res, res],
        "fps": float(round(fps_value)),
        "control_rate_hz": float(fps_value),
        "control_dt_s": float(dt_value),
        "action_dim": int(command_spec.dim),
        "state_dim": int(command_spec.dim),
        "predicate_version": predicate_version,
        "data_source": data_source,
        "label": "timing only",
        "data_role": "timing only",
        "command_spec": command_spec.name,
        "body_state_source": body_sources,
        "missing_recorded_body_fields": (
            [] if body_sources == ["states_per_step"] else ["base_lin_vel", "base_yaw_rate", "per-step root_pose"]
        ),
        "source_hdf5": [p.name for p in paths],
        "note": "J6 smoke demos record hand-pose commands of body v3; actions here are the realised "
                "precise-body commands built from recorded state, for timing only.",
    }
    meta = root / "meta"
    meta.mkdir(parents=True, exist_ok=True)
    (meta / "cerberus_contract.json").write_text(json.dumps(contract, indent=2, sort_keys=True) + "\n")
    size_bytes = sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
    return {
        "root": str(root), "repo_id": repo_id, "skill": skill, "label": "timing only",
        "image_resolution": [res, res], "episodes": len(episodes), "frames": total_frames,
        "size_bytes": int(size_bytes), "body_state_source": body_sources,
        "control_rate_hz": float(fps_value), "control_dt_s": float(dt_value), "scene": scene,
    }


def load_observation_spec_default_task(skill: str) -> str:
    from policy.manipulation.datasets.obs_spec import load_observation_spec

    return str(load_observation_spec(skill=skill).get("task", ""))
