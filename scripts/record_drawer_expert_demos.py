#!/usr/bin/env python3
"""Record scripted drawer-expert demos (same HDF5 layout as pick_place: actions/obs/camera_obs/states/initial_state).

Driver script for the S19 C4 GPU check (``--mode check``: 10 episodes, require >=8 strict) and the
>=100 strict-demo recording (``--mode record``). Success is the unchanged pre-registered
``articulated_open`` strict predicate (>=33% of range held 1.0 s; 75% reported as secondary).
Only strict-successful episodes are written; every episode group gets ``data_source=scripted``.
The simulator path is UNTESTED IN SIMULATOR; CPU tests cover the planner/validator/writer.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from policy.manipulation.skills.articulated_open.experts.drawer_expert import (
    ACTION_DIM,
    CONFIG_PATH,
    DrawerExpertConfig,
)

DEFAULT_CONFIG = CONFIG_PATH
PREDICATE_VERSION = "articulated_open_strict_v1"
CHECK_DIR_REL = "outputs/s19_status/drawer/check"
RECORD_DIR_REL = "data/demos/drawer_scripted"
CAMERA_SCENE = {"wrist_cam_rgb": "wrist_cam", "wrist_cam_depth": "wrist_cam", "global_cam_rgb": "global_cam"}


def _load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as fh:
        doc = yaml.safe_load(fh) or {}
    if not isinstance(doc, Mapping):
        raise ValueError(f"{path}: config must be a YAML mapping")
    return dict(doc)


def _validate_recording(rec: Mapping[str, Any], cfg_path: str | Path) -> dict[str, Any]:
    required = (
        "resolution",
        "camera_mode",
        "recorder_keys",
        "max_steps",
        "check_episodes",
        "check_min_strict",
        "record_min_strict",
        "max_attempts_per_success",
        "seed",
        "task",
        "created_with",
        "fps",
        "hdf5_name",
        "manifest_name",
        "state_name",
    )
    missing = [k for k in required if k not in rec]
    if missing:
        raise ValueError(f"{cfg_path}: recording missing keys {missing}")
    res = rec["resolution"]
    if isinstance(res, bool) or not isinstance(res, int) or res < 16:
        raise ValueError(f"recording.resolution must be an int >= 16, got {res!r}")
    fps = rec["fps"]
    if isinstance(fps, bool) or not isinstance(fps, (int, float)) or fps <= 0:
        raise ValueError(f"recording.fps must be > 0, got {fps!r}")
    for key in ("max_steps", "check_episodes", "check_min_strict", "record_min_strict", "max_attempts_per_success"):
        val = rec[key]
        if isinstance(val, bool) or not isinstance(val, int) or val < 1:
            raise ValueError(f"recording.{key} must be a positive int, got {val!r}")
    if int(rec["check_min_strict"]) > int(rec["check_episodes"]):
        raise ValueError("recording.check_min_strict must be <= check_episodes")
    if int(rec["max_steps"]) < 2:
        raise ValueError("recording.max_steps must be >= 2")
    keys = rec["recorder_keys"]
    if isinstance(keys, (str, bytes)) or not isinstance(keys, list) or not keys:
        raise ValueError("recording.recorder_keys must be a non-empty list")
    unknown = sorted(set(keys) - set(CAMERA_SCENE))
    if unknown:
        raise ValueError(f"recording.recorder_keys unknown keys {unknown}")
    if rec["camera_mode"] not in ("fixed", "body", "none"):
        raise ValueError(f"recording.camera_mode must be fixed/body/none, got {rec['camera_mode']!r}")
    if rec["camera_mode"] == "none" and "global_cam_rgb" in keys:
        raise ValueError("global_cam_rgb requested with camera_mode=none")
    if isinstance(rec["seed"], bool) or not isinstance(rec["seed"], int) or rec["seed"] < 0:
        raise ValueError("recording.seed must be a non-negative int")
    return dict(rec)


@dataclass(frozen=True)
class RecorderConfig:
    expert: DrawerExpertConfig
    recording: dict[str, Any]
    raw: dict[str, Any]


def load_config(path: str | Path | None = None) -> RecorderConfig:
    cfg_path = Path(path) if path is not None else DEFAULT_CONFIG
    raw = _load_yaml(cfg_path)
    if raw.get("data_source", "scripted") != "scripted":
        raise ValueError(f"{cfg_path}: data_source must be scripted, got {raw.get('data_source')!r}")
    if raw.get("task", "drawer") != "drawer":
        raise ValueError(f"{cfg_path}: task must be drawer, got {raw.get('task')!r}")
    if raw.get("status") != "UNTESTED_IN_SIMULATOR":
        raise ValueError(f"{cfg_path}: status must stay UNTESTED_IN_SIMULATOR until a GPU run")
    rec = _validate_recording(raw.get("recording") or {}, cfg_path)
    return RecorderConfig(expert=DrawerExpertConfig.from_yaml(cfg_path), recording=rec, raw=raw)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Record scripted drawer-expert demos (check or record mode).")
    p.add_argument("--config", default=str(DEFAULT_CONFIG), help="drawer_expert.yaml")
    p.add_argument("--mode", choices=("check", "record"), default="check")
    p.add_argument("--out-dir", default=None, help="output directory (check: status dir; record: data/demos)")
    p.add_argument("--episodes", type=int, default=None, help="target strict episodes (check 10, record 100)")
    p.add_argument("--min-strict", type=int, default=None, help="required strict successes")
    p.add_argument("--max-attempts", type=int, default=None, help="attempt cap (default episodes * cap per success)")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--enable_cameras", action="store_true", default=True)
    p.add_argument("--dry-run", action="store_true", help="print the plan; imports no Isaac Lab/h5py")
    return p


def resolve_settings(args: argparse.Namespace, cfg: RecorderConfig) -> dict[str, Any]:
    rec = cfg.recording
    mode = str(args.mode)
    if mode == "check":
        episodes = int(rec["check_episodes"] if args.episodes is None else args.episodes)
        min_strict = int(rec["check_min_strict"] if args.min_strict is None else args.min_strict)
        out_rel = CHECK_DIR_REL
    else:
        episodes = int(rec["record_min_strict"] if args.episodes is None else args.episodes)
        min_strict = int(episodes if args.min_strict is None else args.min_strict)
        out_rel = RECORD_DIR_REL
    if episodes < 1:
        raise ValueError("--episodes must be >= 1")
    if min_strict < 0 or min_strict > episodes:
        raise ValueError(f"--min-strict must be in [0, episodes], got {min_strict} for {episodes}")
    max_attempts = (
        int(episodes * int(rec["max_attempts_per_success"]))
        if args.max_attempts is None
        else int(args.max_attempts)
    )
    if max_attempts < episodes:
        raise ValueError("--max-attempts must be >= --episodes")
    seed = int(rec["seed"] if args.seed is None else args.seed)
    max_steps = int(rec["max_steps"] if args.max_steps is None else args.max_steps)
    if max_steps < 2:
        raise ValueError("--max-steps must be >= 2")
    out_dir = Path(args.out_dir) if args.out_dir else _REPO_ROOT / out_rel
    return {
        "mode": mode,
        "out_dir": str(out_dir),
        "episodes": episodes,
        "min_strict": min_strict,
        "max_attempts": max_attempts,
        "seed": seed,
        "max_steps": max_steps,
        "dataset_path": str(out_dir / str(rec["hdf5_name"])),
        "manifest_path": str(out_dir / str(rec["manifest_name"])),
        "state_path": str(out_dir / str(rec["state_name"])),
        "report_path": str(out_dir / "report.json"),
    }


def build_plan(
    args: argparse.Namespace,
    cfg: RecorderConfig,
    *,
    existing_episodes: int = 0,
) -> dict[str, Any]:
    settings = resolve_settings(args, cfg)
    expert = cfg.expert
    return {
        "status": "UNTESTED_IN_SIMULATOR",
        "reference_run": "NOT RUN",
        "mode": settings["mode"],
        "target_strict_episodes": settings["episodes"],
        "min_strict_required": settings["min_strict"],
        "max_attempts": settings["max_attempts"],
        "existing_episodes": int(existing_episodes),
        "seed": settings["seed"],
        "max_steps": settings["max_steps"],
        "dataset_path": settings["dataset_path"],
        "manifest_path": settings["manifest_path"],
        "state_path": settings["state_path"],
        "report_path": settings["report_path"],
        "data_source": cfg.raw.get("data_source", "scripted"),
        "predicate_version": cfg.raw.get("predicate_version", PREDICATE_VERSION),
        "recorder_keys": list(cfg.recording["recorder_keys"]),
        "resolution": int(cfg.recording["resolution"]),
        "camera_mode": cfg.recording["camera_mode"],
        "expert": {
            "approach_offset_m": expert.approach_offset_m,
            "grasp_height_m": expert.grasp_height_m,
            "pull_target_fraction": expert.pull_target_fraction,
            "approach_speed_m_s": expert.approach_speed_m_s,
            "pull_speed_m_s": expert.pull_speed_m_s,
        },
        "note": "run on a GPU box with $ISAACLAB_PATH/isaaclab.sh -p; no simulator on CPU",
    }


def _open_h5_default(path: str | Path, mode: str) -> Any:
    import h5py

    return h5py.File(path, mode)


def _resolve_open_h5(open_h5: Callable[[Path, str], Any] | None) -> Callable[[Path, str], Any]:
    return _open_h5_default if open_h5 is None else open_h5


def _get_or_create_group(parent: Any, name: str) -> Any:
    if name in parent:
        return parent[name]
    return parent.create_group(name)


def data_group(root: Any, *, create: bool = False) -> Any | None:
    if "data" in root:
        return root["data"]
    return root.create_group("data") if create else None


def count_dataset_episodes(path: str | Path, *, open_h5: Callable[[Path, str], Any] | None = None) -> int:
    path = Path(path)
    if not path.is_file():
        return 0
    opener = _resolve_open_h5(open_h5)
    try:
        with opener(path, "r") as f:
            data = data_group(f)
            if data is None:
                return 0
            return sum(1 for k in data if str(k).startswith("demo_"))
    except Exception:  # noqa: BLE001 - unreadable/absent counts as 0
        return 0


def next_demo_index(root: Any) -> int:
    data = data_group(root)
    if data is None:
        return 0
    used = []
    for key in data:
        tail = str(key).rsplit("_", 1)[-1]
        if tail.isdigit():
            used.append(int(tail))
    return (max(used) + 1) if used else 0


def _write_state_tree(parent: Any, name: str, tree: Mapping[str, Any]) -> None:
    top = parent.create_group(name)
    for container in sorted(tree):
        cgroup = top.create_group(str(container))
        for asset in sorted(tree[container]):
            agroup = cgroup.create_group(str(asset))
            for field in sorted(tree[container][asset]):
                arr = np.asarray(tree[container][asset][field])
                agroup.create_dataset(str(field), data=arr)


def write_episode_group(
    file_obj: Any,
    episode_key: str,
    payload: Mapping[str, Any],
    *,
    data_source: str,
    predicate_version: str,
    task: str,
    image_shape: tuple[int, int, int],
    camera_keys: list[str],
) -> dict[str, Any]:
    """Write one episode in the pick_place HDF5 layout under data/<episode_key>."""
    if data_source != "scripted":
        raise ValueError(f"data_source must be scripted, got {data_source!r}")
    data = _get_or_create_group(file_obj, "data")
    if episode_key in data:
        del data[episode_key]
    ep = data.create_group(episode_key)
    actions = np.asarray(payload["actions"], dtype=np.float32)
    if actions.ndim != 2 or actions.shape[1] != ACTION_DIM or actions.shape[0] < 1:
        raise ValueError(f"actions must be (T, {ACTION_DIM}) with T>=1, got {actions.shape}")
    T = int(actions.shape[0])
    obs = payload["obs"]
    for key in ("joint_pos", "gripper_pos", "eef_pos", "eef_quat"):
        if key not in obs:
            raise ValueError(f"payload obs missing required key {key!r}")
    for key, arr in obs.items():
        a = np.asarray(arr)
        if a.shape[0] != T:
            raise ValueError(f"obs/{key} has {a.shape[0]} rows, expected T={T}")
    cameras = payload["camera_obs"]
    for key in camera_keys:
        if key not in cameras:
            raise ValueError(f"camera_obs missing required key {key!r}")
        a = np.asarray(cameras[key])
        if a.ndim != 4 or a.shape[0] != T:
            raise ValueError(f"camera_obs/{key} must be (T,H,W,C), got {a.shape}")
        if tuple(a.shape[1:3]) != tuple(image_shape[:2]):
            raise ValueError(f"camera_obs/{key} resolution {a.shape[1:3]} != {image_shape[:2]}")
    ep.attrs["data_source"] = "scripted"
    ep.attrs["success"] = True
    ep.attrs["strict_success"] = True
    ep.attrs["predicate_version"] = predicate_version
    ep.attrs["task"] = task
    ep.attrs["num_samples"] = T
    ep.attrs["camera_keys"] = list(camera_keys)
    ep.create_dataset("actions", data=actions)
    obs_group = ep.create_group("obs")
    for key in sorted(obs):
        obs_group.create_dataset(key, data=np.asarray(obs[key], dtype=np.float32))
    cam_group = ep.create_group("camera_obs")
    for key in sorted(cameras):
        cam_group.create_dataset(key, data=np.asarray(cameras[key]))
    _write_state_tree(ep, "initial_state", payload["initial_state"])
    _write_state_tree(ep, "states", payload["states"])
    return {
        "episode_key": episode_key,
        "num_samples": T,
        "obs_keys": sorted(obs),
        "camera_shapes": {k: list(np.asarray(cameras[k]).shape) for k in sorted(cameras)},
    }


def write_json_atomic(path: str | Path, doc: Mapping[str, Any]) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(json.dumps(doc, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, out)
    return out


OBS_DIM = 20 + 20 + 2 + 3 + 4 + 6 + 1 + 1


def write_manifest(out_dir: str | Path, cfg: RecorderConfig, n_episodes: int) -> Path:
    """Write the pick_place-style manifest with the drawer's 10-D action and 57-D obs."""
    from policy.manipulation.datasets.schema import DatasetManifest, save_manifest

    if int(n_episodes) < 1:
        raise ValueError("manifest requires n_episodes >= 1")
    rec = cfg.recording
    manifest = DatasetManifest.from_dict(
        {
            "data_source": "scripted",
            "skill": "articulated_open",
            "task": "drawer",
            "n_episodes": int(n_episodes),
            "camera_keys": list(rec["recorder_keys"]),
            "image_shape": [int(rec["resolution"]), int(rec["resolution"]), 3],
            "fps": float(rec["fps"]),
            "action_dim": ACTION_DIM,
            "obs_dim": OBS_DIM,
            "success_only": True,
            "predicate_version": str(cfg.raw.get("predicate_version", PREDICATE_VERSION)),
            "created_with": str(rec["created_with"]),
        }
    )
    path = Path(out_dir) / str(rec["manifest_name"])
    save_manifest(path, manifest)
    return path


# ---------------------------------------------------------------------------------------------------------
# Simulator-side recording (lazy heavy imports; UNTESTED IN SIMULATOR)
# ---------------------------------------------------------------------------------------------------------
def _attach_cameras(env_cfg: Any, resolution: int, camera_mode: str) -> dict[str, Any]:
    import isaaclab.sim as sim_utils
    from isaaclab.sensors import CameraCfg

    from common.cerberus_description.sensors.arm_camera_config import (
        CAMERA_UPDATE_PERIOD_S,
        CameraRigSpec,
        camera_rig_placeholders,
    )
    from policy.manipulation.go2_arx5_stack import layout

    spec = CameraRigSpec(camera_mode=camera_mode, camera_resolution=int(resolution))
    robot_xy = (layout.ROBOT_BASE_POS[0], layout.ROBOT_BASE_POS[1])
    placeholders = camera_rig_placeholders(spec, robot_xy)
    for name, cam in placeholders.items():
        if "depth" in cam["data_types"]:
            spawn = sim_utils.PinholeCameraCfg(
                focal_length=2.8,
                focus_distance=28.0,
                horizontal_aperture=5.376,
                clipping_range=(0.02, 1.0e3),
            )
        else:
            spawn = sim_utils.PinholeCameraCfg(
                focal_length=24.0,
                focus_distance=400.0,
                horizontal_aperture=20.955,
                clipping_range=(0.1, 1.0e5),
            )
        mount = cam["mount"]
        cfg = CameraCfg(
            prim_path=str(cam["prim_path"]),
            update_period=float(CAMERA_UPDATE_PERIOD_S),
            height=int(cam["height"]),
            width=int(cam["width"]),
            data_types=list(cam["data_types"]),
            spawn=spawn,
            offset=CameraCfg.OffsetCfg(
                pos=tuple(float(v) for v in mount.pos_xyz),
                rot=tuple(float(v) for v in mount.rot_xyzw),
                convention="ros",
            ),
        )
        setattr(env_cfg.scene, name, cfg)
    return {k: {"prim_path": v["prim_path"], "data_types": list(v["data_types"])} for k, v in placeholders.items()}


def _to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


def _grab_camera_frames(env: Any, camera_keys: list[str], resolution: int) -> dict[str, np.ndarray]:
    from common.cerberus_description.sensors.camera_proof import (
        first_env_frame,
        rgb_to_uint8,
    )

    try:
        env.sim.render()
    except Exception:  # noqa: BLE001 - render is best-effort
        pass
    out: dict[str, np.ndarray] = {}
    for key in camera_keys:
        scene_name = CAMERA_SCENE[key]
        sensor = env.scene[scene_name]
        data = sensor.data.output
        if key.endswith("_rgb"):
            rgb = rgb_to_uint8(_to_numpy(data["rgb"]))
            if rgb.shape[:2] != (resolution, resolution):
                raise RuntimeError(f"{key} frame shape {rgb.shape} != {resolution}x{resolution}")
            out[key] = rgb
        else:
            depth = np.asarray(first_env_frame(_to_numpy(data["depth"])), dtype=np.float32)
            if depth.ndim == 2:
                depth = depth[..., None]
            if depth.shape[:2] != (resolution, resolution) or depth.shape[-1] != 1:
                raise RuntimeError(f"{key} depth shape {depth.shape} != ({resolution},{resolution},1)")
            out[key] = depth
    return out


def _read_episode_state(env: Any, ids: Mapping[str, Any]) -> dict[str, Any]:
    robot = env.robot
    cab = env.cabinet
    root_pos = _to_numpy(robot.data.root_pos_w)[0].astype(np.float64)
    root_quat = _to_numpy(robot.data.root_quat_w)[0].astype(np.float64)
    root_lin = _to_numpy(robot.data.root_lin_vel_w)[0].astype(np.float64)
    root_ang = _to_numpy(robot.data.root_ang_vel_w)[0].astype(np.float64)
    robot_jp = _to_numpy(robot.data.joint_pos)[0].astype(np.float64)
    robot_jv = _to_numpy(robot.data.joint_vel)[0].astype(np.float64)
    cab_root_pos = _to_numpy(cab.data.root_pos_w)[0].astype(np.float64)
    cab_root_quat = _to_numpy(cab.data.root_quat_w)[0].astype(np.float64)
    cab_lin = _to_numpy(cab.data.root_lin_vel_w)[0].astype(np.float64)
    cab_ang = _to_numpy(cab.data.root_ang_vel_w)[0].astype(np.float64)
    cab_jp = _to_numpy(cab.data.joint_pos)[0].astype(np.float64)
    cab_jv = _to_numpy(cab.data.joint_vel)[0].astype(np.float64)
    ee_pos = _to_numpy(env.ee_frame.data.target_pos_w)[0, 0].astype(np.float64)
    ee_quat = _to_numpy(env.ee_frame.data.target_quat_w)[0, 0].astype(np.float64)
    handle_pos = _to_numpy(env.cabinet_frame.data.target_pos_w)[0, 0].astype(np.float64)
    handle_quat = _to_numpy(env.cabinet_frame.data.target_quat_w)[0, 0].astype(np.float64)
    frac = float(env._joint_fraction_numpy()[0])
    return {
        "root_pos": root_pos,
        "root_quat": root_quat,
        "root_lin": root_lin,
        "root_ang": root_ang,
        "robot_jp": robot_jp,
        "robot_jv": robot_jv,
        "cab_root_pos": cab_root_pos,
        "cab_root_quat": cab_root_quat,
        "cab_lin": cab_lin,
        "cab_ang": cab_ang,
        "cab_jp": cab_jp,
        "cab_jv": cab_jv,
        "arm_q": robot_jp[ids["arm"]],
        "grip_q": robot_jp[ids["grip"]],
        "ee_pos": ee_pos,
        "ee_quat": ee_quat,
        "handle_pos": handle_pos,
        "handle_quat": handle_quat,
        "joint_fraction": frac,
        "drawer_joint_pos": float(cab_jp[env.target_joint_id]),
    }


def _state_blocks(state: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "articulation": {
            "robot": {
                "root_pose": np.concatenate([state["root_pos"], state["root_quat"]])[None, :],
                "root_velocity": np.concatenate([state["root_lin"], state["root_ang"]])[None, :],
                "joint_position": state["robot_jp"][None, :],
                "joint_velocity": state["robot_jv"][None, :],
            },
            "cabinet": {
                "root_pose": np.concatenate([state["cab_root_pos"], state["cab_root_quat"]])[None, :],
                "root_velocity": np.concatenate([state["cab_lin"], state["cab_ang"]])[None, :],
                "joint_position": state["cab_jp"][None, :],
                "joint_velocity": state["cab_jv"][None, :],
            },
        }
    }


def _obs_row(state: Mapping[str, Any]) -> dict[str, np.ndarray]:
    return {
        "joint_pos": state["robot_jp"].astype(np.float32),
        "joint_vel": state["robot_jv"].astype(np.float32),
        "gripper_pos": state["grip_q"].astype(np.float32),
        "eef_pos": state["ee_pos"].astype(np.float32),
        "eef_quat": state["ee_quat"].astype(np.float32),
        "arm_joint_pos": state["arm_q"].astype(np.float32),
        "cabinet_joint_pos": np.asarray([state["drawer_joint_pos"]], dtype=np.float32),
        "rel_ee_drawer_distance": np.asarray(
            [np.linalg.norm(state["handle_pos"] - state["ee_pos"])], dtype=np.float32
        ),
    }


def _assemble_payload(
    *,
    actions: list[np.ndarray],
    obs_rows: list[dict[str, np.ndarray]],
    camera_frames: dict[str, list[np.ndarray]],
    state_rows: list[dict[str, Any]],
    initial_state: dict[str, Any],
) -> dict[str, Any]:
    obs = {
        key: np.stack([row[key] for row in obs_rows], axis=0)
        for key in obs_rows[0]
    }
    states: dict[str, Any] = {"articulation": {}}
    for asset in ("robot", "cabinet"):
        fields: dict[str, list[np.ndarray]] = {}
        for row in state_rows:
            block = _state_blocks(row)["articulation"][asset]
            for fname, arr in block.items():
                fields.setdefault(fname, []).append(arr[0])
        states["articulation"][asset] = {
            fname: np.stack(vals, axis=0) for fname, vals in fields.items()
        }
    return {
        "actions": np.stack(actions, axis=0),
        "obs": obs,
        "camera_obs": {k: np.stack(v, axis=0) for k, v in camera_frames.items()},
        "initial_state": _state_blocks(initial_state),
        "states": states,
    }


def _run_episode(
    env: Any,
    expert: Any,
    ids: Mapping[str, Any],
    cfg: RecorderConfig,
    settings: Mapping[str, Any],
) -> dict[str, Any]:
    from policy.manipulation.skills.articulated_open.experts.drawer_expert import (
        DrawerObservation,
    )
    from policy.manipulation.skills.articulated_open.success import (
        articulated_open_success,
    )

    env.reset()
    recorder_keys = list(cfg.recording["recorder_keys"])
    resolution = int(cfg.recording["resolution"])
    dt = float(env.step_dt)
    state0 = _read_episode_state(env, ids)
    expert.reset(
        DrawerObservation(
            ee_pos=state0["ee_pos"],
            arm_q=state0["arm_q"],
            handle_pos=state0["handle_pos"],
            handle_quat_xyzw=state0["handle_quat"],
            joint_fraction=state0["joint_fraction"],
            root_pos=state0["root_pos"],
            root_quat_xyzw=state0["root_quat"],
        )
    )
    actions: list[np.ndarray] = []
    obs_rows: list[dict[str, np.ndarray]] = []
    state_rows: list[dict[str, Any]] = []
    camera_frames: dict[str, list[np.ndarray]] = {k: [] for k in recorder_keys}
    joint_traj = [float(state0["drawer_joint_pos"])]
    last_result = None
    last_info: dict[str, Any] = {}
    success = False
    reason = "max_steps"
    steps_run = int(settings["max_steps"])
    for step in range(int(settings["max_steps"])):
        state = _read_episode_state(env, ids)
        frames = _grab_camera_frames(env, recorder_keys, resolution)
        obs_rows.append(_obs_row(state))
        state_rows.append(state)
        for key in recorder_keys:
            camera_frames[key].append(frames[key])
        action, info = expert.act(
            DrawerObservation(
                ee_pos=state["ee_pos"],
                arm_q=state["arm_q"],
                handle_pos=state["handle_pos"],
                handle_quat_xyzw=state["handle_quat"],
                joint_fraction=state["joint_fraction"],
                root_pos=state["root_pos"],
                root_quat_xyzw=state["root_quat"],
            ),
            dt=dt,
        )
        actions.append(np.asarray(action, dtype=np.float32))
        last_info = info
        step_out = env.step(np.asarray(action, dtype=np.float32).reshape(1, ACTION_DIM))
        terminated = step_out[2]
        truncated = step_out[3]
        state_after = _read_episode_state(env, ids)
        joint_traj.append(float(state_after["drawer_joint_pos"]))
        last_result = articulated_open_success(
            {
                "joint_pos": np.asarray(joint_traj, dtype=np.float64),
                "joint_lower": float(env.joint_lower),
                "joint_upper": float(env.joint_upper),
                "dt": dt,
                "task": "drawer",
            }
        )
        if last_result.success:
            success = True
            reason = "strict_success"
            steps_run = step + 1
            break
        done = bool(np.any(_to_numpy(terminated))) or bool(np.any(_to_numpy(truncated)))
        if done:
            reason = "env_done_before_success"
            steps_run = step + 1
            break
        if info.get("phase") == "failed":
            reason = f"expert_failed: {info.get('failed_reason')}"
            steps_run = step + 1
            break
    if not success:
        return {
            "success": False,
            "reason": last_info.get("failed_reason") or reason,
            "steps": steps_run,
            "max_fraction": float(last_result.max_fraction) if last_result else 0.0,
            "held_s": float(last_result.held_s) if last_result else 0.0,
            "final_phase": str(last_info.get("phase", "")),
            "predicate_reason": last_result.reason if last_result else "no trajectory",
        }
    payload = _assemble_payload(
        actions=actions,
        obs_rows=obs_rows,
        camera_frames=camera_frames,
        state_rows=state_rows,
        initial_state=state0,
    )
    return {
        "success": True,
        "reason": "strict_success",
        "steps": len(actions),
        "payload": payload,
        "max_fraction": float(last_result.max_fraction),
        "held_s": float(last_result.held_s),
        "reached_75": bool(last_result.reached_75),
        "final_phase": str(last_info.get("phase", "")),
    }


def _make_env(settings: Mapping[str, Any], cfg: RecorderConfig) -> tuple[Any, dict[str, Any]]:
    from common.cerberus_compat.cfg_registry import load_env_cfg
    from common.cerberus_description.go2_arx5_spec import (
        ARX5_ARM_JOINTS,
        GRIPPER_JOINT_NAMES,
    )
    from policy.manipulation.skills.articulated_open import register
    from policy.manipulation.skills.articulated_open.teacher_env import (
        ArticulatedOpenTeacherEnv,
    )

    register.register_all()
    env_cfg = load_env_cfg(register.TASK_ID_DRAWER)
    env_cfg.scene.num_envs = 1
    env_cfg.seed = int(settings["seed"])
    if hasattr(env_cfg, "sim") and hasattr(env_cfg.sim, "device"):
        env_cfg.sim.device = str(settings.get("device", "cuda:0"))
    _attach_cameras(
        env_cfg, int(cfg.recording["resolution"]), str(cfg.recording["camera_mode"])
    )
    env = ArticulatedOpenTeacherEnv(
        env_cfg,
        leg_models=None,
        seed=int(settings["seed"]),
        staged_reset=False,
        experiment_tag="drawer_expert",
    )
    arm_ids, arm_names = env.robot.find_joints(list(ARX5_ARM_JOINTS), preserve_order=True)
    grip_ids, grip_names = env.robot.find_joints(list(GRIPPER_JOINT_NAMES), preserve_order=True)
    if list(arm_names) != list(ARX5_ARM_JOINTS) or list(grip_names) != list(GRIPPER_JOINT_NAMES):
        raise RuntimeError(f"joint order mismatch: arm={arm_names} grip={grip_names}")
    return env, {"arm": [int(i) for i in arm_ids], "grip": [int(i) for i in grip_ids]}


def run_live(args: argparse.Namespace, cfg: RecorderConfig, app: Any, open_h5: Any = None) -> int:
    from policy.manipulation.skills.articulated_open.experts.drawer_expert import (
        DrawerExpert,
    )

    settings = resolve_settings(args, cfg)
    settings["device"] = str(args.device)
    out_dir = Path(settings["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    dataset_path = Path(settings["dataset_path"])
    dataset_path.parent.mkdir(parents=True, exist_ok=True)
    opener = _resolve_open_h5(open_h5)
    env, ids = _make_env(settings, cfg)
    expert = DrawerExpert(cfg.expert)
    report: dict[str, Any] = {
        "schema": "cerberus.articulated_open.drawer_expert_record/1",
        "status": "MEASURED",
        "reference_run": "RUN",
        "mode": settings["mode"],
        "config": str(args.config),
        "target_strict_episodes": int(settings["episodes"]),
        "min_strict_required": int(settings["min_strict"]),
        "max_attempts": int(settings["max_attempts"]),
        "dataset_path": str(dataset_path),
        "attempts": [],
    }
    existing = count_dataset_episodes(dataset_path, open_h5=opener) if settings["mode"] == "record" else 0
    needed = max(0, int(settings["episodes"]) - existing)
    report["existing_episodes"] = existing
    t0 = time.monotonic()
    strict = 0
    attempts = 0
    try:
        while strict < needed and attempts < int(settings["max_attempts"]):
            attempts += 1
            t_ep = time.monotonic()
            result = _run_episode(env, expert, ids, cfg, settings)
            entry: dict[str, Any] = {
                "attempt": attempts,
                "success": bool(result["success"]),
                "steps": int(result["steps"]),
                "reason": str(result["reason"]),
                "final_phase": str(result.get("final_phase", "")),
                "max_fraction": float(result.get("max_fraction", 0.0)),
                "held_s": float(result.get("held_s", 0.0)),
                "wall_clock_s": round(time.monotonic() - t_ep, 3),
            }
            if result["success"]:
                with opener(dataset_path, "a") as f:
                    if "data" in f and "env_args" not in f["data"].attrs:
                        f["data"].attrs["env_args"] = json.dumps(
                            {
                                "env_name": "articulated_open_drawer",
                                "type": 2,
                                "sim_args": {"decimation": 5, "num_envs": 1},
                            }
                        )
                    idx = next_demo_index(f)
                    demo_key = f"demo_{idx}"
                    info = write_episode_group(
                        f,
                        demo_key,
                        result["payload"],
                        data_source="scripted",
                        predicate_version=str(cfg.raw.get("predicate_version", PREDICATE_VERSION)),
                        task=str(cfg.recording["task"]),
                        image_shape=(
                            int(cfg.recording["resolution"]),
                            int(cfg.recording["resolution"]),
                            3,
                        ),
                        camera_keys=list(cfg.recording["recorder_keys"]),
                    )
                entry["episode_key"] = info["episode_key"]
                entry["num_samples"] = info["num_samples"]
                entry["reached_75"] = bool(result.get("reached_75", False))
                strict += 1
            report["attempts"].append(entry)
            print(
                f"[drawer-expert] attempt={attempts} success={entry['success']} "
                f"strict={strict}/{settings['episodes']} steps={entry['steps']} "
                f"max_frac={entry['max_fraction']:.3f} held_s={entry['held_s']:.2f} "
                f"reason={entry['reason']}",
                flush=True,
            )
        total_strict = existing + strict
        passed = strict >= int(settings["min_strict"]) if settings["mode"] == "check" else total_strict >= int(settings["min_strict"])
        report.update(
            status="MEASURED",
            passed=passed,
            attempts_total=attempts,
            strict_episodes=strict,
            total_strict_episodes=total_strict,
            strict_success_rate=(strict / attempts) if attempts else 0.0,
            wall_clock_s=round(time.monotonic() - t0, 3),
            block="check" if settings["mode"] == "check" else "record",
        )
        if total_strict > 0:
            manifest = write_manifest(out_dir, cfg, total_strict)
            report["manifest_path"] = str(manifest)
        report_path = write_json_atomic(out_dir / "report.json", report)
        write_json_atomic(
            out_dir / cfg.recording["state_name"],
            {
                "mode": settings["mode"],
                "strict_episodes": total_strict,
                "new_strict_episodes": strict,
                "attempts": attempts,
                "target": settings["episodes"],
                "dataset_path": str(dataset_path),
                "report_path": str(report_path),
                "status": "DONE" if passed else "INCOMPLETE",
            },
        )
        print(
            f"[drawer-expert] {settings['mode']} done: strict={total_strict}/{settings['episodes']} "
            f"attempts={attempts} passed={passed} dataset={dataset_path}",
            flush=True,
        )
        return 0 if passed else 1
    finally:
        try:
            env.close()
        except Exception:  # noqa: BLE001 - preserve report
            pass


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    pre_parser = build_parser()
    pre_args, _unknown = pre_parser.parse_known_args(argv)
    cfg = load_config(pre_args.config)
    resolve_settings(pre_args, cfg)
    if pre_args.dry_run:
        existing = count_dataset_episodes(Path(resolve_settings(pre_args, cfg)["dataset_path"]))
        print(json.dumps(build_plan(pre_args, cfg, existing_episodes=existing), indent=2, sort_keys=True))
        return 0
    from common.cerberus_compat.launcher import add_launcher_args

    parser = build_parser()
    add_launcher_args(parser)
    args = parser.parse_args(argv)
    from isaaclab.app import AppLauncher

    app_launcher = AppLauncher(args)
    app = app_launcher.app
    try:
        return run_live(args, cfg, app)
    except BaseException:  # noqa: BLE001 - Kit close exits 0 and swallows failures
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(3)
    finally:
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        finally:
            app.close()


if __name__ == "__main__":
    raise SystemExit(main())
