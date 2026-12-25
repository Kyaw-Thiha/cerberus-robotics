#!/usr/bin/env python3
"""Record deterministic drawer teacher rollouts with the selected arm wrist camera as ``rl_teacher`` demos.

The teacher is a trained ``articulated_open`` Lab-recipe checkpoint (closed drawer start, pinned
Go2 base). The environment's optional camera rig (``recipe.cameras: true``) renders RGB at the selected policy camera resolution
TiledCamera frames; only episodes satisfying the pre-registered predicate (>=33% of range held
1.0 s; 75% stored as a secondary metric) are written in the pick_place HDF5 layout. Simulator
paths are **UNTESTED IN SIMULATOR**; CPU helpers/dry-run are tested.

Per demo: data/demo_N/{actions (T,7), actions_full (T,10), obs/{joint_pos,joint_vel,eef_pos,
eef_quat,gripper_pos}, camera_obs/wrist_cam_rgb uint8 (T,H,H,3),
initial_state/articulation/{robot,cabinet}/..., states/articulation/{robot,cabinet}/...,
states/drawer_joint_pos (T,1)}. attrs: data_source='rl_teacher', predicate_version, success,
max_fraction, teacher_checkpoint, control_rate_hz, env_id.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import sys
import time
import traceback
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import yaml

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.box_g import boxg_common as common

PREDICATE_VERSION = "articulated_open_strict_v1"
TASK_ID_DRAWER = "Cerberus-Go2Arx5-ArticulatedOpen-v0"
TASK_ID_DOOR = "Cerberus-Go2Arx5-ArticulatedOpen-Door-v0"
DRAWER_TASK = "drawer"
DEFAULT_TEACHER_YAML = (
    _REPO_ROOT / "policy/manipulation/skills/articulated_open/teacher.yaml"
)
AUTO_NUM_ENVS: tuple[int, ...] = (16, 8, 4)  # camera memory budget fallback order
CONTROL_RATE_HZ = 20.0
CONTROL_DT_S = 0.05
def _selected_camera_resolution() -> int:
    from common.cerberus_description.sensors.arm_camera_config import (
        load_policy_camera_config,
        policy_camera_entry,
    )

    _name, entry = policy_camera_entry(config=load_policy_camera_config())
    return int(entry["resolution"])


CAMERA_RESOLUTION = _selected_camera_resolution()
IMAGE_SHAPE = (CAMERA_RESOLUTION, CAMERA_RESOLUTION, 3)
CAMERA_KEYS: tuple[str, ...] = ("wrist_cam_rgb",)
CAMERA_SCENE = {"wrist_cam_rgb": "wrist_cam"}
OBS_KEYS: tuple[str, ...] = ("joint_pos", "joint_vel", "eef_pos", "eef_quat", "gripper_pos")
ACTION_DIM = 7
ACTION_FULL_DIM = 10
OBS_DIM = 20 + 20 + 3 + 4 + 2  # 49: joint_pos, joint_vel, eef_pos, eef_quat, gripper_pos
MAX_ATTEMPTS_MULTIPLIER = 2


def _public_camera_keys() -> list[str]:
    return list(CAMERA_KEYS)


def _num_env_candidates(num_envs: int) -> list[int]:
    if int(num_envs) < 0:
        raise ValueError(f"--num-envs must be >= 0 (0 = auto try {list(AUTO_NUM_ENVS)}), got {num_envs!r}")
    return list(AUTO_NUM_ENVS) if int(num_envs) == 0 else [int(num_envs)]


def validate_args(args: argparse.Namespace) -> None:
    if not str(args.checkpoint).strip():
        raise ValueError("--checkpoint must be non-empty")
    if not str(args.out).strip():
        raise ValueError("--out must be non-empty")
    if int(args.num_rollouts) < 1:
        raise ValueError(f"--num-rollouts must be >= 1, got {args.num_rollouts}")
    if int(args.steps) < 2:
        raise ValueError(f"--steps must be >= 2, got {args.steps}")
    if int(args.seed) < 0:
        raise ValueError(f"--seed must be >= 0, got {args.seed}")
    if int(args.num_envs) < 0:
        raise ValueError(f"--num-envs must be >= 0 (0 = auto), got {args.num_envs}")


def build_plan(args: argparse.Namespace) -> dict[str, Any]:
    out = Path(str(args.out))
    max_attempts = int(args.num_rollouts) * MAX_ATTEMPTS_MULTIPLIER
    return {
        "schema": "cerberus.articulated_open.record_teacher_rollouts/1",
        "status": "DRY_RUN",
        "label": "UNTESTED IN SIMULATOR",
        "checkpoint": str(args.checkpoint),
        "out": str(out),
        "manifest_path": str(out.parent / "manifest.yaml"),
        "effective_teacher_config": str(out.with_suffix(".teacher_effective.yaml")),
        "teacher_config": str(args.teacher_config) if args.teacher_config else str(DEFAULT_TEACHER_YAML),
        "task": str(args.task),
        "num_rollouts": int(args.num_rollouts),
        "max_attempts": int(max_attempts),
        "num_envs_requested": int(args.num_envs),
        "num_envs_candidates": _num_env_candidates(args.num_envs),
        "steps_per_env_episode": int(args.steps),
        "seed": int(args.seed),
        "data_source": "rl_teacher",
        "predicate_version": PREDICATE_VERSION,
        "camera_keys": _public_camera_keys(),
        "camera_sensors": dict(CAMERA_SCENE),
        "image_shape": list(IMAGE_SHAPE),
        "actions_shape": "[T,7]",
        "actions_full_shape": "[T,10]",
        "control_rate_hz": CONTROL_RATE_HZ,
        "control_dt_s": CONTROL_DT_S,
        "teacher_config_overrides": {
            "recipe.cameras": True,
            "recipe.switches.start_open_curriculum": False,
        },
        "note": "run on a GPU box with $ISAACLAB_PATH/isaaclab.sh -p; cameras need --enable_cameras",
    }


def prepare_effective_teacher_config(
    source_config: str | Path | None, dest: str | Path
) -> tuple[Path, dict[str, Any]]:
    """Copy teacher YAML with cameras enabled and the closed drawer start forced for rollouts."""
    src = Path(source_config) if source_config else DEFAULT_TEACHER_YAML
    if not src.is_file():
        raise FileNotFoundError(f"teacher config not found: {src}")
    raw = yaml.safe_load(src.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, Mapping):
        raise ValueError(f"{src}: teacher config must be a YAML mapping")
    cfg = json.loads(json.dumps(raw, default=str))
    recipe = cfg.setdefault("recipe", {})
    if not isinstance(recipe, dict):
        raise ValueError(f"{src}: recipe must be a mapping")
    recipe["cameras"] = True
    switches = recipe.setdefault("switches", {})
    if not isinstance(switches, dict):
        raise ValueError(f"{src}: recipe.switches must be a mapping")
    switches["start_open_curriculum"] = False
    out = Path(dest)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return out, cfg


# ---------------------------------------------------------------------------------------------------------
# Pure HDF5 payload / writer / predicate / manifest helpers (CPU-tested with a fake backend)
# ---------------------------------------------------------------------------------------------------------
def _get_or_create_group(parent: Any, name: str) -> Any:
    if name in parent:
        return parent[name]
    return parent.create_group(name)


def _write_state_tree(parent: Any, name: str, tree: Mapping[str, Any]) -> None:
    top = parent.create_group(name) if name not in parent else parent[name]
    for container in sorted(tree):
        cgroup = top.create_group(str(container)) if str(container) not in top else top[str(container)]
        for asset in sorted(tree[container]):
            agroup = cgroup.create_group(str(asset)) if str(asset) not in cgroup else cgroup[str(asset)]
            for field in sorted(tree[container][asset]):
                arr = np.asarray(tree[container][asset][field])
                agroup.create_dataset(str(field), data=arr)


def state_blocks(state: Mapping[str, Any]) -> dict[str, Any]:
    """Initial-state tree for one timestep (robot + cabinet articulation states)."""
    return {
        "articulation": {
            "robot": {
                "root_pose": np.concatenate([state["root_pos"], state["root_quat"]])[None, :].astype(np.float32),
                "root_velocity": np.concatenate([state["root_lin"], state["root_ang"]])[None, :].astype(np.float32),
                "joint_position": np.asarray(state["robot_jp"], dtype=np.float32)[None, :],
                "joint_velocity": np.asarray(state["robot_jv"], dtype=np.float32)[None, :],
            },
            "cabinet": {
                "root_pose": np.concatenate([state["cab_root_pos"], state["cab_root_quat"]])[None, :].astype(np.float32),
                "root_velocity": np.concatenate([state["cab_lin"], state["cab_ang"]])[None, :].astype(np.float32),
                "joint_position": np.asarray(state["cab_jp"], dtype=np.float32)[None, :],
                "joint_velocity": np.asarray(state["cab_jv"], dtype=np.float32)[None, :],
            },
        }
    }


def obs_row(state: Mapping[str, Any]) -> dict[str, np.ndarray]:
    """Per-step HDF5 obs row (exactly the five contract keys)."""
    return {
        "joint_pos": np.asarray(state["robot_jp"], dtype=np.float32).copy(),
        "joint_vel": np.asarray(state["robot_jv"], dtype=np.float32).copy(),
        "eef_pos": np.asarray(state["ee_pos"], dtype=np.float32).copy(),
        "eef_quat": np.asarray(state["ee_quat"], dtype=np.float32).copy(),
        "gripper_pos": np.asarray(state["grip_q"], dtype=np.float32).copy(),
    }


def _assemble_states(state_rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    blocks = [state_blocks(row) for row in state_rows]
    out: dict[str, Any] = {"articulation": {}}
    for asset in ("robot", "cabinet"):
        fields: dict[str, list[np.ndarray]] = {}
        for block in blocks:
            for fname, arr in block["articulation"][asset].items():
                fields.setdefault(fname, []).append(arr[0])
        out["articulation"][asset] = {
            fname: np.stack(vals, axis=0).astype(np.float32) for fname, vals in fields.items()
        }
    return out


def build_episode_payload(
    *,
    actions_full: Sequence[np.ndarray] | np.ndarray,
    obs_rows: Sequence[Mapping[str, np.ndarray]],
    camera_frames: Mapping[str, Sequence[np.ndarray]],
    state_rows: Sequence[Mapping[str, Any]],
    initial_state: Mapping[str, Any],
) -> dict[str, Any]:
    """Stack one episode's pre-step samples into the recorder payload (T aligned samples)."""
    actions_full_arr = np.asarray(actions_full, dtype=np.float32)
    if actions_full_arr.ndim != 2 or actions_full_arr.shape[1] != ACTION_FULL_DIM or actions_full_arr.shape[0] < 1:
        raise ValueError(f"actions_full must be (T,{ACTION_FULL_DIM}) with T>=1, got {actions_full_arr.shape}")
    T = int(actions_full_arr.shape[0])
    if len(obs_rows) != T or len(state_rows) != T:
        raise ValueError(
            f"length mismatch: actions_full={T} obs_rows={len(obs_rows)} state_rows={len(state_rows)}"
        )
    for key in OBS_KEYS:
        if any(key not in row for row in obs_rows):
            raise ValueError(f"obs_rows every row needs {key!r}")
    obs = {
        key: np.stack([np.asarray(row[key]) for row in obs_rows], axis=0).astype(np.float32)
        for key in OBS_KEYS
    }
    cameras: dict[str, np.ndarray] = {}
    for key in CAMERA_KEYS:
        if key not in camera_frames:
            raise ValueError(f"camera_frames missing {key!r}")
        arr = np.stack([np.asarray(frame) for frame in camera_frames[key]], axis=0)
        if arr.shape != (T, *IMAGE_SHAPE):
            raise ValueError(f"camera {key} must be stack of ({T}, {IMAGE_SHAPE}), got {arr.shape}")
        if arr.dtype != np.uint8:
            raise ValueError(f"camera {key} must be uint8 RGB, got {arr.dtype}")
        cameras[key] = arr
    return {
        "actions": actions_full_arr[:, :ACTION_DIM].astype(np.float32),
        "actions_full": actions_full_arr,
        "obs": obs,
        "camera_obs": cameras,
        "initial_state": state_blocks(initial_state),
        "states": _assemble_states(state_rows),
        "drawer_joint_pos": np.asarray(
            [float(row["drawer_joint_pos"]) for row in state_rows], dtype=np.float32
        )[:, None],
    }


def write_episode_group(
    file_obj: Any,
    episode_key: str,
    payload: Mapping[str, Any],
    *,
    data_source: str = "rl_teacher",
    predicate_version: str = PREDICATE_VERSION,
    task: str = DRAWER_TASK,
    attrs: Mapping[str, Any] | None = None,
    camera_keys: Sequence[str] = CAMERA_KEYS,
) -> dict[str, Any]:
    """Write one demo in the pick_place layout under data/<episode_key>."""
    if data_source != "rl_teacher":
        raise ValueError(f"data_source must be 'rl_teacher', got {data_source!r}")
    if not str(predicate_version).strip():
        raise ValueError("predicate_version must be non-empty")
    data = _get_or_create_group(file_obj, "data")
    if episode_key in data:
        del data[episode_key]
    ep = data.create_group(episode_key)
    actions = np.asarray(payload["actions"], dtype=np.float32)
    actions_full = np.asarray(payload["actions_full"], dtype=np.float32)
    if actions.ndim != 2 or actions.shape[1] != ACTION_DIM or actions.shape[0] < 1:
        raise ValueError(f"actions must be (T,{ACTION_DIM}) with T>=1, got {actions.shape}")
    T = int(actions.shape[0])
    if actions_full.shape != (T, ACTION_FULL_DIM):
        raise ValueError(f"actions_full must be (T,{ACTION_FULL_DIM}), got {actions_full.shape}")
    obs = payload.get("obs") or {}
    for key in OBS_KEYS:
        if key not in obs:
            raise ValueError(f"payload obs missing required key {key!r}")
    for key, arr in obs.items():
        a = np.asarray(arr)
        if a.shape[0] != T:
            raise ValueError(f"obs/{key} has {a.shape[0]} rows, expected T={T}")
    cameras = payload.get("camera_obs") or {}
    for key in camera_keys:
        if key not in cameras:
            raise ValueError(f"camera_obs missing required key {key!r}")
        a = np.asarray(cameras[key])
        if a.shape != (T, *IMAGE_SHAPE):
            raise ValueError(f"camera_obs/{key} must be ({T}, {IMAGE_SHAPE[0]}, {IMAGE_SHAPE[1]}, 3), got {a.shape}")
        if a.dtype != np.uint8:
            raise ValueError(f"camera_obs/{key} must be uint8 RGB, got {a.dtype}")
    ep.attrs["data_source"] = data_source
    ep.attrs["predicate_version"] = str(predicate_version)
    ep.attrs["success"] = True
    ep.attrs["strict_success"] = True
    ep.attrs["task"] = str(task)
    ep.attrs["num_samples"] = T
    ep.attrs["camera_keys"] = list(camera_keys)
    for key, value in (attrs or {}).items():
        if value is not None:
            ep.attrs[str(key)] = value
    ep.create_dataset("actions", data=actions)
    ep.create_dataset("actions_full", data=actions_full)
    obs_group = ep.create_group("obs")
    for key in sorted(obs):
        obs_group.create_dataset(key, data=np.asarray(obs[key], dtype=np.float32))
    cam_group = ep.create_group("camera_obs")
    for key in sorted(cameras):
        cam_group.create_dataset(key, data=np.asarray(cameras[key], dtype=np.uint8))
    _write_state_tree(ep, "initial_state", payload["initial_state"])
    _write_state_tree(ep, "states", payload["states"])
    if "drawer_joint_pos" in payload:
        drawer = np.asarray(payload["drawer_joint_pos"], dtype=np.float32)
        if drawer.shape[0] != T:
            raise ValueError(f"drawer_joint_pos has {drawer.shape[0]} rows, expected T={T}")
        ep["states"].create_dataset("drawer_joint_pos", data=drawer)
    return {
        "episode_key": episode_key,
        "num_samples": T,
        "obs_keys": sorted(obs),
        "camera_shapes": {k: list(np.asarray(cameras[k]).shape) for k in sorted(cameras)},
    }


def evaluate_episode_predicate(
    drawer_joint_traj: Sequence[float] | np.ndarray,
    *,
    joint_lower: float,
    joint_upper: float,
    control_dt: float,
    params: Mapping[str, Any] | None = None,
    task: str = DRAWER_TASK,
) -> dict[str, Any]:
    """Apply the pre-registered strict predicate to one episode's drawer-joint trajectory."""
    from policy.manipulation.skills.articulated_open.success import (
        articulated_open_success,
    )

    result = articulated_open_success(
        {
            "joint_pos": np.asarray(drawer_joint_traj, dtype=np.float64),
            "joint_lower": float(joint_lower),
            "joint_upper": float(joint_upper),
            "dt": float(control_dt),
            "task": str(task),
        },
        params=params,
        task=task,
    )
    return {
        "success": bool(result.success),
        "max_fraction": float(result.max_fraction),
        "held_s": float(result.held_s),
        "reached_75": bool(result.reached_75),
        "reason": str(result.reason),
    }


def write_manifest(
    path: str | Path,
    *,
    n_episodes: int,
    attempts: int,
    successes_observed: int,
    num_envs: int,
    num_envs_history: Sequence[int],
    seed: int,
    checkpoint: str,
    hdf5_path: str | Path,
    task: str = DRAWER_TASK,
    steps: int = 600,
) -> Path:
    """Write the required dataset manifest next to the HDF5 (counts + closed-start success rate)."""
    from policy.manipulation.datasets.schema import save_manifest

    if int(n_episodes) < 1:
        raise ValueError("manifest requires at least one written episode")
    payload = {
        "data_source": "rl_teacher",
        "skill": "articulated_open",
        "task": str(task),
        "n_episodes": int(n_episodes),
        "camera_keys": _public_camera_keys(),
        "image_shape": list(IMAGE_SHAPE),
        "fps": float(CONTROL_RATE_HZ),
        "action_dim": ACTION_DIM,
        "obs_dim": OBS_DIM,
        "actions_full_dim": ACTION_FULL_DIM,
        "success_only": True,
        "predicate_version": PREDICATE_VERSION,
        "created_with": "record_teacher_rollouts.py",
        "hdf5_file": Path(hdf5_path).name,
        "successes_observed": int(successes_observed),
        "attempts": int(attempts),
        "success_fraction_attempts": (float(successes_observed) / float(attempts)) if attempts else 0.0,
        "num_envs": int(num_envs),
        "num_envs_history": [int(v) for v in num_envs_history],
        "seed": int(seed),
        "seeds": [int(seed)],
        "teacher_checkpoint": str(checkpoint),
        "control_rate_hz": CONTROL_RATE_HZ,
        "control_dt_s": CONTROL_DT_S,
        "max_episode_steps": int(steps),
        "env_id": TASK_ID_DRAWER if task == "drawer" else TASK_ID_DOOR,
    }
    save_manifest(Path(path), payload)
    return Path(path)


# ---------------------------------------------------------------------------------------------------------
# Simulator-side implementation (lazy heavy imports; UNTESTED IN SIMULATOR)
# ---------------------------------------------------------------------------------------------------------
def _to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


def _new_buffer() -> dict[str, Any]:
    return {
        "actions_full": [],
        "obs": {key: [] for key in OBS_KEYS},
        "camera_frames": {key: [] for key in CAMERA_KEYS},
        "state_rows": [],
        "initial_state": None,
        "drawer_traj": [],
    }


def _append_pre_step(
    buffer: dict[str, Any],
    *,
    action_full: np.ndarray,
    state: Mapping[str, Any],
    frame_map: Mapping[str, np.ndarray],
) -> None:
    if buffer["initial_state"] is None:
        buffer["initial_state"] = {
            k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in state.items()
        }
    row = obs_row(state)
    for key in OBS_KEYS:
        buffer["obs"][key].append(row[key])
    for key in CAMERA_KEYS:
        buffer["camera_frames"][key].append(np.asarray(frame_map[key], dtype=np.uint8).copy())
    buffer["actions_full"].append(np.asarray(action_full, dtype=np.float32).copy())
    buffer["state_rows"].append(
        {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in state.items()}
    )
    buffer["drawer_traj"].append(float(state["drawer_joint_pos"]))


def _buffer_payload(buffer: Mapping[str, Any]) -> dict[str, Any]:
    obs_rows = [
        {key: buffer["obs"][key][i] for key in OBS_KEYS}
        for i in range(len(buffer["actions_full"]))
    ]
    return build_episode_payload(
        actions_full=np.stack(buffer["actions_full"], axis=0),
        obs_rows=obs_rows,
        camera_frames=buffer["camera_frames"],
        state_rows=buffer["state_rows"],
        initial_state=buffer["initial_state"],
    )


def _grab_camera_frames(
    env: Any, num_envs: int, camera_keys: Sequence[str], resolution: int = CAMERA_RESOLUTION
) -> dict[str, list[np.ndarray]]:
    from common.cerberus_description.sensors.camera_proof import rgb_to_uint8

    try:
        env.sim.render()
    except Exception:  # noqa: BLE001 - render is best-effort; sensors may already hold fresh frames
        pass
    out: dict[str, list[np.ndarray]] = {key: [] for key in camera_keys}
    for key in camera_keys:
        sensor = env.scene[CAMERA_SCENE[key]]
        raw = _to_numpy(sensor.data.output["rgb"])
        if raw.ndim == 4:
            if raw.shape[0] != num_envs:
                raise RuntimeError(
                    f"{key} batch {raw.shape[0]} != num_envs {num_envs}"
                )
            frames = [raw[i] for i in range(num_envs)]
        elif raw.ndim == 3 and num_envs == 1:
            frames = [raw]
        else:
            raise RuntimeError(f"{key} output must be (N,H,W,C) or (H,W,C), got {raw.shape}")
        for i, frame in enumerate(frames):
            rgb = rgb_to_uint8(frame)
            if rgb.shape != (resolution, resolution, 3):
                raise RuntimeError(
                    f"{key} env {i} frame shape {rgb.shape} != ({resolution},{resolution},3)"
                )
            out[key].append(rgb)
    return out


def _read_env_state_arrays(env: Any) -> dict[str, np.ndarray]:
    from common.cerberus_compat.isaac_data import as_tensor

    robot = env.robot
    cab = env.cabinet
    root_pose_w = _to_numpy(as_tensor(robot.data.root_pos_w)).astype(np.float64)
    root_quat_w = _to_numpy(as_tensor(robot.data.root_quat_w)).astype(np.float64)
    root_lin_w = _to_numpy(as_tensor(robot.data.root_lin_vel_w)).astype(np.float64)
    root_ang_w = _to_numpy(as_tensor(robot.data.root_ang_vel_w)).astype(np.float64)
    cab_root_pos = _to_numpy(as_tensor(cab.data.root_pos_w)).astype(np.float64)
    cab_root_quat = _to_numpy(as_tensor(cab.data.root_quat_w)).astype(np.float64)
    cab_lin = _to_numpy(as_tensor(cab.data.root_lin_vel_w)).astype(np.float64)
    cab_ang = _to_numpy(as_tensor(cab.data.root_ang_vel_w)).astype(np.float64)
    return {
        "root_pos": root_pose_w,
        "root_quat": root_quat_w,
        "root_lin": root_lin_w,
        "root_ang": root_ang_w,
        "robot_jp": _to_numpy(as_tensor(robot.data.joint_pos)).astype(np.float64),
        "robot_jv": _to_numpy(as_tensor(robot.data.joint_vel)).astype(np.float64),
        "cab_root_pos": cab_root_pos,
        "cab_root_quat": cab_root_quat,
        "cab_lin": cab_lin,
        "cab_ang": cab_ang,
        "cab_jp": _to_numpy(as_tensor(cab.data.joint_pos)).astype(np.float64),
        "cab_jv": _to_numpy(as_tensor(cab.data.joint_vel)).astype(np.float64),
        "ee_pos": _to_numpy(as_tensor(env.ee_frame.data.target_pos_w))[:, 0, :].astype(np.float64),
        "ee_quat": _to_numpy(as_tensor(env.ee_frame.data.target_quat_w))[:, 0, :].astype(np.float64),
        "handle_pos": _to_numpy(as_tensor(env.cabinet_frame.data.target_pos_w))[:, 0, :].astype(np.float64),
        "handle_quat": _to_numpy(as_tensor(env.cabinet_frame.data.target_quat_w))[:, 0, :].astype(np.float64),
    }


def _state_for_env(
    arrays: Mapping[str, np.ndarray],
    env_i: int,
    *,
    arm_ids: Sequence[int],
    grip_ids: Sequence[int],
    target_joint_id: int,
) -> dict[str, Any]:
    robot_jp = arrays["robot_jp"][env_i]
    return {
        "root_pos": arrays["root_pos"][env_i],
        "root_quat": arrays["root_quat"][env_i],
        "root_lin": arrays["root_lin"][env_i],
        "root_ang": arrays["root_ang"][env_i],
        "robot_jp": robot_jp,
        "robot_jv": arrays["robot_jv"][env_i],
        "cab_root_pos": arrays["cab_root_pos"][env_i],
        "cab_root_quat": arrays["cab_root_quat"][env_i],
        "cab_lin": arrays["cab_lin"][env_i],
        "cab_ang": arrays["cab_ang"][env_i],
        "cab_jp": arrays["cab_jp"][env_i],
        "cab_jv": arrays["cab_jv"][env_i],
        "arm_q": robot_jp[np.asarray(arm_ids, dtype=np.int64)],
        "grip_q": robot_jp[np.asarray(grip_ids, dtype=np.int64)],
        "ee_pos": arrays["ee_pos"][env_i],
        "ee_quat": arrays["ee_quat"][env_i],
        "handle_pos": arrays["handle_pos"][env_i],
        "handle_quat": arrays["handle_quat"][env_i],
        "drawer_joint_pos": float(arrays["cab_jp"][env_i, int(target_joint_id)]),
    }


def _is_memory_error(exc: BaseException) -> bool:
    msg = f"{type(exc).__name__}: {exc}".lower()
    return any(
        token in msg
        for token in (
            "out of memory",
            "outofmemory",
            "cuda error",
            "memory allocation",
            "failed to allocate",
            "insufficient memory",
            "vram",
            "oom",
        )
    )


def _create_env(
    args: argparse.Namespace,
    *,
    num_envs: int,
    effective_cfg_path: Path,
    effective_cfg: Mapping[str, Any],
    camera_names: Sequence[str] | None = None,
) -> tuple[Any, Any]:
    import policy.manipulation.skills.articulated_open.staged_reset_buffer as srb

    srb.DEFAULT_TEACHER_CONFIG = effective_cfg_path
    from common.cerberus_compat.cfg_registry import load_env_cfg
    from policy.manipulation.skills.articulated_open import register
    from policy.manipulation.skills.articulated_open.teacher_env import (
        ArticulatedOpenTeacherEnv,
    )

    register.register_all()
    task_id = TASK_ID_DRAWER if str(args.task) == "drawer" else TASK_ID_DOOR
    env_cfg = load_env_cfg(task_id)
    if not getattr(env_cfg, "cameras_enabled", False):
        raise RuntimeError(
            "env_cfg cameras_enabled is false; effective teacher config must set recipe.cameras=true"
        )
    env_cfg.scene.num_envs = int(num_envs)
    env_cfg.seed = int(args.seed)
    if hasattr(env_cfg, "sim") and hasattr(env_cfg.sim, "device"):
        env_cfg.sim.device = str(args.device)
    control_dt = float(env_cfg.sim.dt) * int(env_cfg.decimation)
    env_cfg.episode_length_s = float(args.steps) * control_dt
    if common.zero_handle_friction_requested(effective_cfg) and not common.zero_out_handle_friction_cfg(env_cfg):
        raise RuntimeError("zero_handle_friction: env cfg has no cabinet_physics_material params")
    env = ArticulatedOpenTeacherEnv(
        env_cfg,
        leg_models=args.leg_models,
        seed=int(args.seed),
        staged_reset=False,
        experiment_tag="record_teacher_rollouts",
    )
    if camera_names is None:
        from policy.manipulation.skills.articulated_open.env_cfg import drawer_camera_specs

        camera_names = tuple(drawer_camera_specs().keys())
    for name in camera_names:
        try:
            env.scene[name]
        except KeyError as exc:
            raise RuntimeError(f"camera sensor {name!r} from the env camera specs is missing from env scene") from exc
    # Warm-up reset + first camera read so camera/RTX memory failures fall inside the 16/8/4
    # fallback loop instead of at the first rollout step. The Rsl wrapper resets again later.
    env.reset()
    warmup_keys = [key for key, sensor in CAMERA_SCENE.items() if sensor in camera_names]
    if warmup_keys:
        _grab_camera_frames(env, int(num_envs), warmup_keys)
    return env, env_cfg


def _write_summary(payload: Mapping[str, Any], path: str | Path) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, out)


def run_live(args: argparse.Namespace, app: Any = None) -> int:
    import h5py
    import torch
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

    from common.cerberus_compat.cfg_registry import load_agent_cfg
    from common.cerberus_compat.rsl_rl_compat import (
        check_checkpoint_format,
        make_runner,
    )
    from common.cerberus_description.go2_arx5_spec import (
        ARX5_ARM_JOINTS,
        GRIPPER_JOINT_NAMES,
    )
    from policy.manipulation.skills.articulated_open.success import load_strict_success

    args = argparse.Namespace(**vars(args))
    out = Path(str(args.out))
    out.parent.mkdir(parents=True, exist_ok=True)
    effective_cfg_path, effective_cfg = prepare_effective_teacher_config(
        args.teacher_config, out.with_suffix(".teacher_effective.yaml")
    )
    candidates = _num_env_candidates(args.num_envs)
    env = None
    env_cfg = None
    chosen_num_envs = None
    num_envs_history: list[int] = []
    for n in candidates:
        num_envs_history.append(int(n))
        try:
            env, env_cfg = _create_env(
                args, num_envs=int(n), effective_cfg_path=effective_cfg_path,
                effective_cfg=effective_cfg,
            )
            chosen_num_envs = int(n)
            print(f"[record-teacher] built env with num_envs={chosen_num_envs}", flush=True)
            break
        except BaseException as exc:
            if env is not None:
                try:
                    env.close()
                except Exception:  # noqa: BLE001
                    pass
                env = None
            if not _is_memory_error(exc):
                raise
            print(
                f"[record-teacher] num_envs={n} failed ({type(exc).__name__}: {exc}); "
                f"trying next camera-memory candidate",
                flush=True,
            )
            gc.collect()
            try:
                torch.cuda.empty_cache()
            except Exception:  # noqa: BLE001
                pass
    if env is None or env_cfg is None or chosen_num_envs is None:
        raise RuntimeError(f"could not build camera env with any candidate {candidates}")
    num_envs = int(chosen_num_envs)

    # Load the checkpoint exactly as scripts/eval_teacher.py does (deterministic inference policy).
    task_id = TASK_ID_DRAWER if str(args.task) == "drawer" else TASK_ID_DOOR
    agent_cfg = load_agent_cfg(task_id)
    agent_cfg.logger = "tensorboard"
    agent_cfg.device = str(args.device)
    agent_cfg.seed = int(args.seed)
    if not isinstance(getattr(agent_cfg, "obs_groups", None), dict):
        agent_cfg.obs_groups = {"actor": ["policy"], "critic": ["policy"]}
    vec = RslRlVecEnvWrapper(env)
    vec.num_actions = int(env.action_dim)
    check_checkpoint_format(str(args.checkpoint))
    runner = make_runner(vec, agent_cfg, log_dir=None, device=str(args.device))
    runner.load(str(args.checkpoint))
    policy = runner.get_inference_policy(device=str(args.device))
    obs = vec.get_observations().to(str(args.device))

    random.seed(int(args.seed))
    np.random.seed(int(args.seed) % (2**32 - 1))
    torch.manual_seed(int(args.seed))

    arm_ids, arm_names = env.robot.find_joints(list(ARX5_ARM_JOINTS), preserve_order=True)
    grip_ids, grip_names = env.robot.find_joints(list(GRIPPER_JOINT_NAMES), preserve_order=True)
    if list(arm_names) != list(ARX5_ARM_JOINTS) or list(grip_names) != list(GRIPPER_JOINT_NAMES):
        raise RuntimeError(f"joint order mismatch: arm={arm_names} grip={grip_names}")
    joint_names = list(getattr(env.robot, "joint_names", []))
    if not joint_names:
        try:
            joint_names = list(_to_numpy(env.robot.data.joint_names))
        except Exception:  # noqa: BLE001
            joint_names = []
    control_dt = float(env.step_dt)
    params = load_strict_success()
    target = int(args.num_rollouts)
    max_attempts = target * MAX_ATTEMPTS_MULTIPLIER

    buffers = [_new_buffer() for _ in range(num_envs)]
    pending_reset_ids: set[int] = set()
    original_reset = env._reset_idx

    def _capture_reset_states(env_ids: Any) -> Any:
        from common.cerberus_compat.isaac_data import as_tensor

        if isinstance(env_ids, slice):
            ids = range(num_envs)
        elif hasattr(env_ids, "detach"):
            ids = [int(v) for v in _to_numpy(env_ids).reshape(-1).tolist()]
        else:
            ids = [int(v) for v in np.asarray(env_ids).reshape(-1).tolist()]
        q_all = _to_numpy(as_tensor(env.cabinet.data.joint_pos))
        for idx in ids:
            if 0 <= idx < num_envs:
                pending_reset_ids.add(int(idx))
                buffers[int(idx)]["drawer_traj"].append(float(q_all[int(idx), int(env.target_joint_id)]))
        return original_reset(env_ids)

    env._reset_idx = _capture_reset_states

    out.parent.mkdir(parents=True, exist_ok=True)
    file_obj = h5py.File(str(out), "w")
    data = file_obj.create_group("data")
    data.attrs["env_args"] = json.dumps(
        {
            "env_name": "articulated_open_drawer",
            "type": 2,
            "sim_args": {
                "dt": float(getattr(env_cfg.sim, "dt", 0.01)),
                "decimation": int(getattr(env_cfg, "decimation", 5)),
                "render_interval": int(getattr(env_cfg.sim, "render_interval", 2)),
                "num_envs": num_envs,
            },
        }
    )
    file_obj.attrs["data_source"] = "rl_teacher"
    file_obj.attrs["predicate_version"] = PREDICATE_VERSION
    file_obj.attrs["teacher_checkpoint"] = str(args.checkpoint)
    file_obj.attrs["task"] = str(args.task)
    file_obj.attrs["env_id"] = task_id
    file_obj.attrs["control_rate_hz"] = CONTROL_RATE_HZ
    file_obj.attrs["control_dt_s"] = control_dt
    file_obj.attrs["camera_keys"] = json.dumps(_public_camera_keys())
    file_obj.attrs["joint_names"] = json.dumps(joint_names)
    file_obj.attrs["arm_joint_names"] = json.dumps(list(ARX5_ARM_JOINTS))
    file_obj.attrs["gripper_joint_names"] = json.dumps(list(GRIPPER_JOINT_NAMES))
    file_obj.attrs["action_names"] = json.dumps(
        [*ARX5_ARM_JOINTS, "gripper", "base_lin_vel_x", "base_lin_vel_y", "base_ang_vel_z"]
    )

    written = 0
    attempts = 0
    successes_observed = 0
    steps_looped = 0
    t0 = time.monotonic()
    closed_start_checked = False
    try:
        with torch.inference_mode():
            while written < target and attempts < max_attempts:
                actions = policy(obs)
                act_np = _to_numpy(actions).astype(np.float32).reshape(num_envs, ACTION_FULL_DIM)
                state_arrays = _read_env_state_arrays(env)
                frames = _grab_camera_frames(env, num_envs, CAMERA_KEYS)
                if not closed_start_checked:
                    frac0 = env._joint_fraction_numpy()
                    if float(np.max(np.abs(frac0))) > 1e-6:
                        raise RuntimeError(
                            f"rollout did not start closed: initial drawer fraction max={float(np.max(frac0))}"
                        )
                    closed_start_checked = True
                for i in range(num_envs):
                    state = _state_for_env(
                        state_arrays,
                        i,
                        arm_ids=arm_ids,
                        grip_ids=grip_ids,
                        target_joint_id=int(env.target_joint_id),
                    )
                    frame_map = {key: frames[key][i] for key in CAMERA_KEYS}
                    _append_pre_step(
                        buffers[i], action_full=act_np[i], state=state, frame_map=frame_map
                    )
                obs, _rew, dones, _extras = vec.step(actions.to(str(args.device)))
                steps_looped += 1
                dones_np = _to_numpy(dones).astype(bool).reshape(-1)
                for i in range(num_envs):
                    if not dones_np[i]:
                        continue
                    buf = buffers[i]
                    if not buf["actions_full"]:
                        continue
                    info = evaluate_episode_predicate(
                        buf["drawer_traj"],
                        joint_lower=float(env.joint_lower),
                        joint_upper=float(env.joint_upper),
                        control_dt=control_dt,
                        params=params,
                        task=str(args.task),
                    )
                    attempts += 1
                    if info["success"]:
                        successes_observed += 1
                        if written < target:
                            payload = _buffer_payload(buf)
                            idx = written
                            demo_key = f"demo_{idx}"
                            ginfo = write_episode_group(
                                file_obj,
                                demo_key,
                                payload,
                                data_source="rl_teacher",
                                predicate_version=PREDICATE_VERSION,
                                task=str(args.task),
                                attrs={
                                    "max_fraction": float(info["max_fraction"]),
                                    "held_s": float(info["held_s"]),
                                    "reached_75": bool(info["reached_75"]),
                                    "teacher_checkpoint": str(args.checkpoint),
                                    "control_rate_hz": CONTROL_RATE_HZ,
                                    "control_dt_s": control_dt,
                                    "env_id": task_id,
                                    "env_index": int(i),
                                    "attempt": int(attempts),
                                    "seed": int(args.seed),
                                },
                            )
                            written += 1
                            print(
                                f"[record-teacher] wrote {ginfo['episode_key']} T={ginfo['num_samples']} "
                                f"max_frac={info['max_fraction']:.3f} held_s={info['held_s']:.2f} "
                                f"successes={written}/{target} attempts={attempts}",
                                flush=True,
                            )
                    buffers[i] = _new_buffer()
                    pending_reset_ids.discard(int(i))
                if steps_looped % 100 == 0:
                    print(
                        f"[record-teacher] steps={steps_looped} successes={written}/{target} "
                        f"attempts={attempts}/{max_attempts}",
                        flush=True,
                    )
                if attempts >= max_attempts:
                    break
        elapsed = time.monotonic() - t0
        file_obj.attrs["num_episodes"] = written
        file_obj.attrs["attempts"] = attempts
        file_obj.attrs["successes_observed"] = successes_observed
        file_obj.attrs["success_fraction_attempts"] = (
            float(successes_observed) / float(attempts) if attempts else 0.0
        )
        file_obj.attrs["num_envs"] = num_envs
        file_obj.attrs["num_envs_history"] = json.dumps(num_envs_history)
        file_obj.attrs["seed"] = int(args.seed)
    finally:
        try:
            file_obj.close()
        finally:
            try:
                env._reset_idx = original_reset
                env.close()
            except Exception:  # noqa: BLE001
                pass
    manifest_path = out.parent / "manifest.yaml"
    if written > 0:
        write_manifest(
            manifest_path,
            n_episodes=written,
            attempts=attempts,
            successes_observed=successes_observed,
            num_envs=num_envs,
            num_envs_history=num_envs_history,
            seed=int(args.seed),
            checkpoint=str(args.checkpoint),
            hdf5_path=out,
            task=str(args.task),
            steps=int(args.steps),
        )
    summary = {
        "schema": "cerberus.articulated_open.record_teacher_rollouts/1",
        "status": "MEASURED",
        "label": "UNTESTED IN SIMULATOR",
        "hdf5": str(out),
        "manifest_path": str(manifest_path) if written > 0 else None,
        "effective_teacher_config": str(effective_cfg_path),
        "checkpoint": str(args.checkpoint),
        "task": str(args.task),
        "num_rollouts_target": target,
        "num_episodes_written": written,
        "attempts": attempts,
        "max_attempts": max_attempts,
        "successes_observed": successes_observed,
        "success_fraction_attempts": (
            float(successes_observed) / float(attempts) if attempts else 0.0
        ),
        "num_envs": num_envs,
        "num_envs_candidates": candidates,
        "num_envs_history": num_envs_history,
        "steps_looped": steps_looped,
        "wall_clock_s": round(time.monotonic() - t0, 3),
        "seed": int(args.seed),
        "target_reached": bool(written >= target),
    }
    _write_summary(summary, out.with_suffix(".summary.json"))
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    return 0 if written >= target else 1


def build_parser(add_launcher: bool = False) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, conflict_handler="resolve")
    ap.add_argument("--checkpoint", required=True, help="teacher checkpoint (model_<it>.pt)")
    ap.add_argument("--out", required=True, help="output HDF5 path (e.g. .../drawer_500.hdf5)")
    ap.add_argument("--task", choices=("drawer", "door"), default="drawer")
    ap.add_argument("--num-rollouts", type=int, default=500)
    ap.add_argument("--num-envs", type=int, default=0,
                    help="parallel envs; 0 = auto try 16, 8, 4 (camera memory budget)")
    ap.add_argument("--steps", type=int, default=600, help="max control steps per episode (20 Hz)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--leg_models", default=None)
    ap.add_argument("--teacher_config", default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--headless", action="store_true", default=False,
                    help="Kit launcher compat flag (ignored harmlessly)")
    ap.add_argument("--enable_cameras", action="store_true", default=True,
                    help="enable Kit cameras for the selected arm wrist camera (required; default on)")
    ap.add_argument("--dry-run", "--dry_run", dest="dry_run", action="store_true")
    if add_launcher:
        from common.cerberus_compat.launcher import add_launcher_args

        add_launcher_args(ap)
        # Cameras are required for this recorder; launcher arg parser may reset the default.
        ap.set_defaults(enable_cameras=True)
    return ap


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    pre_parser = build_parser(add_launcher=False)
    pre_args, _unknown = pre_parser.parse_known_args(argv)
    validate_args(pre_args)
    if pre_args.dry_run:
        print(json.dumps(build_plan(pre_args), indent=2, sort_keys=True))
        return 0
    if not Path(str(pre_args.checkpoint)).is_file():
        print(f"[record-teacher] checkpoint not found: {pre_args.checkpoint}", file=sys.stderr, flush=True)
        return 2
    if pre_args.teacher_config and not Path(str(pre_args.teacher_config)).is_file():
        print(f"[record-teacher] teacher config not found: {pre_args.teacher_config}", file=sys.stderr, flush=True)
        return 2
    parser = build_parser(add_launcher=True)
    args = parser.parse_args(argv)
    validate_args(args)
    args.enable_cameras = True  # camera rig is required
    if not getattr(args, "device", None):
        args.device = "cuda:0"
    from isaaclab.app import AppLauncher

    launcher = AppLauncher(args)
    app = launcher.app
    try:
        return run_live(args, app)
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
