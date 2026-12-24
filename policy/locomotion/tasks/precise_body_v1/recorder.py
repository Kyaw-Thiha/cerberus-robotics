"""Roll out a body by name and write per-step reference shards for the precise controller.

A shard stores every step of a rollout batch (T, N, ...): arm joints, body roll/pitch/height,
base velocity, the joint-body command and the fall flag, with episode ids so the loader can
split by episode and drop fallen ones.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from policy.interfaces.body_command import HAND_POSE_BASE_VEL

ARM_JOINT_NAMES: tuple[str, ...] = ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6")
UNITS: dict[str, str] = {
    "arm_joint_pos": "rad",
    "body_roll": "rad",
    "body_pitch": "rad",
    "body_height": "m",
    "base_lin_vel": "m/s",
    "base_yaw_rate": "rad/s",
    "command": "hand_pos m, hand_quat -, base_lin_vel m/s, base_yaw_rate rad/s",
}
REQUIRED_ARRAYS: tuple[str, ...] = (
    "arm_joint_pos",
    "body_roll",
    "body_pitch",
    "body_height",
    "base_lin_vel",
    "base_yaw_rate",
    "command",
    "fall",
    "episode_id",
    "done",
)

_SHAPE_TAIL: dict[str, tuple[int, ...]] = {
    "arm_joint_pos": (6,),
    "body_roll": (),
    "body_pitch": (),
    "body_height": (),
    "base_lin_vel": (2,),
    "base_yaw_rate": (),
    "command": (HAND_POSE_BASE_VEL.dim,),
    "fall": (),
    "episode_id": (),
    "done": (),
}


def _to_np(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _sha256(path: str | Path | None) -> str | None:
    if path is None:
        return None
    p = Path(path)
    if not p.is_file():
        return None
    digest = hashlib.sha256()
    with open(p, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _roll_pitch(quat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Roll and pitch (rad) from xyzw quaternions, R = Rz @ Ry @ Rx."""
    q = np.asarray(quat, dtype=np.float64)
    q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    roll = np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2.0 * (w * y - z * x), -1.0, 1.0))
    return roll, pitch


def _load_body_by_name(name: str, *, checkpoint: Any = None, device: str | None = None, random_init: bool = False):
    """Build the backend through the existing bodies registry loader (no Isaac import here)."""
    import importlib.util
    import sys

    path = Path(__file__).resolve().parents[3] / "locomotion" / "eval" / "body_common.py"
    module_name = "_precise_body_common"
    module = sys.modules.get(module_name)
    if module is None:
        spec = importlib.util.spec_from_file_location(module_name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
    return module.load_body_backend(name, checkpoint=checkpoint, device=device, random_init=random_init)


def _capture(raw_env: Any, step: int, episode_ids: np.ndarray) -> dict[str, np.ndarray]:
    state = raw_env.body_state()
    num_envs = int(raw_env.num_envs)
    root_pos = _to_np(state["root_pos_w"]).astype(np.float64).reshape(num_envs, 3)
    root_quat = _to_np(state["root_quat_w"]).astype(np.float64).reshape(num_envs, 4)
    lin_vel = _to_np(state["root_lin_vel_b"]).astype(np.float64).reshape(num_envs, 3)
    ang_vel = _to_np(state["root_ang_vel_b"]).astype(np.float64).reshape(num_envs, 3)
    arm_q = _to_np(state["arm_joint_pos"]).astype(np.float32).reshape(num_envs, len(ARM_JOINT_NAMES))
    roll, pitch = _roll_pitch(root_quat)
    terrain = getattr(raw_env, "_terrain", None)
    origin_z = _to_np(terrain.env_origins)[:, 2].astype(np.float64) if terrain is not None else np.zeros(num_envs)
    height = root_pos[:, 2] - origin_z
    pos_cmd = _to_np(state["target_pos_heading"]).astype(np.float32).reshape(num_envs, 3)
    quat_cmd = _to_np(state["target_quat_heading"]).astype(np.float32).reshape(num_envs, 4)
    lin_cmd = _to_np(state["base_lin_vel_cmd"]).astype(np.float32).reshape(num_envs, 2)
    yaw_cmd = _to_np(state["base_yaw_rate_cmd"]).astype(np.float32).reshape(num_envs, 1)
    command = np.concatenate([pos_cmd, quat_cmd, lin_cmd, yaw_cmd], axis=-1)
    HAND_POSE_BASE_VEL.validate(command)
    fall = _to_np(raw_env.fall_mask()).astype(bool).reshape(num_envs)
    return {
        "arm_joint_pos": arm_q,
        "body_roll": roll.astype(np.float32),
        "body_pitch": pitch.astype(np.float32),
        "body_height": height.astype(np.float32),
        "base_lin_vel": lin_vel[:, :2].astype(np.float32),
        "base_yaw_rate": ang_vel[:, 2].astype(np.float32),
        "command": command,
        "fall": fall,
        "episode_id": episode_ids.astype(np.int32).copy(),
    }


def _command_tensor(raw_env: Any, torch: Any):
    state = raw_env.body_state()
    n = int(raw_env.num_envs)
    return torch.cat(
        [
            torch.as_tensor(_to_np(state["target_pos_heading"]), dtype=torch.float32).reshape(n, 3),
            torch.as_tensor(_to_np(state["target_quat_heading"]), dtype=torch.float32).reshape(n, 4),
            torch.as_tensor(_to_np(state["base_lin_vel_cmd"]), dtype=torch.float32).reshape(n, 2),
            torch.as_tensor(_to_np(state["base_yaw_rate_cmd"]), dtype=torch.float32).reshape(n, 1),
        ],
        dim=-1,
    )


def record_rollout(
    body: Any,
    env: Any,
    *,
    steps: int,
    body_name: str,
    checkpoint_path: str | Path | None = None,
    config_hash: str = "",
    rate_hz: float = 50.0,
    joint_names: tuple[str, ...] = ARM_JOINT_NAMES,
    command_fn: Callable[[int, Any], None] | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """Step ``body`` on ``env`` for ``steps`` control steps and return the recorded arrays + metadata."""
    import torch

    if int(steps) < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")
    if tuple(joint_names) != ARM_JOINT_NAMES:
        raise ValueError(f"joint_names must be {list(ARM_JOINT_NAMES)}, got {list(joint_names)}")
    raw_env = env.unwrapped if hasattr(env, "unwrapped") else env
    if raw_env is env:
        raise TypeError("env must expose the raw env as unwrapped")
    if seed is not None and hasattr(env, "seed"):
        env.seed(int(seed))
    num_envs = int(env.num_envs)
    episode_ids = np.zeros(num_envs, dtype=np.int32)

    out = env.reset()
    obs = out[0] if isinstance(out, tuple) else out
    if hasattr(env, "get_observations"):
        obs = env.get_observations()
    body.reset(list(range(num_envs)))

    chunks: dict[str, list[np.ndarray]] = {name: [] for name in REQUIRED_ARRAYS if name != "episode_id"}
    ep_chunks: list[np.ndarray] = []
    for step in range(int(steps)):
        if command_fn is not None:
            command_fn(step, raw_env)
        frame = _capture(raw_env, step, episode_ids)
        for name, values in chunks.items():
            if name in frame:
                values.append(frame[name])
        ep_chunks.append(frame["episode_id"])
        command_t = _command_tensor(raw_env, torch)
        actions = body.act(obs, command_t)
        obs, _reward, dones, _extras = env.step(actions)
        done_np = _to_np(dones).astype(bool).reshape(num_envs)
        chunks["done"].append(done_np)
        episode_ids = episode_ids + done_np.astype(np.int32)

    arrays = {name: np.stack(values, axis=0) for name, values in chunks.items()}
    arrays["episode_id"] = np.stack(ep_chunks, axis=0)
    meta = {
        "schema": 1,
        "body": str(body_name),
        "checkpoint_sha256": _sha256(checkpoint_path),
        "config_hash": str(config_hash),
        "rate_hz": float(rate_hz),
        "joint_names": list(joint_names),
        "units": dict(UNITS),
        "steps": int(steps),
        "num_envs": num_envs,
        "arrays": {name: list(arrays[name].shape) for name in REQUIRED_ARRAYS},
    }
    return {"arrays": arrays, "metadata": meta}


def _check_arrays(arrays: Mapping[str, np.ndarray]) -> None:
    missing = sorted(set(REQUIRED_ARRAYS) - set(arrays))
    if missing:
        raise ValueError(f"rollout shard missing arrays: {missing}")
    steps, num_envs = np.asarray(arrays["arm_joint_pos"]).shape[:2]
    if int(steps) < 1 or int(num_envs) < 1:
        raise ValueError(f"rollout shard has empty shape {(steps, num_envs)}")
    for name in REQUIRED_ARRAYS:
        arr = np.asarray(arrays[name])
        expected = (int(steps), int(num_envs), *_SHAPE_TAIL[name])
        if arr.shape != expected:
            raise ValueError(f"shard array {name!r} shape {arr.shape} != {expected}")
        if arr.dtype.kind == "f" and not np.all(np.isfinite(arr)):
            raise ValueError(f"shard array {name!r} contains non-finite values")


def write_shard(
    directory: str | Path,
    stem: str,
    rollout: Mapping[str, Any],
) -> tuple[Path, Path]:
    """Write one rollout shard as ``<stem>.npz`` plus ``<stem>.yaml`` metadata."""
    missing = sorted(set(REQUIRED_ARRAYS) - set(rollout["arrays"]))
    if missing:
        raise ValueError(f"rollout shard missing arrays: {missing}")
    arrays = {name: np.asarray(rollout["arrays"][name]) for name in REQUIRED_ARRAYS}
    _check_arrays(arrays)
    meta = dict(rollout["metadata"])
    for key in ("body", "checkpoint_sha256", "config_hash", "rate_hz", "joint_names", "units"):
        if key not in meta:
            raise ValueError(f"shard metadata missing {key!r}")
    out_dir = Path(directory)
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / f"{stem}.npz"
    yaml_path = out_dir / f"{stem}.yaml"
    np.savez_compressed(npz_path, **arrays)
    with open(yaml_path, "w", encoding="utf-8") as handle:
        yaml.safe_dump(meta, handle, sort_keys=False)
    return npz_path, yaml_path


__all__ = [
    "ARM_JOINT_NAMES",
    "REQUIRED_ARRAYS",
    "UNITS",
    "record_rollout",
    "write_shard",
]
