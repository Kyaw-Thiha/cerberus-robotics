"""Pure CPU helpers for the P3b/P4-IK replay, coverage and carry scripts.

No torch/isaaclab/gymnasium imports; heavy HDF5/parquet readers import lazily.
"""

from __future__ import annotations

import importlib.util
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import yaml

_REPO_ROOT = Path(__file__).resolve().parents[3]
_LEG_BRIDGE_PATH = _REPO_ROOT / "policy/manipulation/skills/articulated_open/leg_bridge.py"
# Parquet/HDF5 observation.state column positions (fused runtime order). These are a data-layout
# constant; the simulator side resolves joint1..joint6 by name from robot.joint_names and asserts
# equality with this tuple before replay (play_v2_harness.resolve_arm_joint_indices).
ARM_JOINT_INDICES: tuple[int, ...] = (8, 13, 14, 15, 16, 17)
ARM_JOINT_WIDTH = 20
CAPABILITY_CARRY_CONFIG = "configs/capabilities/jeplo_adapted.yaml"
CARRY_SPEED_NAMES: tuple[str, ...] = ("min", "midpoint", "max")
CARRY_RETAIN_TOL_M = 0.05
_CONTROL_DT_S = 0.02

_LEG_BRIDGE: Any | None = None


def _leg_bridge():
    global _LEG_BRIDGE
    if _LEG_BRIDGE is None:
        spec = importlib.util.spec_from_file_location("_leg_bridge_for_replay_core", _LEG_BRIDGE_PATH)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        _LEG_BRIDGE = module
    return _LEG_BRIDGE


def _demo_sort_key(name: str) -> tuple[int, Any]:
    tail = str(name).rsplit("_", 1)[-1]
    return (0, int(tail)) if tail.isdigit() else (1, str(name))


def load_hdf5_arm_trajectories(hdf5_path: str | Path) -> list[np.ndarray]:
    """Arm joint targets (T, 6) from data/demo_N/obs/joint_pos; same layout P4 replayed."""
    import h5py

    path = Path(hdf5_path)
    if not path.is_file():
        raise FileNotFoundError(f"demo HDF5 not found: {path}")
    trajs: list[np.ndarray] = []
    with h5py.File(path, "r") as fh:
        data = fh.get("data")
        if data is None:
            raise ValueError(f"{path}: missing data group")
        for name in sorted((k for k in data if str(k).startswith("demo")), key=_demo_sort_key):
            group = data[name]
            if "obs/joint_pos" not in group or "actions" not in group:
                continue
            raw = np.asarray(group["obs/joint_pos"][()], dtype=np.float64)
            if raw.ndim == 2 and raw.shape[0] > 1 and raw.shape[1] > max(ARM_JOINT_INDICES):
                trajs.append(raw[:, list(ARM_JOINT_INDICES)].copy())
    if not trajs:
        raise ValueError(f"{path}: no demo obs/joint_pos trajectories found")
    return trajs


def load_hdf5_ik_actions(hdf5_path: str | Path) -> list[np.ndarray]:
    """Recorded 7-D IK actions (6 relative pose + binary gripper) from data/demo_N/actions."""
    import h5py

    path = Path(hdf5_path)
    if not path.is_file():
        raise FileNotFoundError(f"demo HDF5 not found: {path}")
    actions: list[np.ndarray] = []
    with h5py.File(path, "r") as fh:
        data = fh.get("data")
        if data is None:
            raise ValueError(f"{path}: missing data group")
        for name in sorted((k for k in data if str(k).startswith("demo")), key=_demo_sort_key):
            group = data[name]
            if "actions" not in group:
                continue
            raw = np.asarray(group["actions"][()], dtype=np.float64)
            if raw.ndim == 2 and raw.shape[0] > 1 and raw.shape[1] == 7:
                actions.append(raw.copy())
    if not actions:
        raise ValueError(f"{path}: no 7-D demo actions found")
    return actions


def load_parquet_demo_arrays(parquet_path: str | Path) -> dict[str, np.ndarray]:
    """States/actions from the s18 LeRobot v3 parquet (scripted_n200)."""
    import pyarrow.parquet as pq

    table = pq.read_table(str(parquet_path))
    d = table.to_pydict()
    states = np.asarray(d["observation.state"], dtype=np.float64)
    actions = np.asarray(d["action"], dtype=np.float64)
    if states.ndim != 2 or states.shape[1] != 49 or actions.shape[1] != 7:
        raise ValueError(f"unexpected parquet shapes states={states.shape} actions={actions.shape}")
    return {
        "arm_joint_pos": states[:, list(ARM_JOINT_INDICES)],
        "arm_joint_vel": states[:, 20:40][:, list(ARM_JOINT_INDICES)],
        "eef_pos": states[:, 40:43],
        "actions": actions,
        "episode_index": np.asarray(d["episode_index"], dtype=np.int64),
    }


def load_parquet_arm_trajectories(parquet_path: str | Path) -> list[np.ndarray]:
    """Per-episode (T, 6) arm trajectories from the LeRobot state parquet."""
    arr = load_parquet_demo_arrays(parquet_path)
    ep = arr["episode_index"]
    return [arr["arm_joint_pos"][ep == e].copy() for e in np.unique(ep)]


def tile_trajectories(trajectories: Sequence[np.ndarray], num_envs: int, steps: int) -> np.ndarray:
    """(steps, num_envs, 6) targets cycling demos and holding the last value when short (P4 rule)."""
    if not trajectories:
        raise ValueError("at least one demo trajectory is required")
    out = np.zeros((int(steps), int(num_envs), 6), dtype=np.float64)
    for env_id in range(int(num_envs)):
        traj = np.asarray(trajectories[env_id % len(trajectories)], dtype=np.float64)
        if traj.ndim != 2 or traj.shape[1] != 6:
            raise ValueError(f"trajectory must be (T, 6), got {traj.shape}")
        idx = np.minimum(np.arange(int(steps)), traj.shape[0] - 1)
        out[:, env_id, :] = traj[idx]
    return out


def tile_ik_actions(actions: Sequence[np.ndarray], num_envs: int, steps: int) -> np.ndarray:
    """(steps, num_envs, 7) recorded IK action stream; 1 demo frame per control step, last held."""
    if not actions:
        raise ValueError("at least one IK action trajectory is required")
    out = np.zeros((int(steps), int(num_envs), 7), dtype=np.float64)
    for env_id in range(int(num_envs)):
        traj = np.asarray(actions[env_id % len(actions)], dtype=np.float64)
        if traj.ndim != 2 or traj.shape[1] != 7:
            raise ValueError(f"IK actions must be (T, 7), got {traj.shape}")
        idx = np.minimum(np.arange(int(steps)), traj.shape[0] - 1)
        out[:, env_id, :] = traj[idx]
    return out


def sample_gaussian_arm_targets(
    seed: int, num_envs: int, steps: int, *, std: float = 1.0
) -> np.ndarray:
    """(steps, envs, 6) absolute targets with the same Gaussian draw as P3 arm actions."""
    rng = np.random.default_rng(int(seed))
    return rng.normal(0.0, float(std), size=(int(steps), int(num_envs), 6)).astype(np.float32)


def rate_limit_arm_targets(
    raw_targets: Any,
    *,
    initial_q: Any,
    step_limits_rad: Sequence[float] | None = None,
) -> np.ndarray:
    """Run (steps, envs, 6) absolute targets through ArmTargetRateLimiter at 50 Hz."""
    raw = np.asarray(raw_targets, dtype=np.float64)
    if raw.ndim != 3 or raw.shape[2] != 6:
        raise ValueError(f"raw_targets must be (steps, envs, 6), got {raw.shape}")
    init = np.asarray(initial_q, dtype=np.float64)
    if init.shape == (6,):
        init = np.tile(init, (raw.shape[1], 1))
    elif init.shape != (raw.shape[1], 6):
        raise ValueError(f"initial_q must be (6,) or ({raw.shape[1]}, 6), got {init.shape}")
    bridge = _leg_bridge()
    limits = (
        tuple(float(v) for v in bridge.DEFAULT_ARM_STEP_LIMIT_RAD)
        if step_limits_rad is None
        else tuple(float(v) for v in step_limits_rad)
    )
    limiter = bridge.ArmTargetRateLimiter(limits, num_envs=raw.shape[1], initial=init)
    out = np.empty_like(raw, dtype=np.float64)
    for step in range(raw.shape[0]):
        out[step] = limiter.step(raw[step])
    return out


def carry_speeds_from_capability(capability_config: str | Path = CAPABILITY_CARRY_CONFIG) -> dict[str, float]:
    """Carry-test speeds from a policy capability YAML: min, midpoint, max vx (m/s)."""
    path = Path(capability_config)
    if not path.is_absolute():
        path = _REPO_ROOT / path
    if not path.is_file():
        raise FileNotFoundError(f"capability config not found: {path}")
    with open(path, encoding="utf-8") as fh:
        cap = yaml.safe_load(fh) or {}
    try:
        lo = float(cap["min_nonzero_speed"])
        hi = float(cap["max_speed"]["vx"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{path}: missing min_nonzero_speed or max_speed.vx") from exc
    if not (np.isfinite(lo) and np.isfinite(hi)) or lo <= 0.0 or hi <= lo:
        raise ValueError(f"{path}: invalid carry speed bounds min={lo}, max={hi}")
    return {"min": lo, "midpoint": 0.5 * (lo + hi), "max": hi}


def _nearest_distances(points: np.ndarray, reference: np.ndarray, chunk: int = 2048) -> np.ndarray:
    out = np.empty(points.shape[0], dtype=np.float64)
    for start in range(0, points.shape[0], chunk):
        block = points[start:start + chunk]
        dist = np.linalg.norm(block[:, None, :] - reference[None, :, :], axis=2)
        out[start:start + chunk] = dist.min(axis=1)
    return out


def coverage_metrics(
    arm_pos: Any,
    arm_vel: Any,
    eef_pos_rel: Any,
    *,
    poses: Any,
    ee_positions: Any,
    narrow_low: Any,
    narrow_high: Any,
    velocity_limit_rad_s: float = 10.0,
    training_step_limits_rad: Sequence[float] | None = None,
    control_dt_s: float = _CONTROL_DT_S,
    joint_nn_threshold_rad: float = 0.1,
    ee_nn_threshold_m: float = 0.05,
) -> dict[str, Any]:
    """Coverage of replayed demo states against the v2 training reachable-pose set and limits."""
    pos = np.asarray(arm_pos, dtype=np.float64)
    vel = np.asarray(arm_vel, dtype=np.float64)
    eef = np.asarray(eef_pos_rel, dtype=np.float64)
    ref_poses = np.asarray(poses, dtype=np.float64)
    ref_ee = np.asarray(ee_positions, dtype=np.float64)
    low = np.asarray(narrow_low, dtype=np.float64)
    high = np.asarray(narrow_high, dtype=np.float64)
    if pos.ndim != 2 or pos.shape[1] != 6 or vel.shape != pos.shape or eef.shape != (pos.shape[0], 3):
        raise ValueError(
            f"bad shapes arm_pos={pos.shape} arm_vel={vel.shape} eef={eef.shape}"
        )
    n = int(pos.shape[0])
    in_range = (pos >= low) & (pos <= high)
    any_out = ~in_range.all(axis=1)
    nn_joint = _nearest_distances(pos, ref_poses)
    ee_lo, ee_hi = ref_ee.min(axis=0), ref_ee.max(axis=0)
    ee_out_axes = (eef < ee_lo) | (eef > ee_hi)
    ee_out = ee_out_axes.any(axis=1)
    nn_ee = _nearest_distances(eef, ref_ee)
    if training_step_limits_rad is None:
        bridge = _leg_bridge()
        training_step_limits_rad = bridge.DEFAULT_ARM_STEP_LIMIT_RAD
    training_vel_limits = np.asarray(training_step_limits_rad, dtype=np.float64) / float(control_dt_s)
    return {
        "n_frames": n,
        "joint_ranges": {
            "outside_any_frame_count": int(any_out.sum()),
            "outside_any_frame_fraction": float(any_out.mean()),
            "outside_joint_value_fraction": float((~in_range).mean()),
            "outside_any_frame_episode_count": None,
            "per_joint_outside_fraction": [float(v) for v in (~in_range).mean(axis=0)],
            "min_rad": [float(v) for v in pos.min(axis=0)],
            "max_rad": [float(v) for v in pos.max(axis=0)],
        },
        "pose_set": {
            "n_poses": int(ref_poses.shape[0]),
            "nearest_joint_distance_rad": {
                "threshold": float(joint_nn_threshold_rad),
                "outside_fraction": float((nn_joint > joint_nn_threshold_rad).mean()),
                "percentiles": {
                    label: float(np.percentile(nn_joint, p))
                    for label, p in (("p50", 50), ("p95", 95), ("p99", 99), ("max", 100))
                },
                "min": float(nn_joint.min()),
            },
            "ee_bbox_base_frame": {"min_m": [float(v) for v in ee_lo], "max_m": [float(v) for v in ee_hi]},
            "ee_outside_bbox_fraction": float(ee_out.mean()),
            "ee_outside_axes_fraction": [float(v) for v in ee_out_axes.mean(axis=0)],
            "ee_nearest_distance_m": {
                "threshold": float(ee_nn_threshold_m),
                "outside_fraction": float((nn_ee > ee_nn_threshold_m).mean()),
                "percentiles": {
                    label: float(np.percentile(nn_ee, p))
                    for label, p in (("p50", 50), ("p95", 95), ("p99", 99), ("max", 100))
                },
            },
        },
        "velocity": {
            "spec_limit_rad_s": float(velocity_limit_rad_s),
            "outside_spec_fraction": float((np.abs(vel) > float(velocity_limit_rad_s)).any(axis=1).mean()),
            "training_rate_limit_rad_s": [float(v) for v in training_vel_limits],
            "outside_training_rate_fraction": float(
                (np.abs(vel) > training_vel_limits).any(axis=1).mean()
            ),
            "abs_max_rad_s": [float(v) for v in np.abs(vel).max(axis=0)],
            "abs_p99_rad_s": [float(v) for v in np.percentile(np.abs(vel), 99, axis=0)],
        },
    }


def carry_object_retained(
    cube_pos: Any, gripper_pad_pos: Any, *, tol_m: float = CARRY_RETAIN_TOL_M
) -> tuple[np.ndarray, np.ndarray]:
    """Per-env (distance_m, retained) with retained = distance <= tol (5 cm default)."""
    cube = np.asarray(cube_pos, dtype=np.float64)
    pads = np.asarray(gripper_pad_pos, dtype=np.float64)
    if cube.shape != pads.shape or cube.ndim != 2 or cube.shape[1] != 3:
        raise ValueError(f"cube_pos/pad_pos must both be (E, 3), got {cube.shape} and {pads.shape}")
    dist = np.linalg.norm(cube - pads, axis=1)
    return dist, dist <= float(tol_m)


def wilson_report(successes: int, n: int) -> dict[str, Any]:
    from policy.manipulation.eval.harness import wilson_interval

    lo, hi = wilson_interval(int(successes), int(n))
    return {
        "successes": int(successes),
        "n": int(n),
        "rate": float(successes) / float(n) if int(n) > 0 else 0.0,
        "wilson_lo": float(lo),
        "wilson_hi": float(hi),
    }


def carry_report_row(
    *,
    speed_name: str,
    speed_mps: float,
    no_fall: int,
    retained: int,
    tilt_max_deg: Sequence[float],
    n: int,
    source: str,
) -> dict[str, Any]:
    """Assemble one carry-test speed row with rates and max-tilt percentiles."""
    tilt = np.asarray(tilt_max_deg, dtype=np.float64)
    return {
        "speed_name": str(speed_name),
        "speed_mps": float(speed_mps),
        "carry_source": str(source),
        "no_fall": wilson_report(int(no_fall), int(n)),
        "object_retained": wilson_report(int(retained), int(n)),
        "base_tilt_percentiles_deg": {
            label: float(np.percentile(tilt, p))
            for label, p in (("p50", 50), ("p90", 90), ("p95", 95), ("p99", 99), ("max", 100))
        },
        "n": int(n),
    }


__all__ = [
    "ARM_JOINT_INDICES",
    "ARM_JOINT_WIDTH",
    "CAPABILITY_CARRY_CONFIG",
    "CARRY_RETAIN_TOL_M",
    "CARRY_SPEED_NAMES",
    "carry_object_retained",
    "carry_report_row",
    "carry_speeds_from_capability",
    "coverage_metrics",
    "load_hdf5_arm_trajectories",
    "load_hdf5_ik_actions",
    "load_parquet_arm_trajectories",
    "load_parquet_demo_arrays",
    "rate_limit_arm_targets",
    "sample_gaussian_arm_targets",
    "tile_ik_actions",
    "tile_trajectories",
    "wilson_report",
]
