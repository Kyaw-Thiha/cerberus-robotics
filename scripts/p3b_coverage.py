#!/usr/bin/env python3
"""Coverage of the P4-replayed scripted demo arm states vs the v2 training envelope (CPU only).

Reads the s18 LeRobot parquet (observation.state = joint_pos 20 + joint_vel 20 + eef_pos 3 +
eef_quat 4 + gripper_pos 2), the S18 box A2 reachable_pose_set.npz and the v2 narrowed joint
ranges. ``--dry-run`` exercises the metrics on a tiny synthetic input with no data files.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import yaml

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT), str(_REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _load_core():
    path = _REPO_ROOT / "policy/locomotion/eval/replay_eval_core.py"
    spec = importlib.util.spec_from_file_location("_replay_eval_core_for_coverage", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


core = _load_core()

DEFAULT_NPZ = "outputs/arm_aware_v2/reachable_pose_set/reachable_pose_set.npz"
DEFAULT_PARQUET = "s18/box_d/il_grid/datasets/scripted_n200/data/chunk-000/file-000.parquet"
DEFAULT_V2_CONFIG = "policy/locomotion/tasks/arm_aware_v2/configs/arm_aware_v2.yaml"


def narrowed_ranges(config: dict) -> tuple[np.ndarray, np.ndarray]:
    names = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]
    ranges = config["reachable_pose_set"]["narrowed_joint_ranges"]
    low = np.array([float(ranges[n][0]) for n in names], dtype=np.float64)
    high = np.array([float(ranges[n][1]) for n in names], dtype=np.float64)
    return low, high


def base_position() -> np.ndarray:
    from common.cerberus_worlds.arena_assets.go2_arx5_embodiment import DEFAULT_ROBOT_XY
    from policy.manipulation.go2_arx5_stack.layout import ROBOT_BASE_Z

    return np.array([DEFAULT_ROBOT_XY[0], DEFAULT_ROBOT_XY[1], ROBOT_BASE_Z], dtype=np.float64)


def build_plan(args: argparse.Namespace) -> dict:
    return {
        "script": "p3b_coverage",
        "status": "DRY_RUN",
        "parquet": str(args.parquet),
        "pose_set_npz": str(args.npz),
        "v2_config": str(args.v2_config),
        "arm_joint_indices": list(core.ARM_JOINT_INDICES),
        "state_layout": "joint_pos(20)+joint_vel(20)+eef_pos(3)+eef_quat(4)+gripper_pos(2)",
        "base_position_source": "Arena DEFAULT_ROBOT_XY + layout.ROBOT_BASE_Z",
        "label": "CPU only; data paths are box/R2 files",
    }


def synthetic_input(n: int = 6) -> dict:
    rng = np.random.default_rng(0)
    poses = np.array([[0.0, 1.0, 1.0, 0.0, 0.0, 0.0], [0.2, 1.2, 1.1, -0.1, 0.0, 0.2]])
    ee = np.array([[0.3, 0.0, 0.05], [0.4, 0.1, 0.2]])
    arm = poses[rng.integers(0, len(poses), n)].copy()
    arm[0, 2] = 0.0  # outside narrowed joint2/joint3 lower bound
    vel = np.zeros((n, 6))
    vel[1] = 12.0
    eef = np.tile([0.3, 0.0, 0.05], (n, 1))
    eef[2, 2] = 0.8
    low = np.array([-1.57, 0.1, 0.1, -1.2, -1.4, -1.3])
    high = np.array([1.57, 2.4, 2.4, 1.2, 1.4, 1.3])
    return {"poses": poses, "ee_positions": ee, "arm_pos": arm, "arm_vel": vel, "eef_rel": eef,
            "narrow_low": low, "narrow_high": high}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--parquet", default=DEFAULT_PARQUET)
    ap.add_argument("--npz", default=DEFAULT_NPZ)
    ap.add_argument("--v2-config", default=DEFAULT_V2_CONFIG)
    ap.add_argument("--out", default=None)
    ap.add_argument("--dry-run", "--dry_run", dest="dry_run", action="store_true")
    args = ap.parse_args(argv)
    if args.dry_run:
        syn = synthetic_input()
        metrics = core.coverage_metrics(
            syn["arm_pos"], syn["arm_vel"], syn["eef_rel"],
            poses=syn["poses"], ee_positions=syn["ee_positions"],
            narrow_low=syn["narrow_low"], narrow_high=syn["narrow_high"],
        )
        print(json.dumps({"plan": build_plan(args), "synthetic": metrics}, indent=2, sort_keys=True))
        return 0
    parquet = Path(args.parquet)
    npz = Path(args.npz)
    if not parquet.is_file():
        print(f"[p3b_coverage] parquet not found: {parquet}", file=sys.stderr)
        return 2
    if not npz.is_file():
        print(f"[p3b_coverage] pose-set npz not found: {npz} (copy from R2 s18/box_a2/ to $SCRATCH)", file=sys.stderr)
        return 2
    arrays = core.load_parquet_demo_arrays(parquet)
    with np.load(npz) as loaded:
        poses = np.asarray(loaded["poses"], dtype=np.float64)
        ee_positions = np.asarray(loaded["ee_positions"], dtype=np.float64)
    cfg = yaml.safe_load(Path(args.v2_config).read_text(encoding="utf-8")) or {}
    low, high = narrowed_ranges(cfg)
    base = base_position()
    eef_rel = arrays["eef_pos"] - base[None, :]
    metrics = core.coverage_metrics(
        arrays["arm_joint_pos"], arrays["arm_joint_vel"], eef_rel,
        poses=poses, ee_positions=ee_positions, narrow_low=low, narrow_high=high,
    )
    # Episode-level: does any frame of the episode leave the narrowed joint range?
    ep = arrays["episode_index"]
    in_range = ((arrays["arm_joint_pos"] >= low) & (arrays["arm_joint_pos"] <= high)).all(axis=1)
    episodes = np.unique(ep)
    ep_out = [int(e) for e in episodes if not bool(in_range[ep == e].all())]
    metrics["joint_ranges"]["n_episodes"] = len(episodes)
    metrics["joint_ranges"]["episodes_with_any_outside_frame"] = len(ep_out)
    metrics["joint_ranges"]["episodes_with_any_outside_examples"] = ep_out[:10]
    metrics["base_position_m"] = [float(v) for v in base]
    metrics["paths"] = {"parquet": str(parquet), "pose_set_npz": str(npz), "v2_config": str(args.v2_config)}
    text = json.dumps(metrics, indent=2, sort_keys=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
