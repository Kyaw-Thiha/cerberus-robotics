#!/usr/bin/env python3
"""Checklist addition: the arm must stay stowed and still while the robot walks.

Reads a tour record's ``joint_pos`` (canonical order: 12 leg joints, then 6 arm joints, then 2 gripper) and reports
the arm joints' range around the stowed pose. Two failures are distinguished: a wrong pose (mean deviation) and
motion (peak-to-peak over the tour). Thresholds are deliberately loose enough for the PD hold's own ripple
(0.10 rad) but tight enough to catch a swinging arm (0.25 rad); both are recorded with the numbers.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

STOWED_ARM_RAD = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
STOWED_GRIPPER_M = (0.044, 0.044)
POSE_TOLERANCE_RAD = 0.10
MOTION_TOLERANCE_RAD = 0.25


def check(joint_pos: np.ndarray, *, arm_joints: int = 6, gripper: int = 2) -> dict:
    pos = np.asarray(joint_pos, dtype=np.float64)
    expected = arm_joints + gripper + 12
    if pos.ndim != 2 or pos.shape[1] < expected:
        return {"ok": False, "reason": f"joint_pos shape {pos.shape}, expected (T, >= {expected})"}
    arm = pos[:, 12:12 + arm_joints]
    grip = pos[:, 12 + arm_joints:12 + arm_joints + gripper]
    mean_dev = np.abs(arm - np.asarray(STOWED_ARM_RAD)).mean(axis=0)
    motion = arm.max(axis=0) - arm.min(axis=0)
    grip_mean = np.abs(grip - np.asarray(STOWED_GRIPPER_M)).mean(axis=0)
    ok = bool(mean_dev.max() <= POSE_TOLERANCE_RAD and motion.max() <= MOTION_TOLERANCE_RAD
              and grip_mean.max() <= POSE_TOLERANCE_RAD)
    return {
        "ok": ok,
        "steps": len(pos),
        "arm_mean_deviation_rad": [round(float(v), 4) for v in mean_dev],
        "arm_peak_to_peak_rad": [round(float(v), 4) for v in motion],
        "gripper_mean_deviation_m": [round(float(v), 4) for v in grip_mean],
        "pose_tolerance_rad": POSE_TOLERANCE_RAD,
        "motion_tolerance_rad": MOTION_TOLERANCE_RAD,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tour", required=True)
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)
    with np.load(args.tour, allow_pickle=False) as data:
        report = check(data["joint_pos"])
    text = json.dumps(report, indent=2) + "\n"
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print(text)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
