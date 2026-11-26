#!/usr/bin/env python3
"""Item 2 analysis: front-vs-rear high-frequency leg energy, roll/pitch rate, and what they correlate with.

Pure numpy; reads a recorded tour (or a short open-floor run) ``npz`` and reports:

* per-joint band power above 8 Hz (control rate 50 Hz) from ``joint_vel``;
* the front (FR/FL) to rear (RR/RL) ratio over the whole record and over 2 s windows, flagging windows above 1.5;
* base roll/pitch and their rates from ``root_quat_xyzw``, with p99 of the rate magnitude;
* for each flagged window: commanded speed, the largest |dvx| step, and overlap with any ``penetration`` interval
  passed in (the item-1 audit) or with a contact flag.

Usage:
  python3 scripts/host/thrash_analysis.py --tour tour.npz --out thrash.json [--audit penetration_audit.json]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# Legs are matched BY NAME. The runtime order of the fused body is four hips, four thighs, joint1, four calves,
# joint2..joint6, fingers -- so "the first six columns are the front legs" is false, and it mixes front and rear
# hips/thighs while pulling joint1 and three calves into the "rear" set. Session 9's front/rear numbers came from
# that slice and mean nothing. A log without joint names is refused rather than grouped by position.
FRONT_PREFIXES = ("FR_", "FL_")
REAR_PREFIXES = ("RR_", "RL_")
LEG_JOINTS_PER_SIDE = 6


def band_power(signal: np.ndarray, fs: float, f_lo: float) -> float:
    """Power of ``signal`` above ``f_lo`` Hz (Hann-windowed periodogram, mean removed)."""
    x = np.asarray(signal, dtype=np.float64)
    if x.size < 8 or not np.all(np.isfinite(x)):
        return 0.0
    x = x - x.mean()
    window = np.hanning(len(x))
    spec = np.fft.rfft(x * window)
    freqs = np.fft.rfftfreq(len(x), d=1.0 / fs)
    power = np.abs(spec) ** 2
    return float(power[freqs >= f_lo].sum())


def joint_band_power(joint_vel: np.ndarray, fs: float, f_lo: float = 8.0) -> np.ndarray:
    """Band power per joint, shape (J,)."""
    vel = np.asarray(joint_vel, dtype=np.float64)
    return np.array([band_power(vel[:, j], fs, f_lo) for j in range(vel.shape[1])])


def euler_from_quat_xyzw(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Roll and pitch (radians) for each quaternion row."""
    x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    sinr = 2.0 * (w * x + y * z)
    cosr = 1.0 - 2.0 * (x * x + y * y)
    roll = np.arctan2(sinr, cosr)
    sinp = 2.0 * (w * y - z * x)
    pitch = np.arcsin(np.clip(sinp, -1.0, 1.0))
    return roll, pitch


def rate_p99(values: np.ndarray, fs: float) -> float:
    return float(np.percentile(np.abs(np.diff(values)) * fs, 99)) if len(values) > 2 else 0.0


def leg_columns(joint_names: list[str], prefixes: tuple[str, ...]) -> tuple[int, ...]:
    """Columns of the leg joints whose names start with one of ``prefixes`` (hip, thigh, calf)."""
    return tuple(index for index, name in enumerate(joint_names)
                 if any(str(name).startswith(prefix) for prefix in prefixes))


def front_rear_columns(joint_names: list[str]) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Front and rear leg columns by name; raises when the log cannot name all twelve leg joints."""
    front = leg_columns(joint_names, FRONT_PREFIXES)
    rear = leg_columns(joint_names, REAR_PREFIXES)
    if len(front) != LEG_JOINTS_PER_SIDE or len(rear) != LEG_JOINTS_PER_SIDE:
        raise SystemExit(
            f"joint_names give {len(front)} front and {len(rear)} rear leg joints, expected "
            f"{LEG_JOINTS_PER_SIDE} each: {list(joint_names)}")
    return front, rear


def window_report(vel: np.ndarray, t: np.ndarray, cmd: np.ndarray, fs: float, *,
                  front: tuple[int, ...], rear: tuple[int, ...],
                  window_s: float = 2.0, ratio_threshold: float = 1.5) -> list[dict]:
    """Band-power ratio in sliding windows, with the command context of each flagged window."""
    step = int(round(window_s * fs))
    out = []
    for start in range(0, max(0, len(vel) - step + 1), step):
        sl = slice(start, start + step)
        power = joint_band_power(vel[sl], fs)
        front_power = float(power[list(front)].mean())
        rear_power = float(power[list(rear)].mean())
        ratio = front_power / rear_power if rear_power > 1e-12 else float("inf") if front_power > 1e-12 else 1.0
        speed = np.hypot(cmd[sl, 0], cmd[sl, 1])
        dvx = np.abs(np.diff(cmd[sl, 0]))
        out.append({
            "t0": round(float(t[sl][0]), 2), "t1": round(float(t[sl][-1]), 2),
            "front_power": front_power, "rear_power": rear_power, "ratio": round(float(ratio), 3),
            "flagged": bool(ratio > ratio_threshold),
            "mean_cmd_speed": round(float(speed.mean()), 3),
            "max_dvx_step": round(float(dvx.max()) if dvx.size else 0.0, 4),
        })
    return out


def summarise(tour: dict, *, fs: float = 50.0, audit: dict | None = None) -> dict:
    needed = ("joint_vel", "root_quat_xyzw", "cmd", "t")
    missing = [k for k in needed if k not in tour]
    if missing:
        raise SystemExit(f"tour record lacks {missing}")
    if "joint_names" not in tour:
        raise SystemExit("the tour record carries no joint_names: the front/rear grouping cannot be identified by "
                         "position (the runtime order is not the contract order)")
    joint_names = [str(name) for name in np.asarray(tour["joint_names"]).reshape(-1)]
    front, rear = front_rear_columns(joint_names)
    vel = np.asarray(tour["joint_vel"], dtype=np.float64)
    if vel.ndim != 2 or vel.shape[1] <= max(front + rear):
        raise SystemExit(f"joint_vel shape {vel.shape} has no column for every leg joint")
    t = np.asarray(tour["t"], dtype=np.float64)
    cmd = np.asarray(tour["cmd"], dtype=np.float64)
    quat = np.asarray(tour["root_quat_xyzw"], dtype=np.float64)

    power = joint_band_power(vel, fs)
    front_power = float(power[list(front)].mean())
    rear_power = float(power[list(rear)].mean())
    ratio_all = front_power / rear_power if rear_power > 1e-12 else float("inf")
    roll, pitch = euler_from_quat_xyzw(quat)
    windows = window_report(vel, t, cmd, fs, front=front, rear=rear)
    flagged = [w for w in windows if w["flagged"]]

    penetration = [(s["t_start_s"], s["t_end_s"]) for s in (audit or {}).get("segments", [])]
    for win in flagged:
        win["overlaps_penetration"] = any(not (win["t1"] < a or win["t0"] > b) for a, b in penetration)

    return {
        "steps": len(vel),
        "duration_s": round(float(t[-1] - t[0]), 2) if len(t) else 0.0,
        "front_power": front_power, "rear_power": rear_power,
        "front_rear_ratio": round(float(ratio_all), 3),
        "front_rear_ratio_ok": bool(ratio_all <= 1.5),
        "front_joints": [joint_names[i] for i in front],
        "rear_joints": [joint_names[i] for i in rear],
        "roll_rate_p99_deg_s": round(math.degrees(rate_p99(roll, fs)), 2),
        "pitch_rate_p99_deg_s": round(math.degrees(rate_p99(pitch, fs)), 2),
        "windows": windows,
        "flagged_windows": flagged,
        "flagged_share": round(len(flagged) / max(1, len(windows)), 3),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tour", required=True)
    parser.add_argument("--audit", default=None, help="penetration_audit.json for the same run")
    parser.add_argument("--fs", type=float, default=50.0)
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    with np.load(args.tour, allow_pickle=False) as data:
        tour = {k: data[k] for k in data.files}
    audit = json.loads(Path(args.audit).read_text(encoding="utf-8")) if args.audit else None
    report = summarise(tour, fs=args.fs, audit=audit)
    text = json.dumps(report, indent=2) + "\n"
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
