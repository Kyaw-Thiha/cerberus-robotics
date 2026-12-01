#!/usr/bin/env python3
"""Turn a speed-sweep directory (one npz per cell) into the item-5 table, from the recorded signals.

The sweep writes one ``step_<speed>_y<yaw>_s<seed>.npz`` per cell, each holding the commands, the root pose, the
joint velocities and the fall flag for that cell. This script reads them and reports, per cell:

* ``achieved_m_s`` and ``tracking_error_m_s`` — net displacement over the cell's time span against the command;
* ``achieved_yaw_rad_s`` for the cells that command a yaw rate;
* ``heading_rate_jitter_rad_s2`` — mean |angular acceleration| while moving (the same definition
  ``planning/eval/sim_metrics.py`` uses on a tour record, so the two tables compare);
* ``roll_p99_deg_s`` / ``pitch_p99_deg_s`` — the shaking metric the clip gate uses;
* ``fell`` and ``min_height_m``.

    python3 scripts/summarize_sweep.py --dir run/sweep/adapted --label "JEPLO adapted"

HARNESS-free: these are simulator cells, and the label says so.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np


def euler_roll_pitch(quat_xyzw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x, y, z, w = (quat_xyzw[:, i] for i in range(4))
    roll = np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2.0 * (w * y - z * x), -1.0, 1.0))
    return roll, pitch


def rate_p99(angle: np.ndarray, fs: float) -> float:
    if len(angle) < 3:
        return 0.0
    return float(np.percentile(np.abs(np.diff(np.unwrap(angle)) * fs), 99))


def one_cell(path: Path) -> dict:
    with np.load(path, allow_pickle=True) as d:
        cmd = np.asarray(d["cmd"], dtype=np.float64) if "cmd" in d else None
        pos = np.asarray(d["root_pos"], dtype=np.float64)
        quat = np.asarray(d["root_quat_xyzw"], dtype=np.float64)
        t = np.asarray(d["t"], dtype=np.float64)
        fell = bool(np.asarray(d["fallen"]).any()) if "fallen" in d else False
    span = float(t[-1] - t[0]) if len(t) > 1 else 1e-6
    travelled = float(np.linalg.norm(pos[-1, :2] - pos[0, :2]))
    fs = (len(t) - 1) / span if span > 0 else 50.0
    yaw = np.unwrap(2.0 * np.arctan2(quat[:, 2], quat[:, 3]))
    roll, pitch = euler_roll_pitch(quat)
    speed_cmd = math.hypot(float(cmd[-1, 0]), float(cmd[-1, 1])) if cmd is not None and len(cmd) else 0.0
    yaw_cmd = float(cmd[-1, 2]) if cmd is not None and len(cmd) else 0.0
    achieved = travelled / max(span, 1e-6)
    achieved_yaw = float(abs(yaw[-1] - yaw[0]) / max(span, 1e-6))
    wz = np.gradient(yaw, t) if len(t) > 2 else np.zeros_like(yaw)
    accel = np.abs(np.gradient(wz, t)) if len(t) > 3 else np.zeros_like(wz)
    moving = np.abs(wz) > 0.05
    jitter = float(accel[moving].mean()) if moving.any() else 0.0
    return {"cell": path.stem, "speed_cmd_m_s": round(speed_cmd, 3), "yaw_cmd_rad_s": round(yaw_cmd, 3),
            "seconds": round(span, 2), "achieved_m_s": round(achieved, 3),
            "tracking_error_m_s": round(abs(speed_cmd - achieved), 3),
            "achieved_yaw_rad_s": round(achieved_yaw, 3),
            "yaw_tracking_error_rad_s": round(abs(yaw_cmd - achieved_yaw), 3),
            "heading_rate_jitter_rad_s2": round(jitter, 3),
            "roll_p99_deg_s": round(float(np.degrees(rate_p99(roll, fs))), 1),
            "pitch_p99_deg_s": round(float(np.degrees(rate_p99(pitch, fs))), 1),
            "min_height_m": round(float(pos[:, 2].min()), 3), "fell": fell, "sample_hz": round(fs, 1)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", required=True)
    parser.add_argument("--label", default="")
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)
    cells = [one_cell(p) for p in sorted(Path(args.dir).glob("step_*.npz"))]
    if not cells:
        print(f"no step_*.npz under {args.dir}")
        return 2
    header = ("| speed | yaw | achieved m/s | err m/s | achieved yaw rad/s | jitter rad/s^2 | roll p99 | pitch p99 | "
              "min h m | fell |")
    rows = [header, "|---|---|---|---|---|---|---|---|---|---|"]
    for c in cells:
        rows.append(f"| {c['speed_cmd_m_s']:.2f} | {c['yaw_cmd_rad_s']:.2f} | {c['achieved_m_s']:.3f} | "
                    f"{c['tracking_error_m_s']:.3f} | {c['achieved_yaw_rad_s']:.3f} | "
                    f"{c['heading_rate_jitter_rad_s2']:.3f} | {c['roll_p99_deg_s']:.1f} | "
                    f"{c['pitch_p99_deg_s']:.1f} | {c['min_height_m']:.3f} | {'yes' if c['fell'] else 'no'} |")
    text = "\n".join(rows) + "\n"
    print(f"## {args.label or args.dir} (simulator cells, one process per cell)\n")
    print(text)
    if args.out:
        Path(args.out).write_text(text)
        Path(args.out).with_suffix(".json").write_text(json.dumps({"label": args.label, "cells": cells}, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
