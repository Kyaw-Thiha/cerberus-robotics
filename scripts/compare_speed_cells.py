#!/usr/bin/env python3
"""Compare recorded speed cells second by second: the flat-vs-house question and the PPO training/deployment pair.

A "cell" here is the npz that ``scripts/smoke_policy_path.py --record`` writes (or a sweep cell): the per-step
action, joint targets, joint positions, root pose and the observation the policy was fed. Net displacement over the
whole cell is the wrong statistic — a cell that ends against a wall reports the distance to the wall (that is exactly
how session 17 first produced a false "0.20 m/s ceiling"). This script therefore prints, per cell:

* the command the policy actually receives, read out of the observation at the ``velocity_commands`` index the
  training spec declares (9), not assumed from the command line;
* displacement per second of the cell, so an obstacle shows up as a second with 0.00;
* the steady-state speed over the seconds that were actually free (the longest run of moving seconds), and the
  tracking ratio against the commanded speed;
* the achieved yaw rate when the cell commands one.

    python3 scripts/compare_speed_cells.py --cells flat_adapted=flat.npz house_adapted=house.npz --command 0.6

Labels are printed as given, so a HARNESS/simulator/training-env distinction stays visible in the output.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

#: index of the velocity-commands block in the 235-wide training observation (obs_spec.json, session 17)
COMMAND_INDEX = 9


def per_second(pos: np.ndarray, t: np.ndarray | None, dt: float = 0.02) -> list[float]:
    step = max(1, round(1.0 / dt))
    out = []
    for i in range(0, len(pos) - 1, step):
        j = min(i + step, len(pos) - 1)
        out.append(round(float(np.linalg.norm(pos[j, :2] - pos[i, :2])), 3))
    return out


def free_run_speed(seconds: list[float], share: float = 0.5) -> tuple[float, int]:
    """Mean of the seconds that are at least ``share`` of the fastest second: the speed while the floor was free.

    A cell ends against a wall or creeps to a stop, so averaging over moving seconds alone would mix 0.56 with 0.03.
    Anchoring on the fastest second and dropping anything below half of it keeps the free-run seconds and reports how
    many they were, so a one-second run is visibly weaker evidence than a five-second one.
    """
    if not seconds:
        return 0.0, 0
    peak = max(seconds)
    if peak <= 1e-6:
        return 0.0, 0
    keep = [value for value in seconds if value >= share * peak]
    return round(sum(keep) / len(keep), 3), len(keep)


def heading_rate_jitter(quat: np.ndarray, dt: float = 0.02) -> dict:
    """Heading-rate stability from the recorded root quaternion (w, x, y, z): sd and peak-to-peak of the yaw rate.

    A policy that tracks speed but shakes in heading is unusable on a tour even when its tracking ratio looks good, so
    every cell reports this next to the speed. The yaw is unwrapped first: a raw difference across the +-pi seam would
    report a fake 6 rad/s spike at every half turn.
    """
    q = np.asarray(quat, dtype=np.float64)
    if q.ndim != 2 or q.shape[1] != 4 or len(q) < 5:
        return {"yaw_rate_sd_rad_s": None, "yaw_rate_p2p_rad_s": None}
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    yaw = np.unwrap(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))
    rate = np.diff(yaw) / dt
    rate = rate[np.isfinite(rate)]
    if rate.size < 4:
        return {"yaw_rate_sd_rad_s": None, "yaw_rate_p2p_rad_s": None}
    return {"yaw_rate_sd_rad_s": round(float(np.std(rate)), 4),
            "yaw_rate_p2p_rad_s": round(float(np.percentile(rate, 99) - np.percentile(rate, 1)), 4)}


def one_cell(path: Path, dt: float) -> dict:
    with np.load(path, allow_pickle=True) as d:
        pos = np.asarray(d["root_pos"], dtype=np.float64)
        t = np.asarray(d["t"], dtype=np.float64) if "t" in d else None
        obs = None
        for key in ("fresh_cmd_window", "cached_cmd_window"):
            if key in d:
                obs = np.asarray(d[key], dtype=np.float64)
                break
    command = None
    if obs is not None and obs.size >= COMMAND_INDEX + 3:
        row = obs[0].reshape(-1)
        command = [round(float(v), 3) for v in row[COMMAND_INDEX:COMMAND_INDEX + 3]]
    quat = None
    with np.load(path, allow_pickle=True) as d:
        if "root_quat_xyzw" in d:
            quat = np.asarray(d["root_quat_xyzw"], dtype=np.float64)
    jitter = heading_rate_jitter(quat, dt) if quat is not None else {"yaw_rate_sd_rad_s": None,
                                                                    "yaw_rate_p2p_rad_s": None}
    seconds = per_second(pos, t)
    steady, run_len = free_run_speed(seconds)
    span = float(t[-1] - t[0]) if t is not None and len(t) > 1 else len(pos) * dt
    net = float(np.linalg.norm(pos[-1, :2] - pos[0, :2])) if len(pos) else 0.0
    cmd_speed = math.hypot(command[0], command[1]) if command else float("nan")
    return {"cell": path.stem, "command_in_observation": command,
            "command_speed_m_s": round(cmd_speed, 3) if command else None,
            "seconds": round(span, 2), "net_m": round(net, 3), "net_over_span_m_s": round(net / max(span, 1e-6), 3),
            "per_second_m": seconds, "steady_m_s": steady, "free_seconds": run_len,
            "tracking_ratio": round(steady / cmd_speed, 3) if command and cmd_speed > 1e-9 else None,
            **jitter}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cells", nargs="+", required=True, metavar="LABEL=PATH")
    parser.add_argument("--command", type=float, default=None, help="the commanded speed, only for the report line")
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    rows = []
    for spec in args.cells:
        label, _, path = spec.partition("=")
        cell = one_cell(Path(path), dt=0.02)
        cell["label"] = label or Path(path).stem
        rows.append(cell)

    print("| cell | command in obs[9:12] | per-second displacement m | steady m/s | tracking | net/span m/s | "
          "yaw-rate sd | yaw-rate p99-p1 |")
    print("|---|---|---|---|---|---|---|---|")
    for r in rows:
        secs = " ".join(f"{v:.2f}" for v in r["per_second_m"])
        print(f"| {r['label']} | {r['command_in_observation']} | {secs} | {r['steady_m_s']:.3f} | "
              f"{r['tracking_ratio'] if r['tracking_ratio'] is not None else '-'} | {r['net_over_span_m_s']:.3f} | "
              f"{r['yaw_rate_sd_rad_s'] if r['yaw_rate_sd_rad_s'] is not None else '-'} | "
              f"{r['yaw_rate_p2p_rad_s'] if r['yaw_rate_p2p_rad_s'] is not None else '-'} |")
    if args.command:
        print(f"\ncommand line said {args.command} m/s; the observation is the authority for what the policy received.")
    if args.out:
        Path(args.out).write_text(json.dumps({"cells": rows}, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
