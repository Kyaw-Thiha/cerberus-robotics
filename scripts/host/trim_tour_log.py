#!/usr/bin/env python3
"""Slice a record-once tour npz to a later time window (for a clip that starts mid-tour).

Every per-step array is sliced by the same index range; shared arrays (the occupancy grid, frame parameters,
per-waypoint paths) are kept whole. The result feeds ``clip_qa.py --log`` so the gate's motion/pose checks measure
exactly the segment the clip shows.

Usage::  python3 scripts/host/trim_tour_log.py --log tour.npz --start 8.0 --out tour_from8.npz
"""

from __future__ import annotations

import argparse
import sys

import numpy as np


def trim(log: dict, start_s: float, end_s: float | None = None) -> dict:
    t = np.asarray(log["t"], dtype=float)
    t0 = float(t[0]) + max(0.0, float(start_s))
    keep = t >= t0
    if end_s is not None:
        t1 = float(t[0]) + float(end_s)
        keep &= t <= t1
    if keep.sum() < 2:
        raise ValueError(f"start {start_s}s leaves {int(keep.sum())} rows")
    out: dict = {}
    for key, value in log.items():
        arr = np.asarray(value)
        if arr.ndim >= 1 and arr.shape[0] == len(t):
            out[key] = arr[keep]
        else:
            out[key] = value
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--log", required=True)
    parser.add_argument("--start", type=float, required=True, help="seconds from the log start")
    parser.add_argument("--end", type=float, default=None, help="seconds from the log start (drop the tail)")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    with np.load(args.log, allow_pickle=True) as data:
        source = {k: data[k] for k in data.files}
    trimmed = trim(source, args.start, args.end)
    np.savez_compressed(args.out, **trimmed)
    print(f"trim_tour_log: {len(source['t'])} -> {len(trimmed['t'])} rows, "
          f"t {float(trimmed['t'][0]):.2f}..{float(trimmed['t'][-1]):.2f} -> {args.out}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ValueError as exc:
        print(f"trim_tour_log: {exc}", file=sys.stderr)
        raise SystemExit(2) from None
