#!/usr/bin/env python3
"""CLI for the ARM STOWED check. The check itself lives in ``clip_qa`` -- one implementation, one threshold.

Why this is not a naive column slice: the articulation's runtime joint order is NOT the contract order. Measured on
the fused Go2 + ARX5 body it is four hips, four thighs, ``joint1``, four calves, ``joint2``..``joint6``, then the two
fingers. Session 9's checker assumed "12 legs, then joint1..6" and therefore read ``RL_calf_joint`` -- a walking leg,
mean -1.5 rad, 1.45 rad peak to peak -- as a swinging arm. The arm was in fact stowed to within 0.071 rad. This CLI
matches joints by the name the tour log records and refuses a log that does not name its joints.

Usage::

    python3 scripts/host/arm_stowed_check.py --tour tour.npz --out arm.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import clip_qa


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tour", required=True)
    parser.add_argument("--out", default=None)
    parser.add_argument("--pose-tol", type=float, default=clip_qa.STOWED_POSE_TOL_RAD)
    parser.add_argument("--p2p-tol", type=float, default=clip_qa.STOWED_P2P_TOL_RAD)
    args = parser.parse_args(argv)
    with np.load(args.tour, allow_pickle=False) as data:
        log = {key: data[key] for key in data.files}
    report = clip_qa.arm_stowed_checks(log, pose_tol_rad=args.pose_tol, p2p_tol_rad=args.p2p_tol)
    text = json.dumps(report, indent=2) + "\n"
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print(text)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
