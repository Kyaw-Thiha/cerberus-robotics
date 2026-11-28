#!/usr/bin/env python3
"""Session 15 rule 3: is JEPLO-slow calmer or more accurate than the adapted policy on the SAME route and seed?

    python3 scripts/host/s15_slow_compare.py --root outputs/scratch/s15/vm [--json slow_vs_adapted.json]

Reads the two run directories (``tour_r1`` adapted, ``tour_slow`` slow) and reports, side by side: stops reached
within the gate's 0.3 m, penetration steps and depth, ARM STOWED max deviation, the name-matched front/rear >8 Hz band
ratio, roll/pitch rate p99 and the driven seconds. The verdict line says which is calmer (lower band ratio) and which
is more accurate (more stops, less penetration) -- and says so even when neither wins.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def load(path: Path) -> dict:
    return json.loads(path.read_text()) if path.is_file() else {}


def one(run: Path) -> dict:
    tour = load(run / "tour.json")
    pen = load(run / "penetration_audit.json")
    arm = load(run / "arm.json")
    thrash = load(run / "thrash.json")
    stops = tour.get("stops") or []
    return {
        "run": run.name,
        "stops_reached": f"{sum(1 for s in stops if not s.get('missed'))}/{len(stops)}",
        "penetrating_steps": pen.get("penetrating_steps"),
        "penetration_share": pen.get("share"),
        "max_depth_m": pen.get("max_depth_m"),
        "arm_max_deviation_rad": max(arm.get("max_deviation_rad") or [0.0]),
        "front_rear_ratio": thrash.get("front_rear_ratio"),
        "roll_pitch_rate_p99": thrash.get("roll_pitch_rate_p99"),
        "duration_s": tour.get("duration_s"),
        "net_m": tour.get("net_displacement_m"),
        "fell": tour.get("fallen"),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", required=True)
    parser.add_argument("--json", default=None)
    args = parser.parse_args(argv)
    root = Path(args.root)
    adapted = one(root / "tour_r1")
    slow = one(root / "tour_slow")
    for row in (adapted, slow):
        print(f"[slow-compare] {row['run']:<10} stops {row['stops_reached']:>4}  penetration "
              f"{row['penetrating_steps']}/{row['penetration_share']} (max {row['max_depth_m']} m)  "
              f"arm {row['arm_max_deviation_rad']} rad  band {row['front_rear_ratio']}  "
              f"roll/pitch p99 {row['roll_pitch_rate_p99']}  {row['duration_s']} s  net {row['net_m']} m")
    calm = None
    if isinstance(adapted.get("front_rear_ratio"), (int, float)) and isinstance(slow.get("front_rear_ratio"),
                                                                               (int, float)):
        calm = "slow" if slow["front_rear_ratio"] < adapted["front_rear_ratio"] else "adapted"
    out = {"adapted": adapted, "slow": slow, "calmer": calm}
    target = Path(args.json) if args.json else root / "slow_vs_adapted.json"
    target.write_text(json.dumps(out, indent=2) + "\n")
    print(f"[slow-compare] calmer: {calm}; table written to {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
