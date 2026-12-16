#!/usr/bin/env python3
"""Write the Phase 0 arm-stowed baseline JSON BEFORE any v2 eval (pure python, no simulator).

The fixed gate spec ``policy/locomotion/eval/arm_motion_stability_spec.yaml`` requires a non-empty
baseline JSON with ``eval_protocol``, ``velocity_tracking_error`` and ``push_recovery_curve``; the
acceptance runner ``eval_jeplo_lab3.py --baseline-json`` refuses without it.  This script bootstraps
that file from the Phase 0 numbers recorded on the earlier stack (labels below are explicit:
MEASURED-on-earlier-version, never MEASURED on this box):

* ``velocity_tracking_error`` = 0.1220 m/s: adapted v1 checkpoint ``ckpt_model_16199.pt`` arm off
  (mean body-velocity error, 64 envs x 20 s, seed 1) in
  ``outputs/scratch/s12/b/jeplo/report.md`` (the "adapted@16200, arm off" row).
* ``push_recovery_curve`` = the GA-retrain column of ``docs/reports/phase0_ga_parity.md``
  (0/40/80/120/160/200 N x terrain levels 0/4/8, 100 trials/cell, values as success fractions).
* Command envelope / capability context = ``configs/capabilities/jeplo_adapted.yaml``.

The script only emits the recorded baseline (schema validated by loading it back through the same
validator the eval runner uses in the tests); it never invents or re-measures numbers.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

#: Must equal ``eval_jeplo_lab3.DEFAULT_EVAL_PROTOCOL`` (asserted by the unit test).
EVAL_PROTOCOL = "jeplo_lab3_acceptance_v1"
DEFAULT_OUT = "outputs/s18_status/box_a/phase0_baseline.json"

VELOCITY_TRACKING_ERROR_MPS = 0.1220
PUSH_RECOVERY_GRID_LEVELS = (0, 4, 8)
# GA-retrain column of docs/reports/phase0_ga_parity.md (percent -> fraction), magnitudes 0..200 N.
GA_RETRAIN_PERCENT: dict[float, tuple[float, float, float]] = {
    0.0: (88.0, 83.0, 76.0),
    40.0: (87.0, 79.0, 70.0),
    80.0: (80.0, 79.0, 70.0),
    120.0: (82.0, 74.0, 66.0),
    160.0: (85.0, 70.0, 57.0),
    200.0: (71.0, 74.0, 49.0),
}
SOURCES = {
    "velocity_tracking_error": (
        "outputs/scratch/s12/b/jeplo/report.md: 'adapted@16200, arm off' mean vel error 0.1220 m/s "
        "(64 envs x 20 s, seed 1, JEPLO authors' Sim 5.1 / Py3.11 stack)"
    ),
    "push_recovery_curve": (
        "docs/reports/phase0_ga_parity.md: GA retrain column, 100 trials/cell, magnitudes 0/40/80/"
        "120/160/200 N x terrain levels 0/4/8"
    ),
    "command_capability": "configs/capabilities/jeplo_adapted.yaml",
    "label": "MEASURED-on-earlier-version (recorded Phase 0; not measured on this box/stack)",
}


def push_recovery_curve() -> dict[str, float]:
    """Return ``{<mag>N@level<lvl>: success_fraction}`` in the same key shape the CSV loader builds."""
    curve: dict[str, float] = {}
    for mag, rates in GA_RETRAIN_PERCENT.items():
        for level, percent in zip(PUSH_RECOVERY_GRID_LEVELS, rates, strict=True):
            mag_key = str(float(mag))  # CSV magnitude_n is written as a float string (e.g. 0.0)
            curve[f"{mag_key}N@level{int(level)}"] = round(float(percent) / 100.0, 6)
    return curve


def build_baseline(eval_protocol: str = EVAL_PROTOCOL) -> dict[str, Any]:
    """Assemble the Phase 0 baseline JSON object (schema accepted by arm_motion_stability_spec)."""
    return {
        "schema": "cerberus.box_a.phase0_baseline/1",
        "label": "MEASURED-on-earlier-version (recorded Phase 0; NOT measured on this box)",
        "eval_protocol": str(eval_protocol),
        "velocity_tracking_error": VELOCITY_TRACKING_ERROR_MPS,
        "push_recovery_curve": push_recovery_curve(),
        "arm_stowed_v1": {
            "velocity_tracking_error": VELOCITY_TRACKING_ERROR_MPS,
            "env_episodes": 64,
            "no_fall_rate": None,
            "note": "falls=31 recorded (64 envs x 20 s, seed 1) in the cited report; no_fall_rate not "
            "derived because per-episode survival is not reported there",
        },
        "sources": SOURCES,
    }


def write_baseline(path: str | Path, *, eval_protocol: str = EVAL_PROTOCOL) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(build_baseline(eval_protocol), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=DEFAULT_OUT, help="baseline JSON output path")
    parser.add_argument("--eval-protocol", default=EVAL_PROTOCOL)
    parser.add_argument("--print", action="store_true", help="also print the JSON")
    args = parser.parse_args(argv)
    out = write_baseline(args.out, eval_protocol=args.eval_protocol)
    payload = json.loads(out.read_text(encoding="utf-8"))
    if args.print:
        print(json.dumps(payload, indent=2, sort_keys=True))
    print(
        f"[phase0-baseline] wrote {out}: eval_protocol={payload['eval_protocol']} "
        f"velocity_tracking_error={payload['velocity_tracking_error']} "
        f"curve_cells={len(payload['push_recovery_curve'])} label=MEASURED-on-earlier-version"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
