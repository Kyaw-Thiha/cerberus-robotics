#!/usr/bin/env python3
"""Wall-clock projection skeleton for the arm-aware v2 GPU run (pure python).

Measures nothing itself: the GPU run's 5-minute throughput probe supplies
``env_steps_per_second``; these functions project training wall-clock hours and
shorten a schedule to fit a cap.

    hours = project_hours(env_steps_per_second, total_steps)
    steps = shorten_to_cap(env_steps_per_second, cap_hours, setup_hours=0.3, eval_hours=0.5)

Example:
    python policy/locomotion/tasks/arm_aware_v2/throughput_projection.py --sps 12000 --total-steps 294912000
"""

from __future__ import annotations

import argparse
import json
import math


def project_hours(env_steps_per_second: float, total_steps: float) -> float:
    """Wall-clock training hours for ``total_steps`` at ``env_steps_per_second``.

    Raises ValueError for a non-positive rate, negative steps, or non-finite inputs.
    """
    sps = float(env_steps_per_second)
    steps = float(total_steps)
    if not math.isfinite(sps) or sps <= 0.0:
        raise ValueError(f"env_steps_per_second must be a positive finite number, got {env_steps_per_second!r}")
    if not math.isfinite(steps) or steps < 0.0:
        raise ValueError(f"total_steps must be a non-negative finite number, got {total_steps!r}")
    return steps / (sps * 3600.0)


def shorten_to_cap(
    env_steps_per_second: float,
    cap_hours: float,
    setup_hours: float = 0.3,
    eval_hours: float = 0.5,
) -> int:
    """Number of environment steps that fit under ``cap_hours`` including setup + eval overhead.

    ``available_seconds = (cap_hours - setup_hours - eval_hours) * 3600``; returns
    ``floor(env_steps_per_second * available_seconds)``, or 0 if the overhead already
    consumes the cap.  Non-finite/negative inputs raise ValueError.
    """
    sps = float(env_steps_per_second)
    cap = float(cap_hours)
    setup = float(setup_hours)
    ev = float(eval_hours)
    for name, value in (("env_steps_per_second", sps), ("cap_hours", cap), ("setup_hours", setup), ("eval_hours", ev)):
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite, got {value!r}")
    if sps <= 0.0:
        raise ValueError("env_steps_per_second must be > 0")
    if cap < 0.0 or setup < 0.0 or ev < 0.0:
        raise ValueError("cap_hours, setup_hours and eval_hours must be >= 0")
    available_seconds = (cap - setup - ev) * 3600.0
    if available_seconds <= 0.0:
        return 0
    return math.floor(sps * available_seconds)


def shorten_to_cap_updates(
    env_steps_per_second: float,
    cap_hours: float,
    *,
    num_envs: int,
    num_steps_per_env: int,
    setup_hours: float = 0.3,
    eval_hours: float = 0.5,
) -> int:
    """Convenience: whole PPO updates that fit, given envs and steps/update."""
    if num_envs < 1 or num_steps_per_env < 1:
        raise ValueError("num_envs and num_steps_per_env must be >= 1")
    steps = shorten_to_cap(env_steps_per_second, cap_hours, setup_hours=setup_hours, eval_hours=eval_hours)
    return int(steps // (int(num_envs) * int(num_steps_per_env)))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Project arm-aware v2 wall-clock hours / shortened schedule.")
    parser.add_argument("--sps", type=float, required=True, help="measured env_steps_per_second")
    parser.add_argument("--total-steps", type=float, default=294912000.0, help="planned env steps")
    parser.add_argument("--cap-hours", type=float, default=6.0)
    parser.add_argument("--setup-hours", type=float, default=0.3)
    parser.add_argument("--eval-hours", type=float, default=0.5)
    args = parser.parse_args(argv)
    out = {
        "env_steps_per_second": args.sps,
        "total_steps": args.total_steps,
        "projected_hours": project_hours(args.sps, args.total_steps),
        "cap_hours": args.cap_hours,
        "steps_that_fit": shorten_to_cap(args.sps, args.cap_hours, args.setup_hours, args.eval_hours),
    }
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
