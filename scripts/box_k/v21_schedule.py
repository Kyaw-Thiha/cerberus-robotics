#!/usr/bin/env python3
"""Size the v2.1 training iterations from the first-window throughput JSON and a wall deadline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def compute_schedule(
    payload: dict,
    *,
    deadline_hours: float,
    eval_reserve_minutes: float,
    elapsed_s: float,
    num_steps_per_env: int,
    restart_reserve_s: float = 180.0,
) -> dict:
    """Compute remaining iterations and max-minutes from measured env-steps/second."""
    if float(deadline_hours) <= 0.0:
        raise ValueError("deadline_hours must be > 0")
    if float(eval_reserve_minutes) < 0.0 or float(elapsed_s) < 0.0 or float(restart_reserve_s) < 0.0:
        raise ValueError("reserve and elapsed seconds must be non-negative")
    if int(num_steps_per_env) <= 0:
        raise ValueError("num_steps_per_env must be > 0")
    eps = float(payload["env_steps_per_second"])
    num_envs = int(payload["num_envs"])
    if not (eps > 0.0) or num_envs <= 0:
        raise ValueError("throughput JSON must have positive env_steps_per_second and num_envs")
    rate_iters = eps / (num_envs * int(num_steps_per_env))
    budget_s = (
        float(deadline_hours) * 3600.0
        - float(eval_reserve_minutes) * 60.0
        - float(elapsed_s)
        - float(restart_reserve_s)
    )
    if budget_s <= 0.0:
        raise ValueError("no training budget remains before deadline after reserves")
    iterations = max(1, int(rate_iters * budget_s))
    return {
        "schema": "cerberus.box_k.v21_schedule/1",
        "status": "SIZED_FROM_MEASURED_THROUGHPUT",
        "label": "MEASURED throughput -> INFERRED iteration budget",
        "throughput_source": payload,
        "deadline_hours": float(deadline_hours),
        "eval_reserve_minutes": float(eval_reserve_minutes),
        "elapsed_s": float(elapsed_s),
        "restart_reserve_s": float(restart_reserve_s),
        "num_steps_per_env": int(num_steps_per_env),
        "iterations_per_second": rate_iters,
        "remaining_budget_s": budget_s,
        "iterations": iterations,
        "max_minutes": budget_s / 60.0,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--throughput-json", type=Path, required=True)
    parser.add_argument("--deadline-hours", type=float, required=True)
    parser.add_argument("--eval-reserve-minutes", type=float, required=True)
    parser.add_argument("--elapsed-s", type=float, required=True)
    parser.add_argument("--num-steps-per-env", type=int, required=True)
    parser.add_argument("--restart-reserve-s", type=float, default=180.0)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args(argv)
    payload = json.loads(args.throughput_json.read_text(encoding="utf-8"))
    result = compute_schedule(
        payload,
        deadline_hours=args.deadline_hours,
        eval_reserve_minutes=args.eval_reserve_minutes,
        elapsed_s=args.elapsed_s,
        num_steps_per_env=args.num_steps_per_env,
        restart_reserve_s=args.restart_reserve_s,
    )
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"{result['iterations']} {result['max_minutes']:.6f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
