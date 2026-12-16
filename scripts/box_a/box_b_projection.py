#!/usr/bin/env python3
"""Box A step 7: project Box B wall-clock and decide warm-start vs scratch.

Pure Python: reads the measured throughput JSON from ``train_jeplo_lab3.py --throughput-json``,
the reproduction sanity report (``repro_compare.py``) and a warm-start checkpoint check report,
then writes a small JSON + Markdown decision document. No simulator or torch import.

Decision rule (fixed by the task card):
* warm start iff the v1 checkpoint loads through ``rl/checkpoint_io`` + ``expand_first_layer``
  AND the Box A reproduction run is sane -> Box B cap 10 h;
* otherwise scratch -> Box B cap 16 h.

Reserve 20 minutes of the cap for evaluation (and 0.3 h setup overhead), write ``--max-minutes``
and the projected steps that fit using the existing
``policy/locomotion/tasks/arm_aware_v2/throughput_projection.py`` math.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path
from typing import Any

_PROJECTION_PATH = (
    Path(__file__).resolve().parents[2]
    / "policy/locomotion/tasks/arm_aware_v2/throughput_projection.py"
)
_spec = importlib.util.spec_from_file_location("_throughput_projection_under_test", _PROJECTION_PATH)
_tp = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _tp
_spec.loader.exec_module(_tp)

WARM_START_CAP_HOURS = 10.0
SCRATCH_CAP_HOURS = 16.0
EVAL_RESERVE_MINUTES = 60.0
SETUP_HOURS = 0.75
NUM_ENVS = 4096
NUM_STEPS_PER_ENV = 24
TOTAL_STEPS_DEFAULT = 3000 * NUM_STEPS_PER_ENV * NUM_ENVS  # 294,912,000 (v2 config)
RULE = (
    "warm start if the v1 checkpoint loads through rl/checkpoint_io + expand_first_layer AND the "
    "reproduction run (step 3) is sane: Box B cap 10 h; else scratch: cap 16 h"
)


def _load_json(path: str | Path | None) -> dict[str, Any] | None:
    if path is None:
        return None
    p = Path(path)
    if not p.is_file():
        return None
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{p}: expected a JSON object")
    return data


def warm_start_loaded(report: dict[str, Any] | None) -> bool:
    """Interpret a checkpoint-load report (boolean flags or warm-start mode string)."""
    if not report:
        return False
    for key in ("loads", "loaded", "ok", "compatible", "warm_start_loaded"):
        if key in report:
            return bool(report[key])
    mode = str(report.get("mode", ""))
    return mode in ("expand", "warm_start_zero_columns", "same_layout", "resume")


def reproduction_sane(report: dict[str, Any] | None) -> bool:
    """Read ``sanity.pass`` from a repro_compare report (or an explicit boolean)."""
    if not report:
        return False
    if "sanity" in report and isinstance(report["sanity"], dict):
        return bool(report["sanity"].get("pass"))
    for key in ("sane", "reproduction_sane", "pass"):
        if key in report:
            return bool(report[key])
    return False


def arm_aware_overhead_ratio(report: dict[str, Any] | None) -> float | None:
    """Read ``overhead_ratio`` from the step 3b/3c overhead JSON (None when absent/invalid)."""
    if not report:
        return None
    value = report.get("overhead_ratio")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    ratio = float(value)
    if not math.isfinite(ratio) or ratio <= 0.0:
        return None
    return ratio


def build_projection(
    *,
    throughput: dict[str, Any],
    warm_start: bool,
    repro_sane: bool,
    total_steps: float = TOTAL_STEPS_DEFAULT,
    warm_start_report: dict[str, Any] | None = None,
    repro_report: dict[str, Any] | None = None,
    env_overhead_report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    measured_sps = float(throughput["env_steps_per_second"])
    overhead_ratio = arm_aware_overhead_ratio(env_overhead_report)
    effective_ratio = overhead_ratio if overhead_ratio is not None else 1.0
    # The Box A step-3 throughput is the flat arm-stowed task; Box B trains the arm-aware v2 env.
    # Apply the measured per-env-step overhead ratio; ratio 1.0 when step 3b/3c was not available.
    sps = measured_sps / effective_ratio
    if not math.isfinite(sps) or sps <= 0.0:
        raise ValueError(f"effective env_steps_per_second invalid: {sps}")
    decision = bool(warm_start and repro_sane)
    cap_hours = WARM_START_CAP_HOURS if decision else SCRATCH_CAP_HOURS
    eval_hours = EVAL_RESERVE_MINUTES / 60.0
    training_budget_hours = max(cap_hours - SETUP_HOURS - eval_hours, 0.0)
    train_max_minutes = round(training_budget_hours * 60.0)
    steps_that_fit = _tp.shorten_to_cap(
        sps, cap_hours, setup_hours=SETUP_HOURS, eval_hours=eval_hours
    )
    updates_that_fit = steps_that_fit // (NUM_ENVS * NUM_STEPS_PER_ENV)
    projected_hours = _tp.project_hours(sps, total_steps)
    return {
        "schema": "cerberus.box_a.box_b_projection/1",
        "label": "MEASURED throughput input + INFERRED wall-clock projection",
        "decision_rule": RULE,
        "decision": {
            "route": "warm_start" if decision else "scratch",
            "warm_start_loaded": bool(warm_start),
            "reproduction_sane": bool(repro_sane),
            "cap_hours": cap_hours,
            "eval_reserve_minutes": EVAL_RESERVE_MINUTES,
            "setup_hours": SETUP_HOURS,
            "requires_coordinator_approval": not decision,
            "stop_and_report": not decision,
        },
        "throughput": {
            "env_steps_per_second": sps,
            "measured_flat_env_steps_per_second": measured_sps,
            "arm_aware_overhead_ratio": effective_ratio,
            "env_overhead_available": overhead_ratio is not None,
            "num_envs": int(throughput.get("num_envs", NUM_ENVS)),
            "source_schema": throughput.get("schema"),
        },
        "box_b": {
            "num_envs": NUM_ENVS,
            "num_steps_per_env": NUM_STEPS_PER_ENV,
            "total_steps_planned": float(total_steps),
            "projected_training_hours": projected_hours,
            "training_budget_hours": training_budget_hours,
            "train_max_minutes": train_max_minutes,
            "steps_that_fit": int(steps_that_fit),
            "updates_that_fit": updates_that_fit,
            "eighty_percent_cap_hours": 0.8 * cap_hours,
            "poweroff_timer_hours_after_start": cap_hours + 10.0 / 60.0,
        },
        "inputs": {
            "warm_start_report": warm_start_report,
            "reproduction_report": repro_report,
            "env_overhead_report": env_overhead_report,
        },
    }


def render_markdown(projection: dict[str, Any]) -> str:
    d = projection["decision"]
    b = projection["box_b"]
    t = projection["throughput"]
    lines = [
        "# Box A step 7 — Box B projection and route decision",
        "",
        f"**Label:** {projection['label']}.",
        (
            f"**Decision:** `{d['route']}` (warm start loaded={d['warm_start_loaded']}, "
            f"reproduction sane={d['reproduction_sane']})."
        ),
        f"**Rule:** {projection['decision_rule']}.",
        "",
        "| field | value |",
        "|---|---|",
        f"| measured flat throughput | {t['measured_flat_env_steps_per_second']:.2f} env-steps/s |",
        f"| arm-aware overhead ratio (3b; 1.0 if absent) | {t['arm_aware_overhead_ratio']:.3f} |",
        f"| effective arm-aware throughput | {t['env_steps_per_second']:.2f} env-steps/s |",
        f"| Box B cap | {d['cap_hours']:.1f} h (80% stop/report at {b['eighty_percent_cap_hours']:.1f} h) |",
        f"| setup / eval reserve | {d['setup_hours']:.1f} h / {d['eval_reserve_minutes']:.0f} min |",
        f"| projected training wall-clock (planned steps) | {b['projected_training_hours']:.2f} h |",
        f"| training budget | {b['training_budget_hours']:.2f} h |",
        f"| `--max-minutes` | {b['train_max_minutes']} |",
        f"| steps that fit under cap | {b['steps_that_fit']:,} |",
        f"| updates that fit | {b['updates_that_fit']:,} |",
        f"| poweroff timer | start + {b['poweroff_timer_hours_after_start']:.2f} h |",
        "",
        (
            "The agent fills the measured throughput JSON path and the two check reports before running Box B; "
            "this file is the small JSON+MD record under `outputs/s18_status/`."
        ),
        "",
        (
            "**Scratch route gate:** `decision.route == scratch` requires a coordinator top-up row before any "
            "Box B box is created: STOP, write the request, do not auto-provision the 16 h box. Warm start "
            "(10 h) proceeds only when the wave budget row still covers it."
            if d.get("stop_and_report")
            else "**Warm-start route:** proceeds only after `budget_guard.py` confirms the wave budget covers Box B."
        ),
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--throughput-json", required=True)
    p.add_argument("--warm-start-json", default=None, help="checkpoint load check report JSON")
    p.add_argument("--repro-compare-json", default=None, help="repro_compare.py report JSON")
    p.add_argument(
        "--env-overhead-json",
        default=None,
        help="step 3b/3c env overhead JSON (arm-aware vs flat step time); absent -> ratio 1.0",
    )
    p.add_argument("--warm-start-loaded", action="store_true", help="explicit override when no report exists")
    p.add_argument("--reproduction-sane", action="store_true", help="explicit override when no report exists")
    p.add_argument("--total-steps", type=float, default=TOTAL_STEPS_DEFAULT)
    p.add_argument(
        "--out-json",
        default="outputs/s18_status/box_a/step7_box_b_projection.json",
    )
    p.add_argument(
        "--out-md",
        default="outputs/s18_status/box_a/step7_box_b_projection.md",
    )
    args = p.parse_args(argv)
    throughput = _load_json(args.throughput_json)
    if throughput is None:
        raise SystemExit(f"throughput JSON not found: {args.throughput_json}")
    warm_report = _load_json(args.warm_start_json)
    repro_report = _load_json(args.repro_compare_json)
    overhead_report = _load_json(args.env_overhead_json)
    warm = args.warm_start_loaded or warm_start_loaded(warm_report)
    sane = args.reproduction_sane or reproduction_sane(repro_report)
    projection = build_projection(
        throughput=throughput,
        warm_start=warm,
        repro_sane=sane,
        total_steps=float(args.total_steps),
        warm_start_report=warm_report,
        repro_report=repro_report,
        env_overhead_report=overhead_report,
    )
    out_json = Path(args.out_json)
    out_md = Path(args.out_md)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(projection, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    out_md.write_text(render_markdown(projection), encoding="utf-8")
    print(f"[box-b-projection] wrote {out_json} and {out_md}; route={projection['decision']['route']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
