#!/usr/bin/env python3
"""Cost of one full ACT run and of the first 24 main-test runs from the J7 timing JSON.

Uses J7's `wall_seconds_per_step` (data loading + training step) when present, otherwise a clearly
marked INFERRED placeholder. Training steps: 100,000 is the S22 drawer-student setting (batch 8);
30,000 is the shorter option for the planner. New skills run at 25 Hz (dt 0.04 s).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

USD_PER_HOUR = 1.087
CONTROL_RATE_HZ = 25
CONTROL_DT_S = 0.04
FIRST_24_RUNS = 24
EVAL_EPISODES_PER_RUN = 100
DEMOS_PER_DEMO_COUNT = {25: 12, 100: 12}  # 24 runs: 12 policies x 25 demos + 12 x 100 demos = 1500 demos
TRAIN_STEP_OPTIONS = (100000, 30000)
S22_TRAIN_STEPS = 100000
DEFAULT_BATCH_SIZE = 8
DEFAULT_FRAMES_PER_DEMO = 900  # floor_pick/counter_pick max_episode_steps in observation.yaml


def _hours(seconds: float) -> float:
    return seconds / 3600.0


def _usd(seconds: float) -> float:
    return _hours(seconds) * USD_PER_HOUR


def build_cost(j7: dict | None, *, demo_seconds_each: float = 30.0,
               eval_seconds_each: float = 20.0, frames_per_demo: float | None = None,
               batch_size: int | None = None) -> dict:
    wall_s = None
    if isinstance(j7, dict):
        wall_s = j7.get("wall_seconds_per_step")
        if wall_s is None and isinstance(j7.get("timing_selected"), dict):
            wall_s = j7["timing_selected"].get("wall_seconds_per_step")
    measured = bool(isinstance(j7, dict) and j7.get("status") == "OK" and wall_s is not None)
    wall_s = float(wall_s) if wall_s is not None else 0.25  # INFERRED placeholder until J7 runs
    batch = int(batch_size or (j7 or {}).get("batch_size") or DEFAULT_BATCH_SIZE)
    dataset = (j7 or {}).get("datasets", {}).get("selected", {}) if isinstance(j7, dict) else {}
    if frames_per_demo is None and dataset.get("episodes") and dataset.get("frames"):
        frames_per_demo = float(dataset["frames"]) / float(dataset["episodes"])
    frames_src = "J7 dataset frames/episodes"
    if not frames_per_demo:
        frames_per_demo = float(DEFAULT_FRAMES_PER_DEMO)
        frames_src = "skill spec max_episode_steps (observed spec frames/demo)"
    demos_total = sum(count * n for count, n in DEMOS_PER_DEMO_COUNT.items())  # 1500 demos across 24 runs
    demo_s_run = demos_total / FIRST_24_RUNS * demo_seconds_each
    demo_s_24 = demos_total * demo_seconds_each
    eval_s_run = EVAL_EPISODES_PER_RUN * eval_seconds_each
    eval_s_24 = eval_s_run * FIRST_24_RUNS
    shared = {
        "demo_recording": {
            "seconds": demo_s_run, "hours": _hours(demo_s_run), "usd": _usd(demo_s_run),
            "seconds_24": demo_s_24, "usd_24": _usd(demo_s_24),
            "source": f"demos per policy at {CONTROL_RATE_HZ} Hz (dt {CONTROL_DT_S}) control rate; "
                      f"{demo_seconds_each:g} s/demo INFERRED (J6 summary when present)",
            "label": "INFERRED",
        },
        "eval_100_episodes": {
            "seconds": eval_s_run, "hours": _hours(eval_s_run), "usd": _usd(eval_s_run),
            "seconds_24": eval_s_24, "usd_24": _usd(eval_s_24),
            "source": f"100 episodes x {eval_seconds_each:g} s/episode at {CONTROL_RATE_HZ} Hz "
                      "INFERRED (sim speed not measured)",
            "label": "INFERRED",
        },
    }
    options = {}
    for steps in TRAIN_STEP_OPTIONS:
        key = f"train_{steps}"
        train_s_run = wall_s * steps
        train_s_24 = train_s_run * FIRST_24_RUNS
        options[key] = {
            "steps": int(steps),
            "seconds": train_s_run, "hours": _hours(train_s_run), "usd": _usd(train_s_run),
            "seconds_24": train_s_24, "usd_24": _usd(train_s_24),
            "epochs_at_25_demos": steps * batch / (25.0 * frames_per_demo),
            "epochs_at_100_demos": steps * batch / (100.0 * frames_per_demo),
            "source": f"J7 wall_seconds_per_step {wall_s:.4f} x {steps} steps, batch {batch}, "
                      f"{frames_per_demo:g} frames/demo ({frames_src})",
            "label": "INFERRED from J7 MEASURED wall time" if measured else "INFERRED placeholder (J7 not measured)",
        }
        options[key]["total_usd_run"] = options[key]["usd"] + shared["demo_recording"]["usd"] + shared["eval_100_episodes"]["usd"]
        options[key]["total_usd_24"] = options[key]["usd_24"] + shared["demo_recording"]["usd_24"] + shared["eval_100_episodes"]["usd_24"]
    return {
        "usd_per_hour": USD_PER_HOUR,
        "control_rate_hz": CONTROL_RATE_HZ,
        "control_dt_s": CONTROL_DT_S,
        "batch_size": batch,
        "frames_per_demo": float(frames_per_demo),
        "frames_per_demo_source": frames_src,
        "train_steps_s22": S22_TRAIN_STEPS,
        "train_steps_source": "policy/manipulation/algorithms/act/drawer_vision.yaml steps: 100000; "
                              "S19 checkpoint .../checkpoints/100000 (outputs/s22_status/state/status.md)",
        "wall_seconds_per_step": wall_s,
        "wall_seconds_per_step_label": "MEASURED J7" if measured else "INFERRED placeholder (J7 not measured)",
        "j7_status": (j7 or {}).get("status", "UNKNOWN") if isinstance(j7, dict) else "MISSING",
        "shared": shared,
        "options": options,
        "first_24_runs_assumption": "first 24 runs = 12 policies x 25 demos + 12 x 100 demos = 1500 demos; "
                                    "24 policies x 100 eval episodes",
        "note": "Everything INFERRED until J7/J6/eval timing are measured; J7 wall_seconds_per_step replaces "
                "the placeholder when outputs/s25_status/act/j7_act_timing.json exists.",
    }


def render_markdown(cost: dict) -> str:
    lines = [
        "# ACT cost table (INFERRED until measured)",
        "",
        f"Rate {cost['usd_per_hour']} USD/h; control rate {cost['control_rate_hz']} Hz (dt {cost['control_dt_s']} s); "
        f"batch {cost['batch_size']}; {cost['frames_per_demo']:g} frames/demo ({cost['frames_per_demo_source']}). "
        f"Wall seconds/step: {cost['wall_seconds_per_step']:.4f} ({cost['wall_seconds_per_step_label']}).",
        f"Training steps per run: {cost['train_steps_s22']} is the S22 drawer-student setting "
        f"({cost['train_steps_source']}); {TRAIN_STEP_OPTIONS[1]} is the shorter planner option.",
        "",
        "| Option | Line | Seconds (one run) | USD (one run) | Seconds (first 24) | USD (first 24) | Epochs @25 demos | Epochs @100 demos | Label | Source |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for key, opt in cost["options"].items():
        lines.append(
            f"| {opt['steps']} steps | act_training | {opt['seconds']:.1f} | {opt['usd']:.2f} | "
            f"{opt['seconds_24']:.1f} | {opt['usd_24']:.2f} | {opt['epochs_at_25_demos']:.2f} | "
            f"{opt['epochs_at_100_demos']:.2f} | {opt['label']} | {opt['source']} |"
        )
        demo = cost["shared"]["demo_recording"]
        ev = cost["shared"]["eval_100_episodes"]
        lines.append(
            f"| {opt['steps']} steps | demo_recording | {demo['seconds']:.1f} | {demo['usd']:.2f} | "
            f"{demo['seconds_24']:.1f} | {demo['usd_24']:.2f} | - | - | {demo['label']} | {demo['source']} |"
        )
        lines.append(
            f"| {opt['steps']} steps | eval_100_episodes | {ev['seconds']:.1f} | {ev['usd']:.2f} | "
            f"{ev['seconds_24']:.1f} | {ev['usd_24']:.2f} | - | - | {ev['label']} | {ev['source']} |"
        )
        lines.append(
            f"| {opt['steps']} steps | **total** | | **{opt['total_usd_run']:.2f}** | | "
            f"**{opt['total_usd_24']:.2f}** | | | INFERRED | {cost['first_24_runs_assumption']} |"
        )
    lines += ["", cost["note"], ""]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--j7", default="outputs/s25_status/act/j7_act_timing.json")
    ap.add_argument("--out-json", default="outputs/s25_status/act/cost.json")
    ap.add_argument("--out-md", default="outputs/s25_status/act/cost.md")
    ap.add_argument("--demo-seconds-each", type=float, default=30.0)
    ap.add_argument("--eval-seconds-each", type=float, default=20.0)
    ap.add_argument("--frames-per-demo", type=float, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    args = ap.parse_args()
    j7_path = Path(args.j7)
    j7 = json.loads(j7_path.read_text()) if j7_path.is_file() else None
    cost = build_cost(j7, demo_seconds_each=args.demo_seconds_each, eval_seconds_each=args.eval_seconds_each,
                      frames_per_demo=args.frames_per_demo, batch_size=args.batch_size)
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(cost, indent=2, sort_keys=True) + "\n")
    Path(args.out_md).write_text(render_markdown(cost))
    print(json.dumps(cost, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
