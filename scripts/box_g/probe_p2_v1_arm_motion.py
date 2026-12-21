#!/usr/bin/env python3
"""Probe P2: v1 checkpoint under the same random-arm-motion Play-v2 eval as the 4096-ep run.

Starts at 1024 episodes (seed 42) and extends to 4096 only when the initial run takes < 10 min.
``--dry-run`` prints the plan on CPU without importing Isaac Sim. Sim path UNTESTED IN SIMULATOR.
S18 evidence: ``outputs/s18_status/box_c_run.md:24-28`` (eval_jeplo_lab3.py produced 0.9790/0.9888;
this probe reuses the twin runner ``arm_motion_stability_eval.py --policy-mode v1``).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.box_g import boxg_common as common

EVAL_RUNNER = "policy/locomotion/eval/arm_motion_stability_eval.py"
DEFAULT_CAPABILITY = "configs/capabilities/jeplo_adapted.yaml"


def build_plan(args: argparse.Namespace) -> dict[str, Any]:
    initial = int(args.episodes)
    extend = int(args.extend_episodes) if not args.no_extend else None
    return {
        "probe": "P2",
        "status": "DRY_RUN",
        "s18_eval_script": common.S18_EVAL_SCRIPT,
        "s18_eval_script_evidence": common.S18_EVAL_SCRIPT_EVIDENCE,
        "runner": EVAL_RUNNER,
        "runner_mode": {
            "policy_mode": "v1",
            "task": args.task,
            "seed": int(args.seed),
            "episodes": initial,
            "extend_to": extend,
            "extend_if_minutes_under": float(args.max_minutes_before_extend),
            "note": (
                "measurement-only (--no-gate) run of the v1 policy on the JEPLO Play-v2 arm-aware "
                "env: arm motion events stay active and the runner slices the 1051-D arm-aware obs "
                "to the 845-D v1 layout for the v1 policy; verdict NOT COMPUTED (probe)"
            ),
        },
        "checkpoint": str(args.checkpoint),
        "output": str(Path(args.out_dir) / "eval_p2_v1_1024.json"),
        "output_extended": str(Path(args.out_dir) / "eval_p2_v1_4096.json"),
        "measurement_only": True,
        "verdict": "NOT COMPUTED (probe)",
        "baseline_json": str(args.baseline_json) if args.baseline_json else None,
        "command": [
            "/workspace/isaaclab/isaaclab.sh -p", EVAL_RUNNER,
            f"--task {args.task}", "--policy-mode v1", "--no-gate",
            f"--checkpoint {args.checkpoint}",
            *([f"--baseline-json {args.baseline_json}"] if args.baseline_json else []),
            f"--num-episodes {initial}", f"--seed {int(args.seed)}",
            f"--output {Path(args.out_dir) / 'eval_p2_v1_1024.json'}",
            "--capability-config", args.capability_config,
        ],
        "label": "UNTESTED IN SIMULATOR",
    }


def _load_runner():
    path = _REPO_ROOT / EVAL_RUNNER
    spec = importlib.util.spec_from_file_location("_boxg_p2_arm_eval", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _run_once(args: argparse.Namespace, episodes: int, output: Path) -> float:
    module = _load_runner()
    parser = module._build_parser()
    argv = [
        "--task", str(args.task),
        "--policy-mode", "v1",
        "--no-gate",
        "--checkpoint", str(args.checkpoint),
        "--num-episodes", str(int(episodes)),
        "--seed", str(int(args.seed)),
        "--output", str(output),
        "--capability-config", str(args.capability_config),
    ]
    if args.baseline_json:
        argv += ["--baseline-json", str(args.baseline_json)]
    ns = parser.parse_args(argv)
    ns.enable_cameras = False  # LiDAR-only eval: RTX renderer stalls under --headless
    # The runner's own guard requires 4096 in gate mode; measurement-only probe starts at 1024.
    module._CFG["eval"]["no_fall_episodes"] = min(int(episodes), common.P2_EPISODES_INITIAL)
    capability = module._CORE.load_capability(ns.capability_config)
    from isaaclab.app import AppLauncher

    launcher = AppLauncher(ns)
    app = launcher.app
    t0 = time.monotonic()
    try:
        rc = module._run(ns, capability, None)
        if rc != 0:
            raise RuntimeError(f"arm_motion_stability_eval returned rc={rc}")
        elapsed = time.monotonic() - t0
    except BaseException:  # noqa: BLE001 - Kit close exits 0 and swallows the traceback
        import traceback

        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(3)
    finally:
        app.close()
    return elapsed


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--baseline-json", default=None, help="Optional; gate skipped with --no-gate measurement mode.")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--task", default="Isaac-Go2-Arx5-JeploLab3-ArmAware-Play-v2")
    ap.add_argument("--capability-config", default=DEFAULT_CAPABILITY)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--episodes", type=int, default=common.P2_EPISODES_INITIAL)
    ap.add_argument("--extend-episodes", type=int, default=common.P2_EPISODES_EXTEND)
    ap.add_argument("--max-minutes-before-extend", type=float, default=common.P2_EXTEND_MAX_MINUTES)
    ap.add_argument("--no-extend", action="store_true")
    ap.add_argument("--dry-run", "--dry_run", dest="dry_run", action="store_true")
    args = ap.parse_args(argv)
    out_dir = Path(args.out_dir)
    plan = build_plan(args)
    if args.dry_run:
        print(json.dumps(plan, indent=2, sort_keys=True))
        return 0
    out_dir.mkdir(parents=True, exist_ok=True)
    elapsed_initial = _run_once(args, args.episodes, Path(plan["output"]))
    minutes = elapsed_initial / 60.0
    extended = False
    elapsed_ext = None
    if not args.no_extend and common.p2_extend_decision(minutes):
        elapsed_ext = _run_once(args, args.extend_episodes, Path(plan["output_extended"]))
        extended = True
    summary = {
        "probe": "P2",
        "status": "MEASURED",
        "s18_eval_script": common.S18_EVAL_SCRIPT,
        "initial_episodes": int(args.episodes),
        "initial_minutes": minutes,
        "extend_threshold_minutes": float(args.max_minutes_before_extend),
        "extended": extended,
        "extended_episodes": int(args.extend_episodes) if extended else None,
        "extended_minutes": (elapsed_ext / 60.0) if elapsed_ext is not None else None,
        "outputs": {"initial": plan["output"], **({"extended": plan["output_extended"]} if extended else {})},
    }
    common.write_json(out_dir / "p2_result.json", summary)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
