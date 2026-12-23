#!/usr/bin/env python3
"""Leg acceptance gate evaluation: phase-0 baseline, stability gate and joint-target 256."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.box import job_common as jc

JOB = "gate_eval_legs"


def build_plan(args, d):
    c = lambda p: jc._host_to_container(p, d["data_dir"])
    ep4k, ep256 = (1, 1) if args.smoke_one else (4096, 256)
    root = str(Path(args.work_dir) / "runs" / JOB)
    baseline = f"{root}/phase0_baseline.json"
    commands = [{
        "name": "phase0_baseline",
        "argv": [sys.executable, "scripts/box_a/make_phase0_baseline.py", "--out", baseline],
        "output_dir": root,
    }]
    for tag, ckpt in (("v2", d["v2_checkpoint"]), ("v2_1", d["v21_checkpoint"])):
        stability = f"{root}/stability_{tag}.json"
        joint = f"{root}/joint_target_{tag}.json"
        commands.append({
            "name": f"stability_{tag}",
            "argv": jc.container_eval_command(
                "policy/locomotion/eval/arm_motion_stability_eval.py",
                ["--checkpoint", c(ckpt), "--eval-protocol", "arm_motion_stability_v2",
                 "--num-episodes", str(ep4k), "--seed", "42", "--baseline-json", c(baseline),
                 "--output", c(stability), "--device", "cuda:0"],
                data_dir=d["data_dir"]),
            "output_dir": root,
        })
        commands.append({
            "name": f"joint_target_{tag}",
            "argv": jc.container_eval_command(
                "policy/locomotion/plugins/jeplo_lab3/rl/eval/eval_jeplo_lab3.py",
                ["--checkpoint", c(ckpt), "--arm-interface", "joint_targets",
                 "--baseline-json", c(baseline), "--num-episodes", str(ep256),
                 "--seed", "42", "--output", c(joint), "--device", "cuda:0", "--headless"],
                data_dir=d["data_dir"]),
            "output_dir": root,
        })
    return {
        "config_files": ["policy/locomotion/eval/arm_motion_stability_spec.yaml",
                         "configs/capabilities/jeplo_adapted.yaml"],
        "parameters": {"stability_episodes": 4096, "joint_target_episodes": 256,
                       "checkpoints": ["v2", "v2.1"]},
        "commands": commands,
        "notes": ["gate refuses without the Phase-0 baseline; baseline is regenerated first"],
    }


def main(argv=None):
    ap = jc.common_parser(__doc__)
    args = ap.parse_args(argv)
    d = jc.resolve_defaults(args)
    return jc.finalize(JOB, build_plan(args, d), args, d)


if __name__ == "__main__":
    raise SystemExit(main())
