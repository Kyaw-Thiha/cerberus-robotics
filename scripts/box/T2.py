#!/usr/bin/env python3
"""T2: static poses (20 poses x 128 eps; zero command 10 s and 0.5 m/s)."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.box import job_common as jc

JOB = "T2"


def build_plan(args, d):
    c = lambda p: jc._host_to_container(p, d["data_dir"])
    ep = 1 if args.smoke_one else 128
    root = str(Path(args.work_dir) / "runs" / JOB)
    env = {
        "CERBERUS_STATIC_POSES": "20",
        "CERBERUS_STATIC_POSE_COMMANDS": "zero_10s,0.5mps",
    }
    commands = []
    for tag, ckpt in (("v2", d["v2_checkpoint"]), ("v2_1", d["v21_checkpoint"])):
        out = f"{root}/static_poses_20x128_{tag}.json"
        commands.append({
            "name": f"static_poses_{tag}",
            "argv": jc.container_eval_command(
                "policy/locomotion/eval/arm_motion_stability_eval.py",
                ["--checkpoint", c(ckpt), "--no-gate", "--num-episodes", str(ep),
                 "--joint-target-interface", "--output", c(out)],
                data_dir=d["data_dir"], env=env),
            "output_dir": str(Path(out).parent),
        })
    return {
        "config_files": ["policy/locomotion/eval/arm_motion_stability_spec.yaml",
                         "configs/capabilities/jeplo_adapted.yaml"],
        "parameters": {"poses": 20, "episodes_per_pose": 128,
                       "commands": ["zero_cmd_10s", "0.5_mps"]},
        "commands": commands,
        "notes": [("static-pose sweep (20 poses) needs a pose-sweep hook; existing stability eval has no "
                   "static_pose flag yet, env vars document the planned hook")],
    }


def main(argv=None):
    ap = jc.common_parser(__doc__)
    args = ap.parse_args(argv)
    d = jc.resolve_defaults(args)
    return jc.finalize(JOB, build_plan(args, d), args, d)


if __name__ == "__main__":
    raise SystemExit(main())
