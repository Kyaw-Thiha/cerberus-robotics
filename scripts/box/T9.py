#!/usr/bin/env python3
"""T9: scripted expert closed loop, base free, 50 eps, v2 and v2.1 legs."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.box import job_common as jc

JOB = "T9"


def build_plan(args, d):
    c = lambda p: jc._host_to_container(p, d["data_dir"])
    ep = 1 if args.smoke_one else 50
    root = str(Path(args.work_dir) / "runs" / JOB)
    commands = []
    for tag, leg_models in (("v2", d["leg_models"]), ("v2_1", d["v21_leg_models"])):
        out = f"{root}/scripted_free_{tag}"
        commands.append({
            "name": f"scripted_free_{tag}",
            "argv": jc.container_eval_command(
                "scripts/eval_pick_place_vision.py",
                ["--dataset", c(d["pick_vision_dataset"]), "--policy", "scripted_expert",
                 "--obs-variant", "vision", "--base_mode", "free",
                 "--leg_models", c(leg_models), "--episodes", str(ep),
                 "--seed-base", str(args.seed_base), "--parallel-envs", "8",
                 "--max-episode-steps", "600", "--output-dir", c(out),
                 "--cell-id", f"T9_scripted_free_{tag}", "--algo", "scripted_expert",
                 "--data-source", "scripted", "--n-demos", "100", "--steps", "0",
                 "--no-videos", "--commit", "{commit}"],
                data_dir=d["data_dir"]),
            "output_dir": out,
        })
    return {
        "config_files": ["configs/pick_place_demos.yaml", "policy/manipulation/eval/config.yaml"],
        "parameters": {"policy": "scripted_expert", "base_mode": "free", "episodes": 50,
                       "leg_policies": ["v2", "v2.1"], "seed_base": args.seed_base},
        "commands": commands,
        "notes": ["closed-loop scripted expert with base free; v2.1 ONNX must be exported before running"],
    }


def main(argv=None):
    ap = jc.common_parser(__doc__)
    args = ap.parse_args(argv)
    d = jc.resolve_defaults(args)
    return jc.finalize(JOB, build_plan(args, d), args, d)


if __name__ == "__main__":
    raise SystemExit(main())
