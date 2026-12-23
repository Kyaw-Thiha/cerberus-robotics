#!/usr/bin/env python3
"""T4: fresh-seed teacher eval iter 300 (256 envs pinned + 50 free camera episodes)."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.box import job_common as jc

JOB = "T4"
FRESH_SEED = 4242


def build_plan(args, d):
    c = lambda p: jc._host_to_container(p, d["data_dir"])
    ep256, ep50 = (1, 1) if args.smoke_one else (256, 50)
    root = str(Path(args.work_dir) / "runs" / JOB)
    pinned = f"{root}/teacher_pinned_256"
    free = f"{root}/teacher_free_camera_50"
    commands = [
        {"name": "teacher_pinned_256",
         "argv": jc.container_eval_command(
             "scripts/eval_teacher.py",
             ["--checkpoint", c(d["teacher_checkpoint"]), "--task", "drawer",
              "--num_envs", str(ep256), "--steps", "600", "--seed", str(FRESH_SEED),
              "--mode", "deterministic", "--out_dir", c(pinned), "--no_video", "--headless"],
             data_dir=d["data_dir"]),
         "output_dir": pinned},
        {"name": "teacher_free_camera_50",
         "argv": jc.container_eval_command(
             "scripts/box_g/teacher_variant_entry.py",
             ["--teacher-config", "policy/manipulation/skills/articulated_open/eval_free_base.yaml",
              "eval", "--checkpoint", c(d["teacher_checkpoint"]), "--task", "drawer",
              "--num_envs", str(ep50), "--steps", "600", "--seed", str(FRESH_SEED),
              "--mode", "deterministic", "--out_dir", c(free), "--headless",
              "--leg_models", c(d["leg_models"])],
             data_dir=d["data_dir"]),
         "output_dir": free},
    ]
    return {
        "config_files": ["policy/manipulation/skills/articulated_open/eval_free_base.yaml",
                         "policy/manipulation/eval/config.yaml"],
        "parameters": {"checkpoint": "iter 300", "seed": FRESH_SEED,
                       "pinned_envs": 256, "free_camera_episodes": 50,
                       "selection_seed_excluded": 42},
        "commands": commands,
        "notes": ["fresh seed differs from the selection seed 42; teacher checkpoint is iter 300"],
    }


def main(argv=None):
    ap = jc.common_parser(__doc__)
    args = ap.parse_args(argv)
    d = jc.resolve_defaults(args)
    return jc.finalize(JOB, build_plan(args, d), args, d)


if __name__ == "__main__":
    raise SystemExit(main())
