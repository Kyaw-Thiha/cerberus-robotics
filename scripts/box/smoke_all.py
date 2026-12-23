#!/usr/bin/env python3
"""One-episode smoke runs for both env stacks; writes a result JSON."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.box import job_common as jc


def build_plan(args, defaults):
    data = defaults["data_dir"]
    work = args.work_dir
    c = lambda p: jc._host_to_container(p, data)
    play_out_host = str(Path(work) / "runs" / "smoke_all" / "play_v2_smoke.json")
    teacher_out = str(Path(work) / "runs" / "smoke_all" / "drawer_pinned")
    pick_out = str(Path(work) / "runs" / "smoke_all" / "pick_place")
    commands = [
        {"name": "smoke_play_v2",
         "argv": jc.container_eval_command(
             "policy/locomotion/plugins/jeplo_lab3/env/smoke_arm_aware.py",
             ["--task", "Isaac-Go2-Arx5-JeploLab3-ArmAware-Play-v2", "--num_envs", "1",
              "--steps", "600", "--out", c(play_out_host)],
             data_dir=data),
         "output_dir": str(Path(work) / "runs" / "smoke_all")},
        {"name": "smoke_drawer_teacher",
         "argv": jc.container_eval_command(
             "scripts/eval_teacher.py",
             ["--checkpoint", c(defaults["teacher_checkpoint"]), "--task", "drawer",
              "--num_envs", "1", "--steps", "600", "--seed", "42", "--mode", "deterministic",
              "--out_dir", c(teacher_out), "--no_video", "--headless"],
             data_dir=data),
         "output_dir": teacher_out},
        {"name": "smoke_pick_place",
         "argv": jc.container_eval_command(
             "scripts/eval_pick_place_vision.py",
             ["--dataset", c(defaults["pick_vision_dataset"]), "--policy", "scripted_expert",
              "--obs-variant", "vision", "--episodes", "1", "--seed-base", str(args.seed_base),
              "--parallel-envs", "1", "--max-episode-steps", "600", "--output-dir", c(pick_out),
              "--cell-id", "smoke_pick_place", "--algo", "scripted_expert", "--data-source", "scripted",
              "--n-demos", "100", "--steps", "0", "--no-videos", "--commit", "{commit}"],
             data_dir=data),
         "output_dir": pick_out},
    ]
    return {
        "config_files": ["configs/capabilities/jeplo_adapted.yaml",
                         "policy/manipulation/eval/config.yaml"],
        "parameters": {"steps": 600, "seed": 42, "one_episode": True},
        "commands": commands,
        "notes": ["one-episode smoke of the exact eval configs; simulator path UNTESTED IN SIMULATOR"],
    }


def main(argv=None):
    ap = jc.common_parser(__doc__)
    args = ap.parse_args(argv)
    defaults = jc.resolve_defaults(args)
    return jc.finalize("smoke_all", build_plan(args, defaults), args, defaults)


if __name__ == "__main__":
    raise SystemExit(main())
