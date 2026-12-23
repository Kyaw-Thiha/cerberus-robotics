#!/usr/bin/env python3
"""T3: pinned re-run of the S19 drawer student on its 50 free-base seeds with reset-state log."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.box import job_common as jc

JOB = "T3"


def build_plan(args, d):
    c = lambda p: jc._host_to_container(p, d["data_dir"])
    ep = 1 if args.smoke_one else 50
    out = str(Path(args.work_dir) / "runs" / JOB)
    argv = jc.container_eval_command(
        "scripts/eval_drawer_il.py",
        ["--dataset", c(d["drawer_dataset"]), "--policy", "learned",
         "--checkpoint", c(d["drawer_student"]), "--episodes", str(ep),
         "--seed-base", str(args.seed_base), "--parallel-envs", "8",
         "--max-episode-steps", "600", "--output-dir", c(out),
         "--cell-id", "T3_pinned_s19_drawer_student_50", "--algo", "act",
         "--data-source", "rl_teacher", "--n-demos", "200", "--steps", "100000",
         "--base_mode", "pinned", "--device", "cuda:0", "--headless", "--enable_cameras",
         "--deviations", "pinned_rerun_of_free_base_seeds;reset_state_log_in_episode_records",
         "--commit", "{commit}"],
        data_dir=d["data_dir"],
    )
    return {
        "config_files": ["policy/manipulation/eval/config.yaml",
                         "policy/manipulation/skills/articulated_open/success.py"],
        "parameters": {"base_mode": "pinned", "episodes": 50, "seed_base": args.seed_base,
                       "seeds": "same as S19 free-base eval", "reset_state_log": True},
        "commands": [{"name": "drawer_pinned_rerun", "argv": argv, "output_dir": out}],
        "notes": [("eval_drawer_il writes per-episode records; a dedicated reset-state log is not exposed "
                   "by the existing script today (deviation recorded in the results row)")],
    }


def main(argv=None):
    ap = jc.common_parser(__doc__)
    args = ap.parse_args(argv)
    d = jc.resolve_defaults(args)
    return jc.finalize(JOB, build_plan(args, d), args, d)


if __name__ == "__main__":
    raise SystemExit(main())
