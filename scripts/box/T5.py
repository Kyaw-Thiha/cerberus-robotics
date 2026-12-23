#!/usr/bin/env python3
"""T5: n_action_steps=1 temporal-ensembling check (10 eps, J2 privileged + control)."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.box import job_common as jc

JOB = "T5"


def build_plan(args, d):
    c = lambda p: jc._host_to_container(p, d["data_dir"])
    ep = 1 if args.smoke_one else 10
    root = str(Path(args.work_dir) / "runs" / JOB)
    commands = []
    for tag, extra in (("ensemble_0p01", ["--temporal-ensemble-coeff", "0.01"]),
                       ("control", [])):
        out = f"{root}/{tag}"
        commands.append({
            "name": f"j2_{tag}",
            "argv": jc.container_eval_command(
                "scripts/eval_pick_place_vision.py",
                ["--dataset", c(d["pick_privileged_dataset"]), "--policy", "learned",
                 "--checkpoint", c(d["j2_checkpoint"]), "--obs-variant", "privileged",
                 "--episodes", str(ep), "--seed-base", str(args.seed_base),
                 "--parallel-envs", "8", "--max-episode-steps", "600",
                 "--output-dir", c(out), "--cell-id", f"T5_j2_{tag}", "--algo", "act",
                 "--data-source", "scripted", "--n-demos", "100", "--steps", "100000",
                 "--no-videos", "--commit", "{commit}", *extra],
                data_dir=d["data_dir"]),
            "output_dir": out,
        })
    return {
        "config_files": ["policy/manipulation/eval/config.yaml"],
        "parameters": {"n_action_steps": 1, "temporal_ensemble_coeff": 0.01, "episodes": 10,
                       "policy": "J2 privileged ACT"},
        "commands": commands,
        "notes": ["--temporal-ensemble-coeff sets n_action_steps=1 in the existing eval policy loader"],
    }


def main(argv=None):
    ap = jc.common_parser(__doc__)
    args = ap.parse_args(argv)
    d = jc.resolve_defaults(args)
    return jc.finalize(JOB, build_plan(args, d), args, d)


if __name__ == "__main__":
    raise SystemExit(main())
