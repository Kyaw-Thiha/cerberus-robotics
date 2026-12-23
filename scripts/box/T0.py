#!/usr/bin/env python3
"""T0: leg integration baseline (carry 3x64, random-arm 4096, joint-target 256, drawer 50, replay 256)."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.box import job_common as jc

JOB = "T0"


def build_plan(args, d):
    c = lambda p: jc._host_to_container(p, d["data_dir"])
    ep = lambda n: 1 if args.smoke_one else n
    root = str(Path(args.work_dir) / "runs" / JOB)
    carry = f"{root}/carry"
    random = f"{root}/random_arm_4096.json"
    joint = f"{root}/joint_target_256"
    drawer = f"{root}/integrated_drawer_50"
    replay = f"{root}/replay_validation_256"
    container_env = {"CERBERUS_TRAJECTORY_SPLIT": "validation"}
    return {
        "config_files": [
            "configs/capabilities/jeplo_adapted.yaml",
            "policy/manipulation/eval/config.yaml",
            "policy/locomotion/eval/arm_motion_stability_spec.yaml",
        ],
        "parameters": {
            "carry": {"source": "attached_cube", "episodes": 64,
                      "speeds": ["min", "midpoint", "max"]},
            "random_arm": {"episodes": 4096},
            "joint_target": {"episodes": 256},
            "integrated_drawer": {"episodes": 50, "base_mode": "free"},
            "replay_validation": {"episodes": 256, "split": "validation"},
        },
        "commands": [
            {"name": "carry_3x64",
             "argv": jc.container_eval_command(
                 "scripts/carry_test.py",
                 ["--leg_models", c(d["leg_models"]), "--out_dir", c(carry),
                  "--source", "attached_cube", "--num-episodes", str(ep(64)),
                  "--speed-names", "min", "midpoint", "max",
                  "--capability-config", "configs/capabilities/jeplo_adapted.yaml",
                  "--seed", "42", "--device", "cuda:0"],
                 data_dir=d["data_dir"]),
             "output_dir": carry},
            {"name": "random_arm_4096",
             "argv": jc.container_eval_command(
                 "policy/locomotion/plugins/jeplo_lab3/rl/eval/eval_jeplo_lab3.py",
                 ["--checkpoint", c(d["v2_checkpoint"]), "--baseline-json", c(d["baseline"]),
                  "--num-episodes", str(ep(4096)), "--seed", "42",
                  "--output", c(random), "--device", "cuda:0"],
                 data_dir=d["data_dir"]),
             "output_dir": str(Path(random).parent)},
            {"name": "joint_target_256",
             "argv": jc.container_eval_command(
                 "scripts/p3b_training_env_eval.py",
                 ["--checkpoint", c(d["v2_checkpoint"]), "--hdf5", c(d["hdf5"]),
                  "--out_dir", c(joint), "--num-episodes", str(ep(256)), "--steps", "600"],
                 data_dir=d["data_dir"]),
             "output_dir": joint},
            {"name": "integrated_drawer_50",
             "argv": jc.container_eval_command(
                 "scripts/eval_drawer_il.py",
                 ["--dataset", c(d["drawer_dataset"]), "--policy", "learned",
                  "--checkpoint", c(d["drawer_student"]), "--episodes", str(ep(50)),
                  "--seed-base", str(args.seed_base), "--parallel-envs", "8",
                  "--max-episode-steps", "600", "--output-dir", c(drawer),
                  "--cell-id", "T0_integrated_drawer_50", "--algo", "act",
                  "--data-source", "rl_teacher", "--n-demos", "200", "--steps", "100000",
                  "--base_mode", "free", "--leg_models", c(d["leg_models"]),
                  "--device", "cuda:0", "--headless", "--enable_cameras",
                  "--commit", "{commit}"],
                 data_dir=d["data_dir"]),
             "output_dir": drawer},
            {"name": "replay_validation_256",
             "argv": jc.container_eval_command(
                 "scripts/p3b_training_env_eval.py",
                 ["--checkpoint", c(d["v2_checkpoint"]), "--hdf5", c(d["hdf5"]),
                  "--out_dir", c(replay), "--num-episodes", str(ep(256)), "--steps", "600",
                  "--conditions", "cond1_scripted_joint_targets"],
                 data_dir=d["data_dir"], env=container_env),
             "output_dir": replay},
        ],
        "notes": [("replay is requested on the bank validation split; existing p3b script reads the demo HDF5, "
                   "operator passes the validation-split HDF5/bank selection"),
                  "simulator paths UNTESTED IN SIMULATOR (CPU dry-run only)"],
    }


def main(argv=None):
    ap = jc.common_parser(__doc__)
    args = ap.parse_args(argv)
    d = jc.resolve_defaults(args)
    return jc.finalize(JOB, build_plan(args, d), args, d)


if __name__ == "__main__":
    raise SystemExit(main())
