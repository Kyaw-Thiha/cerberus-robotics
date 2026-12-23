#!/usr/bin/env python3
"""T1: replay with arm speed clamped 0.3 rad/s and time-stretch x2, 128 eps, v2 and v2.1."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.box import job_common as jc

JOB = "T1"


def build_plan(args, d):
    c = lambda p: jc._host_to_container(p, d["data_dir"])
    ep = 1 if args.smoke_one else 128
    root = str(Path(args.work_dir) / "runs" / JOB)
    env = {"CERBERUS_ARM_SPEED_CLAMP_RAD_S": "0.3", "CERBERUS_REPLAY_TIME_STRETCH": "2"}
    commands = []
    for tag, ckpt in (("v2", d["v2_checkpoint"]), ("v2_1", d["v21_checkpoint"])):
        out = f"{root}/replay_clamped_0p3_stretch_x2_{tag}"
        commands.append({
            "name": f"replay_{tag}",
            "argv": jc.container_eval_command(
                "scripts/p4ik_replay_eval.py",
                ["--checkpoint", c(ckpt), "--hdf5", c(d["hdf5"]), "--out_dir", c(out),
                 "--num-episodes", str(ep), "--steps", "600", "--capability-config",
                 "configs/capabilities/jeplo_adapted.yaml"],
                data_dir=d["data_dir"], env=env),
            "output_dir": out,
        })
    return {
        "config_files": ["configs/capabilities/jeplo_adapted.yaml",
                         "policy/locomotion/eval/replay_eval_core.py"],
        "parameters": {"arm_speed_clamp_rad_s": 0.3, "time_stretch": 2.0,
                       "episodes": 128, "checkpoints": ["v2", "v2.1"]},
        "commands": commands,
        "notes": [("existing replay scripts do not expose clamp/time-stretch flags yet; env vars are the "
                   "planned hook and are ignored until a replay wrapper reads them")],
    }


def main(argv=None):
    ap = jc.common_parser(__doc__)
    args = ap.parse_args(argv)
    d = jc.resolve_defaults(args)
    return jc.finalize(JOB, build_plan(args, d), args, d)


if __name__ == "__main__":
    raise SystemExit(main())
