#!/usr/bin/env python3
"""Run the AUTHORS' JEPLO training script with the arm modelled as a payload, nothing else changed.

The authors' ``scripts/train.py`` hardcodes its task and builds the config through Hydra from the registered
``Go2LocoEnvCfg``. To put the arm on that robot without touching their code, this wrapper:

1. registers their tasks (``import go2_parkour.tasks``),
2. re-points their own startup mass and CoM events at the arm payload
   (``apply_jeplo_payload_events``) -- mutating the event objects on ``EventCfg``, which Hydra copies into the
   composed config, so the change is in force for every environment the run builds,
3. executes their script in-place with the arguments you passed.

Everything else -- their reward, terrain, LiDAR sensor, network, PPO hyperparameters, rsl_rl -- is theirs.

    cd third_party/jeplo/training
    python /workspace/cerberus/scripts/host/jeplo_train_patched.py --run_name arm_payload_v1 \
        --num_envs 4096 --max_iterations 2000 --resume --load_run pretrained --checkpoint model_15000.pt \
        --payload-range 1.0 2.5 [--wandb_proj jeplo]
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

REPO = Path("/workspace/cerberus")
TRAINING = REPO / "third_party" / "jeplo" / "training"


def _load_arm_payload():
    path = REPO / "policy" / "locomotion" / "core" / "arm_payload.py"
    spec = importlib.util.spec_from_file_location("_arm_payload_train", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> int:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--payload-range", type=float, nargs=2, default=(1.0, 2.5),
                        help="arm payload mass range in kg (the handoff's 1.0-2.5)")
    parser.add_argument("--payload-fixed", type=float, default=None,
                        help="fixed payload instead of a range (for a controlled comparison)")
    parser.add_argument("--mount", type=float, nargs=3, default=(0.0, 0.0, 0.07))
    parser.add_argument("--base-mass", type=float, default=6.921)
    parser.add_argument("--no-extend", action="store_true",
                        help="replace the authors' base-mass range instead of adding the payload to it")
    parser.add_argument("--track-lin-weight", type=float, default=None,
                        help="session 16 item 4c: override the authors' track_lin_vel_xy_exp weight. During a "
                             "pure-yaw command the linear target is zero, so this term IS the x/y drift penalty; "
                             "doubling it (2.0 -> 4.0) is the smallest change that targets drift without inventing "
                             "a new reward term in the authors' env")
    known, passthrough = parser.parse_known_args()

    sys.path.insert(0, str(TRAINING / "scripts"))  # their train.py imports `cli_args` from its own dir
    os.chdir(TRAINING)

    import go2_parkour.tasks  # noqa: F401  registers Unitree-Go2-Locomotion
    from go2_parkour.tasks.go2_loco_env_cfg import EventCfg, RewardCfg

    arm_payload = _load_arm_payload()
    report = arm_payload.apply_jeplo_payload_events(
        SimpleNamespace(events=EventCfg),
        payload_kg=known.payload_fixed,
        mass_range_kg=None if known.payload_fixed is not None else known.payload_range,
        base_mass_kg=known.base_mass,
        mount_xyz_m=known.mount,
        extend_authors_range=not known.no_extend,
    )
    print(f"[jeplo-payload] {report}", flush=True)
    if known.track_lin_weight is not None:
        before = RewardCfg.track_lin_vel_xy_exp
        RewardCfg.track_lin_vel_xy_exp = float(known.track_lin_weight)
        print(f"[jeplo-drift] track_lin_vel_xy_exp {before} -> {RewardCfg.track_lin_vel_xy_exp}", flush=True)

    sys.argv = [str(TRAINING / "scripts" / "train.py"), *passthrough]
    runpy.run_path(str(TRAINING / "scripts" / "train.py"), run_name="__main__")
    return 0


if __name__ == "__main__":
    sys.exit(main())
