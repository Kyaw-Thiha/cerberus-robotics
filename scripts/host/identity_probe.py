#!/usr/bin/env python3
"""Print (and optionally record) the runtime robot identity of the canonical Go2 + ARX5 embodiment.

Run inside the Isaac container, on the same scene the clips use:

    /workspace/isaaclab/isaaclab.sh -p scripts/host/identity_probe.py \
        --scene grscenes:MV7J6NIKTKJZ2AABAAAAADQ8_usd --out outputs/scratch/identity.json

It builds the robot through the pipeline's own factory (``policy.locomotion.eval.scene_env``), reads the
articulation the way the policy sees it, and compares the result with the committed canonical identity
(``common/cerberus_description/test_data/go2_arx5_identity.json``).  Exit 0 only when they agree.

``--write-canonical`` records the observed identity as the canonical one (first run on a fresh asset);
that is a deliberate, reviewable act, never an automatic fallback.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--scene", default="grscenes:MV7J6NIKTKJZ2AABAAAAADQ8_usd")
    parser.add_argument("--embodiment", default="go2_arx5", choices=["go2", "go2_arx5"])
    parser.add_argument("--out", default="outputs/scratch/identity.json")
    parser.add_argument("--write-canonical", action="store_true",
                        help="record this observation as the canonical runtime identity")
    parser.add_argument("--headless", action="store_true", default=True)
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    from isaaclab.app import AppLauncher

    launcher = AppLauncher(args)
    app = launcher.app
    for _ in range(5):
        app.update()
    try:
        return _probe(args)
    except Exception:  # noqa: BLE001 - keep the traceback observable (SimulationApp.close eats it)
        import traceback

        traceback.print_exc()
        sys.stdout.flush()
        os._exit(3)


def _probe(args) -> int:
    from common.cerberus_description import identity as ident
    from common.cerberus_eval import robot_identity
    from policy.locomotion.eval import scene_env as se

    task = se.task_for_embodiment(args.embodiment)
    env, scene = se.build_loco_env(args.scene, [(0.0, 0.0, 0.0, 0.0)], task=task, num_envs=1,
                                   episode_length_s=30.0, seed=0, with_cameras=False)
    robot = env.unwrapped.scene["robot"]
    block = robot_identity.collect_identity(robot=robot, env_cfg=env.unwrapped.cfg)
    body_names = block["bodies"]["names"]
    joint_names = block["joints"]["names"]
    mount_xyz = block["mount"]["local_xyz"]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    ident.write_identity(out, block)
    print(f"[identity] wrote {out}: {len(body_names)} bodies, {len(joint_names)} joints, "
          f"mass {block.get('total_mass_kg')} kg, mount {mount_xyz}", flush=True)
    print(f"[identity] body order: {body_names}", flush=True)
    print(f"[identity] joint order: {joint_names}", flush=True)

    if args.write_canonical:
        ident.write_identity(ident.CANONICAL_RUNTIME_JSON, block)
        print(f"[identity] recorded canonical runtime identity -> {ident.CANONICAL_RUNTIME_JSON}", flush=True)
        return 0
    problems = robot_identity.require_canonical(block)
    if problems:
        print("[identity] FAIL: the robot is not the canonical Go2 + ARX5:", flush=True)
        for problem in problems:
            print(f"  - {problem}", flush=True)
        return 1
    print("[identity] PASS: robot matches the canonical Go2 + ARX5 contract", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
