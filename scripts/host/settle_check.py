#!/usr/bin/env python3
"""Five-second settle check: build the canonical robot in the scene, step zero commands, print base z.

Used to tell a missing floor collider (z falls) from a working scene without waiting for a whole tour.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", default="grscenes:MV7J6NIKTKJZ2AABAAAAADQ8_usd")
    parser.add_argument("--start", default="-3.7,0.78,0")
    parser.add_argument("--steps", type=int, default=60)
    args = parser.parse_args(argv)
    from isaaclab.app import AppLauncher

    app = AppLauncher(argparse.Namespace(headless=True, device="cuda:0", enable_cameras=False,
                                         livestream=0, kit_args="")).app
    try:
        import torch

        from policy.locomotion.eval import scene_env as se
        from scripts.nav_eval import IsaacBackend

        parts = [float(v) for v in args.start.split(",")]
        task = se.task_for_embodiment("go2_arx5")
        env, _ = se.build_loco_env(args.scene, [(parts[0], parts[1], parts[2] if len(parts) > 2 else 0.0, 0.0)],
                                   task=task, seed=0, episode_length_s=60.0, with_cameras=False)
        hook = se.VelocityCommandHook(env)
        policy = se.load_policy(env, task=task,
                                checkpoint="policy/locomotion/checkpoints/go2_arx5_locomotion_ga_v1_candidate.pt")
        backend = IsaacBackend(env, hook, policy)
        robot = env.unwrapped.scene["robot"]
        zero = torch.zeros((1, 3), device=env.unwrapped.device)
        zs = []
        for step in range(args.steps):
            hook.apply(zero)
            env.step(policy(se.fresh_observations(env)))
            z = float(robot.data.root_pos_w[0][2])
            if step % 10 == 0:
                zs.append(round(z, 3))
        print(f"[settle] z at steps 0,10,...: {zs}; final {float(robot.data.root_pos_w[0][2]):.3f}", flush=True)
        return 0
    except Exception:  # noqa: BLE001 - SimulationApp.close() exits 0 and eats the traceback
        import traceback

        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(3)
    finally:
        app.close()


if __name__ == "__main__":
    raise SystemExit(main())
