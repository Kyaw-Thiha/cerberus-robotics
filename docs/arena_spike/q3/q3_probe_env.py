#!/usr/bin/env python3
"""Bisect the S1 env build on the box: print a marker before/after every native step, then exit.

Run inside the image (headless):

    /isaac-sim/python.sh docs/arena_spike/q3/q3_probe_env.py --asset patched --num-envs 1

Markers go to stdout and are flushed, so the last line before a segfault names the step that crashed. No experiment,
no results: this is a crash localiser.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))


def mark(step: str) -> None:
    print(f"PROBE {step} t={time.time():.1f}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--asset", default="patched", choices=("patched", "padboxes", "shipped"))
    ap.add_argument("--num-envs", type=int, default=1)
    ap.add_argument("--skip-env", action="store_true")
    ap.add_argument("--no-contact", action="store_true", help="drop the contact_pads sensor")
    ap.add_argument("--no-eef", action="store_true", help="drop the ee_frame transformer")
    ap.add_argument("--dump-after", type=float, default=0.0, help="dump all thread stacks after N seconds")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    if args.dump_after:
        import faulthandler

        faulthandler.dump_traceback_later(args.dump_after, repeat=True)
    mark("before_app")
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True, "disable_viewport": True})
    mark("after_app")

    usd = {
        "patched": "go2_arx5_patched.usd",
        "padboxes": "go2_arx5_padboxes.usd",
        "shipped": "go2_arx5.usd",
    }[args.asset]
    path = Path(os.environ.get("Q3_ASSET_DIR", "/workspace/cerberus/data/assets/go2_arx5")) / usd
    os.environ["CERBERUS_GO2_ARX5_USD"] = str(path)
    mark(f"asset={path} exists={path.is_file()}")

    mark("before_import_cfg")
    from policy.manipulation.go2_arx5_stack.env_cfg import Go2Arx5StackEnvCfg
    mark("after_import_cfg")
    cfg = Go2Arx5StackEnvCfg()
    if type(cfg.sim.physics).__name__ != "PhysxCfg":
        preset = cfg.sim.physics
        for attr in ("isaacsim_physx", "physx", "default"):
            concrete = getattr(preset, attr, None)
            if concrete is not None and type(concrete).__name__ == "PhysxCfg":
                cfg.sim.physics = concrete
                break
    mark(f"after_cfg physics={type(cfg.sim.physics).__name__}")
    cfg.scene.num_envs = args.num_envs
    if args.no_contact and hasattr(cfg.scene, "contact_pads"):
        del cfg.scene.contact_pads
        mark("contact_pads removed")
    if args.no_eef and hasattr(cfg.scene, "ee_frame"):
        del cfg.scene.ee_frame
        mark("ee_frame removed")
    mark(f"num_envs={cfg.scene.num_envs} dt={cfg.sim.dt} dec={cfg.decimation}")
    print(f"PROBE physics={type(cfg.sim.physics).__name__} robot_spawn={type(cfg.scene.robot.spawn).__name__}",
          flush=True)
    if args.skip_env:
        mark("done")
        os._exit(0)

    mark("before_env")
    from q3_compat import bypass_broken_joint_acc, patch_warp_proxy_args

    mark(f"warp patch {patch_warp_proxy_args()}")
    mark(f"joint_acc bypass {bypass_broken_joint_acc()}")
    # Lab's env-constructor error path calls SimulationContext.clear_instance -> PhysxManager.close, which blocks in
    # omni.kit.app.update() on this stack (measured with faulthandler, 2026-12-04). Neutralise that close so the
    # original exception surfaces instead of a hang.
    try:
        from isaaclab_physx.physics import physx_manager as _pm

        _pm.PhysxManager.close = classmethod(lambda cls: None)
        mark("physx close neutralised")
    except Exception as exc:  # noqa: BLE001
        mark(f"could not neutralise close: {exc}")
    from isaaclab.envs import ManagerBasedRLEnv

    env = ManagerBasedRLEnv(cfg=cfg)
    mark("after_env")
    print(f"PROBE scene_keys={list(env.scene.keys())}", flush=True)
    mark("before_reset")
    env.reset()
    mark("after_reset")
    import torch

    env.step(torch.zeros((args.num_envs, env.action_space.shape[-1]), device=env.device))
    mark("after_step")
    mark("done")
    os._exit(0)


if __name__ == "__main__":
    raise SystemExit(main())
