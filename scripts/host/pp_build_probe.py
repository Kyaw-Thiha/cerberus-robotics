#!/usr/bin/env python3
"""Where does pick-and-place hang? Two builds of the same environment, one at a time, each printing its own stack.

Session 17 D: `scene_pick_place.py` blocks in `build_loco_env` at CPU 0.0 % with GPU memory held on every run, on four
different configurations (scan/no-scan, hud/no-hud, plane/mesh floor), while `smoke_policy_path.py` builds the same house
scene in ~100 s. This probe isolates the variable that mattered: **the scene**. It builds

    --mode minimal   the Play task on generated terrain (ground plane) plus a table and one graspable cube
    --mode house     the Play task in the GRScenes house, same task cfg, same object, same arguments otherwise

and both go through `faulthandler.dump_traceback_later(120, repeat=True)`, so a hang prints the Python stack of every
thread while it is stuck — which frame, in which function — instead of leaving a silent log. The caller wraps each run in
`timeout --signal=KILL 300`, so a build that never returns still yields its dump.

Usage (inside the container, once per mode):
    /workspace/isaaclab/isaaclab.sh -p scripts/host/pp_build_probe.py --mode minimal --scene grscenes:<id>
    /workspace/isaaclab/isaaclab.sh -p scripts/host/pp_build_probe.py --mode house   --scene grscenes:<id>
"""

from __future__ import annotations

import argparse
import faulthandler
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
for _p in (REPO, REPO / "scripts", REPO / "scripts" / "host"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


def say(stage: str, **extra) -> None:
    detail = " ".join(f"{k}={v}" for k, v in extra.items())
    print(f"[probe {time.strftime('%H:%M:%S')}] stage={stage} {detail}".rstrip(), flush=True)


def table_and_cube_cfg():
    """A table top and one 5 cm cube, exactly what the pick-and-place script needs, as scene configs."""
    import isaaclab.sim as _sim
    from isaaclab.assets import RigidObjectCfg
    from isaaclab.sim import RigidBodyPropertiesCfg

    sim_utils_names = ("CuboidCfg", "MassPropertiesCfg", "CollisionPropertiesCfg", "PreviewSurfaceCfg")
    try:
        from isaaclab.sim.spawners import materials as _mat
        from isaaclab.sim.spawners import shapes as _shapes
    except ImportError:  # pragma: no cover - only inside the image
        _shapes = _mat = None

    def resolve(name):
        for source in (_shapes, _mat, _sim):
            if source is not None and hasattr(source, name):
                return getattr(source, name)
        raise AttributeError(f"no {name} in this build's sim modules")

    cuboid = resolve("CuboidCfg")
    cube = RigidObjectCfg(
        prim_path="/World/envs/env_0/props/object",
        spawn=cuboid(
            rigid_props=RigidBodyPropertiesCfg(disable_gravity=False),
            mass_props=resolve("MassPropertiesCfg")(mass=0.06),
            collision_props=resolve("CollisionPropertiesCfg")(contact_offset=0.005, rest_offset=0.0),
            visual_material=resolve("PreviewSurfaceCfg")(diffuse_color=(0.9, 0.25, 0.1)),
            size=(0.05, 0.05, 0.05),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(1.0, -2.47, 0.76)),
    )
    return cube


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", required=True, choices=("minimal", "house"))
    parser.add_argument("--scene", required=True)
    parser.add_argument("--episode-seconds", type=float, default=1800.0)
    args = parser.parse_args(argv)

    # the whole point: a hang prints the stack while it is stuck, repeat=True so a later hang is caught too
    faulthandler.dump_traceback_later(120, repeat=True)

    from isaaclab.app import AppLauncher

    namespace = argparse.Namespace(headless=True, device="cuda:0", enable_cameras=False, livestream=0, kit_args="")
    say("app_launcher_start")
    app = AppLauncher(namespace).app
    say("app_launcher_ok")
    for _ in range(5):
        app.update()

    from policy.locomotion.eval import scene_env as se

    task = se.task_for_embodiment("go2_arx5")
    cube = table_and_cube_cfg()
    say("object_cfg_ok", prim=cube.prim_path)

    say("build_start", mode=args.mode, episode_s=args.episode_seconds)
    t0 = time.perf_counter()
    if args.mode == "minimal":
        env, scene = se.build_flat_env(task=task, num_envs=1, episode_length_s=args.episode_seconds, seed=0,
                                       extra_objects={"object": cube})
    else:
        env, scene = se.build_loco_env(args.scene, [(1.5071, -2.4685, 3.1416, 0.0)], task=task, num_envs=1,
                                       episode_length_s=args.episode_seconds, seed=0, with_cameras=False,
                                       extra_objects={"object": cube})
    say("build_ok", mode=args.mode, seconds=round(time.perf_counter() - t0, 1), scene_id=scene.get("scene_id"))
    faulthandler.cancel_dump_traceback_later()
    print(f"[probe] MODE {args.mode} BUILD OK", flush=True)
    app.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
