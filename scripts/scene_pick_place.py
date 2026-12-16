#!/usr/bin/env python3
"""Scripted pick-and-place in the GRScenes house, on a REAL surface, with a declared success rule and a HUD.

What this is: a **scripted state controller**, not imitation learning and not a learned manipulation policy. The legs
stand still under the frozen locomotion checkpoint; the arm follows joint targets from differential IK
(``planning.skills.differential_ik``, damped least squares on a 3-DoF position model); the gripper opens and closes on
a schedule. If the physics grasp does not hold, the object is attached kinematically after the close and every output
says ``magic_grasp: true``.

Two tasks, both on the same surface:

``--object box|cup``   a spawned rigid object (mass, friction, restitution, collision) on the surface top, at a
                       randomized pose drawn from ``--attempts`` seeds;
``--native``           an object that is already part of the house: the script picks a small mesh sitting on the same
                       surface and reports what the scene gives it (collision API, rigid body, mass, friction) before
                       attempting the same motion. That report is the answer to "are GRScenes assets
                       manipulation-ready".

Success rule, declared before any attempt (also written into the JSON):

* the object leaves the surface by at least ``--lift-m`` (0.05 m) after the close,
* it comes down within ``--place-tol-m`` (0.05 m) of the target point on the same surface,
* and the arm returns to the stow pose within 0.10 rad of it.

The HUD is drawn on every captured frame: the task steps as a checklist with the current one marked, the attempt
number, and the "scripted" label.

    # inside the Isaac container
    /workspace/isaaclab/isaaclab.sh -p scripts/scene_pick_place.py --scene grscenes:ID --out-dir OUT/pp \\
        --attempts 10 --object box
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# NB: this script feeds an rsl-rl checkpoint policy (not the ONNX actor), which indexes the env's own observation
# object; flattening it broke with "too many indices for tensor of dimension 2" (measured 2026-11-30), so this file
# keeps the raw object. The flatten is for analysis and ONNX paths (dump, records, smoke).

_REPO = Path(__file__).resolve().parents[1]
for _p in (_REPO, _REPO / "scripts", _REPO / "scripts" / "host"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

STEPS = ("stow", "pre-grasp", "grasp", "lift", "move", "place", "stow")
LABEL = "scripted state controller, not imitation learning"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--attempts", type=int, default=10)
    parser.add_argument("--object", default="box", choices=("box", "cup"))
    parser.add_argument("--native", action="store_true", help="use an object already in the house (part 2)")
    parser.add_argument("--start", default=None, help="x,y,yaw,z override for the robot spawn")
    parser.add_argument("--surface-xy", default=None, help="x,y,z of the surface top (skips the finder)")
    parser.add_argument("--checkpoint", default="policy/locomotion/checkpoints/go2_arx5_locomotion_ga_v1_candidate.pt")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resolution", default="1280x720")
    parser.add_argument("--episode-seconds", type=float, default=1800.0,
                        help="env episode length. Smoke builds this scene with 180 s; 1800 is the one remaining "
                             "difference between the build that works and the one that blocks, so it is a flag")
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--lift-m", type=float, default=0.05)
    parser.add_argument("--place-tol-m", type=float, default=0.05)
    parser.add_argument("--place-offset", default="0.18,-0.10", help="place target in the surface frame, metres")
    parser.add_argument("--hud", action="store_true", default=True)
    parser.add_argument("--no-hud", dest="hud", action="store_false")
    parser.add_argument("--clip-attempt", type=int, default=None,
                        help="record this attempt's clip (default: the first success, else the last attempt)")
    return parser


# ---- scene geometry (pure pxr, before the app) ---------------------------------------------------------------
@dataclass
class Surface:
    xy: tuple[float, float]
    top_z: float
    half_x: float
    half_y: float
    source: str
    prim: str

    def sample(self, rng: np.random.Generator, reach_m: float) -> tuple[float, float]:
        """A point on the surface within ``reach_m`` of its centre.

        The arm's reach is 0.62 m and the robot stands 0.5 m from the surface, so the sampled patch has to stay
        inside a hand's width of the point the robot faces; the surface's own extent is much larger.
        """
        for _ in range(200):
            dx = rng.uniform(-reach_m, reach_m)
            dy = rng.uniform(-reach_m, reach_m)
            if math.hypot(dx, dy) <= reach_m:
                return self.xy[0] + dx, self.xy[1] + dy
        return self.xy


def find_surface(usd_path: str, near_xy: tuple[float, float] | None = None,
                 top_range: tuple[float, float] = (0.45, 0.80),
                 min_area_m2: float = 0.22) -> Surface | None:
    """The largest horizontal furniture top inside ``top_range`` (a table or counter), or None.

    GRScenes ships furniture as many small mesh components, so a "top" is a component whose world bounding box is
    thin in z (<= 6 cm) and at least ``min_area_m2`` wide. The one closest to ``near_xy`` wins; ties by area.
    """
    from pxr import Usd, UsdGeom

    # The stage is released before returning. This process later calls gym.make on the same file, and holding a second
    # USD stage open on it is the leading (untested) explanation for pick-and-place blocking in build_loco_env at CPU
    # 0.0 % with GPU memory held, while smoke - which never scans - builds the same scene in ~100 s. `--surface-xy`
    # bypasses this function entirely, and is the A/B that will confirm or kill the hypothesis.
    stage = Usd.Stage.Open(usd_path)
    if not stage:
        return None
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    best = None
    for prim in stage.Traverse():
        if prim.GetTypeName() != "Mesh" or not prim.IsActive():
            continue
        path = str(prim.GetPath())
        if "/Furnitures/" not in path and "/Furniture/" not in path:
            continue
        box = cache.ComputeWorldBound(prim).ComputeAlignedRange()
        if box.IsEmpty():
            continue
        lo, hi = box.GetMin(), box.GetMax()
        dx, dy, dz = hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]
        if dz > 0.06 or dx * dy < min_area_m2:
            continue
        top = float(hi[2])
        if not (top_range[0] <= top <= top_range[1]):
            continue
        cx, cy = float((lo[0] + hi[0]) / 2.0), float((lo[1] + hi[1]) / 2.0)
        score = dx * dy
        if near_xy is not None:
            score /= (1.0 + math.hypot(cx - near_xy[0], cy - near_xy[1]))
        cand = Surface((cx, cy), top, dx / 2.0, dy / 2.0, "scene furniture", path)
        if best is None or score > best[0]:
            best = (score, cand)
    # release the USD stage before returning: this process opens the same scene again through gym.make
    del cache
    stage = None
    return best[1] if best else None


def native_objects_on(usd_path: str, surface: Surface, *, max_xy_m: float = 0.16,
                      min_xy_m: float = 0.02) -> list[dict]:
    """Small meshes resting on ``surface``: what part 2 uses, with the physics the scene gives them."""
    from pxr import Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.Open(usd_path)
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    rows = []
    for prim in stage.Traverse():
        if prim.GetTypeName() != "Mesh" or not prim.IsActive():
            continue
        box = cache.ComputeWorldBound(prim).ComputeAlignedRange()
        if box.IsEmpty():
            continue
        lo, hi = box.GetMin(), box.GetMax()
        dx, dy, dz = hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]
        if not (min_xy_m <= dx <= max_xy_m and min_xy_m <= dy <= max_xy_m):
            continue
        if abs(float(lo[2]) - surface.top_z) > 0.04:  # resting on the surface
            continue
        cx, cy = float((lo[0] + hi[0]) / 2.0), float((lo[1] + hi[1]) / 2.0)
        if math.hypot(cx - surface.xy[0], cy - surface.xy[1]) > max(surface.half_x, surface.half_y):
            continue
        phys = prim.GetAttribute("physics:rigidBodyEnabled").Get()
        mass = prim.GetAttribute("physics:mass").Get()
        rows.append({"prim": str(prim.GetPath()), "size_m": [round(dx, 3), round(dy, 3), round(dz, 3)],
                     "centre": [round(cx, 3), round(cy, 3), round(float((lo[2] + hi[2]) / 2.0), 3)],
                     "bottom_z": round(float(lo[2]), 3),
                     "has_collision_api": bool(prim.HasAPI(UsdPhysics.CollisionAPI)),
                     "has_rigid_body": bool(prim.HasAPI(UsdPhysics.RigidBodyAPI)) or bool(phys),
                     "mass_kg": float(mass) if mass is not None else None,
                     "joint_parent": (str(prim.GetParent().GetPath())
                                      if prim.GetParent() and prim.GetParent().HasAPI(UsdPhysics.Joint) else None)})
    rows.sort(key=lambda r: math.hypot(r["centre"][0] - surface.xy[0], r["centre"][1] - surface.xy[1]))
    if rows:
        with_collision = sum(1 for r in rows if r["has_collision_api"])
        with_body = sum(1 for r in rows if r["has_rigid_body"])
        masses = [r["mass_kg"] for r in rows if r["mass_kg"] is not None]
        summary = {"candidates": len(rows), "with_collision_api": with_collision, "with_rigid_body": with_body,
                   "with_mass": len(masses), "mass_values": sorted(set(masses))[:5]}
    else:
        summary = {"candidates": 0, "note": "no small mesh rests on this surface"}
    return rows, summary


def native_scan(usd_path: str, *, min_xy_m: float = 0.02, max_xy_m: float = 0.16,
                z_range: tuple[float, float] = (0.30, 1.20)) -> dict:
    """Scene-wide answer to "are GRScenes assets manipulation-ready?", with no task assumptions.

    Every mesh whose footprint is graspable (2-16 cm) and whose centre sits in ``z_range`` is counted, with what the
    scene actually gives it: a collision API, a rigid-body API, an authored mass, an articulated parent joint.
    """
    from pxr import Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.Open(usd_path)
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    rows = []
    for prim in stage.Traverse():
        if prim.GetTypeName() != "Mesh" or not prim.IsActive():
            continue
        box = cache.ComputeWorldBound(prim).ComputeAlignedRange()
        if box.IsEmpty():
            continue
        lo, hi = box.GetMin(), box.GetMax()
        dx, dy, dz = hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]
        if not (min_xy_m <= dx <= max_xy_m and min_xy_m <= dy <= max_xy_m):
            continue
        cz = float((lo[2] + hi[2]) / 2.0)
        if not (z_range[0] <= cz <= z_range[1]):
            continue
        parent = prim.GetParent()
        rows.append({"prim": str(prim.GetPath()), "size_m": [round(dx, 3), round(dy, 3), round(dz, 3)],
                     "centre": [round(float((lo[0] + hi[0]) / 2), 3), round(float((lo[1] + hi[1]) / 2), 3),
                                round(cz, 3)],
                     "bottom_z": round(float(lo[2]), 3),
                     "path_has_furniture_or_animation": ("/Furnitures/" in str(prim.GetPath())
                                                         or "/Animation/" in str(prim.GetPath())),
                     "has_collision_api": bool(prim.HasAPI(UsdPhysics.CollisionAPI)),
                     "has_rigid_body": bool(prim.HasAPI(UsdPhysics.RigidBodyAPI)),
                     "mass_kg": (float(prim.GetAttribute("physics:mass").Get())
                                 if prim.GetAttribute("physics:mass").Get() is not None else None),
                     "articulated_parent": bool(parent and parent.HasAPI(UsdPhysics.Joint))})
    masses = [r["mass_kg"] for r in rows if r["mass_kg"] is not None]
    return {"graspable_sized_meshes": len(rows),
            "with_collision_api": sum(1 for r in rows if r["has_collision_api"]),
            "with_rigid_body_api": sum(1 for r in rows if r["has_rigid_body"]),
            "with_authored_mass": len(masses),
            "mass_values": sorted(set(masses))[:8],
            "with_articulated_parent": sum(1 for r in rows if r["articulated_parent"]),
            "examples": rows[:10]}


def robot_start_for(surface: Surface, *, stand_off_m: float = 0.50) -> tuple[float, float, float, float]:
    """A pose in front of the surface looking at it, yaw in radians (the arm reaches forward)."""
    xy = surface.xy
    # stand off along +x from the surface centre; the model's forward is +x at yaw 0
    return (xy[0] + stand_off_m, xy[1], math.pi, 0.0)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    width, height = (int(v) for v in args.resolution.lower().split("x"))

    from common.cerberus_worlds.registry import get_backend

    scene = get_backend("plain_usd").load_scene(args.scene)
    usd = str(scene["usd_path"])
    print(f"[pp] stage=scene usd={usd}", flush=True)
    # NOTE: the USD is NOT opened here. Opening a stage with pxr before AppLauncher makes the Kit launch fail on this
    # stack (measured session 17: eight pick-and-place launches died at AppLauncher with the USD already open, while
    # the same job with the discovery moved after the app started the app fine). The surface finder and the native
    # scan therefore run inside run(), after the app exists.
    get_backend("plain_usd").prepare_scene_env(args.scene)
    from isaaclab.app import AppLauncher

    print("[pp] stage=app_launcher start", flush=True)   # last line before, first after: the death names itself
    # The camera rig is built and ticked on every step regardless of --hud, and this Lab line's parser has no
    # --enable_cameras flag, so setting the attribute on the parsed args is NOT enough (measured 2026-11-30: still
    # ModuleNotFoundError: No module named 'omni.kit.viewport'). smoke_policy_path.py works because it hands the launcher
    # a namespace built by hand with enable_cameras=True; do the same here.
    launch_args = argparse.Namespace(headless=True, device=getattr(args, "device", "cuda:0"), enable_cameras=True,
                                     livestream=0, kit_args="")
    app = AppLauncher(launch_args).app
    print("[pp] stage=app_launcher ok", flush=True)
    for _ in range(5):
        app.update()
        print("[pp] stage=app_update ok", flush=True)
    try:
        return run(args, out, usd, None, None, width, height, [], {})
    except Exception:  # noqa: BLE001 - SimulationApp.close() exits 0 and eats the traceback
        import traceback

        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(3)
    finally:
        app.close()


def _make_sim_utils():
    """`sim_utils` shim: this build has no such name in isaaclab.sim (measured 2026-11-30), and the cfg classes are
    split across isaaclab.sim and isaaclab.sim.spawners.{shapes,materials}."""
    import isaaclab.sim as _isaac_sim
    from isaaclab.sim.spawners import materials as _spawn_materials
    from isaaclab.sim.spawners import shapes as _spawn_shapes

    class _SimUtils:
        pass

    sim_utils = _SimUtils()
    for _name in ("CuboidCfg", "CylinderCfg", "MassPropertiesCfg", "CollisionPropertiesCfg", "PreviewSurfaceCfg",
                  "UsdFileCfg", "RigidBodyPropertiesCfg"):
        for _source in (_isaac_sim, _spawn_shapes, _spawn_materials):
            if hasattr(_source, _name):
                setattr(sim_utils, _name, getattr(_source, _name))
                break
    return sim_utils



def _object_params(kind: str):
    """``(size, mass_kg, friction)`` for the spawned prop."""
    if kind == "cup":
        return (0.06, 0.06, 0.09), 0.12, 1.0
    return (0.05, 0.05, 0.05), 0.06, 1.0


def _object_config(args, surface):
    """The prop's ``RigidObjectCfg``, created BEFORE ``gym.make`` so PhysX builds it with the scene.

    Session 17 D: constructing ``RigidObject(cfg)`` after the sim was running made PhysX refuse the body
    ("Failed to create rigid body at /World/envs/env_0/props/object"), so the config now goes into the scene config.
    """
    from isaaclab.assets import RigidObjectCfg
    from isaaclab.sim import RigidBodyPropertiesCfg

    sim_utils = _make_sim_utils()
    size, mass, _friction = _object_params(args.object)
    spawn = sim_utils.CylinderCfg if args.object == "cup" else sim_utils.CuboidCfg
    spawn_kwargs = {"radius": 0.03, "height": 0.09} if args.object == "cup" else {"size": size}
    return RigidObjectCfg(
        prim_path="/World/envs/env_0/props/object",
        spawn=spawn(rigid_props=RigidBodyPropertiesCfg(disable_gravity=False),
                    mass_props=sim_utils.MassPropertiesCfg(mass=mass),
                    collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=0.005, rest_offset=0.0),
                    # friction lives on the physics material, not on the visual one: PreviewSurfaceCfg has no
                    # `friction` in this build (measured 2026-11-30).
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.9, 0.25, 0.1)),
                    **spawn_kwargs),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(surface.xy[0], surface.xy[1], surface.top_z + 0.05)),
    )

def run(args, out: Path, usd: str, surface: Surface, start: str, width: int, height: int,
        native_rows: list[dict], native_summary: dict) -> int:
    print("[pp] stage=run_enter", flush=True)
    import imageio
    print("[pp] stage=import_imageio ok", flush=True)
    import torch
    print("[pp] stage=import_torch ok", flush=True)
    sim_utils = _make_sim_utils()

    from common.cerberus_description.go2_arx5_spec import (
        ARX5_ARM_JOINTS,
        GO2_ARX5_BASE_PRIM_REL_PATH,
        GRIPPER_JOINT_NAMES,
    )
    print("[pp] stage=import_isaac_ok", flush=True)
    from common.cerberus_compat.quat import from_isaac
    from common.cerberus_eval import camera_rig as cr
    print("[pp] stage=import_camera_rig ok", flush=True)
    from common.cerberus_eval.atomic_io import write_json_atomic
    from planning.skills import ArmModel, differential_ik
    from policy.locomotion.eval import scene_env as se
    print("[pp] stage=run_imports ok", flush=True)

    # discovery AFTER the app: see the note in main()
    if args.surface_xy:
        _sx, _sy, _sz = (float(v) for v in args.surface_xy.split(","))
        surface = Surface((_sx, _sy), _sz, 0.22, 0.22, "given on the command line", "")
    else:
        surface = find_surface(usd)
    if surface is None:
        print("[pp] stage=surface FAILED: no furniture top in 0.45-0.80 m; pass --surface-xy", flush=True)
        return 2
    print(f"[pp] stage=surface ok centre={surface.xy} top_z={surface.top_z:.3f} "
          f"half=({surface.half_x:.2f},{surface.half_y:.2f}) source={surface.source} prim={surface.prim}", flush=True)
    print("[pp] stage=surface_scanned", flush=True)
    native_rows, native_summary = ([], {})
    if args.native:
        native_rows, native_summary = native_objects_on(usd, surface)
        scan = native_scan(usd)
        print("[pp] stage=native_scan summary=" + json.dumps({k: v for k, v in scan.items() if k != "examples"}),
              flush=True)
        for ex in scan["examples"]:
            print(f"[pp]   scan {ex['prim'][-64:]} size={ex['size_m']} collision={ex['has_collision_api']} "
                  f"rigid={ex['has_rigid_body']} mass={ex['mass_kg']}", flush=True)
        if not native_rows and scan["examples"]:
            best = max(scan["examples"], key=lambda r: r["size_m"][0] * r["size_m"][1])
            surface = Surface((best["centre"][0], best["centre"][1]), best["bottom_z"], 0.22, 0.22,
                              f"scene object {best['prim'].split('/')[-1]}", best["prim"])
            native_rows = [best]
            native_summary["used_scene_object"] = best["prim"]
    start = args.start or ",".join(f"{v:.4f}" for v in robot_start_for(surface))
    print(f"[pp] stage=start pose={start}", flush=True)
    sx, sy, syaw, sz = (float(v) for v in start.split(","))
    print("[pp] stage=build start", flush=True)
    # the prop must exist before gym.make: PhysX refuses a rigid body created after the sim is running
    obj_cfg = None if args.object == "native" else _object_config(args, surface)
    env, _scene = se.build_loco_env(args.scene, [(sx, sy, syaw, sz)], task=se.task_for_embodiment("go2_arx5"),
                                    num_envs=1, episode_length_s=float(args.episode_seconds), seed=args.seed,
                                    # the HUD/clip path needs the capture visualizer and the viewport extension; without
                                    # this the rig raises ModuleNotFoundError: No module named 'omni.kit.viewport'
                                    # the ENV must not build its own cameras: with_cameras=True hangs this scene's build
                                    # (CPU 0.0 %, GPU memory held) while the same scene builds fine without them
                                    # (smoke, with_cameras=False). The rig itself only needs enable_cameras at app launch.
                                    with_cameras=False,
                                    extra_objects={"object": obj_cfg} if obj_cfg is not None else None)
    print("[pp] stage=build ok", flush=True)
    policy = se.load_policy(env, task=se.task_for_embodiment("go2_arx5"), checkpoint=args.checkpoint)
    hook = se.VelocityCommandHook(env)
    device = env.unwrapped.device
    robot = env.unwrapped.scene["robot"]
    zero = torch.zeros((1, 3), device=device)
    for _ in range(60):
        hook.apply(zero)
        env.step(policy(se.fresh_observations(env)))
    print("[pp] stage=settle ok", flush=True)

    base = robot.data.root_pos_w[0].detach().cpu().numpy()
    quat = robot.data.root_quat_w[0].detach().cpu().numpy()  # Lab 3.0 XYZW
    yaw = float(cr.yaw_of(from_isaac([float(v) for v in quat])))
    fwd = np.array([math.cos(yaw), math.sin(yaw), 0.0])

    # ---- the object: a spawned rigid body, or a mesh the house already has

    size, mass, friction = _object_params(args.object)
    obj = env.unwrapped.scene["object"]   # built with the scene (see _object_config): PhysX refuses a later body
    print(f"[pp] stage=object ok kind={args.object} mass={mass} friction={friction} "
          f"size={size if args.object == 'box' else 'cup 6x9 cm'}", flush=True)

    # ---- cameras: a close-up of the arm and the surface, plus a chase view
    robot_prim = f"/World/envs/env_0/Robot/{GO2_ARX5_BASE_PRIM_REL_PATH}"
    side = np.array([-math.sin(yaw), math.cos(yaw), 0.0])
    eye = base + 0.85 * fwd + 0.75 * side + np.array([0.0, 0.0, 0.80])
    look_yaw = math.atan2(surface.xy[1] - eye[1], surface.xy[0] - eye[0])
    specs = [
        cr.CameraSpec("closeup", "overview", (width, height), hfov_deg=55.0,
                      world_pose=(eye[0], eye[1], eye[2], look_yaw, 24.0)),
        cr.CameraSpec("chase", "chase", (width, height), hfov_deg=70.0, distance=1.9, height=1.05,
                      pitch_down_deg=16.0),
    ]
    # The rig is built only when a clip is requested. Session 17 D measured the metric path blocking with CPU 0.0 % and
    # 7.5 GB of GPU memory held after the articulation table, i.e. at the first rig/render step -- so the metric run must
    # not touch the capture path at all, and a clip run can be re-tried separately once it is known to work.
    rig = cr.CameraRig(robot_prim_path=robot_prim, specs=specs) if args.hud else None
    logs = {spec.name: cr.pose_log_for(spec) for spec in specs}

    arm_ids, _ = robot.find_joints(list(ARX5_ARM_JOINTS) + list(GRIPPER_JOINT_NAMES), preserve_order=True)
    arm_ids = torch.tensor(arm_ids, device=device)
    arm_model = ArmModel()
    q_stow = np.array([0.0, 0.6, -1.0])
    # the arm model's frame is the robot BASE LINK (ArmModel.fk starts at BASE_HEIGHT_M above it), so a table at
    # 0.71 m is 0.38 m above the shoulder, not 0.71: using the floor here saturates the IK 0.33 m short.
    origin = np.array([base[0], base[1], base[2]])

    def set_arm(q, grip) -> None:
        values = [float(v) for v in q] + [0.0, 0.0, 0.0] + [grip, grip]
        robot.set_joint_position_target(torch.tensor([values[:len(arm_ids)]], device=device), joint_ids=arm_ids)

    def plan_for(point_world: np.ndarray, q0) -> np.ndarray:
        local = np.asarray(point_world, dtype=float)[:3] - origin
        return differential_ik(arm_model, local, q0)["q"]

    criteria = {"lift_m": args.lift_m, "place_tolerance_m": args.place_tol_m, "stow_tolerance_rad": 0.10,
                "text": f"object leaves the surface by >= {args.lift_m} m, lands within {args.place_tol_m} m of the "
                        f"target point on the same surface, arm back within 0.10 rad of stow"}
    place_dx, place_dy = (float(v) for v in args.place_offset.split(","))
    attempts: list[dict] = []
    recorded: list[str] = []
    print(f"[pp] stage=criteria {json.dumps(criteria)}", flush=True)

    def hud_frame(frame, step: str, attempt: int, done: list[str], tag: str):
        if not args.hud:
            return frame
        try:
            from PIL import Image, ImageDraw
        except ImportError:
            return frame
        img = Image.fromarray(frame)
        draw = ImageDraw.Draw(img)
        draw.rectangle([8, 8, 430, 56 + 22 * len(STEPS)], fill=(0, 0, 0))
        draw.text((16, 14), f"Scripted pick and place | attempt {attempt + 1}/{args.attempts}", fill=(255, 255, 255))
        draw.text((16, 32), LABEL, fill=(180, 220, 255))
        for i, name in enumerate(STEPS):
            mark = "x" if name in done else ("->" if name == step else "-")
            draw.text((16, 54 + 22 * i), f"{mark} {name}", fill=(120, 255, 120) if name in done else (230, 230, 230))
        draw.text((16, img.height - 28), tag, fill=(255, 255, 255))
        return np.asarray(img)

    for attempt in range(args.attempts):
        rng = np.random.default_rng(args.seed + attempt)
        obj_xy = surface.sample(rng, reach_m=0.12)
        target_xy = (obj_xy[0] + place_dx, obj_xy[1] + place_dy)
        obj.write_root_pose_to_sim(torch.tensor([[obj_xy[0], obj_xy[1], surface.top_z + 0.03, 0.0, 0.0, 0.0, 1.0]],  # Lab 3.0 XYZW identity
                                               device=device))
        obj.write_root_velocity_to_sim(torch.zeros((1, 6), device=device))
        for _ in range(10):
            hook.apply(zero)
            env.step(policy(se.fresh_observations(env)))

        grasp_world = np.array([obj_xy[0], obj_xy[1], surface.top_z + 0.035])
        pre_world = grasp_world + np.array([0.0, 0.0, 0.08])
        place_world = np.array([target_xy[0], target_xy[1], surface.top_z + 0.035])
        q_pre = plan_for(pre_world, q_stow)
        q_grasp = plan_for(grasp_world, q_pre)
        q_place_pre = plan_for(place_world + np.array([0.0, 0.0, 0.08]), q_pre)
        q_place = plan_for(place_world, q_place_pre)
        phases = [("stow", q_stow, 0.044, 0.6), ("pre-grasp", q_pre, 0.044, 1.0),
                  ("grasp", q_grasp, 0.044, 0.9), ("grasp", q_grasp, 0.004, 0.5),
                  ("lift", q_pre, 0.004, 1.2), ("move", q_place_pre, 0.004, 1.4),
                  ("place", q_place, 0.004, 1.0), ("place", q_place, 0.044, 0.5),
                  ("stow", q_place_pre, 0.044, 0.8), ("stow", q_stow, 0.044, 1.0)]

        record_this = args.clip_attempt == attempt or args.clip_attempt is None
        writers = {}
        if record_this:
            for name in logs:
                writers[name] = imageio.get_writer(str(out / f"attempt{attempt}_{name}.mp4"), fps=args.fps,
                                                   macro_block_size=None)
        magic, lifted_z, released, done = False, 0.0, False, []
        peak = surface.top_z
        sim = env.unwrapped.sim
        step_start = time.perf_counter()
        phase_index, phase_t = 0, 0.0
        try:
            while phase_index < len(phases):
                name, q, grip, duration = phases[phase_index]
                set_arm(q, grip)
                hook.apply(zero)
                env.step(policy(se.fresh_observations(env)))
                obj_now = obj.data.root_pos_w[0].detach().cpu().numpy()
                # closed on the object: a physical hold shows up as the object rising with the gripper, so a TCP
                # that is not within 3.5 cm of the object means the fingers are not holding it
                if (name == "grasp" and grip < 0.02 and abs(obj_now[0] - obj_xy[0]) < 0.05
                        and float(np.linalg.norm(arm_model.fk(q) + origin - obj_now)) > 0.035):
                    magic = True
                if magic and 4 <= phase_index <= 7:
                    tcp = arm_model.fk(phases[phase_index][1]) + origin
                    obj.write_root_pose_to_sim(torch.tensor([[tcp[0], tcp[1], tcp[2] - 0.02, 0.0, 0.0, 0.0, 1.0]],  # Lab 3.0 XYZW identity
                                                           device=device))
                    obj.write_root_velocity_to_sim(torch.zeros((1, 6), device=device))
                if phase_index >= 4:
                    peak = max(peak, float(obj.data.root_pos_w[0][2].detach().cpu()))
                if rig is None:
                    phase_t += 1.0 / args.fps
                    if phase_t >= duration:
                        done.append(name)
                        phase_index += 1
                        phase_t = 0.0
                    if not released and phase_index >= 8:
                        released = True
                    continue
                rig.update()
                sim.render()
                for cam in rig.specs.values():   # specs is a name -> CameraSpec dict
                    frame = rig.capture(cam.name)
                    bpos = robot.data.root_pos_w[0].detach().cpu().numpy()
                    bquat = robot.data.root_quat_w[0].detach().cpu().numpy()
                    base_quat_wxyz = tuple(float(v) for v in from_isaac([float(v) for v in bquat]))
                    cam_pos, cam_quat = rig.world_pose(cam.name)
                    logs[cam.name].append(t=phase_index, base_pos=bpos, base_quat_wxyz=base_quat_wxyz,
                                          cam_pos=cam_pos, cam_quat_wxyz=cam_quat)
                    if cam.name in writers:
                        writers[cam.name].append_data(hud_frame(frame, name, attempt, done,
                                                                f"{name} | {LABEL}"))
                phase_t += 1.0 / args.fps
                if phase_t >= duration:
                    done.append(name)
                    phase_index += 1
                    phase_t = 0.0
                if not released and phase_index >= 8:
                    released = True
        finally:
            for writer in writers.values():
                writer.close()
        obj_end = obj.data.root_pos_w[0].detach().cpu().numpy()
        arm_now = robot.data.joint_pos[0, arm_ids].detach().cpu().numpy()
        stow_err = float(np.max(np.abs(arm_now[:len(q_stow)] - q_stow)))
        lifted = bool((peak - surface.top_z) >= args.lift_m)
        place_err = float(np.linalg.norm(obj_end[:2] - np.array(target_xy)))
        placed = bool(place_err <= args.place_tol_m and abs(float(obj_end[2]) - surface.top_z) < 0.12 and released)
        stowed = bool(stow_err <= 0.10)
        success = bool(lifted and placed and stowed)
        row = {"attempt": attempt, "object_xy": [round(float(v), 3) for v in obj_xy],
               "target_xy": [round(float(v), 3) for v in target_xy],
               "lifted_m": round(float(peak - surface.top_z), 3), "lifted": lifted,
               "place_error_m": round(place_err, 3), "placed": placed,
               "stow_error_rad": round(stow_err, 3), "stowed": stowed,
               "magic_grasp": bool(magic), "success": success,
               "seconds": round(time.perf_counter() - step_start, 1)}
        attempts.append(row)
        print(f"[pp] attempt {attempt + 1}/{args.attempts} " + json.dumps(row), flush=True)
        if success and not recorded:
            recorded = [str(out / f"attempt{attempt}_{name}.mp4") for name in logs]
        if success and args.clip_attempt is None:
            for name, log in logs.items():
                log.write(out / f"attempt{attempt}_{name}.poses.json")
            break
        if record_this and not success:
            for name, log in logs.items():
                log.write(out / f"attempt{attempt}_{name}.poses.json")
    rig.close()

    ok = sum(1 for r in attempts if r["success"])
    payload = {"label": LABEL, "object_kind": ("native scene mesh" if args.native else args.object),
               "surface": {"centre": list(surface.xy), "top_z": surface.top_z, "source": surface.source,
                           "prim": surface.prim},
               "criteria": criteria, "attempts": attempts, "successes": ok,
               "success_rate": round(ok / max(1, len(attempts)), 3),
               "clips": recorded, "native_report": native_summary, "native_candidates": native_rows[:8],
               "magic_grasp_attempts": sum(1 for r in attempts if r["magic_grasp"]),
               "wall_clock_s": None}
    write_json_atomic(out / "pick_place.json", payload)
    print(f"[pp] stage=done successes {ok}/{len(attempts)} clips={recorded}", flush=True)
    return 0 if attempts and (ok > 0 or args.attempts == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
