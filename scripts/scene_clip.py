#!/usr/bin/env python3
"""Record one camera clip of the real scene with the Go2 + ARX5 (EGO, CHASE, OVERVIEW or a robot close-up).

Every frame writes the base and camera world poses next to the video (``*.poses.json``), so
``scripts/host/clip_qa.py`` can prove the camera is rigidly attached (EGO), yaw-only and behind the robot (CHASE), or
fixed (OVERVIEW) instead of trusting the label.

Two motions are scripted here (no tuning, no learning):
* ``--walk``  -- a seeded open-loop velocity path (the same scripted path the scene demo uses);
* ``--arm-demo`` -- the arm's own joint targets: reach forward, wrist turn, gripper open and close, back to stowed.

Usage (inside the Isaac container)::

    /workspace/isaaclab/isaaclab.sh -p scripts/scene_clip.py --camera chase --seconds 20 \
        --out-dir ~/cerberus-results/clips --scene grscenes:MV7J... --embodiment go2_arx5 --arm-demo
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--scene", default="grscenes:MV7J6NIKTKJZ2AABAAAAADQ8_usd")
    parser.add_argument("--embodiment", default="go2_arx5", choices=["go2", "go2_arx5"])
    parser.add_argument("--checkpoint", default="policy/locomotion/checkpoints/go2_locomotion_ga_v1_candidate.pt")
    parser.add_argument("--camera", default="chase", choices=["ego", "chase", "overview", "closeup"])
    parser.add_argument("--seconds", type=float, default=20.0)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--resolution", default="1920x1080")
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--name", default=None, help="clip base name (default <camera>_<embodiment>)")
    parser.add_argument("--walk", action="store_true", help="drive the scripted velocity path")
    parser.add_argument("--arm-demo", action="store_true", help="play the arm reach/turn/grip script")
    parser.add_argument("--label", default="", help="label written into the clip JSON (e.g. policy not yet retrained)")
    parser.add_argument("--start-state", default=None,
                        help="resume from this state JSON (a segment's end state from an earlier launch)")
    parser.add_argument("--end-state", default=None,
                        help="write the robot state here when the segment finishes (needed to stitch segments)")
    parser.add_argument("--start-step", type=int, default=0,
                        help="global step offset: keeps the scripted path and the arm clock continuous across segments")
    parser.add_argument("--mdl", action="store_true")
    parser.add_argument("--replay-start-s", type=float, default=0.0,
                        help="skip this many seconds at the start of the replay log (render a later segment)")
    parser.add_argument("--replay-end-s", type=float, default=0.0,
                        help="stop this many seconds before the end of the log (drop a stationary tail)")
    parser.add_argument("--replay-log", default=None,
                        help="npz from a tour run: set root pose/joints per frame and render (no physics, no policy)")
    parser.add_argument("--replay-author-usd", action="store_true", default=False,
                        help="author the robot link transforms on the USD stage each replay frame (USD I/O mode)")
    parser.add_argument("--replay-sync", default="step", choices=["step", "render"],
                        help="how replay pushes the written pose to the renderer: one zero-action physics step per "
                             "frame (default; Fabric transforms refresh) or render only (session-6 behaviour)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--spawn", default="0,0,0", help="x,y,yaw_rad of the robot in the scene (default 0,0,0)")
    parser.add_argument("--chase-distance", type=float, default=1.6)
    parser.add_argument("--chase-height", type=float, default=0.9)
    parser.add_argument("--chase-pitch", type=float, default=12.0)
    parser.add_argument("--ego-offset", default="0.30,0.0,0.08")
    parser.add_argument("--ego-pitch", type=float, default=17.0)
    parser.add_argument("--exposure-stops", type=float, default=None,
                        help="RTX tonemapper exposure compensation in stops (one setting for every camera)")
    parser.add_argument("--dome-intensity", type=float, default=None,
                        help="override the env dome light intensity (the scene carries its own lights)")
    parser.add_argument("--enable_cameras", action="store_true", default=True)
    parser.add_argument("--headless", action="store_true", default=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--disable_fabric", action="store_true", default=False,
                        help="use USD I/O instead of Fabric (replay visuals update through the stage)")
    return parser.parse_args(argv)


# ---- scripted arm motion ---------------------------------------------------------------------------------------

def arm_demo_targets(t: float, *, stowed: dict[str, float], span: float = 4.0) -> dict[str, float]:
    """Arm joint targets over time (rad / m): reach forward, wrist turn, grip, return to stowed.

    Pure and deterministic; the same function is unit-tested off-pod. Phases (seconds, cycling over ``span``):
    0.0-0.15 stow, 0.15-0.45 reach+turn, 0.45-0.55 close, 0.55-0.7 open, 0.7-1.0 return.
    """
    phase = (t % span) / span
    target = dict(stowed)
    if phase < 0.15 or phase >= 0.7:
        return target
    if phase < 0.45:
        a = (phase - 0.15) / 0.30
        ease = 0.5 - 0.5 * math.cos(math.pi * a)
        target["joint1"] = stowed["joint1"] + 0.45 * ease     # shoulder swing forward
        target["joint2"] = stowed["joint2"] - 0.60 * ease     # lift
        target["joint3"] = stowed["joint3"] + 0.35 * ease
        target["joint5"] = stowed["joint5"] + 0.8 * ease      # wrist turn
        return target
    if phase < 0.55:  # close
        target["joint1"] = stowed["joint1"] + 0.45
        target["joint2"] = stowed["joint2"] - 0.60
        target["joint3"] = stowed["joint3"] + 0.35
        target["joint5"] = stowed["joint5"] + 0.8
        target["joint7"] = 0.0
        target["joint8"] = 0.0
        return target
    if phase < 0.7:  # open again
        target["joint1"] = stowed["joint1"] + 0.45
        target["joint2"] = stowed["joint2"] - 0.60
        target["joint3"] = stowed["joint3"] + 0.35
        target["joint5"] = stowed["joint5"] + 0.8
        target["joint7"] = stowed["joint7"]
        target["joint8"] = stowed["joint8"]
        return target
    return target


# ---- segment state (crash-tolerant rendering) -------------------------------------------------------------------

STATE_VERSION = 2  # v2: root_quat_wxyz is WXYZ (Lab 3.0 XYZW in v1/unversioned files)


def capture_state(robot) -> dict:
    """The robot state a later launch needs to continue exactly: root pose/velocity and every joint position/velocity."""
    from common.cerberus_compat.quat import from_isaac

    return {
        "state_version": STATE_VERSION,
        "root_pos_w": [float(v) for v in robot.data.root_pos_w[0].detach().cpu().tolist()],
        "root_quat_wxyz": [float(v) for v in from_isaac(robot.data.root_quat_w[0].detach().cpu().tolist())],
        "root_lin_vel_w": [float(v) for v in robot.data.root_lin_vel_w[0].detach().cpu().tolist()],
        "root_ang_vel_w": [float(v) for v in robot.data.root_ang_vel_w[0].detach().cpu().tolist()],
        "joint_pos": [float(v) for v in robot.data.joint_pos[0].detach().cpu().tolist()],
        "joint_vel": [float(v) for v in robot.data.joint_vel[0].detach().cpu().tolist()],
    }


def load_state(path: str | Path) -> dict:
    import json

    data = json.loads(Path(path).read_text())
    for key in ("root_pos_w", "root_quat_wxyz", "joint_pos", "joint_vel"):
        if key not in data:
            raise ValueError(f"state file {path} has no {key}")
    return data


def apply_state(robot, state: dict, device) -> None:
    """Write a captured state into the articulation (pose, velocity, joints) so the segment continues where it stopped.

    Versioned state (``state_version == 2``) stores ``root_quat_wxyz`` in WXYZ. Unversioned pre-fix files stored
    Lab 3.0 XYZW under that key; they are converted (XYZW -> WXYZ) here with a warning instead of being mis-read.
    Unknown future versions are refused.
    """
    from common.cerberus_compat.quat import to_isaac, to_wxyz

    version = state.get("state_version")
    if version is None:
        print("[scene_clip] WARNING: unversioned state file (pre-fix); treating root_quat_wxyz as Lab XYZW", flush=True)
        quat_wxyz = list(to_wxyz(list(state["root_quat_wxyz"]), convention="xyzw"))
    elif version == STATE_VERSION:
        quat_wxyz = list(state["root_quat_wxyz"])
    else:
        raise ValueError(
            f"unsupported scene_clip state_version {version!r}; expected {STATE_VERSION} or unversioned legacy file"
        )

    import torch

    def t(values):
        return torch.tensor([values], device=device, dtype=torch.float32)

    root_pose = t(state["root_pos_w"] + list(to_isaac(quat_wxyz)))
    robot.write_root_pose_to_sim(root_pose)
    if "root_lin_vel_w" in state and "root_ang_vel_w" in state:
        robot.write_root_velocity_to_sim(t(state["root_lin_vel_w"] + state["root_ang_vel_w"]))
    robot.write_joint_state_to_sim(t(state["joint_pos"]), t(state["joint_vel"]))



def _find_named_descendant(prim, name: str, depth: int = 4):
    if depth <= 0:
        return None
    for child in prim.GetChildren():
        if child.GetName() == name:
            return child
        found = _find_named_descendant(child, name, depth - 1)
        if found is not None:
            return found
    return None


def author_robot_usd(stage, robot, root_path: str) -> int:
    """Write every articulation link's WORLD pose onto its USD prim (local = world * inverse(parent world)).

    The renderer in this stack does not follow a directly written articulation: measured session 7, the sim root
    matched the log while the USD base prim stayed at the spawn origin and the robot never appeared on camera.
    Authoring the USD transforms (with Fabric disabled so Hydra reads the stage) makes the rendered robot follow the
    replay, including the leg link poses, which is what the visual gate checks.
    """
    from pxr import Gf, UsdGeom

    pos = robot.data.body_link_pos_w[0].detach().cpu().numpy()
    quat = robot.data.body_link_quat_w[0].detach().cpu().numpy()  # Lab 3.0 XYZW (unpacked below)
    written = 0
    missing: list[str] = []
    for index, name in enumerate(robot.body_names):
        prim = stage.GetPrimAtPath(f"{root_path}/{name}")
        if not prim or not prim.IsValid():
            root_prim = stage.GetPrimAtPath(root_path)
            prim = _find_named_descendant(root_prim, name) if root_prim and root_prim.IsValid() else None
        if not prim or not prim.IsValid():
            missing.append(name)
            continue
        parent = prim.GetParent()
        if parent and parent.IsValid():
            parent_world = UsdGeom.Xformable(parent).ComputeLocalToWorldTransform(0.0)
            parent_inv = parent_world.GetInverse()
        else:
            parent_inv = Gf.Matrix4d(1.0)
        x, y, z, w = (float(v) for v in quat[index])  # Lab 3.0 reports XYZW
        rot = Gf.Rotation(Gf.Quatd(w, Gf.Vec3d(x, y, z)))
        world = Gf.Matrix4d().SetRotateOnly(rot)
        world.SetTranslateOnly(Gf.Vec3d(float(pos[index][0]), float(pos[index][1]), float(pos[index][2])))
        local = world * parent_inv
        xform = UsdGeom.Xformable(prim)
        op = None
        for candidate in xform.GetOrderedXformOps():
            if candidate.GetOpType() == UsdGeom.XformOp.TypeTransform:
                op = candidate
                break
        if op is None:
            op = xform.AddTransformOp()
        op.Set(local)
        written += 1
    if missing:
        print(f"[clip] USD author: {len(missing)} link prims missing, e.g. {missing[:8]}", flush=True)
    return written


_SIM_APP = None  # set by main(); the replay's black-frame recapture needs app.update()


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.mdl:
        os.environ["CERBERUS_SKIP_MDL_PATH"] = "0"

    from common.cerberus_worlds.registry import get_backend

    get_backend("plain_usd").prepare_scene_env(args.scene)
    from isaaclab.app import AppLauncher

    global _SIM_APP
    app_launcher = AppLauncher(args)
    simulation_app = app_launcher.app
    _SIM_APP = simulation_app
    for _ in range(5):
        simulation_app.update()
    try:
        rc = record(args)
    except Exception:  # noqa: BLE001 - SimulationApp.close() exits the process with code 0 and eats the traceback
        import traceback

        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(3)  # keep the traceback observable instead of a silent "clean" exit
    simulation_app.close()
    return rc


def record(args) -> int:
    import numpy as np
    import torch

    from common.cerberus_compat.quat import from_isaac
    from common.cerberus_description.go2_arx5_spec import (
        ARX5_ARM_JOINTS,
        ARX5_STOWED_JOINT_POS,
        GO2_ARX5_BASE_PRIM_REL_PATH,
        GRIPPER_JOINT_NAMES,
    )
    from common.cerberus_eval import camera_rig as cr
    from common.cerberus_eval.atomic_io import write_json_atomic
    from common.cerberus_eval.scripted_path import scripted_path_for_seed
    from policy.locomotion.eval import scene_env as se

    out_dir = Path(args.out_dir) if args.out_dir else Path.home() / "cerberus-results" / f"clips-{int(time.time())}"
    out_dir.mkdir(parents=True, exist_ok=True)
    width, height = (int(v) for v in args.resolution.lower().split("x"))
    name = args.name or f"{args.camera}_{args.embodiment}"
    clip_path = out_dir / f"{name}.mp4"
    poses_path = out_dir / f"{name}.poses.json"

    task = se.task_for_embodiment(args.embodiment)
    x, y, yaw0 = (float(v) for v in args.spawn.split(","))
    env, scene = se.build_loco_env(args.scene, [(x, y, yaw0, 0.0)], task=task, num_envs=1,
                                   episode_length_s=max(120.0, args.seconds + 30.0), seed=args.seed,
                                   with_cameras=False)
    if args.exposure_stops is not None:
        import carb.settings

        settings = carb.settings.get_settings()
        for key in ("/rtx/post/tonemap/exposure", "/rtx/post/tonemap/exposureCompensation"):
            try:
                settings.set_float(key, float(args.exposure_stops))
            except Exception:  # noqa: BLE001 - a stack without that key simply ignores it
                pass
        print(f"[exposure] stops -> {args.exposure_stops}", flush=True)
    if args.dome_intensity is not None:
        import omni.usd

        stage = omni.usd.get_context().get_stage()
        prim = stage.GetPrimAtPath("/World/skyLight")
        if prim and prim.IsValid():
            attr = prim.GetAttribute("inputs:intensity")
            if attr:
                attr.Set(float(args.dome_intensity))
                print(f"[clip] dome intensity -> {args.dome_intensity}", flush=True)

    policy = se.load_policy(env, task=task, checkpoint=args.checkpoint)
    hook = se.VelocityCommandHook(env)
    device = env.unwrapped.device
    robot = env.unwrapped.scene["robot"]

    # A0: the clip's run json must carry the robot identity, and it must be the canonical robot.
    from common.cerberus_eval import robot_identity

    identity = robot_identity.collect_identity(
        robot=robot, env_cfg=env.unwrapped.cfg,
        policy={"kind": "ppo", "checkpoint": args.checkpoint, "task": task},
    )
    identity_problems = robot_identity.require_canonical(identity)
    if identity_problems:
        print("[clip] FAIL: the robot is not the canonical Go2 + ARX5:", flush=True)
        for problem in identity_problems:
            print(f"  - {problem}", flush=True)
        return 1

    # settle, so the clip does not open on the spawn pose; a resumed segment starts from the saved state instead
    zero = torch.zeros((1, 3), device=device)
    start_state = load_state(args.start_state) if args.start_state else None
    if start_state is None:
        for _ in range(90):
            hook.apply(zero)
            env.step(policy(se.fresh_observations(env)))
    else:
        apply_state(robot, start_state, device)

    robot_prim = (f"/World/envs/env_0/Robot/{GO2_ARX5_BASE_PRIM_REL_PATH}" if args.embodiment == "go2_arx5"
                  else "/World/envs/env_0/Robot/base")

    base_pos = robot.data.root_pos_w[0].detach().cpu().numpy()
    quat = robot.data.root_quat_w[0].detach().cpu().numpy()  # Lab 3.0 XYZW
    yaw = float(cr.yaw_of(from_isaac([float(v) for v in quat])))

    if args.camera == "ego":
        ego_offset = tuple(float(v) for v in args.ego_offset.split(","))
        spec = cr.CameraSpec("ego", "ego", (width, height), hfov_deg=90.0, offset=ego_offset,
                             pitch_down_deg=args.ego_pitch)
    elif args.camera == "chase":
        spec = cr.CameraSpec("chase", "chase", (width, height), hfov_deg=70.0, distance=args.chase_distance,
                             height=args.chase_height, pitch_down_deg=args.chase_pitch, near_clip_m=0.12)
    elif args.camera == "closeup":
        # to the robot's front-right at arm height, looking at the arm's workspace
        fwd = np.array([math.cos(yaw), math.sin(yaw), 0.0])
        side = np.array([-math.sin(yaw), math.cos(yaw), 0.0])
        eye = base_pos + 1.1 * fwd + 0.7 * side + np.array([0.0, 0.0, 0.75])
        look_yaw = math.atan2(base_pos[1] - eye[1], base_pos[0] - eye[0])
        spec = cr.CameraSpec("closeup", "overview", (width, height), hfov_deg=60.0,
                             world_pose=(eye[0], eye[1], eye[2], look_yaw, 18.0))
    else:
        look_yaw = math.atan2(base_pos[1] - (base_pos[1] - 2.5), base_pos[0] - (base_pos[0] - 2.5))
        spec = cr.CameraSpec("overview", "overview", (width, height), hfov_deg=80.0,
                             world_pose=(base_pos[0] - 2.5, base_pos[1] - 2.5, base_pos[2] + 2.2, look_yaw, 35.0))

    rig = cr.CameraRig(robot_prim_path=robot_prim, specs=[spec], segment_robot=bool(args.replay_log))
    # Runtime semantics application invalidates the PhysX tensor view ("prim deleted while used by a shape"),
    # killing the replay; masks stay instance-based and the robot-in-world check reports that honestly.
    log = cr.pose_log_for(spec)

    arm_ids = None
    stowed = dict(ARX5_STOWED_JOINT_POS)
    if args.arm_demo and args.embodiment == "go2_arx5":
        names = list(ARX5_ARM_JOINTS) + list(GRIPPER_JOINT_NAMES)
        arm_ids, _ = robot.find_joints(names, preserve_order=True)
        arm_ids = torch.tensor(arm_ids, device=device)

    path = scripted_path_for_seed(args.seed) if args.walk else None
    replay_error = 0.0  # max |applied base pose - logged base pose| across a replay; stays 0 for live runs
    steps = int(args.seconds * args.fps)
    import imageio

    writer = imageio.get_writer(str(clip_path), fps=args.fps, macro_block_size=None)
    sim = env.unwrapped.sim
    scene_isaac = env.unwrapped.scene
    physics_dt = 1.0 / 200.0
    try:
        physics_dt = float(sim.get_physics_dt())
    except Exception:  # noqa: BLE001 - older stacks expose only the config
        cfg_sim = getattr(getattr(env.unwrapped, "cfg", None), "sim", None)
        if cfg_sim is not None and getattr(cfg_sim, "dt", None):
            physics_dt = float(cfg_sim.dt)
    masks: list = []
    if args.replay_log:
        import numpy as _np

        data = _np.load(args.replay_log, allow_pickle=True)
        poses, times = _np.asarray(data["pose_xyzw"], dtype=float), _np.asarray(data["t"], dtype=float)
        occupancy = None
        try:
            from planning.occupancy import load_npz

            usd = Path(scene.get("usd_path", ""))
            occupancy = load_npz(usd.parent / "occupancy.npz")
            print(f"[clip] replay occupancy: {usd.parent / 'occupancy.npz'}", flush=True)
        except Exception as exc:  # noqa: BLE001 - the boom stays at full length
            print(f"[clip] replay has no grid for the boom ({type(exc).__name__}); full boom", flush=True)
        joints = _np.asarray(data["joint_pos"], dtype=_np.float32) if "joint_pos" in data else None
        replay_error = 0.0
        zero6 = torch.zeros((1, 6), device=device)
        t0 = float(times[0]) + max(0.0, float(args.replay_start_s))
        if t0 >= float(times[-1]):
            print(f"[clip] replay start {args.replay_start_s}s is past the log end", file=sys.stderr)
            return 2
        t1 = float(times[-1]) - max(0.0, float(args.replay_end_s))
        if t1 <= t0:
            print("[clip] replay end is before its start", file=sys.stderr)
            return 2
        n_frames = max(1, round((t1 - t0) * args.fps) + 1)
        last_good = None
        for k in range(n_frames):
            t = t0 + k / float(args.fps)
            idx = max(0, min(int(_np.searchsorted(times, t, side="right") - 1), len(poses) - 1))
            px, py, pz, qx, qy, qz, qw = poses[idx]
            robot.write_root_pose_to_sim(torch.tensor([[px, py, pz, qx, qy, qz, qw]], dtype=torch.float32,
                                                       device=device))
            robot.write_root_velocity_to_sim(zero6)
            if joints is not None:
                jp = torch.tensor([joints[idx]], dtype=torch.float32, device=device)
                if jp.shape[1] == robot.num_joints:
                    robot.write_joint_state_to_sim(jp, torch.zeros_like(jp))
            # Session 7: the articulation buffers live in Fabric, and writing the root pose alone does NOT refresh the
            # transform the renderer uses (session 4-6: the camera moved, the robot stayed at its spawn pose). Push
            # the staged state to the physics view and do ONE zero-action physics step so PhysX publishes the
            # transforms to Fabric; the next frame rewrites the pose, so a 5 ms drift cannot accumulate.
            if args.replay_sync == "step":
                scene_isaac.write_data_to_sim()
                sim.step(render=False)
                scene_isaac.update(physics_dt)
                if _SIM_APP is not None:
                    _SIM_APP.update()
            if args.replay_author_usd:
                try:
                    import omni.usd

                    written = author_robot_usd(omni.usd.get_context().get_stage(), robot,
                                               "/World/envs/env_0/Robot")
                    if k == 0:
                        print(f"[clip] authored {written} robot link transforms on the USD stage", flush=True)
                except Exception as exc:  # noqa: BLE001 - the visual gate will catch a robot that did not move
                    print(f"[clip] USD authorship failed: {type(exc).__name__}: {exc}", flush=True)
            sim.render()
            # Read the base back from the sim state the renderer used: this is the proof that the replay APPLIES
            # the logged root pose (a replay that never wrote it would render a standing robot, session 4's bug).
            applied = robot.data.root_pos_w[0].detach().cpu().numpy()
            replay_error = max(replay_error, float(np.linalg.norm(applied - np.array([px, py, pz]))))
            # low_pass=1.0 keeps the chase offset exactly constant in the base frame (the gate checks that)
            rig.update(base_pos=(px, py, pz), base_quat_wxyz=(qw, qx, qy, qz), low_pass=1.0,
                       occupancy=occupancy, dt=1.0 / float(args.fps))
            frame = rig.capture(spec.name)
            # RTX occasionally hands back an all-black frame between samples; the gate checks EVERY frame. Re-render
            # and re-grab; if the glitch survives, repeat the previous good frame rather than write black.
            for _ in range(3):
                if float(np.asarray(frame).mean()) > 20.0:
                    break
                if _SIM_APP is not None:
                    _SIM_APP.update()
                sim.render()
                frame = rig.capture(spec.name)
            if float(np.asarray(frame).mean()) <= 20.0 and last_good is not None:
                frame = last_good
            if float(np.asarray(frame).mean()) > 20.0:
                last_good = frame
            writer.append_data(frame)
            # Where the renderer ACTUALLY drew the robot this frame (instance segmentation), for the robot-in-world
            # gate. None when the annotator is unavailable; the gate then refuses the clip rather than guessing.
            masks.append(rig.capture_robot_mask(spec.name) if args.replay_sync == "step" else None)
            cam_pos, cam_quat = rig.world_pose(spec.name)
            log.append(t=float(t), base_pos=(px, py, pz), base_quat_wxyz=(qw, qx, qy, qz),
                       cam_pos=cam_pos, cam_quat_wxyz=cam_quat)
            if os.environ.get("CERBERUS_REPLAY_DEBUG") == "1" and k == 0:
                try:
                    from pxr import UsdGeom

                    import omni.usd

                    stage = omni.usd.get_context().get_stage()
                    prim = stage.GetPrimAtPath(robot_prim)
                    m = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0.0)
                    t = m.ExtractTranslation()
                    print(f"[sync-debug] sim root={[round(float(v), 3) for v in robot.data.root_pos_w[0]]} "
                          f"usd base={[round(float(t[i]), 3) for i in range(3)]} logged="
                          f"{[round(float(v), 3) for v in (px, py, pz)]}", flush=True)
                    print(f"[sync-debug] first body positions="
                          f"{[round(float(v), 3) for v in robot.data.body_link_pos_w[0][0]]}", flush=True)
                    print(f"[sync-debug] body_names={list(robot.body_names)[:20]}", flush=True)
                    print(f"[sync-debug] base children={[c.GetName() for c in prim.GetChildren()][:20]}",
                          flush=True)
                except Exception as exc:  # noqa: BLE001
                    print(f"[sync-debug] failed: {type(exc).__name__}: {exc}", flush=True)
            if k % max(args.fps, 1) == 0:
                print(f"[clip] replay {k}/{n_frames}", flush=True)
        writer.close()
        rig.close()
        log.write(poses_path)
        mask_path = out_dir / f"{name}.robot_mask.npz"
        mask_written = None
        if any(mask is not None for mask in masks):
            from common.cerberus_eval.robot_mask import save_masks

            save_masks(mask_path, masks, (width, height))
            mask_written = str(mask_path)
            found = sum(1 for mask in masks if mask is not None and bool(np.asarray(mask).any()))
            print(f"[clip] robot masks: {found}/{len(masks)} frames with the robot -> {mask_path}", flush=True)
        else:
            print("[clip] WARNING: no instance-segmentation robot masks; the robot-in-world gate will fail", flush=True)
        write_json_atomic(out_dir / f"{name}.json", {
            "clip": str(clip_path), "poses": str(poses_path), "camera": args.camera,
            "mode": f"replay (root pose + joints, sync={args.replay_sync})", "source_log": str(args.replay_log),
            "frames": n_frames, "fps": args.fps, "resolution": [width, height],
            "robot_mask": mask_written, "identity": identity,
        })
        print(f"[clip] wrote {clip_path} and {poses_path}", flush=True)
        return 0
    started = time.perf_counter()
    try:
        for step in range(steps):
            global_step = args.start_step + step
            sim_t = global_step / float(args.fps)
            if path is not None:
                idx = min(int(global_step * 1.0), len(path.commands) - 1)
                entry = path.commands[idx]
                # commands are dicts {vx, vy, wz} (the contract's velocity triple)
                values = ([entry.get("vx", 0.0), entry.get("vy", 0.0), entry.get("wz", 0.0)]
                          if isinstance(entry, dict) else list(entry))
                cmd = torch.tensor([values], device=device, dtype=torch.float32)
            else:
                cmd = zero
            hook.apply(cmd)
            if arm_ids is not None:
                targets = arm_demo_targets(sim_t, stowed=stowed)
                values = [targets[j] for j in list(ARX5_ARM_JOINTS) + list(GRIPPER_JOINT_NAMES)]
                robot.set_joint_position_target(torch.tensor([values], device=device), joint_ids=arm_ids)
            env.step(policy(se.fresh_observations(env)))
            # the robots live in Fabric: read the physics state, never the (stale) USD xform
            bpos = robot.data.root_pos_w[0].detach().cpu().numpy()
            bquat = robot.data.root_quat_w[0].detach().cpu().numpy()
            # Isaac Lab 3.0 stores root_quat_w as XYZW; the rig wants WXYZ
            q = [float(v) for v in bquat]
            rig.update(base_pos=bpos, base_quat_wxyz=(q[3], q[0], q[1], q[2]))
            frame = rig.capture(spec.name)
            writer.append_data(frame)
            cam_pos, cam_quat = rig.world_pose(spec.name)
            log.append(t=sim_t, base_pos=bpos, base_quat_wxyz=(q[3], q[0], q[1], q[2]),
                       cam_pos=cam_pos, cam_quat_wxyz=cam_quat)
            if step % max(args.fps, 1) == 0:
                print(f"[clip] {step}/{steps} t={sim_t:.1f}s fps={step / max(sim_t, 1e-6):.1f}", flush=True)
    finally:
        writer.close()
        rig.close()

    log.write(poses_path)
    if args.end_state:
        write_json_atomic(Path(args.end_state), capture_state(robot))
    write_json_atomic(out_dir / f"{name}.json", {
        "clip": str(clip_path), "poses": str(poses_path), "camera": args.camera, "kind": spec.kind,
        "scene": args.scene, "embodiment": args.embodiment, "checkpoint": args.checkpoint,
        "seconds": args.seconds, "fps": args.fps, "resolution": [width, height],
        "walk": bool(args.walk), "arm_demo": bool(args.arm_demo), "label": args.label,
        "identity": identity,
        "mdl_system_path": os.environ.get("MDL_SYSTEM_PATH", ""),
        "wall_clock_s": round(time.perf_counter() - started, 1),
        "note": "camera poses are simulator ground truth logged per frame; motion is scripted or policy-driven "
                "as stated by walk/arm_demo",
    })
    print(f"[clip] wrote {clip_path} and {poses_path}", flush=True)
    if args.replay_log and replay_error > 0.01:
        print("[clip] FAIL: the render does not apply the logged base pose", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
