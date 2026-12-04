#!/usr/bin/env python3
"""Stage 1 static grasp harness (Track Q3): close the ARX5 gripper on a cube placed between the pads, then lift.

What it isolates: the gripper physics, with no approach planner in the loop. The arm is driven to one grasp pose with
the SAME relative-IK action the scripted pick uses (`relative_ik_action` + the task's DiffIK term), then held; the cube
is teleported to the measured pad midpoint; the gripper closes with the variant's profile; then the arm lifts 10 cm.

Contract with the driver (`driver.py`):

    python docs/arena_spike/q3/s1_harness.py --variants '<json name->spec>' --trials 3 \
        --out-dir <dir> --asset-dir <dir> --headless

Runs every variant in ONE Kit process, in order, with an in-process env rebuild per variant. For every trial it
writes ``variant_<name>/trial_<i>.npz`` (per-control-step trace) and ``trial_<i>.json`` (verdict inputs), and after
each variant ``variant_<name>.json`` (the document the driver summarizes). Each file is uploaded before the next
variant starts, so a crash costs one variant.

Logging (per control step; control step = decimation x dt, recorded in the dump): finger joints
position/velocity/effort and separation; both pad body poses and the pad midpoint; cube pose and velocities; the
end-effector pose, commanded target and IK error; Go2 base pose; filtered pad→cube force from the contact sensor AND
the unfiltered per-body net force as the second reading (H11); phase labels.

The launch is wrapped by ``docs/arena_spike/kit_launch.py`` (timeout, retries, crash artefacts); this script prints
``stage: build_env`` once Kit is up.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))

import upload

CUBE_EDGE_M = 0.052  # kitchen pick object (Arena dex_cube, 0.8 scale); MEASURED from its rest height
TABLE_TOP_M = 0.30
CUBE_MASS_KG = 0.05
GRIPPER_OPEN = 0.044
GRIPPER_CLOSED = 0.0
GRASP_PITCH_RAD = math.pi / 2.0
DEFAULT_TARGET = "0.40,0.0,0.33"
PAD_FACE_X_LINK6 = 0.153354  # measured from the pad meshes; 3.15 mm from the TCP (stage0_recovery.md)
STILLS_REASON = "not run: RTX OOM history on this box and the crash budget; the npz trace is the primary evidence"


def log(msg: str) -> None:
    print(f"[s1 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def rotate_wxyz(quat, vec):
    """Rotate ``vec`` by quaternion ``quat`` given as w, x, y, z."""
    w, x, y, z = quat
    vx, vy, vz = vec
    tx = 2.0 * (y * vz - z * vy)
    ty = 2.0 * (z * vx - x * vz)
    tz = 2.0 * (x * vy - y * vx)
    return (
        vx + w * tx + (y * tz - z * ty),
        vy + w * ty + (z * tx - x * tz),
        vz + w * tz + (x * ty - y * tx),
    )


def _rows(t):
    return t.detach().cpu().numpy() if hasattr(t, "detach") else t


# -------------------------------------------------------------------------------------------------------------
# Env construction, one per variant
# -------------------------------------------------------------------------------------------------------------
def resolve_physx_cfg(sim_cfg):
    """The concrete PhysxCfg behind this stack's preset container (``PhysicsCfg.default``/``isaacsim_physx``).

    The stack task assigns a ``PresetCfg`` to ``sim.physics``; setting iteration counts on the wrapper is silent.
    Returns the object that actually carries ``solver_*_iteration_count``, or None.
    """
    obj = getattr(sim_cfg, "physics", None)
    seen = set()
    for _ in range(6):
        if obj is None or id(obj) in seen:
            break
        seen.add(id(obj))
        if hasattr(obj, "solver_position_iteration_count"):
            return obj
        for attr in ("default", "isaacsim_physx", "physx"):
            candidate = getattr(obj, attr, None)
            if candidate is not None and candidate is not obj and hasattr(
                candidate, "solver_position_iteration_count"
            ):
                return candidate
        obj = (getattr(obj, "default", None) or getattr(obj, "isaacsim_physx", None)
               or getattr(obj, "physx", None))
    return None


def build_cfg(spec: dict, asset_dir: Path, device: str):
    """Create the stack task cfg and apply one variant's mutations. Returns (cfg, applied dict)."""
    applied: dict = {}
    asset = spec.get("asset", "patched")
    usd = asset_dir / {"patched": "go2_arx5_patched.usd", "padboxes": "go2_arx5_padboxes.usd",
                       "shipped": "go2_arx5.usd"}[asset]
    if not usd.is_file():
        raise FileNotFoundError(f"asset not found: {usd}")
    os.environ["CERBERUS_GO2_ARX5_USD"] = str(usd)
    applied["asset"] = str(usd)

    import isaaclab.sim as sim_utils
    from isaaclab.envs.mdp.actions.actions_cfg import JointPositionActionCfg

    from common.cerberus_description.go2_arx5_spec import GRIPPER_JOINT_NAMES
    from policy.manipulation.go2_arx5_stack.env_cfg import Go2Arx5StackEnvCfg

    cfg = Go2Arx5StackEnvCfg()
    cfg.scene.num_envs = 1
    cfg.sim.device = device

    cube_mass = float(spec.get("cube_mass", CUBE_MASS_KG))
    for name, color in (("cube_1", (0.1, 0.2, 0.9)), ("cube_2", (0.9, 0.1, 0.1))):
        c = getattr(cfg.scene, name)
        c.spawn = sim_utils.CuboidCfg(
            size=(CUBE_EDGE_M,) * 3,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False),
            mass_props=sim_utils.MassPropertiesCfg(mass=cube_mass),
            collision_props=sim_utils.CollisionPropertiesCfg(
                contact_offset=float(spec.get("contact_offset", 0.02)),
                rest_offset=float(spec.get("rest_offset", 0.0)),
            ),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                static_friction=float(spec.get("cube_friction", 5.0)),
                dynamic_friction=float(spec.get("cube_friction", 5.0)),
                **({"friction_combine_mode": spec["combine"]} if spec.get("combine") else {}),
            ),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color),
        )
    applied["cube"] = {"edge_m": CUBE_EDGE_M, "mass_kg": cube_mass,
                       "friction": float(spec.get("cube_friction", 5.0)), "combine": spec.get("combine")}

    # The stack cfg filtered on `{ENV_REGEX_NS}/Object`, which does not exist; the cubes are Cube_1/Cube_2.
    cfg.scene.contact_pads.filter_prim_paths_expr = ["{ENV_REGEX_NS}/Cube_1", "{ENV_REGEX_NS}/Cube_2"]
    applied["contact_filter"] = list(cfg.scene.contact_pads.filter_prim_paths_expr)

    # Continuous gripper target so the same loop can step (V0) or ramp (V1); the arm stays on the task's relative IK.
    cfg.actions.gripper_action = JointPositionActionCfg(
        asset_name="robot",
        joint_names=list(GRIPPER_JOINT_NAMES),
        scale=1.0,
        offset=0.0,
        use_default_offset=False,
    )
    applied["gripper_action"] = "joint_position_absolute"
    applied["arm_control"] = "relative_ik (task DiffIK, as the scripted pick)"

    if "dt" in spec:
        cfg.sim.dt = float(spec["dt"])
        applied["dt"] = cfg.sim.dt
    if "decimation" in spec:
        cfg.decimation = int(spec["decimation"])
        applied["decimation"] = cfg.decimation
    if spec.get("solver"):
        physx = resolve_physx_cfg(cfg.sim)
        if physx is None:
            applied["solver"] = "unavailable: no concrete PhysxCfg behind sim.physics"
        else:
            done = {}
            for field, value in (
                ("solver_position_iteration_count", 64),
                ("solver_velocity_iteration_count", 16),
                ("min_position_iteration_count", 64),
                ("max_position_iteration_count", 64),
                ("min_velocity_iteration_count", 16),
                ("max_velocity_iteration_count", 16),
            ):
                if hasattr(physx, field):
                    try:
                        setattr(physx, field, value)
                        done[field] = value
                    except Exception as exc:  # noqa: BLE001
                        done[field] = f"failed: {exc}"
            applied["solver"] = done or "unavailable: resolved PhysxCfg has no iteration fields"

    robot = cfg.scene.robot
    spawn = robot.spawn
    if spec.get("ccd"):
        # CCD is a scene/PhysX flag on this stack; PhysxManager disables it on GPU (physx_manager.py:839).
        physx = resolve_physx_cfg(cfg.sim)
        if physx is not None and hasattr(physx, "enable_ccd"):
            try:
                physx.enable_ccd = True
                applied["scene_ccd"] = "requested; PhysX disables CCD on GPU (physx_manager.py:839), so this is a no-op"
            except Exception as exc:  # noqa: BLE001
                applied["scene_ccd"] = f"failed: {exc}"
        else:
            applied["scene_ccd"] = "unavailable: no physx.enable_ccd"
    if spec.get("pad_friction") or spec.get("combine"):
        kwargs = {}
        if spec.get("pad_friction"):
            kwargs.update(static_friction=float(spec["pad_friction"]),
                          dynamic_friction=float(spec["pad_friction"]))
        if spec.get("combine"):
            kwargs.update(friction_combine_mode=spec["combine"],
                          restitution_combine_mode=spec["combine"])
        try:
            spawn = spawn.replace(physics_material=sim_utils.RigidBodyMaterialCfg(**kwargs))
            applied["pad_material"] = kwargs
        except Exception as exc:  # noqa: BLE001
            applied["pad_material"] = f"failed: {exc}"
    if "contact_offset" in spec or "rest_offset" in spec:
        if hasattr(spawn, "collision_props"):
            try:
                spawn = spawn.replace(collision_props=sim_utils.CollisionPropertiesCfg(
                    contact_offset=float(spec.get("contact_offset", 0.02)),
                    rest_offset=float(spec.get("rest_offset", 0.0)),
                ))
                applied["contact_offset"] = {"contact": spec.get("contact_offset"),
                                             "rest": spec.get("rest_offset")}
            except Exception as exc:  # noqa: BLE001
                applied["contact_offset"] = f"failed: {exc}"
        else:
            applied["contact_offset"] = "unavailable: spawn has no collision_props"
    if spec.get("drive_stiffness") or spec.get("drive_effort"):
        actuators = dict(robot.actuators)
        grip = actuators["arx5_gripper"]
        kwargs = {}
        if spec.get("drive_stiffness"):
            kwargs["stiffness"] = float(spec["drive_stiffness"])
        if spec.get("drive_damping"):
            kwargs["damping"] = float(spec["drive_damping"])
        if spec.get("drive_effort"):
            kwargs["effort_limit"] = float(spec["drive_effort"])
        try:
            actuators["arx5_gripper"] = grip.replace(**kwargs)
            applied["drive"] = kwargs
        except Exception as exc:  # noqa: BLE001
            applied["drive"] = f"failed: {exc}"
        robot = robot.replace(actuators=actuators)
    cfg.scene.robot = robot.replace(spawn=spawn)
    applied["close_ramp_steps"] = int(spec.get("close_ramp_steps", 0))
    applied["robot_gravity_disabled"] = bool(
        getattr(getattr(spawn, "rigid_props", None), "disable_gravity", None)
    )
    return cfg, applied


def physics_dump(cfg, applied: dict, env, sensor) -> dict:
    """Everything a grasp can depend on, read from the built env as well as the cfg."""
    from common.cerberus_compat.physics import assert_physx

    dump: dict = {"applied": applied, "when": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                  "stills": STILLS_REASON}
    try:
        dump["physx"] = assert_physx(cfg.sim, quiet=True)
    except Exception as exc:  # noqa: BLE001
        dump["physx"] = f"failed: {exc}"
    dump["dt"] = float(cfg.sim.dt)
    dump["decimation"] = int(cfg.decimation)
    dump["control_dt"] = float(cfg.sim.dt) * int(cfg.decimation)
    dump["gravity"] = [float(v) for v in cfg.sim.gravity] if getattr(cfg.sim, "gravity", None) else None
    physx = resolve_physx_cfg(cfg.sim)
    dump["solver"] = ({k: getattr(physx, k) for k in dir(physx) if "iteration" in k}
                      if physx is not None else "no concrete PhysxCfg")
    robot = cfg.scene.robot
    try:
        dump["drive"] = dict(robot.actuators["arx5_gripper"].__dict__)
    except Exception as exc:  # noqa: BLE001
        dump["drive"] = f"unavailable: {exc}"
    spawn = robot.spawn
    dump["robot_gravity_disabled"] = getattr(getattr(spawn, "rigid_props", None), "disable_gravity", None)
    dump["robot_ccd"] = getattr(getattr(spawn, "rigid_props", None), "enable_ccd", None)
    pm = getattr(spawn, "physics_material", None)
    dump["pad_material"] = pm.__dict__ if pm is not None else None
    cps = getattr(spawn, "collision_props", None)
    dump["robot_collision_props"] = cps.__dict__ if cps is not None else None
    cube = cfg.scene.cube_2
    dump["cube"] = {
        "edge_m": CUBE_EDGE_M,
        "mass_kg": getattr(getattr(cube.spawn, "mass_props", None), "mass", None),
        "material": getattr(getattr(cube.spawn, "physics_material", None), "__dict__", None),
        "collision": getattr(getattr(cube.spawn, "collision_props", None), "__dict__", None),
    }
    bodies = list(getattr(sensor, "body_names", []) or [])
    dump["sensor"] = {
        "cfg_prim_path": cfg.scene.contact_pads.prim_path,
        "filter": list(cfg.scene.contact_pads.filter_prim_paths_expr),
        "bodies": bodies,
        "pads_in_sensor": all(p in bodies for p in ("link7", "link8")),
    }
    dump["fix_base"] = getattr(spawn, "fix_root_link", None)
    try:
        dump["mimic"] = "none expected (X5A two independent prismatic fingers); audit found no mimic relationship"
    except Exception:  # noqa: BLE001
        pass
    return dump


# -------------------------------------------------------------------------------------------------------------
# One trial
# -------------------------------------------------------------------------------------------------------------
def run_trial(env, spec: dict, trial_idx: int, target_xyz, out_dir: Path, device: str) -> dict:
    import numpy as np
    import torch
    from isaaclab.utils import math as math_utils

    from common.cerberus_compat.isaac_data import as_tensor
    from common.cerberus_description.go2_arx5_spec import GRIPPER_JOINT_NAMES
    from policy.manipulation.go2_arx5_stack.waypoints import (
        PickPlaceConfig,
        relative_ik_action,
    )

    robot = env.scene["robot"]
    cube = env.scene["cube_2"]
    cube1 = env.scene["cube_1"]
    sensor = env.scene["contact_pads"]
    ee = env.scene["ee_frame"]
    joint_ids, joint_names = robot.find_joints(list(GRIPPER_JOINT_NAMES), preserve_order=True)
    link6_ids, _ = robot.find_bodies(["link6"], preserve_order=True)
    link6_id = link6_ids[0]
    pad_ids, _ = robot.find_bodies(["link7", "link8"], preserve_order=True)
    origins = as_tensor(env.scene.env_origins)[0]
    pcfg = PickPlaceConfig()
    dt_c = float(env.cfg.sim.dt) * int(env.cfg.decimation)
    rows: list[dict] = []

    def eef_pose():
        pos = as_tensor(ee.data.target_pos_w)[0, 0] - origins
        quat = as_tensor(ee.data.target_quat_w)[0, 0]
        return pos.tolist(), quat.tolist()

    def read(phase, cmd, act):
        jp = _rows(as_tensor(robot.data.joint_pos)[0, joint_ids]).tolist()
        jv = _rows(as_tensor(robot.data.joint_vel)[0, joint_ids]).tolist()
        eff = _rows(as_tensor(robot.data.applied_torque)[0, joint_ids]).tolist()
        pad_pos = _rows(as_tensor(robot.data.body_pos_w)[0, pad_ids]).tolist()
        pad_quat = _rows(as_tensor(robot.data.body_quat_w)[0, pad_ids]).tolist()
        l6p = _rows(as_tensor(robot.data.body_pos_w)[0, link6_id]).tolist()
        l6q = _rows(as_tensor(robot.data.body_quat_w)[0, link6_id]).tolist()
        pad_mid = [l6p[i] + rotate_wxyz(l6q, (PAD_FACE_X_LINK6, 0.0, 0.0))[i] for i in range(3)]
        cpos = (as_tensor(cube.data.root_pos_w)[0]).tolist()
        cquat = (as_tensor(cube.data.root_quat_w)[0]).tolist()
        clin = as_tensor(cube.data.root_lin_vel_w)[0].tolist()
        cang = as_tensor(cube.data.root_ang_vel_w)[0].tolist()
        eef, _ = eef_pose()
        base = (as_tensor(robot.data.root_pos_w)[0]).tolist()
        filt = {"joint7": None, "joint8": None}
        rawf = {}
        try:
            fm = as_tensor(sensor.data.force_matrix_w)
            net = as_tensor(sensor.data.net_forces_w)
            bodies = list(sensor.body_names)
            for k, body in enumerate(("link7", "link8")):
                if body not in bodies:
                    continue
                b = bodies.index(body)
                filt[f"joint{7 + k}"] = float(torch.linalg.vector_norm(fm[0, b].sum(dim=0)).item())
                rawf[body] = float(torch.linalg.vector_norm(net[0, b]).item())
        except Exception as exc:  # noqa: BLE001
            filt["error"] = f"{type(exc).__name__}: {exc}"
        ik_err = None if cmd is None else float(math.dist(cmd[:3], eef))
        rows.append({
            "phase": phase, "t": len(rows) * dt_c,
            "joint_pos": jp, "joint_vel": jv, "joint_effort": eff, "sep": float(jp[0] + jp[1]),
            "pad_pos": pad_pos, "pad_quat": pad_quat, "pad_mid": pad_mid,
            "cube_pos": cpos, "cube_quat": cquat, "cube_lin_vel": clin, "cube_ang_vel": cang,
            "eef_pos": eef, "cmd_pos": list(cmd[:3]) if cmd else None, "ik_err": ik_err,
            "base_pos": base, "action": list(act), "force_filtered_n": filt, "force_raw_n": rawf,
        })

    def step(arm_pos, arm_rot, gripper, phase, cmd):
        act = [*arm_pos, *arm_rot, gripper]
        env.step(torch.tensor([act], dtype=torch.float32, device=device))
        read(phase, cmd, act)

    def rot_error(q_des, q_now):
        err = math_utils.quat_mul(q_des, math_utils.quat_inv(q_now))
        return as_tensor(math_utils.axis_angle_from_quat(err))[0].tolist()

    # --- reset and settle ---------------------------------------------------------------------------------------
    env.reset()
    for _ in range(10):
        step([0.0] * 3, [0.0] * 3, GRIPPER_OPEN, "settle", None)

    # Desired orientation: world-Y pitch before the observed hand orientation (same composition as the recorder).
    _eef0, q0 = eef_pose()
    q_pitch = math_utils.quat_from_angle_axis(
        torch.tensor([GRASP_PITCH_RAD], device=device),
        torch.tensor([[0.0, 1.0, 0.0]], device=device),
    )
    q_des = math_utils.quat_mul(q_pitch, torch.tensor([q0], device=device))

    # --- drive to the grasp pose --------------------------------------------------------------------------------
    target = list(target_xyz)
    reached = False
    still = 0
    for _ in range(220):
        eef, q_now = eef_pose()
        err = [target[i] - eef[i] for i in range(3)]
        rot = rot_error(q_des, torch.tensor([q_now], device=device))
        pos_a, rot_a = relative_ik_action(tuple(err), tuple(rot), pcfg)
        step(pos_a, rot_a, GRIPPER_OPEN, "pregrasp", target)
        if math.dist(err, [0, 0, 0]) < 0.005 and max(abs(v) for v in rot) < 0.05:
            still += 1
            if still >= 3:
                reached = True
                break
        else:
            still = 0

    # --- teleport the cube to the pad midpoint, resting on the table -------------------------------------------
    pad_mid = rows[-1]["pad_mid"]
    cube_z = TABLE_TOP_M + CUBE_EDGE_M / 2.0
    cube.write_root_pose_to_sim(torch.tensor(
        [[pad_mid[0], pad_mid[1], cube_z, 1.0, 0.0, 0.0, 0.0]], dtype=torch.float32, device=device))
    cube.write_root_velocity_to_sim(torch.zeros((1, 6), dtype=torch.float32, device=device))
    far = torch.tensor([[0.0, 0.45, 0.5, 1.0, 0.0, 0.0, 0.0]], dtype=torch.float32, device=device)
    cube1.write_root_pose_to_sim(far)
    cube1.write_root_velocity_to_sim(torch.zeros((1, 6), dtype=torch.float32, device=device))
    hold_target = list(target)
    for _ in range(10):
        eef, q_now = eef_pose()
        err = [hold_target[i] - eef[i] for i in range(3)]
        rot = rot_error(q_des, torch.tensor([q_now], device=device))
        pos_a, rot_a = relative_ik_action(tuple(err), tuple(rot), pcfg)
        step(pos_a, rot_a, GRIPPER_OPEN, "descend", hold_target)

    # --- close -------------------------------------------------------------------------------------------------
    close_start = len(rows)
    cube_start = list(rows[-1]["cube_pos"])
    ramp = int(spec.get("close_ramp_steps", 0))
    close_steps = 40
    for i in range(close_steps):
        frac = 1.0 if ramp <= 0 else min(1.0, (i + 1) / ramp)
        gripper = GRIPPER_OPEN * (1.0 - frac)
        eef, q_now = eef_pose()
        err = [hold_target[i] - eef[i] for i in range(3)]
        rot = rot_error(q_des, torch.tensor([q_now], device=device))
        pos_a, rot_a = relative_ik_action(tuple(err), tuple(rot), pcfg)
        step(pos_a, rot_a, gripper, "close", hold_target)
    close_end = len(rows)

    # --- lift 10 cm over 20 control steps, then hold 20 ---------------------------------------------------------
    lift_start = len(rows)
    lift_target = [hold_target[0], hold_target[1], hold_target[2] + 0.10]
    for i in range(20):
        z = hold_target[2] + 0.10 * (i + 1) / 20.0
        tgt = [hold_target[0], hold_target[1], z]
        eef, q_now = eef_pose()
        err = [tgt[j] - eef[j] for j in range(3)]
        rot = rot_error(q_des, torch.tensor([q_now], device=device))
        pos_a, rot_a = relative_ik_action(tuple(err), tuple(rot), pcfg)
        step(pos_a, rot_a, GRIPPER_CLOSED, "lift", tgt)
    for _ in range(24):
        eef, q_now = eef_pose()
        err = [lift_target[j] - eef[j] for j in range(3)]
        rot = rot_error(q_des, torch.tensor([q_now], device=device))
        pos_a, rot_a = relative_ik_action(tuple(err), tuple(rot), pcfg)
        step(pos_a, rot_a, GRIPPER_CLOSED, "hold_top", lift_target)

    # --- metrics ------------------------------------------------------------------------------------------------
    close_rows = rows[close_start:close_end]
    last = close_rows[-1]
    sep_end = float(last["sep"])
    stopped_s = 0.0
    for r in reversed(close_rows):
        if all(abs(v) < 1e-3 for v in r["joint_vel"]):
            stopped_s += dt_c
        else:
            break
    at_limit = any(q <= 1e-4 or q >= 0.0439 for q in last["joint_pos"])
    cube_end = last["cube_pos"]
    cube_disp = math.dist(cube_start[:2], cube_end[:2])
    travel = {str(joint_names[0]): abs(close_rows[-1]["joint_pos"][0] - close_rows[0]["joint_pos"][0]),
              str(joint_names[1]): abs(close_rows[-1]["joint_pos"][1] - close_rows[0]["joint_pos"][1])}
    window = max(1, round(0.5 / dt_c))

    def mean_force(key, source):
        vals = [r[source].get(key) for r in close_rows[-window:] if r[source].get(key) is not None]
        return float(np.mean(vals)) if vals else None

    filt = {k: mean_force(k, "force_filtered_n") for k in ("joint7", "joint8")}
    rawf = {k: mean_force(k, "force_raw_n") for k in ("link7", "link8")}
    pads_with_contact = sum(1 for v in filt.values() if v is not None and v >= 1.0)
    body_names = list(getattr(sensor, "body_names", []) or [])

    lift_rows = rows[lift_start:]
    z0 = lift_rows[0]["cube_pos"][2]
    top = lift_rows[-1]
    rise = float(top["cube_pos"][2] - z0)
    dist_top = float(math.dist(top["cube_pos"], top["pad_mid"]))
    stable = 0.0
    for r in reversed(lift_rows):
        if math.dist(r["cube_pos"], r["pad_mid"]) <= 0.01:
            stable += dt_c
        else:
            break

    doc = {
        "variant": out_dir.name,
        "trial": trial_idx,
        "cube_width_m": CUBE_EDGE_M,
        "reached_hold_pose": reached,
        "close": {
            "sep_start_m": float(close_rows[0]["sep"]), "sep_end_m": sep_end,
            "stopped_s": stopped_s, "at_limit": at_limit, "cube_disp_m": cube_disp,
            "finger_travel_m": travel, "force_filtered_n": filt, "force_raw_n": rawf,
            "pads_in_sensor": all(p in body_names for p in ("link7", "link8")),
            "pads_with_contact": pads_with_contact,
        },
        "lift": {"cube_z_start_m": z0, "cube_z_top_m": float(top["cube_pos"][2]),
                 "cube_z_rise_m": rise, "pad_mid_dist_top_m": dist_top, "stable_s": stable,
                 "pad_mid_dist_start_m": float(math.dist(lift_rows[0]["cube_pos"], lift_rows[0]["pad_mid"]))},
        "phases": sorted({r["phase"] for r in rows}),
        "ik_error_final_m": rows[-1]["ik_err"],
        "control_dt_s": dt_c, "steps": len(rows), "stills": STILLS_REASON,
    }
    flat = {"sep": np.array([r["sep"] for r in rows], dtype=np.float32),
            "phase": np.array([r["phase"] for r in rows]),
            "ik_err": np.array([r["ik_err"] if r["ik_err"] is not None else np.nan for r in rows],
                               dtype=np.float32)}
    for key in ("joint_pos", "joint_vel", "joint_effort", "pad_pos", "pad_quat", "cube_pos", "cube_quat",
                "eef_pos", "base_pos", "action"):
        flat[key] = np.array([r[key] for r in rows], dtype=np.float32)
    for key, src, field in (("force_filtered_joint7", "force_filtered_n", "joint7"),
                            ("force_filtered_joint8", "force_filtered_n", "joint8"),
                            ("force_raw_link7", "force_raw_n", "link7"),
                            ("force_raw_link8", "force_raw_n", "link8")):
        flat[key] = np.array([(r[src].get(field) if r[src].get(field) is not None else np.nan) for r in rows],
                             dtype=np.float32)
    np.savez_compressed(out_dir / f"trial_{trial_idx}.npz", **flat)
    (out_dir / f"trial_{trial_idx}.json").write_text(json.dumps(doc, indent=2))
    return doc


def run_variant(name: str, spec: dict, trials: int, out_dir: Path, asset_dir: Path, device: str) -> dict:
    from isaaclab.envs import ManagerBasedRLEnv

    vdir = out_dir / f"variant_{name}"
    vdir.mkdir(parents=True, exist_ok=True)
    result = {"variant": name, "spec": spec, "trials": [], "error": None, "physics_dump": None}
    try:
        cfg, applied = build_cfg(spec, asset_dir, device)
        env = ManagerBasedRLEnv(cfg=cfg)
        sensor = env.scene["contact_pads"]
        result["physics_dump"] = physics_dump(cfg, applied, env, sensor)
        log(f"{name} sensor bodies={result['physics_dump']['sensor']['bodies']} "
            f"physx={result['physics_dump'].get('physx')}")
        target = [float(v) for v in os.environ.get("Q3_S1_TARGET", DEFAULT_TARGET).split(",")]
        for i in range(trials):
            try:
                doc = run_trial(env, spec, i, target, vdir, device)
                doc["variant"] = name
                result["trials"].append(doc)
                for f in (vdir / f"trial_{i}.json", vdir / f"trial_{i}.npz"):
                    try:
                        upload.upload_file(f, f"S1/{name}/{f.name}")
                    except Exception as exc:  # noqa: BLE001
                        log(f"upload {f.name} failed: {exc}")
                log(f"{name} trial {i}: reached={doc['reached_hold_pose']} "
                    f"sep={doc['close']['sep_end_m']:.4f} disp={doc['close']['cube_disp_m']:.3f} "
                    f"filt={doc['close']['force_filtered_n']} rise={doc['lift']['cube_z_rise_m']:.3f}")
            except Exception:  # noqa: BLE001 - one trial must not lose the variant
                result["trials"].append({"variant": name, "trial": i, "error": traceback.format_exc()})
                log(f"{name} trial {i} failed:\n{traceback.format_exc()}")
        try:
            env.close()
        except Exception:  # noqa: BLE001
            pass
    except Exception:  # noqa: BLE001 - record the build failure, move on
        result["error"] = traceback.format_exc()
        log(f"{name} build failed:\n{traceback.format_exc()}")
    (vdir / "physics_dump.json").write_text(json.dumps(result.get("physics_dump"), indent=2))
    return result


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variants", required=True)
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--asset-dir", default="data/assets/go2_arx5")
    from isaaclab.app import AppLauncher

    AppLauncher.add_app_launcher_args(ap)
    args = ap.parse_args(argv)
    app_launcher = AppLauncher(args)
    _app = app_launcher.app

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print("stage: build_env", flush=True)
    variants = json.loads(args.variants)
    for name, spec in variants.items():
        log(f"variant {name}: {json.dumps(spec)}")
        doc = run_variant(name, spec, args.trials, out_dir, Path(args.asset_dir), args.device)
        path = out_dir / f"variant_{name}.json"
        path.write_text(json.dumps(doc, indent=2))
        try:
            upload.upload_file(path, f"S1/{name}.json")
        except Exception as exc:  # noqa: BLE001
            log(f"upload {path.name} failed: {exc}")
    os._exit(0)  # simulation_app.close() hangs >10 min on failures (docs/archive.md)


if __name__ == "__main__":
    raise SystemExit(main())
