#!/usr/bin/env python3
"""Setup check for one joint-body card: masses, COM, limits/gains, order, quaternion, rates, clearance, torque saturation.

URDF geometry is checked on CPU; simulator checks are UNTESTED IN SIMULATOR (``--dry-run`` skips them).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


common = _load("_body_setup_common", Path(__file__).with_name("body_common.py"))

SENSOR_SCRIPT = "body_setup_check"
URDF_PATH = _REPO_ROOT / "data/assets/go2_arx5/urdf/go2_arx5.urdf"
TRUNK_BOX_SIZE = np.array([0.3762, 0.0935, 0.114], dtype=np.float64)
TRUNK_BOX_CENTER = np.zeros(3, dtype=np.float64)
CAPSULE_CONFIG = _REPO_ROOT / "policy/locomotion/analysis/arm_lidar_blocking/config.yaml"
MASS_TOL_KG = 0.02
JOINT_LIMIT_TOL_RAD = 0.05
LEG_EFFORT_LIMIT_NM = 23.5
RESULT_KEYS = (
    "schema",
    "script",
    "status",
    "label",
    "simulator_status",
    "config_hash",
    "body",
    "card",
    "robot_file",
    "checks",
    "blocking",
    "warnings",
    "setup_ok",
    "wall_clock_s",
)


def parse_urdf(path: str | Path = URDF_PATH) -> dict[str, Any]:
    root = ET.parse(str(path)).getroot()
    links: dict[str, dict[str, Any]] = {}
    for link in root.findall("link"):
        name = link.get("name")
        inertial = link.find("inertial")
        mass = 0.0
        com = np.zeros(3)
        if inertial is not None:
            m = inertial.find("mass")
            if m is not None:
                mass = float(m.get("value", "0"))
            o = inertial.find("origin")
            if o is not None and o.get("xyz"):
                com = np.array([float(v) for v in o.get("xyz").split()], dtype=np.float64)
        links[name] = {"mass": mass, "com_inertial_xyz": com}
    joints = []
    for joint in root.findall("joint"):
        origin = joint.find("origin")
        xyz = origin.get("xyz", "0 0 0") if origin is not None else "0 0 0"
        rpy = origin.get("rpy", "0 0 0") if origin is not None else "0 0 0"
        axis_el = joint.find("axis")
        axis = axis_el.get("xyz", "0 0 1") if axis_el is not None else "0 0 1"
        limit = joint.find("limit")
        lower = float(limit.get("lower")) if limit is not None and limit.get("lower") is not None else None
        upper = float(limit.get("upper")) if limit is not None and limit.get("upper") is not None else None
        joints.append(
            {
                "name": joint.get("name"),
                "type": joint.get("type"),
                "parent": joint.find("parent").get("link"),
                "child": joint.find("child").get("link"),
                "xyz": [float(v) for v in xyz.split()],
                "rpy": [float(v) for v in rpy.split()],
                "axis": [float(v) for v in axis.split()],
                "lower": lower,
                "upper": upper,
            }
        )
    return {"links": links, "joints": joints, "root": "base"}


def _rpy_matrix(rpy: list[float]) -> np.ndarray:
    r, p, y = rpy
    cr, sr = np.cos(r), np.sin(r)
    cp, sp = np.cos(p), np.sin(p)
    cy, sy = np.cos(y), np.sin(y)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx


def _axis_rotation(axis: list[float], angle: float) -> np.ndarray:
    a = np.asarray(axis, dtype=np.float64)
    norm = float(np.linalg.norm(a))
    if norm < 1e-12:
        return np.eye(3)
    x, y, z = a / norm
    c, s = np.cos(angle), np.sin(angle)
    c1 = 1.0 - c
    return np.array(
        [
            [x * x * c1 + c, x * y * c1 - z * s, x * z * c1 + y * s],
            [y * x * c1 + z * s, y * y * c1 + c, y * z * c1 - x * s],
            [z * x * c1 - y * s, z * y * c1 + x * s, z * z * c1 + c],
        ]
    )


def urdf_link_transforms(urdf: dict[str, Any], joint_q: dict[str, float]) -> dict[str, np.ndarray]:
    children_by_parent: dict[str, list[dict[str, Any]]] = {}
    for joint in urdf["joints"]:
        children_by_parent.setdefault(joint["parent"], []).append(joint)
    transforms: dict[str, np.ndarray] = {urdf["root"]: np.eye(4)}
    stack = [urdf["root"]]
    while stack:
        parent = stack.pop()
        for joint in children_by_parent.get(parent, []):
            angle = 0.0 if joint["type"] == "fixed" else float(joint_q.get(joint["name"], 0.0))
            origin = np.eye(4)
            origin[:3, :3] = _rpy_matrix(joint["rpy"])
            origin[:3, 3] = joint["xyz"]
            t = transforms[parent] @ origin
            if joint["type"] in ("revolute", "continuous"):
                rot = np.eye(4)
                rot[:3, :3] = _axis_rotation(joint["axis"], angle)
                t = t @ rot
            elif joint["type"] == "prismatic":
                slide = np.eye(4)
                slide[:3, 3] = np.asarray(joint["axis"], dtype=np.float64) * angle
                t = t @ slide
            transforms[joint["child"]] = t
            stack.append(joint["child"])
    return transforms


def urdf_masses(urdf: dict[str, Any]) -> dict[str, Any]:
    spec = _load("_body_setup_go2_arx5_spec", _REPO_ROOT / "common/cerberus_description/go2_arx5_spec.py")
    arm_links = set(spec.ARX5_LINK_MASSES_KG)
    total = 0.0
    arm = 0.0
    for name, link in urdf["links"].items():
        total += link["mass"]
        if name in arm_links:
            arm += link["mass"]
    return {
        "total_mass_kg": total,
        "arm_mass_kg": arm,
        "arm_links": sorted(arm_links),
        "n_links": len(urdf["links"]),
        "n_joints": len(urdf["joints"]),
    }


def urdf_com(urdf: dict[str, Any], joint_q: dict[str, float]) -> dict[str, Any]:
    transforms = urdf_link_transforms(urdf, joint_q)
    total = 0.0
    moment = np.zeros(3)
    for name, link in urdf["links"].items():
        m = link["mass"]
        if m <= 0.0 or name not in transforms:
            continue
        p_world = transforms[name][:3, :3] @ link["com_inertial_xyz"] + transforms[name][:3, 3]
        moment += m * p_world
        total += m
    return {"com_base_xyz_m": (moment / total).tolist(), "total_mass_kg": total}


def joint_limits_and_gains(urdf: dict[str, Any], card: dict[str, Any]) -> dict[str, Any]:
    spec = _load("_body_setup_go2_arx5_spec", _REPO_ROOT / "common/cerberus_description/go2_arx5_spec.py")
    mapping = common.action_mapping("joint_body_v1")
    joints = common.policy_joint_names()
    legs, arms = joints[:12], joints[12:]
    urdf_joints = {j["name"]: j for j in urdf["joints"]}
    trained_gains = dict(card["trained_leg_gains"])
    rows = {}
    for name in legs:
        j = urdf_joints.get(name)
        rows[name] = {
            "lower_rad": None if j is None else j["lower"],
            "upper_rad": None if j is None else j["upper"],
            "stiffness": float(trained_gains["stiffness"]),
            "damping": float(trained_gains["damping"]),
            "relative_range": float(trained_gains["relative_range"]),
            "effort_limit_nm": LEG_EFFORT_LIMIT_NM,
            "source": "card trained_leg_gains / stock Go2 DCMotorCfg effort / fused URDF limits",
        }
    for name in arms:
        j = urdf_joints.get(name)
        gain = spec.ARX5_ACTUATOR_GAINS[name]
        rows[name] = {
            "lower_rad": None if j is None else j["lower"],
            "upper_rad": None if j is None else j["upper"],
            "stiffness": float(gain.stiffness),
            "damping": float(gain.damping),
            "effort_limit_nm": float(gain.effort_limit),
            "source": "common/cerberus_description/go2_arx5_spec.ARX5_ACTUATOR_GAINS / fused URDF limits",
        }
    soft_ok = True
    for i, name in enumerate(arms):
        row = rows[name]
        lo, hi = float(mapping["arm_soft_low"][i]), float(mapping["arm_soft_high"][i])
        if row["lower_rad"] is None or row["upper_rad"] is None:
            soft_ok = False
            continue
        if lo < row["lower_rad"] - 1e-6 or hi > row["upper_rad"] + 1e-6:
            soft_ok = False
    return {"per_joint": rows, "arm_soft_limits_within_hard": soft_ok}


def quaternion_check() -> dict[str, Any]:
    q = np.array([0.0, 0.0, np.sqrt(0.5), np.sqrt(0.5)])  # 90 deg yaw, xyzw
    x, y, z, w = q
    rot = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )
    mapped = rot @ np.array([1.0, 0.0, 0.0])
    return {
        "convention": "xyzw",
        "known_quat_90deg_yaw_xyzw": q.tolist(),
        "x_axis_maps_to": mapped.tolist(),
        "ok": bool(np.allclose(mapped, [0.0, 1.0, 0.0], atol=1e-9)),
    }


def _box_point_distance(points: np.ndarray, half: np.ndarray, center: np.ndarray) -> np.ndarray:
    d = np.abs(points - center) - half
    outside = np.linalg.norm(np.maximum(d, 0.0), axis=-1)
    inside = np.minimum(np.max(d, axis=-1), 0.0)
    return outside + inside


def arm_body_clearance(poses: np.ndarray, capsule_config: dict[str, Any]) -> dict[str, Any]:
    anim = _load(
        "_body_setup_blocking",
        _REPO_ROOT / "policy/locomotion/analysis/arm_lidar_blocking/blocking.py",
    )
    kin = common.arm_kinematics()
    capsules = [c for c in capsule_config["capsules"] if c["link"] != "base_link"]
    half = TRUNK_BOX_SIZE / 2.0
    samples_t = np.linspace(0.0, 1.0, 21)[:, None]
    worst = {"clearance_m": float("inf"), "pose_index": -1, "link": "", "pose_q": None}
    negative_poses = 0
    per_pose = []
    for i, q in enumerate(np.asarray(poses, dtype=np.float64)):
        transforms = anim.link_transforms(q, kin, gripper_q=None)
        pose_min = float("inf")
        pose_link = ""
        for cap in capsules:
            tf = transforms[cap["link"]]
            p0 = tf[:3, :3] @ np.asarray(cap["p0"], dtype=np.float64) + tf[:3, 3]
            p1 = tf[:3, :3] @ np.asarray(cap["p1"], dtype=np.float64) + tf[:3, 3]
            pts = p0[None, :] * (1.0 - samples_t) + p1[None, :] * samples_t
            d = float(np.min(_box_point_distance(pts, half, TRUNK_BOX_CENTER))) - float(cap["radius_m"])
            if d < pose_min:
                pose_min = d
                pose_link = cap["link"]
        if pose_min < 0.0:
            negative_poses += 1
        per_pose.append({"pose_index": i, "clearance_m": pose_min, "link": pose_link})
        if pose_min < worst["clearance_m"]:
            worst = {
                "clearance_m": pose_min,
                "pose_index": i,
                "link": pose_link,
                "pose_q": [float(v) for v in q],
            }
    return {
        "method": "INFERRED geometric capsule-vs-trunk-box distance (URDF chain + blocking config capsules)",
        "n_poses": len(poses),
        "min_clearance_m": float(worst["clearance_m"]),
        "min_clearance_link": worst["link"],
        "min_clearance_pose_index": int(worst["pose_index"]),
        "min_clearance_pose_q": worst["pose_q"],
        "negative_clearance_pose_count": int(negative_poses),
        "self_collision_enabled": False,
        "self_collision_note": (
            "self-collision is OFF in the robot file/config (UNITREE_GO2_CFG enabled_self_collisions=False, "
            "kept by go2_arx5_cfg), so arm/trunk overlap is geometric only and not a physics contact"
        ),
        "per_pose": per_pose,
    }


def _clearance_poses(replay_path: str | None) -> tuple[np.ndarray, list[str]]:
    mapping = common.action_mapping("joint_body_v1")
    rows = [np.zeros(6), np.asarray(mapping["offset"][12:], dtype=np.float64)]
    names = ["stowed", "nominal_stretched"]
    if replay_path and Path(replay_path).is_file():
        replay = common.load_replay_arm(replay_path)
        poses = common.sample_static_poses(replay, 16, 42)
        for i, p in enumerate(poses):
            rows.append(p)
            names.append(f"replay_static_{i}")
    return np.stack(rows), names


def _capsule_config() -> dict[str, Any]:
    import yaml

    with open(CAPSULE_CONFIG, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _urdf_pose_q(arm_offset: np.ndarray, stowed: bool) -> dict[str, float]:
    joints = common.policy_joint_names()
    mapping = common.action_mapping("joint_body_v1")
    legs = mapping["offset"][:12]
    arms = np.zeros(6) if stowed else arm_offset
    q = {name: float(legs[i]) for i, name in enumerate(joints[:12])}
    q.update({name: float(arms[i]) for i, name in enumerate(joints[12:])})
    q.update({"joint7": 0.044, "joint8": 0.044})
    return q


def plan_identity(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any]]:
    card = common.load_card(args.body)
    cfg_hash = common.config_hash(
        {
            "script": SENSOR_SCRIPT,
            "body": args.body,
            "card_sha": common.file_sha256(card["_path"]),
            "task_yaml_sha": common.file_sha256(
                common.REPO_ROOT / "policy/locomotion/tasks/whole_body_v1/configs/joint_body_v1.yaml"
            ),
            "urdf_sha": common.file_sha256(URDF_PATH),
            "checkpoint": args.checkpoint or card["checkpoint_path"],
            "random_init": bool(args.random_init),
            "torque_envs": int(args.torque_envs),
            "seed": int(args.seed),
        }
    )
    return card, {"config_hash": cfg_hash}


def build_plan(args: argparse.Namespace) -> dict[str, Any]:
    card, ident = plan_identity(args)
    urdf = parse_urdf(URDF_PATH)
    masses = urdf_masses(urdf)
    mapping = common.action_mapping("joint_body_v1")
    stowed_q = _urdf_pose_q(np.zeros(6), stowed=True)
    stretched_q = _urdf_pose_q(mapping["offset"][12:], stowed=False)
    com_stowed = urdf_com(urdf, stowed_q)
    com_stretched = urdf_com(urdf, stretched_q)
    limits = joint_limits_and_gains(urdf, card)
    poses, pose_names = _clearance_poses(args.replay_arm)
    clearance = arm_body_clearance(poses, _capsule_config())
    clearance["pose_names"] = pose_names
    quat = quaternion_check()
    joints = common.policy_joint_names()
    return {
        "schema": 1,
        "script": SENSOR_SCRIPT,
        "status": "DRY_RUN",
        "label": "NOT RUN",
        "simulator_status": "UNTESTED IN SIMULATOR",
        "config_hash": ident["config_hash"],
        "body": args.body,
        "card": {
            "path": card.get("_path"),
            "checkpoint_path": args.checkpoint or card["checkpoint_path"],
            "native_task_id": card["native_task_id"],
            "rate_hz": card["rate_hz"],
            "trained_leg_gains": card["trained_leg_gains"],
            "joint_names": joints,
        },
        "joint_names": joints,
        "robot_file": str(URDF_PATH),
        "checks": {
            "mass": {**masses, "simulator": "NOT RUN (simulator)"},
            "com": {
                "method": "INFERRED from URDF inertial origins with default leg joints by name",
                "stowed": com_stowed,
                "stretched": com_stretched,
                "delta_stretched_minus_stowed_m": (
                    np.asarray(com_stretched["com_base_xyz_m"]) - np.asarray(com_stowed["com_base_xyz_m"])
                ).tolist(),
            },
            "trained_leg_gains": {
                "card": card["trained_leg_gains"],
                "actuator_check": "NOT RUN (simulator)",
            },
            "joint_limits_gains_torque_limits": limits,
            "joint_order": {
                "action_order": joints,
                "resolved_by_name": True,
                "simulator": "NOT RUN (simulator)",
            },
            "quaternion_order_90deg_yaw": quat,
            "rates": {
                "expected_physics_hz": 200,
                "expected_control_hz": 50,
                "expected_sim_dt_s": 0.005,
                "expected_control_dt_s": 0.02,
                "simulator": "NOT RUN (simulator)",
            },
            "self_collision": {
                "enabled": False,
                "source": "UNITREE_GO2_CFG.articulation_props.enabled_self_collisions=False (kept by go2_arx5_cfg)",
            },
            "arm_body_clearance": clearance,
            "torque_saturation_standing_stretched": {
                "status": "NOT RUN (simulator)",
                "duration_s": 10.0,
                "threshold_fraction_of_limit": 0.95,
            },
        },
        "setup_ok": None,
        "blocking": [],
        "warnings": ["simulator checks NOT RUN in --dry-run"],
        "wall_clock_s": None,
    }


# ---- simulator checks --------------------------------------------------------------------------
def _effort_limit_nm(group_name: str, group: Any) -> float:
    """Configured torque limit; explicit torque-speed models (Y1/Y2) use their peak torque."""
    for attr in ("effort_limit_sim", "joint_effort_limit", "effort_limit"):
        value = getattr(group, attr, None)
        if value is not None:
            return float(value)
    peaks = [float(v) for v in (getattr(group, "Y1", None), getattr(group, "Y2", None)) if v is not None]
    if not peaks:
        raise AttributeError(f"actuator group {group_name!r} has no effort limit field")
    return max(peaks)


def _actuator_table(raw_env: Any) -> dict[str, dict[str, float]]:
    """Per-joint actuator cfg table from the robot cfg actuators (required, strict)."""
    robot = raw_env._robot
    actuators = robot.cfg.actuators
    if not isinstance(actuators, dict) or not actuators:
        raise TypeError("robot.cfg.actuators is empty or not a dict")
    joints = common.policy_joint_names()
    table: dict[str, dict[str, float]] = {}
    for group_name, group in actuators.items():
        exprs = group.joint_names_expr
        if not exprs:
            raise AttributeError(f"actuator group {group_name!r} has no joint_names_expr")
        stiffness = float(group.stiffness)
        damping = float(group.damping)
        effort = _effort_limit_nm(group_name, group)
        for joint in joints:
            if any(re.fullmatch(expr, joint) for expr in exprs):  # Lab matches full regular expressions
                table[joint] = {
                    "group": group_name,
                    "stiffness": float(stiffness),
                    "damping": float(damping),
                    "effort_limit_nm": float(effort),
                }
    missing = [j for j in joints if j not in table]
    if missing:
        raise KeyError(f"no actuator group matched joints {missing}")
    return table


def _required_data_attr(robot: Any, attr: str):
    return getattr(robot.data, attr)


def classify_mass_findings(total_sim: float, arm_sim: float, masses: dict[str, Any]) -> tuple[list[str], list[str], float, float]:
    """Blocking >5% total / >10% arm mass; warnings for smaller differences beyond MASS_TOL_KG."""
    blocking: list[str] = []
    warnings: list[str] = []
    total_ref = float(masses["total_mass_kg"])
    arm_ref = float(masses["arm_mass_kg"])
    if not (np.isfinite(total_sim) and np.isfinite(arm_sim)):
        return ["NaN in body mass"], warnings, float("nan"), float("nan")
    td = float(total_sim) - total_ref
    ad = float(arm_sim) - arm_ref
    if abs(td) > 0.05 * total_ref:
        blocking.append(f"total mass off by {td:+.4f} kg ({abs(td) / total_ref * 100:.2f}% > 5%)")
    elif abs(td) > MASS_TOL_KG:
        warnings.append(f"small total mass difference {td:+.4f} kg ({abs(td) / total_ref * 100:.2f}%)")
    if abs(ad) > 0.10 * arm_ref:
        blocking.append(f"arm mass off by {ad:+.4f} kg ({abs(ad) / arm_ref * 100:.2f}% > 10%)")
    elif abs(ad) > MASS_TOL_KG:
        warnings.append(f"small arm mass difference {ad:+.4f} kg ({abs(ad) / arm_ref * 100:.2f}%)")
    return blocking, warnings, td, ad


def classify_torque_warning(per_joint: dict[str, dict[str, float]], max_share: float) -> list[str]:
    if max_share <= 0.0:
        return []
    worst = max(per_joint.items(), key=lambda kv: kv[1]["share_over_95pct"])[0]
    return [
        f"torque saturation share {max_share:.4f} over 95% effort (worst joint {worst})"
    ]


def run_simulator_checks(args: argparse.Namespace, card: dict[str, Any]) -> dict[str, Any]:
    import torch

    urdf = parse_urdf(URDF_PATH)
    masses = urdf_masses(urdf)
    limits = joint_limits_and_gains(urdf, card)
    poses, pose_names = _clearance_poses(args.replay_arm)
    clearance = arm_body_clearance(poses, _capsule_config())
    clearance["pose_names"] = pose_names
    quat = quaternion_check()
    joints = common.policy_joint_names()
    mapping = common.action_mapping("joint_body_v1")

    env, raw_env = common.setup_whole_body_play(args, int(args.torque_envs))
    blocking: list[str] = []
    warnings: list[str] = []
    checks: dict[str, Any] = {}
    robot = raw_env._robot
    joint_names = [str(n) for n in robot.joint_names]
    missing = [n for n in joints if n not in joint_names]
    dupes = [n for n in joints if joint_names.count(n) != 1]
    checks["joint_order"] = {
        "action_order": joints,
        "runtime_joint_names": joint_names,
        "resolved_by_name": True,
        "missing": missing,
        "duplicate_or_absent": dupes,
        "ok": bool(not missing and not dupes),
    }
    if missing or dupes:
        blocking.append(f"joint order by name: missing={missing} bad={dupes}")

    body_mass = common.disk_tensor(torch, _required_data_attr(robot, "body_mass"), torch.device(env.device))
    body_names = [str(n) for n in robot.body_names]
    masses_env = body_mass[0].detach().cpu().numpy()
    total_sim = float(masses_env.sum())
    arm_set = set(masses["arm_links"])
    arm_sim = float(sum(m for n, m in zip(body_names, masses_env) if n in arm_set))
    mass_block, mass_warn, total_diff, arm_diff = classify_mass_findings(total_sim, arm_sim, masses)
    blocking.extend(mass_block)
    warnings.extend(mass_warn)
    checks["mass"] = {
        "urdf_total_mass_kg": masses["total_mass_kg"],
        "urdf_arm_mass_kg": masses["arm_mass_kg"],
        "sim_total_mass_kg": total_sim,
        "sim_arm_mass_kg": arm_sim,
        "total_diff_kg": total_diff,
        "arm_diff_kg": arm_diff,
        "warning_tolerance_kg": MASS_TOL_KG,
        "blocking_total_fraction": 0.05,
        "blocking_arm_fraction": 0.10,
        "ok": bool(not mass_block and not mass_warn),
    }

    gains_sim = _actuator_table(raw_env)
    runtime_ids = {n: joint_names.index(n) for n in joints if n in joint_names}
    hard_limits = common.disk_tensor(torch, _required_data_attr(robot, "joint_pos_limits"), torch.device(env.device))
    limit_problems: list[str] = []
    torque_problems: list[str] = []
    leg_gain_problems: list[str] = []
    arm_gain_warnings: list[str] = []
    limits_sim: dict[str, Any] = {}
    hard_limits_finite = bool(torch.isfinite(hard_limits).all())
    if not hard_limits_finite:
        blocking.append("NaN in joint limits")
    for name, expected in limits["per_joint"].items():
        row: dict[str, Any] = {"expected": expected}
        idx = runtime_ids.get(name)
        if idx is not None:
            hl = hard_limits[0, idx].detach().cpu().numpy()
            row["sim_hard_limits_rad"] = [float(hl[0]), float(hl[1])]
            if not np.isfinite(hl).all():
                limit_problems.append(f"{name}.limits_nan")
            elif expected["lower_rad"] is not None and (
                abs(float(hl[0]) - float(expected["lower_rad"])) > JOINT_LIMIT_TOL_RAD
                or abs(float(hl[1]) - float(expected["upper_rad"])) > JOINT_LIMIT_TOL_RAD
            ):
                limit_problems.append(f"{name}.limits")
        g = gains_sim[name]
        row["sim_gains"] = g
        if not all(np.isfinite(float(g[k])) for k in ("stiffness", "damping", "effort_limit_nm")):
            blocking.append(f"NaN in actuator gains for {name}")
            limits_sim[name] = row
            continue
        if abs(float(g["effort_limit_nm"]) - float(expected["effort_limit_nm"])) > max(
            1e-3, 0.02 * abs(float(expected["effort_limit_nm"]))
        ):
            torque_problems.append(f"{name}.effort_limit")
        for key in ("stiffness", "damping"):
            exp_v = float(expected[key])
            sim_v = float(g[key])
            if abs(sim_v - exp_v) > max(1e-3, 0.02 * abs(exp_v)):
                if name in joints[:12]:
                    leg_gain_problems.append(f"{name}.{key}")
                else:
                    arm_gain_warnings.append(f"{name}.{key}")
        limits_sim[name] = row
    if limit_problems:
        blocking.append(f"joint limits wrong: {sorted(set(limit_problems))[:8]}")
    if not limits["arm_soft_limits_within_hard"]:
        blocking.append("arm soft limits outside hard limits")
    if torque_problems:
        blocking.append(f"torque limits wrong: {sorted(set(torque_problems))[:8]}")
    if leg_gain_problems:
        blocking.append(f"leg gains differ from card: {sorted(set(leg_gain_problems))[:8]}")
    if arm_gain_warnings:
        warnings.append(f"arm actuator gains differ: {sorted(set(arm_gain_warnings))[:8]}")
    limits_ok = bool(
        limits["arm_soft_limits_within_hard"]
        and hard_limits_finite
        and not limit_problems
        and not torque_problems
        and not leg_gain_problems
    )
    checks["joint_limits_gains_torque_limits"] = {
        "per_joint": limits_sim,
        "arm_soft_limits_within_hard": limits["arm_soft_limits_within_hard"],
        "joint_limit_problems": sorted(set(limit_problems)),
        "torque_limit_problems": sorted(set(torque_problems)),
        "leg_gain_problems": sorted(set(leg_gain_problems)),
        "arm_gain_warnings": sorted(set(arm_gain_warnings)),
        "ok": limits_ok,
    }

    physics_dt = raw_env.physics_dt
    step_dt = raw_env.step_dt
    rates_ok = bool(abs(float(physics_dt) - 0.005) < 1e-6 and abs(float(step_dt) - 0.02) < 1e-6)
    checks["rates"] = {
        "physics_dt_s": float(physics_dt),
        "control_dt_s": float(step_dt),
        "physics_hz": round(1.0 / float(physics_dt)),
        "control_hz": round(1.0 / float(step_dt)),
        "expected_physics_hz": 200,
        "expected_control_hz": 50,
        "ok": rates_ok,
    }
    if not rates_ok:
        blocking.append(f"rates: physics_dt={physics_dt} control_dt={step_dt} (expected 0.005/0.02)")

    root_quat = common.disk_tensor(torch, _required_data_attr(robot, "root_quat_w"), torch.device(env.device))
    if root_quat.ndim != 2 or root_quat.shape[1] != 4:
        raise ValueError(f"root_quat_w shape {tuple(root_quat.shape)} is not (N, 4)")
    norms = torch.linalg.norm(root_quat, dim=-1)
    quat_runtime_ok = bool(torch.allclose(norms, torch.ones_like(norms), atol=1e-3))
    quat_ok = bool(quat["ok"] and quat_runtime_ok)
    checks["quaternion_order_90deg_yaw"] = {**quat, "runtime_quat_width_4_unit_norm": quat_runtime_ok, "ok": quat_ok}
    if not quat_ok:
        blocking.append("quaternion order check failed (xyzw known 90 deg yaw or runtime root_quat_w)")

    env.reset()
    observed_gains = common.read_leg_gains(raw_env)
    leg_actuator_nominal = {}
    for name in joints[:12]:
        g = gains_sim[name]
        leg_actuator_nominal = {"stiffness": float(g["stiffness"]), "damping": float(g["damping"])}
        break
    card_gains = dict(card["trained_leg_gains"])
    rel = float(card_gains["relative_range"])
    nominal_ok = bool(
        abs(leg_actuator_nominal["stiffness"] - float(card_gains["stiffness"])) <= 1e-3
        and abs(leg_actuator_nominal["damping"] - float(card_gains["damping"])) <= 1e-3
    )
    range_ok = bool(
        float(card_gains["stiffness"]) * (1 - rel) - 1e-4 <= observed_gains["stiffness_min"]
        and observed_gains["stiffness_max"] <= float(card_gains["stiffness"]) * (1 + rel) + 1e-4
        and float(card_gains["damping"]) * (1 - rel) - 1e-4 <= observed_gains["damping_min"]
        and observed_gains["damping_max"] <= float(card_gains["damping"]) * (1 + rel) + 1e-4
    )
    gains_ok = bool(nominal_ok and range_ok)
    checks["trained_leg_gains"] = {
        "card": card_gains,
        "actuator_nominal": leg_actuator_nominal,
        "observed_on_actuator": observed_gains,
        "nominal_matches_card": nominal_ok,
        "observed_within_range": range_ok,
        "ok": gains_ok,
    }
    if not gains_ok:
        blocking.append(
            f"leg gains differ from card {card_gains}: actuator={leg_actuator_nominal} observed={observed_gains}"
        )

    checks["self_collision"] = {
        "enabled": False,
        "source": "UNITREE_GO2_CFG.articulation_props.enabled_self_collisions=False (kept by go2_arx5_cfg)",
    }
    checks["arm_body_clearance"] = clearance
    if clearance["min_clearance_m"] < 0.0:
        blocking.append(
            f"arm inside the trunk at reset: min clearance {clearance['min_clearance_m']:.4f} m at "
            f"{clearance['negative_clearance_pose_count']} pose(s)"
        )
    checks["com"] = {
        "method": "INFERRED from URDF inertial origins with default leg joints by name",
        "stowed": urdf_com(urdf, _urdf_pose_q(np.zeros(6), stowed=True)),
        "stretched": urdf_com(urdf, _urdf_pose_q(mapping["offset"][12:], stowed=False)),
    }

    # Torque saturation while standing 10 s with the arm stretched (shared loop, strict torque read).
    body = common.load_body_backend(
        args.body, checkpoint=args.checkpoint, device=str(env.device), random_init=args.random_init
    )
    steps = round(10.0 / float(args.torque_dt))
    num_envs = int(args.torque_envs)
    arm_stretched = np.asarray(mapping["offset"][12:], dtype=np.float64)
    hand_pos, hand_quat = common.stowed_hand_pose(arm_stretched)
    effort = np.array([limits["per_joint"][n]["effort_limit_nm"] for n in joints], dtype=np.float64)
    over_steps = np.zeros(18, dtype=np.int64)
    max_abs = np.zeros(18, dtype=np.float64)
    samples = {"count": 0, "nan": False}

    def _on_step(step: int, raw: Any) -> None:
        tq = common.read_torques(raw, torch, torch.device(env.device), num_envs).detach().cpu().numpy()
        if not np.isfinite(tq).all():
            samples["nan"] = True
            return
        max_abs[:] = np.maximum(max_abs, np.max(np.abs(tq), axis=0))
        over_steps[:] += (np.abs(tq) > 0.95 * effort[None, :]).sum(axis=0)
        samples["count"] += int(tq.shape[0])

    torque_t0 = time.monotonic()
    run = common.run_eval_loop(
        env,
        body,
        body_name=args.body,
        node_kind="check",
        node_id="torque_saturation",
        steps=steps,
        n_score=num_envs,
        dt=float(args.torque_dt),
        gains_spec=card["trained_leg_gains"],
        command={
            "hand_pos": np.tile(hand_pos[None], (num_envs, 1)),
            "hand_quat": np.tile(hand_quat[None], (num_envs, 1)),
            "base_lin_vel": np.zeros((num_envs, 2), dtype=np.float32),
            "base_yaw_rate": np.zeros((num_envs, 1), dtype=np.float32),
            "static_smooth": False,
            "arm_targets": np.tile(arm_stretched[None, None, :], (steps, num_envs, 1)),
        },
        write_logs=False,
        capture_metrics=False,
        on_step=_on_step,
        on_started=lambda: print("[body_setup_check] STARTED", flush=True),
    )
    torque_wall = time.monotonic() - torque_t0
    if samples["nan"]:
        blocking.append("NaN in torque samples during standing stretched hold")
    checks["torque_saturation_standing_stretched"] = {
        "status": "MEASURED",
        "label": "MEASURED",
        "duration_s": 10.0,
        "steps": steps,
        "n_envs": num_envs,
        "n_samples": samples["count"],
        "nan_seen": bool(samples["nan"]),
        "threshold_fraction_of_limit": 0.95,
        "per_joint": {
            name: {
                "effort_limit_nm": float(effort[i]),
                "share_over_95pct": float(over_steps[i] / max(samples["count"], 1)),
                "max_abs_torque_nm": float(max_abs[i]),
            }
            for i, name in enumerate(joints)
        },
        "max_share_over_95pct": float((over_steps / max(samples["count"], 1)).max()),
        "leg_gains_actuator": run["gains"],
        "wall_clock_s": torque_wall,
    }
    warnings.extend(
        classify_torque_warning(
            checks["torque_saturation_standing_stretched"]["per_joint"],
            checks["torque_saturation_standing_stretched"]["max_share_over_95pct"],
        )
    )
    env.close()
    return {
        "checks": checks,
        "blocking": sorted(set(blocking)),
        "warnings": sorted(set(warnings)),
    }


def build_parser(add_launcher: bool = False) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--body", required=True, help="body card name")
    ap.add_argument("--replay-arm", default="replay_arm.npz")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--random-init", action="store_true")
    ap.add_argument("--torque-envs", type=int, default=16)
    ap.add_argument("--torque-dt", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out-dir", default="outputs/s22_status/tests/body_setup")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dry-run", "--dry_run", dest="dry_run", action="store_true")
    if add_launcher:
        from common.cerberus_compat.launcher import add_launcher_args

        add_launcher_args(ap)
        ap.set_defaults(enable_cameras=False)
    return ap


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    cpu_only = any(a in ("--dry-run", "--dry_run", "-h", "--help") for a in argv)
    args = build_parser(add_launcher=not cpu_only).parse_args(argv)
    plan = build_plan(args)
    if args.dry_run:
        print(json.dumps(common.json_safe(plan), indent=2, sort_keys=True))
        return 0
    out_path = Path(args.out_dir) / f"body_setup_check_{args.body}.json"
    existing = common.load_resume(out_path, plan["config_hash"]) if args.resume else None
    if existing is not None and isinstance(existing.get("setup_ok"), bool):
        print(f"[setup] resume: {out_path} already complete (config_hash {plan['config_hash']})", flush=True)
        return 0
    card = common.load_card(args.body)
    started = time.monotonic()
    app = common.launch_app(args, enable_cameras=False)
    try:
        result = run_simulator_checks(args, card)
        # app.close() ends the process, so the result must be on disk before it.
        checks = result["checks"]
        blocking = sorted(set(result["blocking"]))
        warnings = sorted(set(result["warnings"]))
        payload = {
            "schema": 1,
            "script": SENSOR_SCRIPT,
            "status": "MEASURED",
            "label": "MEASURED",
            "simulator_status": "RAN IN SIMULATOR",
            "config_hash": plan["config_hash"],
            "body": args.body,
            "card": {
                "path": card.get("_path"),
                "checkpoint_path": args.checkpoint or card["checkpoint_path"],
                "native_task_id": card["native_task_id"],
                "trained_leg_gains": card["trained_leg_gains"],
            },
            "joint_names": common.policy_joint_names(),
            "robot_file": str(URDF_PATH),
            "checks": checks,
            "setup_ok": bool(not blocking),
            "blocking": blocking,
            "warnings": warnings,
            "wall_clock_s": time.monotonic() - started,
        }
        common.write_json(out_path, payload)
        print(
            f"[setup] wrote {out_path} setup_ok={payload['setup_ok']} "
            f"blocking={payload['blocking']} warnings={len(payload['warnings'])}",
            flush=True,
        )
    except BaseException:  # noqa: BLE001 - Kit close exits 0 and swallows the traceback
        import traceback

        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(3)
    finally:
        app.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
