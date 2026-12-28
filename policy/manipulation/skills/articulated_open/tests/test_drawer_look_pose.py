"""CPU check of the drawer look pose: handle visibility with 5% border, limits, guard, IK and clearance.

Body error assumed for visibility: nominal height 0.38 m +/- 0.02 m and pitch +/- 2 deg (level roll).
"""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import yaml

from common.cerberus_description.sensors.arm_camera_config import (
    load_policy_camera_config,
    policy_camera_entry,
    policy_look_pose_joints,
)
from policy.interfaces.command_guard import CommandGuard
from policy.manipulation.demo_collection import scenes
from policy.manipulation.skills.articulated_open import drawer_demo as dd

REPO = Path(__file__).resolve().parents[5]
LOOK_SEEDS = 2000
SEED_START = 500000
BORDER_FRACTION = 0.05
MIN_VISIBLE = 0.98
HEIGHT_ERROR_M = 0.02
PITCH_ERROR_RAD = math.radians(2.0)


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


ARM_KIN = _load_module(
    "_drawer_look_pose_arm_kinematics",
    REPO / "policy/locomotion/tasks/arm_aware_v2/arm_kinematics.py",
)
BLOCKING = _load_module(
    "_drawer_look_pose_blocking",
    REPO / "policy/locomotion/analysis/arm_lidar_blocking/blocking.py",
)


def _link_transforms(q: np.ndarray) -> dict[str, np.ndarray]:
    qmap = {name: float(q[k]) for k, name in enumerate(ARM_KIN.JOINT_NAMES)}
    out: dict[str, np.ndarray] = {"base": np.eye(4)}
    t = np.eye(4)
    for joint in ARM_KIN.CHAIN:
        t = t @ ARM_KIN._origin_matrix(joint)
        if joint.kind == "revolute":
            rot = np.eye(4)
            rot[:3, :3] = ARM_KIN.axis_angle_matrix(
                np.asarray(joint.axis, dtype=float), qmap[joint.name]
            )
            t = t @ rot
        out[joint.child] = t.copy()
    return out


def _drawer_look_joints() -> np.ndarray:
    return np.asarray(policy_look_pose_joints("drawer"), dtype=float)


def _seeds() -> list[int]:
    banned: set[int] = set()
    for values in scenes.SEED_LISTS.values():
        banned.update(int(v) for v in values)
    out: list[int] = []
    seed = SEED_START
    while len(out) < LOOK_SEEDS:
        if seed not in banned:
            out.append(seed)
        seed += 1
    return out


def _layouts() -> list[dict]:
    return [scenes.sample_layout("drawer", seed) for seed in _seeds()]


def _handle_points() -> tuple[np.ndarray, np.ndarray]:
    collision = dd.load_config()["collision"]
    center = np.array(
        [float(collision["handle_x_closed_m"]), 0.0, float(collision["handle_z_m"])], dtype=float
    )
    from policy.manipulation.eval import camera_check

    size, _basis, _label = camera_check.target_size_m("drawer", 0)
    half = 0.5 * float(size[0])
    # The handle bar's long axis maps to world +Y for the cabinet's 180 deg yaw.
    ends = np.stack([center + [0.0, half, 0.0], center - [0.0, half, 0.0]])
    return center, ends


def _camera_matrices(
    layouts: list[dict],
    q: np.ndarray,
    *,
    height: float = 0.38,
    pitch: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, dict]:
    cfg = load_policy_camera_config()
    _name, entry = policy_camera_entry(config=cfg)
    mount_pos = np.asarray(entry["pos_xyz"], dtype=float)
    mount_rot = dd.quat_to_matrix(entry["rot_xyzw"])
    l6 = _link_transforms(q)["link6"]
    yaw = np.array([float(lay["robot_yaw"]) for lay in layouts], dtype=float)
    x = np.array([float(lay["robot_pos"][0]) for lay in layouts], dtype=float)
    y = np.array([float(lay["robot_pos"][1]) for lay in layouts], dtype=float)
    cy, sy = np.cos(yaw), np.sin(yaw)
    rz = np.zeros((len(layouts), 3, 3))
    rz[:, 0, 0], rz[:, 0, 1] = cy, -sy
    rz[:, 1, 0], rz[:, 1, 1] = sy, cy
    rz[:, 2, 2] = 1.0
    cp, sp = math.cos(pitch), math.sin(pitch)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    base_rot = rz @ ry[None]
    base_pos = np.stack([x, y, np.full(len(layouts), height)], axis=1)
    wl6_pos = np.einsum("nij,j->ni", base_rot, l6[:3, 3]) + base_pos
    wl6_rot = base_rot @ l6[:3, :3][None]
    cam_pos = wl6_pos + np.einsum("nij,j->ni", wl6_rot, mount_pos)
    cam_rot = wl6_rot @ mount_rot[None]
    optics = {
        "focal_length": float(entry["optics"]["focal_length"]),
        "horizontal_aperture": float(entry["optics"]["horizontal_aperture"]),
        "clipping_range": tuple(float(v) for v in entry["optics"]["clipping_range"]),
        "resolution": int(entry["resolution"]),
    }
    return cam_pos, cam_rot, optics


def _visible(cam_pos: np.ndarray, cam_rot: np.ndarray, point: np.ndarray, optics: dict) -> np.ndarray:
    d = point[None, :] - cam_pos
    xc = np.einsum("ni,ni->n", d, cam_rot[:, :, 0])
    yc = np.einsum("ni,ni->n", d, cam_rot[:, :, 1])
    zc = np.einsum("ni,ni->n", d, cam_rot[:, :, 2])
    res = optics["resolution"]
    focal_px = optics["focal_length"] / optics["horizontal_aperture"] * res
    center = (res - 1) / 2.0
    with np.errstate(divide="ignore", invalid="ignore"):
        u = center + focal_px * xc / zc
        v = center + focal_px * yc / zc
    margin = BORDER_FRACTION * res
    lo, hi = optics["clipping_range"]
    return (
        (zc > 1e-9)
        & (zc >= lo)
        & (zc <= hi)
        & (u >= margin)
        & (u <= res - margin)
        & (v >= margin)
        & (v <= res - margin)
    )


def _visibility_rates(q: np.ndarray) -> dict[str, float]:
    layouts = _layouts()
    center, ends = _handle_points()
    rates = {"centre": 1.0, "end_0": 1.0, "end_1": 1.0, "all": 1.0}
    for height, pitch in (
        (0.38, 0.0),
        (0.38 - HEIGHT_ERROR_M, -PITCH_ERROR_RAD),
        (0.38 - HEIGHT_ERROR_M, PITCH_ERROR_RAD),
        (0.38 + HEIGHT_ERROR_M, -PITCH_ERROR_RAD),
        (0.38 + HEIGHT_ERROR_M, PITCH_ERROR_RAD),
    ):
        cam_pos, cam_rot, optics = _camera_matrices(layouts, q, height=height, pitch=pitch)
        vis_c = _visible(cam_pos, cam_rot, center, optics)
        vis_0 = _visible(cam_pos, cam_rot, ends[0], optics)
        vis_1 = _visible(cam_pos, cam_rot, ends[1], optics)
        rates["centre"] = min(rates["centre"], float(vis_c.mean()))
        rates["end_0"] = min(rates["end_0"], float(vis_0.mean()))
        rates["end_1"] = min(rates["end_1"], float(vis_1.mean()))
        rates["all"] = min(rates["all"], float((vis_c & vis_0 & vis_1).mean()))
    return rates


def test_look_seeds_are_training_type_and_disjoint_from_scene_lists():
    seeds = _seeds()
    assert len(seeds) == LOOK_SEEDS
    banned: set[int] = set()
    for values in scenes.SEED_LISTS.values():
        banned.update(int(v) for v in values)
    assert not (set(seeds) & banned)


def test_drawer_look_pose_keeps_handle_in_view_with_border():
    q = _drawer_look_joints()
    rates = _visibility_rates(q)
    assert rates["centre"] >= MIN_VISIBLE, rates
    assert rates["end_0"] >= MIN_VISIBLE, rates
    assert rates["end_1"] >= MIN_VISIBLE, rates
    assert rates["all"] >= MIN_VISIBLE, rates


def test_skill_start_pose_override_is_separate_from_training_look_poses():
    cfg = load_policy_camera_config()
    assert policy_look_pose_joints("drawer", config=cfg) == cfg["skill_start_poses"]["drawer"]
    assert policy_look_pose_joints("pick", config=cfg) == cfg["look_poses"]["pick"]
    assert cfg["look_poses"]["drawer"] == cfg["look_poses"]["pick"]
    from policy.manipulation.demo_collection import skill_env
    from policy.manipulation.skills.object_lift import expert as expert_mod

    q = _drawer_look_joints()
    assert skill_env.look_pose_joints("drawer") == q.tolist()
    pos, _quat = expert_mod.look_pose_target("drawer")
    fk_pos, _rot = ARM_KIN.forward_kinematics(q)
    np.testing.assert_allclose(pos, fk_pos, atol=1e-5)


def test_drawer_look_pose_limits_margin_and_guard():
    q = _drawer_look_joints()
    robot_cfg = yaml.safe_load(
        (REPO / "policy/locomotion/tasks/whole_body_v1/configs/joint_body_v1.yaml").read_text(encoding="utf-8")
    )
    soft = robot_cfg["robot"]["arm_soft_limits"]
    names = robot_cfg["robot"]["arm_joint_names"]
    margins = []
    for name, value in zip(names, q, strict=True):
        lo, hi = (float(v) for v in soft[name])
        assert lo <= float(value) <= hi, f"{name}={value} outside [{lo}, {hi}]"
        margins.append(min(float(value) - lo, hi - float(value)))
    assert min(margins) >= 0.80, margins
    assert float(q[0]) == 0.0 and float(q[4]) == 0.0 and float(q[5]) == 0.0

    pos, rot = ARM_KIN.forward_kinematics(q)
    quat = dd.matrix_to_quat(rot)
    guard = CommandGuard()
    guard.reset(None, hand_pos=pos, hand_quat=quat)
    guarded_pos, guarded_quat = guard.apply(pos, quat, 0.02)
    assert np.linalg.norm(guarded_pos - pos) <= 1e-6
    assert dd.quat_normalize(guarded_quat) @ dd.quat_normalize(quat) > 1.0 - 1e-9


def test_drawer_look_pose_reachable_by_separate_body_ik():
    from policy.ik.live_ik import LiveBodyIK

    q = _drawer_look_joints()
    pos, rot = ARM_KIN.forward_kinematics(q)
    quat = dd.matrix_to_quat(rot)
    ik = LiveBodyIK(task_config="separate_body_v2", device="cpu")
    ik.reset()
    out = None
    for step in range(6):
        out = ik.solve(pos, quat, 0.0, 0.0, 0.38, arm_mode="reach", measured_arm=q if step == 0 else None)
    assert bool(out["solved"][0]), out
    assert float(out["ik_pos_error"][0]) <= 0.01
    assert float(out["ik_ori_error"][0]) <= 0.05
    arm_err = float(np.max(np.abs(out["arm_joint_pos"][0].numpy() - q)))
    assert arm_err <= 0.01
    assert abs(float(out["body_height"][0]) - 0.38) <= 0.01


def test_drawer_look_pose_clears_cabinet_and_robot():
    q = _drawer_look_joints()
    blocking_cfg = yaml.safe_load(
        (REPO / "policy/locomotion/analysis/arm_lidar_blocking/config.yaml").read_text(encoding="utf-8")
    )
    collision = dd.load_config()["collision"]
    front_x = float(collision["cabinet_front_x_closed_m"])
    arm_cfg = yaml.safe_load(
        (REPO / "policy/locomotion/tasks/arm_aware_v2/configs/arm_aware_v2.yaml").read_text(encoding="utf-8")
    )
    sc = arm_cfg["reachable_pose_set"]["self_collision_filter"]
    trunk_half = np.asarray(sc["trunk_box_size_m"], dtype=float) / 2.0
    trunk_center = np.asarray(sc["trunk_box_center_m"], dtype=float)

    transforms = BLOCKING.link_transforms(
        q,
        ARM_KIN,
        gripper_q={
            "joint7": float(blocking_cfg["gripper"]["joint7_m"]),
            "joint8": float(blocking_cfg["gripper"]["joint8_m"]),
        },
    )
    samples = np.linspace(0.0, 1.0, 11)[:, None]
    base_points = []
    for capsule in blocking_cfg["capsules"]:
        link = capsule["link"]
        if link == "base_link":
            continue
        tf = transforms[link]
        p0 = tf[:3, :3] @ np.asarray(capsule["p0"], dtype=float) + tf[:3, 3]
        p1 = tf[:3, :3] @ np.asarray(capsule["p1"], dtype=float) + tf[:3, 3]
        pts = p0[None, :] * (1.0 - samples) + p1[None, :] * samples
        base_points.append((pts, float(capsule["radius_m"])))

    def _box_distance(pts: np.ndarray, half: np.ndarray, center: np.ndarray) -> np.ndarray:
        delta = np.abs(pts - center) - half
        outside = np.linalg.norm(np.maximum(delta, 0.0), axis=-1)
        inside = np.minimum(np.max(delta, axis=-1), 0.0)
        return outside + inside

    for pts, radius in base_points:
        assert float(np.min(_box_distance(pts, trunk_half, trunk_center))) - radius > 0.0

    layouts = _layouts()
    for lay in layouts:
        yaw = float(lay["robot_yaw"])
        cy, sy = math.cos(yaw), math.sin(yaw)
        rot_z = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
        base_pos = np.array([float(lay["robot_pos"][0]), float(lay["robot_pos"][1]), 0.38])
        for pts, radius in base_points:
            world = pts @ rot_z.T + base_pos
            assert float(world[:, 0].max()) + radius < front_x - 0.01
