"""Arm gravity feed-forward from joint angles and base orientation.

Pure torch. The robot-config switch lives in ``common.cerberus_description.go2_arx5_spec``;
this module holds the model (URDF arm link masses/CoM, gripper included) and the apply helper.
Payload mass is not known here and is never compensated by the env feed-forward.
All per-step constants are cached once per (urdf, device, dtype).
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import torch

from common.cerberus_description import go2_arx5_spec as robot_spec
from common.cerberus_description.go2_arx5_spec import (
    ARX5_ARM_JOINTS,
    GRIPPER_JOINT_NAMES,
    ArmGravityCompensationCfg,
    arm_gravity_compensation_enabled,
)

REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_URDF = REPO_ROOT / "data/assets/go2_arx5/urdf/go2_arx5.urdf"


def _rpy_np(roll: float, pitch: float, yaw: float):
    import math

    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = ((1.0, 0.0, 0.0), (0.0, cr, -sr), (0.0, sr, cr))
    ry = ((cp, 0.0, sp), (0.0, 1.0, 0.0), (-sp, 0.0, cp))
    rz = ((cy, -sy, 0.0), (sy, cy, 0.0), (0.0, 0.0, 1.0))
    return _matmul3(_matmul3(rz, ry), rx)


def _matmul3(a, b):
    return tuple(
        tuple(sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)) for i in range(3)
    )


def _matvec3(a, v):
    return tuple(sum(a[i][k] * v[k] for k in range(3)) for i in range(3))


def _mat_add3(a, b):
    return tuple(tuple(a[i][j] + b[i][j] for j in range(3)) for i in range(3))


@lru_cache(maxsize=8)
def _parse_arm(urdf_path: str) -> dict:
    root = ET.parse(urdf_path).getroot()
    joints = {}
    for j in root.findall("joint"):
        origin = j.find("origin")
        xyz = tuple(float(v) for v in (origin.get("xyz", "0 0 0") if origin is not None else "0 0 0").split())
        rpy = tuple(float(v) for v in (origin.get("rpy", "0 0 0") if origin is not None else "0 0 0").split())
        axis_el = j.find("axis")
        axis = tuple(float(v) for v in axis_el.get("xyz").split()) if axis_el is not None else (0.0, 0.0, 1.0)
        joints[j.get("name")] = {
            "name": j.get("name"),
            "type": j.get("type"),
            "parent": j.find("parent").get("link"),
            "child": j.find("child").get("link"),
            "xyz": xyz,
            "rpy": rpy,
            "axis": axis,
        }
    links = {}
    for l in root.findall("link"):
        inertial = l.find("inertial")
        mass = 0.0
        com = (0.0, 0.0, 0.0)
        if inertial is not None:
            mass_el = inertial.find("mass")
            mass = float(mass_el.get("value")) if mass_el is not None else 0.0
            origin = inertial.find("origin")
            if origin is not None and origin.get("xyz"):
                com = tuple(float(v) for v in origin.get("xyz").split())
        links[l.get("name")] = {"mass": mass, "com": com}
    children: dict[str, list[dict]] = {}
    for joint in joints.values():
        children.setdefault(joint["parent"], []).append(joint)
    mount = next(
        j for j in children.get("base", []) if j["type"] == "fixed" and j["child"] == "base_link"
    )
    for name in (*ARX5_ARM_JOINTS, *GRIPPER_JOINT_NAMES):
        if name not in joints:
            raise ValueError(f"URDF {urdf_path} is missing arm joint {name!r}")
    return {"joints": joints, "links": links, "children": children, "mount": mount}


def _fixed_merge(parsed: dict, link_name: str) -> tuple[float, tuple[float, float, float], list[tuple[str, tuple]]]:
    """Merge fixed descendants into ``link_name``: total mass, weighted CoM, and fixed link frames."""
    links = parsed["links"]
    children = parsed["children"]
    mass = float(links[link_name]["mass"])
    com = tuple(float(v) for v in links[link_name]["com"])
    weighted = tuple(mass * c for c in com)
    fixed_links = []
    stack = [(((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)), (0.0, 0.0, 0.0), link_name)]
    while stack:
        frame_r, frame_t, parent = stack.pop()
        for joint in children.get(parent, []):
            if joint["type"] != "fixed":
                continue
            if any(child["type"] != "fixed" for child in children.get(joint["child"], [])):
                raise ValueError(f"fixed link {joint['child']!r} has a moving child; not supported")
            origin_r = _rpy_np(*joint["rpy"])
            origin_t = joint["xyz"]
            new_r = _matmul3(frame_r, origin_r)
            new_t = tuple(a + b for a, b in zip(frame_t, _matvec3(frame_r, origin_t)))
            child = joint["child"]
            child_link = links[child]
            m = float(child_link["mass"])
            com_child = tuple(float(v) for v in child_link["com"])
            com_in_link = tuple(a + b for a, b in zip(new_t, _matvec3(new_r, com_child)))
            mass += m
            weighted = tuple(w + m * c for w, c in zip(weighted, com_in_link))
            fixed_links.append((child, (new_r, new_t)))
            stack.append((new_r, new_t, child))
    merged_com = tuple(w / mass for w in weighted) if mass > 0.0 else (0.0, 0.0, 0.0)
    return mass, merged_com, fixed_links


def _compose_fixed_chain(parsed: dict, start_link: str, target_link: str):
    """Frame (R, t) of ``target_link`` in ``start_link`` frame along fixed joints."""
    children = parsed["children"]
    stack = [(((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)), (0.0, 0.0, 0.0), start_link)]
    while stack:
        frame_r, frame_t, link_name = stack.pop()
        for joint in children.get(link_name, []):
            if joint["type"] != "fixed":
                continue
            origin_r = _rpy_np(*joint["rpy"])
            origin_t = joint["xyz"]
            new_r = _matmul3(frame_r, origin_r)
            new_t = tuple(a + b for a, b in zip(frame_t, _matvec3(frame_r, origin_t)))
            if joint["child"] == target_link:
                return new_r, new_t
            stack.append((new_r, new_t, joint["child"]))
    raise ValueError(f"no fixed path from {start_link!r} to {target_link!r}")


@dataclass(frozen=True)
class _JointStep:
    name: str
    revolute: bool
    arm_joint: bool
    finger_index: int
    q_index: int
    parent_link: int  # index into [base, link produced by each earlier step]
    origin_r: torch.Tensor
    origin_t: torch.Tensor
    axis: torch.Tensor
    k: torch.Tensor | None
    k2: torch.Tensor | None
    link_mass: float
    link_com: torch.Tensor
    desc_indices: torch.Tensor | None = None


@dataclass(frozen=True)
class _CompiledArm:
    steps: tuple[_JointStep, ...]
    desc_masses: tuple[torch.Tensor, ...]
    effort_limits: torch.Tensor
    tcp_link_index: int  # index in link frame list (0=base, k=link after step k-1)
    tcp_offset: torch.Tensor
    eye: torch.Tensor
    zero3: torch.Tensor
    zero_finger: torch.Tensor


def _to_tensor(values, dtype, device):
    return torch.tensor(values, dtype=dtype, device=device)


def _skew(axis, dtype, device):
    x, y, z = axis
    return _to_tensor(((0.0, -z, y), (z, 0.0, -x), (-y, x, 0.0)), dtype, device)


@lru_cache(maxsize=16)
def _compiled_model(urdf_path: str, device_str: str, dtype_str: str) -> _CompiledArm:
    dtype = getattr(torch, dtype_str.split(".")[-1])
    device = torch.device(device_str)
    parsed = _parse_arm(urdf_path)
    joints = parsed["joints"]
    links = parsed["links"]
    mount = parsed["mount"]

    moving = [joints[name] for name in ARX5_ARM_JOINTS] + [joints[name] for name in GRIPPER_JOINT_NAMES]
    link_to_step: dict[str, int] = {joint["child"]: i for i, joint in enumerate(moving)}
    mount_r = _rpy_np(*mount["rpy"])
    mount_t = tuple(float(v) for v in mount["xyz"])
    steps = []
    for step_index, joint in enumerate(moving):
        if joint["parent"] == "base_link" and step_index == 0:
            parent_link = -1
            origin_r = _matmul3(mount_r, _rpy_np(*joint["rpy"]))
            rel_t = _matvec3(mount_r, joint["xyz"])
            origin_t = tuple(a + b for a, b in zip(mount_t, rel_t))
        else:
            if joint["parent"] not in link_to_step:
                raise ValueError(f"arm joint {joint['name']!r} parent {joint['parent']!r} is not on the arm chain")
            parent_link = link_to_step[joint["parent"]]
            origin_r = _rpy_np(*joint["rpy"])
            origin_t = joint["xyz"]
        revolute = joint["type"] == "revolute"
        mass, com, fixed_links = _fixed_merge(parsed, joint["child"])
        if (joint["name"] in (moving[-2]["name"], moving[-1]["name"])) and fixed_links:
            raise ValueError(f"fixed link under finger joint {joint['name']!r}")
        axis = joint["axis"]
        norm = sum(v * v for v in axis) ** 0.5
        axis = tuple(v / norm for v in axis)
        k = _skew(axis, dtype, device) if revolute else None
        k2 = (k @ k) if k is not None else None
        origin_r_t = _to_tensor(origin_r, dtype, device)
        origin_t_t = _to_tensor(origin_t, dtype, device)
        axis_t = _to_tensor(axis, dtype, device)
        com_t = _to_tensor(com, dtype, device)
        is_arm = step_index < len(ARX5_ARM_JOINTS)
        desc_indices = None
        if is_arm:
            desc_indices = torch.arange(step_index, len(moving), dtype=torch.long, device=device)
        steps.append(
            _JointStep(
                name=joint["name"],
                revolute=revolute,
                arm_joint=is_arm,
                finger_index=step_index - len(ARX5_ARM_JOINTS),
                q_index=step_index if is_arm else step_index - len(ARX5_ARM_JOINTS),
                parent_link=parent_link,
                origin_r=origin_r_t,
                origin_t=origin_t_t,
                axis=axis_t,
                k=k,
                k2=k2,
                link_mass=mass,
                link_com=com_t,
                desc_indices=desc_indices,
            )
        )
    # tcp fixed offset from the moving link it is attached to
    link6_name = moving[len(ARX5_ARM_JOINTS) - 1]["child"]
    _, tcp_t = _compose_fixed_chain(parsed, link6_name, "eef_link")
    tcp_link_index = link_to_step[link6_name] + 1  # link frame list has base at 0
    desc_masses = tuple(
        _to_tensor([steps[k].link_mass for k in range(j, len(moving))], dtype, device)
        for j in range(len(ARX5_ARM_JOINTS))
    )
    effort_limits = _to_tensor(
        [robot_spec.ARX5_ACTUATOR_GAINS[name].effort_limit for name in ARX5_ARM_JOINTS],
        dtype,
        device,
    )
    return _CompiledArm(
        steps=tuple(steps),
        desc_masses=desc_masses,
        effort_limits=effort_limits,
        tcp_link_index=tcp_link_index,
        tcp_offset=_to_tensor(tcp_t, dtype, device),
        eye=_to_tensor(((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)), dtype, device),
        zero3=_to_tensor((0.0, 0.0, 0.0), dtype, device),
        zero_finger=_to_tensor(((0.0, 0.0),), dtype, device),
    )


def _prepare_inputs(arm_q: torch.Tensor, finger_q: torch.Tensor | None, base_quat: torch.Tensor):
    if arm_q.ndim != 2 or arm_q.shape[1] != len(ARX5_ARM_JOINTS):
        raise ValueError(f"arm_q must be (N,{len(ARX5_ARM_JOINTS)}), got {tuple(arm_q.shape)}")
    n = arm_q.shape[0]
    dtype, device = arm_q.dtype, arm_q.device
    quat = base_quat.to(device=device, dtype=dtype)
    if quat.ndim == 1:
        quat = quat.unsqueeze(0)
    if quat.shape[0] == 1 and n > 1:
        quat = quat.expand(n, -1)
    if quat.shape[0] != n:
        raise ValueError(f"base_quat has {quat.shape[0]} rows for {n} envs")
    if finger_q is None:
        fingers = None
    else:
        fingers = finger_q.to(device=device, dtype=dtype)
        if fingers.ndim == 1:
            fingers = fingers.unsqueeze(0)
        if fingers.shape[0] == 1 and n > 1:
            fingers = fingers.expand(n, -1)
        if fingers.shape != (n, len(GRIPPER_JOINT_NAMES)):
            raise ValueError(f"finger_q must be (N,{len(GRIPPER_JOINT_NAMES)}), got {tuple(fingers.shape)}")
    return quat, fingers


def _gravity_in_base(quat: torch.Tensor, gravity: float) -> torch.Tensor:
    # R_wb^T @ [0, 0, -g] is -g times the third row of R_wb; no full rotation matrix needed.
    q = quat / torch.linalg.norm(quat, dim=-1, keepdim=True).clamp_min(1e-12)
    x, y, z, w = q.unbind(dim=-1)
    gx = 2.0 * (x * z - w * y)
    gy = 2.0 * (y * z + w * x)
    gz = 1.0 - 2.0 * (x * x + y * y)
    return torch.stack((gx, gy, gz), dim=-1) * (-float(gravity))


def _kinematics_and_torques(
    model: _CompiledArm,
    arm_q: torch.Tensor,
    finger_q: torch.Tensor | None,
    quat: torch.Tensor,
    gravity: float,
    payload_kg: float = 0.0,
    clip_share: float | None = None,
) -> torch.Tensor:
    n = arm_q.shape[0]
    fingers = model.zero_finger.expand(n, len(GRIPPER_JOINT_NAMES)) if finger_q is None else finger_q
    link_rot = [model.eye.expand(n, 3, 3)]
    link_pos = [model.zero3.expand(n, 3)]
    joint_origin = []
    joint_axis = []
    link_com_pos = []
    for step in model.steps:
        parent_rot = link_rot[step.parent_link + 1]
        parent_pos = link_pos[step.parent_link + 1]
        rot = parent_rot @ step.origin_r
        pos = parent_pos + (parent_rot @ step.origin_t)
        q = arm_q[:, step.q_index] if step.arm_joint else fingers[:, step.finger_index]
        if step.revolute:
            if step.arm_joint:
                joint_origin.append(pos)
                joint_axis.append(rot @ step.axis)
            angle = q
            sin_q = torch.sin(angle).unsqueeze(-1).unsqueeze(-1)
            cos1_q = (1.0 - torch.cos(angle)).unsqueeze(-1).unsqueeze(-1)
            link_r = rot @ (model.eye + sin_q * step.k + cos1_q * step.k2)
            link_p = pos
        else:
            axis_world = rot @ step.axis
            link_r = rot
            link_p = pos + axis_world * q.unsqueeze(-1)
        link_rot.append(link_r)
        link_pos.append(link_p)
        link_com_pos.append(link_p + (link_r @ step.link_com))
    link_positions = torch.stack(link_com_pos, dim=1)
    g_b = _gravity_in_base(quat, gravity)
    torques = []
    for j in range(len(ARX5_ARM_JOINTS)):
        origin = joint_origin[j]
        axis = joint_axis[j]
        p = link_positions.index_select(1, model.steps[j].desc_indices)
        r = p - origin.unsqueeze(1)
        cross = torch.linalg.cross(axis.unsqueeze(1), r, dim=-1)
        tau = -(model.desc_masses[j] * (g_b.unsqueeze(1) * cross).sum(dim=-1)).sum(dim=-1)
        torques.append(tau)
    tau_all = torch.stack(torques, dim=-1)
    if payload_kg:
        tcp_rot = link_rot[model.tcp_link_index]
        tcp_pos = link_pos[model.tcp_link_index] + (tcp_rot @ model.tcp_offset)
        payload_taus = []
        for j in range(len(ARX5_ARM_JOINTS)):
            origin = joint_origin[j]
            axis = joint_axis[j]
            r = tcp_pos - origin
            cross = torch.linalg.cross(axis, r, dim=-1)
            payload_taus.append(-float(payload_kg) * (g_b * cross).sum(dim=-1))
        tau_all = tau_all + torch.stack(payload_taus, dim=-1)
    if clip_share is not None:
        limit = model.effort_limits * float(clip_share)
        tau_all = tau_all.clamp(min=-limit, max=limit)
    return tau_all


def _hand_position_from_links(model: _CompiledArm, link_rot, link_pos) -> torch.Tensor:
    return link_pos[model.tcp_link_index] + (link_rot[model.tcp_link_index] @ model.tcp_offset)


def _fk_positions(model: _CompiledArm, arm_q: torch.Tensor, finger_q: torch.Tensor | None):
    n = arm_q.shape[0]
    fingers = model.zero_finger.expand(n, len(GRIPPER_JOINT_NAMES)) if finger_q is None else finger_q
    link_rot = [model.eye.expand(n, 3, 3)]
    link_pos = [model.zero3.expand(n, 3)]
    for step in model.steps:
        parent_rot = link_rot[step.parent_link + 1]
        parent_pos = link_pos[step.parent_link + 1]
        rot = parent_rot @ step.origin_r
        pos = parent_pos + (parent_rot @ step.origin_t)
        q = arm_q[:, step.q_index] if step.arm_joint else fingers[:, step.finger_index]
        if step.revolute:
            sin_q = torch.sin(q).unsqueeze(-1).unsqueeze(-1)
            cos1_q = (1.0 - torch.cos(q)).unsqueeze(-1).unsqueeze(-1)
            link_r = rot @ (model.eye + sin_q * step.k + cos1_q * step.k2)
            link_p = pos
        else:
            link_r = rot
            link_p = pos + (rot @ step.axis) * q.unsqueeze(-1)
        link_rot.append(link_r)
        link_pos.append(link_p)
    return link_rot, link_pos


def arm_gravity_torques(
    arm_q: torch.Tensor,
    finger_q: torch.Tensor | None,
    base_quat: torch.Tensor,
    *,
    cfg: ArmGravityCompensationCfg | None = None,
    urdf_path: str | Path = DEFAULT_URDF,
) -> torch.Tensor:
    """Feed-forward arm joint torques (N, 6) in ARX5_ARM_JOINTS order, xyzw base quaternion, no payload."""
    active = robot_spec.ARM_GRAVITY_COMPENSATION if cfg is None else cfg
    arm_gravity_compensation_enabled(active)
    quat, fingers = _prepare_inputs(arm_q, finger_q, base_quat)
    model = _compiled_model(str(Path(urdf_path).resolve()), str(arm_q.device), str(arm_q.dtype))
    return _kinematics_and_torques(
        model, arm_q, fingers, quat, active.gravity_m_s2, payload_kg=0.0, clip_share=active.torque_share_max
    )


def arm_hand_position(
    arm_q: torch.Tensor,
    finger_q: torch.Tensor | None = None,
    *,
    urdf_path: str | Path = DEFAULT_URDF,
) -> torch.Tensor:
    """TCP position (N, 3) in the Go2 base frame for FK checks; no gravity or clipping."""
    if arm_q.ndim != 2 or arm_q.shape[1] != len(ARX5_ARM_JOINTS):
        raise ValueError(f"arm_q must be (N,{len(ARX5_ARM_JOINTS)}), got {tuple(arm_q.shape)}")
    model = _compiled_model(str(Path(urdf_path).resolve()), str(arm_q.device), str(arm_q.dtype))
    fingers = None
    if finger_q is not None:
        fingers = finger_q.to(device=arm_q.device, dtype=arm_q.dtype)
        if fingers.ndim == 1:
            fingers = fingers.unsqueeze(0)
        if fingers.shape[0] == 1 and arm_q.shape[0] > 1:
            fingers = fingers.expand(arm_q.shape[0], -1)
    link_rot, link_pos = _fk_positions(model, arm_q, fingers)
    return _hand_position_from_links(model, link_rot, link_pos)


def arm_point_load_torques(
    arm_q: torch.Tensor,
    finger_q: torch.Tensor | None,
    base_quat: torch.Tensor,
    payload_kg: float,
    *,
    urdf_path: str | Path = DEFAULT_URDF,
) -> torch.Tensor:
    """Unclipped holding torque for arm links plus a point payload at the TCP (checks/analysis only)."""
    quat, fingers = _prepare_inputs(arm_q, finger_q, base_quat)
    model = _compiled_model(str(Path(urdf_path).resolve()), str(arm_q.device), str(arm_q.dtype))
    return _kinematics_and_torques(
        model, arm_q, fingers, quat, robot_spec.ARM_GRAVITY_COMPENSATION.gravity_m_s2,
        payload_kg=float(payload_kg), clip_share=None,
    )


def _as_tensor(value):
    proxy = getattr(value, "torch", None)
    if proxy is not None and not callable(proxy):
        return proxy
    return value


@lru_cache(maxsize=16)
def _finger_ids(joint_names: tuple[str, ...], device_str: str) -> torch.Tensor:
    ids = [joint_names.index(name) for name in GRIPPER_JOINT_NAMES if name in joint_names]
    return torch.tensor(ids, dtype=torch.long, device=torch.device(device_str))


def has_effort_writer(robot) -> bool:
    target_command = getattr(getattr(robot, "actuators", None), "target_command", None)
    return bool(
        (target_command is not None and hasattr(target_command, "set_effort_index"))
        or hasattr(robot, "set_joint_effort_target")
        or hasattr(robot, "set_joint_effort_target_index")
    )


def _write_effort_targets(robot, target: torch.Tensor, joint_ids: torch.Tensor, env_ids=None) -> None:
    target_command = getattr(getattr(robot, "actuators", None), "target_command", None)
    if target_command is not None and hasattr(target_command, "set_effort_index"):
        target_command.set_effort_index(value=target, joint_ids=joint_ids, env_ids=env_ids)
    elif hasattr(robot, "set_joint_effort_target"):
        robot.set_joint_effort_target(target, joint_ids=joint_ids, env_ids=env_ids)
    elif hasattr(robot, "set_joint_effort_target_index"):
        robot.set_joint_effort_target_index(target=target, joint_ids=joint_ids, env_ids=env_ids)
    else:
        raise AttributeError(
            "robot has no actuator effort target writer (actuators.target_command.set_effort_index "
            "or set_joint_effort_target)"
        )


def apply_arm_gravity_compensation(
    robot,
    arm_joint_ids: Sequence[int] | torch.Tensor,
    *,
    env_ids: torch.Tensor | None = None,
    cfg: ArmGravityCompensationCfg | None = None,
    urdf_path: str | Path = DEFAULT_URDF,
) -> None:
    """Write the arm gravity feed-forward efforts after joint position targets are set.

    Call once per physics step after the arm position targets are written and before
    ``write_data_to_sim``. No-op when the robot-config switch is off.
    """
    active = robot_spec.ARM_GRAVITY_COMPENSATION if cfg is None else cfg
    if not arm_gravity_compensation_enabled(active):
        return
    joint_pos = _as_tensor(robot.data.joint_pos)
    quat = _as_tensor(robot.data.root_quat_w)
    if torch.is_tensor(arm_joint_ids):
        ids = arm_joint_ids.to(device=joint_pos.device, dtype=torch.long)
    else:
        ids = torch.tensor(list(arm_joint_ids), dtype=torch.long, device=joint_pos.device)
    rows = env_ids.to(device=joint_pos.device, dtype=torch.long) if env_ids is not None else None
    q_all = joint_pos if rows is None else joint_pos[rows]
    q_arm = q_all[:, ids].to(torch.float32)
    base_quat = quat if rows is None else quat[rows]
    joint_names = tuple(str(n) for n in robot.joint_names)
    finger_ids = _finger_ids(joint_names, str(joint_pos.device))
    finger_q = q_all[:, finger_ids].to(torch.float32) if finger_ids.numel() == len(GRIPPER_JOINT_NAMES) else None
    tau = arm_gravity_torques(q_arm, finger_q, base_quat, cfg=active, urdf_path=urdf_path)
    _write_effort_targets(robot, tau, ids, None if rows is None else rows)


def clear_arm_gravity_compensation(
    robot,
    arm_joint_ids: Sequence[int] | torch.Tensor,
    *,
    env_ids: torch.Tensor | None = None,
) -> None:
    """Zero the arm effort targets for ``env_ids`` (all envs when None)."""
    joint_pos = _as_tensor(robot.data.joint_pos)
    if torch.is_tensor(arm_joint_ids):
        ids = arm_joint_ids.to(device=joint_pos.device, dtype=torch.long)
    else:
        ids = torch.tensor(list(arm_joint_ids), dtype=torch.long, device=joint_pos.device)
    n = joint_pos.shape[0] if env_ids is None else int(env_ids.numel())
    zeros = torch.zeros((n, ids.numel()), dtype=torch.float32, device=joint_pos.device)
    _write_effort_targets(robot, zeros, ids, env_ids)


def effort_target_values(
    robot,
    arm_joint_ids: Sequence[int] | torch.Tensor,
    *,
    env_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Current arm effort command buffer for checks (Lab 3.0 target_command.effort)."""
    target_command = getattr(getattr(robot, "actuators", None), "target_command", None)
    if target_command is None or not hasattr(target_command, "effort"):
        raise AttributeError("robot has no actuators.target_command.effort buffer")
    effort = _as_tensor(target_command.effort)
    if torch.is_tensor(arm_joint_ids):
        ids = arm_joint_ids.to(device=effort.device, dtype=torch.long)
    else:
        ids = torch.tensor(list(arm_joint_ids), dtype=torch.long, device=effort.device)
    values = effort if env_ids is None else effort[env_ids.to(device=effort.device, dtype=torch.long)]
    return values[:, ids]


__all__ = [
    "DEFAULT_URDF",
    "apply_arm_gravity_compensation",
    "arm_gravity_torques",
    "arm_hand_position",
    "arm_point_load_torques",
    "clear_arm_gravity_compensation",
    "effort_target_values",
    "has_effort_writer",
]
