"""Batched static-hold check for a legged robot with an arm.

Robot geometry, masses and torque limits come from the URDF and the robot-facts yaml; feet are planted at the
yaml stance. Contact forces are vertical and statically indeterminate for four feet: the rule is the
minimum-norm non-negative solution of the three equilibrium equations (active-set over foot subsets).
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path

import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[4]
_DT = torch.float64
_DEFAULT_FACTS = "policy/locomotion/tasks/whole_body_v1/configs/hold_facts_go2_arx5.yaml"
_DEFAULT_ROBOT_FACTS = "policy/locomotion/tasks/whole_body_v1/configs/robot_facts_go2_arx5.yaml"
_DEFAULT_URDF = "data/assets/go2_arx5/urdf/go2_arx5.urdf"
_CAPSULE_SAMPLES = 5


def _rpy_matrix(roll: torch.Tensor, pitch: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    cr, sr = torch.cos(roll), torch.sin(roll)
    cp, sp = torch.cos(pitch), torch.sin(pitch)
    cy, sy = torch.cos(yaw), torch.sin(yaw)
    one, zero = torch.ones_like(roll), torch.zeros_like(roll)
    rx = torch.stack(
        [torch.stack([one, zero, zero], -1), torch.stack([zero, cr, -sr], -1), torch.stack([zero, sr, cr], -1)], -2
    )
    ry = torch.stack(
        [torch.stack([cp, zero, sp], -1), torch.stack([zero, one, zero], -1), torch.stack([-sp, zero, cp], -1)], -2
    )
    rz = torch.stack(
        [torch.stack([cy, -sy, zero], -1), torch.stack([sy, cy, zero], -1), torch.stack([zero, zero, one], -1)], -2
    )
    return rz @ ry @ rx


def _axis_angle(axis: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    a = axis / torch.linalg.norm(axis, dim=-1, keepdim=True).clamp_min(1e-12)
    x, y, z = a[..., 0], a[..., 1], a[..., 2]
    c, s = torch.cos(angle), torch.sin(angle)
    c1 = 1.0 - c
    zero = torch.zeros_like(c)
    return torch.stack(
        [
            torch.stack([x * x * c1 + c, x * y * c1 - z * s, x * z * c1 + y * s], -1),
            torch.stack([y * x * c1 + z * s, y * y * c1 + c, y * z * c1 - x * s], -1),
            torch.stack([z * x * c1 - y * s, z * y * c1 + x * s, z * z * c1 + c], -1),
        ],
        -2,
    )


def _compose(rot: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    t = torch.zeros(rot.shape[:-2] + (4, 4), dtype=rot.dtype, device=rot.device)
    t[..., :3, :3] = rot
    t[..., :3, 3] = pos
    t[..., 3, 3] = 1.0
    return t


def _parse_urdf(path: Path):
    root = ET.parse(path).getroot()
    joints = {}
    for j in root.findall("joint"):
        origin = j.find("origin")
        xyz = tuple(float(v) for v in (origin.get("xyz", "0 0 0") if origin is not None else "0 0 0").split())
        rpy = tuple(float(v) for v in (origin.get("rpy", "0 0 0") if origin is not None else "0 0 0").split())
        axis_el = j.find("axis")
        axis = tuple(float(v) for v in axis_el.get("xyz").split()) if axis_el is not None else (0.0, 0.0, 1.0)
        limit = j.find("limit")
        joints[j.get("name")] = {
            "name": j.get("name"),
            "type": j.get("type"),
            "parent": j.find("parent").get("link"),
            "child": j.find("child").get("link"),
            "xyz": xyz,
            "rpy": rpy,
            "axis": axis,
            "effort": float(limit.get("effort")) if limit is not None and limit.get("effort") else None,
            "lower": float(limit.get("lower")) if limit is not None and limit.get("lower") else None,
            "upper": float(limit.get("upper")) if limit is not None and limit.get("upper") else None,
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
        box_size = None
        box_origin = (0.0, 0.0, 0.0)
        collision = l.find("collision")
        if collision is not None:
            box = collision.find("geometry/box")
            if box is not None:
                box_size = tuple(float(v) for v in box.get("size").split())
                origin = collision.find("origin")
                if origin is not None and origin.get("xyz"):
                    box_origin = tuple(float(v) for v in origin.get("xyz").split())
        links[l.get("name")] = {"mass": mass, "com": com, "box_size": box_size, "box_origin": box_origin}
    return joints, links


def _load_yaml(path: Path) -> Mapping:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


class _RobotModel:
    """Parsed URDF + facts: chains, masses, limits, planted feet and collision proxies."""

    def __init__(self, facts_path: Path, urdf_path: Path, robot_facts_path: Path):
        hold_facts = _load_yaml(facts_path)
        robot_facts = _load_yaml(robot_facts_path)
        self.facts = {**robot_facts, **hold_facts}
        self.joints, self.links = _parse_urdf(urdf_path)
        self.gravity = float(self.facts.get("gravity_m_s2", 9.81))
        self.leg_torque_limit = float(self.facts["actuators"]["leg_torque_limit_nm"])
        self.hold = dict(self.facts["hold"])
        self.feet = torch.tensor([leg["planted_foot"] for leg in self.facts["legs"]], dtype=_DT)
        self.legs = []
        children = {}
        for joint in self.joints.values():
            children.setdefault(joint["parent"], []).append(joint)
        for leg in self.facts["legs"]:
            hip = next(
                j
                for j in children.get("base", [])
                if j["type"] == "revolute"
                and max(abs(a - b) for a, b in zip(j["xyz"], leg["hip_origin"])) < 1e-6
            )
            thigh = next(j for j in children[hip["child"]] if j["type"] == "revolute")
            calf = next(j for j in children[thigh["child"]] if j["type"] == "revolute")
            foot = next(j for j in children[calf["child"]] if j["type"] == "fixed")
            self.legs.append(
                {
                    "params": leg,
                    "joints": [hip, thigh, calf, foot],
                    "links": [hip["child"], thigh["child"], calf["child"], foot["child"]],
                }
            )
        arm_mount = next(j for j in children["base"] if j["type"] == "fixed")
        arm_chain = [arm_mount]
        arm_joints = []
        current = arm_mount["child"]
        while True:
            revolute = [j for j in children.get(current, []) if j["type"] == "revolute"]
            if not revolute:
                break
            joint = revolute[0]
            arm_chain.append(joint)
            arm_joints.append(joint)
            current = joint["child"]
        self.arm_chain = arm_chain
        self.arm_joints = arm_joints
        self.arm_joint_names = [j["name"] for j in arm_joints]
        self.arm_links = [arm_mount["child"]] + [j["child"] for j in arm_joints]
        link6 = arm_joints[-1]["child"]
        self.arm_extra = [j for j in children.get(link6, []) if j["type"] in ("prismatic", "fixed")]
        self.arm_links += [j["child"] for j in self.arm_extra]
        self.tcp_link = next(j["child"] for j in self.arm_extra if j["type"] == "fixed")
        self.arm_torque_limits = torch.tensor([float(j["effort"]) for j in arm_joints], dtype=_DT)
        self.finger_links = {j["child"] for j in self.arm_extra if j["type"] == "prismatic"}
        self.base_link = "base"
        self.trunk_box = self.links[self.base_link]
        self.excluded_links = {str(v) for v in self.facts.get("collision", {}).get("excluded_links", ())}
        capsule_path = self.facts.get("collision", {}).get("capsule_config_path")
        self.capsules = []
        if capsule_path:
            capsule_path = Path(capsule_path)
            if not capsule_path.is_absolute():
                capsule_path = REPO_ROOT / capsule_path
            capsule_cfg = _load_yaml(capsule_path)
            alphas = torch.linspace(0.0, 1.0, _CAPSULE_SAMPLES, dtype=_DT)
            for cap in capsule_cfg["capsules"]:
                p0 = torch.tensor(cap["p0"], dtype=_DT)
                p1 = torch.tensor(cap["p1"], dtype=_DT)
                pts = p0.unsqueeze(0) * (1.0 - alphas.unsqueeze(-1)) + p1.unsqueeze(0) * alphas.unsqueeze(-1)
                self.capsules.append((str(cap["link"]), pts, float(cap["radius_m"])))
        # CCW hull order of the four planted feet around their centroid.
        xy = self.feet[:, :2]
        center = xy.mean(dim=0)
        angle = torch.atan2(xy[:, 1] - center[1], xy[:, 0] - center[0])
        self.support_order = torch.argsort(angle)
        self._pinv_cache = {}

    def chain_fk(self, chain, q_by_joint, n: int):
        rot = torch.eye(3, dtype=_DT).expand(n, 3, 3).clone()
        pos = torch.zeros((n, 3), dtype=_DT)
        link_t = {}
        joint_frames = {}
        for joint in chain:
            origin_r = _rpy_matrix(
                torch.full((n,), joint["rpy"][0], dtype=_DT),
                torch.full((n,), joint["rpy"][1], dtype=_DT),
                torch.full((n,), joint["rpy"][2], dtype=_DT),
            )
            origin_t = torch.tensor(joint["xyz"], dtype=_DT).expand(n, 3)
            pos = pos + (rot @ origin_t.unsqueeze(-1)).squeeze(-1)
            rot = rot @ origin_r
            if joint["type"] == "revolute":
                axis_local = torch.tensor(joint["axis"], dtype=_DT)
                axis_base = rot @ axis_local
                joint_frames[joint["name"]] = (pos.clone(), axis_base)
                rot = rot @ _axis_angle(axis_local.expand(n, 3), q_by_joint[joint["name"]])
            elif joint["type"] == "prismatic":
                q = q_by_joint.get(joint["name"])
                if q is not None:
                    axis_local = torch.tensor(joint["axis"], dtype=_DT)
                    pos = pos + (rot @ (axis_local.unsqueeze(0) * q.unsqueeze(-1)).unsqueeze(-1)).squeeze(-1)
            link_t[joint["child"]] = (rot, pos)
        return link_t, joint_frames

    def contact_forces(self, com_xy: torch.Tensor, weight: torch.Tensor):
        """Minimum-norm non-negative vertical foot forces for the three equilibrium equations."""
        n = com_xy.shape[0]
        feet = self.feet
        a = torch.stack(
            [torch.ones(4, dtype=_DT), feet[:, 0], feet[:, 1]], dim=0
        )  # (3,4)
        b = torch.stack([weight, weight * com_xy[:, 0], weight * com_xy[:, 1]], dim=-1)  # (N,3)
        tol = 1e-6 * weight.clamp_min(1.0)
        best_f = torch.zeros((n, 4), dtype=_DT)
        best_norm = torch.full((n,), float("inf"), dtype=_DT)
        best_res = torch.full((n,), float("inf"), dtype=_DT)
        found = torch.zeros(n, dtype=torch.bool)
        subsets = [tuple(range(4))]
        for k in (1, 2, 3):
            for mask in range(1, 16):
                idx = tuple(i for i in range(4) if mask & (1 << i))
                if len(idx) == k:
                    subsets.append(idx)
        for subset in subsets:
            a_s = a[:, list(subset)]
            pinv = torch.linalg.pinv(a_s)  # (k,3)
            f_s = b @ pinv.T  # (N,k)
            res = torch.linalg.norm((a_s @ f_s.unsqueeze(-1)).squeeze(-1) - b, dim=-1)
            exact = (f_s >= -tol.unsqueeze(-1)).all(dim=-1) & (res <= tol)
            norm = (f_s * f_s).sum(dim=-1)
            better = exact & (~found | (norm < best_norm))
            if bool(better.any()):
                f_full = torch.zeros((n, 4), dtype=_DT)
                f_full[:, list(subset)] = f_s
                best_f = torch.where(better.unsqueeze(-1), f_full, best_f)
                best_norm = torch.where(better, norm, best_norm)
                best_res = torch.where(better, res, best_res)
                found = found | better
            # Fallback for poses outside the support polygon: clip to non-negative and keep the least residual.
            f_clip = f_s.clamp_min(0.0)
            res_clip = torch.linalg.norm((a_s @ f_clip.unsqueeze(-1)).squeeze(-1) - b, dim=-1)
            fallback = (~found) & (res_clip < best_res)
            if bool(fallback.any()):
                f_full = torch.zeros((n, 4), dtype=_DT)
                f_full[:, list(subset)] = f_clip
                best_f = torch.where(fallback.unsqueeze(-1), f_full, best_f)
                best_res = torch.where(fallback, res_clip, best_res)
        return best_f, best_res, found

    def leg_ik(self, foot_base: torch.Tensor, leg: Mapping):
        p = leg["params"]
        hip = torch.tensor(p["hip_origin"], dtype=_DT)
        side = float(p["side"])
        lateral = side * float(p["thigh_offset_m"])
        l1 = float(p["l1"])
        l2 = float(p["l2"])
        lower = torch.tensor(p["lower"], dtype=_DT)
        upper = torch.tensor(p["upper"], dtype=_DT)
        d = foot_base - hip
        dx, dy, dz = d[:, 0], d[:, 1], d[:, 2]
        rad = torch.sqrt(dy * dy + dz * dz)
        z_h = -torch.sqrt(torch.clamp(rad * rad - lateral * lateral, min=0.0))
        qh = torch.atan2(dz, dy) - torch.atan2(z_h, torch.full_like(z_h, lateral))
        r = torch.sqrt(dx * dx + z_h * z_h)
        r_min = 2.0 * l1 * math.cos(float(lower[2]) / 2.0)
        r_max = 2.0 * l1 * math.cos(float(upper[2]) / 2.0)
        r_c = torch.clamp(r, r_min, r_max)
        qc = -2.0 * torch.acos(torch.clamp(r_c / (2.0 * l1), -1.0, 1.0))
        qt = torch.atan2(-dx, -z_h) - 0.5 * qc
        return torch.stack([qh, qt, qc], dim=-1)

    def link_positions(self, link_t, link_names, rot_body, base_origin):
        positions = []
        masses = []
        for name in link_names:
            rot, pos = link_t[name]
            com = torch.tensor(self.links[name]["com"], dtype=_DT)
            p_base = pos + (rot @ com)
            positions.append(torch.einsum("nij,nj->ni", rot_body, p_base) + base_origin)
            masses.append(torch.full((p_base.shape[0],), self.links[name]["mass"], dtype=_DT))
        return positions, masses

    def evaluate(self, h, roll, pitch, arm, payload_kg, base_xy=None):
        arm = torch.as_tensor(arm, dtype=_DT)
        if arm.ndim == 1:
            arm = arm.unsqueeze(0)
        n = arm.shape[0]
        h = torch.as_tensor(h, dtype=_DT).expand(n)
        roll = torch.as_tensor(roll, dtype=_DT).expand(n)
        pitch = torch.as_tensor(pitch, dtype=_DT).expand(n)
        payload = torch.as_tensor(payload_kg, dtype=_DT).expand(n)
        if base_xy is None:
            base_xy = torch.zeros((n, 2), dtype=_DT)
        else:
            base_xy = torch.as_tensor(base_xy, dtype=_DT).expand(n, 2)
        rot_body = _rpy_matrix(roll, pitch, torch.zeros_like(roll))
        base_origin = torch.stack([base_xy[:, 0], base_xy[:, 1], h], dim=-1)
        foot_base = (self.feet.unsqueeze(0) - base_origin.unsqueeze(1)) @ rot_body  # R^T (foot - base)
        leg_q = []
        leg_link_t = []
        leg_frames = []
        for leg_index, leg in enumerate(self.legs):
            q = self.leg_ik(foot_base[:, leg_index, :], leg)
            leg_q.append(q)
            q_map = {leg["joints"][i]["name"]: q[:, i] for i in range(3)}
            link_t, frames = self.chain_fk(leg["joints"], q_map, n)
            leg_link_t.append(link_t)
            leg_frames.append(frames)
        arm_q_map = {name: arm[:, i] for i, name in enumerate(self.arm_joint_names)}
        arm_link_t, arm_frames = self.chain_fk(self.arm_chain, arm_q_map, n)
        link6 = self.arm_joints[-1]["child"]
        rot6, pos6 = arm_link_t[link6]
        for joint in self.arm_extra:
            origin_r = _rpy_matrix(
                torch.full((n,), joint["rpy"][0], dtype=_DT),
                torch.full((n,), joint["rpy"][1], dtype=_DT),
                torch.full((n,), joint["rpy"][2], dtype=_DT),
            )
            origin_t = torch.tensor(joint["xyz"], dtype=_DT).expand(n, 3)
            pos = pos6 + (rot6 @ origin_t.unsqueeze(-1)).squeeze(-1)
            rot = rot6 @ origin_r
            arm_link_t[joint["child"]] = (rot, pos)
        # All link CoM positions in the ground frame.
        base_com = torch.tensor(self.links[self.base_link]["com"], dtype=_DT).expand(n, 3)
        base_pos = torch.einsum("nij,nj->ni", rot_body, base_com) + base_origin
        all_pos = [base_pos]
        all_mass = [torch.full((n,), self.links[self.base_link]["mass"], dtype=_DT)]
        leg_positions = []
        for leg, link_t in zip(self.legs, leg_link_t):
            positions, masses = self.link_positions(link_t, leg["links"], rot_body, base_origin)
            leg_positions.append(positions)
            all_pos.extend(positions)
            all_mass.extend(masses)
        arm_positions, arm_masses = self.link_positions(arm_link_t, self.arm_links, rot_body, base_origin)
        all_pos.extend(arm_positions)
        all_mass.extend(arm_masses)
        tcp_rot, tcp_pos = arm_link_t[self.tcp_link]
        tcp_ground = torch.einsum("nij,nj->ni", rot_body, tcp_pos) + base_origin
        all_pos.append(tcp_ground)
        all_mass.append(payload)
        total_mass = sum(all_mass)
        com = sum(p * m.unsqueeze(-1) for p, m in zip(all_pos, all_mass)) / total_mass.unsqueeze(-1)
        weight = total_mass * self.gravity
        # Support polygon margin (positive inside).
        order = self.support_order
        poly = self.feet[order, :2]
        margin = torch.full((n,), float("inf"), dtype=_DT)
        for i in range(4):
            v0 = poly[i]
            v1 = poly[(i + 1) % 4]
            edge = v1 - v0
            rel = com[:, :2] - v0
            cross = edge[0] * rel[:, 1] - edge[1] * rel[:, 0]
            margin = torch.minimum(margin, cross / torch.linalg.norm(edge))
        forces, force_res, force_ok = self.contact_forces(com[:, :2], weight)
        # Leg joint torques from leg link gravity and the vertical foot force.
        leg_torques = []
        for leg_index, (leg, link_t, frames, positions) in enumerate(
            zip(self.legs, leg_link_t, leg_frames, leg_positions)
        ):
            torques = []
            for j in range(3):
                joint = leg["joints"][j]
                origin_b, axis_b = frames[joint["name"]]
                origin_g = torch.einsum("nij,nj->ni", rot_body, origin_b) + base_origin
                axis_g = torch.einsum("nij,nj->ni", rot_body, axis_b)
                tau = torch.zeros(n, dtype=_DT)
                for p, name in zip(positions[j:], leg["links"][j:]):
                    r = p - origin_g
                    jz = axis_g[:, 0] * r[:, 1] - axis_g[:, 1] * r[:, 0]
                    tau = tau + self.links[name]["mass"] * self.gravity * jz
                foot_g = self.feet[leg_index].expand(n, 3)
                r = foot_g - origin_g
                jz = axis_g[:, 0] * r[:, 1] - axis_g[:, 1] * r[:, 0]
                tau = tau - forces[:, leg_index] * jz
                torques.append(tau)
            leg_torques.append(torch.stack(torques, dim=-1))
        leg_torques = torch.stack(leg_torques, dim=1)  # (N,4,3)
        # Arm joint torques from arm link gravity and the payload at the TCP.
        arm_torques = []
        for j, joint in enumerate(self.arm_joints):
            origin_b, axis_b = arm_frames[joint["name"]]
            origin_g = torch.einsum("nij,nj->ni", rot_body, origin_b) + base_origin
            axis_g = torch.einsum("nij,nj->ni", rot_body, axis_b)
            tau = torch.zeros(n, dtype=_DT)
            for p, mass in zip(arm_positions[j + 1 :], arm_masses[j + 1 :]):
                r = p - origin_g
                jz = axis_g[:, 0] * r[:, 1] - axis_g[:, 1] * r[:, 0]
                tau = tau + mass * self.gravity * jz
            r = tcp_ground - origin_g
            jz = axis_g[:, 0] * r[:, 1] - axis_g[:, 1] * r[:, 0]
            tau = tau + payload * self.gravity * jz
            arm_torques.append(tau)
        arm_torques = torch.stack(arm_torques, dim=-1)  # (N,6)
        # Clearances: arm capsules to the trunk box, and arm/trunk to the ground.
        ground_clearance = torch.full((n,), float("inf"), dtype=_DT)
        body_clearance = torch.full((n,), float("inf"), dtype=_DT)
        box_center = torch.tensor(self.trunk_box["box_origin"], dtype=_DT)
        box_size = torch.tensor(self.trunk_box["box_size"], dtype=_DT)
        box_min = box_center - 0.5 * box_size
        box_max = box_center + 0.5 * box_size
        for link, pts, radius in self.capsules:
            if link not in arm_link_t:
                continue
            rot, pos = arm_link_t[link]
            p_base = pos.unsqueeze(1) + torch.einsum("nij,pj->npi", rot, pts)
            p_ground = torch.einsum("nij,npj->npi", rot_body, p_base) + base_origin.unsqueeze(1)
            if link in self.finger_links:
                ground_clearance = torch.minimum(ground_clearance, p_ground[:, -1, 2])
            else:
                ground_clearance = torch.minimum(ground_clearance, (p_ground[..., 2] - radius).min(dim=-1).values)
            if link not in self.excluded_links:
                clamped = torch.minimum(torch.maximum(p_base, box_min), box_max)
                dist = torch.linalg.norm(p_base - clamped, dim=-1)
                body_clearance = torch.minimum(body_clearance, (dist - radius).min(dim=-1).values)
        # Trunk box corners to the ground.
        corners = torch.stack(
            [
                torch.stack([x, y, z])
                for x in (box_min[0], box_max[0])
                for y in (box_min[1], box_max[1])
                for z in (box_min[2], box_max[2])
            ]
        )
        corners_ground = torch.einsum("nij,pj->npi", rot_body, corners) + base_origin.unsqueeze(1)
        ground_clearance = torch.minimum(ground_clearance, corners_ground[..., 2].min(dim=-1).values)
        leg_share = leg_torques.abs() / self.leg_torque_limit
        arm_share = arm_torques.abs() / self.arm_torque_limits
        return {
            "com_margin_m": margin,
            "leg_torque_nm": leg_torques,
            "arm_torque_nm": arm_torques,
            "leg_torque_share": leg_share,
            "arm_torque_share": arm_share,
            "max_torque_share": torch.maximum(leg_share.amax(dim=(1, 2)), arm_share.amax(dim=-1)),
            "ground_clearance_m": ground_clearance,
            "body_clearance_m": body_clearance,
            "contact_forces_n": forces,
            "contact_residual_n": force_res,
            "contact_feasible": force_ok,
            "total_mass_kg": total_mass,
            "weight_n": weight,
            "com_m": com,
            "tcp_m": tcp_ground,
            "leg_q": torch.stack(leg_q, dim=1),
        }

    def potential_energy(self, h, roll, pitch, arm, payload_kg):
        """Total gravitational potential energy in the ground frame (J)."""
        arm = torch.as_tensor(arm, dtype=_DT)
        if arm.ndim == 1:
            arm = arm.unsqueeze(0)
        n = arm.shape[0]
        h = torch.as_tensor(h, dtype=_DT).expand(n)
        roll = torch.as_tensor(roll, dtype=_DT).expand(n)
        pitch = torch.as_tensor(pitch, dtype=_DT).expand(n)
        payload = torch.as_tensor(payload_kg, dtype=_DT).expand(n)
        rot_body = _rpy_matrix(roll, pitch, torch.zeros_like(roll))
        base_origin = torch.stack([torch.zeros(n, dtype=_DT), torch.zeros(n, dtype=_DT), h], dim=-1)
        arm_q_map = {name: arm[:, i] for i, name in enumerate(self.arm_joint_names)}
        arm_link_t, _ = self.chain_fk(self.arm_chain, arm_q_map, n)
        link6 = self.arm_joints[-1]["child"]
        rot6, pos6 = arm_link_t[link6]
        for joint in self.arm_extra:
            origin_r = _rpy_matrix(
                torch.full((n,), joint["rpy"][0], dtype=_DT),
                torch.full((n,), joint["rpy"][1], dtype=_DT),
                torch.full((n,), joint["rpy"][2], dtype=_DT),
            )
            origin_t = torch.tensor(joint["xyz"], dtype=_DT).expand(n, 3)
            pos = pos6 + (rot6 @ origin_t.unsqueeze(-1)).squeeze(-1)
            rot = rot6 @ origin_r
            arm_link_t[joint["child"]] = (rot, pos)
        energy = torch.zeros(n, dtype=_DT)
        for name in self.arm_links:
            rot, pos = arm_link_t[name]
            com = torch.tensor(self.links[name]["com"], dtype=_DT)
            p_base = pos + (rot @ com)
            p_ground = torch.einsum("nij,nj->ni", rot_body, p_base) + base_origin
            energy = energy + self.links[name]["mass"] * self.gravity * p_ground[:, 2]
        tcp_rot, tcp_pos = arm_link_t[self.tcp_link]
        tcp_ground = torch.einsum("nij,nj->ni", rot_body, tcp_pos) + base_origin
        energy = energy + payload * self.gravity * tcp_ground[:, 2]
        return energy


@lru_cache(maxsize=4)
def _model(facts_path: str, urdf_path: str, robot_facts_path: str) -> _RobotModel:
    return _RobotModel(Path(facts_path), Path(urdf_path), Path(robot_facts_path))


def load_model(
    facts_path: str | Path | None = None,
    urdf_path: str | Path | None = None,
    robot_facts_path: str | Path | None = None,
) -> _RobotModel:
    facts = Path(facts_path) if facts_path is not None else REPO_ROOT / _DEFAULT_FACTS
    urdf = Path(urdf_path) if urdf_path is not None else REPO_ROOT / _DEFAULT_URDF
    robot_facts = Path(robot_facts_path) if robot_facts_path is not None else REPO_ROOT / _DEFAULT_ROBOT_FACTS
    return _model(str(facts.resolve()), str(urdf.resolve()), str(robot_facts.resolve()))


def static_hold(
    h,
    roll,
    pitch,
    arm,
    payload_kg,
    *,
    base_xy=None,
    facts_path: str | Path | None = None,
    urdf_path: str | Path | None = None,
    robot_facts_path: str | Path | None = None,
) -> dict[str, torch.Tensor]:
    """Evaluate the static hold quantities for a batch of body poses and arm joint vectors."""
    return load_model(facts_path, urdf_path, robot_facts_path).evaluate(
        h, roll, pitch, arm, payload_kg, base_xy=base_xy
    )


def potential_energy(
    h,
    roll,
    pitch,
    arm,
    payload_kg,
    *,
    facts_path: str | Path | None = None,
    urdf_path: str | Path | None = None,
    robot_facts_path: str | Path | None = None,
) -> torch.Tensor:
    """Total gravitational potential energy in the ground frame (J)."""
    return load_model(facts_path, urdf_path, robot_facts_path).potential_energy(h, roll, pitch, arm, payload_kg)


def hold_pass(result: Mapping[str, torch.Tensor], hold_cfg: Mapping | None = None) -> dict[str, torch.Tensor]:
    """Boolean pass mask and per-condition masks for the configured hold rule."""
    cfg = dict(load_model().hold if hold_cfg is None else hold_cfg)
    com_ok = result["com_margin_m"] >= float(cfg["com_margin_min_m"])
    torque_ok = result["max_torque_share"] <= float(cfg["torque_share_max"])
    ground_ok = result["ground_clearance_m"] >= float(cfg["min_ground_clearance_m"])
    body_ok = result["body_clearance_m"] >= float(cfg["min_body_clearance_m"])
    return {
        "com": com_ok,
        "torque": torque_ok,
        "ground": ground_ok,
        "body": body_ok,
        "pass": com_ok & torque_ok & ground_ok & body_ok,
    }


def hold_pass_payloads(
    h,
    roll,
    pitch,
    arm,
    *,
    base_xy=None,
    facts_path: str | Path | None = None,
    urdf_path: str | Path | None = None,
    robot_facts_path: str | Path | None = None,
) -> dict[str, torch.Tensor]:
    """Hold pass over every configured payload mass; returns combined mask and per-payload results."""
    model = load_model(facts_path, urdf_path, robot_facts_path)
    payloads = [float(v) for v in model.hold["payload_masses_kg"]]
    per_payload = []
    combined = None
    for mass in payloads:
        result = model.evaluate(h, roll, pitch, arm, mass, base_xy=base_xy)
        passed = hold_pass(result, model.hold)
        per_payload.append({"payload_kg": mass, "result": result, "pass": passed})
        combined = passed["pass"] if combined is None else combined & passed["pass"]
    return {"pass": combined, "per_payload": per_payload}
