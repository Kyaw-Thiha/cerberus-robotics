"""Integration tests: REAL WholeBodyEnv + REAL runner/bodies/eval scripts on a faked simulator.

UNTESTED IN SIMULATOR: the simulator is faked (fake isaaclab DirectRLEnv/scene/robot with moving
joints, changing base height/tilt and some falling envs). Requires the torch interpreter.
"""

from __future__ import annotations

import copy
import importlib
import importlib.util
import json
import math
import os
import re
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

_REPO = Path(__file__).resolve().parents[6]
_ENV = Path(__file__).resolve().parent.parent
_SCRATCH = Path(
    "/home/kevin/.local/state/coordinate/cerberus-robotics-20261223-024732/scratch/env"
)

# Runtime articulation order: arm joint1 sits between thighs and calves.
RUNTIME_JOINT_NAMES = (
    "FL_hip_joint",
    "FR_hip_joint",
    "RL_hip_joint",
    "RR_hip_joint",
    "FL_thigh_joint",
    "FR_thigh_joint",
    "RL_thigh_joint",
    "RR_thigh_joint",
    "joint1",
    "FL_calf_joint",
    "FR_calf_joint",
    "RL_calf_joint",
    "RR_calf_joint",
    "joint2",
    "joint3",
    "joint4",
    "joint5",
    "joint6",
    "joint7",
    "joint8",
)
POLICY_JOINT_NAMES = (
    "FL_hip_joint",
    "FR_hip_joint",
    "RL_hip_joint",
    "RR_hip_joint",
    "FL_thigh_joint",
    "FR_thigh_joint",
    "RL_thigh_joint",
    "RR_thigh_joint",
    "FL_calf_joint",
    "FR_calf_joint",
    "RL_calf_joint",
    "RR_calf_joint",
)
ARM_JOINT_NAMES = ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6")
_LEG_IDS = [RUNTIME_JOINT_NAMES.index(n) for n in POLICY_JOINT_NAMES]
_ARM_IDS = [RUNTIME_JOINT_NAMES.index(n) for n in ARM_JOINT_NAMES]
_GRIPPER_IDS = [RUNTIME_JOINT_NAMES.index(n) for n in ("joint7", "joint8")]
LEG_DEFAULT = {
    "FL_hip_joint": 0.1,
    "FR_hip_joint": -0.1,
    "RL_hip_joint": 0.1,
    "RR_hip_joint": -0.1,
    "FL_thigh_joint": 0.8,
    "FR_thigh_joint": 0.8,
    "RL_thigh_joint": 1.0,
    "RR_thigh_joint": 1.0,
    "FL_calf_joint": -1.5,
    "FR_calf_joint": -1.5,
    "RL_calf_joint": -1.5,
    "RR_calf_joint": -1.5,
}
BODY_NAMES = (
    "base",
    "FL_hip",
    "FR_hip",
    "RL_hip",
    "RR_hip",
    "FL_thigh",
    "FR_thigh",
    "RL_thigh",
    "RR_thigh",
    "FL_calf",
    "FR_calf",
    "RL_calf",
    "RR_calf",
    "FL_foot",
    "FR_foot",
    "RL_foot",
    "RR_foot",
    "base_link",
    "link1",
    "link2",
    "link3",
    "link4",
    "link5",
    "link6",
    "link7",
    "link8",
    "eef_link",
)
EEF_BODY_ID = BODY_NAMES.index("eef_link")
FOOT_BODY_IDS = [BODY_NAMES.index(n) for n in ("FL_foot", "FR_foot", "RL_foot", "RR_foot")]


class _Proxy:
    """Lab 3.0 ProxyArray look-alike."""

    def __init__(self, tensor):
        self._tensor = tensor

    @property
    def torch(self):
        return self._tensor


def _match_names(all_names, patterns, preserve_order=False):
    if isinstance(patterns, str):
        patterns = [patterns]
    ids, names = [], []
    for pattern in patterns:
        if isinstance(pattern, str) and any(ch in pattern for ch in ".*[]^$"):
            matched = [i for i, name in enumerate(all_names) if re.search(pattern, name)]
        else:
            matched = [all_names.index(pattern)]
        for idx in matched:
            if idx not in ids:
                ids.append(idx)
                names.append(all_names[idx])
    if not preserve_order:
        order = sorted(range(len(ids)), key=lambda k: ids[k])
        ids = [ids[k] for k in order]
        names = [names[k] for k in order]
    return ids, names


# --------------------------------------------------------------------------- fake math
def _quat_to_matrix_t(quat):
    q = quat / torch.linalg.norm(quat, dim=-1, keepdim=True).clamp_min(1e-12)
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    row0 = torch.stack([1 - 2 * (yy + zz), 2 * (xy - wz), 2 * (xz + wy)], dim=-1)
    row1 = torch.stack([2 * (xy + wz), 1 - 2 * (xx + zz), 2 * (yz - wx)], dim=-1)
    row2 = torch.stack([2 * (xz - wy), 2 * (yz + wx), 1 - 2 * (xx + yy)], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)


def _quat_mul_t(a, b):
    ax, ay, az, aw = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bx, by, bz, bw = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return torch.stack(
        [
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ],
        dim=-1,
    )


def _quat_inv_t(q):
    q = q / torch.linalg.norm(q, dim=-1, keepdim=True).clamp_min(1e-12)
    return torch.stack([-q[..., 0], -q[..., 1], -q[..., 2], q[..., 3]], dim=-1)


def _quat_apply_t(q, v):
    rot = _quat_to_matrix_t(q)
    if v.ndim == rot.ndim - 1:
        return (rot @ v.unsqueeze(-1)).squeeze(-1)
    v_b = v.unsqueeze(-1)
    return (rot @ v_b).squeeze(-1)


def _quat_apply_inv_t(q, v):
    return _quat_apply_t(_quat_inv_t(q), v)


def _quat_from_euler_t(roll, pitch, yaw):
    zeros = torch.zeros_like(roll)
    qx = torch.stack([torch.sin(0.5 * roll), zeros, zeros, torch.cos(0.5 * roll)], dim=-1)
    qy = torch.stack([zeros, torch.sin(0.5 * pitch), zeros, torch.cos(0.5 * pitch)], dim=-1)
    qz = torch.stack([zeros, zeros, torch.sin(0.5 * yaw), torch.cos(0.5 * yaw)], dim=-1)
    return _quat_mul_t(_quat_mul_t(qz, qy), qx)


def _euler_from_quat_t(quat):
    r = _quat_to_matrix_t(quat)
    pitch = torch.asin(torch.clamp(-r[..., 2, 0], -1.0, 1.0))
    roll = torch.atan2(r[..., 2, 1], r[..., 2, 2])
    yaw = torch.atan2(r[..., 1, 0], r[..., 0, 0])
    return roll, pitch, yaw


def _quat_from_matrix_t(rot):
    m = rot
    trace = m[..., 0, 0] + m[..., 1, 1] + m[..., 2, 2]
    w = torch.sqrt(torch.clamp(1.0 + trace, min=1e-12)) * 0.5
    x = (m[..., 2, 1] - m[..., 1, 2]) / (4.0 * w)
    y = (m[..., 0, 2] - m[..., 2, 0]) / (4.0 * w)
    z = (m[..., 1, 0] - m[..., 0, 1]) / (4.0 * w)
    q = torch.stack([x, y, z, w], dim=-1)
    return q / torch.linalg.norm(q, dim=-1, keepdim=True).clamp_min(1e-12)


def _wrap_to_pi_t(x):
    return torch.remainder(x + math.pi, 2.0 * math.pi) - math.pi


def _sample_uniform_t(low, high, size, device):
    lo = torch.as_tensor(low, dtype=torch.float32, device=device)
    hi = torch.as_tensor(high, dtype=torch.float32, device=device)
    shape = (int(size),) if isinstance(size, int) else tuple(int(v) for v in size)
    return lo + (hi - lo) * torch.rand(shape, device=device)


def _yaw_quat_t(quat):
    roll, pitch, yaw = _euler_from_quat_t(quat)
    zeros = torch.zeros_like(yaw)
    return torch.stack([zeros, zeros, torch.sin(0.5 * yaw), torch.cos(0.5 * yaw)], dim=-1)


# --------------------------------------------------------------------------- fake robot / scene
def _default_joint_pos(n: int) -> torch.Tensor:
    d = torch.zeros(20)
    for name, value in LEG_DEFAULT.items():
        d[RUNTIME_JOINT_NAMES.index(name)] = value
    return d.unsqueeze(0).repeat(n, 1)


class FakeRobot:
    def __init__(self, env, num_envs: int):
        self.env = env
        self.num_envs = num_envs
        self.joint_names = list(RUNTIME_JOINT_NAMES)
        self.body_names = list(BODY_NAMES)
        self.num_joints = len(RUNTIME_JOINT_NAMES)
        self.num_bodies = len(BODY_NAMES)
        n = num_envs
        self._raw = {
            "joint_pos": _default_joint_pos(n).clone(),
            "default_joint_pos": _default_joint_pos(n).clone(),
            "joint_vel": torch.zeros(n, 20),
            "joint_acc": torch.zeros(n, 20),
            "applied_torque": torch.zeros(n, 20),
            "soft_joint_pos_limits": torch.stack(
                [torch.full((n, 20), -3.2), torch.full((n, 20), 3.2)], dim=-1
            ),
            "root_pos_w": torch.tensor([[0.0, 0.0, 0.38]]).repeat(n, 1),
            "root_quat_w": torch.tensor([[0.0, 0.0, 0.0, 1.0]]).repeat(n, 1),
            "root_lin_vel_b": torch.zeros(n, 3),
            "root_ang_vel_b": torch.zeros(n, 3),
            "root_com_lin_vel_b": torch.zeros(n, 3),
            "root_com_ang_vel_b": torch.zeros(n, 3),
            "projected_gravity_b": torch.tensor([[0.0, 0.0, -1.0]]).repeat(n, 1),
            "body_pos_w": torch.zeros(n, len(BODY_NAMES), 3),
            "body_quat_w": torch.tensor([[0.0, 0.0, 0.0, 1.0]]).repeat(n, len(BODY_NAMES), 1),
            "body_lin_vel_w": torch.zeros(n, len(BODY_NAMES), 3),
            "body_mass": torch.ones(n, len(BODY_NAMES)),
            "body_inertia": torch.ones(n, len(BODY_NAMES), 9),
            "default_root_pose": torch.tensor([0.0, 0.0, 0.38, 0.0, 0.0, 0.0, 1.0]).repeat(n, 1),
            "default_root_vel": torch.zeros(n, 6),
        }
        self._raw["body_mass"][:, 0] = 6.0
        self._targets = _default_joint_pos(n).clone()
        self._raw_yaw = torch.zeros(n)
        self._raw_root_z_prev = torch.full((n,), 0.38)
        self.data = SimpleNamespace(**{k: _Proxy(v) for k, v in self._raw.items()})
        self.actuators = {
            "base_legs": SimpleNamespace(
                stiffness=torch.full((n, 12), 25.0), damping=torch.full((n, 12), 0.5)
            )
        }
        self.permanent_wrench_composer = None

    def find_joints(self, patterns, preserve_order=False):
        return _match_names(self.joint_names, patterns, preserve_order)

    def find_bodies(self, patterns, preserve_order=False):
        return _match_names(self.body_names, patterns, preserve_order)

    def _ids(self, ids):
        if ids is None:
            return None
        return torch.as_tensor(ids, dtype=torch.long).reshape(-1)

    def set_joint_position_target_index(self, target, joint_ids, env_ids=None):
        t = torch.as_tensor(target, dtype=torch.float32)
        jids = self._ids(joint_ids)
        if env_ids is None:
            self._targets[:, jids] = t
        else:
            eids = self._ids(env_ids)
            self._targets[eids[:, None], jids[None, :]] = t

    def write_joint_position_to_sim_index(self, position, joint_ids, env_ids):
        jids = self._ids(joint_ids)
        eids = self._ids(env_ids)
        pos = torch.as_tensor(position, dtype=torch.float32)
        self._raw["joint_pos"][eids[:, None], jids[None, :]] = pos

    def write_joint_velocity_to_sim_index(self, velocity, joint_ids, env_ids):
        jids = self._ids(joint_ids)
        eids = self._ids(env_ids)
        vel = torch.as_tensor(velocity, dtype=torch.float32)
        self._raw["joint_vel"][eids[:, None], jids[None, :]] = vel

    def write_joint_state_to_sim(self, position, velocity, joint_ids, env_ids):
        self.write_joint_position_to_sim_index(position, joint_ids, env_ids)
        self.write_joint_velocity_to_sim_index(velocity, joint_ids, env_ids)

    def write_root_pose_to_sim_index(self, root_pose, env_ids):
        eids = self._ids(env_ids)
        rp = torch.as_tensor(root_pose, dtype=torch.float32)
        self._raw["root_pos_w"][eids] = rp[:, :3]
        self._raw["root_quat_w"][eids] = rp[:, 3:7]

    def write_root_velocity_to_sim_index(self, root_velocity, env_ids):
        eids = self._ids(env_ids)
        rv = torch.as_tensor(root_velocity, dtype=torch.float32)
        self._raw["root_lin_vel_b"][eids] = rv[:, :3]
        self._raw["root_ang_vel_b"][eids] = rv[:, 3:6]

    def write_root_pose_to_sim(self, root_pose, env_ids=None):
        self._raw["root_pos_w"][:, :3] = root_pose[:, :3].to(torch.float32)
        self._raw["root_quat_w"][:, :4] = root_pose[:, 3:7].to(torch.float32)

    def write_root_velocity_to_sim(self, velocity, env_ids=None):
        self._raw["root_lin_vel_b"][:] = velocity[:, :3]
        self._raw["root_ang_vel_b"][:] = velocity[:, 3:6]

    def set_external_force_and_torque(self, forces, torques, body_ids=None, env_ids=None, is_global=False):
        f = torch.as_tensor(forces, dtype=torch.float32)
        env = self.env
        env.fake_force_events.append(
            {
                "step": int(env.common_step_counter),
                "allowed": bool(getattr(env, "_disturbances_allowed", False)),
                "quick": bool(getattr(env, "_quick_active", False)),
                "stage": getattr(env, "_stage", None),
                "max_abs": float(f.abs().max().item()) if f.numel() else 0.0,
            }
        )

    def write_data_to_sim(self):
        return None

    def set_masses_index(self, masses, body_ids, env_ids):
        jids = self._ids(body_ids)
        eids = self._ids(env_ids)
        m = torch.as_tensor(masses, dtype=torch.float32)
        assert m.shape == (len(eids), len(jids)), f"Masses: Shape mismatch {tuple(m.shape)}"
        self._raw["body_mass"][eids[:, None], jids[None, :]] = m

    def set_inertias_index(self, inertias, body_ids, env_ids):
        jids = self._ids(body_ids)
        eids = self._ids(env_ids)
        val = torch.as_tensor(inertias, dtype=torch.float32)
        assert val.shape == (len(eids), len(jids), 9), f"Inertias: Shape mismatch {tuple(val.shape)}"
        self._raw["body_inertia"][eids[:, None], jids[None, :], :] = val

    def reset_state(self, ids: torch.Tensor):
        n = ids.numel()
        dp = self._raw["default_joint_pos"][ids]
        self._raw["joint_pos"][ids] = dp
        self._raw["joint_vel"][ids] = 0.0
        self._raw["joint_acc"][ids] = 0.0
        self._raw["applied_torque"][ids] = 0.0
        self._targets[ids] = dp
        self._raw["root_pos_w"][ids] = torch.tensor([0.0, 0.0, 0.38])
        self._raw["root_quat_w"][ids] = torch.tensor([0.0, 0.0, 0.0, 1.0])
        self._raw["root_lin_vel_b"][ids] = 0.0
        self._raw["root_ang_vel_b"][ids] = 0.0
        self._raw["root_com_lin_vel_b"][ids] = 0.0
        self._raw["root_com_ang_vel_b"][ids] = 0.0
        self._raw["projected_gravity_b"][ids] = torch.tensor([0.0, 0.0, -1.0])
        self._raw_yaw[ids] = 0.0
        self._raw_root_z_prev[ids] = 0.38


class FakeContactSensor:
    def __init__(self, robot: FakeRobot, num_envs: int):
        self.body_names = list(robot.body_names)
        n = num_envs
        nb = len(self.body_names)
        self._raw = {
            "net_forces_w": torch.zeros(n, nb, 3),
            "net_forces_w_history": torch.zeros(n, 3, nb, 3),
            "last_air_time": torch.full((n, nb), 0.5),
        }
        self.data = SimpleNamespace(**{k: _Proxy(v) for k, v in self._raw.items()})

    def find_sensors(self, patterns, preserve_order=False):
        return _match_names(self.body_names, patterns, preserve_order)


class FakeRayCaster:
    def __init__(self, cfg, shape):
        self.cfg = cfg
        self._raw = {"ray_hits_w": torch.zeros(*shape, 3)}
        self.data = SimpleNamespace(**{k: _Proxy(v) for k, v in self._raw.items()})


class FakeScene:
    def __init__(self, env, num_envs: int, cfg):
        self.env = env
        self.num_envs = num_envs
        self.robot = FakeRobot(env, num_envs)
        self.contact_sensor = FakeContactSensor(self.robot, num_envs)
        self.height_scanner = FakeRayCaster(cfg.scene.height_scanner, (num_envs, 300))
        self.height_scanner_small = FakeRayCaster(cfg.scene.height_scanner_small, (num_envs, 12))
        self.mid360 = FakeRayCaster(cfg.scene.mid360, (num_envs, 1))
        self.terrain = FakeTerrain(cfg.scene.terrain, num_envs)
        self.articulations = {"robot": self.robot}
        self.sensors = {
            "contact_sensor": self.contact_sensor,
            "height_scanner": self.height_scanner,
            "height_scanner_small": self.height_scanner_small,
            "mid360": self.mid360,
        }

    def write_data_to_sim(self):
        return None

    def update(self, dt=0.0):
        return None

    def reset(self, env_ids):
        self.robot.reset_state(env_ids)


class FakeTerrain:
    def __init__(self, terrain_cfg, num_envs: int):
        import numpy as np

        class _Gen:
            pass

        generator_cfg = terrain_cfg.terrain_generator
        sub_terrains = getattr(generator_cfg, "sub_terrains", None) or {
            "parkour_flat": SimpleNamespace(proportion=1.0)
        }
        column_names = list(sub_terrains)
        num_cols = len(column_names)
        gen = _Gen()
        gen.num_goals = 1
        gen.terrain_names = np.array(column_names, dtype="<U32")[None, :, None]
        gen.goals = np.zeros((1, num_cols, 1, 3))
        gen.goal_heights = np.zeros((1, num_cols, 1), dtype="int16")
        gen.goal_y_shift_ranges = np.zeros((1, num_cols, 1))
        self.terrain_generator_class = gen
        self.terrain_origins = torch.zeros(1, num_cols, 3)
        self.env_origins = torch.zeros(num_envs, 3)
        self.terrain_levels = torch.zeros(num_envs, dtype=torch.long)


class FakeEventManager:
    def __init__(self, env):
        self.env = env
        self.last_push_step = -1000
        self.push_attempts = []
        self.reset_events = 0
        self._nominal = torch.full((env.num_envs, len(BODY_NAMES)), 5.0)

    def get_term_cfg(self, name):
        if name == "randomize_rigid_body_mass_base":
            return SimpleNamespace(func=SimpleNamespace(default_mass=self._nominal))
        raise KeyError(name)

    def apply(self, mode, env_ids=None, dt=None, **kwargs):
        env = self.env
        if mode == "reset":
            self.reset_events += 1
            from policy.locomotion.plugins.jeplo_lab3.env.tasks.go2_loco_events import (
                randomize_motor_zero_offset,
            )

            randomize_motor_zero_offset(env, env_ids, (-0.035, 0.035))
        elif mode == "interval":
            step = int(env.common_step_counter)
            if step - self.last_push_step >= 4:
                self.last_push_step = step
                self.push_attempts.append(
                    {
                        "step": step,
                        "stage": env._stage,
                        "allowed": bool(env._disturbances_allowed),
                        "quick": bool(env._quick_active),
                    }
                )
                from policy.locomotion.plugins.jeplo_lab3.env.tasks import (
                    whole_body_events,
                )

                whole_body_events.randomize_push_robot(env, None, {"x": (0.05, 0.05)})


def _install_fake_isaaclab():
    added = []

    def _mod(name):
        module = types.ModuleType(name)
        sys.modules[name] = module
        added.append(name)
        return module

    isaaclab = _mod("isaaclab")
    utils = _mod("isaaclab.utils")
    utils_math = _mod("isaaclab.utils.math")
    envs = _mod("isaaclab.envs")
    managers = _mod("isaaclab.managers")
    assets = _mod("isaaclab.assets")
    controllers = _mod("isaaclab.controllers")
    controllers_ik = _mod("isaaclab.controllers.differential_ik_cfg")
    mdp = _mod("isaaclab.envs.mdp")
    actions = _mod("isaaclab.envs.mdp.actions")
    actions_cfg = _mod("isaaclab.envs.mdp.actions.actions_cfg")
    sensors = _mod("isaaclab.sensors")

    utils.configclass = lambda cls=None, **kw: (cls if cls is not None else (lambda c: c))
    class _FakeJointPositionActionCfg:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    class _FakeDiffIKActionCfg(_FakeJointPositionActionCfg):
        pass

    class _FakeDiffIKControllerCfg(_FakeJointPositionActionCfg):
        pass

    class _FakeActionTerm:
        def __init__(self, cfg, env):
            self.cfg = cfg
            self.env = env
            self.processed = None
            joint_names = list(getattr(cfg, "joint_names", ARM_JOINT_NAMES))
            ids, _ = env._robot.find_joints(joint_names, preserve_order=True)
            self._ids = torch.tensor(ids, dtype=torch.long)
            self._scale = float(getattr(cfg, "scale", 1.0))
            self._offset = getattr(cfg, "offset", 0.0)

        def process_actions(self, command):
            raw = torch.as_tensor(command, dtype=torch.float32)
            offset = self._offset
            if not torch.is_tensor(offset):
                offset = torch.tensor(float(offset))
            self.processed = raw * self._scale + offset

        def apply_actions(self):
            if self.processed is None:
                return
            self.env._robot.set_joint_position_target_index(
                target=self.processed, joint_ids=self._ids
            )

        def reset(self, env_ids):
            return None

    utils.instantiate = lambda cfg, env, *a, **k: _FakeActionTerm(cfg, env)
    utils_math.sample_uniform = _sample_uniform_t
    utils_math.quat_to_matrix = _quat_to_matrix_t
    utils_math.quat_apply = _quat_apply_t
    utils_math.quat_apply_inverse = _quat_apply_inv_t
    utils_math.quat_rotate_inverse = _quat_apply_inv_t
    utils_math.quat_mul = _quat_mul_t
    utils_math.quat_inv = _quat_inv_t
    utils_math.yaw_quat = _yaw_quat_t
    utils_math.quat_from_euler_xyz = _quat_from_euler_t
    utils_math.euler_xyz_from_quat = _euler_from_quat_t
    utils_math.wrap_to_pi = _wrap_to_pi_t
    utils_math.quat_from_matrix = _quat_from_matrix_t

    managers.EventTermCfg = _FakeJointPositionActionCfg
    managers.ManagerTermBase = type("ManagerTermBase", (), {"__init__": lambda self, cfg, env: None})
    managers.SceneEntityCfg = type("SceneEntityCfg", (), {"__init__": lambda self, name=None, **kw: None})
    controllers_ik.DifferentialIKControllerCfg = _FakeDiffIKControllerCfg
    actions_cfg.JointPositionActionCfg = _FakeJointPositionActionCfg
    actions_cfg.DifferentialInverseKinematicsActionCfg = _FakeDiffIKActionCfg
    assets.Articulation = type("Articulation", (), {})
    sensors.RayCasterCfg = _FakeJointPositionActionCfg
    envs.mdp = mdp
    mdp.push_by_setting_velocity = _fake_push_by_setting_velocity
    isaaclab.utils = utils
    isaaclab.envs = envs
    isaaclab.managers = managers
    isaaclab.assets = assets
    isaaclab.controllers = controllers
    isaaclab.sensors = sensors
    isaaclab.envs.mdp = mdp
    isaaclab.envs.mdp.actions = actions
    isaaclab.controllers.differential_ik_cfg = controllers_ik
    isaaclab.envs.mdp.actions.actions_cfg = actions_cfg
    sys.modules["isaaclab.utils"] = utils
    sys.modules["isaaclab.utils.math"] = utils_math
    sys.modules["isaaclab.envs"] = envs
    sys.modules["isaaclab.managers"] = managers
    sys.modules["isaaclab.assets"] = assets
    sys.modules["isaaclab.controllers"] = controllers
    sys.modules["isaaclab.sensors"] = sensors
    envs.DirectRLEnv = FakeDirectRLEnv
    return added


def _fake_push_by_setting_velocity(env, env_ids, velocity_range):
    env.fake_push_events.append(
        {
            "step": int(env.common_step_counter),
            "allowed": bool(getattr(env, "_disturbances_allowed", False)),
            "quick": bool(getattr(env, "_quick_active", False)),
            "stage": getattr(env, "_stage", None),
        }
    )


class FakeDirectRLEnv:
    """Minimal Lab 3.0 DirectRLEnv look-alike driving the real env methods."""

    def __init__(self, cfg, render_mode=None, **kwargs):
        self.cfg = cfg
        self.render_mode = render_mode
        self._device = torch.device("cpu")
        self._num_envs = int(cfg.scene.num_envs)
        self.extras = {}
        self.common_step_counter = 0
        self.episode_length_buf = torch.zeros(self._num_envs, dtype=torch.long)
        self.reset_terminated = torch.zeros(self._num_envs, dtype=torch.bool)
        self.reset_time_outs = torch.zeros(self._num_envs, dtype=torch.bool)
        self.reset_buf = torch.zeros(self._num_envs, dtype=torch.bool)
        self.reward_buf = None
        self.obs_buf = None
        self.single_action_space = SimpleNamespace(shape=(int(cfg.action_space),))
        self.action_space = self.single_action_space
        self.fake_force_events = []
        self.fake_push_events = []
        self.fake_step_times = []
        self.scene = FakeScene(self, self._num_envs, cfg)
        self._setup_scene()
        self.event_manager = FakeEventManager(self)

    @property
    def device(self):
        return self._device

    @property
    def num_envs(self):
        return self._num_envs

    @property
    def physics_dt(self):
        return float(self.cfg.sim.dt)

    @property
    def step_dt(self):
        return float(self.cfg.sim.dt) * int(self.cfg.decimation)

    @property
    def max_episode_length_s(self):
        return float(self.cfg.episode_length_s)

    @property
    def max_episode_length(self):
        return math.ceil(self.max_episode_length_s / self.step_dt)

    @property
    def unwrapped(self):
        return self

    # ---- fake physics ---------------------------------------------------------------
    def _fake_refresh(self, dt):
        robot = self._robot
        n = self._num_envs
        q = robot._raw["joint_pos"]
        arm_ids = torch.tensor(_ARM_IDS, dtype=torch.long)
        foot_ids = torch.tensor(FOOT_BODY_IDS, dtype=torch.long)
        root_pos = robot._raw["root_pos_w"]
        root_quat = robot._raw["root_quat_w"]
        rot = _quat_to_matrix_t(root_quat)
        q_arm = q[:, arm_ids]
        fk_pos, fk_rot = self._torch_ops.forward_kinematics(q_arm)
        hand_w = root_pos + torch.einsum("nij,nj->ni", rot, fk_pos)
        hand_q = _quat_mul_t(root_quat, _quat_from_matrix_t(fk_rot))
        bp = robot._raw["body_pos_w"]
        bq = robot._raw["body_quat_w"]
        bp[:, EEF_BODY_ID] = hand_w
        bq[:, EEF_BODY_ID] = hand_q
        offsets = torch.tensor(
            [[0.2, 0.15, -0.3], [0.2, -0.15, -0.3], [-0.2, 0.15, -0.3], [-0.2, -0.15, -0.3]]
        )
        feet_w = root_pos[:, None, :] + torch.einsum("nij,kj->nki", rot, offsets)
        bp[:, foot_ids] = feet_w
        bq[:, foot_ids] = root_quat[:, None, :]
        # contact forces on feet when above ground
        forces = self._contact_sensor._raw["net_forces_w"]
        forces.zero_()
        grounded = (root_pos[:, 2] > 0.2).to(torch.float32).unsqueeze(-1).expand(n, 4)
        forces[:, foot_ids, 2] = 40.0 * grounded
        self._contact_sensor._raw["last_air_time"].fill_(0.5)

    def _fake_physics_substep(self, dt, sub):
        robot = self._robot
        n = self._num_envs
        q = robot._raw["joint_pos"]
        targets = robot._targets
        qd = robot._raw["joint_vel"]
        old_q = q.clone()
        new_q = q + 0.5 * (targets - q)
        q.copy_(new_q)
        new_qd = ((new_q - old_q) / dt).clamp(-20.0, 20.0)
        old_qd = qd.clone()
        qd.copy_(new_qd)
        robot._raw["joint_acc"].copy_(((new_qd - old_qd) / dt).clamp(-500.0, 500.0))

        idx = torch.arange(n).to(torch.float32)
        s = self.episode_length_buf.to(torch.float32) + 1.0
        cmd_lin = getattr(self, "_cmd_lin_vel", None)
        cmd_yaw = getattr(self, "_cmd_ang_vel", None)
        yaw = robot._raw_yaw + (cmd_yaw[:, 0] if cmd_yaw is not None else 0.0) * dt
        robot._raw_yaw = yaw
        if cmd_lin is not None:
            speed = cmd_lin * 0.5
        else:
            speed = torch.zeros(n, 2)
        cos_y, sin_y = torch.cos(yaw), torch.sin(yaw)
        vx_w = cos_y * speed[:, 0] - sin_y * speed[:, 1]
        vy_w = sin_y * speed[:, 0] + cos_y * speed[:, 1]
        root_pos = robot._raw["root_pos_w"]
        old_xy = root_pos[:, :2].clone()
        root_pos[:, 0] += vx_w * dt
        root_pos[:, 1] += vy_w * dt

        roll = 0.01 * torch.cos(0.3 * s + idx)
        pitch = 0.015 * torch.sin(0.3 * s + idx)
        z = 0.38 + 0.005 * torch.sin(0.5 * s + idx)
        if n > 1:
            pitch[1] = torch.clamp(0.25 * s[1], max=1.7)
            roll[1] = 0.0
            z[1] = 0.38
        if n > 2:
            z[2] = torch.clamp(0.38 - 0.03 * s[2], min=0.08)
            roll[2] = 0.0
            pitch[2] = 0.0
        root_pos[:, 2] = z
        quat = _quat_from_euler_t(roll, pitch, yaw)
        robot._raw["root_quat_w"].copy_(quat)
        vel_xy_w = (root_pos[:, :2] - old_xy) / dt
        vel_w = torch.cat([torch.zeros(n, 1), vel_xy_w], dim=-1)
        vel_b = _quat_apply_inv_t(quat, vel_w)
        vel_b[:, 2] = (z - robot._raw_root_z_prev) / dt
        robot._raw["root_lin_vel_b"].copy_(vel_b)
        robot._raw["root_com_lin_vel_b"].copy_(vel_b)
        robot._raw_root_z_prev.copy_(z)
        yaw_rate = cmd_yaw[:, 0] if cmd_yaw is not None else torch.zeros(n)
        ang = torch.stack([torch.zeros_like(yaw), torch.zeros_like(yaw), yaw_rate], dim=-1)
        robot._raw["root_ang_vel_b"].copy_(ang)
        robot._raw["root_com_ang_vel_b"].copy_(ang)
        gravity_w = torch.tensor([0.0, 0.0, -1.0]).expand(n, 3)
        robot._raw["projected_gravity_b"].copy_(_quat_apply_inv_t(quat, gravity_w))

        leg_ids = torch.tensor(_LEG_IDS, dtype=torch.long)
        arm_ids = torch.tensor(_ARM_IDS, dtype=torch.long)
        actuator = robot.actuators["base_legs"]
        tq = torch.zeros(n, 20)
        tq[:, leg_ids] = actuator.stiffness * (targets[:, leg_ids] - new_q[:, leg_ids]) - actuator.damping * new_qd[:, leg_ids]
        tq[:, arm_ids] = 20.0 * (targets[:, arm_ids] - new_q[:, arm_ids]) - 0.5 * new_qd[:, arm_ids]
        robot._raw["applied_torque"].copy_(tq.clamp(-80.0, 80.0))
        self._fake_refresh(dt)

    def _fake_post_step(self):
        hist = self._contact_sensor._raw["net_forces_w_history"]
        forces = self._contact_sensor._raw["net_forces_w"]
        hist[:, :-1] = hist[:, 1:].clone()
        hist[:, -1] = forces

    # ---- DirectRLEnv API ------------------------------------------------------------
    def _reset_idx(self, env_ids):
        ids = torch.as_tensor(env_ids, dtype=torch.long).reshape(-1)
        self.scene.reset(ids)
        if getattr(self, "event_manager", None) is not None:
            self.event_manager.apply(mode="reset", env_ids=ids)
        self.episode_length_buf[ids] = 0

    def reset(self, seed=None, options=None):
        if seed is not None:
            torch.manual_seed(int(seed))
        ids = torch.arange(self._num_envs, dtype=torch.long)
        self._reset_idx(ids)
        self.scene.write_data_to_sim()
        self._fake_refresh(0.0)
        self.obs_buf = self._get_observations()
        return self.obs_buf, self.extras

    def step(self, actions):
        actions = torch.as_tensor(actions, dtype=torch.float32, device=self._device)
        self._pre_physics_step(actions)
        for sub in range(int(self.cfg.decimation)):
            self._apply_action()
            self.scene.write_data_to_sim()
            self._fake_physics_substep(float(self.cfg.sim.dt), sub)
        self._fake_post_step()
        self.episode_length_buf += 1
        self.common_step_counter += 1
        self.reset_terminated[:], self.reset_time_outs[:] = self._get_dones()
        self.reset_buf = self.reset_terminated | self.reset_time_outs
        self.reward_buf = self._get_rewards()
        reset_ids = self.reset_buf.nonzero(as_tuple=False).squeeze(-1).long()
        if reset_ids.numel() > 0:
            self._reset_idx(reset_ids)
            self._fake_refresh(0.0)
        if self.event_manager is not None:
            self.event_manager.apply(mode="interval", dt=self.step_dt)
        self.obs_buf = self._get_observations()
        return self.obs_buf, self.reward_buf, self.reset_terminated, self.reset_time_outs, self.extras

    def close(self):
        return None

    def seed(self, seed=-1):
        torch.manual_seed(int(seed))
        return int(seed)


class _FastDepthGen:
    """Fake Mid360 depth sensor: keeps the real interface/shape, returns zero depth."""

    def __init__(self, num_envs: int, vertical: int = 25, horizontal: int = 60, device="cpu"):
        self._zeros = torch.zeros(num_envs, vertical, horizontal, device=device)

    def update(self, step_counter):
        return None

    def get_depth_image(self):
        return self._zeros

    def set_occlusion_level(self, env_ids, levels):
        return None

    def reset(self, env_ids):
        return None


class FakeVecEnvWrapper:
    """Exposes only what Lab 3.0 RslRlVecEnvWrapper exposes."""

    def __init__(self, env):
        from tensordict import TensorDict

        self._TensorDict = TensorDict
        self.env = env
        self.num_envs = env.num_envs
        self.device = env.device
        self.max_episode_length = env.max_episode_length
        self.num_actions = int(env.cfg.action_space)
        env.reset()

    @property
    def unwrapped(self):
        return self.env

    @property
    def episode_length_buf(self):
        return self.env.episode_length_buf

    @episode_length_buf.setter
    def episode_length_buf(self, value):
        self.env.episode_length_buf = value

    def seed(self, seed=-1):
        return self.env.seed(seed)

    def get_observations(self):
        return self._TensorDict(self.env.obs_buf, batch_size=[self.num_envs])

    def reset(self):
        obs, extras = self.env.reset()
        return self._TensorDict(obs, batch_size=[self.num_envs]), extras

    def step(self, actions):
        obs, rew, terminated, truncated, extras = self.env.step(actions)
        dones = (terminated | truncated).to(dtype=torch.long)
        extras["time_outs"] = truncated
        return self._TensorDict(obs, batch_size=[self.num_envs]), rew, dones, extras

    def close(self):
        return self.env.close()


def _make_cfg(config_name: str = "joint_body_v1", num_envs: int = 24, arm_occlusion_mask: bool = False):
    from policy.locomotion.tasks.whole_body_v1.config import load_config

    body_cfg = copy.deepcopy(load_config(config_name))
    terrain_sensor = body_cfg["switches"]["terrain_sensor"]
    pattern = SimpleNamespace(
        vertical_fov_deg=(-4.5, 45.5),
        horizontal_fov_deg=(-60.0, 60.0),
        vertical_num_rays=25,
        horizontal_num_rays=60,
    )
    mid360 = SimpleNamespace(
        pattern_cfg=pattern,
        max_distance=2.0,
        offset=SimpleNamespace(pos=(0.275, 0.0, 0.148), rot=(1.0, 0.0, 0.0, 0.0)),
    )
    height_scanner = SimpleNamespace(
        pattern_cfg=SimpleNamespace(size=(2.0 - 2e-9, 1.5 - 2e-9), resolution=0.1)
    )
    height_small = SimpleNamespace(pattern_cfg=SimpleNamespace(size=(0.4, 0.3), resolution=0.1))
    sub_terrains = {"parkour_flat": SimpleNamespace(proportion=1.0)}
    if config_name.startswith("joint_body_v3"):
        import numpy as np

        pool_path = _SCRATCH / "v3_target_pool_placeholder.npz"
        if not pool_path.is_file():
            rng = np.random.default_rng(11)
            pool_arrays = {}
            for family in ("low", "high", "floor"):
                pos = rng.uniform([0.3, -0.3, -0.2], [0.7, 0.3, 0.2], size=(32, 3)).astype(np.float32)
                quat = np.zeros((32, 4), dtype=np.float32)
                quat[:, 3] = 1.0
                pool_arrays[f"{family}_pos"] = pos
                pool_arrays[f"{family}_quat"] = quat
            np.savez(pool_path, **pool_arrays)
        body_cfg["targets"]["pool_npz"] = str(pool_path)
        body_cfg["targets"]["look_pose_file"] = str(
            _REPO / "policy/locomotion/tasks/whole_body_v1/tests/data/look_poses_placeholder.yaml"
        )
        ground = body_cfg["ground"]
        hard_share = float(ground["hard_share"])
        flat_name = str(ground["flat_terrain"])
        hard_names = list(ground["hard_terrains"])
        sub_terrains = {flat_name: SimpleNamespace(proportion=1.0 - hard_share)}
        for name in hard_names:
            sub_terrains[name] = SimpleNamespace(proportion=hard_share / len(hard_names))
    terrain = SimpleNamespace(
        terrain_generator=SimpleNamespace(
            num_rows=1,
            num_cols=len(sub_terrains),
            vertical_scale=0.005,
            sub_terrain_border_width=0.5,
            size=(9.0, 9.0),
            sub_terrains=sub_terrains,
        )
    )
    rewards = SimpleNamespace(
        track_lin_vel_xy_exp=2.0,
        track_ang_vel_z_exp=1.0,
        lin_vel_z_l2_initial=-2.0,
        lin_vel_z_l2_final=0.0,
        lin_vel_z_l2_start_iteration=0,
        lin_vel_z_l2_end_iteration=1500,
        ang_vel_xy_l2=-0.05,
        joint_acc_l2=-1e-7,
        joint_power=-2e-5,
        joint_torques_l2=-1e-4,
        base_height_l2_initial=-1.0,
        base_height_l2_final=-10.0,
        base_height_l2_start_iteration=0,
        base_height_l2_end_iteration=5000,
        action_rate_l2=-0.01,
        action_smoothness_l2=-0.01,
        undesired_contacts=-1.0,
        undesired_contact_threshold=5.0,
        joint_pos_limits=-2.0,
        feet_regulation=-0.05,
        hip_pos_penalty_l1=-0.05,
        joint_pos_penalty_l1=-0.01,
        base_height_target=0.38,
    )
    return SimpleNamespace(
        config_name=config_name,
        stage="short",
        play=False,
        is_play_env=False,
        arm_aware=True,
        arm_interface="joint_targets",
        arm_config=None,
        arm_occlusion_mask=arm_occlusion_mask,
        action_space=18,
        action_scale=0.25,
        action_target_clip=(-100.0, 100.0),
        body_config=body_cfg,
        config_hash="test",
        hand_goal_seen=True,
        hand_rewards=True,
        arm_driver="policy",
        terrain_sensor=terrain_sensor,
        network=body_cfg["switches"]["network"],
        warm_start=False,
        reward_table=body_cfg["switches"]["reward_table"],
        episode_length_s=25.0,
        decimation=1,
        sim=SimpleNamespace(dt=0.02, render_interval=1, device="cpu", gravity=(0.0, 0.0, -9.81)),
        num_obs_hist=10,
        obs_proprio_dim=77,
        observation_space=1236,
        num_depth_stack=2,
        depth_delay=1,
        depth_update_freq=5,
        lidar_num_stacked=10,
        lidar_noise_std=0.005,
        lidar_bottom_dropout_fraction=0.05,
        cmd_resample_interval=(4.0, 4.0),
        rewards=rewards,
        scene=SimpleNamespace(
            num_envs=num_envs,
            mid360=mid360,
            height_scanner=height_scanner,
            height_scanner_small=height_small,
            terrain=terrain,
        ),
    )


@pytest.fixture(scope="module")
def sim_ctx():
    _SCRATCH.mkdir(parents=True, exist_ok=True)
    # pose set npz for the real env init
    import numpy as np

    pose_npz = _SCRATCH / "reachable_pose_set.npz"
    poses = np.array(
        [
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.2, 1.3, 1.0, 0.1, -0.1, 0.3],
            [-0.3, 0.5, 0.4, -0.2, 0.2, -0.4],
            [0.4, 1.8, 1.4, 0.3, 0.0, -0.2],
            [-0.5, 2.2, 1.6, -0.1, 0.4, 0.1],
            [0.1, 0.8, 0.7, 0.0, -0.3, 0.5],
            [0.6, 1.0, 1.2, 0.4, 0.2, -0.1],
            [-0.2, 1.5, 0.9, -0.3, -0.2, 0.0],
        ],
        dtype=np.float32,
    )
    np.savez(pose_npz, poses=poses)

    saved = dict(sys.modules)
    added = _install_fake_isaaclab()
    gym_mod = types.ModuleType("gymnasium")
    gym_mod.spaces = SimpleNamespace(flatdim=lambda space: int(space.shape[0]))
    sys.modules["gymnasium"] = gym_mod
    # stub env cfg modules so the real env module imports without the full Lab configs
    cfg_stub = types.ModuleType("policy.locomotion.plugins.jeplo_lab3.env.tasks.go2_loco_env_cfg")
    cfg_stub.Go2LocoEnvCfg = type("Go2LocoEnvCfg", (), {})
    cfg_stub._make_play = lambda cfg: None
    sys.modules[cfg_stub.__name__] = cfg_stub
    wb_cfg_stub = types.ModuleType("policy.locomotion.plugins.jeplo_lab3.env.tasks.whole_body_env_cfg")
    wb_cfg_stub.WholeBodyEnvCfg = type("WholeBodyEnvCfg", (), {})
    sys.modules[wb_cfg_stub.__name__] = wb_cfg_stub
    # RL deps stubs (same as rl/tests/test_whole_body_algorithm.py)
    from torch import nn

    if "rsl_rl" not in sys.modules and importlib.util.find_spec("rsl_rl") is None:
        rsl = types.ModuleType("rsl_rl")
        utils = types.ModuleType("rsl_rl.utils")
        utils.resolve_nn_activation = lambda name: {"elu": nn.ELU, "relu": nn.ReLU, "silu": nn.SiLU}[name.lower()]()
        utils.resolve_optimizer = lambda name: torch.optim.Adam
        utils.reduce_gradients_in_buckets = lambda *a, **k: None
        env_mod = types.ModuleType("rsl_rl.env")
        env_mod.VecEnv = type("VecEnv", (), {})
        runners = types.ModuleType("rsl_rl.runners")

        class OnPolicyRunner:
            @staticmethod
            def _configure_multi_gpu(runner_obj):
                runner_obj.is_distributed = False
                runner_obj.gpu_world_size = 1
                runner_obj.gpu_global_rank = 0

        runners.OnPolicyRunner = OnPolicyRunner
        logger_mod = types.ModuleType("rsl_rl.utils.logger")
        logger_mod.Logger = type("Logger", (), {})
        rsl.utils = utils
        rsl.env = env_mod
        rsl.runners = runners
        sys.modules.update(
            {
                "rsl_rl": rsl,
                "rsl_rl.utils": utils,
                "rsl_rl.env": env_mod,
                "rsl_rl.runners": runners,
                "rsl_rl.utils.logger": logger_mod,
            }
        )
    if "lejepa" not in sys.modules and importlib.util.find_spec("lejepa") is None:
        lej = types.ModuleType("lejepa")
        univ = types.ModuleType("lejepa.univariate")

        class EppsPulley(nn.Module):
            def __init__(self, *a, **k):
                super().__init__()
                self.register_buffer("t", torch.zeros(17))
                self.register_buffer("phi", torch.zeros(17))
                self.register_buffer("weights", torch.zeros(17))

        univ.EppsPulley = EppsPulley
        mult = types.ModuleType("lejepa.multivariate")

        class SlicingUnivariateTest(nn.Module):
            def __init__(self, univariate_test=None, num_slices=512, **k):
                super().__init__()
                self.univariate_test = univariate_test if univariate_test is not None else EppsPulley()
                self.register_buffer("global_step", torch.tensor(0.0))

            def forward(self, x):
                return torch.zeros((), device=x.device)

        mult.SlicingUnivariateTest = SlicingUnivariateTest
        lej.univariate = univ
        lej.multivariate = mult
        sys.modules.update({"lejepa": lej, "lejepa.univariate": univ, "lejepa.multivariate": mult})

    from policy.locomotion.plugins.jeplo_lab3.env.tasks import whole_body_env as wb_env

    arm_cfg = wb_env.load_arm_aware_config()
    arm_cfg = copy.deepcopy(arm_cfg)
    arm_cfg["reachable_pose_set"]["npz_path"] = str(pose_npz)
    wb_env.load_arm_aware_config = lambda: copy.deepcopy(arm_cfg)

    yield SimpleNamespace(
        wb_env=wb_env,
        arm_cfg=arm_cfg,
        pose_npz=pose_npz,
        FakeDirectRLEnv=FakeDirectRLEnv,
        wrapper_cls=FakeVecEnvWrapper,
        cfg_builder=_make_cfg,
    )
    wb_env.load_arm_aware_config = wb_env.__dict__.get("_orig_arm_cfg_loader", wb_env.load_arm_aware_config)
    for name in list(sys.modules):
        if name not in saved and (name == "isaaclab" or name.startswith("isaaclab.")):
            del sys.modules[name]


def _make_real_env(sim_ctx, *, config_name="joint_body_v1", num_envs=24, arm_occlusion_mask=False):
    cfg = sim_ctx.cfg_builder(config_name=config_name, num_envs=num_envs, arm_occlusion_mask=arm_occlusion_mask)
    env = sim_ctx.wb_env.WholeBodyEnv(cfg)
    if cfg.terrain_sensor == "lidar":
        env._spherical_depth_gen = _FastDepthGen(env.num_envs, 25, 60, env.device)
    return env, sim_ctx.wrapper_cls(env), cfg


def test_real_env_init_reset_step_and_state_moves(sim_ctx):
    t0 = __import__("time").monotonic()
    env, wrapper, cfg = _make_real_env(sim_ctx, num_envs=8)
    obs = wrapper.get_observations()
    assert tuple(obs["policy"].shape) == (8, 1236)
    assert tuple(obs["depth"].shape) == (8, 2, 25, 60)
    assert tuple(wrapper.episode_length_buf.shape) == (8,)
    # joints follow targets, base height/tilt moves, some envs fall
    root_before = env.body_state()["root_pos_w"].clone()
    hand_before = env.hand_state()[0].clone()
    actions = torch.zeros(8, 18)
    actions[:, 0] = 1.0
    actions[:, 8] = 1.0  # arm joint1
    reset_seen = False
    for _ in range(25):
        out = wrapper.step(actions)
        obs_td, rewards, dones, extras = out
        assert tuple(obs_td["policy"].shape) == (8, 1236)
        assert torch.isfinite(rewards).all()
        assert torch.isfinite(extras["reward_heads"]).all()
        assert torch.isfinite(extras["log"].get("Episode_Reward/track_lin_vel_xy_exp", torch.tensor(0.0)))
        reset_seen = reset_seen or bool(dones.any())
    state = env.body_state()
    assert torch.isfinite(state["joint_pos"]).all()
    assert not torch.allclose(state["root_pos_w"][:, 2], root_before[:, 2])
    assert not torch.allclose(env.hand_state()[0], hand_before)
    assert bool(env.fall_mask().any())
    assert reset_seen
    print(f"real env 25 steps: {__import__('time').monotonic() - t0:.2f}s")


# --------------------------------------------------------------------------- runner integration
def _make_runner(
    sim_ctx,
    config_name: str,
    tmp_path: Path,
    *,
    num_envs: int = 24,
    stage: str = "short",
    num_steps: int = 24,
    iterations: int = 3,
    stage_clock=None,
    time_budget_s=None,
):
    from policy.locomotion.plugins.jeplo_lab3.rl.train_whole_body import (
        load_training_config,
    )
    from policy.locomotion.plugins.jeplo_lab3.rl.whole_body_runner import (
        WholeBodyRunner,
    )
    from policy.locomotion.tasks.whole_body_v1.config import load_config

    task_cfg = load_config(config_name)
    env, wrapper, env_cfg = _make_real_env(sim_ctx, config_name=config_name, num_envs=num_envs)
    train_cfg = copy.deepcopy(load_training_config(config_name))
    train_cfg["training"].update(
        {
            "num_envs": num_envs,
            "num_steps_per_env": num_steps,
            "iterations": iterations,
            "save_interval": 100,
            "export_onnx_on_save": False,
        }
    )
    train_cfg["algorithm"].update({"num_learning_epochs": 1, "num_mini_batches": 1})
    train_cfg["run"]["quick_test_minutes"] = 1e9
    train_cfg["_smoke"] = True
    log_dir = tmp_path / "log"
    runner = WholeBodyRunner(
        wrapper,
        train_cfg,
        task_cfg,
        log_dir=str(log_dir),
        device="cpu",
        stage=stage,
        stage_clock=stage_clock,
        time_budget_s=time_budget_s,
    )
    return runner, env, wrapper, env_cfg, task_cfg, train_cfg, log_dir


@pytest.mark.skipif(not os.environ.get("CERBERUS_S22_CKPT"), reason="CERBERUS_S22_CKPT unset")
def test_v2_resume_from_s22_checkpoint_on_fake_sim_has_finite_losses(sim_ctx, tmp_path):
    ckpt = Path(os.environ["CERBERUS_S22_CKPT"])
    assert ckpt.is_file(), ckpt
    saved = torch.load(ckpt, map_location="cpu", weights_only=False)
    saved_updates = int(saved["updates_done"])
    assert saved["config_hash"] == "244a509f9bd6"
    runner, env, wrapper, env_cfg, task_cfg, train_cfg, log_dir = _make_runner(
        sim_ctx, "joint_body_v2", tmp_path, stage="long", num_envs=24, num_steps=24, iterations=3,
        time_budget_s=7200.0,
    )
    runner.load(str(ckpt), load_optimizer=True, fresh_clock=True)
    assert runner.alg.updates_done == saved_updates
    assert runner.current_learning_iteration == saved_updates
    assert runner.stage_clock.stage == "full" and runner.stage_clock.elapsed_total_s == 0.0
    assert runner.resume_events and runner.resume_events[0]["action_noise_reset"] == {}
    result = runner.learn(3)
    assert result["updates_run"] == 3
    assert runner.alg.updates_done == saved_updates + 3
    assert all(math.isfinite(float(v)) for v in runner.last_loss_dict.values())
    records = [json.loads(line) for line in (log_dir / "metrics.jsonl").read_text().splitlines() if line.strip()]
    assert len(records) == 3
    for rec in records:
        assert all(math.isfinite(float(v)) for v in rec["losses"].values())
        assert rec["stage"] == "full" and rec["disturb"] is True
    per_term = {}
    for rec in records:
        per_term.update(
            {k: v for k, v in rec.get("extras_log", {}).items() if k.startswith("Episode_Reward/")}
        )
    for key in (
        "Episode_Reward/hand_position_tracking",
        "Episode_Reward/hand_angle_tracking",
        "Episode_Reward/level_body",
    ):
        assert key in per_term and math.isfinite(per_term[key]), (key, sorted(per_term))


def test_runner_short_three_updates_quick_test_save_reload_one_update(sim_ctx, tmp_path):
    import time

    t0 = time.monotonic()
    runner, env, wrapper, env_cfg, task_cfg, train_cfg, log_dir = _make_runner(
        sim_ctx, "joint_body_v1", tmp_path, stage="short"
    )
    assert runner.num_obs == 1236
    ckpt = os.environ.get("CERBERUS_V21_CKPT")
    warm_started = False
    if ckpt and Path(ckpt).is_file():
        runner.load(ckpt, load_optimizer=False)
        warm_started = True
        # An outside checkpoint is never a rollback target; learn() saves its own first.
        assert runner.last_good_checkpoint is None
    learn_result = runner.learn(3)
    assert learn_result["updates_run"] == 3
    assert Path(runner.last_good_checkpoint).parent == log_dir
    metrics_path = log_dir / "metrics.jsonl"
    assert metrics_path.is_file()
    records = [json.loads(line) for line in metrics_path.read_text().splitlines() if line.strip()]
    assert len(records) >= 3
    for rec in records:
        assert all(math.isfinite(float(v)) for v in rec["losses"].values())
        assert math.isfinite(rec["mean_reward_loco"]) and math.isfinite(rec["mean_reward_hand"])
        assert math.isfinite(rec["median_hand_pos_error_m"])
        assert math.isfinite(rec["median_hand_rot_error_rad"])
    assert any(abs(r["mean_reward_loco"]) > 0.0 or abs(r["mean_reward_hand"]) > 0.0 for r in records)
    per_term = {}
    for rec in records:
        for key, value in rec.get("extras_log", {}).items():
            if key.startswith("Episode_Reward/"):
                per_term[key] = value
    assert per_term, f"metrics.jsonl has no per-term Episode_Reward entries: {records[-1].get('extras_log')}"
    assert all(math.isfinite(v) for v in per_term.values())
    # quick test (10 s = 500 steps, 8 envs per group), deterministic student policy
    qt = runner.quick_test()
    assert qt["steps"] == 500 and qt["n_per_group"] == 8
    assert len(qt["groups"]) == 3 and all(g["n"] == 8 for g in qt["groups"])
    assert all(math.isfinite(g["median_pos_error_m"]) for g in qt["groups"])
    assert (log_dir / "quick_tests.jsonl").is_file()
    assert not env._quick_active
    assert torch.all(env.quick_test_groups == -1)
    # save, reload, one more update
    saved = runner.save(str(log_dir / "saved_model.pt"))
    assert Path(saved).is_file() and (log_dir / "saved_model.info.yaml").is_file()
    runner.load(saved, load_optimizer=True)
    result2 = runner.learn(1)
    assert result2["updates_run"] == 1
    records2 = [json.loads(line) for line in metrics_path.read_text().splitlines() if line.strip()]
    assert len(records2) > len(records)
    assert all(math.isfinite(float(v)) for v in records2[-1]["losses"].values())
    elapsed = time.monotonic() - t0
    print(f"short runner integration {elapsed:.1f}s warm_started={warm_started}")


def test_runner_debug_provider_and_long_stage_clock_gating(sim_ctx, tmp_path):
    import time

    from policy.locomotion.tasks.whole_body_v1.config import load_config
    from policy.locomotion.tasks.whole_body_v1.stages import StageClock

    t0 = time.monotonic()
    task_cfg = load_config("joint_body_debug")
    assert task_cfg["switches"]["terrain_sensor"] == "none"
    assert task_cfg["switches"]["network"] == "shared_mlp"
    assert task_cfg["switches"]["reward_table"] == "paper"
    assert task_cfg["observation"]["history_length"] == 10
    clock_cfg = copy.deepcopy(task_cfg)
    clock_cfg["stages"]["max_stage_time_h"] = 1e-9  # tiny stage duration: one update per stage
    clock = StageClock(clock_cfg, stage="slow", time_budget_s=0.1)

    runner, env, wrapper, env_cfg, task_cfg, train_cfg, log_dir = _make_runner(
        sim_ctx,
        "joint_body_debug",
        tmp_path,
        stage="long",
        num_steps=4,
        stage_clock=clock,
        time_budget_s=0.1,
    )
    assert runner.num_obs == 1236
    assert runner._estimator is None and runner.network == "shared_mlp"
    # Make hand-force pulses active and immediate on reset (simulator disturbance schedule).
    sampler = env._disturbance_sampler
    orig_sample_episode = sampler.sample_episode

    def _active_sample_episode(ids, stage):
        orig_sample_episode(ids, stage)
        sampler._force_active.fill_(True)
        sampler._event_timer.fill_(0.0)

    sampler.sample_episode = _active_sample_episode
    sampler._force_active.fill_(True)
    sampler._event_timer.fill_(0.0)

    learn_result = runner.learn(3)
    assert learn_result["updates_run"] == 3
    stages = [entry["stage"] for entry in runner.stage_log]
    assert stages[:3] == ["slow", "reach", "full"], stages
    assert runner.stage_clock.stage == "full"
    assert env._stage == "full" and env.disturbances_allowed()
    # pushes and hand forces only while allowed (the full stage, last third of updates)
    attempts = env.event_manager.push_attempts
    assert any(not a["allowed"] for a in attempts), attempts
    assert env.fake_push_events, "no push fired in allowed full stage"
    assert all(e["allowed"] and not e["quick"] and e["stage"] == "full" for e in env.fake_push_events), env.fake_push_events
    force_events = env.fake_force_events
    nonzero = [e for e in force_events if e["max_abs"] > 0.0]
    assert nonzero, "no hand force applied in allowed full stage"
    assert all(e["allowed"] and not e["quick"] for e in nonzero), nonzero
    assert all(e["max_abs"] == 0.0 for e in force_events if not e["allowed"]), "hand force applied while disallowed"
    # metrics finite; debug paper table logs per-term rewards on reset
    records = [json.loads(line) for line in (log_dir / "metrics.jsonl").read_text().splitlines() if line.strip()]
    assert len(records) == 3
    for rec in records:
        assert all(math.isfinite(float(v)) for v in rec["losses"].values())
        assert math.isfinite(rec["mean_reward_loco"]) and math.isfinite(rec["mean_reward_hand"])
    per_term = {}
    for rec in records:
        per_term.update({k: v for k, v in rec.get("extras_log", {}).items() if k.startswith("Episode_Reward/")})
    assert per_term and all(math.isfinite(v) for v in per_term.values())
    # quick test (shared MLP, no LiDAR) + save/reload/one more update
    qt = runner.quick_test()
    assert qt["steps"] == 500 and all(g["n"] == 8 for g in qt["groups"])
    assert all(math.isfinite(g["median_pos_error_m"]) for g in qt["groups"])
    saved = runner.save(str(log_dir / "debug_saved.pt"))
    runner.load(saved, load_optimizer=True)
    result2 = runner.learn(1)
    assert result2["updates_run"] == 1
    elapsed = time.monotonic() - t0
    print(f"debug long runner integration {elapsed:.1f}s")


# --------------------------------------------------------------------------- eval + body integration
def _load_eval_tool(filename: str, name: str):
    spec = importlib.util.spec_from_file_location(name, _REPO / "policy/locomotion/eval" / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _body_obs(obs, extras=None):
    d = {"policy": obs["policy"], "depth": obs["depth"]}
    return d


def test_body_fall_and_body_test_scripts_with_real_env(sim_ctx):
    """run_cell (cells 1, 8, P) + run_scenario low with both bodies, n=24 copies, steps=30."""
    import time

    t0 = time.monotonic()
    fall = _load_eval_tool("body_fall_test.py", "_wb_body_fall_test")
    btest = _load_eval_tool("body_test.py", "_wb_body_test")
    common = fall.common
    card = common.load_card("go2_arx5_locomotion_v2_1")
    body = common.load_body_backend("go2_arx5_locomotion_v2_1", random_init=True, device="cpu")
    env, wrapper, env_cfg = _make_real_env(sim_ctx, config_name="joint_body_v1", num_envs=24)

    cfg = common.load_eval_config("body_fall_test.yaml")
    cells = {c["id"]: c for c in fall.resolve_cells(cfg)}
    replay = fall._synthetic_replay()
    capability_cfg = None
    results = {}
    for cid in ("1", "8", "P"):
        cell = copy.deepcopy(cells[cid])
        cell["n"] = 24
        cell["steps"] = 30
        if cid == "P":
            capability_cfg = fall.arm_core.load_capability(_REPO / "configs/capabilities/jeplo_adapted.yaml")
        res = fall.run_cell(
            wrapper,
            body,
            card,
            cell,
            replay=replay,
            cfg=cfg,
            body_name="go2_arx5_locomotion_v2_1",
            capability_cfg=capability_cfg,
            write_logs=False,
        )
        assert res["id"] == cid and res["n"] == 24 and res["steps"] == 30
        assert res["joint_names"] == common.policy_joint_names()
        assert 0 <= res["no_fall"] <= 24
        assert isinstance(res["no_fall_rate"], float) and math.isfinite(res["no_fall_rate"])
        assert "tilt" in res["fall_reasons"] and "drop" in res["fall_reasons"]
        assert res["leg_gains_spec"] == cell["leg_gains_spec"]
        results[cid] = res
    assert "P" in results and capability_cfg is not None

    # standing_low scenario in body_test, n=24 / steps=30 copies, both bodies
    tcfg = common.load_eval_config("body_test.yaml")
    scen = {s["name"]: s for s in btest.resolve_scenarios(tcfg)}["standing_low"]
    scen = copy.deepcopy(scen)
    scen["n"] = 24
    scen["steps"] = 30
    treplay = btest._synthetic_replay()
    for bname in ("go2_arx5_locomotion_v2_1", "go2_arx5_joint_body_v1"):
        card_b = common.load_card(bname)
        body_b = common.load_body_backend(bname, random_init=True, device="cpu")
        res = btest.run_scenario(
            wrapper,
            body_b,
            card_b,
            scen,
            tcfg,
            treplay,
            body_name=bname,
            write_logs=False,
        )
        assert res["name"] == "standing_low" and res["n"] == 24 and res["steps"] == 30
        assert res["payload_applied"] is True
        # steps=30 is 0.6 s, all inside the 2 s metric skip window
        assert res["metrics_window"]["n_samples"] == 0
        assert res["hand_position_error_m"]["median"] is None
        assert res["hand_orientation_error_rad"]["median"] is None
        assert 0 <= res["no_fall"] <= 24
        assert "no_fall_rate" in res
    print(f"body eval integration {time.monotonic() - t0:.2f}s")


def _snapshot_robot(raw_env):
    robot = raw_env._robot
    return (
        {k: v.clone() for k, v in robot._raw.items()},
        robot._targets.clone(),
        robot._raw_yaw.clone(),
        robot._raw_root_z_prev.clone(),
        raw_env._actions.clone(),
        raw_env._previous_actions.clone(),
        raw_env._previous_previous_actions.clone(),
    )


def _restore_robot(raw_env, snap):
    raw, targets, yaw, zprev, a, ap, app = snap
    robot = raw_env._robot
    for k, v in raw.items():
        robot._raw[k].copy_(v)
    robot._targets.copy_(targets)
    robot._raw_yaw.copy_(yaw)
    robot._raw_root_z_prev.copy_(zprev)
    raw_env._actions.copy_(a)
    raw_env._previous_actions.copy_(ap)
    raw_env._previous_previous_actions.copy_(app)


def _roll_one_step(raw_env, actions):
    raw_env._pre_physics_step(actions.clone())
    raw_env._apply_action()
    raw_env._fake_physics_substep(float(raw_env.cfg.sim.dt), 0)
    return raw_env._robot._raw["joint_pos"].clone()


def test_joint_by_name_through_bodies_and_env_actions(sim_ctx):
    """Both bodies' targets and raw arm actions move exactly their named joint in the fake."""
    fall = _load_eval_tool("body_fall_test.py", "_wb_body_fall_test_names")
    common = fall.common
    env, wrapper, env_cfg = _make_real_env(sim_ctx, config_name="joint_body_v1", num_envs=8)
    raw = env
    _out = wrapper.reset()
    obs_policy = _out[0] if isinstance(_out, tuple) else _out
    mapping = common.action_mapping("joint_body_v1")
    runtime_names = list(RUNTIME_JOINT_NAMES)
    leg_runtime = torch.tensor(raw._leg_joint_ids, dtype=torch.long)
    arm_runtime = torch.tensor(raw._arm_joint_ids, dtype=torch.long)
    ok = []
    for bname in ("go2_arx5_locomotion_v2_1", "go2_arx5_joint_body_v1"):
        body = common.load_body_backend(bname, random_init=True, device="cpu")
        body.reset(list(range(8)))
        state = raw.body_state()
        hp, hq = raw.hand_state()
        cmd = torch.cat(
            [
                torch.as_tensor(hp, dtype=torch.float32),
                torch.as_tensor(hq, dtype=torch.float32),
                torch.zeros(8, 2),
                torch.zeros(8, 1),
            ],
            dim=-1,
        )
        with torch.no_grad():
            targets = body.act({"policy": obs_policy["policy"], "depth": obs_policy["depth"]}, cmd)
        targets = torch.as_tensor(targets, dtype=torch.float32).clone()
        assert tuple(targets.shape) == (8, 18)
        # policy target on FL_thigh (POLICY_JOINT_NAMES index 4) moves only FL_thigh in fake
        fl_idx = common.policy_joint_names().index("FL_thigh_joint")
        t_pert = targets.clone()
        t_pert[:, fl_idx] += 0.2
        a_base = torch.as_tensor(common.targets_to_actions(targets.numpy(), mapping), dtype=torch.float32)
        a_pert = torch.as_tensor(common.targets_to_actions(t_pert.numpy(), mapping), dtype=torch.float32)
        snap = _snapshot_robot(raw)
        after_base = _roll_one_step(raw, a_base)
        _restore_robot(raw, snap)
        after_pert = _roll_one_step(raw, a_pert)
        diff = (after_pert - after_base).abs().max(dim=0).values
        moved = [runtime_names[i] for i in range(diff.shape[0]) if float(diff[i]) > 1e-6]
        assert moved == ["FL_thigh_joint"], f"{bname}: moved {moved} (diff {diff.tolist()})"
        assert float(diff[leg_runtime[fl_idx]]) > 1e-6
        ok.append((bname, "FL_thigh"))

        # raw arm action on joint3 (arm order index 2 -> action column 12+2) moves only joint3
        arm_idx = list(common.policy_joint_names()).index("joint3")
        a_zero = torch.zeros(8, 18)
        a_arm = torch.zeros(8, 18)
        a_arm[:, arm_idx] = 0.2
        snap = _snapshot_robot(raw)
        after_zero = _roll_one_step(raw, a_zero)
        _restore_robot(raw, snap)
        after_arm = _roll_one_step(raw, a_arm)
        diff = (after_arm - after_zero).abs().max(dim=0).values
        moved = [runtime_names[i] for i in range(diff.shape[0]) if float(diff[i]) > 1e-6]
        assert moved == ["joint3"], f"{bname}: arm action moved {moved}"
        ok.append((bname, "joint3"))
    assert len(ok) == 4


def test_warm_start_first_leg_targets_match_v21_on_zero_hand_block(sim_ctx, tmp_path):
    ckpt = os.environ.get("CERBERUS_V21_CKPT")
    if not ckpt or not Path(ckpt).is_file():
        pytest.skip("CERBERUS_V21_CKPT unset or missing")
    from policy.locomotion.jeplo_layout.layout_spec import arm_aware_layout

    fall = _load_eval_tool("body_fall_test.py", "_wb_body_fall_test_warm")
    common = fall.common
    old_eval = _load_eval_tool("../plugins/jeplo_lab3/rl/eval/eval_jeplo_lab3.py", "_wb_old_jeplo_eval")

    # new env + warm-started runner
    runner, env, wrapper, env_cfg, task_cfg, train_cfg, log_dir = _make_runner(
        sim_ctx, "joint_body_v1", tmp_path, num_envs=2, stage="short", num_steps=4
    )
    runner.load(ckpt, load_optimizer=False)
    # zero hand block in the env (goal_seen false), reset clean history
    env.cfg.hand_goal_seen = False
    out = wrapper.reset()
    obs_td = out[0] if isinstance(out, tuple) else out
    policy_obs = obs_td["policy"].to(torch.float32)
    depth = obs_td["depth"].to(torch.float32)
    assert tuple(policy_obs.shape) == (2, 1236)
    # hand block columns (current frame hand slice 62:77 and history hand cols) are zero
    assert torch.all(policy_obs[:, 62:77] == 0)
    cur = policy_obs[:, :770].reshape(2, 10, 77)
    assert torch.all(cur[:, :, 62:77] == 0)

    n = 2
    device = "cpu"
    layout = runner._layout
    runner.policy.eval()
    runner._estimator.eval()
    with torch.no_grad():
        prop_new = runner._estimator_inputs(policy_obs)
        hidden_new = torch.zeros(n, runner._estimator.get_hidden_dim(), device=device)
        feat_new, _ = runner._estimator(prop_hist=prop_new, depth_stack=depth, hidden=hidden_new)
        new_actions = runner.policy.act_inference_student(policy_obs, feat_new)
    assert tuple(new_actions.shape) == (2, 18)

    # old v2.1 policy/estimator from the same checkpoint
    old_cfg = old_eval._CONFIG.load_config()
    old_layout = arm_aware_layout()
    old_policy, old_est, _interval = old_eval._load_jepo_policy(str(ckpt), old_layout, old_cfg, device)
    old_policy.eval()
    old_est.eval()
    # map new 1236 obs to old 1051 layout: first 62 columns of every history frame, height scan,
    # priv first 69, critic first 62 (hand block is zero).
    hist_new = policy_obs[:, :770].reshape(n, 10, 77)[:, :, :62].reshape(n, 620)
    height = policy_obs[:, 770:1070]
    priv = policy_obs[:, 1070:1159][:, :69]
    crit = policy_obs[:, 1159:1236][:, :62]
    old_obs = torch.cat([hist_new, height, priv, crit], dim=-1)
    assert tuple(old_obs.shape) == (n, 1051)
    with torch.no_grad():
        old_prop = old_policy.extract_student_proprio_hist(old_obs)
        hidden_old = torch.zeros(n, old_est.get_hidden_dim(), device=device)
        feat_old, _ = old_est(prop_hist=old_prop, depth_stack=depth, hidden=hidden_old)
        old_latent = old_policy.student_encoder(old_prop, feat_old)
        curr_old = old_prop[..., : old_layout.frame_dim]
        old_actions = old_policy.actor(torch.cat([curr_old, old_latent], dim=-1))
    assert tuple(old_actions.shape) == (2, 12)
    assert torch.allclose(feat_new, feat_old, atol=1e-5, rtol=1e-5), (feat_new - feat_old).abs().max()
    assert torch.allclose(new_actions[:, :12], old_actions, atol=1e-5, rtol=1e-5), (
        new_actions[:, :12] - old_actions
    ).abs().max()

    # first env step with the warm-started policy: leg targets match v2.1 for the same state
    mapping = common.action_mapping("joint_body_v1")
    offset = torch.as_tensor(mapping["offset"], dtype=torch.float32)
    scale = torch.as_tensor(mapping["scale"], dtype=torch.float32)
    motor_offset = env._motor_zero_offset[:, :12].clone()
    expected_old_leg = offset[:12] + scale[:12] * old_actions + motor_offset
    wrapper.step(new_actions.to(torch.float32))
    actual_leg = env._robot._targets[:, torch.as_tensor(env._leg_joint_ids, dtype=torch.long)]
    err = (actual_leg - expected_old_leg).abs().max()
    assert float(err) <= 1e-5, f"leg targets differ from v2.1 by {float(err)}"
    assert float((new_actions[:, :12] - old_actions).abs().max()) <= 1e-5


@pytest.mark.skipif(not os.environ.get("CERBERUS_V2_BODY_CKPT"), reason="CERBERUS_V2_BODY_CKPT unset")
def test_v2_body_checkpoint_loads_into_v3_runner_fresh_clock(sim_ctx, tmp_path):
    import copy as _copy

    from policy.locomotion.plugins.jeplo_lab3.rl.train_whole_body import load_training_config
    from policy.locomotion.plugins.jeplo_lab3.rl.whole_body_runner import WholeBodyRunner
    from policy.locomotion.tasks.whole_body_v1.config import load_config

    ckpt = Path(os.environ["CERBERUS_V2_BODY_CKPT"])
    assert ckpt.is_file(), ckpt
    task_v2 = load_config("joint_body_v2")
    task_v3 = load_config("joint_body_v3")
    env_v2, wrapper_v2, _ = _make_real_env(sim_ctx, config_name="joint_body_v2", num_envs=24)
    env_v3, wrapper_v3, _ = _make_real_env(sim_ctx, config_name="joint_body_v3", num_envs=24)
    assert bool(env_v3.hard_ground_mask.any()) and not bool(env_v3.hard_ground_mask.all())

    def _train_cfg(config_name: str):
        cfg = _copy.deepcopy(load_training_config(config_name))
        cfg["training"].update(
            {
                "num_envs": 24,
                "num_steps_per_env": 4,
                "iterations": 1,
                "save_interval": 100,
                "export_onnx_on_save": False,
            }
        )
        cfg["algorithm"].update({"num_learning_epochs": 1, "num_mini_batches": 1})
        cfg["run"]["quick_test_minutes"] = 1e9
        cfg["_smoke"] = True
        return cfg

    train_v2 = _train_cfg("joint_body_v2")
    train_v3 = _train_cfg("joint_body_v3")
    r2 = WholeBodyRunner(
        wrapper_v2, train_v2, task_v2, log_dir=str(tmp_path / "v2"), device="cpu",
        stage="long", time_budget_s=7200.0,
    )
    r3 = WholeBodyRunner(
        wrapper_v3, train_v3, task_v3, log_dir=str(tmp_path / "v3"), device="cpu",
        stage="long", time_budget_s=7200.0,
    )
    r2.load(str(ckpt), load_optimizer=True)
    r3.load(str(ckpt), load_optimizer=True, fresh_clock=True)

    assert r3.stage_clock.stage == "full"
    assert r3.stage_clock.elapsed_total_s == 0.0
    assert r3.alg.updates_done == int(torch.load(ckpt, map_location="cpu", weights_only=False)["updates_done"])
    assert r3.alg.updates_done < r3.alg.critic_only_until
    assert env_v3._terrain.terrain_levels[env_v3.hard_ground_mask].tolist() == [0] * int(
        env_v3.hard_ground_mask.sum()
    )
    assert env_v3.common_step_counter == 0

    gen = torch.Generator().manual_seed(13)
    obs = torch.randn(6, r2.num_obs, generator=gen)
    high_feat = torch.randn(6, r2.high_feature_dim, generator=gen)
    with torch.no_grad():
        teacher_v2 = r2.policy.act_inference(obs)
        teacher_v3 = r3.policy.act_inference(obs)
        student_v2 = r2.policy.act_inference_student(obs, high_feat)
        student_v3 = r3.policy.act_inference_student(obs, high_feat)
    assert torch.allclose(teacher_v2, teacher_v3, atol=1e-6, rtol=0.0)
    assert torch.allclose(student_v2, student_v3, atol=1e-6, rtol=0.0)
    learn_result = r3.learn(1)
    assert learn_result["updates_run"] == 1
    assert r3.last_loss_dict["critic_only"] == pytest.approx(1.0)
