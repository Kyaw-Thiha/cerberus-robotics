"""Torch-CPU fake-env tests: both bodies through the same test code with random weights."""

from __future__ import annotations

import importlib.util
import json
import math
import os
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from torch import nn


def _install_stubs():
    """rsl_rl and lejepa are absent in the CPU torch venv (they live on the GPU box)."""
    if "rsl_rl" not in sys.modules and importlib.util.find_spec("rsl_rl") is None:
        rsl = types.ModuleType("rsl_rl")
        utils = types.ModuleType("rsl_rl.utils")
        utils.resolve_nn_activation = lambda name: {"elu": nn.ELU, "relu": nn.ReLU, "silu": nn.SiLU}.get(
            str(name).lower(), nn.ELU
        )()
        rsl.utils = utils
        sys.modules.update({"rsl_rl": rsl, "rsl_rl.utils": utils})
    if "lejepa" not in sys.modules and importlib.util.find_spec("lejepa") is None:
        lej = types.ModuleType("lejepa")
        univ = types.ModuleType("lejepa.univariate")
        mult = types.ModuleType("lejepa.multivariate")

        class EppsPulley(nn.Module):
            def __init__(self, *args, **kwargs):
                super().__init__()
                self.register_buffer("t", torch.zeros(17))
                self.register_buffer("phi", torch.zeros(17))
                self.register_buffer("weights", torch.zeros(17))

        class SlicingUnivariateTest(nn.Module):
            def __init__(self, univariate_test=None, num_slices=512, **kwargs):
                super().__init__()
                self.univariate_test = univariate_test
                self.num_slices = num_slices
                self.register_buffer("global_step", torch.tensor(0.0))

            def forward(self, x):
                return torch.zeros((), device=x.device)

        univ.EppsPulley = EppsPulley
        mult.SlicingUnivariateTest = SlicingUnivariateTest
        lej.univariate = univ
        lej.multivariate = mult
        sys.modules.update({"lejepa": lej, "lejepa.univariate": univ, "lejepa.multivariate": mult})


_install_stubs()

_EVAL = Path(__file__).resolve().parents[1]
_REPO = _EVAL.parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


common = _load("_body_fake_common", _EVAL / "body_common.py")
body_test = _load("_body_fake_body_test", _EVAL / "body_test.py")
fall_test = _load("_body_fake_fall_test", _EVAL / "body_fall_test.py")
videos = _load("_body_fake_videos", _EVAL / "body_videos.py")
terrain_test = _load("_body_fake_terrain_test", _EVAL / "terrain_test.py")
compare_table = _load("_body_fake_compare_table", _EVAL / "compare_table.py")
terrain_scene = _load(
    "_body_fake_terrain_scene",
    _REPO / "policy/locomotion/plugins/jeplo_lab3/env/terrain/eval_terrains_cfg.py",
)

BODIES = ("go2_arx5_joint_body_v1", "go2_arx5_locomotion_v2_1")


@pytest.fixture(autouse=True)
def _synthetic_reachable_pose_set(tmp_path, monkeypatch):
    """A synthetic reachable-pose npz for CPU target sampling (the real file lives on the box)."""
    poses = np.zeros((8, 6), dtype=np.float32)
    path = tmp_path / "reachable_pose_set.npz"
    np.savez(path, poses=poses)
    monkeypatch.setattr(body_test.common, "reachable_pose_set_path", lambda: path)
    return path


def _synthetic_replay(delta: float = 0.15, frames: int = 60) -> dict:
    t = np.arange(frames, dtype=np.float64)[:, None]
    q = (t * delta) * np.ones((1, 6))
    return {
        "joint_positions": q,
        "episode_bounds": np.array([[0, frames]], dtype=np.int64),
        "joint_names": [f"joint{i}" for i in range(1, 7)],
        "dt": 0.05,
        "source_path": "synthetic",
        "source_sha256": "b" * 64,
    }


def _quat_to_matrix(q: np.ndarray) -> np.ndarray:
    x, y, z, w = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


class FakeEnv:
    """Strict torch-CPU WholeBodyEnv stand-in; only its methods live on the wrapper's ``unwrapped``."""

    def __init__(
        self,
        num_envs: int,
        card: dict,
        *,
        fall_envs=(),
        fall_from_step=-1,
        drop_from_tick=None,
        motion: bool = False,
        dt: float = 0.02,
        terrain_origins=None,
        terrain_names=None,
        trunk_envs=(),
        hard: bool = False,
        timeout_envs=(),
        timeout_from_step: int = -1,
    ):
        self.num_envs = int(num_envs)
        self.device = "cpu"
        self.motion = bool(motion)
        self.dt = float(dt)
        self.trunk_envs = {int(v) for v in trunk_envs}
        self.hard_ground_mask = torch.full((self.num_envs,), bool(hard), dtype=torch.bool)
        self.reset_time_outs = torch.zeros(self.num_envs, dtype=torch.bool)
        self.timeout_envs = {int(v) for v in timeout_envs}
        self.timeout_from_step = int(timeout_from_step)
        self.card = card
        self.mapping = common.action_mapping("joint_body_v1")
        self.offset = torch.as_tensor(self.mapping["offset"], dtype=torch.float32)
        self.scale = torch.as_tensor(self.mapping["scale"], dtype=torch.float32)
        self.soft_low = torch.as_tensor(self.mapping["arm_soft_low"], dtype=torch.float32)
        self.soft_high = torch.as_tensor(self.mapping["arm_soft_high"], dtype=torch.float32)
        self.kin = common.arm_kinematics()
        self.fall_envs = {int(v) for v in fall_envs}
        self.fall_from_step = int(fall_from_step)
        self.drop_from_tick = drop_from_tick
        n = self.num_envs
        self._robot = SimpleNamespace(
            data=SimpleNamespace(
                applied_torque=torch.zeros(n, 20),
                joint_pos=torch.zeros(n, 20),
                joint_vel=torch.zeros(n, 20),
            )
        )
        self._leg_joint_ids = list(range(12))
        self._arm_joint_ids = list(range(12, 18))
        self._contact_sensor = SimpleNamespace(data=SimpleNamespace(net_forces_w=torch.zeros(n, 20, 3)))
        self._feet_ids_cs = [0, 1, 2, 3]
        self.payload = torch.zeros(n)
        self._stiff_centre, self._damp_centre, self._gain_range = 25.0, 0.5, 0.1
        self._stiffness = torch.zeros(n, 12)
        self._damping = torch.zeros(n, 12)
        self._robot.actuators = {"legs": SimpleNamespace(stiffness=self._stiffness, damping=self._damping)}
        self._terrain = SimpleNamespace(
            env_origins=torch.zeros(n, 3),
            terrain_levels=torch.zeros(n, dtype=torch.long),
            terrain_generator_class=SimpleNamespace(
                terrain_origins=terrain_origins, terrain_names=terrain_names
            ),
        )
        self._env_terrain_cols = torch.zeros(n, dtype=torch.long)
        self._root_pos_w = torch.zeros(n, 3)
        self._root_pos_w[:, 2] = 0.38
        self._root_quat_w = torch.tensor([0.0, 0.0, 0.0, 1.0]).reshape(1, 4).expand(n, 4).clone()
        self._root_lin_vel_b = None
        self._root_ang_vel_b = None
        self._robot.write_root_pose_to_sim_index = self.write_root_pose_to_sim_index
        self._robot.write_root_velocity_to_sim_index = self.write_root_velocity_to_sim_index
        self._robot.write_joint_position_to_sim_index = self.write_joint_position_to_sim_index
        self._robot.write_joint_velocity_to_sim_index = self.write_joint_velocity_to_sim_index
        self._robot.write_joint_state_to_sim_index = self.write_joint_state_to_sim_index
        self._robot.write_root_pose_to_sim = self.write_root_pose_to_sim
        self._robot.write_root_velocity_to_sim = self.write_root_velocity_to_sim
        self._robot.write_joint_state_to_sim = self.write_joint_state_to_sim
        self._write_gains()
        self.ticks = 0
        self.seed_value = None
        self.override = torch.zeros(n, 6)
        self.override_mask = torch.zeros(n, dtype=torch.bool)
        p, q = common.stowed_hand_pose(np.zeros(6))
        self.hand_target_pos = torch.as_tensor(p, dtype=torch.float32).reshape(1, 3).expand(n, 3).clone()
        self.hand_target_quat = torch.as_tensor(q, dtype=torch.float32).reshape(1, 4).expand(n, 4).clone()
        self.base_lin_vel = torch.zeros(n, 2)
        self.yaw_rate = torch.zeros(n, 1)
        self.external = False
        self.reset_arm_q_history: list = []
        self.reset_command_history: list = []
        self.command_at_step: list = []
        self.leg_q = self.offset[:12].reshape(1, 12).expand(n, 12).clone()
        self.arm_q = torch.zeros(n, 6)
        self.leg_target = self.leg_q.clone()
        self.arm_target = self.arm_q.clone()

    def _write_gains(self, env_ids=None):
        n = self.num_envs
        mult = torch.zeros(n) if n <= 1 else torch.linspace(-1.0, 1.0, n)
        k = 1.0 + self._gain_range * mult
        stiff = self._stiff_centre * k.unsqueeze(-1).expand(n, 12)
        damp = self._damp_centre * k.unsqueeze(-1).expand(n, 12)
        if env_ids is None:
            self._stiffness.copy_(stiff)
            self._damping.copy_(damp)
        else:
            ids = torch.as_tensor(list(env_ids), dtype=torch.long)
            self._stiffness[ids] = stiff[ids]
            self._damping[ids] = damp[ids]

    def set_leg_gains(self, stiffness, damping, relative_range, env_ids=None):
        if not 0.0 <= float(relative_range) < 1.0:
            raise ValueError("relative_range must be in [0, 1)")
        self._stiff_centre, self._damp_centre, self._gain_range = float(stiffness), float(damping), float(relative_range)
        self._write_gains(env_ids)

    def _write_leg_gains(self, env_ids=None, kp=None, kd=None):
        self._write_gains(env_ids)

    def leg_gains(self):
        return self._stiffness.clone(), self._damping.clone()

    def set_payload_mass(self, mass_kg, env_ids=None):
        if env_ids is None:
            self.payload[:] = float(mass_kg)
        else:
            ids = torch.as_tensor(list(env_ids), dtype=torch.long)
            self.payload[ids] = float(mass_kg)

    def seed(self, seed: int):
        self.seed_value = int(seed)

    def _part(self, value, dim, n):
        t = torch.as_tensor(value, dtype=torch.float32)
        if t.ndim == 0:
            t = t.reshape(1, 1)
        if t.ndim == 1:
            t = t.reshape(1, dim)
        if t.shape[0] == 1 and n > 1:
            t = t.expand(n, dim)
        if t.shape != (n, dim):
            raise ValueError(f"part shape {tuple(t.shape)} != ({n},{dim})")
        return t

    def set_command(self, hand_pos, hand_quat, base_lin_vel, base_yaw_rate, env_ids=None):
        n = self.num_envs
        hp = self._part(hand_pos, 3, n)
        hq = self._part(hand_quat, 4, n)
        lv = self._part(base_lin_vel, 2, n)
        yr = self._part(base_yaw_rate, 1, n)
        if env_ids is None:
            self.hand_target_pos = hp.clone()
            self.hand_target_quat = hq.clone()
            self.base_lin_vel = lv.clone()
            self.yaw_rate = yr.clone()
        else:
            ids = torch.as_tensor(list(env_ids), dtype=torch.long)
            self.hand_target_pos[ids] = hp[ids]
            self.hand_target_quat[ids] = hq[ids]
            self.base_lin_vel[ids] = lv[ids]
            self.yaw_rate[ids] = yr[ids]
        self.external = True

    def release_command(self):
        self.external = False
        self.override_mask[:] = False

    def set_arm_joint_targets(self, q, env_ids=None):
        n = self.num_envs
        t = torch.as_tensor(q, dtype=torch.float32)
        if t.ndim == 1:
            t = t.reshape(1, 6)
        if t.shape[0] == 1 and n > 1:
            t = t.expand(n, 6)
        if t.shape != (n, 6):
            raise ValueError(f"arm targets shape {tuple(t.shape)} != ({n},6)")
        t = torch.minimum(torch.maximum(t, self.soft_low), self.soft_high)
        if env_ids is None:
            self.override = t.clone()
            self.override_mask[:] = True
        else:
            ids = torch.as_tensor(list(env_ids), dtype=torch.long)
            self.override[ids] = t[ids]
            self.override_mask[ids] = True

    def _fk(self):
        q = self.arm_q.numpy().astype(np.float64)
        pos, rot = self.kin.forward_kinematics(q)
        return (
            torch.as_tensor(pos, dtype=torch.float32),
            torch.as_tensor(common.quat_xyzw_from_matrix(rot), dtype=torch.float32),
            torch.as_tensor(rot, dtype=torch.float32),
        )

    def hand_state(self):
        pos, quat, _ = self._fk()
        return pos, quat

    def get_observations(self):
        n = self.num_envs
        frame = torch.zeros(n, 77)
        frame[:, 3:6] = torch.tensor([0.0, 0.0, -1.0])
        frame[:, 9:21] = self.leg_q
        frame[:, 45:51] = self.arm_q
        pos, _quat, rot = self._fk()
        qt = self.hand_target_quat.detach().numpy().astype(np.float64)
        rt = np.stack([_quat_to_matrix(q) for q in qt], axis=0)
        rel = np.einsum("nij,njk->nik", rot.numpy().astype(np.float64).transpose(0, 2, 1), rt)
        frame[:, 62:65] = self.hand_target_pos - pos
        frame[:, 65:71] = torch.cat(
            [torch.as_tensor(rel[:, :, 0], dtype=torch.float32), torch.as_tensor(rel[:, :, 1], dtype=torch.float32)],
            dim=-1,
        )
        hist = frame.unsqueeze(1).expand(n, 10, 77).reshape(n, 770)
        return torch.cat([hist, torch.zeros(n, 300), torch.zeros(n, 89), frame], dim=-1)

    def command_tensor(self):
        return torch.cat([self.hand_target_pos, self.hand_target_quat, self.base_lin_vel, self.yaw_rate], dim=-1)

    def reset(self):
        n = self.num_envs
        self.ticks = 0
        self.leg_q = self.offset[:12].reshape(1, 12).expand(n, 12).clone()
        arm_override = torch.minimum(torch.maximum(self.override, self.soft_low), self.soft_high)
        self.arm_q = torch.where(self.override_mask.unsqueeze(-1), arm_override, torch.zeros(n, 6))
        self.leg_target = self.leg_q.clone()
        self.arm_target = self.arm_q.clone()
        self._write_gains()
        self.reset_arm_q_history.append(self.arm_q.clone())
        self.reset_command_history.append(self.command_tensor().clone())
        self._sync_joint_data()
        return self.get_observations()

    def _sync_joint_data(self):
        n = self.num_envs
        self._robot.data.joint_pos = torch.cat([self.leg_q, self.arm_q, torch.zeros(n, 2)], dim=-1)

    def step(self, actions):
        self.command_at_step.append(self.command_tensor().clone())
        n = self.num_envs
        targets = self.offset + self.scale * torch.as_tensor(actions, dtype=torch.float32)
        targets[:, 12:] = torch.minimum(torch.maximum(targets[:, 12:], self.soft_low), self.soft_high)
        if bool(self.override_mask.any()):
            clipped = torch.minimum(torch.maximum(self.override, self.soft_low), self.soft_high)
            targets[self.override_mask, 12:] = clipped[self.override_mask]
        self.leg_target = targets[:, :12]
        self.arm_target = targets[:, 12:]
        self.leg_q = self.leg_q + 0.5 * (self.leg_target - self.leg_q)
        self.arm_q = self.arm_q + 0.25 * (self.arm_target - self.arm_q)
        if self.motion:
            # Integrate the commanded base velocity and yaw rate for terrain steering tests.
            quat = self._root_quat_w
            x, y, z, w = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
            yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
            vx_b, vy_b = self.base_lin_vel[:, 0], self.base_lin_vel[:, 1]
            vx_w = torch.cos(yaw) * vx_b - torch.sin(yaw) * vy_b
            vy_w = torch.sin(yaw) * vx_b + torch.cos(yaw) * vy_b
            self._root_pos_w[:, 0] = self._root_pos_w[:, 0] + vx_w * self.dt
            self._root_pos_w[:, 1] = self._root_pos_w[:, 1] + vy_w * self.dt
            yaw = yaw + self.yaw_rate[:, 0] * self.dt
            self._root_quat_w = torch.stack(
                [torch.zeros_like(yaw), torch.zeros_like(yaw), torch.sin(0.5 * yaw), torch.cos(0.5 * yaw)], dim=-1
            )
        self.ticks += 1
        self.reset_time_outs.zero_()
        if self.timeout_envs and self.ticks > self.timeout_from_step:
            for i in self.timeout_envs:
                self.reset_time_outs[i] = True
        self._sync_joint_data()
        return self.get_observations(), torch.zeros(n), torch.zeros(n, dtype=torch.bool), {"reward_heads": torch.zeros(n, 2)}

    def fall_mask(self):
        out = torch.zeros(self.num_envs, dtype=torch.bool)
        if self.ticks > self.fall_from_step:
            for i in self.fall_envs:
                out[i] = True
        return out

    def _trunk_contact_ground(self):
        out = torch.zeros(self.num_envs, dtype=torch.bool)
        for i in self.trunk_envs:
            out[i] = True
        return out

    def write_root_pose_to_sim_index(self, *, root_pose, env_ids=None, skip_forward=False):
        del skip_forward
        ids = torch.arange(self.num_envs) if env_ids is None else torch.as_tensor(env_ids, dtype=torch.long)
        self._root_pos_w[ids] = root_pose[:, :3]
        self._root_quat_w[ids] = root_pose[:, 3:7]

    def write_root_pose_to_sim(self, pose, env_ids=None):
        self.write_root_pose_to_sim_index(root_pose=pose, env_ids=env_ids)

    def write_root_velocity_to_sim_index(self, *, root_velocity, env_ids=None, skip_forward=False):
        del skip_forward
        ids = torch.arange(self.num_envs) if env_ids is None else torch.as_tensor(env_ids, dtype=torch.long)
        quat = self._root_quat_w[ids]
        x, y, z, w = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
        rot = torch.stack(
            [
                torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], dim=-1),
                torch.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], dim=-1),
                torch.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], dim=-1),
            ],
            dim=-2,
        )
        lin_b = (rot.transpose(-1, -2) @ root_velocity[:, :3].unsqueeze(-1)).squeeze(-1)
        ang_b = (rot.transpose(-1, -2) @ root_velocity[:, 3:6].unsqueeze(-1)).squeeze(-1)
        if self._root_lin_vel_b is None:
            self._root_lin_vel_b = torch.zeros(self.num_envs, 3)
            self._root_ang_vel_b = torch.zeros(self.num_envs, 3)
        self._root_lin_vel_b[ids] = lin_b
        self._root_ang_vel_b[ids] = ang_b

    def write_root_velocity_to_sim(self, velocity, env_ids=None):
        self.write_root_velocity_to_sim_index(root_velocity=velocity, env_ids=env_ids)

    def write_joint_position_to_sim_index(
        self, *, position, joint_ids=None, env_ids=None, skip_forward=False
    ):
        del joint_ids, skip_forward
        ids = torch.arange(self.num_envs) if env_ids is None else torch.as_tensor(env_ids, dtype=torch.long)
        self._robot.data.joint_pos[ids] = position
        self.leg_q[ids] = position[:, :12]
        self.arm_q[ids] = position[:, 12:18]

    def write_joint_velocity_to_sim_index(
        self, *, velocity, joint_ids=None, env_ids=None, skip_forward=False
    ):
        del joint_ids, skip_forward
        ids = torch.arange(self.num_envs) if env_ids is None else torch.as_tensor(env_ids, dtype=torch.long)
        self._robot.data.joint_vel[ids] = velocity

    def write_joint_state_to_sim_index(
        self, *, position, velocity, joint_ids=None, env_ids=None, full_data=False, skip_forward=False
    ):
        del joint_ids, full_data, skip_forward
        self.write_joint_position_to_sim_index(position=position, env_ids=env_ids)
        self.write_joint_velocity_to_sim_index(velocity=velocity, env_ids=env_ids)

    def write_joint_state_to_sim(self, joint_pos, joint_vel, joint_ids=None, env_ids=None):
        self.write_joint_state_to_sim_index(
            position=joint_pos, velocity=joint_vel, joint_ids=joint_ids, env_ids=env_ids
        )

    def body_state(self):
        n = self.num_envs
        pos, quat, _rot = self._fk()
        root_pos = self._root_pos_w.clone()
        if self.drop_from_tick is not None and self.ticks >= int(self.drop_from_tick):
            root_pos[:, 2] = root_pos[:, 2] - 0.30
        root_quat = self._root_quat_w.clone()
        lin_b = (
            torch.cat([self.base_lin_vel * 0.9, torch.zeros(n, 1)], dim=-1)
            if self._root_lin_vel_b is None
            else self._root_lin_vel_b.clone()
        )
        ang_b = torch.zeros(n, 3) if self._root_ang_vel_b is None else self._root_ang_vel_b.clone()
        joint_vel = self._robot.data.joint_vel.clone()
        zeros3 = torch.zeros(n, 3)
        return {
            "root_pos_w": root_pos,
            "root_quat_w": root_quat,
            "root_lin_vel_b": lin_b,
            "root_ang_vel_b": ang_b,
            "joint_pos": torch.cat([self.leg_q, self.arm_q, torch.zeros(n, 2)], dim=-1),
            "leg_joint_pos": self.leg_q,
            "arm_joint_pos": self.arm_q,
            "leg_joint_vel": joint_vel[:, :12],
            "arm_joint_vel": joint_vel[:, 12:18],
            "hand_pos_heading": pos,
            "hand_quat_heading": quat,
            "target_pos_heading": self.hand_target_pos,
            "target_quat_heading": self.hand_target_quat,
            "hand_pos_base": pos,
            "hand_quat_base": quat,
            "target_pos_base": self.hand_target_pos,
            "target_quat_base": self.hand_target_quat,
            "standing": (torch.linalg.norm(self.base_lin_vel, dim=-1) == 0.0),
            "stage": "short",
            "base_lin_vel_cmd": self.base_lin_vel,
            "base_yaw_rate_cmd": self.yaw_rate,
            "payload_mass": self.payload.clone(),
            "hand_force_base": zeros3,
            "arm_override": self.override_mask.clone(),
            "external_command": torch.full((n,), bool(self.external)),
        }

    def close(self):
        pass


class Wrapper:
    """Mimics RslRlVecEnvWrapper: only step/reset/get_observations/num_envs/device/seed/unwrapped."""

    def __init__(self, raw: FakeEnv):
        object.__setattr__(self, "unwrapped", raw)

    @property
    def num_envs(self) -> int:
        return self.unwrapped.num_envs

    @property
    def device(self) -> str:
        return self.unwrapped.device

    def reset(self):
        return self.unwrapped.reset()

    def step(self, actions):
        return self.unwrapped.step(actions)

    def get_observations(self):
        return self.unwrapped.get_observations()

    def seed(self, seed: int):
        return self.unwrapped.seed(seed)


def _card(name: str) -> dict:
    return common.load_card(name)


def _body(name: str):
    return common.load_body_backend(name, checkpoint=None, device="cpu", random_init=True)


def test_wrapper_hides_raw_env_methods_and_bodies_act():
    for name in BODIES:
        card = _card(name)
        raw = FakeEnv(4, card)
        env = Wrapper(raw)
        assert not hasattr(env, "set_command") and not hasattr(env, "body_state") and not hasattr(env, "fall_mask")
        with pytest.raises(AttributeError):
            _ = env.set_command
        body = _body(name)
        body.reset([0, 1, 2, 3])
        targets = body.act(raw.get_observations(), raw.command_tensor())
        assert targets.shape == (4, 18) and torch.isfinite(targets).all()
        low = torch.as_tensor(common.action_mapping()["arm_soft_low"])
        high = torch.as_tensor(common.action_mapping()["arm_soft_high"])
        assert bool((targets[:, 12:] >= low - 1e-5).all()) and bool((targets[:, 12:] <= high + 1e-5).all())
        p, q = common.stowed_hand_pose(np.zeros(6))
        raw.set_command(p + np.array([0.05, 0.0, 0.0], dtype=np.float32), q, np.zeros((4, 2)), np.zeros((4, 1)))
        body.reset([0, 1, 2, 3])
        targets2 = body.act(raw.get_observations(), raw.command_tensor())
        diff = float((targets2[:, 12:] - targets[:, 12:]).abs().max())
        assert diff > 1e-5, (name, diff)


def test_same_body_test_code_both_bodies_through_wrapper(tmp_path):
    cfg = common.load_eval_config("body_test.yaml")
    replay = _synthetic_replay()
    scenario = {
        "name": "low", "family": "low", "command": "standing", "n": 4, "steps": 120,
        "duration_s": 2.4, "seed": 202, "payload_kg": 0.0, "replay_speed": None,
        "speed_vs_recorded": None, "walking_speed_mps": 0.5,
    }
    for name in BODIES:
        card = _card(name)
        raw = FakeEnv(4, card)
        env = Wrapper(raw)
        body = _body(name)
        log_path = tmp_path / f"body_test_{name}.npz"
        row = body_test.run_scenario(
            env, body, card, scenario, cfg, replay, body_name=name, log_path=log_path, write_logs=True
        )
        assert row["n"] == 4 and row["steps"] == 120 and row["no_fall_rate"] == 1.0
        assert row["leg_gains_spec"]["stiffness"] == 25.0
        assert row["leg_gains_actuator"]["stiffness_min"] >= 22.5 - 1e-4
        assert row["leg_gains_actuator"]["stiffness_max"] <= 27.5 + 1e-4
        assert row["metrics_window"]["n_samples"] == 80
        assert row["hand_position_error_m"]["median"] is not None
        assert row["hand_position_error_m"]["p90"] >= row["hand_position_error_m"]["median"]
        assert row["hand_orientation_error_deg"]["median"] is not None
        assert row["hand_orientation_error_deg"]["p90"] >= row["hand_orientation_error_deg"]["median"]
        assert 0.0 <= row["reached_rate"] <= 1.0 and row["no_fall_rate"] == 1.0
        assert row["reached_strict_rate"] <= row["reached_rate"] + 1e-12
        assert row["reached_wilson"]["n"] == 4 and row["reached_strict_wilson"]["n"] == 4
        assert row["reached_rule"]["position_m"] == 0.05 and row["reached_rule"]["hold_s"] == 1.0
        assert row["reached_rule"]["orientation_deg"] == 20.0
        assert row["tilt_deg"]["mean_roll"]["mean"] is not None
        assert row["tilt_deg"]["mean_abs_roll_deg"] is not None
        assert row["velocity_error_mps"]["median"] == pytest.approx(0.0, abs=1e-4)
        assert row["body_height_m"]["median"] == pytest.approx(0.38)
        assert log_path.is_file()
        with np.load(log_path, allow_pickle=False) as data:
            assert list(data["joint_names"]) == common.policy_joint_names()
            assert str(data["scenario"][0] if data["scenario"].ndim else data["scenario"]) == "low"
            assert int(data["steps"]) == 120
            for field in ("base_pos", "joint_pos", "joint_targets", "torques", "foot_contact", "hand_pos", "hand_target_pos", "command", "fall_reason"):
                assert data[field].shape[0] == 4 and data[field].shape[1] == 120
                assert data[field].shape[2] == common.LOG_FIELD_DIMS[field]


def test_static_targets_smooth_from_reset_pose_over_one_second(tmp_path):
    cfg = common.load_eval_config("body_test.yaml")
    card = _card("go2_arx5_joint_body_v1")
    raw = FakeEnv(4, card)
    env = Wrapper(raw)
    body = _body("go2_arx5_joint_body_v1")
    scenario = {
        "name": "low", "family": "low", "command": "standing", "n": 4, "steps": 120,
        "duration_s": 2.4, "seed": 202, "payload_kg": 0.0, "replay_speed": None,
        "speed_vs_recorded": None, "walking_speed_mps": 0.5,
    }
    replay = _synthetic_replay()
    command = body_test._scenario_command(scenario, 4, cfg, card, replay)
    body_test.run_scenario(env, body, card, scenario, cfg, replay, body_name="go2_arx5_joint_body_v1", write_logs=False)
    final = command["hand_pos"].astype(np.float64)
    reset_q = raw.reset_arm_q_history[0].numpy().astype(np.float64)
    p0, _rot0 = common.arm_kinematics().forward_kinematics(reset_q)
    cmd = raw.command_at_step
    assert len(cmd) == 120
    np.testing.assert_allclose(cmd[0][:, :3].numpy(), p0, atol=1e-5)
    assert float(np.linalg.norm(cmd[0][:, :3].numpy() - final, axis=1).min()) > 1e-3
    np.testing.assert_allclose(cmd[50][:, :3].numpy(), final, atol=1e-5)
    mid = 0.5 * (p0 + final)
    np.testing.assert_allclose(cmd[25][:, :3].numpy(), mid, atol=1e-4)


def test_metrics_window_excludes_first_2s_and_after_fall(tmp_path):
    cfg = common.load_eval_config("body_test.yaml")
    card = _card("go2_arx5_joint_body_v1")
    raw = FakeEnv(4, card, fall_envs={0}, fall_from_step=109)
    env = Wrapper(raw)
    body = _body("go2_arx5_joint_body_v1")
    scenario = {
        "name": "low", "family": "low", "command": "standing", "n": 4, "steps": 120,
        "duration_s": 2.4, "seed": 202, "payload_kg": 0.0, "replay_speed": None,
        "speed_vs_recorded": None, "walking_speed_mps": 0.5,
    }
    row = body_test.run_scenario(env, body, card, scenario, cfg, _synthetic_replay(), body_name="go2_arx5_joint_body_v1", write_logs=False)
    assert row["no_fall"] == 3 and row["no_fall_rate"] == 0.75
    assert row["fall_reasons"]["env_fall"] == 1
    assert row["metrics_window"]["n_samples"] == 3 * 20 + 9  # env0 active steps 100..108
    assert row["metrics_window"]["skip_first_s"] == 2.0


def test_body_test_payload_and_walking_stowed_start_stowed(tmp_path):
    cfg = common.load_eval_config("body_test.yaml")
    card = _card("go2_arx5_joint_body_v1")
    raw = FakeEnv(4, card)
    env = Wrapper(raw)
    body = _body("go2_arx5_joint_body_v1")
    stowed_scenario = {
        "name": "walking_stowed", "family": "stowed", "command": "walking", "n": 4, "steps": 2,
        "duration_s": 0.04, "seed": 206, "payload_kg": 0.0, "replay_speed": None,
        "speed_vs_recorded": None, "walking_speed_mps": 0.5,
    }
    row = body_test.run_scenario(env, body, card, stowed_scenario, cfg, _synthetic_replay(), body_name="go2_arx5_joint_body_v1", write_logs=False)
    assert row["metrics_window"]["n_samples"] == 0 and row["hand_position_error_m"]["median"] is None
    assert torch.allclose(raw.reset_arm_q_history[0], torch.zeros(4, 6))
    reset_cmd = raw.reset_command_history[0]
    assert torch.allclose(reset_cmd[:, 7:9], torch.tensor([0.5, 0.0]).expand(4, 2))
    # walking_stretched_0p3kg applies 0.3 kg at the hand, and a following 0 kg scenario clears it.
    stretched = {
        "name": "walking_stretched_0p3kg", "family": "stretched", "command": "walking", "n": 4, "steps": 2,
        "duration_s": 0.04, "seed": 207, "payload_kg": 0.3, "replay_speed": None,
        "speed_vs_recorded": None, "walking_speed_mps": 0.5,
    }
    row2 = body_test.run_scenario(env, body, card, stretched, cfg, _synthetic_replay(), body_name="go2_arx5_joint_body_v1", write_logs=False)
    assert row2["payload_applied"] is True and row2["payload_kg"] == 0.3
    assert float(raw.payload[0]) == pytest.approx(0.3)
    body_test.run_scenario(env, body, card, stowed_scenario, cfg, _synthetic_replay(), body_name="go2_arx5_joint_body_v1", write_logs=False)
    assert float(raw.payload[0]) == pytest.approx(0.0)


def test_fall_test_same_code_both_bodies_clip_gains_and_log(tmp_path):
    cfg = common.load_eval_config("body_fall_test.yaml")
    replay = _synthetic_replay(delta=0.15, frames=60)
    for name in BODIES:
        card = _card(name)
        body = _body(name)
        for speed, expect_clip in ((2.0, True), (0.4, False)):
            raw = FakeEnv(4, card)
            env = Wrapper(raw)
            cell = {
                "id": "T", "column": "walking", "arm": "replay", "replay_speed": speed,
                "speed_vs_recorded": 2.5 * speed, "seed": 7, "n": 4, "steps": 6,
                "walking_speed_mps": 0.5, "commands": "column", "protocol": "cell",
                "arm_rate_limiter": "on", "leg_gains": "training",
                "leg_gains_spec": common.leg_gain_spec("training"),
            }
            log_path = tmp_path / f"fall_{name}_{speed}.npz"
            row = fall_test.run_cell(
                env, body, card, cell, replay=replay, cfg=cfg, body_name=name, log_path=log_path, write_logs=True
            )
            assert row["n"] == 4 and row["steps"] == 6 and row["no_fall_rate"] == 1.0
            assert row["speed_vs_recorded"] == 2.5 * speed
            assert row["leg_gains"] == "training"
            assert row["leg_gains_actuator"]["stiffness_min"] == pytest.approx(22.5, rel=1e-4)
            assert row["leg_gains_actuator"]["stiffness_max"] == pytest.approx(27.5, rel=1e-4)
            assert row["rate_limiter_clipped_share"] > 0.5 if expect_clip else row["rate_limiter_clipped_share"] == 0.0
            # reset starts the arm at the first limited target and the base command at walking speed.
            stream = fall_test._cell_arm_targets(cell, replay, cfg, 4)["stream"][0]
            low = np.asarray(common.action_mapping()["arm_soft_low"])
            high = np.asarray(common.action_mapping()["arm_soft_high"])
            np.testing.assert_allclose(raw.reset_arm_q_history[0][0].numpy(), np.clip(stream[0], low, high), atol=1e-5)
            np.testing.assert_allclose(raw.reset_command_history[0][:, 7:9].numpy(), np.tile([0.5, 0.0], (4, 1)), atol=1e-6)
            with np.load(log_path, allow_pickle=False) as data:
                assert list(data["joint_names"]) == common.policy_joint_names()
                assert str(data["cell"][0] if data["cell"].ndim else data["cell"]) == "T"
                assert data["joint_targets"].shape == (4, 6, 18)
                assert data["episode_ids"].shape[0] == 4


def test_fall_old_gains_env_fall_and_drop_latch(tmp_path):
    cfg = common.load_eval_config("body_fall_test.yaml")
    replay = _synthetic_replay(delta=0.02, frames=40)
    card = _card("go2_arx5_joint_body_v1")
    body = _body("go2_arx5_joint_body_v1")
    old_cell = {
        "id": "1o", "column": "standing", "arm": "stowed", "replay_speed": None,
        "speed_vs_recorded": None, "seed": 113, "n": 4, "steps": 3, "walking_speed_mps": 0.5,
        "commands": "column", "protocol": "cell", "arm_rate_limiter": "on",
        "leg_gains": "old_test", "leg_gains_spec": common.leg_gain_spec("old_test"),
    }
    raw = FakeEnv(4, card)
    row = fall_test.run_cell(Wrapper(raw), body, card, old_cell, replay=replay, cfg=cfg, body_name="go2_arx5_joint_body_v1", write_logs=False)
    assert row["leg_gains_spec"]["stiffness"] == 30.0
    assert row["leg_gains_actuator"]["stiffness_min"] == pytest.approx(30.0 * 0.7, rel=1e-4)
    assert row["leg_gains_actuator"]["stiffness_max"] == pytest.approx(30.0 * 1.3, rel=1e-4)
    assert row["leg_gains_actuator"]["damping_min"] == pytest.approx(1.0 * 0.7, rel=1e-4)

    env_cell = dict(old_cell, id="E", arm="stowed", leg_gains="training", leg_gains_spec=common.leg_gain_spec("training"))
    raw2 = FakeEnv(4, card, fall_envs={0}, fall_from_step=0)
    log_path = tmp_path / "env_fall.npz"
    row2 = fall_test.run_cell(Wrapper(raw2), body, card, env_cell, replay=replay, cfg=cfg, body_name="go2_arx5_joint_body_v1", log_path=log_path, write_logs=True)
    assert row2["no_fall"] == 3 and row2["no_fall_rate"] == 0.75 and row2["fall_reasons"]["env_fall"] == 1
    with np.load(log_path, allow_pickle=False) as data:
        assert int(data["episode_ids"][0]) == 0 and int(data["fell"][0]) == 1
        assert int(data["fall_step_index"][0]) == 0 and int(data["fall_reason_code"][0]) == 3

    raw3 = FakeEnv(2, card, drop_from_tick=1)
    cell2 = dict(env_cell, n=2)
    row3 = fall_test.run_cell(Wrapper(raw3), body, card, cell2, replay=replay, cfg=cfg, body_name="go2_arx5_joint_body_v1", write_logs=False)
    assert row3["no_fall"] == 0 and row3["fall_reasons"]["drop"] == 2


def test_incremental_resume_and_goal_booleans(tmp_path):
    cfg = common.load_eval_config("body_test.yaml")
    card = _card("go2_arx5_joint_body_v1")
    card_v21 = _card("go2_arx5_locomotion_v2_1")
    names = [s["name"] for s in body_test.resolve_scenarios(cfg)]
    args = SimpleNamespace(body=["go2_arx5_joint_body_v1"], checkpoint=None, random_init=False, seed=42)
    partial = body_test._compose_body_payload(
        args, "go2_arx5_joint_body_v1", card, cfg,
        {names[0]: {"name": names[0], "no_fall_rate": 1.0, "n": 1024, "no_fall": 1024,
                    "no_fall_wilson": common.wilson_report(1024, 1024), "log": None}},
        names, config_hash="abc123abc123", wall_clock_s=2.0,
    )
    assert partial["status"] == "PARTIAL" and partial["goals_met"] is False
    assert partial["simulator_status"] == "RAN IN SIMULATOR" and isinstance(partial["goals"], dict)
    assert isinstance(partial["missed_goals"], list) and "no_fall:standing_low" in partial["missed_goals"]
    out = common.write_json(tmp_path / "body_test_go2_arx5_joint_body_v1.json", partial)
    assert common.load_resume(out, "abc123abc123")["status"] == "PARTIAL"
    assert common.load_resume(out, "different123") is None
    assert card_v21["reference_no_fall"] == 0.766

    def rows(no_fall=250, n=256, reached=0.9, pos=0.01, angle=5.0, roll=0.0):
        base = {
            "no_fall": no_fall, "n": n, "no_fall_rate": no_fall / n,
            "no_fall_wilson": common.wilson_report(no_fall, n), "reached_rate": reached,
            "hand_position_error_m": {"median": pos}, "hand_orientation_error_deg": {"median": angle},
            "tilt_deg": {"mean_roll": {"mean": roll}}, "log": None,
        }
        return {name: dict(base) for name in names}

    good = body_test.evaluate_goals(cfg, {"b": {"scenarios": rows(), "expected": names}})["b"]
    assert good["goals_met"] is True
    bad = body_test.evaluate_goals(cfg, {"b": {"scenarios": rows(no_fall=230), "expected": names}})["b"]
    assert bad["goals_met"] is False and "no_fall:standing_normal" in bad["missed_goals"]


def test_videos_plan_reads_episode_records(tmp_path):
    body_dir = tmp_path / "body_test"
    fall_dir = tmp_path / "body_fall"
    body_dir.mkdir()
    fall_dir.mkdir()
    name = "go2_arx5_joint_body_v1"
    records = [
        {"episode_id": 0, "scenario": "standing_normal", "family": "reachable", "label": "reached",
         "no_fall": True, "reached": True, "reached_strict": True},
        {"episode_id": 1, "scenario": "standing_normal", "family": "reachable", "label": "not_reached",
         "no_fall": True, "reached": False, "reached_strict": False},
        {"episode_id": 2, "scenario": "standing_normal", "family": "reachable", "label": "fell",
         "no_fall": False, "reached": False, "reached_strict": False},
    ]
    scenarios = {
        "standing_normal": {
            "name": "standing_normal", "n": 4, "video_episode_ids": [0, 1, 2],
            "episode_records": records, "log": None,
        }
    }
    (body_dir / f"body_test_{name}.json").write_text(json.dumps({"bodies": {name: {"scenarios": scenarios}}}))
    plan = videos.plan_videos([name], body_dir, fall_dir, tmp_path / "clips", stride=2, fps=25)
    names = [c["name"] for c in plan["clips"]]
    assert names == [
        f"{name}__standing_normal__ep0000__reached",
        f"{name}__standing_normal__ep0001__not_reached",
        f"{name}__standing_normal__ep0002__fell",
    ]
    assert all(c["status"] == "NOT RUN" and len(c["bodies"]) == 1 for c in plan["clips"])
    assert all(c["bodies"][0]["expected_label"] in ("reached", "not_reached", "fell") for c in plan["clips"])
    assert any("standing_low" in note or "no recorded episodes" in note for note in plan["notes"])
    assert "success" not in " ".join(names).lower()


def test_v21_real_checkpoint_loads_if_present():
    path = os.environ.get("BODY_V21_CHECKPOINT", "")
    if not path or not Path(path).is_file():
        pytest.skip("set BODY_V21_CHECKPOINT to a v2.1 checkpoint to run")
    card = _card("go2_arx5_locomotion_v2_1")
    raw = FakeEnv(2, card)
    body = common.load_body_backend("go2_arx5_locomotion_v2_1", checkpoint=path, device="cpu")
    body.reset([0, 1])
    targets = body.act(raw.get_observations(), raw.command_tensor())
    assert targets.shape == (2, 18) and torch.isfinite(targets).all()


def test_started_callback_runs_after_reset_and_not_when_reset_raises():
    card = _card("go2_arx5_joint_body_v1")
    events: list[str] = []

    class LoggingEnv(FakeEnv):
        def reset(self):
            events.append("reset")
            return super().reset()

    raw = LoggingEnv(2, card)
    env = Wrapper(raw)
    body = _body("go2_arx5_joint_body_v1")
    command = {
        "hand_pos": np.tile(common.stowed_hand_pose(np.zeros(6))[0].astype(np.float32)[None], (2, 1)),
        "hand_quat": np.tile(common.stowed_hand_pose(np.zeros(6))[1].astype(np.float32)[None], (2, 1)),
        "base_lin_vel": np.zeros((2, 2), dtype=np.float32),
        "base_yaw_rate": np.zeros((2, 1), dtype=np.float32),
        "static_smooth": False,
        "payload_kg": 0.0,
    }
    common.run_eval_loop(
        env, body, body_name="go2_arx5_joint_body_v1", node_kind="cell", node_id="X",
        steps=1, n_score=2, dt=0.02, gains_spec=common.leg_gain_spec("training"),
        command=command, write_logs=False, on_started=lambda: events.append("started"),
    )
    assert events[:2] == ["reset", "started"]

    class FailingEnv(FakeEnv):
        def reset(self):
            events.append("reset_fail")
            raise RuntimeError("reset failed")

    raw_fail = FailingEnv(2, card)
    events.clear()
    with pytest.raises(RuntimeError):
        common.run_eval_loop(
            Wrapper(raw_fail), body, body_name="go2_arx5_joint_body_v1", node_kind="cell", node_id="X",
            steps=1, n_score=2, dt=0.02, gains_spec=common.leg_gain_spec("training"),
            command=command, write_logs=False, on_started=lambda: events.append("started"),
        )
    assert events == ["reset_fail"]


def test_setup_check_launcher_before_setup_and_marker_after_reset(tmp_path, monkeypatch, capsys):
    _eval = Path(__file__).resolve().parents[1]
    setup_check = _load("_body_fake_setup_check", _eval / "body_setup_check.py")
    events = []

    class AppLauncher:
        @staticmethod
        def add_app_launcher_args(parser):
            return None

        def __init__(self, args):
            events.append(("launcher", bool(getattr(args, "enable_cameras", False))))
            self.app = SimpleNamespace(close=lambda: events.append(("close",)))

    isaaclab = types.ModuleType("isaaclab")
    isaaclab.__path__ = []
    app_mod = types.ModuleType("isaaclab.app")
    app_mod.AppLauncher = AppLauncher
    monkeypatch.setitem(sys.modules, "isaaclab", isaaclab)
    monkeypatch.setitem(sys.modules, "isaaclab.app", app_mod)

    class _Stop(BaseException):
        pass

    def _fake_exit(code):
        assert code == 3
        raise _Stop

    monkeypatch.setattr(os, "_exit", _fake_exit)

    def _setup_fails(*args, **kwargs):
        events.append(("setup",))
        raise _Stop("setup-failure")

    monkeypatch.setattr(setup_check.common, "setup_whole_body_play", _setup_fails)
    with pytest.raises(_Stop):
        setup_check.main(["--body", "go2_arx5_joint_body_v1", "--out-dir", str(tmp_path)])
    assert events == [("launcher", False), ("setup",), ("close",)]
    assert "[body_setup_check] STARTED" not in capsys.readouterr().out


def test_debug_body_card_loads_same_joint_body_backend():
    card = _card("go2_arx5_joint_body_debug")
    raw = FakeEnv(2, card)
    body = _body("go2_arx5_joint_body_debug")
    body.reset([0, 1])
    targets = body.act(raw.get_observations(), raw.command_tensor())
    assert targets.shape == (2, 18) and torch.isfinite(targets).all()


def test_body_test_does_not_score_a_crouch_as_a_fall():
    cfg = common.load_eval_config("body_test.yaml")
    name = "go2_arx5_joint_body_v1"
    card = _card(name)
    scenario = {
        "name": "low", "family": "low", "command": "standing", "n": 4, "steps": 12,
        "duration_s": 0.24, "seed": 202, "payload_kg": 0.0, "replay_speed": None,
        "speed_vs_recorded": None, "walking_speed_mps": 0.5,
    }
    env = Wrapper(FakeEnv(4, card, drop_from_tick=3))
    row = body_test.run_scenario(
        env, _body(name), card, scenario, cfg, _synthetic_replay(), body_name=name, write_logs=False
    )
    assert row["no_fall_rate"] == 1.0
    assert row["fall_reasons"]["drop"] == 0
    rule_text = row["reached_rule"]["no_fall"]
    assert "tilt" in rule_text and "env fall mask" in rule_text
    assert "crouch drop is allowed" in rule_text
    assert "tilt, drop" not in rule_text
    # The old rule, still used by the fall test, would have failed the lowered robots.
    assert row["no_fall_old_rule_rate"] < 1.0


def _rotate_xyzw(quat, vec):
    """Rotate a 3-vector by an xyzw quaternion (R = Rz @ Ry @ Rx)."""
    x, y, z, w = quat
    v = np.asarray(vec, dtype=np.float64)
    q = np.array([x, y, z], dtype=np.float64)
    t = 2.0 * np.cross(q, v)
    return v + w * t + np.cross(q, t)


def test_attitude_signs_on_known_quaternion_match_printed_text():
    cfg = common.load_eval_config("body_test.yaml")
    card = _card("go2_arx5_joint_body_v1")
    body = _body("go2_arx5_joint_body_v1")
    p, q = common.stowed_hand_pose(np.zeros(6))
    command = {
        "hand_pos": np.tile(p.astype(np.float32)[None], (1, 1)),
        "hand_quat": np.tile(q.astype(np.float32)[None], (1, 1)),
        "base_lin_vel": np.zeros((1, 2), dtype=np.float32),
        "base_yaw_rate": np.zeros((1, 1), dtype=np.float32),
        "static_smooth": False,
        "payload_kg": 0.0,
    }

    def measure(axis: str, angle_deg: float) -> tuple[float, float]:
        raw = FakeEnv(1, card)
        half = math.radians(angle_deg) * 0.5
        s, c = math.sin(half), math.cos(half)
        quat = [s, 0.0, 0.0, c] if axis == "roll" else [0.0, s, 0.0, c]
        raw._root_quat_w = torch.tensor([quat], dtype=torch.float32)
        run = common.run_eval_loop(
            Wrapper(raw), body, body_name="go2_arx5_joint_body_v1", node_kind="probe",
            node_id=f"attitude-{axis}", steps=2, n_score=1, dt=0.02,
            gains_spec=card["trained_leg_gains"], command=command,
            write_logs=False, capture_metrics=True,
        )
        return (
            float(np.degrees(run["metrics"]["rolls"][0, 0])),
            float(np.degrees(run["metrics"]["pitches"][0, 0])),
        )

    sign_text = body_test.ATTITUDE_SIGN_CONVENTION
    rule_text = body_test._tilt_report(
        np.zeros((1, 1)), np.zeros((1, 1)), np.ones((1, 1), dtype=bool), n_samples=1
    )["sign_convention"]
    assert rule_text == sign_text
    assert body_test.ROLL_SIGN_TEXT in sign_text and body_test.PITCH_SIGN_TEXT in sign_text
    assert "positive pitch = nose down" in sign_text
    assert "nose up" not in sign_text

    for roll_deg in (30.0, -30.0):
        roll, pitch = measure("roll", roll_deg)
        assert roll == pytest.approx(roll_deg, abs=1e-4)
        assert pitch == pytest.approx(0.0, abs=1e-4)
        half = math.radians(roll_deg) * 0.5
        quat = [math.sin(half), 0.0, 0.0, math.cos(half)]
        # +y is the robot's left side. Positive roll lifts +y (left) and lowers -y (right).
        left_z = _rotate_xyzw(quat, [0.0, 1.0, 0.0])[2]
        right_z = _rotate_xyzw(quat, [0.0, -1.0, 0.0])[2]
        assert (left_z > 0 and right_z < 0) == (roll_deg > 0)
        assert ("left) side up" in sign_text and "right side down" in sign_text)

    for pitch_deg in (30.0, -30.0):
        roll, pitch = measure("pitch", pitch_deg)
        assert roll == pytest.approx(0.0, abs=1e-4)
        assert pitch == pytest.approx(pitch_deg, abs=1e-4)
        half = math.radians(pitch_deg) * 0.5
        quat = [0.0, math.sin(half), 0.0, math.cos(half)]
        # +x is the nose. Positive pitch lowers the nose (z of +x is negative).
        nose_z = _rotate_xyzw(quat, [1.0, 0.0, 0.0])[2]
        assert (nose_z < 0) == (pitch_deg > 0)
        assert "positive pitch = nose down" in sign_text


def test_record_then_restore_on_fake_env_gives_same_state():
    cfg = common.load_eval_config("body_test.yaml")
    card = _card("go2_arx5_joint_body_v1")
    body = _body("go2_arx5_joint_body_v1")
    scenario = {
        "name": "standing_normal", "family": "reachable", "command": "standing", "n": 4, "steps": 20,
        "duration_s": 0.4, "seed": 301, "payload_kg": 0.3, "replay_speed": None,
        "speed_vs_recorded": None, "walking_speed_mps": 0.5, "target_sampler": "training",
    }
    raw = FakeEnv(4, card)
    half = math.radians(12.0) * 0.5
    raw._root_quat_w = torch.tensor([[math.sin(half), 0.0, 0.0, math.cos(half)]]).expand(4, 4).clone()
    raw._root_pos_w = torch.tensor([[1.0, 2.0, 0.42], [1.5, 2.0, 0.40], [2.0, 2.0, 0.38], [2.5, 2.0, 0.41]])
    raw._root_lin_vel_b = torch.tensor([[0.1, 0.2, 0.0]]).expand(4, 3).clone()
    raw._root_ang_vel_b = torch.tensor([[0.0, 0.0, 0.05]]).expand(4, 3).clone()
    raw.payload = torch.tensor([0.1, 0.2, 0.3, 0.4])
    raw._terrain.env_origins = torch.tensor([[1.0, 2.0, 0.0], [2.0, 2.0, 0.0], [3.0, 2.0, 0.0], [4.0, 2.0, 0.0]])
    raw._terrain.terrain_levels = torch.tensor([0, 1, 2, 3])
    raw._env_terrain_cols = torch.tensor([4, 5, 6, 7])

    row = body_test.run_scenario(
        Wrapper(raw), body, card, scenario, cfg, _synthetic_replay(),
        body_name="go2_arx5_joint_body_v1", write_logs=False,
        record_video=True, prechosen_episode_ids=[1, 2],
    )
    assert row["video_episode_ids"] == [1, 2]
    records = {int(r["episode_id"]): r for r in row["episode_records"]}
    assert set(records) == {1, 2}
    assert all(r["label"] in ("reached", "not_reached", "fell") for r in records.values())
    record = records[1]
    assert record["seeds"] == {"scenario": 301, "env": 301, "target_sampler": 301}
    assert len(record["command"]["hand_pos"]) == 20 and len(record["command"]["hand_quat"]) == 20
    assert record["start_state"]["terrain_level"] == 1 and record["start_state"]["terrain_col"] == 5

    raw2 = FakeEnv(4, card)
    raw2._root_pos_w = torch.zeros(4, 3)
    raw2._root_pos_w[:, 2] = 0.38
    raw2.payload = torch.zeros(4)
    restore_report = common.restore_start_state(
        raw2, torch, record["start_state"], 1, cfg["restore_tolerance"]
    )
    assert restore_report["ok"] is True and restore_report["mismatches"] == []
    diffs = restore_report["diffs"]
    assert set(diffs) == set(cfg["restore_tolerance"])
    got = common.capture_start_state(raw2, torch, [1])
    for name in common.STATE_FIELDS:
        tol_key = common.STATE_TOLERANCE_KEYS[name]
        np.testing.assert_allclose(
            got[name][0], np.asarray(record["start_state"][name], dtype=np.float64),
            atol=max(float(cfg["restore_tolerance"][tol_key]), 1e-9),
        )

    # run_eval_loop restores in its start path and reports the read-back diffs.
    eid = 1
    steps = int(record["steps"])
    cmd = record["command"]

    def path(values):
        return np.tile(np.asarray(values, dtype=np.float32)[:, None, :], (1, 4, 1))

    command = {
        "hand_pos": path(cmd["hand_pos"]),
        "hand_quat": path(cmd["hand_quat"]),
        "base_lin_vel": np.tile(np.asarray(cmd["base_lin_vel"], dtype=np.float32)[0:1], (4, 1)),
        "base_yaw_rate": np.tile(np.asarray(cmd["base_yaw_rate"], dtype=np.float32)[0:1], (4, 1)),
        "arm_targets": None if cmd.get("arm_targets") is None else path(cmd["arm_targets"]),
        "static_smooth": False,
        "move_duration_s": float(cmd["move_duration_s"]),
        "initial_arm_stowed": bool(cmd.get("initial_arm_stowed", False)),
        "payload_kg": float(record["start_state"]["payload_kg"]),
    }
    raw3 = FakeEnv(4, card)
    run = common.run_eval_loop(
        Wrapper(raw3), body, body_name="go2_arx5_joint_body_v1", node_kind="video", node_id="restore",
        steps=steps, n_score=4, dt=float(record["dt"]), gains_spec=card["trained_leg_gains"],
        command=command, write_logs=False, capture_metrics=True,
        tilt_deg=float(cfg["fall_thresholds"]["tilt_deg"]),
        drop_m=float(cfg["fall_thresholds"]["drop_m"]), drop_is_fall=False,
        restore=record, restore_env_id=eid, restore_tolerance=cfg["restore_tolerance"],
    )
    assert run["restore_ok"] is True and run["restore_mismatches"] == []
    assert set(run["restore_diffs"]) == set(cfg["restore_tolerance"])
    assert all(v <= float(cfg["restore_tolerance"][k]) for k, v in run["restore_diffs"].items())

    # A tolerance mismatch is reported, not raised: filming continues with the mismatch in the result.
    bad_tol = dict(cfg["restore_tolerance"])
    bad_tol["root_pos_m"] = -1.0
    bad_report = common.restore_start_state(FakeEnv(4, card), torch, record["start_state"], 1, bad_tol)
    assert bad_report["ok"] is False
    assert {m["field"] for m in bad_report["mismatches"]} == {"root_pos_w"}
    raw4 = FakeEnv(4, card)
    bad_run = common.run_eval_loop(
        Wrapper(raw4), body, body_name="go2_arx5_joint_body_v1", node_kind="video", node_id="restore-bad",
        steps=steps, n_score=4, dt=float(record["dt"]), gains_spec=card["trained_leg_gains"],
        command=command, write_logs=False, capture_metrics=True,
        tilt_deg=float(cfg["fall_thresholds"]["tilt_deg"]),
        drop_m=float(cfg["fall_thresholds"]["drop_m"]), drop_is_fall=False,
        restore=record, restore_env_id=eid, restore_tolerance=bad_tol,
    )
    assert bad_run["steps"] == steps and bad_run["restore_ok"] is False
    assert bad_run["restore_mismatches"][0]["field"] == "root_pos_w"

    # Only a write error aborts restore (errors from the writers propagate).
    raw5 = FakeEnv(4, card)

    def _broken_joint_writer(**kwargs):
        raise RuntimeError("write failed")

    raw5._robot.write_joint_position_to_sim_index = _broken_joint_writer
    with pytest.raises(RuntimeError, match="write failed"):
        common.restore_start_state(raw5, torch, record["start_state"], 1, cfg["restore_tolerance"])


def test_videos_replay_restore_mismatch_marks_picture_and_keeps_filming(monkeypatch):
    cfg = common.load_eval_config("body_test.yaml")
    cfg = dict(cfg)
    cfg["restore_tolerance"] = {**cfg["restore_tolerance"], "root_pos_m": -1.0}
    card = _card("go2_arx5_joint_body_v1")
    raw = FakeEnv(1, card)
    start = common.capture_start_state(raw, torch, [0])
    start_state = {key: value[0] for key, value in start.items()}
    p, q = common.stowed_hand_pose(np.zeros(6))
    steps = 2
    record = {
        "episode_id": 0,
        "scenario": "standing_normal",
        "family": "static",
        "seeds": {"env": 301},
        "steps": steps,
        "dt": 0.02,
        "start_state": start_state,
        "command": {
            "hand_pos": np.tile(np.asarray(p, dtype=np.float64)[None], (steps, 1)).tolist(),
            "hand_quat": np.tile(np.asarray(q, dtype=np.float64)[None], (steps, 1)).tolist(),
            "base_lin_vel": np.zeros((steps, 2), dtype=np.float64).tolist(),
            "base_yaw_rate": np.zeros((steps, 1), dtype=np.float64).tolist(),
            "arm_targets": None,
            "reset_hand_pos": np.asarray(p, dtype=np.float64).tolist(),
            "reset_hand_quat": np.asarray(q, dtype=np.float64).tolist(),
            "static_smooth": False,
            "move_duration_s": 0.02,
            "initial_arm_stowed": False,
            "payload_kg": 0.0,
        },
    }
    seen_lines = []
    monkeypatch.setattr(videos, "_show_only", lambda raw_env, env_index: None)
    monkeypatch.setattr(videos, "_update_scene", lambda raw_env, env_index, markers, video_cfg: None)
    monkeypatch.setattr(videos, "_annotate", lambda frame, lines: (seen_lines.append(list(lines)), frame)[1])
    import policy.locomotion.core.script_utils as script_utils

    monkeypatch.setattr(script_utils, "point_viewport_at_env", lambda raw_env, env_index: None)
    normal = np.arange(4 * 4 * 3, dtype=np.uint8).reshape(4, 4, 3)
    monkeypatch.setattr(script_utils, "capture_viewport_frame", lambda raw_env: normal.copy())
    clip = {"name": "standing_normal__ep0000__not_reached", "scenario": "standing_normal", "episode_id": 0}
    entry = {"body": "go2_arx5_joint_body_v1", "expected_label": "not_reached"}
    result = videos._replay_body(
        Wrapper(raw), _body("go2_arx5_joint_body_v1"), card, clip, entry, record, cfg, {}, stride=1
    )
    assert result["restore_differs"] is True
    assert any(m["field"] == "root_pos_w" for m in result["restore_mismatches"])
    assert result["replay_label_differs"] is False
    assert result["replay_differs"] is True
    assert result["replay_label"] == "not_reached"
    assert seen_lines and all(any("REPLAY DIFFERS" in line for line in lines) for lines in seen_lines)
    assert seen_lines[0][-1].startswith("restore root_pos_w:")
    assert any(body_test.ROLL_SIGN_TEXT in line for line in seen_lines[0])
    assert any(body_test.PITCH_SIGN_TEXT in line for line in seen_lines[0])
    assert not any("nose up" in line for lines in seen_lines for line in lines)


def _video_record(card, steps: int = 8, episode_id: int = 0) -> dict:
    raw = FakeEnv(1, card)
    start = common.capture_start_state(raw, torch, [0])
    start_state = {key: value[0] for key, value in start.items()}
    p, q = common.stowed_hand_pose(np.zeros(6))
    return {
        "episode_id": episode_id,
        "scenario": "standing_normal",
        "family": "static",
        "seeds": {"env": 301},
        "steps": int(steps),
        "dt": 0.02,
        "start_state": start_state,
        "command": {
            "hand_pos": np.tile(np.asarray(p, dtype=np.float64)[None], (steps, 1)).tolist(),
            "hand_quat": np.tile(np.asarray(q, dtype=np.float64)[None], (steps, 1)).tolist(),
            "base_lin_vel": np.zeros((steps, 2), dtype=np.float64).tolist(),
            "base_yaw_rate": np.zeros((steps, 1), dtype=np.float64).tolist(),
            "arm_targets": None,
            "reset_hand_pos": np.asarray(p, dtype=np.float64).tolist(),
            "reset_hand_quat": np.asarray(q, dtype=np.float64).tolist(),
            "static_smooth": False,
            "move_duration_s": 0.02,
            "initial_arm_stowed": False,
            "payload_kg": 0.0,
        },
    }


def test_black_and_normal_frame_detection():
    black = np.zeros((32, 48, 3), dtype=np.uint8)
    assert videos._frame_is_flat(black) is True
    red = np.full((32, 48, 3), (255, 0, 0), dtype=np.uint8)
    assert videos._frame_is_flat(red) is True
    normal = np.tile(np.linspace(0, 255, 48, dtype=np.uint8)[None, :, None], (32, 1, 3))
    assert videos._frame_is_flat(normal) is False
    stats = videos._frame_stats(normal)
    assert stats["std"] > 50.0 and stats["mean"] > 100.0
    assert videos._frame_is_flat(np.zeros((8, 8, 3), dtype=np.float32)) is True
    assert videos._frame_stats(black)["std"] == 0.0


def test_probe_films_20_steps_writes_png_and_black_replay_is_flagged(tmp_path, monkeypatch):
    cfg = common.load_eval_config("body_test.yaml")
    card = _card("go2_arx5_joint_body_v1")
    raw = FakeEnv(1, card)
    record = _video_record(card, steps=25)
    monkeypatch.setattr(videos, "_show_only", lambda raw_env, env_index: None)
    monkeypatch.setattr(videos, "_update_scene", lambda raw_env, env_index, markers, video_cfg: None)
    import policy.locomotion.core.script_utils as script_utils

    monkeypatch.setattr(script_utils, "point_viewport_at_env", lambda raw_env, env_index: None)
    monkeypatch.setattr(script_utils, "wait_for_viewport", lambda raw_env: None)
    normal = np.tile(np.linspace(0, 255, 48, dtype=np.uint8)[None, :, None], (32, 1, 3))
    monkeypatch.setattr(script_utils, "capture_viewport_frame", lambda raw_env: normal.copy())
    clip = {"name": "standing_normal__ep0000__reached", "scenario": "standing_normal", "episode_id": 0}
    entry = {"body": "go2_arx5_joint_body_v1", "expected_label": "reached"}
    probe_png = tmp_path / "probe.png"
    result = videos._replay_body(
        Wrapper(raw), _body("go2_arx5_joint_body_v1"), card, clip, entry, record, cfg, {},
        stride=1, max_steps=20, probe_png=probe_png,
    )
    assert probe_png.is_file() and Path(result["probe_png"]) == probe_png
    assert result["black"] is False and len(result["frames"]) == 1 and result["steps"] == 20
    assert result["frame_stats"]["std"] > 1.0

    monkeypatch.setattr(script_utils, "capture_viewport_frame", lambda raw_env: np.zeros((32, 48, 3), dtype=np.uint8))
    raw2 = FakeEnv(1, card)
    black_result = videos._replay_body(
        Wrapper(raw2), _body("go2_arx5_joint_body_v1"), card, clip, entry, record, cfg, {}, stride=1
    )
    assert black_result["black"] is True
    assert len(black_result["frames"]) == 3
    assert black_result["frame_stats"]["std"] == 0.0


def test_record_clip_marks_black_status_and_prints(monkeypatch, capsys):
    clip = {
        "name": "standing_normal__ep0000__reached",
        "scenario": "standing_normal",
        "episode_id": 0,
        "out": "/tmp/should_not_write.mp4",
        "bodies": [{"body": "go2_arx5_joint_body_v1", "body_json": "unused.json", "expected_label": "reached"}],
    }
    monkeypatch.setattr(
        videos, "_load_record", lambda path, body, scenario, episode: {"episode_id": 0}
    )
    monkeypatch.setattr(
        videos,
        "_replay_body",
        lambda *a, **k: {
            "black": True, "frame_stats": {"mean": 0.0, "std": 0.0},
            "replay_differs": False, "frames": [np.zeros((4, 4, 3), dtype=np.uint8)],
        },
    )
    videos._record_clip(
        env=None, bodies_loaded={"go2_arx5_joint_body_v1": (None, {})}, clip=clip,
        cfg={"video": {}}, markers={}, stride=1, fps=25,
    )
    assert clip["status"] == "BLACK" and clip["black"] is True
    assert clip["bodies"][0]["black"] is True
    assert "BLACK" in capsys.readouterr().out


# ---- terrain test, new flat scenarios, roll report, goals, compare table, video plan ----------------
def _terrain_config():
    return terrain_test.load_config()


def _terrain_cells(n=2, cells="box_10,box_20"):
    cfg = _terrain_config()
    return cfg, terrain_test.resolve_cells(cfg, cells=cells, n_override=n)


def test_terrain_cell_layout_and_start_poses_are_body_independent():
    cfg, cells = _terrain_cells()
    assert [c["name"] for c in cells] == ["box_10", "box_20"]
    assert len(terrain_test.resolve_cells(cfg)) == 18
    for cell in cells:
        poses = terrain_test.start_poses(cell, cfg)
        again = terrain_test.start_poses(cell, cfg)
        for key in ("x", "y", "yaw", "z"):
            np.testing.assert_allclose(poses[key], again[key])
        assert np.all(np.abs(poses["x"] - cell["start_x_m"]) <= cfg["start_offset_m"] + 1e-12)
        assert np.all(np.abs(poses["y"] - cell["start_y_m"]) <= cfg["start_offset_m"] + 1e-12)
        assert np.all(np.abs(poses["yaw"] - cell["start_yaw_rad"]) <= np.radians(cfg["start_yaw_offset_deg"]) + 1e-12)
        layout = terrain_scene.cell_layout(
            terrain_scene.cell_specs()[[c["name"] for c in terrain_scene.cell_specs()].index(cell["name"])],
            cfg["speed_mps"], cfg["time_factor"], cfg["step_dt_s"],
        )
        assert layout["steps"] == cell["steps"]
        # Tile geometry: box top sits between start and finish and down starts on the 5-step top.
        assert cell["start_x_m"] < cell["finish_x_m"]
    stairs = {c["name"]: c for c in terrain_test.resolve_cells(cfg, cells="stairs_15_up,stairs_15_down,stairs_15_diag")}
    assert stairs["stairs_15_down"]["start_z_m"] == pytest.approx(0.75)
    assert stairs["stairs_15_up"]["start_z_m"] == 0.0
    assert stairs["stairs_15_diag"]["start_yaw_rad"] == pytest.approx(np.pi / 4)
    assert stairs["stairs_15_diag"]["finish_y_m"] > stairs["stairs_15_up"]["finish_y_m"]
    # Same start pose array for any body card: offsets depend only on the cell seed.
    card_a = _card("go2_arx5_joint_body_v2")
    card_b = _card("go2_arx5_locomotion_v2_1")
    assert card_a["name"] != card_b["name"]
    for cell in cells:
        np.testing.assert_allclose(terrain_test.start_poses(cell, cfg)["x"], terrain_test.start_poses(cell, cfg)["x"])


def test_steer_velocity_and_yaw_sign():
    cfg = _terrain_config()
    speed = cfg["speed_mps"]
    kp = cfg["steer"]["yaw_kp"]
    max_rate = cfg["steer"]["yaw_rate_max_rad_s"]
    lin, yaw_rate = terrain_test.steer_np(np.array([0.0, 0.0]), np.array([0.0]), np.array([1.0, 0.0]), speed, kp, max_rate)
    np.testing.assert_allclose(lin[0], [speed, 0.0], atol=1e-9)
    assert yaw_rate[0, 0] == pytest.approx(0.0, abs=1e-9)
    # Target to the left (positive y): positive yaw error, positive yaw rate, base y velocity positive.
    lin, yaw_rate = terrain_test.steer_np(
        np.array([0.0, 0.0]), np.array([0.0]), np.array([1.0, 1.0]), speed, kp, max_rate
    )
    assert yaw_rate[0, 0] > 0.0 and lin[0, 1] > 0.0
    # Target to the right: negative yaw rate.
    _, yaw_rate_r = terrain_test.steer_np(
        np.array([0.0, 0.0]), np.array([0.0]), np.array([1.0, -1.0]), speed, kp, max_rate
    )
    assert yaw_rate_r[0, 0] < 0.0
    # Clipped yaw error: target straight behind gives -max_rate, never beyond it.
    _, yaw_rate_back = terrain_test.steer_np(
        np.array([0.0, 0.0]), np.array([0.0]), np.array([-1.0, 0.0]), speed, kp, max_rate
    )
    assert yaw_rate_back[0, 0] == pytest.approx(-max_rate)
    # Facing +y with the target at +x: target is to the robot's right, base y negative.
    lin, _ = terrain_test.steer_np(
        np.array([0.0, 0.0]), np.array([np.pi / 2]), np.array([1.0, 0.0]), speed, kp, max_rate
    )
    np.testing.assert_allclose(lin[0], [0.0, -speed], atol=1e-9)


def _fake_metrics(base_xy, rolls=None, pitches=None, trunk=None, heights=None, pos_err=None, ori_err=None, speed=None):
    steps, n, _ = base_xy.shape
    zeros = np.zeros((steps, n))
    out = {
        "base_xy": np.asarray(base_xy, dtype=np.float32),
        "rolls": np.asarray(zeros if rolls is None else rolls, dtype=np.float32),
        "pitches": np.asarray(zeros if pitches is None else pitches, dtype=np.float32),
        "trunk_contact": np.asarray(zeros if trunk is None else trunk, dtype=np.float32),
        "heights": np.asarray(zeros if heights is None else heights, dtype=np.float32),
        "pos_err": np.asarray(zeros if pos_err is None else pos_err, dtype=np.float32),
        "ori_err": np.asarray(zeros if ori_err is None else ori_err, dtype=np.float32),
    }
    if speed is not None:
        out["speed"] = np.asarray(speed, dtype=np.float32)
    return out


def test_terrain_success_fall_finish_and_metrics_logic():
    cfg, _ = _terrain_cells()
    cell = terrain_test.resolve_cells(cfg, cells="box_10", n_override=5)[0]
    origin = np.array([10.0, -4.0])
    n = 5
    steps = int(cell["steps"])
    base = np.zeros((steps, n, 2))
    base[..., 0] = origin[0] + cell["start_x_m"]
    base[..., 1] = origin[1] + cell["start_y_m"]
    # ep0 crosses at 10; ep1 never; ep2 falls at 3; ep3 crosses at 5 then falls at 20;
    # ep4 leaves the tile at 2; ep0/ep3 cross the box x range [-0.75, 0.75] first.
    base[:11, 0, 0] = origin[0] + np.linspace(cell["start_x_m"], cell["finish_x_m"] + 0.5, 11)
    base[11:, 0, 0] = origin[0] + cell["finish_x_m"] + 0.5
    base[:6, 3, 0] = origin[0] + np.linspace(cell["start_x_m"], cell["finish_x_m"] + 0.5, 6)
    base[6:50, 3, 0] = origin[0] + cell["finish_x_m"] + 0.5
    base[2:, 4, 0] = origin[0] + 100.0
    fall_step = np.array([-1, -1, 3, 50, -1])
    rolls = np.zeros((steps, n))
    pitches = np.zeros((steps, n))
    heights = np.zeros((steps, n))
    heights[:, 0] = 0.25
    heights[:, 3] = 0.25
    pos_err = np.zeros((steps, n))
    ori_err = np.zeros((steps, n))
    rolls[:, 0] = np.radians(10.0)  # +10 deg roll on ep0
    pitches[:, 0] = np.radians(-4.0)
    pos_err[:, :] = 0.05
    ori_err[:, :] = 0.2
    trunk = np.zeros((steps, n))
    trunk[:5, 0] = 1.0
    metrics = _fake_metrics(base, rolls, pitches, trunk, heights, pos_err, ori_err)
    row, out = terrain_test.evaluate_cell(cell, metrics, fall_step, origin, cfg)
    assert out["success"].tolist() == [True, False, False, True, False]
    assert out["no_fall"].tolist() == [True, True, False, False, False]
    assert out["reached"].tolist() == [True, False, False, True, False]
    assert out["timed_out"].tolist() == [False, True, False, False, False]
    assert out["lateral_guard"] == (-0.75, 0.75, 3.0)
    assert row["success"] == 2 and row["no_fall"] == 2 and row["reached_finish"] == 2 and row["timed_out"] == 1
    assert row["success_wilson"]["n"] == 5
    assert row["lateral_guard"]["pass"] == 2
    assert row["base_height_change_m"] is not None
    assert row["base_height_change_m"]["direction"] == "rise"
    assert row["base_height_change_m"]["n_success"] == 2
    assert row["median_crossing_time_s"] == pytest.approx(np.median([9 * cfg["step_dt_s"], 5 * cfg["step_dt_s"]]))
    assert row["trunk_contact_share"] is not None and 0.0 < row["trunk_contact_share"] < 1.0
    assert row["signed_mean_roll_deg"] > 0.0
    assert row["hand_position_error_m"]["median"] is not None
    assert row["hand_position_error_m"]["median"] > 0.0
    active_total = float(out["active"].sum())
    pitch_samples = float(out["active"][:, 0].sum())
    assert row["mean_abs_pitch_deg"] == pytest.approx(4.0 * pitch_samples / active_total, rel=1e-3)
    assert "success" in row["definitions"] and "timed_out" in row["definitions"]
    # Walking around the 6 m wide box (|y| > 3.0 m while x is in the box range) fails the guard.
    side = base.copy()
    side[:, 0, 1] = origin[1] + 3.2
    row_s, out_s = terrain_test.evaluate_cell(cell, _fake_metrics(side, rolls, pitches, trunk, heights), fall_step, origin, cfg)
    assert out_s["success"].tolist() == [False, False, False, True, False]
    assert out_s["reached"].tolist() == [True, False, False, True, False]
    assert row_s["lateral_guard"]["pass"] == 1
    # Posture-free: a lower or taller stance does not change success when the path stays inside the width.
    flatter = heights - 0.07
    row_f, out_f = terrain_test.evaluate_cell(cell, _fake_metrics(base, rolls, pitches, trunk, flatter), fall_step, origin, cfg)
    assert out_f["success"].tolist() == [True, False, False, True, False]
    # Down stairs guard covers x = 1.2..2.7 m with half width 3.0 m.
    down = terrain_test.resolve_cells(cfg, cells="stairs_05_down", n_override=2)[0]
    dbase = np.zeros((int(down["steps"]), 2, 2))
    dbase[:11, 0, 0] = origin[0] + np.linspace(down["start_x_m"], down["finish_x_m"] + 0.5, 11)
    dbase[11:, 0, 0] = origin[0] + down["finish_x_m"] + 0.5
    dbase[:, 1, 0] = origin[0] + down["start_x_m"]
    dbase[:, :, 1] = origin[1]
    _, dout_ok = terrain_test.evaluate_cell(down, _fake_metrics(dbase), np.array([-1, -1]), origin, cfg)
    assert dout_ok["lateral_guard"] == (1.2, 2.7, 3.0)
    assert dout_ok["success"].tolist() == [True, False]
    dside = dbase.copy()
    dside[:, 0, 1] = origin[1] + 3.2
    _, dout_side = terrain_test.evaluate_cell(down, _fake_metrics(dside), np.array([-1, -1]), origin, cfg)
    assert dout_side["success"].tolist() == [False, False]


class DummyBody:
    def reset(self, env_ids):
        return None

    def act(self, obs, command):
        n = int(obs.shape[0]) if hasattr(obs, "shape") else 1
        return torch.zeros(n, 18)


class KinematicTerrainEnv(FakeEnv):
    """Kinematic fake robot: follows the base command exactly and rides the tile height field."""

    def __init__(
        self,
        num_envs,
        card,
        cells_by_env,
        origins_by_name,
        *,
        climb=True,
        stand_height=0.25,
        side_path_offset_m=None,
        tip_envs=(),
        tip_after=-1,
        **kw,
    ):
        super().__init__(num_envs, card, motion=False, hard=True, **kw)
        self.cell_env = list(cells_by_env)
        self.origins_by_name = dict(origins_by_name)
        self.climb = bool(climb)
        self.stand_height = float(stand_height)
        self.side_path_offset_m = None if side_path_offset_m is None else float(side_path_offset_m)
        self.tip_envs = {int(v) for v in tip_envs}
        self.tip_after = int(tip_after)
        self.tipped = torch.zeros(self.num_envs, dtype=torch.bool)

    def step(self, actions):
        n = self.num_envs
        dt = self.dt
        quat = self._root_quat_w
        x, y, z, w = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
        yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        vx_b, vy_b = self.base_lin_vel[:, 0], self.base_lin_vel[:, 1]
        vx_w = torch.cos(yaw) * vx_b - torch.sin(yaw) * vy_b
        vy_w = torch.sin(yaw) * vx_b + torch.cos(yaw) * vy_b
        old_x = self._root_pos_w[:, 0].clone()
        new_x = old_x + vx_w * dt
        new_y = self._root_pos_w[:, 1] + vy_w * dt
        new_yaw = yaw + self.yaw_rate[:, 0] * dt
        self._root_pos_w[:, 0] = new_x
        self._root_pos_w[:, 1] = new_y
        if self.side_path_offset_m is not None:
            for e in range(n):
                cell = self.cell_env[e]
                origin = self.origins_by_name[cell["name"]]
                self._root_pos_w[e, 0] = float(old_x[e]) + 0.5 * dt
                self._root_pos_w[e, 1] = origin[1] + self.side_path_offset_m
        if self.climb:
            for e in range(n):
                cell = self.cell_env[e]
                origin = self.origins_by_name[cell["name"]]
                local_x = float(self._root_pos_w[e, 0]) - origin[0]
                local_y = float(self._root_pos_w[e, 1]) - origin[1]
                self._root_pos_w[e, 2] = terrain_scene.ground_height_m(cell, local_x, local_y) + self.stand_height
        if self.tip_envs and self.tip_after >= 0:
            for e in self.tip_envs:
                if self.ticks + 1 >= self.tip_after:
                    self.tipped[e] = True
        yaw_quat = torch.stack(
            [torch.zeros_like(new_yaw), torch.zeros_like(new_yaw), torch.sin(0.5 * new_yaw), torch.cos(0.5 * new_yaw)],
            dim=-1,
        )
        roll = 1.3
        tip_quat = torch.tensor([np.sin(0.5 * roll), 0.0, 0.0, np.cos(0.5 * roll)], dtype=torch.float32)
        self._root_quat_w = torch.where(self.tipped.unsqueeze(-1), tip_quat.unsqueeze(0), yaw_quat)
        self.ticks += 1
        self.reset_time_outs.zero_()
        if self.timeout_envs and self.ticks > self.timeout_from_step:
            for e in self.timeout_envs:
                self.reset_time_outs[e] = True
        self._sync_joint_data()
        return self.get_observations(), torch.zeros(n), torch.zeros(n, dtype=torch.bool), {"reward_heads": torch.zeros(n, 2)}


def _kinematic_batch(
    tmp_path, cells, *, n=1, climb=True, stand_height=0.25, side_path_offset_m=None,
    tip_envs=(), tip_after=-1, timeout_envs=(), timeout_from_step=-1,
    record_video=False, spare=0,
):
    tcfg = _terrain_config()
    card = _card("go2_arx5_joint_body_v1")
    names = [c["name"] for c in tcfg["cells"]]
    origins = np.zeros((2, len(names), 3))
    origins_by_name = {}
    for col, cell in enumerate(tcfg["cells"]):
        origins[0, col, 0] = 0.0
        origins[0, col, 1] = col * 9.0
        origins_by_name[cell["name"]] = (0.0, col * 9.0)
    names_arr = np.array([[[name] for name in names]] * 2, dtype="<U32")
    cells_by_env = [cell for cell in cells for _ in range(n)]
    cells_by_env += [cells_by_env[i % len(cells_by_env)] for i in range(spare)]
    raw = KinematicTerrainEnv(
        len(cells_by_env), card, cells_by_env, origins_by_name, climb=climb,
        stand_height=stand_height, side_path_offset_m=side_path_offset_m,
        tip_envs=tip_envs, tip_after=tip_after, terrain_origins=origins, terrain_names=names_arr,
        timeout_envs=timeout_envs, timeout_from_step=timeout_from_step,
    )
    env = Wrapper(raw)
    result = terrain_test._run_batch(
        env, DummyBody(), card, cells, tcfg,
        body_name="kin", out_dir=tmp_path, write_logs=False, record_video=record_video,
    )
    return result, raw


def test_kinematic_robot_with_low_stance_scores_success_1_in_every_cell(tmp_path):
    tcfg = _terrain_config()
    all_cells = terrain_test.resolve_cells(tcfg, n_override=1)
    assert len(all_cells) == 18
    for group in terrain_test.batch_cells_for(tcfg, all_cells):
        # Spawn at +0.40 m above ground (start_poses), then stand at 0.25 m: a posture-free guard must pass.
        result, _raw = _kinematic_batch(tmp_path, group, n=1, stand_height=0.25)
        assert result["timeout_resets"] == 0
        for name, row in result["cells"].items():
            assert row["success_rate"] == 1.0, (name, row["success_rate"], row["lateral_guard"], row["timed_out_rate"])
            assert row["no_fall_rate"] == 1.0
            assert row["timeout_resets"] == 0
            assert row["hand_position_error_m"]["median"] is not None
            assert row["base_height_change_m"] is not None
            if name.startswith("box_10") or name == "stairs_10_up":
                assert row["base_height_change_m"]["median_change_m"] > 0.05


def test_robot_walking_around_the_obstacle_scores_0_on_stairs_and_box(tmp_path):
    tcfg = _terrain_config()
    names = "box_10,stairs_05_up,stairs_05_down,stairs_05_diag"
    cells = terrain_test.resolve_cells(tcfg, cells=names, n_override=1)
    result, _raw = _kinematic_batch(tmp_path, cells, n=1, side_path_offset_m=3.2)
    for name, row in result["cells"].items():
        assert row["success_rate"] == 0.0, (name, row["success_rate"])
        assert row["reached_finish_rate"] == 1.0  # the line is crossed beside the obstacle
        assert row["lateral_guard"]["pass"] == 0


def test_batch_smaller_than_the_env_scores_only_its_own_robots(tmp_path):
    cells = terrain_test.resolve_cells(_terrain_config(), cells="box_10,box_20", n_override=2)
    # Robots 4-7 are spares; two of them tip over and must not count.
    result, raw = _kinematic_batch(tmp_path, cells, n=2, spare=4, tip_envs=(4, 7), tip_after=5)
    assert raw.num_envs == 8 and result["envs"] == 4
    for row in result["cells"].values():
        assert row["n"] == 2 and row["success_rate"] == 1.0 and row["no_fall_rate"] == 1.0


def test_robot_that_tips_over_counts_as_a_fall(tmp_path):
    tcfg = _terrain_config()
    cells = terrain_test.resolve_cells(tcfg, cells="box_10", n_override=1)
    result, _raw = _kinematic_batch(tmp_path, cells, n=1, tip_envs=(0,), tip_after=5)
    row = result["cells"]["box_10"]
    assert row["no_fall"] == 0 and row["success"] == 0
    assert row["timed_out"] == 0


def test_a_reset_after_a_fall_is_not_a_timeout_reset(tmp_path):
    cells = terrain_test.resolve_cells(_terrain_config(), cells="box_10", n_override=2)
    result, _raw = _kinematic_batch(tmp_path, cells, n=2, tip_envs=(0,), tip_after=5,
                                    timeout_envs=(0,), timeout_from_step=12)
    assert result["cells"]["box_10"]["no_fall"] == 1
    assert result["timeout_resets"] == 0


def test_timeout_resets_are_counted_and_abort(tmp_path):
    tcfg = _terrain_config()
    cells = terrain_test.resolve_cells(tcfg, cells="box_10", n_override=2)
    result, _raw = _kinematic_batch(tmp_path, cells, n=2, timeout_envs=(0,), timeout_from_step=3)
    assert result["timeout_resets"] > 0
    assert result["cells"]["box_10"]["timeout_resets"] > 0
    terrain_test._abort_on_timeouts(0)
    with pytest.raises(RuntimeError, match="time-out resets"):
        terrain_test._abort_on_timeouts(result["timeout_resets"])


def test_terrain_video_record_reset_rows_are_per_robot_and_json_small(tmp_path):
    tcfg = _terrain_config()
    cell = terrain_test.resolve_cells(tcfg, cells="box_20", n_override=2)[0]
    cell = {**cell, "_origin_xy": np.array([0.0, 0.0])}
    steps = int(cell["steps"])
    n_env = 6
    rows_pos = np.arange(n_env * 3, dtype=np.float64).reshape(n_env, 3) + 100.0
    rows_quat = np.arange(n_env * 4, dtype=np.float64).reshape(n_env, 4) + 200.0
    state = {}
    for name in common.STATE_FIELDS:
        if name in ("terrain_level", "terrain_col"):
            state[name] = np.arange(n_env, dtype=np.int64)
        elif name == "payload_kg":
            state[name] = np.arange(n_env, dtype=np.float64)
        elif name in ("joint_pos", "joint_vel"):
            state[name] = np.arange(n_env * 18, dtype=np.float64).reshape(n_env, 18)
        else:
            state[name] = np.arange(n_env * 3, dtype=np.float64).reshape(n_env, 3)
    context = {
        "reset_hand_pos": rows_pos,
        "reset_hand_quat": rows_quat,
        "base_lin_vel_path": np.arange(steps * n_env * 2, dtype=np.float64).reshape(steps, n_env, 2),
        "base_yaw_rate_path": np.arange(steps * n_env, dtype=np.float64).reshape(steps, n_env, 1),
        "start_state": state,
    }
    out = {
        "success": np.array([True, False]),
        "no_fall": np.array([True, False]),
        "reached": np.array([True, False]),
    }
    env_offset = 2
    ids, records = terrain_test._cell_episode_records(cell, out, context, env_offset, tcfg)
    assert ids == [0, 1] and len(records) == 2
    for k, rec in zip(ids, records):
        e = env_offset + k
        cmd = rec["command"]
        assert np.asarray(cmd["reset_hand_pos"]).shape == (3,)
        assert np.asarray(cmd["reset_hand_quat"]).shape == (4,)
        assert np.asarray(cmd["hand_pos"]).shape == (steps, 3)
        assert np.asarray(cmd["hand_quat"]).shape == (steps, 4)
        assert np.asarray(cmd["reset_hand_pos"]).tolist() == rows_pos[e].tolist()
        assert np.asarray(cmd["reset_hand_quat"]).tolist() == rows_quat[e].tolist()
        np.testing.assert_allclose(np.asarray(cmd["hand_pos"]), np.tile(rows_pos[e], (steps, 1)))
        np.testing.assert_allclose(np.asarray(cmd["hand_quat"]), np.tile(rows_quat[e], (steps, 1)))
        np.testing.assert_allclose(
            np.asarray(cmd["base_lin_vel"])[:, 0], context["base_lin_vel_path"][:, e, 0]
        )
    assert not np.allclose(records[0]["command"]["reset_hand_pos"], records[1]["command"]["reset_hand_pos"])

    # Real fake-env record for the three video cells: JSON stays well under 5 MB.
    video_cells = terrain_test.resolve_cells(tcfg, cells=",".join(tcfg["video_cells"]), n_override=2)
    result, raw = _kinematic_batch(tmp_path, video_cells, n=2, record_video=True)
    payload = {"bodies": {"kin": {"cells": result["cells"]}}}
    path = tmp_path / "terrain_test_kin.json"
    common.write_json(path, payload)
    assert path.stat().st_size < 5 * 1024 * 1024, path.stat().st_size
    for name in tcfg["video_cells"]:
        row = result["cells"][name]
        assert row["episode_records"], name
        for rec in row["episode_records"]:
            cmd = rec["command"]
            assert np.asarray(cmd["hand_pos"]).shape == (steps, 3)
            assert np.asarray(cmd["hand_quat"]).shape == (steps, 4)
            assert np.asarray(cmd["reset_hand_pos"]).shape == (3,)
            assert np.asarray(cmd["reset_hand_quat"]).shape == (4,)


def test_fake_chain_terrain_test_to_video_plan_to_restore_label(tmp_path, monkeypatch):
    tcfg = _terrain_config()
    video_cells = terrain_test.resolve_cells(tcfg, cells=",".join(tcfg["video_cells"]), n_override=2)
    result, raw = _kinematic_batch(tmp_path, video_cells, n=2, record_video=True)
    body_name = "go2_arx5_joint_body_v3"
    total = {"schema": 1, "script": "terrain_test", "status": "MEASURED",
             "bodies": {body_name: {"cells": result["cells"]}}}
    terrain_dir = tmp_path / "terrain_test"
    terrain_dir.mkdir()
    terrain_file = terrain_dir / f"terrain_test_{body_name}.json"
    common.write_json(terrain_file, total)
    assert terrain_file.stat().st_size < 5 * 1024 * 1024
    body_dir = tmp_path / "body_test"
    body_dir.mkdir()
    plan = videos.plan_videos(
        [body_name], body_dir, tmp_path / "fall", tmp_path / "videos",
        terrain_dir=terrain_dir, clips_requested="box_20:any",
    )
    assert len(plan["clips"]) == 1
    clip = plan["clips"][0]
    assert clip["terrain"] is True and clip["scenario"] == "box_20"
    record_from_file = videos._load_record(str(terrain_file), body_name, "box_20", clip["episode_id"])
    expected = str(record_from_file["label"])
    assert expected == record_from_file["label"]

    # Replay from the JSON record on a fresh kinematic env: no hand-made record.
    card = _card("go2_arx5_joint_body_v1")
    cell = terrain_test.resolve_cells(tcfg, cells="box_20", n_override=1)[0]
    geom = record_from_file["cell_geometry"]
    origin = tuple(float(v) for v in geom["origin_xy_m"])
    origins_by_name = {cell["name"]: origin}
    names_arr = np.array([[[cell["name"]]]], dtype="<U32")
    origins_grid = np.zeros((2, 1, 3))
    origins_grid[0, 0, 0], origins_grid[0, 0, 1] = origin
    fresh = KinematicTerrainEnv(
        1, card, [cell], origins_by_name, climb=True, stand_height=0.25,
        terrain_origins=origins_grid, terrain_names=names_arr,
    )
    monkeypatch.setattr(videos, "_show_only", lambda raw_env, env_index: None)
    monkeypatch.setattr(videos, "_update_scene", lambda raw_env, env_index, markers, video_cfg: None)
    monkeypatch.setattr(videos, "_annotate", lambda frame, lines: frame)
    import policy.locomotion.core.script_utils as script_utils

    monkeypatch.setattr(script_utils, "point_viewport_at_env", lambda raw_env, env_index: None)
    normal = np.arange(8 * 8 * 3, dtype=np.uint8).reshape(8, 8, 3)
    monkeypatch.setattr(script_utils, "capture_viewport_frame", lambda raw_env: normal.copy())
    cfg = common.load_eval_config("body_test.yaml")
    entry = clip["bodies"][0]
    replay = videos._replay_body(
        Wrapper(fresh), DummyBody(), card, clip, entry, record_from_file, cfg, {},
        stride=2,
    )
    assert replay["replay_label"] == expected == entry["expected_label"]
    assert replay["replay_label_differs"] is False
    assert replay["replay_differs"] is False


def test_v21_body_arm_ik_maps_stowed_hand_command_to_stowed_arm():
    """v2.1 reads the hand error block (frame cols 62:71) and takes one IK step toward the target."""
    added = []
    for name, rel in (
        ("policy", "policy"),
        ("policy.locomotion", "policy/locomotion"),
        ("policy.locomotion.tasks", "policy/locomotion/tasks"),
        ("policy.locomotion.tasks.arm_aware_v2", "policy/locomotion/tasks/arm_aware_v2"),
    ):
        if name not in sys.modules:
            mod = types.ModuleType(name)
            mod.__path__ = [str(_REPO / rel)]
            sys.modules[name] = mod
            added.append(name)
    try:
        adapters = _load("_body_fake_adapters", _REPO / "policy/locomotion/plugins/jeplo_lab3/rl/eval/body_adapters.py")
        layout = common.whole_body_layout()[1]
        mapping = common.action_mapping("joint_body_v1")
        body = object.__new__(adapters.JeploV21Body)
        body._arm_low = torch.as_tensor(mapping["arm_soft_low"], dtype=torch.float32)
        body._arm_high = torch.as_tensor(mapping["arm_soft_high"], dtype=torch.float32)
        body._wb_layout = layout
        obs = torch.zeros(1, int(layout.total_obs_dim))
        obs[0, 45:51] = 0.0  # current arm joints at the stowed pose
        obs[0, 62:65] = 0.0  # position error: target is the stowed hand pose
        obs[0, 65:71] = torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0])
        arm_targets = body._arm_ik_targets(obs, torch)
        assert arm_targets.shape == (1, 6)
        assert torch.allclose(arm_targets, torch.zeros(1, 6), atol=1e-6)
        # A non-zero stowed-command error moves the arm toward the commanded hand pose.
        obs[0, 62] = 0.01
        moved = body._arm_ik_targets(obs, torch)
        assert not torch.allclose(moved, arm_targets, atol=1e-6)
    finally:
        for name in added:
            sys.modules.pop(name, None)


def test_hard_ground_hand_error_uses_base_frame(tmp_path):
    card = _card("go2_arx5_joint_body_v1")

    class FrameProbeEnv(FakeEnv):
        def body_state(self):
            state = super().body_state()
            state["hand_pos_heading"] = state["hand_pos_heading"] + 10.0
            state["hand_quat_heading"] = torch.tensor([1.0, 0.0, 0.0, 0.0]).expand(self.num_envs, 4).clone()
            return state

    raw = FrameProbeEnv(2, card, hard=True)
    env = Wrapper(raw)
    pos, quat = common.stowed_hand_pose(np.zeros(6))
    command = {
        "hand_pos": np.tile(np.asarray(pos, dtype=np.float32), (2, 1)),
        "hand_quat": np.tile(np.asarray(quat, dtype=np.float32), (2, 1)),
        "base_lin_vel": np.zeros((2, 2), dtype=np.float32),
        "base_yaw_rate": np.zeros((2, 1), dtype=np.float32),
        "static_smooth": False,
        "move_duration_s": 1.0,
        "initial_arm_stowed": False,
        "payload_kg": 0.0,
    }
    run = common.run_eval_loop(
        env, DummyBody(), body_name="probe", node_kind="probe", node_id="probe",
        steps=2, n_score=2, dt=0.02, gains_spec=card["trained_leg_gains"], command=command,
        write_logs=False, capture_metrics=True,
    )
    assert float(np.max(run["metrics"]["pos_err"])) < 0.05
    assert float(np.max(run["metrics"]["ori_err"])) < 0.05


def test_terrain_plan_dry_run_and_resume_fields():
    args = SimpleNamespace(
        body=["go2_arx5_joint_body_v3"], checkpoint=None, random_init=False, seed=42, dry_run=True,
    )
    plan = terrain_test.build_plan(args)
    assert len(plan["cells"]) == 18 and len(plan["batches"]) == 3
    assert all(b["envs"] == 1536 for b in plan["batches"])
    assert plan["robot_counts"]["max_batch_envs"] == 1536
    assert plan["time_estimate"]["sim_s"] > 0 and plan["scene"]["triangles"] > 0
    assert plan["cells"][0]["name"] == "stairs_05_up"
    assert plan["scene"]["step_depth_m"] == pytest.approx(0.30)
    sub = SimpleNamespace(
        body=["go2_arx5_joint_body_v3"], checkpoint=None, random_init=False, seed=42, dry_run=True,
        cells="stairs_15_up,box_20", n_override=4,
    )
    sub_plan = terrain_test.build_plan(sub)
    assert [c["name"] for c in sub_plan["cells"]] == ["stairs_15_up", "box_20"]
    assert all(c["n"] == 4 for c in sub_plan["cells"])
    with pytest.raises(ValueError):
        terrain_test.resolve_cells(_terrain_config(), cells="nope")
    # Resume identity changes with a checkpoint and stays stable otherwise.
    ck_args = SimpleNamespace(body=["go2_arx5_joint_body_v3"], checkpoint=["go2_arx5_joint_body_v3=/x.pt"],
                              random_init=False, seed=42)
    card = _card("go2_arx5_joint_body_v3")
    cells = terrain_test.resolve_cells(_terrain_config())
    tcfg = _terrain_config()
    hash_a = terrain_test._config_hash(ck_args, "go2_arx5_joint_body_v3", card, tcfg, cells)
    hash_b = terrain_test._config_hash(ck_args, "go2_arx5_joint_body_v3", card, tcfg, cells)
    ck_args.checkpoint = None
    hash_c = terrain_test._config_hash(ck_args, "go2_arx5_joint_body_v3", card, tcfg, cells)
    assert hash_a == hash_b and hash_a != hash_c


def test_new_flat_scenarios_use_v3_target_config_and_walking_look():
    cfg = common.load_eval_config("body_test.yaml")
    card = _card("go2_arx5_joint_body_v2")
    calls = []
    look_calls = []

    def fake_draw(family, count, seed, task_name, **kwargs):
        calls.append((family, count, seed, task_name))
        return {"hand_pos": np.tile([0.3, 0.0, 0.0], (count, 1)), "hand_quat": np.tile([0.0, 0.0, 0.0, 1.0], (count, 1))}

    def fake_look(task_name, count, seed):
        look_calls.append((task_name, count, seed))
        return {
            "hand_pos": np.tile([0.3, 0.0, 0.0], (count, 1)),
            "hand_quat": np.tile([0.0, 0.0, 0.0, 1.0], (count, 1)),
            "pose_counts": {"drawer": count // 4, "pick": count // 4, "place": count // 4, "floor_pick": count // 4},
        }

    replay = _synthetic_replay()
    monkeypatch = pytest.MonkeyPatch()
    try:
        monkeypatch.setattr(body_test.common, "draw_training_hand_targets", fake_draw)
        monkeypatch.setattr(body_test.common, "look_targets_equal_parts", fake_look)
        scenarios = {s["name"]: s for s in body_test.resolve_scenarios(cfg)}
        holdable = body_test._scenario_command(scenarios["standing_low_holdable"], 4, cfg, card, replay)
        floor = body_test._scenario_command(scenarios["standing_floor"], 4, cfg, card, replay)
        look = body_test._scenario_command(scenarios["walking_look"], 4, cfg, card, replay)
        s23 = body_test._scenario_command(scenarios["standing_normal"], 4, cfg, card, replay)
    finally:
        monkeypatch.undo()
    by_family = {(c[0], c[3]) for c in calls}
    assert ("low", "joint_body_v3") in by_family
    assert ("floor", "joint_body_v3") in by_family
    assert ("reachable", "joint_body_v2") in by_family
    assert all(family != "look" for family, _task in by_family)
    assert look_calls == [("joint_body_v3", 4, 311)]
    assert holdable["target_task_config"] == "joint_body_v3"
    assert floor["target_task_config"] == "joint_body_v3" and floor["base_lin_vel"][:, 0].max() == 0.0
    assert look["target_task_config"] == "joint_body_v3"
    assert look["look_pose_counts"] == {"drawer": 1, "pick": 1, "place": 1, "floor_pick": 1}
    np.testing.assert_allclose(look["base_lin_vel"][:, 0], cfg["walking_speed_mps"])
    assert s23["target_task_config"] == "joint_body_v2"


def test_look_targets_equal_parts_seeded(tmp_path):
    import yaml

    cfg = common.task_config("joint_body_v3")
    look_file = tmp_path / "policy_camera.yaml"
    poses = {
        "drawer": [0.10, 1.00, 0.50, 0.0, 0.2, 0.0],
        "pick": [0.20, 1.10, 0.60, 0.1, 0.3, 0.1],
        "place": [0.30, 1.20, 0.70, 0.2, 0.4, 0.2],
        "floor_pick": [0.40, 1.30, 0.80, 0.3, 0.5, 0.3],
    }
    look_file.write_text(yaml.safe_dump({"look_poses": poses}))
    patched = dict(cfg)
    patched["targets"] = dict(cfg["targets"])
    patched["targets"]["look_pose_file"] = str(look_file)
    original = common.task_config
    common.task_config = lambda name="joint_body_v1": patched
    try:
        out = common.look_targets_equal_parts("joint_body_v3", 256, 311)
        again = common.look_targets_equal_parts("joint_body_v3", 256, 311)
        assert out["pose_counts"] == {"drawer": 64, "pick": 64, "place": 64, "floor_pick": 64}
        np.testing.assert_allclose(out["hand_pos"], again["hand_pos"])
        np.testing.assert_allclose(out["hand_quat"], again["hand_quat"])
        # Every drawn pose is one of the four look-pose FK positions, 64 times each.
        references = {}
        for name, q in poses.items():
            pos, quat = common.stowed_hand_pose(np.asarray(q, dtype=np.float64))
            references[name] = (pos, quat)
        counts = {name: 0 for name in poses}
        for i in range(out["hand_pos"].shape[0]):
            matched = [n for n, (pos, _q) in references.items() if np.allclose(out["hand_pos"][i], pos, atol=1e-6)]
            assert len(matched) == 1
            counts[matched[0]] += 1
        assert counts == {name: 64 for name in poses}
        # Order is shuffled by seed, not a fixed block order.
        first_rows = [out["hand_pos"][i].tolist() for i in range(8)]
        assert not all(np.allclose(first_rows[i], first_rows[0]) for i in range(4))
        uneven = common.look_targets_equal_parts("joint_body_v3", 10, 5)
        assert uneven["pose_counts"] == {"drawer": 3, "pick": 3, "place": 2, "floor_pick": 2} or sorted(
            uneven["pose_counts"].values()
        ) == [2, 2, 3, 3]
        three = dict(poses)
        three.pop("floor_pick")
        look_file.write_text(yaml.safe_dump({"look_poses": three}))
        fewer = common.look_targets_equal_parts("joint_body_v3", 10, 5)
        assert sorted(fewer["pose_counts"].values()) == [3, 3, 4]
    finally:
        common.task_config = original
    patched["targets"]["look_pose_file"] = str(tmp_path / "missing.yaml")
    common.task_config = lambda name="joint_body_v1": patched
    try:
        with pytest.raises(FileNotFoundError, match="look pose file not found"):
            common.look_targets_equal_parts("joint_body_v3", 8, 1)
    finally:
        common.task_config = original


def test_roll_and_pitch_report_definitions():
    steps, n = 10, 2
    rolls = np.zeros((steps, n))
    rolls[:5, 0] = np.radians(10.0)
    rolls[5:, 0] = np.radians(-2.0)
    rolls[:, 1] = np.radians(0.0)
    pitches = np.zeros((steps, n))
    pitches[:, 0] = np.radians(-4.0)
    active = np.ones((steps, n), dtype=bool)
    report = body_test._tilt_report(rolls, pitches, active, n_samples=int(active.sum()))
    assert report["roll_report"]["signed_mean_roll_deg"] == pytest.approx(2.0)
    assert report["roll_report"]["mean_size_roll_deg"] == pytest.approx((10.0 * 5 + 2.0 * 5) / 20.0)
    assert report["roll_report"]["share_time_above_5_deg"] == pytest.approx(5.0 / 20.0)
    assert report["pitch_report"]["signed_mean_pitch_deg"] == pytest.approx(-2.0)
    assert report["pitch_report"]["mean_size_pitch_deg"] == pytest.approx(2.0)
    assert report["pitch_report"]["share_time_above_5_deg"] == pytest.approx(0.0)
    for key in ("signed_mean_roll_deg", "mean_size_roll_deg", "share_time_above_5_deg"):
        assert key in report["roll_report"]["definitions"]
    for key in ("signed_mean_pitch_deg", "mean_size_pitch_deg", "share_time_above_5_deg"):
        assert key in report["pitch_report"]["definitions"]


def test_v3_goals_block_is_config_selected_by_task_config():
    cfg = common.load_eval_config("body_test.yaml")
    names = [s["name"] for s in cfg["scenarios"]]

    def row(no_fall=1.0, reached=0.9, pos=0.01, angle=5.0, roll=0.0):
        return {
            "n": 256, "no_fall_rate": no_fall, "reached_rate": reached,
            "hand_position_error_m": {"median": pos}, "hand_orientation_error_deg": {"median": angle},
            "tilt_deg": {"mean_roll": {"mean": roll}}, "log": None,
        }

    rows = {name: row() for name in names}
    rows["standing_normal"] = row(reached=0.86, pos=0.02, angle=8.0)
    rows["standing_low_holdable"] = row(reached=0.61, pos=0.04)
    rows["standing_floor"] = row(reached=0.10)
    rows["standing_low"] = row(reached=0.10)
    rows["walking_look"] = row(roll=-2.5)
    rows["walking_stowed"] = row(roll=2.0)
    good = body_test.evaluate_goals(
        cfg, {"v3": {"scenarios": rows, "expected": names, "task_config": "joint_body_v3"}}
    )["v3"]
    assert good["goals_met"] is True and good["missed_goals"] == []
    assert "no_fall:old_official" not in good["entries"]
    assert "reached:standing_low" not in good["entries"] and "reached:standing_floor" not in good["entries"]
    assert good["entries"]["reached:standing_normal"]["goal"] == pytest.approx(0.85)
    assert good["entries"]["position_median_m:standing_normal"]["goal"] == pytest.approx(0.025)
    assert good["entries"]["angle_median_deg:standing_normal"]["goal"] == pytest.approx(10.0)
    assert good["entries"]["abs_mean_roll_deg:walking_look"]["goal"] == pytest.approx(3.0)
    assert good["entries"]["position_median_m:replay_path_old"]["goal"] == pytest.approx(0.03)
    assert "position_median_m:replay_path_true" not in good["entries"]
    assert good["report_hope"] == {"standing_floor": 0.5}

    bad = {name: dict(rows[name]) for name in names}
    bad["standing_normal"] = row(reached=0.84, pos=0.026, angle=11.0)
    bad["standing_low_holdable"] = row(reached=0.59, pos=0.04)
    bad["walking_look"] = row(roll=3.2)
    bad["standing_low"] = row(no_fall=0.9)
    bad["replay_path_old"] = row(pos=0.032)
    res = body_test.evaluate_goals(
        cfg, {"v3": {"scenarios": bad, "expected": names, "task_config": "joint_body_v3"}}
    )["v3"]
    assert res["goals_met"] is False
    for key in (
        "reached:standing_normal", "position_median_m:standing_normal", "angle_median_deg:standing_normal",
        "reached:standing_low_holdable", "abs_mean_roll_deg:walking_look", "no_fall:standing_low",
        "position_median_m:replay_path_old",
    ):
        assert key in res["missed_goals"]
    assert "position_median_m:replay_path_true" not in res["entries"]
    assert "no_fall:standing_floor" not in res["missed_goals"]
    # Other task configs keep the S23 goals block.
    legacy = body_test.evaluate_goals(
        cfg, {"v21": {"scenarios": rows, "expected": names, "task_config": "arm_aware_v2"}}
    )["v21"]
    assert legacy["entries"]["angle_median_deg:standing_normal"]["goal"] == pytest.approx(20.0)


def test_compare_table_and_relative_terrain_goals(tmp_path, capsys):
    body_dir = tmp_path

    def _write_body_test_json(path, body, scenarios):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"bodies": {body: {"scenarios": scenarios}}}))
        return path
    flat_v2 = _write_body_test_json(
        body_dir / "body_test_go2_arx5_joint_body_v2.json", "go2_arx5_joint_body_v2",
        {"standing_normal": {"n": 1024, "reached_rate": 0.9, "reached_wilson": common.wilson_report(922, 1024),
                             "no_fall_rate": 0.99, "no_fall_wilson": common.wilson_report(1014, 1024),
                             "hand_position_error_m": {"median": 0.028},
                             "hand_orientation_error_deg": {"median": 2.5},
                             "tilt_deg": {"mean_roll": {"mean": -8.2}, "mean_abs_roll_deg": 9.1}},
         "replay_path_old": {"n": 256, "reached_rate": 0.95, "reached_wilson": common.wilson_report(243, 256),
                             "no_fall_rate": 1.0, "no_fall_wilson": common.wilson_report(256, 256)},
         "replay_path_true": {"n": 256, "reached_rate": 0.96, "reached_wilson": common.wilson_report(246, 256),
                              "no_fall_rate": 1.0, "no_fall_wilson": common.wilson_report(256, 256)}},
    )
    flat_v3 = _write_body_test_json(
        body_dir / "body_test_go2_arx5_joint_body_v3.json", "go2_arx5_joint_body_v3",
        {"standing_normal": {"n": 1024, "reached_rate": 0.85, "reached_wilson": common.wilson_report(870, 1024),
                             "no_fall_rate": 0.98, "no_fall_wilson": common.wilson_report(1003, 1024)}},
    )
    flat_v21 = _write_body_test_json(
        body_dir / "body_test_go2_arx5_locomotion_v2_1.json", "go2_arx5_locomotion_v2_1",
        {"standing_normal": {"n": 1024, "reached_rate": 0.8, "reached_wilson": common.wilson_report(819, 1024),
                             "no_fall_rate": 0.99, "no_fall_wilson": common.wilson_report(1014, 1024),
                             "hand_position_error_m": {"median": 0.06},
                             "hand_orientation_error_deg": {"median": 10.3}}},
    )
    # Give v3 a roll report and S23-style tilt fields to exercise both paths.
    flat_v3_doc = json.loads(flat_v3.read_text())
    scen = flat_v3_doc["bodies"]["go2_arx5_joint_body_v3"]["scenarios"]["standing_normal"]
    scen["tilt_deg"] = {
        "mean_roll": {"mean": -8.1},
        "roll_report": {"signed_mean_roll_deg": -8.1, "mean_size_roll_deg": 8.4, "share_time_above_5_deg": 0.55},
    }
    scen["hand_position_error_m"] = {"median": 0.025}
    scen["hand_orientation_error_deg"] = {"median": 8.0}
    flat_v3.write_text(json.dumps(flat_v3_doc))

    def terrain_payload(body, success_rate, n):
        cells = {}
        for name in [str(c["name"]) for c in terrain_test.load_config()["cells"]]:
            count = int(round(success_rate * n))
            cells[name] = {
                "n": n, "success_rate": success_rate, "success_wilson": common.wilson_report(count, n),
                "no_fall_rate": 0.99, "no_fall_wilson": common.wilson_report(n - 1, n),
                "median_crossing_time_s": 6.6, "crossing_time_n": count,
                "signed_mean_roll_deg": -4.2, "tilt_samples": n * 500,
            }
        return {"body": body, "bodies": {body: {"cells": cells}}}
    terr_v3 = body_dir / "terrain_test_go2_arx5_joint_body_v3.json"
    terr_v21 = body_dir / "terrain_test_go2_arx5_locomotion_v2_1.json"
    terr_v3.write_text(json.dumps(terrain_payload("go2_arx5_joint_body_v3", 0.85, 256)))
    terr_v21.write_text(json.dumps(terrain_payload("go2_arx5_locomotion_v2_1", 0.90, 256)))
    rc = compare_table.main([
        "--dir", str(body_dir),
        "--flat", f"v2={flat_v2}", "--flat", f"v3={flat_v3}", "--flat", f"v2.1={flat_v21}",
        "--terrain", f"v3={terr_v3}", "--terrain", f"v2.1={terr_v21}",
    ])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Flat tests" in out and "Terrain cells" in out
    assert "| scenario / cell | v2 | v3 | v2.1 |" in out
    assert "standing_normal" in out and "stairs_05_up" in out and "n=1024" in out
    assert "demo path, 2.5x speed" in out and "demo path, recorded speed" in out
    assert "replay_path_old" in out and "replay_path_true" in out
    assert "hand pos med" in out and "cm" in out
    assert "hand angle med" in out and "deg" in out
    assert "roll signed mean" in out and "roll mean size" in out
    assert "roll >5 deg share 0.550" in out
    assert "n/a (S23 JSON has no roll_report)" in out
    assert "crossing med 6.60 s" in out and "signed mean roll -4.20 deg" in out
    assert "0.850 [0." in out and "n=256" in out
    assert "diff" in out and "+0.000" not in out
    cfg = terrain_test.load_config()
    entries = compare_table.relative_terrain_entries(
        terrain_payload("go2_arx5_joint_body_v3", 0.85, 256)["bodies"]["go2_arx5_joint_body_v3"]["cells"],
        terrain_payload("go2_arx5_locomotion_v2_1", 0.90, 256)["bodies"]["go2_arx5_locomotion_v2_1"]["cells"],
        cfg["goals"],
    )
    assert entries["stairs_05_up"]["ok"] is True and entries["stairs_05_up"]["value"] == pytest.approx(-0.05)
    assert entries["rough_hard"]["report_only"] is True
    loose = dict(cfg["goals"])
    entries_fail = compare_table.relative_terrain_entries(
        terrain_payload("go2_arx5_joint_body_v3", 0.79, 256)["bodies"]["go2_arx5_joint_body_v3"]["cells"],
        terrain_payload("go2_arx5_locomotion_v2_1", 0.90, 256)["bodies"]["go2_arx5_locomotion_v2_1"]["cells"],
        loose,
    )
    assert entries_fail["stairs_05_up"]["ok"] is False
    goal = compare_table.relative_terrain_goals(terr_v3, terr_v21, cfg["goals"])
    assert goal["goals_met"] is True and goal["missed"] == []

    # Missing data on a gated cell fails; report-only cells never count as missed.
    v3_cells = terrain_payload("v3", 0.85, 256)["bodies"]["v3"]["cells"]
    ref_cells = terrain_payload("v2.1", 0.90, 256)["bodies"]["v2.1"]["cells"]
    missing_v3 = {k: v for k, v in v3_cells.items() if k != "stairs_05_up"}
    missing_ref = {k: v for k, v in ref_cells.items() if k != "box_10"}
    entries = compare_table.relative_terrain_entries(missing_v3, missing_ref, cfg["goals"])
    assert entries["stairs_05_up"]["ok"] is False and entries["stairs_05_up"]["missing"] is True
    assert entries["box_10"]["ok"] is False and entries["box_10"]["missing"] is True
    assert "stairs_05_up" in compare_table.relative_terrain_missed(entries)
    assert "box_10" in compare_table.relative_terrain_missed(entries)
    # Report-only rough_hard below the reference is not missed.
    low_v3 = terrain_payload("v3", 0.70, 256)["bodies"]["v3"]["cells"]
    entries_ro = compare_table.relative_terrain_entries(low_v3, ref_cells, cfg["goals"])
    assert entries_ro["rough_hard"]["report_only"] is True and entries_ro["rough_hard"]["ok"] is False
    assert "rough_hard" not in compare_table.relative_terrain_missed(entries_ro)
    assert "stairs_05_up" in compare_table.relative_terrain_missed(entries_ro)

    # terrain_test._relative_goals reads the reference JSON and leaves report-only out of missed/goals_met.
    ref_file = tmp_path / "terrain_test_v2_1.json"
    ref_file.write_text(json.dumps(terrain_payload("v2.1", 0.90, 256)))
    payload = {"bodies": {"v3": {"cells": low_v3}}}
    rel = terrain_test._relative_goals(payload, tmp_path, cfg, None)
    assert rel["status"] == "compared"
    assert "rough_hard" not in rel["missed"]
    assert "stairs_05_up" in rel["missed"]
    payload_missing = {"bodies": {"v3": {"cells": {k: v for k, v in low_v3.items() if k != "box_20"}}}}
    rel_missing = terrain_test._relative_goals(payload_missing, tmp_path, cfg, None)
    assert "box_20" in rel_missing["missed"]
    assert "rough_hard" not in rel_missing["missed"]


def test_compare_table_main_auto_discovers_two_flat_and_two_terrain_files(tmp_path, capsys):
    def flat_row(reached=0.9, roll=-7.5):
        return {
            "n": 256,
            "reached_rate": reached,
            "reached_wilson": common.wilson_report(int(round(reached * 256)), 256),
            "no_fall_rate": 1.0,
            "no_fall_wilson": common.wilson_report(256, 256),
            "hand_position_error_m": {"median": 0.02},
            "hand_orientation_error_deg": {"median": 5.0},
            "tilt_deg": {"mean_roll": {"mean": roll}, "mean_abs_roll_deg": abs(roll)},
        }

    for body, reached in (
        ("go2_arx5_joint_body_v2", 0.90),
        ("go2_arx5_locomotion_v2_1", 0.80),
    ):
        scenarios = {
            "standing_normal": flat_row(reached),
            "walking_stowed": flat_row(reached - 0.05, -3.0),
        }
        (tmp_path / f"body_test_{body}.json").write_text(
            json.dumps({"body": body, "bodies": {body: {"scenarios": scenarios}}})
        )
    cfg = terrain_test.load_config()
    for body, rate in (
        ("go2_arx5_joint_body_v3", 0.85),
        ("go2_arx5_locomotion_v2_1", 0.90),
    ):
        cells = {}
        for cell in cfg["cells"]:
            name = str(cell["name"])
            count = int(round(rate * 256))
            cells[name] = {
                "n": 256,
                "success_rate": rate,
                "success_wilson": common.wilson_report(count, 256),
                "no_fall_rate": 0.99,
                "no_fall_wilson": common.wilson_report(253, 256),
                "median_crossing_time_s": 6.6,
                "crossing_time_n": count,
                "signed_mean_roll_deg": -2.0,
                "tilt_samples": 128000,
            }
        (tmp_path / f"terrain_test_{body}.json").write_text(
            json.dumps({"body": body, "bodies": {body: {"cells": cells}}})
        )
    rc = compare_table.main(["--dir", str(tmp_path)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "### Flat tests" in out and "### Terrain cells" in out
    assert "| scenario / cell | v2 | v2.1 |" in out
    assert "| scenario / cell | v3 | v2.1 |" in out
    assert "standing_normal" in out and "stairs_05_up" in out
    assert "crossing med 6.60 s" in out and "signed mean roll -2.00 deg" in out
    assert "roll >5 deg share n/a (S23 JSON has no roll_report)" in out
    assert "### Terrain goals: v3 success minus v2.1" in out
    assert "| stairs_05_up | 0.850 n=256 | 0.900 n=256 | -0.050 | True |" in out


def test_video_plan_terrain_priority_one_body_and_base_command_paths():  # noqa: PLR0915
    cfg = terrain_test.load_config()
    timeline = cfg["cells"]
    body_name = "go2_arx5_joint_body_v3"
    # Build minimal terrain JSON with recorded episodes for the three terrain video cells.
    cells = {}
    for cell_name in cfg["video_cells"]:
        records = [
            {"episode_id": 0, "label": "success", "no_fall": True, "reached_finish": True},
            {"episode_id": 1, "label": "fall", "no_fall": False, "reached_finish": False},
        ]
        cells[cell_name] = {"n": 4, "video_episode_ids": [0, 1], "episode_records": records}
    terrain_payload = {"bodies": {body_name: {"cells": cells}}}
    tmp = Path(__file__).parent / "_terrain_video_tmp"
    del tmp
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        terrain_dir = root / "terrain"
        terrain_dir.mkdir()
        (terrain_dir / f"terrain_test_{body_name}.json").write_text(json.dumps(terrain_payload))
        body_dir = root / "body_test"
        body_dir.mkdir()
        (body_dir / f"body_test_{body_name}.json").write_text(json.dumps({"bodies": {body_name: {"scenarios": {
            name: {
                "n": 4, "video_episode_ids": [0, 1],
                "episode_records": [
                    {"episode_id": 0, "label": "reached", "no_fall": True, "reached": True},
                    {"episode_id": 1, "label": "not_reached", "no_fall": True, "reached": False},
                ],
            }
            for name in ("standing_low_holdable", "standing_floor", "walking_look")
        }}}}))
        plan = videos.plan_videos(
            [body_name], body_dir, root / "fall", root / "clips",
            terrain_dir=terrain_dir, side_by_side=False,
        )
        names = [c["name"] for c in plan["clips"]]
        assert all(len(c["bodies"]) == 1 for c in plan["clips"])
        # Priority: low (pass, then one failure), floor, walking_look, stairs up, box 20, then the rest.
        assert names[:10] == [
            f"{body_name}__standing_low_holdable__ep0000__reached",
            f"{body_name}__standing_low_holdable__ep0001__not_reached",
            f"{body_name}__standing_floor__ep0000__reached",
            f"{body_name}__standing_floor__ep0001__not_reached",
            f"{body_name}__walking_look__ep0000__reached",
            f"{body_name}__walking_look__ep0001__not_reached",
            f"{body_name}__stairs_15_up__ep00__success",
            f"{body_name}__stairs_15_up__ep01__fall",
            f"{body_name}__box_20__ep00__success",
            f"{body_name}__box_20__ep01__fall",
        ]
        assert any(c["terrain"] and c["scenario"] == "stairs_15_down" for c in plan["clips"])
        assert plan["side_by_side"] is False and plan["terrain_dir"] == str(terrain_dir)
        grouped = videos.plan_videos(
            [body_name], body_dir, root / "fall", root / "clips",
            terrain_dir=terrain_dir, side_by_side=True,
        )
        assert any(len(c["bodies"]) == 1 for c in grouped["clips"])
        assert all("env_slot" in c and c["env_slot"] == 0 for c in grouped["clips"] if c["terrain"])
    # Variable base command path accepted by the replay broadcast helper.
    const = videos._base_command(np.tile([0.5, 0.0], (5, 1)), 5, 3, "base_lin_vel")
    assert const.shape == (3, 2)
    varying = np.stack([np.arange(5) * 0.1, np.zeros(5)], axis=1)
    path = videos._base_command(varying, 5, 3, "base_lin_vel")
    assert path.shape == (5, 3, 2)
    np.testing.assert_allclose(path[2, 1], varying[2])


def test_videos_clips_selection_fallback():
    body_name = "go2_arx5_joint_body_v3"
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        body_dir = root / "body_test"
        body_dir.mkdir()
        row = {
            "n": 2,
            "video_episode_ids": [0, 1],
            "episode_records": [
                {"episode_id": 0, "label": "reached", "no_fall": True, "reached": True},
                {"episode_id": 1, "label": "not_reached", "no_fall": True, "reached": False},
            ],
        }
        (body_dir / f"body_test_{body_name}.json").write_text(
            json.dumps({"bodies": {body_name: {"scenarios": {"standing_normal": row}}}})
        )
        plan = videos.plan_videos(
            [body_name], body_dir, root / "fall", root / "out",
            scenarios="standing_normal",
            clips_requested="standing_normal:fail,standing_normal:pass",
        )
        names = [c["name"] for c in plan["clips"]]
        assert names == [
            f"{body_name}__standing_normal__ep0001__not_reached",
            f"{body_name}__standing_normal__ep0000__reached",
        ]
        assert plan["clips_requested"] == ["standing_normal:fail", "standing_normal:pass"]
        assert plan["notes"] == []
        # Wanted pass/fail missing: take the other label and say so.
        fallback = videos.plan_videos(
            [body_name], body_dir, root / "fall", root / "out",
            scenarios="standing_normal",
            clips_requested="standing_normal:pass,standing_normal:pass,standing_normal:any",
        )
        # Only one pass clip exists; second pass request falls back to the fail clip.
        assert len(fallback["clips"]) == 2
        assert fallback["clips"][0]["expected_label"] if "expected_label" in fallback["clips"][0] else True
        assert fallback["clips"][1]["label_fallback"] is True
        assert any("wanted pass label does not exist; taking fail label" in n for n in fallback["notes"])
        with pytest.raises(ValueError, match="must be pass, fail or any"):
            videos.plan_videos([body_name], body_dir, root / "fall", root / "out",
                               scenarios="standing_normal", clips_requested="standing_normal:maybe")


def test_videos_time_limit_writes_each_clip_and_resume_does_not_redo(tmp_path, monkeypatch):
    body_name = "go2_arx5_joint_body_v3"
    body_dir = tmp_path / "body_test"
    body_dir.mkdir()
    row = {
        "n": 2,
        "video_episode_ids": [0, 1],
        "episode_records": [
            {"episode_id": 0, "label": "reached", "no_fall": True, "reached": True},
            {"episode_id": 1, "label": "not_reached", "no_fall": True, "reached": False},
        ],
    }
    (body_dir / f"body_test_{body_name}.json").write_text(
        json.dumps({"bodies": {body_name: {"scenarios": {"standing_normal": row}}}})
    )
    out_dir = tmp_path / "videos"
    out_json = out_dir / "body_videos.json"

    class _App:
        def close(self):
            return None

    class _Env:
        device = "cpu"
        num_envs = 2

        def close(self):
            return None

    _orig_build = videos.build_parser
    monkeypatch.setattr(videos, "build_parser", lambda add_launcher=False: _orig_build(add_launcher=False))
    monkeypatch.setattr(videos.common, "launch_app", lambda *a, **k: _App())
    monkeypatch.setattr(videos.common, "setup_whole_body_play", lambda *a, **k: (_Env(), _Env()))
    monkeypatch.setattr(videos.common, "load_body_backend", lambda *a, **k: DummyBody())
    monkeypatch.setattr(videos, "_make_markers", lambda cfg: {})
    recorded_calls: list[str] = []
    observed_between: list[dict] = []
    slow_first = {"value": True}

    def fake_record(env, bodies_loaded, clip, cfg, markers, **kwargs):
        # On the second call of the resumed run the JSON from the previous clip is already on disk.
        if recorded_calls and out_json.is_file():
            observed_between.append(json.loads(out_json.read_text()))
        recorded_calls.append(clip["name"])
        if slow_first["value"] and len(recorded_calls) == 1:
            import time as _time

            _time.sleep(2.2)
        clip["status"] = "RECORDED"
        clip["frames"] = 1
        clip["replay_differs"] = False
        clip["replay_differences"] = []
        path = Path(clip["out"])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"fake mp4")

    monkeypatch.setattr(videos, "_record_clip", fake_record)
    base_argv = [
        "--body", body_name,
        "--body-json", str(body_dir),
        "--fall-json", str(body_dir),
        "--out-dir", str(out_dir),
        "--scenarios", "standing_normal",
        "--clips", "standing_normal:pass,standing_normal:fail",
        "--replay-arm", str(tmp_path / "replay_arm.npz"),
        "--stride", "1",
        "--resume",
    ]
    # Run 1: time limit 181 s (first guess 180 s), first clip sleeps 2.2 s -> second is SKIPPED (time).
    assert videos.main(base_argv + ["--time-limit-s", "181"]) == 0
    assert len(recorded_calls) == 1
    doc1 = json.loads(out_json.read_text())
    statuses = {c["name"]: c["status"] for c in doc1["clips"]}
    assert recorded_calls[0] in statuses and statuses[recorded_calls[0]] == "RECORDED"
    skipped = [name for name, status in statuses.items() if status == "SKIPPED (time)"]
    assert len(skipped) == 1 and doc1["skipped_clips"] == skipped
    assert doc1["time_limit_s"] == 181.0 and doc1["time_limit_hit"] is True

    # Retry with --resume: recorded clip is not redone; the skipped clip is recorded now.
    slow_first["value"] = False
    recorded_calls.clear()
    observed_between.clear()
    assert videos.main(base_argv + ["--time-limit-s", "10000"]) == 0
    assert recorded_calls == skipped
    doc2 = json.loads(out_json.read_text())
    assert all(c["status"] == "RECORDED" for c in doc2["clips"])
    assert doc2["skipped_clips"] == [] and doc2["videos_ok"] is True
    assert doc2["time_limit_hit"] is False

    # A later retry with --resume does no clip work at all.
    recorded_calls.clear()
    assert videos.main(base_argv + ["--time-limit-s", "10000"]) == 0
    assert recorded_calls == []
    doc3 = json.loads(out_json.read_text())
    assert all(c["status"] == "RECORDED" for c in doc3["clips"])


def test_videos_json_written_after_every_clip(tmp_path, monkeypatch):
    body_name = "go2_arx5_joint_body_v3"
    body_dir = tmp_path / "body_test"
    body_dir.mkdir()
    row = {
        "n": 2,
        "video_episode_ids": [0, 1],
        "episode_records": [
            {"episode_id": 0, "label": "reached", "no_fall": True, "reached": True},
            {"episode_id": 1, "label": "not_reached", "no_fall": True, "reached": False},
        ],
    }
    (body_dir / f"body_test_{body_name}.json").write_text(
        json.dumps({"bodies": {body_name: {"scenarios": {"standing_normal": row}}}})
    )
    out_dir = tmp_path / "videos"
    out_json = out_dir / "body_videos.json"

    class _Thing:
        device = "cpu"
        num_envs = 2

        def close(self):
            return None

    _orig_build = videos.build_parser
    monkeypatch.setattr(videos, "build_parser", lambda add_launcher=False: _orig_build(add_launcher=False))
    monkeypatch.setattr(videos.common, "launch_app", lambda *a, **k: _Thing())
    monkeypatch.setattr(videos.common, "setup_whole_body_play", lambda *a, **k: (_Thing(), _Thing()))
    monkeypatch.setattr(videos.common, "load_body_backend", lambda *a, **k: DummyBody())
    monkeypatch.setattr(videos, "_make_markers", lambda cfg: {})
    calls: list[str] = []
    seen_mid: list[list[str]] = []

    def fake_record(env, bodies_loaded, clip, cfg, markers, **kwargs):
        if out_json.is_file():
            mid = json.loads(out_json.read_text())
            seen_mid.append([c["status"] for c in mid["clips"]])
        calls.append(clip["name"])
        clip["status"] = "RECORDED"
        clip["frames"] = 1
        clip["replay_differs"] = False
        clip["replay_differences"] = []
        path = Path(clip["out"])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"fake")

    monkeypatch.setattr(videos, "_record_clip", fake_record)
    rc = videos.main([
        "--body", body_name, "--body-json", str(body_dir), "--fall-json", str(body_dir),
        "--out-dir", str(out_dir), "--scenarios", "standing_normal",
        "--clips", "standing_normal:pass,standing_normal:fail",
        "--replay-arm", str(tmp_path / "replay_arm.npz"), "--stride", "1",
    ])
    assert rc == 0 and len(calls) == 2
    # Before the second clip the file already holds the first clip as RECORDED and the other as NOT RUN.
    assert seen_mid == [["RECORDED", "NOT RUN"]]
    final = json.loads(out_json.read_text())
    assert all(c["status"] == "RECORDED" for c in final["clips"])


# ---- v4 evaluation: speed columns, goals, time option, arm_mode and policy path ----
def test_terrain_forward_speed_on_steps_median_all_share_and_goal():
    cfg = _terrain_config()
    cell = terrain_test.resolve_cells(cfg, cells="box_10", n_override=10)[0]
    origin = np.array([2.0, -3.0])
    dt = float(cfg["step_dt_s"])
    steps = int(cell["steps"])
    n = 10
    t = np.arange(steps, dtype=np.float64) * dt
    base = np.zeros((steps, n, 2))
    # 6 robots stand still before the first step; 4 cross at 0.5 m/s forward.
    base[:, :6, 0] = origin[0] + cell["start_x_m"]
    base[:, :6, 1] = origin[1] + cell["start_y_m"]
    base[:, 6:, 0] = origin[0] + cell["start_x_m"] + 0.5 * t[:, None]
    base[:, 6:, 1] = origin[1] + cell["start_y_m"]
    row, out = terrain_test.evaluate_cell(cell, _fake_metrics(base), np.full(n, -1), origin, cfg)
    assert out["success"].tolist() == [False] * 6 + [True] * 4
    info = row["speed_on_steps"]
    assert info["n_reached_steps"] == 4 and info["n_total"] == 10
    assert info["share_reached_steps"] == pytest.approx(0.4)
    assert info["median_mps"] == pytest.approx(0.5, abs=1e-3)
    assert info["p10_mps"] == pytest.approx(0.5, abs=1e-3)
    assert info["median_all_mps"] == 0.0
    assert info["n"] == 4
    assert row["speed_whole_course"]["median_mps"] == pytest.approx(0.0, abs=1e-3)
    # The goal check now uses median_all_mps: these 10 robots miss the 0.40 m/s speed goal.
    goals = cfg["goals"]
    speed_names = set(goals["goal_speed_cells"])
    cells = {
        name: {
            "success_rate": 0.95,
            "speed_on_steps": (
                info if name == "stairs_10_down" else {"median_mps": 0.5, "median_all_mps": 0.5,
                                                      "p10_mps": 0.5, "n": 256}
            ),
        }
        for name in goals["goal_cells"]
    }
    result = terrain_test._goal_check({"bodies": {"v4": {"cells": cells}}}, cfg)
    assert result["status"] == "measured"
    assert any("stairs_10_down" in m and "median_all_mps" in m for m in result["missed"])
    # Sideways oscillation on the steps must not count as forward speed.
    osc = terrain_test.resolve_cells(cfg, cells="box_10", n_override=2)[0]
    osc = {**osc, "steps": 120}
    obase = np.zeros((120, 2, 2))
    obase[:, :, 0] = origin[0] + 0.0  # exactly on the box top (progress 1.75 m)
    obase[:, :, 1] = origin[1] + 0.35 * np.sin(2.0 * np.pi * 2.0 * t[:120, None])
    orow, _ = terrain_test.evaluate_cell(osc, _fake_metrics(obase), np.full(2, -1), origin, cfg)
    assert orow["speed_on_steps"]["share_reached_steps"] == pytest.approx(1.0)
    assert abs(orow["speed_on_steps"]["median_mps"]) < 1e-6
    assert abs(orow["speed_on_steps"]["median_all_mps"]) < 1e-6
    assert abs(orow["speed_whole_course"]["median_mps"]) < 1e-6
    # Rough tiles have no steps entry; the whole course still reports forward speed.
    rough = terrain_test.resolve_cells(cfg, cells="rough_easy", n_override=2)[0]
    rough = {**rough, "steps": 120}
    rbase = np.zeros((120, 2, 2))
    rbase[:, :, 0] = origin[0] + rough["start_x_m"] + 0.5 * t[:120, None]
    rbase[:, :, 1] = origin[1]
    rrow, _ = terrain_test.evaluate_cell(rough, _fake_metrics(rbase), np.full(2, -1), origin, cfg)
    assert rrow["speed_on_steps"] is None
    assert rrow["speed_whole_course"]["median_mps"] == pytest.approx(0.5, abs=1e-3)
    assert rrow["speed_whole_course"]["n"] == 2


def test_terrain_absolute_goal_check_for_v4():
    cfg = _terrain_config()
    goals = cfg["goals"]
    names = goals["goal_cells"]
    speed_names = set(goals["goal_speed_cells"])
    cells = {}
    for name in names:
        cells[name] = {
            "success_rate": 0.95,
            "speed_on_steps": (
                {"median_mps": 0.45, "median_all_mps": 0.45, "p10_mps": 0.42, "n": 256,
                 "share_reached_steps": 0.9} if name in speed_names else None
            ),
        }
    payload = {"bodies": {"v4": {"cells": cells}}}
    res = terrain_test._goal_check(payload, cfg)
    assert res["status"] == "measured" and res["missed"] == []
    assert all(entry["passed"] for entry in res["entries"].values())

    # Success below 90% fails, and step speed below 0.40 fails only on the step goal cells.
    cells["box_20"]["success_rate"] = 0.89
    cells["stairs_10_up"]["speed_on_steps"]["median_all_mps"] = 0.39
    res = terrain_test._goal_check(payload, cfg)
    assert res["status"] == "measured"
    assert any("box_20" in m and "success_rate" in m for m in res["missed"])
    assert any("stairs_10_up" in m and "speed_on_steps_median_all_mps" in m for m in res["missed"])
    assert not any("box_20" in m and "speed" in m for m in res["missed"])

    cells["box_20"]["success_rate"] = 0.95
    cells["stairs_10_up"]["speed_on_steps"] = None
    assert terrain_test._goal_check(payload, cfg)["status"] == "not_measured"
    # An old/partial speed dict without median_all_mps is not measured under the v4 goal.
    cells["stairs_10_up"]["speed_on_steps"] = {"median_mps": 0.45, "p10_mps": 0.42, "n": 256}
    assert terrain_test._goal_check(payload, cfg)["status"] == "not_measured"
    assert terrain_test._goal_check({"bodies": {"v4": {"cells": {}}}}, cfg)["status"] == "missing_cells"


def test_terrain_time_multiplier_option_and_plan_fields():
    cfg = _terrain_config()
    base_steps = terrain_test.resolve_cells(cfg, cells="stairs_10_up", n_override=4)[0]["steps"]
    args = SimpleNamespace(
        body=["go2_arx5_joint_body_v4"], checkpoint=None, random_init=False, seed=42,
        dry_run=True, cells="stairs_10_up", n_override=4, time_multiplier=2.5,
        policy_path="teacher",
    )
    plan = terrain_test.build_plan(args)
    assert plan["config"]["time_factor"] == pytest.approx(4.0)
    assert plan["cells"][0]["steps"] > base_steps
    assert plan["bodies"]["go2_arx5_joint_body_v4"]["arm_mode"] == "lock"
    assert plan["bodies"]["go2_arx5_joint_body_v4"]["policy_path"] == "teacher"
    absolute = SimpleNamespace(
        body=["go2_arx5_joint_body_v4"], checkpoint=None, random_init=False, seed=42,
        dry_run=True, cells="stairs_10_up", n_override=4, time_multiplier=2.5, time_factor=2.0,
    )
    assert terrain_test.build_plan(absolute)["config"]["time_factor"] == pytest.approx(2.0)
    assert terrain_test.build_parser().parse_args(["--body", "go2_arx5_joint_body_v4"]).policy_path == "student"
    assert terrain_test.build_parser().parse_args(["--body", "x", "--time-multiplier", "2.5"]).time_multiplier == 2.5


def test_scene_configurer_passes_the_arm_mode_of_the_body(monkeypatch):
    seen = []
    monkeypatch.setattr(terrain_test, "_load_scene_module",
                        lambda env_cfg, arm_mode="reach", body_task_config=None: seen.append((arm_mode, body_task_config)))
    v3, v4 = (common.load_card(f"go2_arx5_joint_body_{v}") for v in ("v3", "v4"))
    terrain_test.scene_configurer([v4])(None)
    terrain_test.scene_configurer([v3])(None)
    assert seen == [("lock", "joint_body_v4"), ("reach", "joint_body_v3")]
    with pytest.raises(ValueError, match="different arm modes"):
        terrain_test.scene_configurer([v3, v4])


def test_card_arm_mode_and_policy_path_are_declared_not_inferred_from_name():
    v4 = _card("go2_arx5_joint_body_v4")
    v3 = _card("go2_arx5_joint_body_v3")
    v21 = _card("go2_arx5_locomotion_v2_1")
    assert terrain_test.body_arm_mode(v4) == "lock"
    assert terrain_test.body_arm_mode(v3) == "reach"
    assert terrain_test.body_arm_mode(v21) == "reach"
    assert terrain_test.body_arm_mode({"task_config": "joint_body_v4"}) == "lock"
    assert v4["arm_mode"] == "lock" and "arm_mode" not in v3
    bad = dict(v4)
    bad["arm_mode"] = "teleport"
    with pytest.raises(ValueError, match="arm_mode"):
        common.validate_card(bad)

    args = SimpleNamespace(
        body=["go2_arx5_joint_body_v4"], checkpoint=None, random_init=False, seed=42,
    )
    cfg = _terrain_config()
    cells = terrain_test.resolve_cells(cfg, cells="box_20", n_override=2)
    card = _card("go2_arx5_joint_body_v4")
    h_student = terrain_test._config_hash(SimpleNamespace(**{**vars(args), "policy_path": "student"}), "b", card, cfg, cells)
    h_teacher = terrain_test._config_hash(SimpleNamespace(**{**vars(args), "policy_path": "teacher"}), "b", card, cfg, cells)
    assert h_student != h_teacher


def test_policy_path_teacher_skips_estimator_and_student_keeps_it():
    name = "go2_arx5_joint_body_v1"
    card = _card(name)
    raw = FakeEnv(4, card)
    env = Wrapper(raw)
    student = common.load_body_backend(name, checkpoint=None, device="cpu", random_init=True, policy_path="student")
    teacher = common.load_body_backend(name, checkpoint=None, device="cpu", random_init=True, policy_path="teacher")
    student.reset([0, 1, 2, 3])
    teacher.reset([0, 1, 2, 3])
    ts = student.act(env.get_observations(), raw.command_tensor())
    tt = teacher.act(env.get_observations(), raw.command_tensor())
    assert ts.shape == tt.shape == (4, 18)
    assert torch.isfinite(ts).all() and torch.isfinite(tt).all()
    assert student._estimator is not None and teacher._estimator is None
    assert student._hidden is not None and teacher._hidden is None
    assert student._policy_path == "student" and teacher._policy_path == "teacher"
    # A second call works; teacher does not build estimator state.
    tt2 = teacher.act(env.get_observations(), raw.command_tensor())
    assert torch.isfinite(tt2).all() and teacher._hidden is None
    with pytest.raises(ValueError, match="policy_path"):
        common.load_body_backend(name, checkpoint=None, device="cpu", random_init=True, policy_path="other")


def test_run_eval_loop_captures_speed_metric():
    card = _card("go2_arx5_joint_body_v1")
    raw = FakeEnv(2, card)
    env = Wrapper(raw)
    p, q = common.stowed_hand_pose(np.zeros(6))
    command = {
        "hand_pos": np.tile(np.asarray(p, dtype=np.float32), (2, 1)),
        "hand_quat": np.tile(np.asarray(q, dtype=np.float32), (2, 1)),
        "base_lin_vel": np.zeros((2, 2), dtype=np.float32),
        "base_yaw_rate": np.zeros((2, 1), dtype=np.float32),
        "static_smooth": False,
        "initial_arm_stowed": False,
        "payload_kg": 0.0,
    }
    run = common.run_eval_loop(
        env, DummyBody(), body_name="probe", node_kind="probe", node_id="probe",
        steps=2, n_score=2, dt=0.02, gains_spec=card["trained_leg_gains"], command=command,
        write_logs=False, capture_metrics=True,
    )
    assert "speed" in run["metrics"]
    assert run["metrics"]["speed"].shape == (2, 2)


def test_terrain_main_derives_v4_lock_and_policy_path_from_card_not_name(tmp_path, monkeypatch):
    v4 = _card("go2_arx5_joint_body_v4")
    renamed = dict(v4)
    renamed["name"] = "renamed_body_with_lock"
    seen = {"load_scene": [], "backend": [], "batch_cfg": [], "launch": 0}

    monkeypatch.setattr(terrain_test.common, "load_card", lambda name, cards_dir=None: dict(renamed | {"_path": v4["_path"]}))
    monkeypatch.setattr(terrain_test.common, "load_body_backend", lambda name, **kwargs: seen["backend"].append((name, kwargs)) or DummyBody())
    monkeypatch.setattr(terrain_test.common, "seed_env", lambda env, seed: None)

    class _Cfg:
        pass

    class _Env:
        device = "cpu"
        unwrapped = SimpleNamespace()

        def close(self):
            seen["closed"] = True

    class _App:
        def close(self):
            seen["app_closed"] = True

    def fake_load_scene(env_cfg, arm_mode="reach", body_task_config=None):
        seen["load_scene"].append({"arm_mode": arm_mode, "body_task_config": body_task_config})
        env_cfg.arm_mode = arm_mode
        env_cfg.config_name = body_task_config
        env_cfg.body_config = None
        env_cfg.scene = SimpleNamespace(terrain=SimpleNamespace(terrain_generator=None))

    def fake_setup(args, num_envs, capture=False, configure_cfg=None):
        cfg = _Cfg()
        configure_cfg(cfg)
        env = _Env()
        env.cfg = cfg
        return env, SimpleNamespace()

    def fake_run_batch(env, body, card, group, cfg, **kwargs):
        seen["batch_cfg"].append({"time_factor": cfg["time_factor"], "arm_mode": env.cfg.arm_mode, "config_name": env.cfg.config_name})
        rows = {}
        for c in group:
            rows[c["name"]] = {
                "name": c["name"], "success_rate": 0.95, "no_fall_rate": 1.0,
                "reached_finish_rate": 1.0, "timed_out_rate": 0.0,
                "speed_on_steps": {"median_mps": 0.5, "median_all_mps": 0.5, "p10_mps": 0.45, "n": 2,
                                   "share_reached_steps": 1.0},
                "speed_whole_course": {"median_mps": 0.5, "p10_mps": 0.45, "n": 2},
            }
        return {"cells": rows, "timeout_resets": 0, "batch": [c["name"] for c in group], "wall_clock_s": 0.0}

    import common.cerberus_compat.launcher as launcher_mod

    monkeypatch.setattr(launcher_mod, "add_launcher_args", lambda parser: None)
    monkeypatch.setattr(terrain_test, "_load_scene_module", fake_load_scene)
    monkeypatch.setattr(terrain_test.common, "setup_whole_body_play", fake_setup)
    monkeypatch.setattr(terrain_test.common, "launch_app", lambda *a, **k: seen.__setitem__("launch", seen["launch"] + 1) or _App())
    monkeypatch.setattr(terrain_test, "_run_batch", fake_run_batch)

    out_dir = tmp_path / "out"
    rc = terrain_test.main([
        "--body", "renamed_body_with_lock", "--cells", "box_20", "--n-override", "2",
        "--out-dir", str(out_dir), "--policy-path", "teacher", "--time-multiplier", "2.5",
    ])
    assert rc == 0
    assert seen["launch"] == 1 and seen.get("closed") and seen.get("app_closed")
    assert seen["load_scene"] == [{"arm_mode": "lock", "body_task_config": "joint_body_v4"}]
    assert seen["backend"][0][1]["policy_path"] == "teacher"
    assert seen["batch_cfg"] == [{"time_factor": pytest.approx(4.0), "arm_mode": "lock", "config_name": "joint_body_v4"}]
    payload = json.loads((out_dir / "terrain_test_renamed_body_with_lock.json").read_text())
    body = payload["bodies"]["renamed_body_with_lock"]
    assert body["arm_mode"] == "lock" and body["policy_path"] == "teacher"
    assert "speed_on_steps" in body["cells"]["box_20"]


def test_v21_card_declares_default_whole_body_env_config_in_fake_env():
    card = common.load_card("go2_arx5_locomotion_v2_1")
    assert card["task_config"] == "arm_aware_v2"
    assert card["env_config"] == "joint_body_v1"
    assert common.card_env_config_name(card) == "joint_body_v1"
    env_cfg = SimpleNamespace(
        config_name="wrong",
        body_config=object(),
        hand_goal_seen=False,
        hand_rewards=False,
        arm_driver="random",
        terrain_sensor="none",
        network="shared_mlp",
        warm_start=False,
        reward_table="paper",
    )
    common.apply_card_config(env_cfg, card)
    assert env_cfg.config_name == "joint_body_v1"
    assert env_cfg.body_config is None
    assert env_cfg.hand_goal_seen is True and env_cfg.arm_driver == "policy"
    raw = FakeEnv(2, card)
    wrapper = Wrapper(raw)
    body = _body("go2_arx5_locomotion_v2_1")
    body.reset([0, 1])
    targets = body.act(raw.get_observations(), raw.command_tensor())
    assert targets.shape == (2, 18) and bool(torch.isfinite(targets).all())
