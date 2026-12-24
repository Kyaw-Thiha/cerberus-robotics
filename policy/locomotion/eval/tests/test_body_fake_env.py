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

    def __init__(self, num_envs: int, card: dict, *, fall_envs=(), fall_from_step=-1, drop_from_tick=None):
        self.num_envs = int(num_envs)
        self.device = "cpu"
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
            env_origins=torch.zeros(n, 3), terrain_levels=torch.zeros(n, dtype=torch.long)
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
        self.ticks += 1
        self._sync_joint_data()
        return self.get_observations(), torch.zeros(n), torch.zeros(n, dtype=torch.bool), {"reward_heads": torch.zeros(n, 2)}

    def fall_mask(self):
        out = torch.zeros(self.num_envs, dtype=torch.bool)
        if self.ticks > self.fall_from_step:
            for i in self.fall_envs:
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
        "standing_normal__ep0000__reached",
        "standing_normal__ep0001__not_reached",
        "standing_normal__ep0002__fell",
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
