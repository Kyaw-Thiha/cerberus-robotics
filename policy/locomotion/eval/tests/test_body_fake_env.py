"""Torch-CPU fake-env tests: both bodies through the same test code with random weights."""

from __future__ import annotations

import importlib.util
import json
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
            data=SimpleNamespace(applied_torque=torch.zeros(n, 20), joint_pos=torch.zeros(n, 20))
        )
        self._leg_joint_ids = list(range(12))
        self._arm_joint_ids = list(range(12, 18))
        self._contact_sensor = SimpleNamespace(data=SimpleNamespace(net_forces_w=torch.zeros(n, 20, 3)))
        self._feet_ids_cs = [0, 1, 2, 3]
        self.payload = torch.zeros(n)
        self._stiff_centre, self._damp_centre, self._gain_range = 25.0, 0.5, 0.1
        self._stiffness = torch.zeros(n, 12)
        self._damping = torch.zeros(n, 12)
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
            self._stiffness = stiff.clone()
            self._damping = damp.clone()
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
        self.payload[:] = float(mass_kg)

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
        return self.get_observations()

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
        return self.get_observations(), torch.zeros(n), torch.zeros(n, dtype=torch.bool), {"reward_heads": torch.zeros(n, 2)}

    def fall_mask(self):
        out = torch.zeros(self.num_envs, dtype=torch.bool)
        if self.ticks > self.fall_from_step:
            for i in self.fall_envs:
                out[i] = True
        return out

    def body_state(self):
        n = self.num_envs
        pos, quat, _rot = self._fk()
        root_z = torch.full((n,), 0.38)
        if self.drop_from_tick is not None and self.ticks >= int(self.drop_from_tick):
            root_z = root_z - 0.30
        root_pos = torch.zeros(n, 3)
        root_pos[:, 2] = root_z
        root_quat = torch.tensor([0.0, 0.0, 0.0, 1.0]).reshape(1, 4).expand(n, 4).clone()
        lin_b = torch.cat([self.base_lin_vel * 0.9, torch.zeros(n, 1)], dim=-1)
        zeros3 = torch.zeros(n, 3)
        zeros4 = torch.zeros(n, 4)
        return {
            "root_pos_w": root_pos,
            "root_quat_w": root_quat,
            "root_lin_vel_b": lin_b,
            "root_ang_vel_b": zeros3,
            "joint_pos": torch.cat([self.leg_q, self.arm_q, torch.zeros(n, 2)], dim=-1),
            "leg_joint_pos": self.leg_q,
            "arm_joint_pos": self.arm_q,
            "leg_joint_vel": torch.zeros(n, 12),
            "arm_joint_vel": torch.zeros(n, 6),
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
        assert 0.0 <= row["hand_within_3cm_share"] <= row["hand_within_5cm_share"] + 1e-9 <= 1.0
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
    body_test.run_scenario(env, body, card, scenario, cfg, _synthetic_replay(), body_name="go2_arx5_joint_body_v1", write_logs=False)
    final = common.sample_hand_targets("low", 4, 202)["hand_pos"]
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


def test_incremental_resume_and_top_level_gate_booleans(tmp_path):
    cfg = common.load_eval_config("body_test.yaml")
    card = _card("go2_arx5_joint_body_v1")
    card_v21 = _card("go2_arx5_locomotion_v2_1")
    names = [s["name"] for s in body_test.resolve_scenarios(cfg)]
    args = SimpleNamespace(body=["go2_arx5_joint_body_v1"], checkpoint=None, random_init=False, seed=42)
    partial = body_test._compose_body_payload(
        args, "go2_arx5_joint_body_v1", card, cfg,
        {names[0]: {"no_fall_rate": 1.0, "n": 1024, "no_fall": 1024, "no_fall_wilson": common.wilson_report(1024, 1024), "log": None}},
        names, config_hash="abc123abc123", wall_clock_s=2.0,
    )
    assert partial["status"] == "PARTIAL" and partial["gates_ok"] is False
    assert partial["simulator_status"] == "RAN IN SIMULATOR" and isinstance(partial["gates"], dict)
    out = common.write_json(tmp_path / "body_test_go2_arx5_joint_body_v1.json", partial)
    assert common.load_resume(out, "abc123abc123")["status"] == "PARTIAL"
    assert common.load_resume(out, "different123") is None
    gate_cfg = cfg["gates"]
    min_rate = gate_cfg["min_no_fall"]

    def rows(no_fall, n=256):
        base = {"no_fall": no_fall, "n": n, "no_fall_rate": no_fall / n, "no_fall_wilson": common.wilson_report(no_fall, n), "log": None}
        return {name: dict(base) for name in gate_cfg["no_fall_scenarios"]}

    gates = body_test.evaluate_gates(cfg, {
        "go2_arx5_joint_body_v1": {"scenarios": rows(250)},
        "go2_arx5_locomotion_v2_1": {"scenarios": rows(196)},
    })
    assert gates["go2_arx5_joint_body_v1"]["gates_ok"] is True
    assert gates["go2_arx5_locomotion_v2_1"]["gates_ok"] is False
    assert min_rate == 0.95
    assert card_v21["reference_no_fall"] == 0.766


def test_videos_plan_picks_from_json_and_logs(tmp_path):
    body_dir = tmp_path / "body_test"
    fall_dir = tmp_path / "body_fall"
    body_dir.mkdir()
    fall_dir.mkdir()
    name = "go2_arx5_joint_body_v1"

    def make_log(path: Path, fell_ids: list[int]) -> str:
        ids = np.arange(4, dtype=np.int64)
        fell = np.array([1 if i in fell_ids else 0 for i in ids], dtype=np.int8)
        fall_step = np.array([1 if i in fell_ids else -1 for i in ids], dtype=np.int64)
        np.savez(path, episode_ids=ids, fell=fell, fall_step_index=fall_step,
                 fall_reason_code=np.where(fell > 0, 3, 0).astype(np.int64))
        return str(path)

    scenarios = {s: {"no_fall_rate": 0.75, "n": 4, "log": {"path": make_log(tmp_path / f"body_{s}.npz", [3])}}
                 for s in ("low", "replay_path_old", "walking_stowed")}
    (body_dir / f"body_test_{name}.json").write_text(json.dumps({"bodies": {name: {"scenarios": scenarios}}}))
    cells = {cid: {"no_fall_rate": rate, "n": 4, "log": {"path": make_log(tmp_path / f"cell_{cid}.npz", falls)}}
             for cid, rate, falls in (("7", 0.75, [2]), ("9", 0.50, [1, 2]))}
    (fall_dir / f"body_fall_test_{name}.json").write_text(json.dumps({"cells": cells}))
    plan = videos.plan_videos([name], body_dir, fall_dir, tmp_path / "clips", stride=2, fps=25)
    names = [c["name"] for c in plan["clips"]]
    assert f"{name}__low_reach__success_0" in names and f"{name}__low_reach__failure_0" in names
    assert f"{name}__replay_path__success_1" in names and f"{name}__walking__failure_0" in names
    assert f"{name}__best_fall_cell_7__success_0" in names and f"{name}__worst_fall_cell_9__failure_1" in names
    assert any("only 1 failure" in note for note in plan["notes"])
    low_fail = next(c for c in plan["clips"] if c["name"] == f"{name}__low_reach__failure_0")
    assert low_fail["episode_id"] == 3 and low_fail["fall_step"] == 1 and low_fail["status"] == "NOT RUN"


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
    # The old rule, still used by the fall test, would have failed the lowered robots.
    assert row["no_fall_old_rule_rate"] < 1.0
