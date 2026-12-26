"""Rework tests: v1/v2/v3 rewards unchanged; body-command terms are flat-only, hard keeps JEPLO terms."""

from __future__ import annotations

import hashlib
import importlib.util
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

_REPO = Path(__file__).resolve().parents[5]
_WB = _REPO / "policy/locomotion/tasks/whole_body_v1"


def _load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, _WB / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


config = _load("_wb_cfg_rework_gating", "config.py")
rw = _load("_wb_rewards_rework_gating", "rewards.py")

# Hashes of compute_reward_rates for random inputs captured BEFORE the body_commands gating edit.
GOLDEN_HASHES = {
    "joint_body_v1:jeplo_plus_hand": "5ea4d6841eb709e6315e0a74cd42274fcd07c551190b5d2736b8234c22084402",
    "joint_body_v1:paper": "a9a24123a6ef7b8705c498e20960481bf11a7191419c0bad58b81859ff54b33e",
    "joint_body_v2:jeplo_plus_hand": "73f762db0a1295019b9e172db5f5ddb405b77bacc1984be4f5aa08e16605fa52",
    "joint_body_v2:paper": "a9a24123a6ef7b8705c498e20960481bf11a7191419c0bad58b81859ff54b33e",
    "joint_body_v3:jeplo_plus_hand": "1d4784298555a31065ed17acc5c24a5e914ce851181a36eccead60589a4a09cb",
    "joint_body_v3:paper": "a9a24123a6ef7b8705c498e20960481bf11a7191419c0bad58b81859ff54b33e",
}
_JEPLO_KEYS = [
    "joint_pos_penalty_l1", "hip_pos_penalty_l1", "track_lin_vel_xy_exp", "track_ang_vel_z_exp",
    "lin_vel_z_l2", "ang_vel_xy_l2", "joint_acc_l2", "joint_power", "joint_torques_l2",
    "base_height_l2", "action_rate_l2", "action_smoothness_l2", "undesired_contacts",
    "joint_pos_limits", "feet_regulation",
]


def _random_inputs(seed: int = 0, n: int = 11) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)

    def u(*shape, lo=0.0, hi=1.0):
        return torch.rand(shape, generator=g) * (hi - lo) + lo

    return {
        "standing": torch.tensor([i % 2 == 0 for i in range(n)]),
        "base_height": u(n, lo=0.15, hi=0.52),
        "base_tilt_rad": u(n, lo=0.0, hi=0.6),
        "hand_pos_err": u(n, lo=0.0, hi=0.5),
        "hand_rot_err": u(n, lo=0.0, hi=1.0),
        "feet_contact": u(n, 4) > 0.3,
        "foot_xy_speed": u(n, 4, hi=0.5),
        "foot_contact_force": u(n, 4, lo=0, hi=20),
        "arm_actions": u(n, 6, lo=-1, hi=1),
        "arm_prev_actions": u(n, 6, lo=-1, hi=1),
        "arm_torque": u(n, 6, lo=-2, hi=2),
        "arm_acc": u(n, 6, lo=-2, hi=2),
        "arm_joint_pos": u(n, 6, lo=-1.4, hi=2.8),
        "arm_soft_lower": torch.full((n, 6), -1.5),
        "arm_soft_upper": torch.full((n, 6), 2.9),
        "arm_contact_forces": u(n, 3, lo=0, hi=2),
        "arm_in_trunk": u(n) > 0.8,
        "command_xy": u(n, 2, lo=-0.5, hi=0.5),
        "base_lin_vel_xy": u(n, 2, lo=-0.5, hi=0.5),
        "command_yaw_rate": u(n, lo=-0.5, hi=0.5),
        "base_yaw_rate": u(n, lo=-0.5, hi=0.5),
        "last_air_time": u(n, 4, lo=0, hi=1),
        "first_contact": u(n, 4) > 0.5,
        "gait_phase": u(n),
        "foot_height": u(n, 4, lo=0, hi=0.12),
        "base_roll": u(n, lo=-0.4, hi=0.4),
        "base_pitch": u(n, lo=-0.4, hi=0.4),
        "base_roll_rate": u(n, lo=-0.1, hi=0.1),
        "base_pitch_rate": u(n, lo=-0.1, hi=0.1),
        "base_lin_vel_z": u(n, lo=-0.2, hi=0.2),
        "leg_joint_pos": u(n, 12, lo=-1, hi=1),
        "leg_default_pos": u(n, 12, lo=-0.2, hi=0.2),
        "leg_soft_lower": torch.full((n, 12), -1.2),
        "leg_soft_upper": torch.full((n, 12), 1.2),
        "leg_actions": u(n, 12, lo=-1, hi=1),
        "leg_prev_actions": u(n, 12, lo=-1, hi=1),
        "leg_torque": u(n, 12, lo=-2, hi=2),
        "leg_acc": u(n, 12, lo=-2, hi=2),
        "rear_hip_torque": u(n, 2, lo=-2, hi=2),
        "undesired_contact_forces": u(n, 4, lo=0, hi=10),
        "hard_ground": u(n) > 0.5,
        "ground_roll": u(n, lo=-0.2, hi=0.2),
        "target_family": torch.randint(0, 6, (n,), generator=g),
    }


def _jeplo(n: int = 11) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(99)
    return {key: torch.rand((n,), generator=g) for key in _JEPLO_KEYS}


def _rates_hash(rates: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for key in sorted(rates):
        digest.update(key.encode())
        digest.update(rates[key].contiguous().numpy().tobytes())
    return digest.hexdigest()


def test_v1_v2_v3_rewards_bit_identical_to_before_edit():
    for name in ("joint_body_v1", "joint_body_v2", "joint_body_v3"):
        cfg = config.load_config(name)
        for table in ("jeplo_plus_hand", "paper"):
            rates = rw.compute_reward_rates(table, _random_inputs(), cfg, jeplo_rates=_jeplo())
            assert _rates_hash(rates) == GOLDEN_HASHES[f"{name}:{table}"], f"{name}:{table}"


def test_body_command_terms_flat_only_and_hard_keeps_jeplo_terms():
    n = 4
    hard = torch.tensor([True, False, True, False])
    inputs = {
        "standing": torch.tensor([True, False, True, False]),
        "hard_ground": hard,
        "base_tilt_rad": torch.full((n,), 0.2),
        "hand_pos_err": torch.full((n,), 0.05),
        "hand_rot_err": torch.full((n,), 0.1),
        "feet_contact": torch.ones((n, 4), dtype=torch.bool),
        "arm_contact_forces": torch.zeros((n, 2)),
        "arm_joint_pos": torch.zeros((n, 6)),
        "arm_actions": torch.zeros((n, 6)),
        "arm_prev_actions": torch.zeros((n, 6)),
        "arm_torque": torch.zeros((n, 6)),
        "arm_acc": torch.zeros((n, 6)),
        "arm_soft_lower": torch.full((n, 6), -1.0),
        "arm_soft_upper": torch.full((n, 6), 1.0),
        "foot_xy_speed": torch.zeros((n, 4)),
        "base_roll": torch.tensor([0.1, -0.2, 0.15, 0.3]),
        "base_pitch": torch.tensor([0.05, 0.1, -0.1, 0.0]),
        "base_height": torch.tensor([0.38, 0.30, 0.42, 0.25]),
        "command_roll": torch.tensor([0.0, -0.1, 0.1, 0.2]),
        "command_pitch": torch.tensor([0.0, 0.2, -0.05, 0.0]),
        "command_height": torch.tensor([0.38, 0.32, 0.40, 0.28]),
        "command_xy": torch.zeros((n, 2)),
        "base_lin_vel_xy": torch.zeros((n, 2)),
        "joint_pos_penalty_l1": torch.ones(n),
        "hip_pos_penalty_l1": torch.ones(n),
        "target_family": torch.zeros(n, dtype=torch.long),
    }
    for name in ("separate_body_v1", "separate_body_v2", "precise_body_v1"):
        path = name if name.startswith("separate_body_v") else (
            _REPO / "policy/locomotion/tasks/precise_body_v1/configs/precise_body_v1.yaml"
        )
        cfg = config.load_config(path)
        expected_rp = torch.exp(
            -(
                torch.square(inputs["base_roll"] - inputs["command_roll"])
                + torch.square(inputs["base_pitch"] - inputs["command_pitch"])
            )
            / (0.5 * 0.5)
        )
        expected_h = torch.square(inputs["base_height"] - inputs["command_height"])
        added = rw.added_reward_rates(inputs, cfg)
        torch.testing.assert_close(added["body_roll_pitch_tracking"][~hard], expected_rp[~hard])
        torch.testing.assert_close(added["body_height_tracking"][~hard], expected_h[~hard])
        assert torch.all(added["body_roll_pitch_tracking"][hard] == 0.0)
        assert torch.all(added["body_height_tracking"][hard] == 0.0)

        rates = rw.compute_reward_rates("jeplo_plus_hand", inputs, cfg, jeplo_rates={"base_height_l2": torch.zeros(n)})
        expected_height = rw.height_rate(inputs["base_height"], inputs["standing"], cfg)
        torch.testing.assert_close(rates["base_height_l2"][hard], expected_height[hard])
        assert torch.all(rates["base_height_l2"][~hard] == 0.0)
        # level_roll_hard stays JEPLO's: hard only, unchanged weight inherited from joint_body_v3.
        assert torch.all(rates["level_roll_hard"][~hard] == 0.0)
        assert torch.all(rates["level_roll_hard"][hard] != 0.0)

        joint = config.load_config("joint_body_v3")
        table = cfg["rewards"]["tables"]["jeplo_plus_hand"]
        for key in ("base_height_l2", "level_roll_hard"):
            assert table[key] == joint["rewards"]["tables"]["jeplo_plus_hand"][key]
        if name.startswith("separate_body_v"):
            for key in ("track_lin_vel_xy_exp", "track_ang_vel_z_exp"):
                assert table[key] == joint["rewards"]["tables"]["jeplo_plus_hand"][key]
        else:  # precise controller keeps the paper's decoupled-base velocity weights
            assert table["track_lin_vel_xy_exp"] == 1.5
            assert table["track_ang_vel_z_exp"] == 0.75
        assert cfg["rewards"]["tables"]["jeplo_plus_hand"]["level_body"] == 0.0
        assert joint["rewards"]["tables"]["jeplo_plus_hand"]["level_body"] == -25.0
    # v2 caps the height error at 10 cm; v1 has no cap and keeps the raw squared error.
    big = {
        **inputs,
        "hard_ground": torch.zeros(n, dtype=torch.bool),
        "base_height": torch.tensor([0.38, 0.35, 0.31, 0.20]),
        "command_height": torch.tensor([0.38, 0.38, 0.38, 0.38]),
    }
    added_v2 = rw.added_reward_rates(big, config.load_config("separate_body_v2"))
    expected = torch.tensor([0.0, 0.03, 0.07, 0.10]).square()
    torch.testing.assert_close(added_v2["body_height_tracking"], expected)
    added_v1 = rw.added_reward_rates(big, config.load_config("separate_body_v1"))
    assert float(added_v1["body_height_tracking"][3]) == pytest.approx(0.18 ** 2)
