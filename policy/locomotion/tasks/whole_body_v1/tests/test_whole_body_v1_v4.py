"""V4 recipe: arm lock config, narrow speed term and lock reward masking (CPU only)."""

from __future__ import annotations

import copy
import importlib.util
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

_ROOT = Path(__file__).resolve().parents[1]
_V1_HASH = "244a509f9bd6"
_V2_HASH = "0d821a9a4372"
_V3_HASH = "427aad8a0457"


def _load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, _ROOT / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


config = _load("_wbv1_v4_config", "config.py")
rw = _load("_wbv1_v4_rewards", "rewards.py")


def _inputs(n: int = 8, hard: list[bool] | None = None) -> dict[str, torch.Tensor]:
    standing = torch.tensor([i % 2 == 0 for i in range(n)])
    hard_mask = torch.tensor(hard if hard is not None else [False] * n, dtype=torch.bool)
    return {
        "standing": standing,
        "hard_ground": hard_mask,
        "target_family": torch.zeros(n, dtype=torch.long),
        "base_height": torch.where(standing, torch.full((n,), 0.30), torch.full((n,), 0.50)),
        "base_tilt_rad": torch.full((n,), 0.40),
        "hand_pos_err": torch.linspace(0.02, 0.09, n),
        "hand_rot_err": torch.linspace(0.04, 0.20, n),
        "feet_contact": torch.ones((n, 4), dtype=torch.bool),
        "foot_xy_speed": torch.full((n, 4), 0.2),
        "arm_actions": torch.linspace(-0.2, 0.2, n * 6).reshape(n, 6),
        "arm_prev_actions": torch.zeros((n, 6)),
        "arm_torque": torch.full((n, 6), 2.0),
        "arm_acc": torch.full((n, 6), 3.0),
        "arm_joint_pos": torch.full((n, 6), 2.0),
        "arm_soft_lower": torch.full((n, 6), -1.0),
        "arm_soft_upper": torch.full((n, 6), 1.0),
        "arm_contact_forces": torch.zeros((n, 3)),
        "arm_in_trunk": torch.zeros(n, dtype=torch.bool),
        "command_xy": torch.tensor([[0.5, 0.0]]).repeat(n, 1),
        "base_lin_vel_xy": torch.tensor([[0.2, 0.0]]).repeat(n, 1),
        "base_roll": torch.full((n,), 0.1),
        "base_pitch": torch.full((n,), 0.05),
    }


def _jeplo(n: int = 8) -> dict[str, torch.Tensor]:
    return {
        name: torch.linspace(0.1, 0.8, n)
        for name in (
            "track_lin_vel_xy_exp",
            "track_ang_vel_z_exp",
            "lin_vel_z_l2",
            "ang_vel_xy_l2",
            "joint_acc_l2",
            "joint_power",
            "joint_torques_l2",
            "base_height_l2",
            "action_rate_l2",
            "action_smoothness_l2",
            "undesired_contacts",
            "joint_pos_limits",
            "feet_regulation",
            "hip_pos_penalty_l1",
            "joint_pos_penalty_l1",
            "level_roll_hard",
        )
    }


def test_v1_v2_v3_hashes_unchanged_and_v4_contract():
    for name, expected in (("joint_body_v1", _V1_HASH), ("joint_body_v2", _V2_HASH), ("joint_body_v3", _V3_HASH)):
        assert config.config_hash(config.load_config(name)) == expected
    v4 = config.load_config("joint_body_v4")
    v4["targets"]["pool_npz"] = "x.npz"
    v4["targets"]["look_pose_file"] = "x.yaml"
    config.validate_config(v4)
    assert v4["ground"]["arm_mode"] == "lock"
    assert v4["ground"]["stowed_jitter_rad"] == 0.10
    assert v4["rewards"]["track_lin_vel_xy_narrow"] == {"amplitude": 1.2, "width_mps": 0.25}
    assert v4["rewards"]["tables"]["jeplo_plus_hand"]["track_lin_vel_xy_narrow"] == 1.0
    assert "track_lin_vel_xy_narrow" not in config.load_config("joint_body_v3")["rewards"]
    hard40 = config.load_config("joint_body_v4_hard40")
    speed15 = config.load_config("joint_body_v4_speed15")
    assert hard40["ground"]["hard_share"] == 0.40 and hard40["ground"]["arm_mode"] == "lock"
    assert speed15["rewards"]["track_lin_vel_xy_narrow"]["amplitude"] == 1.8
    assert speed15["rewards"]["tables"]["jeplo_plus_hand"]["track_lin_vel_xy_narrow"] == 1.0

    bad = copy.deepcopy(v4)
    bad["ground"]["arm_mode"] = "teleport"
    with pytest.raises(ValueError, match="arm_mode"):
        config.validate_config(bad)
    bad = copy.deepcopy(v4)
    bad["rewards"]["track_lin_vel_xy_narrow"]["width_mps"] = 0.0
    with pytest.raises(ValueError, match="width_mps"):
        config.validate_config(bad)
    bad = copy.deepcopy(v4)
    del bad["rewards"]["track_lin_vel_xy_narrow"]
    with pytest.raises(ValueError, match="track_lin_vel_xy_narrow"):
        config.validate_config(bad)
    bad = copy.deepcopy(v4)
    del bad["rewards"]["tables"]["jeplo_plus_hand"]["track_lin_vel_xy_narrow"]
    with pytest.raises(ValueError, match="track_lin_vel_xy_narrow"):
        config.validate_config(bad)


def test_flat_robots_get_v3_rewards_bit_for_bit_in_v4():
    n = 8
    v3 = config.load_config("joint_body_v3")
    v4 = config.load_config("joint_body_v4")
    inputs = _inputs(n, hard=[False] * n)
    for cfg in (v3, v4):
        cfg["targets"]["pool_npz"] = "x.npz"
        cfg["targets"]["look_pose_file"] = "x.yaml"
    cfg3, cfg4 = copy.deepcopy(v3), copy.deepcopy(v4)
    # Only flat rows: hard-only modifiers must not perturb any existing v3 term.
    cfg3["ground"]["hard_share"] = 0.0
    cfg4["ground"]["hard_share"] = 0.0
    jeplo = _jeplo(n)
    rates3 = rw.compute_reward_rates("jeplo_plus_hand", inputs, cfg3, jeplo_rates=jeplo)
    rates4 = rw.compute_reward_rates("jeplo_plus_hand", inputs, cfg4, jeplo_rates=jeplo)
    assert set(rates4) - set(rates3) == {"track_lin_vel_xy_narrow"}
    for name in rates3:
        assert torch.equal(rates3[name], rates4[name]), name
    assert torch.equal(rates4["track_lin_vel_xy_narrow"], torch.zeros(n))
    weights3 = rw.reward_weights(cfg3)
    weights4 = rw.reward_weights(cfg4)
    total3, heads3, terms3 = rw.combine_rewards(rates3, weights3, rw.TERM_HEAD, 0.02)
    total4, heads4, terms4 = rw.combine_rewards(
        rates4, weights4, rw.TERM_HEAD, 0.02, hard_lock_mask=torch.zeros(n, dtype=torch.bool)
    )
    assert torch.equal(total3, total4)
    assert torch.equal(heads3, heads4)
    for name in terms3:
        assert torch.equal(terms3[name], terms4[name]), name
    assert torch.equal(terms4["track_lin_vel_xy_narrow"], torch.zeros(n))


def test_narrow_speed_term_applies_on_hard_ground_only():
    n = 8
    hard = [True, True, True, True, False, False, False, False]
    cfg = config.load_config("joint_body_v4")
    cfg["targets"]["pool_npz"] = "x.npz"
    cfg["targets"]["look_pose_file"] = "x.yaml"
    config.validate_config(cfg)
    inputs = _inputs(n, hard=hard)
    rates = rw.compute_reward_rates("jeplo_plus_hand", inputs, cfg, jeplo_rates=_jeplo(n))
    err = torch.sum(torch.square(inputs["command_xy"] - inputs["base_lin_vel_xy"]), dim=-1)
    expected = 1.2 * torch.exp(-err / 0.25**2)
    narrow = rates["track_lin_vel_xy_narrow"]
    assert torch.equal(narrow[:4], expected[:4])
    assert torch.equal(narrow[4:], torch.zeros(4))
    assert rw.TERM_HEAD["track_lin_vel_xy_narrow"] == "loco"


def test_hard_lock_zeroes_hand_rewards_and_moves_arm_contact_to_loco():
    n = 8
    hard = [True, True, True, True, False, False, False, False]
    lock = torch.tensor(hard, dtype=torch.bool)
    cfg = config.load_config("joint_body_v4")
    cfg["targets"]["pool_npz"] = "x.npz"
    cfg["targets"]["look_pose_file"] = "x.yaml"
    config.validate_config(cfg)
    inputs = _inputs(n, hard=hard)
    inputs["arm_contact_forces"][2, 0] = 100.0
    inputs["arm_in_trunk"][0] = True
    rates = rw.compute_reward_rates("jeplo_plus_hand", inputs, cfg, jeplo_rates=_jeplo(n))
    for name in (
        "hand_position_tracking",
        "hand_angle_tracking",
        "arm_action_rate",
        "arm_torque",
        "arm_acc",
        "arm_joint_limits",
    ):
        assert torch.equal(rates[name][:4], torch.zeros(4)), name
        assert bool((rates[name][4:] > 0.0).any()), name
    assert float(rates["arm_contact"][0]) == 1.0 and float(rates["arm_contact"][2]) == 1.0
    weights = rw.reward_weights(cfg)
    total, heads, per_term = rw.combine_rewards(
        rates, weights, rw.TERM_HEAD, 0.02, hard_lock_mask=lock
    )
    # Every hand term is zero on locked rows, and the hand head is exactly zero there.
    for name, value in per_term.items():
        if rw.TERM_HEAD[name] == "hand" and name != "arm_contact":
            assert torch.equal(value[:4], torch.zeros(4)), name
    assert torch.equal(heads[:4, 1], torch.zeros(4))
    assert torch.allclose(total, heads.sum(dim=-1), atol=1e-7, rtol=0.0)
    # Safety contact is charged to the loco head rather than vanishing.
    contact_value = per_term["arm_contact"]
    loco_without = heads[:4, 0] - contact_value[:4]
    total_without = total[:4] - contact_value[:4]
    other_loco = sum(
        value[:4] for name, value in per_term.items() if rw.TERM_HEAD[name] == "loco" and name != "arm_contact"
    )
    assert torch.allclose(loco_without, other_loco, atol=1e-7, rtol=0.0)
    assert torch.allclose(total_without, other_loco, atol=1e-7, rtol=0.0)
    assert abs(float(contact_value[2])) > 0.0

    # combine_rewards enforces the mask even if a caller passes an unzeroed hand rate.
    raw_rates = {
        "track_lin_vel_xy_exp": torch.full((4,), 0.5),
        "hand_position_tracking": torch.full((4,), 2.0),
        "arm_contact": torch.tensor([0.0, 1.0, 2.0, 3.0]),
    }
    raw_weights = {"track_lin_vel_xy_exp": 1.0, "hand_position_tracking": 1.0, "arm_contact": -1.0}
    raw_mask = torch.tensor([True, False, True, False])
    raw_total, raw_heads, raw_terms = rw.combine_rewards(
        raw_rates, raw_weights, rw.TERM_HEAD, 1.0, hard_lock_mask=raw_mask
    )
    assert torch.equal(raw_heads[raw_mask, 1], torch.zeros(2))
    assert torch.equal(raw_terms["hand_position_tracking"][raw_mask], torch.zeros(2))
    # arm_contact weight -1: on locked rows it lands in loco, on flat rows in hand.
    expected_loco = torch.tensor([0.5, 0.5, 0.5, 0.5]) - torch.where(
        raw_mask, raw_rates["arm_contact"], torch.zeros(4)
    )
    assert torch.allclose(raw_heads[:, 0], expected_loco)
    assert torch.allclose(raw_total, raw_heads.sum(dim=-1), atol=1e-7, rtol=0.0)


def test_narrow_speed_missing_inputs_raise():
    n = 4
    cfg = config.load_config("joint_body_v4")
    cfg["targets"]["pool_npz"] = "x.npz"
    cfg["targets"]["look_pose_file"] = "x.yaml"
    base = _inputs(n, hard=[True] * n)
    for missing in ("command_xy", "base_lin_vel_xy"):
        inputs = dict(base)
        del inputs[missing]
        with pytest.raises(KeyError):
            rw.compute_reward_rates("jeplo_plus_hand", inputs, cfg, jeplo_rates=_jeplo(n))
