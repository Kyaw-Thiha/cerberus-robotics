"""Reward rates, head map, combination and hand-term gating tests (torch, CPU)."""

from __future__ import annotations

import copy
import importlib.util
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

_ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, _ROOT / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


config = _load("_wbv1_config_for_rewards_test", "config.py")
rw = _load("_wbv1_rewards_under_test", "rewards.py")


def _inputs(n: int = 8, n_arm: int = 6, n_leg: int = 12) -> dict[str, torch.Tensor]:
    standing = torch.tensor([i % 2 == 0 for i in range(n)])
    base_height = torch.where(standing, torch.full((n,), 0.30), torch.full((n,), 0.50))
    return {
        "standing": standing,
        "base_height": base_height,
        "base_tilt_rad": torch.full((n,), 0.40),
        "hand_pos_err": torch.full((n,), 0.05),
        "hand_rot_err": torch.full((n,), 0.10),
        "feet_contact": torch.ones((n, 4), dtype=torch.bool),
        "foot_xy_speed": torch.full((n, 4), 0.2),
        "arm_actions": torch.zeros((n, n_arm)),
        "arm_prev_actions": torch.zeros((n, n_arm)),
        "arm_torque": torch.ones((n, n_arm)),
        "arm_acc": torch.ones((n, n_arm)),
        "arm_joint_pos": torch.zeros((n, n_arm)),
        "arm_soft_lower": torch.full((n, n_arm), -1.0),
        "arm_soft_upper": torch.full((n, n_arm), 1.0),
        "arm_contact_forces": torch.zeros((n, 3)),
        # paper-only inputs
        "command_xy": torch.zeros((n, 2)),
        "base_lin_vel_xy": torch.full((n, 2), 0.2),
        "command_yaw_rate": torch.zeros(n),
        "base_yaw_rate": torch.zeros(n),
        "last_air_time": torch.full((n, 4), 0.8),
        "first_contact": torch.ones((n, 4), dtype=torch.bool),
        "gait_phase": torch.linspace(0.0, 0.9, n),
        "foot_contact_force": torch.full((n, 4), 5.0),
        "foot_height": torch.full((n, 4), 0.08),
        "base_roll": torch.full((n,), 0.1),
        "base_pitch": torch.full((n,), 0.05),
        "base_roll_rate": torch.full((n,), 0.01),
        "base_pitch_rate": torch.full((n,), 0.02),
        "base_lin_vel_z": torch.full((n,), 0.1),
        "leg_joint_pos": torch.zeros((n, n_leg)),
        "leg_default_pos": torch.zeros((n, n_leg)),
        "leg_soft_lower": torch.full((n, n_leg), -1.0),
        "leg_soft_upper": torch.full((n, n_leg), 1.0),
        "leg_actions": torch.zeros((n, n_leg)),
        "leg_prev_actions": torch.zeros((n, n_leg)),
        "leg_torque": torch.ones((n, n_leg)),
        "leg_acc": torch.ones((n, n_leg)),
        "rear_hip_torque": torch.ones((n, 2)),
        "undesired_contact_forces": torch.zeros((n, 4)),
    }


def test_height_band_rule_standing_and_moving():
    cfg = config.load_config("joint_body_v1")
    h = torch.tensor([0.19, 0.20, 0.30, 0.42, 0.43])
    standing = torch.ones(5, dtype=torch.bool)
    rate = rw.height_rate(h, standing, cfg)
    expected = torch.tensor([0.0001, 0.0, 0.0, 0.0, 0.0001])
    torch.testing.assert_close(rate, expected, atol=1e-7, rtol=0.0)
    assert float(rw.height_rate(torch.tensor([0.19]), torch.tensor([True]), cfg)[0]) > 0.0
    assert float(rw.height_rate(torch.tensor([0.43]), torch.tensor([True]), cfg)[0]) > 0.0
    assert float(rw.height_rate(torch.tensor([0.20]), torch.tensor([True]), cfg)[0]) == 0.0
    assert float(rw.height_rate(torch.tensor([0.42]), torch.tensor([True]), cfg)[0]) == 0.0
    moving = torch.zeros(5, dtype=torch.bool)
    torch.testing.assert_close(rw.height_rate(h, moving, cfg), torch.square(h - 0.38))


def test_compute_rates_height_band_zeroes_standing_leg_posture_and_keeps_jeplo_moving():
    cfg = config.load_config("joint_body_v1")
    inputs = _inputs()
    jeplo = {
        name: torch.ones(8)
        for name in (
            "joint_pos_penalty_l1",
            "hip_pos_penalty_l1",
            "track_lin_vel_xy_exp",
            "base_height_l2",
        )
    }
    inputs["base_height"] = torch.tensor([0.30, 0.50, 0.19, 0.43, 0.20, 0.42, 0.30, 0.50])
    inputs["standing"] = torch.tensor([True, True, True, True, False, False, True, True])
    rates = rw.compute_reward_rates("jeplo_plus_hand", inputs, cfg, jeplo_rates=jeplo)
    # standing in-band (0.30) zeroed; standing outside band kept; moving always kept
    assert float(rates["joint_pos_penalty_l1"][0]) == 0.0
    assert float(rates["hip_pos_penalty_l1"][0]) == 0.0
    assert float(rates["joint_pos_penalty_l1"][1]) == 1.0
    assert float(rates["joint_pos_penalty_l1"][3]) == 1.0
    assert float(rates["joint_pos_penalty_l1"][4]) == 1.0
    torch.testing.assert_close(
        rates["base_height_l2"], rw.height_rate(inputs["base_height"], inputs["standing"], cfg)
    )
    assert float(rates["base_height_l2"][0]) == 0.0
    assert float(rates["base_height_l2"][1]) > 0.0
    for name in (
        "hand_pose_tracking",
        "feet_on_ground",
        "base_tilt_tolerance",
        "arm_action_rate",
        "arm_torque",
        "arm_acc",
        "arm_joint_limits",
        "arm_contact",
        "foot_sliding",
    ):
        assert name in rates and rates[name].shape == (8,)


def test_every_term_has_head_and_combine_heads_sum_to_total():
    for name in ("joint_body_v1", "joint_body_debug"):
        cfg = config.load_config(name)
        for weights in cfg["rewards"]["tables"].values():
            assert set(weights) <= set(rw.TERM_HEAD)
    assert set(rw.TERM_HEAD.values()) <= {"loco", "hand"}
    rates = {
        "feet_on_ground": torch.ones(4),
        "hand_pose_tracking": torch.full((4,), 0.5),
        "arm_torque": torch.full((4,), 2.0),
    }
    weights = {"feet_on_ground": 1.0, "hand_pose_tracking": 2.0, "arm_torque": -0.5}
    total, heads, per_term = rw.combine_rewards(rates, weights, rw.TERM_HEAD, 0.02)
    torch.testing.assert_close(heads.sum(dim=-1), total)
    torch.testing.assert_close(total, sum(per_term.values()))
    torch.testing.assert_close(heads[:, 0], per_term["feet_on_ground"])
    torch.testing.assert_close(heads[:, 1], per_term["hand_pose_tracking"] + per_term["arm_torque"])
    torch.testing.assert_close(per_term["arm_torque"], torch.full((4,), 2.0 * -0.5 * 0.02))
    with pytest.raises(KeyError, match="no head"):
        rw.combine_rewards({"mystery": torch.ones(4)}, {"mystery": 1.0}, rw.TERM_HEAD, 0.02)
    with pytest.raises(ValueError):
        rw.combine_rewards({"x": torch.ones(4)}, {"x": 1.0}, {"x": "other"}, 0.02)


def test_hand_rewards_false_gives_zero_hand_head():
    cfg = config.load_config("joint_body_v1")
    off = copy.deepcopy(cfg)
    off["switches"]["hand_rewards"] = False
    inputs = _inputs()
    jeplo = {name: torch.ones(8) for name in ("joint_pos_penalty_l1", "hip_pos_penalty_l1")}
    rates = rw.compute_reward_rates("jeplo_plus_hand", inputs, off, jeplo_rates=jeplo)
    weights = rw.reward_weights(off)
    hand_names = {name for name, head in rw.TERM_HEAD.items() if head == "hand"}
    assert not (set(rates) & hand_names)
    assert not (set(weights) & hand_names)
    assert "hand_pose_tracking" not in rates and "hand_pose_tracking" not in weights
    total, heads, _ = rw.combine_rewards(rates, weights, rw.TERM_HEAD, 0.02)
    assert float(heads[:, 1].abs().max()) == 0.0
    torch.testing.assert_close(heads[:, 0], total)

    paper_off = copy.deepcopy(config.load_config("joint_body_debug"))
    paper_off["switches"]["hand_rewards"] = False
    paper_rates = rw.compute_reward_rates("paper", inputs, paper_off)
    assert not (set(paper_rates) & hand_names)
    _, paper_heads, _ = rw.combine_rewards(paper_rates, rw.reward_weights(paper_off), rw.TERM_HEAD, 0.02)
    assert float(paper_heads[:, 1].abs().max()) == 0.0


def test_added_arm_and_standing_terms():
    cfg = config.load_config("joint_body_v1")
    inputs = _inputs(n=4)
    inputs["standing"] = torch.tensor([True, True, False, True])
    inputs["feet_contact"] = torch.tensor(
        [[True, True, True, True], [True, True, True, False], [True, True, True, True], [True, True, True, True]]
    )
    inputs["arm_contact_forces"] = torch.tensor(
        [[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    )
    trunk = torch.tensor([False, False, False, True])

    def overlap_fn(q):
        assert q.shape == (4, 6)
        return trunk

    inputs["base_tilt_rad"] = torch.tensor([0.35, 0.55, 0.55, 0.35])
    inputs["foot_xy_speed"] = torch.tensor(
        [[0.1, 0.2, 0.0, 0.0], [0.3, 0.0, 0.0, 0.0], [0.5, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]
    )
    inputs["hand_pos_err"] = torch.zeros(4)
    inputs["hand_rot_err"] = torch.zeros(4)
    inputs["arm_actions"] = torch.ones((4, 6))
    inputs["arm_prev_actions"] = torch.zeros((4, 6))
    inputs["arm_joint_pos"] = torch.tensor([[0.0] * 6, [2.0] + [0.0] * 5, [0.0] * 6, [0.0] * 6])
    rates = rw.added_reward_rates(inputs, cfg, trunk_overlap_fn=overlap_fn)
    torch.testing.assert_close(rates["hand_pose_tracking"], torch.ones(4))
    torch.testing.assert_close(rates["feet_on_ground"], torch.tensor([1.0, 0.0, 0.0, 1.0]))
    torch.testing.assert_close(
        rates["arm_contact"], torch.tensor([0.0, 1.0, 0.0, 1.0])
    )
    expected_tilt = torch.tensor([1.0, torch.exp(torch.tensor(-1.0)).item(), 0.0, 1.0])
    torch.testing.assert_close(rates["base_tilt_tolerance"], expected_tilt)
    torch.testing.assert_close(
        rates["foot_sliding"], torch.tensor([0.3, 0.3, 0.5, 0.0])
    )
    torch.testing.assert_close(rates["arm_action_rate"], torch.full((4,), 6.0))
    torch.testing.assert_close(rates["arm_torque"], torch.full((4,), 6.0))
    torch.testing.assert_close(rates["arm_acc"], torch.full((4,), 6.0))
    torch.testing.assert_close(rates["arm_joint_limits"], torch.tensor([0.0, 1.0, 0.0, 0.0]))


def test_paper_table_rates_complete_and_height_band_rule():
    cfg = config.load_config("joint_body_debug")
    inputs = _inputs(n=8)
    inputs["standing"] = torch.ones(8, dtype=torch.bool)
    inputs["base_height"] = torch.tensor([0.30, 0.30, 0.19, 0.43, 0.30, 0.30, 0.30, 0.30])
    inputs["undesired_contact_forces"][0, 0] = 6.0
    rates = rw.paper_reward_rates(inputs, cfg)
    assert set(rates) == set(cfg["rewards"]["tables"]["paper"])
    assert set(rates) <= set(rw.TERM_HEAD)
    for name, rate in rates.items():
        assert rate.shape == (8,), name
        assert bool(torch.isfinite(rate).all()), name
    assert float(rates["base_height_error"][0]) == 0.0
    assert float(rates["base_height_error"][2]) > 0.0
    assert float(rates["base_height_error"][3]) > 0.0
    assert float(rates["foot_contact_during_manipulation"][0]) == 1.0
    assert float(rates["undesired_body_contacts"][0]) == 1.0
    assert float(rates["undesired_body_contacts"][1]) == 0.0
    total, heads, per_term = rw.combine_rewards(
        rates, rw.reward_weights(cfg), rw.TERM_HEAD, cfg["rewards"]["step_dt"]
    )
    torch.testing.assert_close(total, sum(per_term.values()))
    torch.testing.assert_close(heads.sum(dim=-1), total)
    assert bool((heads[:, 1] != 0.0).any()) and bool((heads[:, 0] != 0.0).any())


def _paper_inputs(n: int = 4) -> dict[str, torch.Tensor]:
    return _inputs(n=n)


def test_paper_feet_air_time_uses_last_air_time_first_contact_and_moving_only():
    cfg = config.load_config("joint_body_debug")
    inputs = _paper_inputs(4)
    inputs["standing"] = torch.zeros(4, dtype=torch.bool)
    inputs["last_air_time"] = torch.tensor(
        [[0.7, 0.2, 0.8, 0.5]] * 4, dtype=torch.float32
    )
    inputs["first_contact"] = torch.tensor(
        [[True, True, True, False]] * 4, dtype=torch.bool
    )
    rates = rw.paper_reward_rates(inputs, cfg)
    # (0.7-0.5) + (0.2-0.5) + (0.8-0.5) + 0; no clamp in the usual form
    expected = 0.2 - 0.3 + 0.3
    assert torch.allclose(rates["feet_air_time"], torch.full((4,), expected), atol=1e-6)
    inputs["standing"] = torch.ones(4, dtype=torch.bool)
    standing_rates = rw.paper_reward_rates(inputs, cfg)
    assert torch.equal(standing_rates["feet_air_time"], torch.zeros(4))


def test_paper_gait_terms_are_non_positive_and_standing_is_planted():
    cfg = config.load_config("joint_body_debug")
    params = cfg["rewards"]["paper_params"]
    sf = float(params["gait_force_sigma_n"])
    sv = float(params["gait_velocity_sigma_mps"])
    inputs = _paper_inputs(2)
    inputs["standing"] = torch.zeros(2, dtype=torch.bool)
    inputs["gait_phase"] = torch.tensor([0.1, 0.7])
    inputs["foot_contact_force"] = torch.tensor(
        [[10.0, 10.0, 10.0, 10.0], [3.0, 7.0, 2.0, 5.0]]
    )
    inputs["foot_xy_speed"] = torch.tensor(
        [[0.5, 0.5, 0.5, 0.5], [0.1, 0.2, 0.3, 0.4]]
    )
    inputs["foot_height"] = torch.full((2, 4), 0.5)
    rates = rw.paper_reward_rates(inputs, cfg)
    stance = torch.tensor([[True, False, False, True], [False, True, True, False]])
    desired_f = stance.float()
    expected_force = -(
        (1.0 - desired_f) * (1.0 - torch.exp(-torch.square(inputs["foot_contact_force"]) / sf**2))
    ).mean(dim=-1)
    expected_velocity = -(
        desired_f * (1.0 - torch.exp(-torch.square(inputs["foot_xy_speed"]) / sv**2))
    ).mean(dim=-1)
    torch.testing.assert_close(rates["gait_contact_force_shaping"], expected_force)
    torch.testing.assert_close(rates["gait_contact_velocity_shaping"], expected_velocity)
    assert bool((rates["gait_contact_force_shaping"] <= 0.0).all())
    assert bool((rates["gait_contact_velocity_shaping"] <= 0.0).all())
    assert float(rates["swing_foot_clearance_error"].min()) > 0.0

    inputs["standing"] = torch.ones(2, dtype=torch.bool)
    standing_rates = rw.paper_reward_rates(inputs, cfg)
    # planted reference: no swing-phase force shaping and no swing clearance error
    assert torch.equal(standing_rates["gait_contact_force_shaping"], torch.zeros(2))
    assert torch.equal(standing_rates["swing_foot_clearance_error"], torch.zeros(2))
    expected_vel_stand = -(
        1.0 - torch.exp(-torch.square(inputs["foot_xy_speed"]) / sv**2)
    ).mean(dim=-1)
    torch.testing.assert_close(standing_rates["gait_contact_velocity_shaping"], expected_vel_stand)


def test_paper_manipulation_twins_belong_to_loco_head_and_survive_hand_rewards_off():
    assert rw.TERM_HEAD["foot_contact_during_manipulation"] == "loco"
    assert rw.TERM_HEAD["base_tilt_tolerance_during_manipulation"] == "loco"
    off = copy.deepcopy(config.load_config("joint_body_debug"))
    off["switches"]["hand_rewards"] = False
    inputs = _paper_inputs(4)
    rates = rw.compute_reward_rates("paper", inputs, off)
    weights = rw.reward_weights(off)
    for name in ("foot_contact_during_manipulation", "base_tilt_tolerance_during_manipulation"):
        assert name in rates and name in weights
    subset = {name: rates[name] for name in ("foot_contact_during_manipulation", "base_tilt_tolerance_during_manipulation")}
    total, heads, _ = rw.combine_rewards(subset, weights, rw.TERM_HEAD, 0.02)
    assert torch.equal(heads[:, 1], torch.zeros(4))
    torch.testing.assert_close(heads[:, 0], total)
