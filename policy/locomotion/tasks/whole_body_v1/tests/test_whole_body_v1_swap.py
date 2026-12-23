"""Swap test: core actions, observation block, targets and rewards on a made-up robot."""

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


config = _load("_wbv1_config_for_swap", "config.py")
rg = _load("_wbv1_robot_groups_for_swap", "robot_groups.py")
obs = _load("_wbv1_observation_for_swap", "observation.py")
ht = _load("_wbv1_hand_targets_for_swap", "hand_targets.py")
rw = _load("_wbv1_rewards_for_swap", "rewards.py")

LEGS = tuple(f"leg{i}" for i in range(8))
ARMS = tuple(f"arm{i}" for i in range(7))
RUNTIME = (
    "leg0", "leg1", "leg2", "arm5", "leg3", "arm0", "arm1", "leg4",
    "leg5", "arm2", "arm3", "leg6", "leg7", "arm4", "arm6", "gripper",
)


def _robot() -> rg.RobotGroups:
    return rg.RobotGroups(
        leg_joints=LEGS,
        arm_joints=ARMS,
        hand_body="hand_tip",
        foot_bodies=("foot0", "foot1", "foot2", "foot3"),
        arm_bodies=("arm_link0", "arm_link1", "hand_tip"),
        runtime_joint_names=RUNTIME,
        runtime_body_names=(
            "base_link", "foot0", "foot1", "foot2", "foot3", "arm_link0", "arm_link1", "hand_tip"
        ),
    )


def test_robot_groups_maps_ids_by_name_for_8_legs_7_arm_joints():
    robot = _robot()
    assert robot.n_leg == 8 and robot.n_arm == 7 and robot.n_action == 15
    assert robot.action_joint_names == LEGS + ARMS
    expected_ids = [RUNTIME.index(name) for name in LEGS + ARMS]
    assert robot.runtime_joint_ids.tolist() == expected_ids
    assert robot.leg_runtime_joint_ids.tolist() == expected_ids[:8]
    assert robot.arm_runtime_joint_ids.tolist() == expected_ids[8:]
    assert robot.hand_body_id == 7
    assert robot.foot_body_ids.tolist() == [1, 2, 3, 4]
    assert robot.arm_body_ids.tolist() == [5, 6, 7]
    runtime_vector = torch.arange(len(RUNTIME), dtype=torch.float32)
    selected = robot.select_action_joints(runtime_vector)
    assert selected.tolist() == [float(i) for i in expected_ids]


def test_action_scale_offset_and_targets_with_new_joint_names():
    robot = _robot()
    cfg = copy.deepcopy(config.load_config("joint_body_v1"))
    cfg["robot"]["arm_offset"] = {"arm0": 0.5, "arm1": 2.0, "arm2": -0.4}
    cfg["robot"]["arm_soft_limits"] = {"arm1": [-0.1, 0.2], "arm2": [-0.2, 0.2]}
    scale = rg.action_scale(robot, cfg)
    assert scale.shape == (15,)
    assert torch.allclose(scale[:8], torch.full((8,), 0.25))
    assert torch.allclose(scale[8:], torch.full((7,), 0.20))
    offset = rg.arm_offset(robot, cfg)
    expected_offset = torch.tensor([0.5, 0.2, -0.2, 0.0, 0.0, 0.0, 0.0])
    assert torch.allclose(offset, expected_offset)

    action = torch.zeros((4, 15))
    action[:, 8:] = 1.0
    leg_offset = torch.arange(8, dtype=torch.float32).unsqueeze(0).expand(4, 8)
    targets = rg.action_targets(action, leg_offset, robot, cfg)
    assert targets.shape == (4, 15)
    assert torch.allclose(targets[:, :8], leg_offset)
    assert torch.allclose(targets[:, 8:], expected_offset + 0.20)
    action2 = torch.ones((4, 15))
    targets2 = rg.action_targets(action2, leg_offset, robot, cfg)
    assert torch.allclose(targets2[:, :8], leg_offset + 0.25)
    assert torch.allclose(targets2[:, 8:], expected_offset + 0.20)


def test_observation_block_grows_with_arm_and_zeroes_when_goal_unseen():
    n = 4
    hand_pos = torch.zeros((n, 3))
    hand_quat = torch.tensor([0.0, 0.0, 0.0, 1.0]).expand(n, 4)
    target_pos = torch.tensor([0.1, 0.2, 0.3]).expand(n, 3)
    target_quat = torch.tensor([0.0, 0.0, 0.0, 1.0]).expand(n, 4)
    arm_actions = torch.full((n, 7), 2.0)
    block = obs.hand_block(hand_pos, hand_quat, target_pos, target_quat, arm_actions)
    assert block.shape == (n, 16)
    assert torch.allclose(block[:, :3], target_pos)
    assert torch.allclose(block[:, 3:9], torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0]).expand(n, 6))
    assert torch.allclose(block[:, 9:], torch.full((n, 7), 0.2))
    hidden = obs.hand_block(
        hand_pos, hand_quat, target_pos, target_quat, arm_actions, goal_seen=False
    )
    assert hidden.shape == (n, 16) and torch.equal(hidden, torch.zeros_like(hidden))
    assert obs.hand_frame_dim(7) == 78
    assert obs.hand_frame_dim(6) == 77

    yaw90 = torch.tensor([[0.0, 0.0, torch.sin(torch.tensor(3.14159265 / 4)).item(), torch.cos(torch.tensor(3.14159265 / 4)).item()]])
    rot_err = obs.hand_rot_error_6d(torch.tensor([[0.0, 0.0, 0.0, 1.0]]), yaw90)
    assert torch.allclose(
        rot_err, torch.tensor([[0.0, 1.0, 0.0, -1.0, 0.0, 0.0]]), atol=1e-5
    )


def _fk7(q: torch.Tensor):
    pos = torch.stack(
        [0.58 + 0.03 * torch.sin(q[:, 0]), 0.07 * torch.sin(q[:, 1]), 0.07 * torch.sin(q[:, 2])], dim=-1
    )
    quat = ht.quat_from_euler_xyz(0.1 * torch.sin(q[:, 4]), 0.1 * torch.sin(q[:, 5]), 0.1 * torch.sin(q[:, 6]))
    return pos, quat


def test_targets_run_with_7_joint_arm():
    cfg = copy.deepcopy(config.load_config("joint_body_v1"))
    torch.manual_seed(4)
    poses_q = 0.3 * torch.randn((16, 7))
    sampler = ht.HandTargetSampler(cfg, poses_q, _fk7, 256, "cpu", torch.Generator().manual_seed(5), default_arm_q=torch.zeros(7))
    for family in ("reachable", "low", "high", "stowed"):
        sampler.sample(None, family)
        pos, quat = sampler.current()
        assert pos.shape == (256, 3) and quat.shape == (256, 4)
        assert torch.allclose(torch.linalg.norm(quat, dim=-1), torch.ones(256), atol=1e-5)
        assert bool(torch.isfinite(pos).all())
    sampler.set_target(
        None,
        torch.zeros((256, 3)),
        torch.tensor([0.0, 0.0, 0.0, 1.0]).expand(256, 4),
        family={"reachable": 0.9, "stowed": 0.1},
    )
    pos, quat = sampler.step(0.02)
    assert torch.equal(pos, torch.zeros_like(pos))
    assert torch.allclose(quat, torch.tensor([0.0, 0.0, 0.0, 1.0]).expand(256, 4))


def _inputs_swap(n: int = 4) -> dict[str, torch.Tensor]:
    n_arm, n_leg = 7, 8
    standing = torch.tensor([True, False, True, False])
    return {
        "standing": standing,
        "base_height": torch.full((n,), 0.30),
        "base_tilt_rad": torch.full((n,), 0.4),
        "hand_pos_err": torch.full((n,), 0.05),
        "hand_rot_err": torch.full((n,), 0.1),
        "feet_contact": torch.ones((n, 4), dtype=torch.bool),
        "foot_xy_speed": torch.full((n, 4), 0.1),
        "arm_actions": torch.ones((n, n_arm)),
        "arm_prev_actions": torch.zeros((n, n_arm)),
        "arm_torque": torch.ones((n, n_arm)),
        "arm_acc": torch.ones((n, n_arm)),
        "arm_joint_pos": torch.zeros((n, n_arm)),
        "arm_soft_lower": torch.full((n, n_arm), -1.0),
        "arm_soft_upper": torch.full((n, n_arm), 1.0),
        "arm_contact_forces": torch.zeros((n, n_arm)),
        "command_xy": torch.zeros((n, 2)),
        "base_lin_vel_xy": torch.zeros((n, 2)),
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
        "leg_actions": torch.ones((n, n_leg)),
        "leg_prev_actions": torch.zeros((n, n_leg)),
        "leg_torque": torch.ones((n, n_leg)),
        "leg_acc": torch.ones((n, n_leg)),
        "rear_hip_torque": torch.ones((n, 2)),
        "undesired_contact_forces": torch.zeros((n, 4)),
    }


def test_rewards_run_with_8_leg_8_and_7_joint_arm():
    cfg = config.load_config("joint_body_v1")
    inputs = _inputs_swap()
    jeplo = {
        name: torch.ones(4)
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
        )
    }
    rates = rw.compute_reward_rates("jeplo_plus_hand", inputs, cfg, jeplo_rates=jeplo)
    assert all(bool(torch.isfinite(v).all()) for v in rates.values())
    assert torch.allclose(rates["arm_action_rate"], torch.full((4,), 7.0))
    total, heads, per_term = rw.combine_rewards(rates, rw.reward_weights(cfg), rw.TERM_HEAD, 0.02)
    assert total.shape == (4,) and heads.shape == (4, 2)
    assert torch.allclose(total, heads.sum(dim=-1))
    assert torch.allclose(total, sum(per_term.values()))
    paper_cfg = config.load_config("joint_body_debug")
    paper_rates = rw.compute_reward_rates("paper", inputs, paper_cfg)
    assert set(paper_rates) == set(paper_cfg["rewards"]["tables"]["paper"])
    assert torch.allclose(paper_rates["arm_action_rate"], torch.full((4,), 7.0))
    assert torch.allclose(paper_rates["leg_action_rate"], torch.full((4,), 8.0))


def test_v2_rewards_and_sampler_run_with_7_joint_made_up_arm():
    cfg = copy.deepcopy(config.load_config("joint_body_v2"))
    inputs = _inputs_swap()
    inputs["target_family"] = torch.tensor([0, 1, 2, 0])
    jeplo = {
        name: torch.ones(4)
        for name in (
            "track_lin_vel_xy_exp", "track_ang_vel_z_exp", "lin_vel_z_l2", "ang_vel_xy_l2",
            "joint_acc_l2", "joint_power", "joint_torques_l2", "base_height_l2", "action_rate_l2",
            "action_smoothness_l2", "undesired_contacts", "joint_pos_limits", "feet_regulation",
            "hip_pos_penalty_l1", "joint_pos_penalty_l1",
        )
    }
    rates = rw.compute_reward_rates("jeplo_plus_hand", inputs, cfg, jeplo_rates=jeplo)
    for name in ("hand_position_tracking", "hand_angle_tracking", "level_body"):
        assert name in rates and bool(torch.isfinite(rates[name]).all())
    assert "hand_pose_tracking" not in rates
    total, heads, per_term = rw.combine_rewards(
        rates, rw.reward_weights(cfg), rw.TERM_HEAD, cfg["rewards"]["step_dt"]
    )
    assert total.shape == (4,) and heads.shape == (4, 2)
    assert torch.allclose(total, heads.sum(dim=-1))
    hand_sum = sum(v for k, v in per_term.items() if rw.TERM_HEAD[k] == "hand")
    assert torch.allclose(heads[:, 1], hand_sum)

    torch.manual_seed(4)
    poses_q = 0.3 * torch.randn((16, 7))
    poses_q[:, 0] = 0.0
    sampler = ht.HandTargetSampler(
        cfg, poses_q, _fk7, 64, "cpu", torch.Generator().manual_seed(5), default_arm_q=torch.zeros(7)
    )
    for family in ("reachable", "low", "high", "stowed"):
        sampler.sample(None, family)
        pos, quat = sampler.current()
        assert pos.shape == (64, 3) and quat.shape == (64, 4)
        assert bool(torch.isfinite(pos).all())
        assert torch.allclose(torch.linalg.norm(quat, dim=-1), torch.ones(64), atol=1e-5)
