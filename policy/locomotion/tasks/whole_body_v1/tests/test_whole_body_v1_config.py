"""Config loader, validation and hash tests for whole_body_v1."""

from __future__ import annotations

import copy
import importlib.util
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")  # rewards.py needs it

_ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, _ROOT / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


config = _load("_wbv1_config_under_test", "config.py")
rewards = _load("_wbv1_rewards_for_config", "rewards.py")


def test_loads_both_configs_with_expected_switches():
    v1 = config.load_config("joint_body_v1")
    debug = config.load_config("joint_body_debug")
    assert v1["switches"] == {
        "hand_goal_seen": True,
        "hand_rewards": True,
        "arm_driver": "policy",
        "terrain_sensor": "lidar",
        "network": "jeplo_cts",
        "warm_start": True,
        "reward_table": "jeplo_plus_hand",
    }
    assert debug["switches"] == {
        "hand_goal_seen": True,
        "hand_rewards": True,
        "arm_driver": "policy",
        "terrain_sensor": "none",
        "network": "shared_mlp",
        "warm_start": False,
        "reward_table": "paper",
    }
    assert v1["observation"]["history_length"] == 10
    assert debug["observation"]["history_length"] == 10
    assert config.load_config(_ROOT / "configs" / "joint_body_v1.yaml")["name"] == "joint_body_v1"


def test_every_weighted_term_has_a_head():
    for name in ("joint_body_v1", "joint_body_debug"):
        cfg = config.load_config(name)
        for table, weights in cfg["rewards"]["tables"].items():
            missing = sorted(set(weights) - set(rewards.TERM_HEAD))
            assert not missing, f"{name}/{table}: terms without head {missing}"
            bad_heads = {k: v for k, v in rewards.TERM_HEAD.items() if v not in ("loco", "hand")}
            assert not bad_heads


def test_unknown_keys_rejected_at_top_and_nested():
    cfg = config.load_config("joint_body_v1")
    bad = copy.deepcopy(cfg)
    bad["extra"] = 1
    with pytest.raises(ValueError, match="unknown config key"):
        config.validate_config(bad)
    bad = copy.deepcopy(cfg)
    bad["switches"]["new_switch"] = True
    with pytest.raises(ValueError, match="unknown config key"):
        config.validate_config(bad)
    bad = copy.deepcopy(cfg)
    bad["rewards"]["tables"]["jeplo_plus_hand"]["typo_term"] = 1.0
    with pytest.raises(ValueError, match="unknown config key"):
        config.validate_config(bad)
    bad = copy.deepcopy(cfg)
    bad["rewards"]["tables"]["other"] = {"x": 1.0}
    with pytest.raises(ValueError, match="unknown config key"):
        config.validate_config(bad)
    bad = copy.deepcopy(cfg)
    bad["stages"]["short"]["speed_max_mps"] = "fast"
    with pytest.raises((TypeError, ValueError)):
        config.validate_config(bad)


def test_missing_key_rejected():
    cfg = config.load_config("joint_body_v1")
    del cfg["targets"]["move_duration_s"]
    with pytest.raises(ValueError, match="missing config key"):
        config.validate_config(cfg)


def test_arm_driver_accepts_policy_random_and_replay():
    base = config.load_config("joint_body_v1")
    for driver in ("policy", "random", "replay"):
        cfg = copy.deepcopy(base)
        cfg["switches"]["arm_driver"] = driver
        config.validate_config(cfg)
    bad = copy.deepcopy(base)
    bad["switches"]["arm_driver"] = "teleport"
    with pytest.raises(ValueError, match="arm_driver"):
        config.validate_config(bad)


def test_body_commands_block_and_reward_terms_validated():
    cfg = copy.deepcopy(config.load_config("joint_body_v1"))
    assert "body_commands" not in cfg
    cfg["switches"]["hand_goal_seen"] = False
    cfg["body_commands"] = {
        "roll_rad": [-0.436332, 0.436332],
        "pitch_rad": [-0.436332, 0.436332],
        "height_m": [0.20, 0.42],
        "resample_interval_s": [3.0, 6.0],
        "move_duration_s": 1.0,
    }
    cfg["rewards"]["body_commands"] = {"roll_pitch_std_rad": 0.5}
    cfg["rewards"]["tables"]["jeplo_plus_hand"]["body_roll_pitch_tracking"] = 1.5
    cfg["rewards"]["tables"]["jeplo_plus_hand"]["body_height_tracking"] = -5.0
    config.validate_config(cfg)
    for name, head in (("body_roll_pitch_tracking", "loco"), ("body_height_tracking", "loco")):
        assert rewards.TERM_HEAD[name] == head
    bad = copy.deepcopy(cfg)
    bad["switches"]["hand_goal_seen"] = True
    with pytest.raises(ValueError, match="hand_goal_seen false"):
        config.validate_config(bad)
    bad = copy.deepcopy(cfg)
    bad["body_commands"]["move_duration_s"] = 0.0
    with pytest.raises(ValueError, match="move_duration_s"):
        config.validate_config(bad)
    bad = copy.deepcopy(cfg)
    bad["body_commands"]["roll_rad"] = [0.4, -0.4]
    with pytest.raises(ValueError, match="roll_rad"):
        config.validate_config(bad)
    bad = copy.deepcopy(cfg)
    del bad["rewards"]["body_commands"]
    with pytest.raises(ValueError, match="roll_pitch_std_rad"):
        config.validate_config(bad)
    bad = copy.deepcopy(cfg)
    del bad["body_commands"]
    with pytest.raises(ValueError, match="body_commands"):
        config.validate_config(bad)


def test_config_hash_stable_and_content_sensitive():
    a = config.load_config("joint_body_v1")
    b = config.load_config("joint_body_v1")
    h = config.config_hash(a)
    assert len(h) == 12
    assert h == config.config_hash(b)
    reordered = {k: a[k] for k in reversed(list(a))}
    assert config.config_hash(reordered) == h
    changed = copy.deepcopy(a)
    changed["rewards"]["tables"]["jeplo_plus_hand"]["hand_pose_tracking"] = 2.5
    assert config.config_hash(changed) != h
    assert config.config_hash(config.load_config("joint_body_debug")) != h


def _robot_spec_constants():
    """Load the robot spec module by path and find its constants by suffix."""
    import importlib.util

    desc_dir = _ROOT.parents[3] / "common" / "cerberus_description"
    spec_path = next(desc_dir.glob("*_spec.py"))
    spec = importlib.util.spec_from_file_location("_wbv1_robot_spec_for_test", spec_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    by_suffix = {name: value for name, value in vars(module).items() if name.isupper()}
    arm_joints = next(value for name, value in by_suffix.items() if name.endswith("_ARM_JOINTS"))
    joint_limits = next(value for name, value in by_suffix.items() if name.endswith("_JOINT_LIMITS_RAD"))
    stowed = next(value for name, value in by_suffix.items() if name.endswith("_STOWED_JOINT_POS"))
    return arm_joints, joint_limits, stowed


def test_arm_soft_limits_inside_robot_spec_and_contain_pose_set_and_stowed():
    arm_joints, joint_limits, stowed_pos = _robot_spec_constants()

    # The pose-set sampling ranges come from the arm-aware configs (v2 narrowed ranges,
    # v2.1 jump ranges): every sampled reachable pose lies inside them.
    arm_cfg_dir = _ROOT.parent / "arm_aware_v2" / "configs"
    pose_set_ranges = [
        config.yaml.safe_load((arm_cfg_dir / "arm_aware_v2.yaml").read_text())["reachable_pose_set"][
            "narrowed_joint_ranges"
        ],
        config.yaml.safe_load((arm_cfg_dir / "arm_aware_v2_1.yaml").read_text())["joint_target_jumps"][
            "joint_ranges_rad"
        ],
    ]
    for name in ("joint_body_v1", "joint_body_debug"):
        limits = config.load_config(name)["robot"]["arm_soft_limits"]
        offsets = config.load_config(name)["robot"]["arm_offset"]
        for joint in arm_joints:
            cfg_lo, cfg_hi = (float(v) for v in limits[joint])
            spec_lo, spec_hi = joint_limits[joint]
            assert cfg_lo >= spec_lo and cfg_hi <= spec_hi, f"{name}.{joint} outside robot range"
            for ranges in pose_set_ranges:
                pose_lo, pose_hi = (float(v) for v in ranges[joint])
                assert cfg_lo <= pose_lo + 1e-9 and cfg_hi >= pose_hi - 1e-9, (
                    f"{name}.{joint} cuts the pose-set range"
                )
            assert cfg_lo <= stowed_pos[joint] <= cfg_hi
            assert cfg_lo <= offsets[joint] <= cfg_hi


def test_body_command_reward_terms_and_rates():
    import torch

    cfg = copy.deepcopy(config.load_config("joint_body_v1"))
    cfg["switches"]["hand_goal_seen"] = False
    cfg["body_commands"] = {
        "roll_rad": [-0.436332, 0.436332],
        "pitch_rad": [-0.436332, 0.436332],
        "height_m": [0.20, 0.42],
        "resample_interval_s": [3.0, 6.0],
        "move_duration_s": 1.0,
    }
    cfg["rewards"]["body_commands"] = {"roll_pitch_std_rad": 0.5}
    n = 4
    inputs = {
        "standing": torch.tensor([True, False, True, False]),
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
        "base_roll": torch.tensor([0.1, -0.2, 0.0, 0.3]),
        "base_pitch": torch.tensor([0.05, 0.1, -0.1, 0.0]),
        "base_height": torch.tensor([0.38, 0.30, 0.42, 0.25]),
        "command_roll": torch.tensor([0.0, -0.1, 0.1, 0.2]),
        "command_pitch": torch.tensor([0.0, 0.2, -0.05, 0.0]),
        "command_height": torch.tensor([0.38, 0.32, 0.40, 0.28]),
    }
    rates = rewards.added_reward_rates(inputs, cfg)
    expected_rp = torch.exp(
        -(
            torch.square(inputs["base_roll"] - inputs["command_roll"])
            + torch.square(inputs["base_pitch"] - inputs["command_pitch"])
        )
        / (0.5 * 0.5)
    )
    expected_h = torch.square(inputs["base_height"] - inputs["command_height"])
    assert torch.allclose(rates["body_roll_pitch_tracking"], expected_rp)
    assert torch.allclose(rates["body_height_tracking"], expected_h)
