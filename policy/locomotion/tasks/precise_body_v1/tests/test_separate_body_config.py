"""Joint vs separate body configs: print every difference and allow only the intended switches."""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import pytest
import yaml

_ROOT = Path(__file__).resolve().parents[1]
_REPO = _ROOT.parents[3]
_WHOLE_BODY_TASK = _REPO / "policy/locomotion/tasks/whole_body_v1"
_PLUGIN_CONFIGS = _REPO / "policy/locomotion/plugins/jeplo_lab3/configs"


def _load():
    spec = importlib.util.spec_from_file_location("_wb_config_for_contrast", _WHOLE_BODY_TASK / "config.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


config = _load()

# Every difference allowed between joint_body_v4 and separate_body_v1 (after extends):
# hidden hand target, hand rewards off, random arm, sampled body commands with tracking rewards.
ALLOWED_TASK_DIFFS: dict[str, object] = {
    "name": "separate_body_v1",
    "switches.hand_goal_seen": False,
    "switches.hand_rewards": False,
    "switches.arm_driver": "random",
    "body_commands.roll_rad": [-0.436332, 0.436332],
    "body_commands.pitch_rad": [-0.436332, 0.436332],
    "body_commands.height_m": [0.2, 0.42],
    "body_commands.resample_interval_s": [3.0, 6.0],
    "body_commands.move_duration_s": 1.0,
    "rewards.body_commands.roll_pitch_std_rad": 0.5,
    "rewards.tables.jeplo_plus_hand.body_roll_pitch_tracking": 1.5,
    "rewards.tables.jeplo_plus_hand.body_height_tracking": -5.0,
    "rewards.tables.jeplo_plus_hand.level_body": 0.0,
}

# On flat robots with hand_goal_seen false and body_commands present, the 3 hidden hand_pos_err
# columns carry [roll, pitch, height - nominal]; hard robots see neutral (0, 0, 0).
ALLOWED_BEHAVIOUR_DIFFS: tuple[str, ...] = (
    "flat-robot body roll/pitch/height commands visible in the 3 hidden hand_pos_err columns; "
    "hard robots neutral (0, 0, 0)",
)

# Training overlays differ only in the name and the task config they point at.
ALLOWED_TRAINING_DIFFS: dict[str, object] = {
    "meta.name": "whole_body_separate_body_v1",
    "task_config": "separate_body_v1",
}

class _Missing:
    def __repr__(self) -> str:
        return "<missing>"


_MISSING = _Missing()


def _flatten(node, prefix: str = "") -> dict[str, object]:
    if isinstance(node, dict):
        out: dict[str, object] = {}
        for key, value in node.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            out.update(_flatten(value, path))
        return out
    return {prefix: node}


def _diff(left: dict, right: dict) -> dict[str, tuple[object, object]]:
    out: dict[str, tuple[object, object]] = {}
    for key in sorted(set(left) | set(right)):
        a = left.get(key, _MISSING)
        b = right.get(key, _MISSING)
        if a != b:
            out[key] = (a, b)
    return out


def test_separate_body_differs_from_joint_body_only_on_the_allowed_list():
    joint = config.load_config("joint_body_v4")
    separate = config.load_config("separate_body_v1")
    diffs = _diff(_flatten(joint), _flatten(separate))
    for key, (old, new) in diffs.items():
        print(f"DIFF {key}: {old!r} -> {new!r}")
    assert diffs, "separate_body_v1 must differ from joint_body_v4"
    unexpected = sorted(set(diffs) - set(ALLOWED_TASK_DIFFS))
    assert not unexpected, f"differences not on the allowed list: {unexpected}"
    for key, (old, new) in diffs.items():
        assert new == ALLOWED_TASK_DIFFS[key], f"{key}: got {new!r}, allowed {ALLOWED_TASK_DIFFS[key]!r}"
    missing = sorted(set(ALLOWED_TASK_DIFFS) - set(diffs))
    assert not missing, f"allowed differences missing from the configs: {missing}"
    # Same code path: network, LiDAR sensor, observations, robot, terrain, disturbances, stages.
    for key in ("ground", "observation", "robot", "targets", "stages", "disturbances"):
        assert separate[key] == joint[key], f"separate body changed {key}"
    # The visible body commands need no config key: they come from hand_goal_seen false + body_commands.
    for line in ALLOWED_BEHAVIOUR_DIFFS:
        print(f"ALLOWED BEHAVIOUR DIFF: {line}")
    assert separate["switches"]["hand_goal_seen"] is False
    assert separate["ground"]["arm_mode"] == joint["ground"]["arm_mode"] == "lock"
    assert "body_commands" in separate and "body_commands" not in joint
    assert separate["switches"]["network"] == joint["switches"]["network"] == "jeplo_cts"
    assert separate["switches"]["terrain_sensor"] == joint["switches"]["terrain_sensor"] == "lidar"
    assert separate["switches"]["warm_start"] == joint["switches"]["warm_start"]
    assert separate["switches"]["reward_table"] == joint["switches"]["reward_table"]


def test_separate_training_config_differs_only_in_name_and_task_config():
    def load_training(name: str) -> dict:
        path = _PLUGIN_CONFIGS / f"whole_body_{name}.yaml"
        with open(path, encoding="utf-8") as handle:
            data = yaml.safe_load(handle)
        if "extends" in data:
            base = load_training(data.pop("extends"))
            data = config.deep_merge(base, data)
        return data

    joint = load_training("joint_body_v4")
    separate = load_training("separate_body_v1")
    diffs = _diff(_flatten(joint), _flatten(separate))
    for key, (old, new) in diffs.items():
        print(f"TRAINING DIFF {key}: {old!r} -> {new!r}")
    unexpected = sorted(set(diffs) - set(ALLOWED_TRAINING_DIFFS))
    assert not unexpected, f"training differences not allowed: {unexpected}"
    for key, (_old, new) in diffs.items():
        assert new == ALLOWED_TRAINING_DIFFS[key]


# ---- separate_body_v2 vs joint_body_v5 and the commanded-height weight --------------------------
ALLOWED_TASK_DIFFS_V2: dict[str, object] = {
    "name": "separate_body_v2",
    "switches.hand_goal_seen": False,
    "switches.hand_rewards": False,
    # Arm moved by policy vs live IK (the IK is the separate-body backend; random keeps leg training
    # without a hand goal; the IK supplies the arm targets directly at eval).
    "switches.arm_driver": "random",
    "body_commands.roll_rad": [-0.436332, 0.436332],
    "body_commands.pitch_rad": [-0.436332, 0.436332],
    "body_commands.height_m": [0.2, 0.42],
    "body_commands.resample_interval_s": [3.0, 6.0],
    "body_commands.move_duration_s": 1.0,
    "rewards.body_height_tracking.cap_m": 0.10,
    "rewards.body_commands.roll_pitch_std_rad": 0.5,
    "rewards.tables.jeplo_plus_hand.body_roll_pitch_tracking": 1.5,
    "rewards.tables.jeplo_plus_hand.body_height_tracking": -245.0,
    "rewards.tables.jeplo_plus_hand.level_body": 0.0,
}

ALLOWED_TRAINING_DIFFS_V2: dict[str, object] = {
    "meta.name": "whole_body_separate_body_v2",
    "task_config": "separate_body_v2",
}


def _check_allowed(joint: dict, separate: dict, allowed_task: dict[str, object], allowed_training: dict[str, object]):
    diffs = _diff(_flatten(joint), _flatten(separate))
    assert diffs, "configs must differ"
    unexpected = sorted(set(diffs) - set(allowed_task))
    assert not unexpected, f"differences not on the allowed list: {unexpected}"
    for key, (_old, new) in diffs.items():
        assert new == allowed_task[key], f"{key}: got {new!r}, allowed {allowed_task[key]!r}"
    missing = sorted(set(allowed_task) - set(diffs))
    assert not missing, f"allowed differences missing from the configs: {missing}"
    # Same for both: robot, observation layout, targets, terrain, disturbances, stages, gravity help.
    for key in ("ground", "observation", "robot", "targets", "stages", "disturbances", "arm_gravity"):
        assert separate.get(key) == joint.get(key), f"separate body changed {key}"
    assert separate["switches"].get("arm_gravity_compensation") == joint["switches"].get("arm_gravity_compensation")
    # Training overlays differ only in name and task config.
    t_joint = _load_training("joint_body_v5")
    t_separate = _load_training("separate_body_v2")
    t_diffs = _diff(_flatten(t_joint), _flatten(t_separate))
    t_unexpected = sorted(set(t_diffs) - set(allowed_training))
    assert not t_unexpected, f"training differences not allowed: {t_unexpected}"
    for key, (_old, new) in t_diffs.items():
        assert new == allowed_training[key]


def _load_training(name: str) -> dict:
    path = _PLUGIN_CONFIGS / f"whole_body_{name}.yaml"
    with open(path, encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if "extends" in data:
        base = _load_training(data.pop("extends"))
        data = config.deep_merge(base, data)
    return data


def test_separate_body_v2_differs_from_joint_body_v5_only_on_the_allowed_list():
    joint = config.load_config("joint_body_v5")
    separate = config.load_config("separate_body_v2")
    _check_allowed(joint, separate, ALLOWED_TASK_DIFFS_V2, ALLOWED_TRAINING_DIFFS_V2)


def test_allowed_difference_check_rejects_any_other_change():
    joint = config.load_config("joint_body_v5")
    separate = config.load_config("separate_body_v2")
    changed = {**separate, "observation": {**separate["observation"], "nominal_base_height_m": 0.39}}
    with pytest.raises(AssertionError, match="not on the allowed list"):
        _check_allowed(joint, changed, ALLOWED_TASK_DIFFS_V2, ALLOWED_TRAINING_DIFFS_V2)
    changed_weight = {
        **separate,
        "rewards": {
            **separate["rewards"],
            "tables": {
                **separate["rewards"]["tables"],
                "jeplo_plus_hand": {
                    **separate["rewards"]["tables"]["jeplo_plus_hand"],
                    "body_height_tracking": -5.0,
                },
            },
        },
    }
    with pytest.raises(AssertionError, match="got -5.0"):
        _check_allowed(joint, changed_weight, ALLOWED_TASK_DIFFS_V2, ALLOWED_TRAINING_DIFFS_V2)


def test_height_weight_costs_7cm_as_much_as_025ms_speed_error():
    v1 = config.load_config("separate_body_v1")
    v2 = config.load_config("separate_body_v2")
    w1 = float(v1["rewards"]["tables"]["jeplo_plus_hand"]["body_height_tracking"])
    w2 = float(v2["rewards"]["tables"]["jeplo_plus_hand"]["body_height_tracking"])
    dt = float(v2["rewards"]["step_dt"])
    steps_per_s = 1.0 / dt
    # Reward per second = weight * rate * step_dt summed over 1/step_dt steps = weight * rate.
    height_cost_7cm = lambda w: -w * (0.07 ** 2)
    # Walking loss of a 0.25 m/s speed error on flat ground: exp term (std 0.5) + narrow term (width 0.25).
    exp_loss = float(v2["rewards"]["tables"]["jeplo_plus_hand"]["track_lin_vel_xy_exp"]) * (
        1.0 - math.exp(-(0.25 ** 2) / (0.5 ** 2))
    )
    narrow = v2["rewards"]["track_lin_vel_xy_narrow"]
    narrow_zero = float(v2["rewards"]["tables"]["jeplo_plus_hand"]["track_lin_vel_xy_narrow"]) * float(narrow["amplitude"])
    narrow_err = narrow_zero * math.exp(-(0.25 ** 2) / (float(narrow["width_mps"]) ** 2))
    walking_loss = exp_loss + (narrow_zero - narrow_err)
    before = height_cost_7cm(w1)
    after = height_cost_7cm(w2)
    assert before == pytest.approx(0.0245, rel=1e-3)
    assert walking_loss == pytest.approx(1.2009424, rel=1e-5)
    assert after == pytest.approx(walking_loss, rel=0.01)
    # The 0.25 m/s speed loss is worth about 49x the v1 height cost; v2 matches it.
    assert walking_loss / before > 40.0
    # The cap bounds the worst-case penalty so falling (0 future reward) never looks better.
    cap = float(v2["rewards"]["body_height_tracking"]["cap_m"])
    assert cap == pytest.approx(0.10)
    assert "body_height_tracking" not in v1["rewards"]
    # Flat-ground reward ceiling per second; capped v2 penalties must stay below it.
    positive_ceiling = 7.45
    for err in (0.0, 0.03, 0.07, 0.10, 0.18):
        capped_cost = -w2 * (min(err, cap) ** 2)
        assert capped_cost <= -w2 * (0.10 ** 2) + 1e-12
        net = positive_ceiling - capped_cost
        assert net > 0.0
        if err == 0.18:
            uncapped_cost = -w2 * (err ** 2)
            assert positive_ceiling - uncapped_cost < 0.0
