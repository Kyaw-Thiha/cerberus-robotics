"""Joint vs separate body configs: print every difference and allow only the intended switches."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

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

# Every difference allowed between joint_body_v3 and separate_body_v1 (after extends):
# the hand target is hidden, hand rewards are off, the arm moves on its own, and body
# roll/pitch/height commands are sampled with tracking rewards (design doc 6.3).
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

# Behavioural difference allowed along with the config diff: on flat robots, when hand_goal_seen is
# false and body_commands is present, the env shows [roll, pitch, height - nominal] in the 3 hidden
# hand_pos_err observation columns (same 77-D frame). Hard robots see neutral (0, 0, 0) columns.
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
    joint = config.load_config("joint_body_v3")
    separate = config.load_config("separate_body_v1")
    diffs = _diff(_flatten(joint), _flatten(separate))
    for key, (old, new) in diffs.items():
        print(f"DIFF {key}: {old!r} -> {new!r}")
    assert diffs, "separate_body_v1 must differ from joint_body_v3"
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

    joint = load_training("joint_body_v3")
    separate = load_training("separate_body_v1")
    diffs = _diff(_flatten(joint), _flatten(separate))
    for key, (old, new) in diffs.items():
        print(f"TRAINING DIFF {key}: {old!r} -> {new!r}")
    unexpected = sorted(set(diffs) - set(ALLOWED_TRAINING_DIFFS))
    assert not unexpected, f"training differences not allowed: {unexpected}"
    for key, (_old, new) in diffs.items():
        assert new == ALLOWED_TRAINING_DIFFS[key]
