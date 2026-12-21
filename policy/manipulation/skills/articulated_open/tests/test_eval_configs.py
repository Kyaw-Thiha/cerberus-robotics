"""CPU config-load tests for the S20 A5 eval and randomized-drawer configs."""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from policy.manipulation.skills.articulated_open import env_cfg, teacher_env
from policy.manipulation.skills.articulated_open.leg_bridge import (
    BridgeFlags,
    resolve_bridge_flags,
)
from policy.manipulation.skills.articulated_open.staged_reset_buffer import (
    load_teacher_config,
)

_SKILL_DIR = Path(env_cfg.__file__).resolve().parent
FREE_BASE_EVAL = _SKILL_DIR / "eval_free_base.yaml"
RANDOMIZED_DRAWER = _SKILL_DIR / "teacher_randomized_drawer.yaml"
PINNED_TEACHER = _SKILL_DIR / "teacher.yaml"
_BRIDGE_FLAGS = (
    "fix_dcpc_order",
    "dcpc_goal_commanded",
    "leg_rate_50hz",
    "arm_lidar_mask",
    "arm_target_rate_limit",
    "depth_delay",
)


@dataclass
class _FakeActuator:
    joint_velocity_limit: float | None = None


@dataclass
class _FakeRobot:
    actuators: dict = field(default_factory=dict)

    def replace(self, **changes):
        return _FakeRobot(actuators=changes.get("actuators", self.actuators))


def _unconditional_arm_limit_call() -> bool:
    """True when __post_init__ directly calls with_arm_joint_velocity_limit(..., recipe limit)."""
    tree = ast.parse(Path(env_cfg.__file__).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef) or node.name != "__post_init__":
            continue
        for stmt in node.body:
            value = stmt.value if isinstance(stmt, (ast.Assign, ast.AnnAssign)) else None
            if not isinstance(value, ast.Call):
                continue
            if not isinstance(value.func, ast.Name) or value.func.id != "with_arm_joint_velocity_limit":
                continue
            if len(value.args) != 2 or not isinstance(value.args[1], ast.Subscript):
                continue
            sub = value.args[1]
            if (
                isinstance(sub.value, ast.Name)
                and sub.value.id == "recipe"
                and isinstance(sub.slice, ast.Constant)
                and sub.slice.value == "arm_joint_velocity_limit"
            ):
                return True
    return False


def test_free_base_eval_config_loads_with_v2_legs_all_fixes_and_arm_limit():
    cfg = load_teacher_config(FREE_BASE_EVAL)
    recipe = env_cfg.recipe_config(cfg)
    pinned = load_teacher_config(PINNED_TEACHER)
    pinned_recipe = env_cfg.recipe_config(pinned)

    assert recipe["name"] == "lab_free_base_eval"
    assert "free-base" in recipe["label"]
    assert recipe["pin_base"] is False
    assert recipe["arm_joint_velocity_limit"] == pytest.approx(0.3)
    assert recipe["cameras"] is False
    assert recipe["start_open_m"] == pytest.approx(pinned_recipe["start_open_m"])
    assert recipe["drawer_joint_range_m"] == pytest.approx(pinned_recipe["drawer_joint_range_m"])
    assert recipe["handle_distance_m"] == pytest.approx(pinned_recipe["handle_distance_m"])
    assert recipe["switches"] == {name: False for name in env_cfg.SWITCH_NAMES}
    # Same Lab reward recipe: no term, weight, stage or penalty changed from teacher.yaml.
    assert cfg["tasks"] == pinned["tasks"]
    assert cfg["penalties"] == pinned["penalties"]
    assert cfg["staged_reset_buffer"] == pinned["staged_reset_buffer"]
    assert cfg["objects"] == pinned["objects"]

    # Free base builds the v2 leg policy support only when leg_models is supplied.
    plan = teacher_env.leg_support_plan(recipe["pin_base"], "/models/leg_v2")
    assert plan == {
        "leg_bridge": True,
        "mid360": True,
        "jepa_encoder": True,
        "leg_models": "/models/leg_v2",
    }
    assert teacher_env.leg_support_plan(recipe["pin_base"], None)["leg_bridge"] is False

    # All C2 bridge fixes are on by default; legacy only when explicitly requested.
    flags = resolve_bridge_flags(False, None)
    assert isinstance(flags, BridgeFlags)
    assert all(getattr(flags, name) for name in _BRIDGE_FLAGS)
    assert not any(getattr(resolve_bridge_flags(True), name) for name in _BRIDGE_FLAGS)

    # The 0.3 rad/s arm limit is config-driven and applied unconditionally in env_cfg's post-init
    # (pin_base false still gets it); check the wiring and the pure actuator mapping with this value.
    assert _unconditional_arm_limit_call()
    from common.cerberus_description import go2_arx5_spec as spec

    actuators = {f"arx5_{j}": _FakeActuator() for j in spec.ARX5_ARM_JOINTS}
    actuators["base_legs"] = _FakeActuator()
    actuators["arx5_gripper"] = _FakeActuator()
    limited = env_cfg.with_arm_joint_velocity_limit(
        _FakeRobot(actuators=actuators), recipe["arm_joint_velocity_limit"]
    )
    for joint in spec.ARX5_ARM_JOINTS:
        assert limited.actuators[f"arx5_{joint}"].joint_velocity_limit == pytest.approx(0.3)
    assert limited.actuators["base_legs"].joint_velocity_limit is None
    assert limited.actuators["arx5_gripper"].joint_velocity_limit is None


def test_randomized_drawer_config_keeps_lab_recipe_and_declares_randomization():
    cfg = load_teacher_config(RANDOMIZED_DRAWER)
    recipe = env_cfg.recipe_config(cfg)
    pinned = load_teacher_config(PINNED_TEACHER)
    pinned_recipe = env_cfg.recipe_config(pinned)

    assert recipe["name"] == "lab_randomized_drawer"
    assert "randomized drawer" in recipe["label"]
    # Base start-pose jitter needs a free base; all Lab recipe additions stay OFF.
    assert recipe["pin_base"] is False
    assert recipe["arm_joint_velocity_limit"] == pytest.approx(0.3)
    assert recipe["cameras"] is False
    assert recipe["start_open_m"] == pytest.approx(pinned_recipe["start_open_m"])
    assert recipe["drawer_joint_range_m"] == pytest.approx(pinned_recipe["drawer_joint_range_m"])
    assert recipe["handle_distance_m"] == pytest.approx(pinned_recipe["handle_distance_m"])
    assert recipe["switches"] == {name: False for name in env_cfg.SWITCH_NAMES}
    assert recipe["switches"]["start_open_curriculum"] is False
    # No reward changes against the pinned Lab recipe.
    assert cfg["tasks"] == pinned["tasks"]
    assert cfg["penalties"] == pinned["penalties"]
    assert cfg["staged_reset_buffer"] == pinned["staged_reset_buffer"]
    assert cfg["objects"] == pinned["objects"]

    rand = cfg["randomization"]
    assert rand["enabled"] is True
    assert rand["drawer_closed_at_start"] is True
    assert rand["cabinet"]["position_jitter_m"] == pytest.approx(0.05)
    assert rand["cabinet"]["yaw_jitter_deg"] == pytest.approx(10.0)
    base = rand["base_start_pose"]
    assert base["relative_to"] == "drawer_handle"
    assert base["position_jitter_m"] == pytest.approx(0.05)
    assert base["yaw_jitter_deg"] == pytest.approx(10.0)

    assets = rand["drawer_assets"]
    primary = assets["primary"]
    assert primary["asset_id"] == "isaac_lab_cabinet_drawer"
    assert primary["target_joint"] == "drawer_top_joint"
    assert primary["drawer_range_m"] == pytest.approx(0.40)
    assert primary["handle_height_m"] == pytest.approx(0.7272)

    held_out = assets["held_out"]
    assert len(held_out) >= 3
    assert len({entry["asset_id"] for entry in held_out}) == len(held_out)
    assert len({entry["kind"] for entry in held_out}) == len(held_out)
    heights = []
    for entry in held_out:
        assert entry["verdict"] == "candidate_openable"
        assert str(entry["source_usd"]).endswith(".usd")
        assert entry["target_joint"]
        assert entry["drawer_range_m"] > 0.0
        assert entry["handle_height_m"] > 0.0
        assert len(entry["pull_direction_world"]) == 3
        heights.append(entry["handle_height_m"])
    # Handle height is tracked per asset, not one shared constant.
    assert len(set(heights)) == len(heights)
    assert primary["handle_height_m"] not in heights
