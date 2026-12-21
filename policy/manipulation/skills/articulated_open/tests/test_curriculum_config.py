"""CPU tests for the teacher.yaml lab recipe block and its independent switches."""

from __future__ import annotations

import pytest

from policy.manipulation.skills.articulated_open import env_cfg


def test_committed_teacher_yaml_is_lab_baseline_with_all_switches_off():
    cfg = env_cfg.recipe_config()
    assert cfg["name"] == "lab"
    assert cfg["label"] == "LAB baseline"
    assert cfg["pin_base"] is True
    assert cfg["start_open_m"] == pytest.approx(0.10)
    assert cfg["drawer_joint_range_m"] == pytest.approx(0.40)
    assert cfg["handle_distance_m"] == pytest.approx(0.10)
    assert cfg["arm_joint_velocity_limit"] == pytest.approx(0.3)
    assert cfg["cameras"] is False
    assert cfg["switches"] == {name: False for name in env_cfg.SWITCH_NAMES}
    from policy.manipulation.skills.articulated_open.staged_reset_buffer import (
        DEFAULT_TEACHER_CONFIG,
    )

    text = DEFAULT_TEACHER_CONFIG.read_text(encoding="utf-8")
    assert "recipe:" in text and "switches:" in text
    assert "\ncurriculum:" not in text


def test_missing_recipe_block_defaults_to_lab_baseline():
    cfg = env_cfg.recipe_config({})
    assert cfg["name"] == "lab"
    assert cfg["label"] == "LAB baseline"
    assert cfg["pin_base"] is True
    assert cfg["arm_joint_velocity_limit"] == pytest.approx(0.3)
    assert cfg["cameras"] is False
    assert cfg["switches"] == {name: False for name in env_cfg.SWITCH_NAMES}


def test_each_switch_is_independent_and_off_by_default():
    for name in env_cfg.SWITCH_NAMES:
        cfg = env_cfg.recipe_config({"recipe": {"switches": {name: True}}})
        assert cfg["switches"][name] is True
        assert sum(cfg["switches"].values()) == 1
        assert cfg["label"].endswith(f"+ {name}")


def test_custom_recipe_overrides_and_validation():
    cfg = env_cfg.recipe_config(
        {
            "recipe": {
                "name": "custom",
                "label": "my variant",
                "pin_base": False,
                "start_open_m": 0.05,
                "drawer_joint_range_m": 0.5,
                "handle_distance_m": 0.03,
                "arm_joint_velocity_limit": 0.5,
                "cameras": True,
                "switches": {"stage_gating": True, "push_or_hook": True},
            }
        }
    )
    assert cfg["pin_base"] is False
    assert cfg["start_open_m"] == pytest.approx(0.05)
    assert cfg["handle_distance_m"] == pytest.approx(0.03)
    assert cfg["arm_joint_velocity_limit"] == pytest.approx(0.5)
    assert cfg["cameras"] is True
    assert cfg["switches"]["stage_gating"] is True
    assert cfg["switches"]["push_or_hook"] is True
    assert cfg["label"] == "my variant + stage_gating,push_or_hook"

    with pytest.raises(ValueError, match="unknown keys"):
        env_cfg.recipe_config({"recipe": {"bogus": 1}})
    with pytest.raises(ValueError, match="mapping"):
        env_cfg.recipe_config({"recipe": [1, 2]})
    with pytest.raises(ValueError, match="pin_base"):
        env_cfg.recipe_config({"recipe": {"pin_base": "yes"}})
    with pytest.raises(ValueError, match="unknown switches"):
        env_cfg.recipe_config({"recipe": {"switches": {"nope": True}}})
    with pytest.raises(ValueError, match="boolean"):
        env_cfg.recipe_config({"recipe": {"switches": {"stage_gating": 1}}})
    with pytest.raises(ValueError, match="switches"):
        env_cfg.recipe_config({"recipe": {"switches": []}})
    with pytest.raises(ValueError, match="non-empty string"):
        env_cfg.recipe_config({"recipe": {"label": "  "}})
    with pytest.raises(ValueError, match="handle_distance_m"):
        env_cfg.recipe_config({"recipe": {"handle_distance_m": 0.0}})
    with pytest.raises(ValueError, match="drawer_joint_range_m"):
        env_cfg.recipe_config({"recipe": {"drawer_joint_range_m": 0.0}})
    with pytest.raises(ValueError, match="start_open_m"):
        env_cfg.recipe_config({"recipe": {"start_open_m": -0.1}})
    with pytest.raises(ValueError, match="open_threshold"):
        env_cfg.recipe_config({"recipe": {"start_open_m": 0.14}})
    for bad in (0.0, -0.3, float("nan"), True, "0.3"):
        with pytest.raises(ValueError, match="arm_joint_velocity_limit"):
            env_cfg.recipe_config({"recipe": {"arm_joint_velocity_limit": bad}})
    for bad in (1, "true", None, []):
        with pytest.raises(ValueError, match="cameras"):
            env_cfg.recipe_config({"recipe": {"cameras": bad}})
