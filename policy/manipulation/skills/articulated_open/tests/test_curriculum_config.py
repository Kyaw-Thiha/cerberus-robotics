"""CPU tests for the teacher.yaml curriculum block (arm-only / easier labelled curriculum options)."""

from __future__ import annotations

import pytest

from policy.manipulation.skills.articulated_open import env_cfg


def test_committed_teacher_yaml_curriculum_is_labelled_easier():
    cfg = env_cfg.curriculum_config()
    assert cfg["label"].startswith("EASIER_LABELLED_CURRICULUM")
    assert cfg["arm_only_fixed_base"] is True
    assert cfg["drawer_init_fraction"] == pytest.approx(0.25)
    assert cfg["handle_distance_m"] == pytest.approx(0.03)
    assert cfg["push_or_hook_allowed"] is True
    from policy.manipulation.skills.articulated_open.staged_reset_buffer import (
        DEFAULT_TEACHER_CONFIG,
    )

    text = DEFAULT_TEACHER_CONFIG.read_text(encoding="utf-8")
    assert "arm_only_fixed_base" in text and "EASIER_LABELLED_CURRICULUM" in text


def test_missing_block_defaults_to_standard_task():
    cfg = env_cfg.curriculum_config({})
    assert cfg["label"] == "standard"
    assert cfg["arm_only_fixed_base"] is False
    assert cfg["drawer_init_fraction"] == 0.0
    assert cfg["handle_distance_m"] == pytest.approx(env_cfg.HANDLE_DISTANCE_M)
    assert cfg["push_or_hook_allowed"] is False


def test_custom_curriculum_overrides_and_validation():
    cfg = env_cfg.curriculum_config(
        {
            "curriculum": {
                "label": "my easier label",
                "arm_only_fixed_base": False,
                "drawer_init_fraction": 0.1,
                "drawer_joint_range_m": 0.5,
                "handle_distance_m": 0.05,
                "push_or_hook_allowed": False,
            }
        }
    )
    assert cfg == {
        "label": "my easier label",
        "arm_only_fixed_base": False,
        "drawer_init_fraction": 0.1,
        "drawer_joint_range_m": 0.5,
        "handle_distance_m": 0.05,
        "push_or_hook_allowed": False,
    }
    # fraction must stay below the 33% open threshold (start condition)
    with pytest.raises(ValueError, match="open_threshold"):
        env_cfg.curriculum_config({"curriculum": {"drawer_init_fraction": 0.33}})
    with pytest.raises(ValueError, match="boolean"):
        env_cfg.curriculum_config({"curriculum": {"arm_only_fixed_base": "yes"}})
    with pytest.raises(ValueError, match="mapping"):
        env_cfg.curriculum_config({"curriculum": [1, 2]})
    with pytest.raises(ValueError, match="label"):
        env_cfg.curriculum_config({"curriculum": {"label": "  "}})
    with pytest.raises(ValueError, match="handle_distance_m"):
        env_cfg.curriculum_config({"curriculum": {"handle_distance_m": 0.0}})
    with pytest.raises(ValueError, match="finite number"):
        env_cfg.curriculum_config({"curriculum": {"drawer_joint_range_m": float("nan")}})
