"""CPU tests for K11 free-base teacher diagnosis: zero base command and free-mode CSV logging."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from policy.manipulation.skills.articulated_open import env_cfg, teacher_env
from policy.manipulation.skills.articulated_open.eval_teacher import (
    FREE_BASE_STEP_LOG_FIELDS,
    STEP_LOG_FIELDS,
    step_log_fieldnames,
    write_step_log_csv,
)
from policy.manipulation.skills.articulated_open.staged_reset_buffer import (
    load_teacher_config,
)

_SKILL_DIR = Path(env_cfg.__file__).resolve().parent
_SCRIPT = _SKILL_DIR.parents[3] / "scripts" / "eval_teacher.py"


def test_effective_base_velocity_command_holds_zero_for_pinned_and_free_eval():
    raw = [[0.8, -0.2, 0.7], [0.4, 0.3, -0.1]]
    pinned = teacher_env.effective_base_velocity_command(raw, pin_base=True)
    assert pinned.shape == (2, 3) and not pinned.any()
    free_policy = teacher_env.effective_base_velocity_command(
        raw, pin_base=False, hold_base_velocity_zero=False
    )
    # sanitize still applies (stop rule zeros -0.2 / 0.4 / 0.3; angular is kept).
    assert free_policy[0].tolist() == pytest.approx([0.8, 0.0, 0.7])
    assert free_policy[1].tolist() == pytest.approx([0.0, 0.0, -0.1])
    free_eval = teacher_env.effective_base_velocity_command(
        raw, pin_base=False, hold_base_velocity_zero=True
    )
    assert free_eval.shape == (2, 3) and not free_eval.any()
    with pytest.raises(ValueError, match="non-finite"):
        teacher_env.effective_base_velocity_command(
            [[float("nan"), 0.0, 0.0]], pin_base=False, hold_base_velocity_zero=True
        )
    cfg = load_teacher_config(_SKILL_DIR / "eval_free_base.yaml")
    recipe = env_cfg.recipe_config(cfg)
    assert recipe["pin_base"] is False
    held = teacher_env.effective_base_velocity_command(
        [[0.9, 0.9, 0.9]],
        pin_base=recipe["pin_base"],
        hold_base_velocity_zero=True,
    )
    assert not held.any()


def test_free_base_step_log_columns_appended_only_when_base_free(tmp_path):
    row = {
        "env_id": 0,
        "step": 1,
        "arm_joint_1": 0.1,
        "ee_handle_distance": 0.24,
        "opening_fraction": 0.0,
        "gripper_cmd": 0.5,
        "root_x": 1.5,
        "root_y": -0.2,
        "root_z": 0.31,
        "base_tilt_deg": 12.5,
        "cmd_base_vx": 0.0,
        "cmd_base_vy": 0.0,
        "cmd_base_wz": 0.0,
        "fallen": False,
    }
    assert step_log_fieldnames(base_free=False) == STEP_LOG_FIELDS
    assert step_log_fieldnames(base_free=True) == STEP_LOG_FIELDS + FREE_BASE_STEP_LOG_FIELDS
    pinned = write_step_log_csv([row], tmp_path / "pinned.csv", base_free=False)
    free = write_step_log_csv([row], tmp_path / "free.csv", base_free=True)
    with pinned.open(newline="", encoding="utf-8") as fh:
        pinned_rows = list(csv.DictReader(fh))
    with free.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        free_header = list(reader.fieldnames or [])
        free_rows = list(reader)
    assert list(pinned_rows[0].keys()) == list(STEP_LOG_FIELDS)
    assert "root_z" not in pinned_rows[0]
    assert free_header == list(STEP_LOG_FIELDS) + list(FREE_BASE_STEP_LOG_FIELDS)
    assert set(FREE_BASE_STEP_LOG_FIELDS) <= set(free_rows[0])
    assert free_rows[0]["root_z"] == "0.31"
    assert free_rows[0]["base_tilt_deg"] == "12.5"
    assert free_rows[0]["fallen"] == "False"


def test_eval_teacher_wires_zero_base_command_and_free_logging():
    src = _SCRIPT.read_text(encoding="utf-8")
    assert "hold_base_velocity_zero=True" in src
    assert "base_free=base_free" in src
    assert "commanded_base_velocity()" in src
