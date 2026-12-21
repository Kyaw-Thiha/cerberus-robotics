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


class _BatchCheckingEncoder:
    """Fake ONNX estimator that fails unless every input has batch size 1."""

    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def run(self, _outputs, feed):
        import numpy as np

        assert set(feed) == {"prop_hist", "depth_stack", "hidden_in"}
        for name, value in feed.items():
            assert value.shape[0] == 1, f"{name} batch dim got {value.shape[0]}, expected 1"
        self.calls.append({k: np.array(v, copy=True) for k, v in feed.items()})
        return [np.zeros((1, 8), dtype=np.float32), np.zeros((1, 8), dtype=np.float32)]


def test_leg_encoder_feed_slices_full_batches_for_nonprefix_est_ids():
    import numpy as np

    n = 8
    hist = np.arange(n * 4 * 3, dtype=np.float32).reshape(n, 12)
    depth_stack = np.arange(n * 2 * 2 * 2, dtype=np.float32).reshape(n, 2, 2, 2)
    hidden = np.arange(n * 2, dtype=np.float32).reshape(n, 2)
    # Student free-base eval resets individual slots; estimator ids can be a later suffix.
    est_ids = np.array([2, 5, 7], dtype=np.int64)
    # Reproduce the crash: subsetting depth_stack by est_ids and then slicing by env id 5 is empty.
    ds_est = depth_stack[est_ids]
    assert ds_est[5:6].shape[0] == 0

    encoder = _BatchCheckingEncoder()
    for env_id in est_ids.tolist():
        feed = teacher_env.leg_encoder_feed(hist, depth_stack, hidden, env_id)
        out = encoder.run(None, feed)
        assert out[0].shape == (1, 8) and out[1].shape == (1, 8)
    assert len(encoder.calls) == 3
    for env_id, call in zip(est_ids.tolist(), encoder.calls, strict=True):
        assert call["prop_hist"].shape == (1, 12)
        assert call["depth_stack"].shape == (1, 2, 2, 2)
        assert call["hidden_in"].shape == (1, 2)
        np.testing.assert_array_equal(call["prop_hist"][0], hist[env_id])
        np.testing.assert_array_equal(call["depth_stack"][0], depth_stack[env_id])
        np.testing.assert_array_equal(call["hidden_in"][0], hidden[env_id])


def test_free_base_obs_mode_recipe_key_default_and_validation():
    assert env_cfg.recipe_config()["free_base_obs_mode"] == "raw"
    cfg = env_cfg.recipe_config(
        {"recipe": {"pin_base": False, "free_base_obs_mode": "pinned_distribution"}}
    )
    assert cfg["pin_base"] is False
    assert cfg["free_base_obs_mode"] == "pinned_distribution"
    for bad in ("bogus", 1, None):
        with pytest.raises(ValueError, match="free_base_obs_mode"):
            env_cfg.recipe_config({"recipe": {"free_base_obs_mode": bad}})


def test_pinned_distribution_policy_obs_zeroes_only_base_and_leg_blocks():
    import numpy as np

    obs = np.arange(2 * 83, dtype=np.float32).reshape(2, 83)
    legs = tuple(range(12))
    out = teacher_env.pinned_distribution_policy_obs(obs, legs, num_joints=20)
    assert out.shape == (2, 83)
    assert np.all(out[:, 0:6] == 0.0)
    assert np.all(out[:, 6:9] == np.array([0.0, 0.0, -1.0], dtype=np.float32))
    # Leg entries of joint_pos (12 + leg id) and joint_vel (12 + 20 + leg id) are zeroed.
    assert np.all(out[:, 12:24] == 0.0)
    assert np.all(out[:, 32:44] == 0.0)
    # Arm joint_pos/joint_vel, action, ee and cabinet observations stay untouched.
    kept = list(range(24, 32)) + list(range(44, 52)) + list(range(52, 83))
    assert np.array_equal(out[:, kept], obs[:, kept])
    # velocity_commands block untouched (held zero separately by eval).
    assert np.array_equal(out[:, 9:12], obs[:, 9:12])
    # Source is not mutated.
    assert obs[0, 12] != 0.0
    with pytest.raises(ValueError, match="12 Go2 leg indices"):
        teacher_env.pinned_distribution_policy_obs(obs, legs[:11], num_joints=20)
    with pytest.raises(ValueError, match="policy observation"):
        teacher_env.pinned_distribution_policy_obs(obs[:, :80], legs, num_joints=20)
