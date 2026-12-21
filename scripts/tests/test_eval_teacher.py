"""CPU tests for scripts/eval_teacher.py and the pure eval_teacher helpers (no Isaac Lab)."""

from __future__ import annotations

import csv
import importlib
import sys
from pathlib import Path

import pytest


def _mod():
    scripts_dir = str(Path(__file__).resolve().parents[1])
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    return importlib.import_module("eval_teacher")


def _helpers():
    from policy.manipulation.skills.articulated_open import eval_teacher as helpers

    return helpers


def _fake_models(tmp_path):
    d = tmp_path / "leg"
    d.mkdir()
    (d / "policy.onnx").write_bytes(b"x")
    (d / "sensor_estimator.onnx").write_bytes(b"x")
    return d


def test_validate_args_and_preflight(tmp_path):
    mod = _mod()
    parser = mod.build_parser()
    ckpt = tmp_path / "model_9.pt"
    ckpt.write_bytes(b"x")
    args = parser.parse_args(
        ["--checkpoint", str(ckpt), "--out_dir", str(tmp_path / "eval"), "--no_video"]
    )
    mod.validate_args(args)
    mod.preflight_eval(args)  # pinned-base lab recipe needs no leg models
    with pytest.raises(ValueError, match="num_envs"):
        mod.validate_args(parser.parse_args(["--checkpoint", str(ckpt), "--out_dir", "x", "--num_envs", "0"]))
    with pytest.raises(ValueError, match="steps"):
        mod.validate_args(parser.parse_args(["--checkpoint", str(ckpt), "--out_dir", "x", "--steps", "0"]))
    with pytest.raises(SystemExit, match="checkpoint"):
        mod.preflight_eval(
            parser.parse_args(["--checkpoint", str(tmp_path / "missing.pt"), "--out_dir", "x", "--no_video"])
        )


def test_checkpoint_rule_last_and_best_in_final_window_not_cumulative():
    helpers = _helpers()
    scores = {100: 0.10, 200: 0.20, 300: 0.90, 400: 0.30, 500: 0.40}
    ckpts = [0, 100, 200, 300, 400, 500]
    sel = helpers.select_checkpoints(scores, ckpts, final_window_frac=0.2)
    # latest iteration = 500; final window starts at 400 -> 0.90 at epoch 300 is outside the window
    assert sel["final_window"]["start_iteration"] == pytest.approx(400.0)
    assert sel["last_iteration"] == 500
    assert sel["best_final_window_iteration"] == 500
    assert sel["best_score"] == pytest.approx(0.40)
    assert "never cumulative mean" in sel["rule"]

    scores2 = {100: 0.10, 300: 0.9, 400: 0.5, 500: 0.4}
    sel2 = helpers.select_checkpoints(scores2, ckpts, final_window_frac=0.2)
    assert sel2["best_final_window_iteration"] == 400
    assert sel2["last_iteration"] == 500

    empty = helpers.select_checkpoints({}, [])
    assert empty["last_iteration"] is None and empty["best_final_window_iteration"] is None
    with pytest.raises(ValueError, match="final_window_frac"):
        helpers.select_checkpoints({}, ckpts, final_window_frac=0.0)


def test_training_curve_csv_every_10_iterations(tmp_path):
    helpers = _helpers()
    scalars = {
        "Episode_Termination/time_out": [(0, 1.0), (5, 0.9), (10, 0.8), (20, 0.7)],
        "Episode_Reward/approach_ee_handle": [(0, 0.1), (10, 0.2), (20, 0.3)],
        "Train/mean_episode_length": [(0, 100.0), (10, 120.0), (20, 140.0)],
        "Policy/mean_std": [(0, 1.0), (10, 0.9), (20, 0.8)],
        "Loss/value_function": [(0, 0.5), (10, 0.4)],  # not a requested curve
    }
    out = helpers.write_training_curves_csv(scalars, tmp_path / "curves.csv", every=10)
    with open(out, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert [r["iteration"] for r in rows] == ["0", "10", "20"]
    assert rows[1]["Episode_Termination/time_out"] == "0.8"
    assert rows[2]["Episode_Reward/approach_ee_handle"] == "0.3"
    assert rows[2]["Train/mean_episode_length"] == "140.0"
    assert rows[2]["Policy/mean_std"] == "0.8"
    assert "Loss/value_function" not in rows[0]
    assert helpers.is_training_curve_tag("Episode_Termination/success") is True
    assert helpers.is_training_curve_tag("Loss/actor") is False


def test_build_eval_report_fields_and_closed_start():
    helpers = _helpers()
    report = helpers.build_eval_report(
        mode="deterministic",
        checkpoint="model_9.pt",
        tracker_snapshot={
            "episodes_completed": 256,
            "successes_33": 0,
            "success_rate_33": 0.0,
            "reached_75_episodes": 0,
            "success_rate_75": 0.0,
            "open_threshold": 0.33,
            "hold_time_s": 1.0,
            "per_stage_reach_rate": {"approach_handle": 1.0},
            "mean_max_joint_fraction": 0.0,
        },
        num_envs=256,
        steps=600,
        seed=42,
        initial_opening_fraction=0.0,
        mean_opened_fraction=0.0,
        mean_episode_max_fraction=0.0,
        ee_at_handle_step_fraction=0.0,
        final_ee_handle_distance=0.27,
        per_term_reward_means={"approach_ee_handle": 0.1},
    )
    assert report["status"] == "MEASURED_EVAL" and report["deterministic"] is True
    assert report["closed_drawer_start"] is True
    assert report["predicate_33"]["reached_and_held_1s"] == 0
    assert report["predicate_33"]["success_rate_33"] == 0.0
    assert report["mean_opened_fraction"] == 0.0
    assert report["ee_at_handle_step_fraction"] == 0.0
    assert report["final_ee_handle_distance"] == 0.27
    assert report["per_term_reward_means"] == {"approach_ee_handle": 0.1}
    open_start = helpers.build_eval_report(
        mode="stochastic", checkpoint="c.pt", tracker_snapshot={}, num_envs=1, steps=1, seed=0,
        initial_opening_fraction=0.25, mean_opened_fraction=0.0, mean_episode_max_fraction=0.0,
        ee_at_handle_step_fraction=0.0, final_ee_handle_distance=0.0, per_term_reward_means={},
    )
    assert open_start["closed_drawer_start"] is False


def test_step_log_csv_columns(tmp_path):
    helpers = _helpers()
    rows = [
        {
            "env_id": 0, "step": 1, "arm_joint_1": 0.1, "arm_joint_2": 0.2,
            "arm_joint_3": 0.3, "arm_joint_4": 0.4, "arm_joint_5": 0.5,
            "arm_joint_6": 0.6, "ee_handle_distance": 0.27, "opening_fraction": 0.0,
            "opening_m": 0.0, "gripper_cmd": -1.0,
        }
    ]
    out = helpers.write_step_log_csv(rows, tmp_path / "log.csv")
    with open(out, encoding="utf-8") as fh:
        got = list(csv.DictReader(fh))
    assert list(got[0]) == list(helpers.STEP_LOG_FIELDS)
    assert got[0]["gripper_cmd"] == "-1.0"


def test_read_tb_scalars_skips_missing_tensorboard(monkeypatch, tmp_path):
    mod = _mod()

    def _boom(*args, **kwargs):
        raise ImportError("no tensorboard")

    monkeypatch.setitem(sys.modules, "tensorboard.backend.event_processing.event_accumulator", None)
    assert mod._read_tb_scalars(tmp_path) == {}


def test_eval_script_covers_required_outputs():
    text = Path(_mod().__file__).read_text(encoding="utf-8")
    assert "--checkpoint" in text and "--no_video" in text
    assert "deterministic" in text and "stochastic" in text
    assert "training_curves_every10.csv" in text
    assert "episode_log_" in text and "LOGGED_ENVS = 3" in text
    assert "select_checkpoints" in text
