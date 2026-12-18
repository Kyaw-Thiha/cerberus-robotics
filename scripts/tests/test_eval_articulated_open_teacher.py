"""CPU tests for the articulated_open teacher eval script pure helpers/preflight (no Isaac Lab)."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pytest


def _mod():
    scripts_dir = str(Path(__file__).resolve().parents[1])
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    return importlib.import_module("eval_articulated_open_teacher")


def _fake_models(tmp_path):
    d = tmp_path / "leg"
    d.mkdir()
    (d / "policy.onnx").write_bytes(b"x")
    (d / "sensor_estimator.onnx").write_bytes(b"x")
    return d


def test_eval_script_has_no_box_absolute_path():
    mod = _mod()
    text = Path(mod.__file__).read_text(encoding="utf-8")
    assert "/workspace/cerberus" not in text


def test_validate_args_and_preflight(tmp_path):
    mod = _mod()
    parser = mod.build_parser()
    models = _fake_models(tmp_path)
    ckpt = tmp_path / "model_9.pt"
    ckpt.write_bytes(b"x")
    args = parser.parse_args(
        ["--checkpoint", str(ckpt), "--out", str(tmp_path / "eval.json"),
         "--leg_models", str(models)]
    )
    mod.validate_args(args)
    mod.preflight_eval(args)

    with pytest.raises(ValueError, match="num_envs"):
        mod.validate_args(parser.parse_args(["--checkpoint", str(ckpt), "--out", "x", "--num_envs", "0"]))
    with pytest.raises(ValueError, match="max_steps"):
        mod.validate_args(parser.parse_args(["--checkpoint", str(ckpt), "--out", "x", "--max_steps", "0"]))
    with pytest.raises(SystemExit, match="leg_models"):
        mod.preflight_eval(
            parser.parse_args(["--checkpoint", str(ckpt), "--out", "x", "--leg_models", str(tmp_path / "missing")])
        )
    with pytest.raises(SystemExit, match="checkpoint"):
        mod.preflight_eval(
            parser.parse_args(["--checkpoint", str(tmp_path / "missing.pt"), "--out", "x", "--leg_models", str(models)])
        )


def test_build_eval_extra_wilson_and_fractions():
    mod = _mod()
    extra = mod.build_eval_extra(
        checkpoint="ckpt.pt",
        num_envs=256,
        epochs={
            "episodes_completed": 256,
            "successes_33": 0,
            "reached_75_episodes": 0,
            "episode_max_fractions": [0.25, 0.25],
            "episode_max_held_s": [0.0, 0.0],
        },
        nsteps=600,
        ee_frac_sum=60.0,
        grasp_frac_sum=30.0,
        stochastic=False,
    )
    assert extra["deterministic"] is True and extra["policy_stochastic"] is False
    assert extra["wilson95_success_33"][0] == 0.0
    assert 0.0 < extra["wilson95_success_33"][1] < 0.02
    assert extra["ee_at_handle_step_fraction"] == pytest.approx(0.1)
    assert extra["grasp_acquired_step_fraction"] == pytest.approx(0.05)
    assert extra["episode_max_fractions"] == [0.25, 0.25]
