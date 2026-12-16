"""CPU tests for the pure training-log comparison/sanity helper (Box A step 3)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

_PATH = Path(__file__).resolve().parents[1] / "repro_compare.py"
_spec = importlib.util.spec_from_file_location("_repro_compare_under_test", _PATH)
rc = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = rc
_spec.loader.exec_module(rc)


def _curve(reward, episode, tracking=None, start=0):
    metrics = {
        "Train/mean_teacher_reward": list(reward),
        "Train/mean_teacher_episode_length": list(episode),
    }
    if tracking is not None:
        metrics["Train/mean_episode_length"] = list(tracking)
    iterations = [float(start + i) for i in range(len(reward))]
    return {"iterations": iterations, "metrics": metrics}


def test_load_json_metrics_columns_and_sanity_rising():
    path = Path("/tmp/_ignored.json")
    data = {
        "iteration": [0, 1, 2, 3],
        "Train/mean_teacher_reward": [1.0, 2.0, 3.0, 4.0],
        "Train/mean_teacher_episode_length": [10, 20, 30, 40],
        "tracking_error": [0.5, 0.4, 0.3, 0.2],
    }
    path.write_text(json.dumps(data), encoding="utf-8")
    try:
        curve = rc.load_training_curve(path)
    finally:
        path.unlink(missing_ok=True)
    report = rc.sanity_check(curve)
    assert report["pass"] is True
    checks = report["checks"]
    assert checks["no_nans"]["pass"] is True
    assert checks["reward_rising"]["direction"] == "rising"
    assert checks["episode_length_rising"]["direction"] == "rising"
    assert checks["tracking_error_falling"]["direction"] == "falling"


def test_sanity_fails_on_nan_and_falling_reward():
    curve = _curve([4.0, 3.0, float("nan"), 2.0], [10, 20, 30, 40], tracking=[0.4, 0.3, 0.2, 0.1])
    report = rc.sanity_check(curve)
    assert report["pass"] is False
    assert report["checks"]["no_nans"]["pass"] is False
    assert report["checks"]["reward_rising"]["direction"] == "falling"


def test_sanity_tracking_reward_proxy_and_missing_tracking():
    curve = _curve([1, 2, 3], [5, 6, 7])
    curve["metrics"]["Episode_Reward/track_lin_vel_xy_exp"] = [0.1, 0.2, 0.4]
    report = rc.sanity_check(curve)
    assert report["checks"]["tracking_error_falling"]["source"] == "tracking_reward_proxy"
    assert report["pass"] is True

    curve2 = _curve([1, 2, 3], [5, 6, 7])
    report2 = rc.sanity_check(curve2)
    assert report2["checks"]["tracking_error_falling"]["status"] == "not_available"
    assert report2["pass"] is True


def test_compare_to_reference_nearest_iteration_and_delta():
    current = {
        "iterations": [0.0, 10.0, 20.0],
        "metrics": {"Train/mean_reward": [1.0, 3.0, 5.0], "only_current": [1, 2, 3]},
    }
    reference = {
        "iterations": [0.0, 10.0, 20.0],
        "metrics": {"Train/mean_reward": [2.0, 4.0, 6.0], "only_reference": [1, 2, 3]},
    }
    comparison = rc.compare_to_reference(current, reference, 11.0)
    row = comparison["rows"]["Train/mean_reward"]
    assert row["current"]["nearest_iteration"] == 10.0
    assert row["reference"]["nearest_iteration"] == 10.0
    assert row["delta"] == pytest.approx(-1.0)
    assert row["relative_delta"] == pytest.approx(-0.25)
    assert comparison["missing_in_current"] == ["only_reference"]
    assert comparison["missing_in_reference"] == ["only_current"]


def test_load_csv_and_cli(tmp_path):
    csv_path = tmp_path / "curve.csv"
    csv_path.write_text(
        "step,Train/mean_reward,Train/mean_episode_length\n"
        "0,1.0,5\n1,2.0,6\n2,3.0,7\n",
        encoding="utf-8",
    )
    out = tmp_path / "report.json"
    assert rc.main(["--current", str(csv_path), "--out", str(out)]) == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["sanity"]["pass"] is True
    assert report["sanity"]["iterations"]["count"] == 3
    assert rc.load_training_curve(csv_path)["metrics"]["Train/mean_reward"] == [1.0, 2.0, 3.0]
