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


def test_tfevents_ragged_rsl_rl_5p5_1_shape_has_no_padding_nans(tmp_path):
    """Regression for rsl-rl 5.5.1 ragged tfevents: episode length appears late, /time tags use seconds."""
    pytest.importorskip("torch")
    from torch.utils.tensorboard import SummaryWriter

    log_dir = tmp_path / "run"
    writer = SummaryWriter(log_dir=str(log_dir))
    for i in range(5):
        writer.add_scalar("Train/mean_teacher_reward", 1.0 + 0.1 * i, i)
        writer.add_scalar("Loss/surrogate", 2.0 - 0.1 * i, i)
        writer.add_scalar("Perf/collection_time", 0.5, i)
        writer.add_scalar("Train/mean_teacher_reward/time", 100.0 + i, 1000 + i * 37)
    for i in range(2, 5):  # ragged: only present once rewbuffer is non-empty
        writer.add_scalar("Train/mean_teacher_episode_length", 10.0 + i, i)
    writer.flush()
    writer.close()
    events = sorted(log_dir.glob("events.out.tfevents*"))
    assert events
    curve = rc.load_training_curve(events[0])
    report = rc.sanity_check(curve)
    assert report["pass"] is True
    no_nans = report["checks"]["no_nans"]
    assert no_nans["pass"] is True
    assert no_nans["nonfinite_values"] == 0
    # 5 reward + 5 loss + 5 perf + 3 episode length = 18 real values; /time tags are excluded
    assert no_nans["total_values"] == 18
    assert "Train/mean_teacher_reward/time" not in curve["metrics"]
    assert "Train/mean_teacher_reward" in curve["metrics"]
    # A genuinely NaN event value is still counted.
    log_dir2 = tmp_path / "run_nan"
    writer2 = SummaryWriter(log_dir=str(log_dir2))
    for i in range(3):
        writer2.add_scalar("Train/mean_teacher_reward", 1.0 + i, i)
        writer2.add_scalar("Loss/surrogate", float("nan") if i == 1 else 1.0, i)
    writer2.flush(); writer2.close()
    ev2 = min(log_dir2.glob("events.out.tfevents*"))
    report2 = rc.sanity_check(rc.load_training_curve(ev2))
    assert report2["checks"]["no_nans"]["pass"] is False
    assert report2["checks"]["no_nans"]["nonfinite_values"] == 1
