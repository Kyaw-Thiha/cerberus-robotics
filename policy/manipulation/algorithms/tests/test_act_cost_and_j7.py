"""CPU tests for the ACT cost model and J7 timing script helpers (no GPU, no network)."""

from __future__ import annotations

import json
from pathlib import Path

from policy.manipulation.algorithms.act import cost_model
from scripts.box import act_timing_s25 as j7


def test_cost_uses_wall_seconds_per_step_and_shows_epochs_for_both_step_options():
    j7_result = {
        "status": "OK",
        "wall_seconds_per_step": 0.1,
        "batch_size": 8,
        "datasets": {"selected": {"episodes": 10, "frames": 3000}},
    }
    cost = cost_model.build_cost(j7_result)
    assert cost["control_rate_hz"] == 25 and cost["control_dt_s"] == 0.04
    assert cost["wall_seconds_per_step"] == 0.1
    assert "MEASURED J7" in cost["wall_seconds_per_step_label"]
    # frames/demo from the J7 dataset (3000 / 10 = 300)
    assert cost["frames_per_demo"] == 300
    opt100 = cost["options"]["train_100000"]
    opt30 = cost["options"]["train_30000"]
    assert opt100["seconds"] == 100000 * 0.1
    assert abs(opt100["usd"] - 100000 * 0.1 / 3600 * 1.087) < 1e-9
    assert abs(opt100["epochs_at_25_demos"] - 100000 * 8 / (25 * 300)) < 1e-9
    assert abs(opt100["epochs_at_100_demos"] - 100000 * 8 / (100 * 300)) < 1e-9
    assert opt30["steps"] == 30000 and opt30["seconds"] == 3000.0
    assert opt30["total_usd_24"] < opt100["total_usd_24"]
    md = cost_model.render_markdown(cost)
    assert "Epochs @25 demos" in md and "Epochs @100 demos" in md
    assert "100000 steps" in md and "30000 steps" in md
    assert "25 Hz" in md and "wall_seconds_per_step" in md


def test_cost_placeholder_is_marked_inferred_without_j7():
    cost = cost_model.build_cost(None)
    assert cost["wall_seconds_per_step"] == 0.25
    assert "INFERRED" in cost["wall_seconds_per_step_label"]
    assert cost["options"]["train_100000"]["label"].startswith("INFERRED")


def test_j7_synthetic_episodes_have_realistic_shape_and_rate(tmp_path):
    import h5py

    from policy.manipulation.datasets.hdf5_to_lerobot import convert_skill_hdf5_to_lerobot

    h5 = tmp_path / "syn.hdf5"
    info = j7._write_synthetic_hdf5(h5, "floor_pick", 64, episodes=2, frames=6)
    assert info["episodes"] == 2 and info["frames_per_episode"] == 6
    assert j7._count_successful_episodes([h5]) == 2
    with h5py.File(h5, "r") as f:
        ep = f["data/demo_0"]
        assert ep.attrs["data_source"] == "synthetic"
        assert float(ep.attrs["control_dt_s"]) == 0.04
        frames = ep["camera_obs/wrist_cam_rgb"]
        assert frames.shape == (6, 64, 64, 3)
        # random texture: frames are not constant / not all zeros
        assert float(frames[0].std()) > 10.0 and not (frames[0] == frames[1]).all()
    conv = convert_skill_hdf5_to_lerobot(
        h5, tmp_path / "lr", repo_id="local/syn_test", skill="floor_pick", repeat_to=2,
        target_resolution=64, video_backend="pyav",
    )
    assert conv["control_rate_hz"] == 25.0 and conv["scene"] == "flat_open_floor"
