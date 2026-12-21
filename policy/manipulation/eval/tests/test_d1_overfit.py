"""CPU tests for the overfit plan/dry-run and initial-state seed mapping."""

from __future__ import annotations

import json

import numpy as np
import pytest

from policy.manipulation.eval import baselines
from scripts import d1_overfit_pick_place as d1


def test_d1_dry_run_plan_order_steps_and_synthetic_input(capsys):
    rc = d1.main([
        "--dry-run",
        "--data-dir", "/tmp/box_g",
        "--work-dir", "/tmp/box_g/d1",
    ])
    assert rc == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["dry_run"] is True
    plan = doc["plan"]
    assert plan["demos"] == 5 and plan["steps"] == 5000
    assert plan["demo_ids"] == [0, 1, 2, 3, 4]
    assert plan["seeds"] == [1000, 1001, 1002, 1003, 1004]
    labels = [item["label"] for item in plan["policy_types"]]
    assert labels == ["j2_privileged", "j1_vision"]  # privileged first
    for item in plan["policy_types"]:
        assert "--steps=5000" in item["train_command"]
        assert "--dataset.episodes=[0,1,2,3,4]" in item["train_command"]
        assert "--init-demos" in item["eval_command"]
        assert "0,1,2,3,4" in item["eval_command"]
        assert f"d1_{item['label']}" in item["eval_command"]
    synth = doc["synthetic"]
    assert synth["synthetic_demos"] == 5
    assert synth["actions_shape"] == [4, 7]
    assert synth["initial_states_mapped"] == 5


def test_d1_demo_ids_reject_wrong_count_and_duplicates():
    with pytest.raises(ValueError, match="entries"):
        d1.parse_demo_ids("0,1,2", 5)
    with pytest.raises(ValueError, match="unique"):
        d1.parse_demo_ids("0,0,1,2,3", 5)
    with pytest.raises(ValueError, match="comma-separated"):
        d1.parse_demo_ids("0,x,1,2,3", 5)


def test_select_initial_states_maps_seeds_to_requested_demos():
    episodes = [
        {"initial_state": {"rigid_object": {"dex_cube": {"root_pose": np.asarray([[float(i)]], dtype=np.float32)}}}}
        for i in range(3)
    ]
    selected = baselines.select_initial_states(episodes, [2, 0], [1000, 1001])
    assert set(selected) == {1000, 1001}
    assert selected[1000]["rigid_object"]["dex_cube"]["root_pose"][0, 0] == pytest.approx(2.0)
    assert selected[1001]["rigid_object"]["dex_cube"]["root_pose"][0, 0] == pytest.approx(0.0)
    with pytest.raises(ValueError, match="one demo index per seed"):
        baselines.select_initial_states(episodes, [0], [1000, 1001])
    with pytest.raises(ValueError, match="out of range"):
        baselines.select_initial_states(episodes, [3], [1000])
