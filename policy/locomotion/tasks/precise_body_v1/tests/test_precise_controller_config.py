"""CPU tests for the precise controller training config and trainer entry helpers."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

_ROOT = Path(__file__).resolve().parents[1]
_REPO = _ROOT.parents[3]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


trainer = _load("_precise_train_entry", _REPO / "policy/locomotion/plugins/jeplo_lab3/rl/train_precise_body.py")
rewards = _load("_wb_rewards_for_precise", _REPO / "policy/locomotion/tasks/whole_body_v1/rewards.py")


def test_training_config_parses_and_smoke_overrides():
    cfg = trainer.load_training_config("precise_controller_v1")
    assert cfg["task_config"] == "precise_body_v1"
    assert cfg["smoke"]["num_envs"] == 64 and cfg["smoke"]["updates"] == 20
    assert cfg["training"]["num_envs"] == 4096
    assert cfg["algorithm"]["normalize_advantage_per_group"] is True
    parser = trainer.build_parser()
    args = parser.parse_args(
        ["--smoke", "--config", "precise_controller_v1", "--num-envs", "64",
         "--out", "/tmp/out", "--result", "/tmp/result.json", "--headless"]
    )
    assert args.smoke and args.num_envs == 64 and args.headless
    twb = trainer._twb()
    overridden = twb.apply_overrides(cfg, args)
    assert overridden["training"]["num_envs"] == 64
    assert overridden["training"]["iterations"] == 20


def test_task_config_uses_paper_tracking_terms_and_hides_hand_goal():
    task = trainer.load_task_config("precise_body_v1")
    assert task["switches"]["arm_driver"] == "replay"
    assert task["switches"]["hand_goal_seen"] is False
    assert task["switches"]["hand_rewards"] is False
    table = task["rewards"]["tables"]["jeplo_plus_hand"]
    assert table["track_lin_vel_xy_exp"] == pytest.approx(1.5)      # PAPER
    assert table["track_ang_vel_z_exp"] == pytest.approx(0.75)      # PAPER
    assert table["body_roll_pitch_tracking"] == pytest.approx(1.5)  # PAPER
    assert table["body_height_tracking"] == pytest.approx(-5.0)     # PAPER
    # Hard-ground terms are inherited; the code gates base_height_l2 to hard robots only.
    assert table["base_height_l2"] == pytest.approx(-10.0)
    assert table["level_roll_hard"] == pytest.approx(-2.5)
    assert table["level_body"] == 0.0
    assert task["rewards"]["body_commands"]["roll_pitch_std_rad"] == pytest.approx(0.5)  # PROPOSED
    weights = rewards.reward_weights(task)
    assert "hand_pose_tracking" not in weights and "hand_position_tracking" not in weights
    assert "body_roll_pitch_tracking" in weights and "body_height_tracking" in weights
    # Same network and sensor switches as the joint body task.
    joint = _load("_wb_cfg_for_precise_task", _REPO / "policy/locomotion/tasks/whole_body_v1/config.py").load_config(
        "joint_body_v3"
    )
    for key in ("network", "terrain_sensor", "reward_table", "warm_start"):
        assert task["switches"][key] == joint["switches"][key]
    assert task["ground"] == joint["ground"] and task["targets"] == joint["targets"]


def test_reference_shard_resolution(tmp_path):
    assert trainer._reference_shards(None, allow_missing=True) == ()
    empty = tmp_path / "empty"
    empty.mkdir()
    assert trainer._reference_shards(str(empty), allow_missing=True) == ()
    shard = tmp_path / "rollout_00000.npz"
    shard.write_bytes(b"x")
    assert trainer._reference_shards(str(tmp_path), allow_missing=True) == (str(shard),)
    assert trainer._reference_shards(f"{shard},{shard}", allow_missing=True) == (str(shard), str(shard))
    with pytest.raises(FileNotFoundError):
        trainer._reference_shards(str(tmp_path / "missing.npz"), allow_missing=False)
