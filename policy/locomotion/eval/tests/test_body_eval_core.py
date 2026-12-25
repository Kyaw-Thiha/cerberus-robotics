"""CPU tests for the joint-body eval helpers (intervals, replay streams, cards, plans, logs)."""

from __future__ import annotations

import importlib.util
import json
import math
import os
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

_EVAL = Path(__file__).resolve().parents[1]
_REPO = _EVAL.parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


common = _load("_body_eval_test_common", _EVAL / "body_common.py")
fall_test = _load("_body_fall_test_for_eval_tests", _EVAL / "body_fall_test.py")
body_test = _load("_body_test_for_eval_tests", _EVAL / "body_test.py")
setup_check = _load("_body_setup_check_for_eval_tests", _EVAL / "body_setup_check.py")
videos = _load("_body_videos_for_eval_tests", _EVAL / "body_videos.py")
bodies_pkg = _load("_body_bodies_pkg_for_eval_tests", _EVAL.parents[0] / "bodies" / "__init__.py")


def _stub_isaaclab_app(monkeypatch):
    events = []

    class AppLauncher:
        @staticmethod
        def add_app_launcher_args(parser):
            return None

        def __init__(self, args):
            events.append(("launcher", bool(getattr(args, "enable_cameras", False))))
            self.app = SimpleNamespace(close=lambda: events.append(("close",)))

    isaaclab = types.ModuleType("isaaclab")
    isaaclab.__path__ = []
    app = types.ModuleType("isaaclab.app")
    app.AppLauncher = AppLauncher
    monkeypatch.setitem(sys.modules, "isaaclab", isaaclab)
    monkeypatch.setitem(sys.modules, "isaaclab.app", app)
    return events


def _synthetic_replay(delta: float = 0.15, frames: int = 40) -> dict:
    t = np.arange(frames, dtype=np.float64)[:, None]
    q = (t * delta) * np.ones((1, 6))
    return {
        "joint_positions": q,
        "episode_bounds": np.array([[0, frames]], dtype=np.int64),
        "joint_names": [f"joint{i}" for i in range(1, 7)],
        "dt": 0.05,
        "source_path": "synthetic",
        "source_sha256": "a" * 64,
    }


def _write_replay_npz(path: Path, replay: dict) -> Path:
    np.savez(
        path,
        joint_positions=replay["joint_positions"].astype(np.float32),
        episode_bounds=replay["episode_bounds"],
        joint_names=np.asarray(replay["joint_names"]),
        dt=np.asarray(replay["dt"]),
        source_path=np.asarray(replay["source_path"]),
        source_sha256=np.asarray(replay["source_sha256"]),
    )
    return path


def _minimal_record(eid: int, label: str, scenario: str, family: str = "reachable") -> dict:
    return {
        "episode_id": int(eid),
        "scenario": scenario,
        "family": family,
        "label": label,
        "no_fall": label != "fell",
        "reached": label == "reached",
        "reached_strict": label == "reached",
        "seeds": {"scenario": 301, "env": 301, "target_sampler": 301},
        "steps": 4,
        "dt": 0.02,
        "start_state": {},
        "command": {},
    }


def _write_body_test_json(path: Path, body: str, scenarios: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"bodies": {body: {"scenarios": scenarios}}}))
    return path


def _video_body_rows() -> dict:
    out = {}
    for scenario, family in (
        ("standing_normal", "reachable"),
        ("standing_low", "low"),
        ("walking_reach", "reachable"),
        ("replay_path_true", "replay"),
    ):
        records = [
            _minimal_record(0, "reached", scenario, family),
            _minimal_record(1, "not_reached", scenario, family),
            _minimal_record(2, "reached", scenario, family),
            _minimal_record(3, "not_reached", scenario, family),
        ]
        out[scenario] = {
            "name": scenario,
            "n": 4,
            "video_episode_ids": [0, 1, 2, 3],
            "episode_records": records,
            "log": None,
        }
    return out


def test_wilson_intervals_match_known_values():
    lo, hi = common.wilson_interval_95(189, 256)
    assert round(lo, 3) == 0.681 and round(hi, 3) == 0.788
    lo, hi = common.wilson_interval_95(196, 256)
    assert round(lo, 3) == 0.710 and round(hi, 3) == 0.813
    report = common.wilson_report(189, 256)
    assert report["count"] == 189 and report["n"] == 256 and report["rate"] == pytest.approx(189 / 256)


def test_newcombe_matches_published_table_ii_examples():
    r1 = common.newcombe_diff_interval(56, 70, 48, 80)
    assert r1["diff"] == pytest.approx(0.20)
    assert r1["lo"] == pytest.approx(0.0524, abs=2e-4)
    assert r1["hi"] == pytest.approx(0.3339, abs=2e-4)
    r2 = common.newcombe_diff_interval(9, 10, 3, 10)
    assert r2["diff"] == pytest.approx(0.60)
    assert r2["lo"] == pytest.approx(0.1705, abs=2e-4)
    assert r2["hi"] == pytest.approx(0.8090, abs=2e-4)
    rows = common.compare_pairs({"a": {"no_fall": 9, "n": 10}, "b": {"no_fall": 3, "n": 10}}, ["a-b"])
    assert rows[0]["pair"] == "a-b" and rows[0]["lo"] == pytest.approx(r2["lo"])
    with pytest.raises(KeyError):
        common.compare_pairs({"a": {"no_fall": 1, "n": 2}}, ["a-z"])


def test_rate_limiter_reports_clipped_share_for_too_fast_motion():
    replay = _synthetic_replay(delta=0.15, frames=60)
    slow = common.rate_limit_targets(common.replay_stream(replay, 2, 8, 0.4))
    normal = common.rate_limit_targets(common.replay_stream(replay, 2, 8, 1.0))
    fast = common.rate_limit_targets(common.replay_stream(replay, 2, 8, 2.0))
    assert slow["clipped_share"] == 0.0
    assert fast["clipped_share"] > 0.8
    assert normal["clipped_share"] < fast["clipped_share"]
    raw = np.random.default_rng(0).normal(0.0, 0.5, size=(6, 3, 6))
    ours = common.rate_limit_targets(raw)["limited"]
    theirs = common.replay_eval_core().rate_limit_arm_targets(raw, initial_q=np.zeros(6))
    np.testing.assert_allclose(ours, theirs, atol=1e-12)


def test_replay_resample_speed_and_static_poses(tmp_path):
    replay = _synthetic_replay(delta=0.1, frames=20)
    t = common.resample_joint_trajectory(replay["joint_positions"], 5, 1.0)
    np.testing.assert_allclose(t[:, 0], [0.0, 0.1, 0.2, 0.3, 0.4])
    np.testing.assert_allclose(common.resample_joint_trajectory(replay["joint_positions"], 5, 0.5)[:, 0], [0.0, 0.05, 0.1, 0.15, 0.2])
    np.testing.assert_allclose(common.resample_joint_trajectory(replay["joint_positions"], 5, 0.4)[:, 0], [0.0, 0.04, 0.08, 0.12, 0.16])
    np.testing.assert_allclose(common.resample_joint_trajectory(replay["joint_positions"], 5, 2.0)[:, 0], [0.0, 0.2, 0.4, 0.6, 0.8])
    held = common.resample_joint_trajectory(replay["joint_positions"], 25, 2.0)
    np.testing.assert_allclose(held[-1], replay["joint_positions"][-1])
    p1 = common.sample_static_poses(replay, 16, 42)
    p2 = common.sample_static_poses(replay, 16, 42)
    np.testing.assert_array_equal(p1, p2)
    assert p1.shape == (16, 6) and len(np.unique(p1[:, 0])) == 16

    path = _write_replay_npz(tmp_path / "replay_arm.npz", replay)
    loaded = common.load_replay_arm(path)
    assert len(common.replay_episodes(loaded)) == 1 and loaded["dt"] == 0.05
    bad = tmp_path / "bad.npz"
    np.savez(bad, joint_positions=np.zeros((5, 6)))
    with pytest.raises(ValueError):
        common.load_replay_arm(bad)


def test_cards_do_not_copy_joint_names_or_action_and_mapping_reads_sources():
    names = common.available_cards()
    assert names == [
        "go2_arx5_joint_body_debug", "go2_arx5_joint_body_v1", "go2_arx5_joint_body_v2",
        "go2_arx5_joint_body_v3", "go2_arx5_joint_body_v4", "go2_arx5_locomotion_v2_1",
        "go2_arx5_precise_practice_v1",
    ]
    precise = common.load_card("go2_arx5_precise_practice_v1")
    assert precise["command"]["spec"] == "precise_body_command" and precise["command"]["dim"] == 13
    assert precise["backend"].endswith("precise_body:PrecisePracticeBody")
    assert precise["task_config"] == "precise_practice_v1"
    v1 = common.load_card("go2_arx5_joint_body_v1")
    v21 = common.load_card("go2_arx5_locomotion_v2_1")
    v2 = common.load_card("go2_arx5_joint_body_v2")
    assert v2["task_config"] == "joint_body_v2" and v2["backend"].endswith("joint_body:JointBodyV1")
    assert v2["checkpoint_path"] and v2["trained_leg_gains"] == v1["trained_leg_gains"]
    assert v2["native_task_id"] == v1["native_task_id"] and v2["reference_no_fall"] is None
    for card in (v1, v21):
        assert "joint_names" not in card and "action" not in card
        assert card["trained_leg_gains"] == {"stiffness": 25.0, "damping": 0.5, "relative_range": 0.1}
        assert card["task_config"] and card["rate_hz"] == 50
        assert card["sensors"] == ["mid360_lidar", "height_scan"]
        assert card["licence"] == "GPL-3.0" and ":" in card["backend"]
    assert v1["reference_no_fall"] is None and v21["reference_no_fall"] == 0.766
    assert v21["backend"].endswith("body_adapters:JeploV21Body")
    debug = common.load_card("go2_arx5_joint_body_debug")
    assert debug["backend"].endswith("joint_body:JointBodyV1")
    assert debug["task_config"] == "joint_body_debug"
    assert debug["native_task_id"] == "Isaac-WholeBody-JeploLab3-Play-v1"
    assert debug["checkpoint_path"] == "policy/locomotion/checkpoints/whole_body/go2_arx5_joint_body_debug.pt"
    assert "JepoV21Body" not in Path(v21["_path"]).read_text(encoding="utf-8")

    with pytest.raises(ValueError, match="must not copy"):
        common.validate_card({**v1, "joint_names": ["x"]})
    with pytest.raises(ValueError, match="must not copy"):
        common.validate_card({**v1, "action": {}})

    joints = common.policy_joint_names()
    assert joints[:12] == ["FL_hip_joint", "FR_hip_joint", "RL_hip_joint", "RR_hip_joint",
                           "FL_thigh_joint", "FR_thigh_joint", "RL_thigh_joint", "RR_thigh_joint",
                           "FL_calf_joint", "FR_calf_joint", "RL_calf_joint", "RR_calf_joint"]
    assert joints[12:] == ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]
    assert common.expected_joint_names() == joints
    mapping = common.action_mapping("joint_body_v1")
    np.testing.assert_allclose(mapping["offset"][:12], [0.1, -0.1, 0.1, -0.1, 0.8, 0.8, 1.0, 1.0, -1.5, -1.5, -1.5, -1.5])
    np.testing.assert_allclose(mapping["scale"][:12], 0.25)
    np.testing.assert_allclose(mapping["scale"][12:], 0.20)
    np.testing.assert_allclose(mapping["arm_soft_low"], [-1.57, 0.0, 0.0, -1.5, -1.6, -1.5])
    np.testing.assert_allclose(mapping["arm_soft_high"], [1.57, 3.0, 3.0, 1.5, 1.6, 1.5])


def test_action_mapping_round_trip_and_clip():
    mapping = common.action_mapping("joint_body_v1")
    rng = np.random.default_rng(1)
    actions = rng.normal(0.0, 1.0, size=(5, 18))
    targets = common.actions_to_targets(actions, mapping)
    back = common.targets_to_actions(targets, mapping)
    np.testing.assert_allclose(back, actions, atol=1e-9)
    outside = np.zeros((1, 18))
    outside[:, 12:] = 100.0
    clipped = common.actions_to_targets(outside / 0.2, mapping)
    np.testing.assert_allclose(clipped[0, 12:], mapping["arm_soft_high"])


def test_static_target_family_bounds():
    low = common.sample_hand_targets("low", 64, 202)
    high = common.sample_hand_targets("high", 64, 203)
    assert low["hand_pos"].shape == (64, 3) and low["hand_quat"].shape == (64, 4)
    assert np.all(low["hand_pos"][:, 2] >= 0.05 - 0.38 - 1e-9)
    assert np.all(low["hand_pos"][:, 2] <= 0.22 - 0.38 + 1e-9)
    assert np.all(high["hand_pos"][:, 2] >= 0.62 - 0.38 - 1e-9)
    assert np.all(high["hand_pos"][:, 2] <= 0.78 - 0.38 + 1e-9)
    assert np.all(low["hand_pos"][:, 0] > 0.12)
    np.testing.assert_allclose(np.linalg.norm(low["hand_quat"], axis=1), 1.0, atol=1e-6)
    stowed = common.sample_hand_targets("stowed", 3, 0)
    assert np.allclose(stowed["hand_pos"], common.stowed_hand_pose(np.zeros(6))[0])


def test_register_bodies():
    from common.cerberus_policies import registry

    registry._reset_for_tests()
    try:
        assert registry.available_backends("body") == []
        expected = [
            "go2_arx5_joint_body_debug", "go2_arx5_joint_body_v1", "go2_arx5_joint_body_v2",
            "go2_arx5_joint_body_v3", "go2_arx5_joint_body_v4", "go2_arx5_locomotion_v2_1",
            "go2_arx5_precise_practice_v1",
        ]
        assert bodies_pkg.register_bodies() == expected
        assert bodies_pkg.register_bodies() == expected
        assert registry.available_backends("body") == expected
    finally:
        registry._reset_for_tests()


def test_log_plan_select_and_size_under_2gb():
    plan = common.log_size_plan(cells=17, envs=256, steps=1000)
    assert plan["under_2gb"] is True
    assert plan["ring_buffer_bytes"] == 256 * 1000 * 96 * 4
    assert plan["total_saved_bytes_uncompressed"] == 17 * 64 * 1000 * 96 * 4
    assert {"base_pos", "joint_pos", "joint_targets", "torques", "foot_contact", "hand_pos", "hand_target_pos", "command", "fall_reason"} <= set(plan["fields"])
    selection = common.select_log_episodes([5, -1, 2, -1, 2, -1])
    assert selection["falling"] == [2, 4, 0] and selection["surviving"] == [1, 3, 5]


def test_fall_test_plan_cells_seeds_and_speed_mapping(tmp_path):
    args = SimpleNamespace(body="go2_arx5_locomotion_v2_1", replay_arm=str(tmp_path / "missing.npz"),
                           checkpoint=None, random_init=False, seed=42, num_envs=256, dry_run=True)
    plan = fall_test.build_plan(args)
    cells = {c["id"]: c for c in plan["cells"]}
    assert list(cells) == [str(i) for i in range(1, 11)] + ["R1", "R2", "P", "PG", "1o", "2o", "8o"]
    assert all(c["n"] == 256 for c in cells.values())
    assert cells["1"]["column"] == "standing" and cells["2"]["column"] == "walking"
    assert cells["1"]["arm"] == "stowed" and cells["3"]["arm"] == "static_poses"
    assert cells["5"]["speed_vs_recorded"] == 1.25 and cells["7"]["speed_vs_recorded"] == 2.5
    assert cells["9"]["speed_vs_recorded"] == 5.0
    assert cells["R1"]["speed_vs_recorded"] == 1.0 and cells["R2"]["speed_vs_recorded"] == 1.0
    assert cells["P"]["steps"] == 600 and cells["P"]["duration_s"] == 12.0 and cells["P"]["seed"] == 42
    assert cells["P"]["commands"] == "capability" and cells["P"]["leg_gains"] == "old_test"
    assert cells["PG"]["leg_gains"] == "training" and cells["PG"]["seed"] == 42
    assert cells["1o"]["leg_gains"] == "old_test" and cells["2o"]["leg_gains"] == "old_test"
    assert cells["8o"]["leg_gains"] == "old_test" and cells["8o"]["replay_speed"] == 1.0
    seeds = [c["seed"] for c in plan["cells"] if c["id"] != "PG"]
    assert len(set(seeds)) == len(seeds)
    for cid in [str(i) for i in range(1, 11)] + ["R1", "R2"]:
        assert cells[cid]["leg_gains"] == "training"
    assert plan["pairs"] == ["1-3", "2-4", "3-7", "4-8", "5-7", "6-8", "7-9", "8-10", "1-2", "3-4",
                             "7-8", "R1-7", "R2-8", "P-PG", "1-1o", "2-2o", "8-8o"]
    assert plan["logs"]["under_2gb"] is True
    assert plan["status"] == "DRY_RUN" and plan["label"] == "NOT RUN"
    assert len(plan["config_hash"]) == 12 and plan["simulator_status"] == "UNTESTED IN SIMULATOR"


def test_fall_test_harness_bool_and_newcombe_pairs():
    cfg = common.load_eval_config("body_fall_test.yaml")
    cells = {
        "1": {"no_fall_rate": 0.95, "no_fall": 243, "n": 256, "no_fall_old_rule_rate": 0.95},
        "2": {"no_fall_rate": 0.93, "no_fall": 238, "n": 256, "no_fall_old_rule_rate": 0.93},
        "P": {"no_fall_rate": 0.75, "no_fall": 192, "n": 256, "no_fall_old_rule_rate": 0.766},
    }
    harness = fall_test.evaluate_harness(cells, cfg, {"reference_no_fall": 0.766})
    assert harness["ok"] is True and harness["p_within_tolerance"] is True
    assert fall_test.evaluate_harness(cells, cfg, {"reference_no_fall": None})["ok"] is False
    bad = dict(cells, P={"no_fall_rate": 0.5, "no_fall": 128, "n": 256, "no_fall_old_rule_rate": 0.5})
    assert fall_test.evaluate_harness(bad, cfg, {"reference_no_fall": 0.766})["ok"] is False
    pairs = common.compare_pairs(cells, ["1-2", "P-1"])
    assert len(pairs) == 2 and pairs[1]["lo"] < 0.0


def test_body_test_plan_scenarios_goals_and_checkpoint_override(tmp_path):
    args = SimpleNamespace(
        body=["go2_arx5_joint_body_v1", "go2_arx5_locomotion_v2_1"],
        replay_arm=str(tmp_path / "missing.npz"),
        checkpoint=["go2_arx5_joint_body_v1=/ckpt/j.pt", "default.pt"],
        random_init=False, seed=42, dry_run=True,
    )
    plan = body_test.build_plan(args)
    by_name = {s["name"]: s for s in plan["scenarios"]}
    assert list(by_name) == [
        "standing_normal", "standing_low", "standing_high", "replay_path_old", "replay_path_true",
        "walking_stowed", "walking_stretched_0p3kg", "walking_reach", "old_official",
        "standing_low_holdable", "standing_floor", "walking_look",
    ]
    assert by_name["standing_normal"]["target_task_config"] == "joint_body_v2"
    assert by_name["standing_low_holdable"]["target_task_config"] == "joint_body_v3"
    assert by_name["standing_floor"]["target_task_config"] == "joint_body_v3"
    assert by_name["walking_look"]["target_task_config"] == "joint_body_v3"
    assert by_name["standing_low_holdable"]["n"] == 256 and by_name["standing_floor"]["family"] == "floor"
    assert by_name["walking_look"]["family"] == "look" and by_name["walking_look"]["command"] == "walking"
    assert by_name["standing_normal"]["n"] == 1024 and by_name["standing_low"]["n"] == 256
    assert by_name["standing_high"]["n"] == 256 and by_name["walking_stowed"]["n"] == 1024
    assert by_name["walking_reach"]["n"] == 256 and by_name["walking_reach"]["command"] == "walking"
    assert by_name["replay_path_old"]["speed_vs_recorded"] == 2.5
    assert by_name["replay_path_true"]["speed_vs_recorded"] == 1.0
    assert by_name["walking_stretched_0p3kg"]["payload_kg"] == 0.3
    assert by_name["old_official"]["seed"] == 201 and by_name["old_official"]["target_sampler"] == "legacy"
    assert by_name["standing_normal"]["seed"] == 301 and by_name["walking_reach"]["target_sampler"] == "training"
    assert by_name["standing_normal"]["steps"] == 500
    assert len({s["seed"] for s in plan["scenarios"]}) == 12
    assert plan["target_task_config"] == "joint_body_v2"
    assert plan["reached"]["position_m"] == 0.05 and plan["reached"]["hold_s"] == 1.0
    assert plan["reached"]["strict_position_m"] == 0.03 and plan["reached"]["strict_orientation_deg"] == 10.0
    assert plan["goals"]["no_fall_min"] == 0.95
    assert plan["goals"]["no_fall_exclude"] == ["old_official"]
    assert plan["video_scenarios"] == [
        "standing_low_holdable", "standing_low", "standing_floor", "walking_look",
        "standing_normal", "walking_reach", "replay_path_true",
    ]
    assert plan["bodies"]["go2_arx5_joint_body_v1"]["checkpoint"] == "/ckpt/j.pt"
    assert plan["bodies"]["go2_arx5_locomotion_v2_1"]["checkpoint"] == "default.pt"
    assert plan["bodies"]["go2_arx5_joint_body_v1"]["config_hash"] != plan["bodies"]["go2_arx5_locomotion_v2_1"]["config_hash"]
    assert "quick" not in plan and plan["status"] == "DRY_RUN" and plan["simulator_status"] == "UNTESTED IN SIMULATOR"
    assert plan["joint_names"] == common.policy_joint_names()
    assert plan["logs"]["under_2gb"] is True
    assert plan["max_envs"] == 1024

    subset = SimpleNamespace(
        body=["go2_arx5_joint_body_v1"],
        replay_arm=str(tmp_path / "missing.npz"),
        checkpoint=None, random_init=False, seed=42, dry_run=True,
        scenarios="standing_normal,standing_low,walking_reach", n_override=256,
    )
    sub_plan = body_test.build_plan(subset)
    assert [s["name"] for s in sub_plan["scenarios"]] == ["standing_normal", "standing_low", "walking_reach"]
    assert all(s["n"] == 256 for s in sub_plan["scenarios"])
    assert sub_plan["max_envs"] == 256
    with pytest.raises(ValueError):
        body_test.resolve_scenarios(common.load_eval_config("body_test.yaml"), scenarios="not_a_scenario")
    with pytest.raises(ValueError):
        body_test.resolve_scenarios(common.load_eval_config("body_test.yaml"), n_override=4096)


def test_body_test_goals_pass_and_fail():
    cfg = common.load_eval_config("body_test.yaml")
    names = [str(s["name"]) for s in cfg["scenarios"]]

    def rows(no_fall_rate=0.99, reached_rate=0.9, pos=0.01, angle=5.0, roll=0.0):
        out = {}
        for name in names:
            out[name] = {
                "n": 256,
                "no_fall_rate": no_fall_rate,
                "reached_rate": reached_rate,
                "hand_position_error_m": {"median": pos},
                "hand_orientation_error_deg": {"median": angle},
                "tilt_deg": {"mean_roll": {"mean": roll}},
                "log": None,
            }
        return out

    good = body_test.evaluate_goals(cfg, {"b": {"scenarios": rows(), "expected": names}})["b"]
    assert good["goals_met"] is True and good["missed_goals"] == []
    assert "no_fall:old_official" not in good["entries"]
    assert "reached:walking_reach" not in good["entries"] and "no_fall:walking_reach" in good["entries"]
    for entry in good["entries"].values():
        assert {"value", "goal", "ok"} <= set(entry) and entry["ok"] is True

    bad_rows = rows()
    bad_rows["standing_normal"]["reached_rate"] = 0.79
    bad_rows["standing_normal"]["hand_orientation_error_deg"]["median"] = 20.5
    bad_rows["standing_low"]["hand_position_error_m"]["median"] = 0.061
    bad_rows["standing_low"]["reached_rate"] = 0.59
    bad_rows["replay_path_old"]["hand_position_error_m"]["median"] = 0.031
    bad_rows["replay_path_true"]["hand_orientation_error_deg"]["median"] = 20.1
    bad_rows["walking_stowed"]["tilt_deg"]["mean_roll"]["mean"] = -3.1
    bad_rows["standing_high"]["no_fall_rate"] = 0.94
    bad = body_test.evaluate_goals(cfg, {"b": {"scenarios": bad_rows, "expected": names}})["b"]
    assert bad["goals_met"] is False
    expected_missed = {
        "no_fall:standing_high", "reached:standing_normal", "angle_median_deg:standing_normal",
        "position_median_m:standing_low", "reached:standing_low", "position_median_m:replay_path_old",
        "angle_median_deg:replay_path_true", "abs_mean_roll_deg:walking_stowed",
    }
    assert expected_missed <= set(bad["missed_goals"])
    assert bad["entries"]["abs_mean_roll_deg:walking_stowed"]["value"] == pytest.approx(3.1)
    assert bad["entries"]["abs_mean_roll_deg:walking_stowed"]["ok"] is False
    assert bad["entries"]["no_fall:standing_high"]["value"] == pytest.approx(0.94)

    partial = body_test.evaluate_goals(
        cfg, {"b": {"scenarios": {"standing_normal": rows()["standing_normal"]}, "expected": ["standing_normal", "standing_low"]}}
    )["b"]
    assert partial["goals_met"] is False and "no_fall:standing_low" in partial["missed_goals"]


def test_setup_check_plan_pure_measurements(tmp_path):
    args = SimpleNamespace(body="go2_arx5_joint_body_v1", replay_arm=str(tmp_path / "missing.npz"),
                           checkpoint=None, random_init=False, torque_envs=16, seed=42, dry_run=True)
    plan = setup_check.build_plan(args)
    checks = plan["checks"]
    assert checks["mass"]["total_mass_kg"] == pytest.approx(18.472278, abs=1e-4)
    assert checks["mass"]["arm_mass_kg"] == pytest.approx(3.454278, abs=1e-4)
    assert checks["mass"]["n_joints"] == 26
    rows = checks["joint_limits_gains_torque_limits"]["per_joint"]
    assert len(rows) == 18 and list(rows)[:12] == common.policy_joint_names()[:12]
    assert rows["joint2"]["lower_rad"] == 0.0 and rows["joint2"]["upper_rad"] == 3.14
    assert rows["joint2"]["effort_limit_nm"] == 20.0
    assert rows["FL_hip_joint"]["effort_limit_nm"] == 23.5
    assert rows["FL_hip_joint"]["stiffness"] == 25.0 and rows["FL_hip_joint"]["relative_range"] == 0.1
    assert checks["joint_limits_gains_torque_limits"]["arm_soft_limits_within_hard"] is True
    assert checks["quaternion_order_90deg_yaw"]["ok"] is True
    assert checks["quaternion_order_90deg_yaw"]["x_axis_maps_to"][1] == pytest.approx(1.0)
    assert checks["self_collision"]["enabled"] is False
    assert "self-collision is OFF" in checks["arm_body_clearance"]["self_collision_note"]
    assert checks["arm_body_clearance"]["n_poses"] >= 2 and checks["arm_body_clearance"]["min_clearance_m"] > 0.0
    assert checks["rates"]["expected_physics_hz"] == 200 and checks["rates"]["expected_control_hz"] == 50
    assert checks["trained_leg_gains"]["card"]["stiffness"] == 25.0
    assert checks["torque_saturation_standing_stretched"]["status"].startswith("NOT RUN")
    assert plan["setup_ok"] is None and plan["label"] == "NOT RUN" and len(plan["config_hash"]) == 12
    assert plan["blocking"] == [] and plan["warnings"] == ["simulator checks NOT RUN in --dry-run"]
    stowed = np.asarray(checks["com"]["stowed"]["com_base_xyz_m"])
    stretched = np.asarray(checks["com"]["stretched"]["com_base_xyz_m"])
    assert stretched[0] > stowed[0] and stretched[2] > stowed[2]


def test_strict_helpers_raise_on_missing_interfaces(tmp_path):
    class Bare:
        pass

    with pytest.raises(AttributeError):
        common.apply_leg_gains(Bare(), common.leg_gain_spec("training"))
    with pytest.raises(AttributeError):
        common.read_leg_gains(Bare())
    with pytest.raises(KeyError):
        common.state_value(None, {"root_pos_w": np.zeros((2, 3))}, "missing", None, (2, 3))
    with pytest.raises(AttributeError):
        common.read_robot_extras(Bare(), None, None, 2)
    with pytest.raises(AttributeError):
        common.seed_env(Bare(), 1)
    with pytest.raises(FileNotFoundError):
        common.file_sha256(tmp_path / "absent.yaml")
    h = common.config_hash({"a": 1, "b": [1, 2]})
    assert h == common.config_hash({"b": [1, 2], "a": 1}) and len(h) == 12
    path = tmp_path / "r.json"
    common.write_json(path, {"config_hash": h, "value": 3})
    assert common.load_resume(path, h)["value"] == 3
    assert common.load_resume(path, "0" * 12) is None
    assert common.load_resume(tmp_path / "missing.json", h) is None


def test_setup_finding_classification_thresholds():
    masses = {"total_mass_kg": 18.0, "arm_mass_kg": 3.0}
    assert setup_check.classify_mass_findings(18.0, 3.0, masses)[:2] == ([], [])
    block, warn, td, ad = setup_check.classify_mass_findings(18.0 * 1.06, 3.0, masses)
    assert len(block) == 1 and "total mass off" in block[0] and td == pytest.approx(1.08)
    block, warn, _, _ = setup_check.classify_mass_findings(18.0 * 1.02, 3.0, masses)
    assert block == [] and len(warn) == 1 and "small total mass" in warn[0]
    block, warn, _, _ = setup_check.classify_mass_findings(18.0, 3.0 * 1.11, masses)
    assert len(block) == 1 and "arm mass off" in block[0]
    block, warn, _, _ = setup_check.classify_mass_findings(18.0, 3.0 * 1.02, masses)
    assert block == [] and len(warn) == 1 and "small arm mass" in warn[0]
    block, warn, _, _ = setup_check.classify_mass_findings(float("nan"), 3.0, masses)
    assert block == ["NaN in body mass"]
    assert setup_check.classify_torque_warning({}, 0.0) == []
    warning = setup_check.classify_torque_warning({"joint2": {"share_over_95pct": 0.2}}, 0.2)
    assert len(warning) == 1 and "torque saturation share 0.2000" in warning[0] and "joint2" in warning[0]


def test_result_schema_key_sets_and_video_plan(tmp_path):
    for key in ("schema", "script", "status", "label", "simulator_status", "config_hash"):
        assert key in fall_test.RESULT_KEYS and key in body_test.RESULT_KEYS and key in setup_check.RESULT_KEYS
    assert "harness_ok" in fall_test.RESULT_KEYS and "cells" in fall_test.RESULT_KEYS
    assert "goals_met" in body_test.RESULT_KEYS and "missed_goals" in body_test.RESULT_KEYS
    assert "gates_ok" not in body_test.RESULT_KEYS and "bodies" in body_test.RESULT_KEYS
    assert "setup_ok" in setup_check.RESULT_KEYS and "blocking" in setup_check.RESULT_KEYS
    assert "warnings" in setup_check.RESULT_KEYS and "reasons" not in setup_check.RESULT_KEYS
    plan = videos.plan_videos(["go2_arx5_joint_body_v1"], tmp_path / "a", tmp_path / "b", tmp_path / "c")
    assert plan["status"] == "DRY_RUN" and plan["videos_ok"] is False and plan["clips"] == [] and plan["notes"]


def test_fall_compose_partial_is_bool_safe_and_resumable(tmp_path):
    cfg = common.load_eval_config("body_fall_test.yaml")
    card = common.load_card("go2_arx5_locomotion_v2_1")
    replay = _synthetic_replay()
    cells = fall_test.resolve_cells(cfg)
    ctx = {
        "cfg": cfg, "card": card, "replay": replay, "cells": cells,
        "replay_source": "synthetic", "config_hash": common.config_hash({"x": 1}),
    }
    args = SimpleNamespace(body="go2_arx5_locomotion_v2_1", replay_arm="replay_arm.npz",
                           checkpoint=None, random_init=False, seed=42, num_envs=256,
                           out_dir=str(tmp_path), dry_run=False, resume=False, no_logs=True, cell=None)
    row = {"id": "1", "no_fall_rate": 0.9, "no_fall_old_rule_rate": 0.9, "no_fall": 230,
           "n": 256, "no_fall_wilson": common.wilson_report(230, 256), "log": {"path": None, "bytes": 0}}
    payload = fall_test.compose_payload(ctx, args, {"1": row}, status="PARTIAL", wall_clock_s=1.5)
    assert payload["status"] == "PARTIAL" and payload["harness_ok"] is False
    assert payload["simulator_status"] == "RAN IN SIMULATOR"
    assert isinstance(payload["harness"]["ok"], bool) and payload["pairs"] == []
    out = common.write_json(tmp_path / "body_fall_test_go2_arx5_locomotion_v2_1.json", payload)
    resumed = common.load_resume(out, ctx["config_hash"])
    assert resumed is not None and resumed["cells"]["1"]["no_fall_rate"] == 0.9


def test_resume_skips_finished_cells_without_launching_simulator(tmp_path, monkeypatch):
    _stub_isaaclab_app(monkeypatch)
    replay = _synthetic_replay()
    replay_path = _write_replay_npz(tmp_path / "replay_arm.npz", replay)
    body = "go2_arx5_locomotion_v2_1"
    card = common.load_card(body)
    cfg = common.load_eval_config("body_fall_test.yaml")
    cells = fall_test.resolve_cells(cfg)
    args = SimpleNamespace(
        body=body, replay_arm=str(replay_path), checkpoint=None, random_init=False,
        seed=42, num_envs=256, cell=None, dry_run=False, out_dir=str(tmp_path),
    )
    ctx = fall_test.load_context(args)
    rows = {
        c["id"]: {"id": c["id"], "n": c["n"], "no_fall": c["n"], "no_fall_rate": 1.0,
                  "no_fall_old_rule_rate": 1.0, "no_fall_wilson": common.wilson_report(c["n"], c["n"]),
                  "log": None}
        for c in cells
    }
    payload = fall_test.compose_payload(ctx, args, rows, status="MEASURED", wall_clock_s=12.5)
    out = common.write_json(tmp_path / f"body_fall_test_{body}.json", payload)
    assert fall_test.main(["--body", body, "--replay-arm", str(replay_path), "--out-dir", str(tmp_path),
                           "--resume", "--no-logs"]) == 0
    resumed = json.loads(out.read_text())
    assert len(resumed["cells"]) == len(cells) and resumed["status"] == "MEASURED"
    assert resumed["wall_clock_s"] == pytest.approx(12.5)

    # body_test resume: all scenarios present for one body -> no simulator needed.
    bcfg = common.load_eval_config("body_test.yaml")
    scenarios = body_test.resolve_scenarios(bcfg)
    bargs = SimpleNamespace(body=[body], checkpoint=None, random_init=False, seed=42)
    h = body_test._body_identity(bargs, body, card, bcfg, replay, scenarios)
    b_rows = {
        s["name"]: {
            "name": s["name"], "n": s["n"], "no_fall": s["n"], "no_fall_rate": 1.0,
            "no_fall_wilson": common.wilson_report(s["n"], s["n"]),
            "reached_rate": 1.0, "reached": s["n"], "reached_strict_rate": 1.0,
            "reached_strict": s["n"], "hand_position_error_m": {"median": 0.0},
            "hand_orientation_error_deg": {"median": 0.0},
            "tilt_deg": {"mean_roll": {"mean": 0.0}}, "log": None,
        }
        for s in scenarios
    }
    b_payload = body_test._compose_body_payload(
        bargs, body, card, bcfg, b_rows, [s["name"] for s in scenarios], config_hash=h, wall_clock_s=9.0
    )
    common.write_json(tmp_path / f"body_test_{body}.json", b_payload)
    assert body_test.main(["--body", body, "--replay-arm", str(replay_path), "--out-dir", str(tmp_path),
                           "--resume", "--no-logs"]) == 0
    resumed_body = json.loads((tmp_path / f"body_test_{body}.json").read_text())
    assert len(resumed_body["bodies"][body]["scenarios"]) == len(scenarios)
    assert isinstance(resumed_body["goals_met"], bool)
    assert list(resumed_body["missed_goals"]) == []

    # setup check resume: a bool setup_ok with the same config hash skips the simulator.
    sargs = SimpleNamespace(
        body="go2_arx5_joint_body_v1", replay_arm=str(replay_path), checkpoint=None,
        random_init=False, torque_envs=16, seed=42, dry_run=False,
    )
    scan = setup_check.build_plan(sargs)
    common.write_json(
        tmp_path / "body_setup_check_go2_arx5_joint_body_v1.json",
        {"config_hash": scan["config_hash"], "setup_ok": True},
    )
    assert setup_check.main(["--body", "go2_arx5_joint_body_v1", "--replay-arm", str(replay_path),
                             "--out-dir", str(tmp_path), "--resume"]) == 0


def test_videos_plan_replays_records_side_by_side_and_resume(tmp_path, monkeypatch):
    _stub_isaaclab_app(monkeypatch)
    bodies = ["go2_arx5_joint_body_v1", "go2_arx5_locomotion_v2_1"]
    body_dir = tmp_path / "body_test"
    fall_dir = tmp_path / "body_fall"
    out_dir = tmp_path / "clips"
    for body in bodies:
        _write_body_test_json(body_dir / f"body_test_{body}.json", body, _video_body_rows())
    plan = videos.plan_videos(bodies, body_dir, fall_dir, out_dir, stride=2, fps=25, side_by_side=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    assert len(plan["clips"]) == 16
    assert all(len(c["bodies"]) == 2 for c in plan["clips"])
    assert {c["scenario"] for c in plan["clips"]} == {
        "standing_normal", "standing_low", "walking_reach", "replay_path_true"
    }
    assert all({"episode_id", "label", "scenario"} <= set(c) for c in plan["clips"])
    assert "success" not in json.dumps(plan).lower()
    assert "success" not in " ".join(c["name"] for c in plan["clips"]).lower()
    assert all(Path(c["out"]).suffix == ".mp4" for c in plan["clips"])
    names = [c["name"] for c in plan["clips"]]
    scenario_order = ["standing_low", "standing_normal", "walking_reach", "replay_path_true"]
    assert names[:8] == [
        name
        for scenario in scenario_order
        for name in (f"{scenario}__ep0000__reached", f"{scenario}__ep0001__not_reached")
    ]
    assert names[8:] == [
        name
        for scenario in scenario_order
        for name in (f"{scenario}__ep0002__reached", f"{scenario}__ep0003__not_reached")
    ]
    limited = videos.plan_videos(
        bodies, body_dir, fall_dir, out_dir, scenarios="standing_normal,walking_reach", max_clips=1
    )
    assert len(limited["clips"]) == 1 and limited["clips"][0]["scenario"] == "standing_normal"
    single = videos.plan_videos(bodies, body_dir, fall_dir, out_dir, stride=2, fps=25)
    assert len(single["clips"]) == 32 and all(len(c["bodies"]) == 1 for c in single["clips"])
    assert limited["max_clips"] == 1

    replay = _write_replay_npz(tmp_path / "replay_arm.npz", _synthetic_replay())
    cfg = common.load_eval_config("body_test.yaml")
    args_ns = SimpleNamespace(body=bodies, checkpoint=None, random_init=False, standing_only=False, side_by_side=True, terrain_json_dir=None)
    identity = videos.video_identity(args_ns, plan, cfg, 2, 25)
    for clip in plan["clips"]:
        Path(clip["out"]).write_bytes(b"x")
        clip["status"] = "RECORDED (UNTESTED IN SIMULATOR)"
    common.write_json(
        out_dir / "body_videos.json",
        {**plan, "config_hash": common.config_hash(identity), "status": "MEASURED", "videos_ok": True},
    )
    assert videos.main([
        "--body", *bodies, "--body-json", str(body_dir), "--fall-json", str(fall_dir),
        "--replay-arm", str(replay), "--out-dir", str(out_dir), "--side-by-side", "--resume",
    ]) == 0
    resumed = json.loads((out_dir / "body_videos.json").read_text())
    assert resumed["videos_ok"] is True and resumed["status"] == "MEASURED"
    assert resumed["simulator_status"] == "RAN IN SIMULATOR"
    assert resumed["replay_differs"] == []


def test_videos_reuses_one_env_and_writes_json_after_each_clip(tmp_path, monkeypatch):
    _stub_isaaclab_app(monkeypatch)
    notifier = []

    class _App:
        def __init__(self):
            notifier.append(("app",))

        def close(self):
            notifier.append(("closed",))

    class _Env:
        num_envs = 4
        device = "cpu"

        def __init__(self):
            self.seed_calls = []

        def close(self):
            notifier.append(("env_closed",))

    env = _Env()
    name = "go2_arx5_joint_body_v1"
    body_dir = tmp_path / "body_test"
    _write_body_test_json(body_dir / f"body_test_{name}.json", name, _video_body_rows())
    out_dir = tmp_path / "videos"
    snapshots = []
    monkeypatch.setattr(videos.common, "launch_app", lambda args, enable_cameras=True: _App())
    monkeypatch.setattr(
        videos.common,
        "setup_whole_body_play",
        lambda args, num_envs, capture=False: (notifier.append(("setup",)) or env, object()),
    )
    monkeypatch.setattr(videos.common, "load_card", lambda body_name: {"_path": str(tmp_path / "card.yaml"), "checkpoint_path": "mock.pt"})
    monkeypatch.setattr(
        videos.common, "load_body_backend",
        lambda *args, **kwargs: notifier.append(("body",)) or SimpleNamespace(),
    )
    monkeypatch.setattr(videos, "_make_markers", lambda cfg: {})
    json_path = out_dir / "body_videos.json"

    def fake_record_clip(env_arg, bodies_loaded, clip, cfg, markers, *, stride, fps, on_started=None):
        before = json.loads(json_path.read_text()) if json_path.is_file() else None
        recorded_before = 0 if before is None else sum(
            str(c.get("status", "")).startswith("RECORDED") for c in before.get("clips", [])
        )
        snapshots.append((clip["name"], recorded_before))
        Path(clip["out"]).parent.mkdir(parents=True, exist_ok=True)
        Path(clip["out"]).write_bytes(b"fake-mp4")
        clip["status"] = "RECORDED (UNTESTED IN SIMULATOR)"
        clip["frames"] = 1

    monkeypatch.setattr(videos, "_record_clip", fake_record_clip)
    rc = videos.main([
        "--body", name, "--body-json", str(body_dir), "--fall-json", str(tmp_path / "fall"),
        "--out-dir", str(out_dir), "--max-clips", "2",
    ])
    assert rc == 0
    assert snapshots == [
        (f"{name}__standing_low__ep0000__reached", 0),
        (f"{name}__standing_low__ep0001__not_reached", 1),
    ]
    assert notifier.count(("setup",)) == 1 and notifier.count(("body",)) == 1 and notifier.count(("app",)) == 1
    assert notifier.count(("env_closed",)) == 1 and notifier.count(("closed",)) == 1
    payload = json.loads(json_path.read_text())
    assert payload["status"] == "MEASURED" and payload["videos_ok"] is True
    assert [c["status"] for c in payload["clips"]] == ["RECORDED (UNTESTED IN SIMULATOR)"] * 2
    assert all(Path(c["out"]).is_file() for c in payload["clips"])


def test_main_creates_launcher_before_setup_and_no_marker_on_setup_failure(tmp_path, monkeypatch, capsys):
    class _Stop(BaseException):
        pass

    def _fake_exit(code):
        assert code == 3
        raise _Stop

    monkeypatch.setattr(os, "_exit", _fake_exit)
    events = _stub_isaaclab_app(monkeypatch)

    def _setup_fails(*args, **kwargs):
        events.append(("setup",))
        raise _Stop("setup-failure")

    replay = _write_replay_npz(tmp_path / "replay_arm.npz", _synthetic_replay())
    body = "go2_arx5_locomotion_v2_1"
    monkeypatch.setattr(fall_test.common, "setup_whole_body_play", _setup_fails)
    with pytest.raises(_Stop):
        fall_test.main(["--body", body, "--replay-arm", str(replay), "--out-dir", str(tmp_path / "fall"), "--no-logs"])
    assert events == [("launcher", False), ("setup",), ("close",)]
    assert "[body_fall_test] STARTED" not in capsys.readouterr().out

    events.clear()
    monkeypatch.setattr(body_test.common, "setup_whole_body_play", _setup_fails)
    with pytest.raises(_Stop):
        body_test.main(["--body", body, "--replay-arm", str(replay), "--out-dir", str(tmp_path / "body"), "--no-logs"])
    assert events == [("launcher", False), ("setup",), ("close",)]
    assert "[body_test] STARTED" not in capsys.readouterr().out

    events.clear()
    name = "go2_arx5_joint_body_v1"
    body_dir = tmp_path / "body_test"
    fall_dir = tmp_path / "body_fall"
    _write_body_test_json(body_dir / f"body_test_{name}.json", name, _video_body_rows())
    monkeypatch.setattr(videos.common, "setup_whole_body_play", _setup_fails)
    with pytest.raises(_Stop):
        videos.main(["--body", name, "--body-json", str(body_dir), "--fall-json", str(fall_dir),
                     "--replay-arm", str(replay), "--out-dir", str(tmp_path / "videos")])
    assert events == [("launcher", True), ("setup",), ("close",)]
    assert "[body_videos] STARTED" not in capsys.readouterr().out


def test_videos_standing_only_selection(tmp_path):
    name = "go2_arx5_joint_body_v1"
    body_dir = tmp_path / "body_test"
    fall_dir = tmp_path / "body_fall"
    _write_body_test_json(body_dir / f"body_test_{name}.json", name, _video_body_rows())
    plan = videos.plan_videos([name], body_dir, fall_dir, tmp_path / "clips", standing_only=True)
    scenario_names = {c["scenario"] for c in plan["clips"]}
    assert scenario_names == {"standing_normal", "standing_low", "replay_path_true"}
    assert "walking_reach" not in scenario_names and plan["standing_only"] is True


def test_videos_missing_body_json_reports_no_clips(tmp_path):
    plan = videos.plan_videos(["go2_arx5_joint_body_debug"], tmp_path / "a", tmp_path / "b", tmp_path / "v",
                              standing_only=True)
    assert plan["clips"] == [] and plan["notes"]
    assert "success" not in json.dumps(plan).lower()


def test_reached_logic_on_hand_made_error_traces():
    dt = 0.02
    steps = 160

    def trace(pos_value=1.0, ori_value=1.0, count=0, start=0):
        pos = np.full((steps, 1), float(pos_value))
        ori = np.full((steps, 1), float(ori_value))
        if count:
            pos[start : start + count, 0] = 0.01
            ori[start : start + count, 0] = math.radians(5.0)
        return pos, ori

    kwargs = dict(position_m=0.05, orientation_rad=math.radians(20.0), hold_s=1.0, dt=dt, start_step=0)
    assert body_test._reached_mask(*trace(count=49), np.array([-1]), **kwargs)[0].item() is False
    assert body_test._reached_mask(*trace(count=50), np.array([-1]), **kwargs)[0].item() is True
    pos = np.full((steps, 1), 1.0)
    ori = np.full((steps, 1), 1.0)
    pos[0:30, 0] = 0.01
    ori[0:30, 0] = 0.0
    pos[31:61, 0] = 0.01
    ori[31:61, 0] = 0.0
    assert body_test._reached_mask(pos, ori, np.array([-1]), **kwargs)[0].item() is False
    assert body_test._reached_mask(*trace(count=50), np.array([80]), **kwargs)[0].item() is False
    pos, ori = trace(count=50)
    ori[10, 0] = math.radians(21.0)
    assert body_test._reached_mask(pos, ori, np.array([-1]), **kwargs)[0].item() is False
    pos, ori = trace(count=50)
    assert body_test._reached_mask(pos, ori, np.array([-1]), **{**kwargs, "start_step": 10})[0].item() is False


def test_training_targets_equal_the_training_sampler(tmp_path):
    torch = pytest.importorskip("torch")
    poses = np.array(
        [
            [0.0, 0.5, 0.5, 0.0, 0.0, 0.0],
            [0.2, 0.8, 0.7, 0.1, -0.1, 0.2],
            [-0.1, 1.0, 0.9, -0.2, 0.15, -0.1],
            [0.1, 0.3, 0.4, 0.05, 0.05, 0.05],
        ],
        dtype=np.float32,
    )
    path = tmp_path / "poses.npz"
    np.savez(path, poses=poses)
    ht = common._load_path(
        "_body_eval_hand_targets_test", common.REPO_ROOT / "policy/locomotion/tasks/whole_body_v1/hand_targets.py"
    )
    ops = common.torch_ops_module()
    cfg = common.task_config("joint_body_v1")

    def fk(q):
        pos, rot = ops.forward_kinematics(q)
        return pos, common._torch_quat_xyzw_from_matrix(rot)

    for family in ("reachable", "low", "high", "stowed"):
        gen = torch.Generator(device="cpu").manual_seed(77)
        sampler = ht.HandTargetSampler(
            cfg,
            torch.as_tensor(poses.copy()),
            fk,
            64,
            "cpu",
            generator=gen,
            default_arm_q=torch.zeros(6),
        )
        sampler.sample(None, family)
        pos, quat = sampler.current()
        ours = common.draw_training_hand_targets(
            family, 64, 77, "joint_body_v1", reachable_poses_path=path
        )
        np.testing.assert_allclose(ours["hand_pos"], pos.numpy(), atol=1e-6)
        np.testing.assert_allclose(ours["hand_quat"], quat.numpy(), atol=1e-6)
        again = common.draw_training_hand_targets(
            family, 64, 77, "joint_body_v1", reachable_poses_path=path
        )
        np.testing.assert_array_equal(ours["hand_pos"], again["hand_pos"])


def test_no_target_behind_robot_assertion(tmp_path, monkeypatch):
    cfg = common.load_eval_config("body_test.yaml")
    scenarios = {s["name"]: s for s in body_test.resolve_scenarios(cfg)}
    card = common.load_card("go2_arx5_joint_body_v1")
    replay = _synthetic_replay()
    assert common.assert_targets_forward(np.array([[0.2, 0.0, 0.0]]), 0.12, "x") == pytest.approx(0.2)
    with pytest.raises(ValueError):
        common.assert_targets_forward(np.array([[0.11, 0.0, 0.0]]), 0.12, "x")

    behind = np.array([[0.05, 0.0, 0.0]] * 4, dtype=np.float32)
    quat = np.tile(np.array([[0.0, 0.0, 0.0, 1.0]], dtype=np.float32), (4, 1))
    monkeypatch.setattr(
        body_test.common,
        "draw_training_hand_targets",
        lambda *a, **k: {"hand_pos": behind, "hand_quat": quat},
    )
    with pytest.raises(ValueError, match="not behind|not >"):
        body_test._scenario_command(scenarios["standing_low"], 4, cfg, card, replay)
    monkeypatch.setattr(
        body_test.common,
        "sample_hand_targets",
        lambda *a, **k: {"hand_pos": behind, "hand_quat": quat},
    )
    assert body_test._scenario_command(scenarios["old_official"], 4, cfg, card, replay)["hand_pos"].shape == (4, 3)


def test_word_success_is_gone_from_json_keys_and_file_names(tmp_path):
    cfg = common.load_eval_config("body_test.yaml")
    card = common.load_card("go2_arx5_joint_body_v1")
    scenario_names = [s["name"] for s in cfg["scenarios"]]
    rows = {
        name: {
            "name": name, "n": 4, "no_fall": 4, "no_fall_rate": 1.0,
            "no_fall_wilson": common.wilson_report(4, 4), "reached": 4, "reached_rate": 1.0,
            "reached_wilson": common.wilson_report(4, 4),
            "hand_position_error_m": {"median": 0.0, "p90": 0.0},
            "hand_orientation_error_deg": {"median": 0.0, "p90": 0.0},
            "tilt_deg": {"mean_roll": {"mean": 0.0}}, "log": None,
        }
        for name in scenario_names
    }
    args = SimpleNamespace(checkpoint=None, random_init=False)
    payload = body_test._compose_body_payload(
        args, "go2_arx5_joint_body_v1", card, cfg, rows, scenario_names,
        config_hash="abc123abc123", wall_clock_s=0.0,
    )
    assert "success" not in json.dumps(common.json_safe(payload)).lower()
    body_dir = tmp_path / "body_test"
    out_dir = tmp_path / "videos"
    name = "go2_arx5_joint_body_v1"
    _write_body_test_json(body_dir / f"body_test_{name}.json", name, _video_body_rows())
    plan = videos.plan_videos([name], body_dir, tmp_path / "fall", out_dir)

    def _keys(obj):
        if isinstance(obj, dict):
            for key, value in obj.items():
                yield str(key)
                yield from _keys(value)
        elif isinstance(obj, (list, tuple)):
            for item in obj:
                yield from _keys(item)

    assert all("success" not in key.lower() for key in _keys(plan))
    assert all(
        "success" not in c["name"].lower() and "success" not in Path(c["out"]).name.lower()
        for c in plan["clips"]
    )


def test_setup_check_writes_its_result_before_the_app_closes(tmp_path, monkeypatch):
    """The real app.close() ends the process; anything written after it is lost."""

    class _App:
        def close(self):
            raise SystemExit(0)

    real_parser = setup_check.build_parser
    monkeypatch.setattr(setup_check, "build_parser", lambda add_launcher=False: real_parser())
    monkeypatch.setattr(setup_check, "build_plan", lambda args: {"config_hash": "x"})
    monkeypatch.setattr(setup_check.common, "launch_app", lambda args, enable_cameras=None: _App())
    monkeypatch.setattr(
        setup_check, "run_simulator_checks", lambda args, card: {"checks": {}, "blocking": [], "warnings": []}
    )
    body = "go2_arx5_locomotion_v2_1"
    with pytest.raises(SystemExit):
        setup_check.main(["--body", body, "--out-dir", str(tmp_path)])
    payload = json.loads((tmp_path / f"body_setup_check_{body}.json").read_text(encoding="utf-8"))
    assert payload["setup_ok"] is True


def test_video_episode_ids_are_seed_ordered_and_reused_across_bodies(tmp_path):
    cfg = common.load_eval_config("body_test.yaml")
    reached = np.array([False, True, False, True, True, False, True, False])
    ids = body_test.select_video_episode_ids(reached, cfg)
    assert ids == [0, 1, 2, 3]
    other = tmp_path / "body_test_other_body.json"
    other.write_text(json.dumps({"bodies": {"other_body": {"scenarios": {
        "standing_normal": {"n": 8, "video_episode_ids": ids, "episode_records": []}
    }}}}))
    assert body_test.existing_video_episode_ids(tmp_path, "standing_normal", 8) == ids
    assert body_test.existing_video_episode_ids(tmp_path, "standing_normal", 256) is None
    assert body_test.existing_video_episode_ids(tmp_path, "standing_normal", 8, exclude_path=other) is None


def test_body_identity_tolerates_missing_target_task_config():
    cfg = dict(common.load_eval_config("body_test.yaml"))
    cfg["target_task_config"] = "joint_body_v2"
    args = SimpleNamespace(checkpoint=None, random_init=False, seed=42)
    card = common.load_card("go2_arx5_joint_body_v2")
    replay = _synthetic_replay()
    scenarios = body_test.resolve_scenarios(cfg)
    identity = body_test._body_identity(args, "go2_arx5_joint_body_v2", card, cfg, replay, scenarios)
    assert len(identity) == 12


def _video_main_mocks(monkeypatch, tmp_path, name, *, record_clip=None, replay_body=None):
    events = []

    class _App:
        def close(self):
            events.append("app_closed")

    class _Env:
        num_envs = 4
        device = "cpu"

        def close(self):
            events.append("env_closed")

    body_dir = tmp_path / "body_test"
    _write_body_test_json(body_dir / f"body_test_{name}.json", name, _video_body_rows())
    out_dir = tmp_path / "videos"
    monkeypatch.setattr(videos.common, "launch_app", lambda args, enable_cameras=True: _App())
    monkeypatch.setattr(
        videos.common, "setup_whole_body_play", lambda args, num_envs, capture=False: (_Env(), object())
    )
    monkeypatch.setattr(
        videos.common, "load_card", lambda body_name: {"_path": str(tmp_path / "card.yaml"), "checkpoint_path": "mock.pt"}
    )
    monkeypatch.setattr(videos.common, "load_body_backend", lambda *a, **k: SimpleNamespace())
    monkeypatch.setattr(videos, "_make_markers", lambda cfg: {})
    if record_clip is not None:
        monkeypatch.setattr(videos, "_record_clip", record_clip)
    if replay_body is not None:
        monkeypatch.setattr(videos, "_replay_body", replay_body)
    return body_dir, out_dir, events


def test_videos_probe_films_20_steps_writes_one_png_and_exits(tmp_path, monkeypatch):
    _stub_isaaclab_app(monkeypatch)
    name = "go2_arx5_joint_body_v1"
    calls = []

    def fake_replay_body(env, body, card, clip, entry, record, cfg, markers, *, stride, on_started=None,
                         max_steps=None, probe_png=None):
        calls.append((clip["name"], entry["body"], stride, max_steps, str(probe_png)))
        Path(probe_png).parent.mkdir(parents=True, exist_ok=True)
        Path(probe_png).write_bytes(b"png")
        return {"probe_png": str(probe_png), "black": False, "frame_stats": {"std": 10.0}}

    body_dir, out_dir, events = _video_main_mocks(monkeypatch, tmp_path, name, replay_body=fake_replay_body)
    rc = videos.main([
        "--body", name, "--body-json", str(body_dir), "--fall-json", str(tmp_path / "fall"),
        "--out-dir", str(out_dir), "--probe",
    ])
    assert rc == 0
    assert calls == [(f"{name}__standing_low__ep0000__reached", name, 1, 20, str(out_dir / "probe.png"))]
    assert (out_dir / "probe.png").read_bytes() == b"png"
    assert not (out_dir / "body_videos.json").exists()
    assert events == ["env_closed", "app_closed"]


def test_videos_black_clip_writes_videos_not_ok(tmp_path, monkeypatch, capsys):
    _stub_isaaclab_app(monkeypatch)
    name = "go2_arx5_joint_body_v1"

    def fake_record_clip(env, bodies_loaded, clip, cfg, markers, *, stride, fps, on_started=None):
        clip["status"] = "BLACK"
        clip["black"] = True
        print(f"[video] {clip['name']}: BLACK", flush=True)

    body_dir, out_dir, _ = _video_main_mocks(monkeypatch, tmp_path, name, record_clip=fake_record_clip)
    rc = videos.main([
        "--body", name, "--body-json", str(body_dir), "--fall-json", str(tmp_path / "fall"),
        "--out-dir", str(out_dir), "--max-clips", "1",
    ])
    assert rc == 0
    payload = json.loads((out_dir / "body_videos.json").read_text())
    assert payload["videos_ok"] is False and payload["status"] == "PARTIAL"
    assert payload["clips"][0]["status"] == "BLACK" and payload["clips"][0]["black"] is True
    assert "BLACK" in capsys.readouterr().out


def test_card_command_spec_is_selected_by_name_and_precise_config_resolves():
    import inspect

    card = dict(common.load_card("go2_arx5_joint_body_v4"))
    spec = common.command_specs_by_name()["precise_body_command"]
    card["command"] = {
        "spec": spec.name,
        "dim": spec.dim,
        "fields": common.command_spec_reference(spec.name),
    }
    common.validate_card(card)
    bad = dict(card)
    bad["command"] = {**card["command"], "spec": "not_a_spec"}
    with pytest.raises(ValueError, match="CommandSpec"):
        common.validate_card(bad)
    precise = common.task_config("precise_body_v1")
    assert precise["name"] == "precise_body_v1"
    assert "task_id" in inspect.signature(common.setup_whole_body_play).parameters
