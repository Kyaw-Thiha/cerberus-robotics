"""Pure rule tests for the unit ladder, the go file, phase B goals and training checks."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location("_s27_rules", REPO / "scripts/box/s27_rules.py")
rules = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(rules)
LADDER = yaml.safe_load((REPO / "scripts/box/ladder.yaml").read_text(encoding="utf-8"))


def _rec(success=True, slip=0.0005, deep=True, area="near", **kw):
    possible = 0.015
    depth = possible * 0.9 if deep else possible * 0.2
    base = {
        "success": success, "slip_m": slip, "area": area,
        "diagnostics": {
            "hold_depth_m": depth, "hold_depth_possible_m": possible,
            "object_slip_m": slip, "retries": 0 if success else 1,
            "fail_reason": None if success else "slip",
        },
    }
    base.update(kw)
    return base


def test_deep_hold_uses_reported_threshold_or_config_fraction():
    frac = LADDER["deep_hold_fraction"]
    assert rules.deep_hold({"diagnostics": {"hold_depth_m": 0.011, "hold_depth_possible_m": 0.015}}, frac)
    assert not rules.deep_hold({"diagnostics": {"hold_depth_m": 0.005, "hold_depth_possible_m": 0.015}}, frac)
    assert rules.deep_hold(
        {"diagnostics": {"hold_depth_m": 0.009, "hold_depth_threshold_m": 0.008}}, frac
    )
    assert not rules.deep_hold({"diagnostics": {"hold_depth_m": None, "hold_depth_possible_m": 0.015}}, frac)


def test_step1_passes_only_with_small_slip_and_nothing_lost():
    cfg = LADDER
    records = [_rec() for _ in range(20)]
    decision = rules.evaluate_step("1", records, cfg, 20)
    assert decision["status"] == "passed" and decision["report"] == "passed 20 of 20"
    bad = records[:4] + [_rec(slip=0.004, success=False)]
    decision = rules.evaluate_step("1", bad, cfg, 20)
    assert decision["status"] == "stopped"
    assert decision["report"].startswith("stopped at 5 of 20")
    full_bad = bad + records[5:]
    assert rules.evaluate_step("1", full_bad, cfg, 20)["status"] == "failed"
    lost = records[:2] + [_rec(success=False, lost=True)]
    assert rules.evaluate_step("1", lost, cfg, 20)["tries_done"] == 3


def test_step2_needs_four_of_five_and_all_kept_holds_deep():
    cfg = LADDER
    records = [_rec(), _rec(), _rec(), _rec(success=False, slip=0.01, deep=False), _rec()]
    decision = rules.evaluate_step("2", records, cfg, 5)
    assert decision["status"] == "passed" and decision["successes"] == 4
    shallow = [_rec(), _rec(deep=False), _rec(), _rec(), _rec(success=False, deep=False)]
    decision = rules.evaluate_step("2", shallow, cfg, 5)
    assert decision["status"] == "failed" and "not deep" in decision["reason"]
    decision = rules.evaluate_step("2", shallow[:2], cfg, 5)
    assert decision["status"] == "stopped" and "not deep" in decision["reason"]
    two_fails = [_rec(success=False, deep=False), _rec(success=False, deep=False), _rec(), _rec(), _rec()]
    decision = rules.evaluate_step("2", two_fails, cfg, 5)
    assert decision["status"] == "failed"
    decision = rules.evaluate_step("2", two_fails[:2], cfg, 5)
    assert decision["status"] == "stopped"
    assert decision["report"].startswith("stopped at 2 of 5")
    one_fail = [_rec(success=False, deep=False), _rec(), _rec(), _rec(), _rec()]
    assert rules.evaluate_step("2", one_fail, cfg, 5)["status"] == "passed"


def test_step3_needs_eight_of_ten_and_failures_not_in_one_area():
    cfg = LADDER
    ok = [_rec(area=f"a{i}") for i in range(8)] + [
        _rec(success=False, deep=False, area="left"), _rec(success=False, deep=False, area="right")]
    decision = rules.evaluate_step("3", ok, cfg, 10)
    assert decision["status"] == "passed" and decision["successes"] == 8
    one_area = [_rec(area=f"a{i}") for i in range(8)] + [
        _rec(success=False, deep=False, area="left"), _rec(success=False, deep=False, area="left")]
    decision = rules.evaluate_step("3", one_area, cfg, 10)
    assert decision["status"] == "failed" and "one area" in decision["reason"]
    early = [_rec(success=False, deep=False, area=f"a{i}") for i in range(3)]
    decision = rules.evaluate_step("3", early, cfg, 10)
    assert decision["status"] == "stopped"
    assert decision["report"].startswith("stopped at 3 of 10")
    single_stuck = [_rec(success=False, deep=False, area="near")]
    decision = rules.evaluate_step("3", single_stuck, cfg, 10, remaining_areas=["near"] * 9)
    assert decision["status"] == "running"
    stuck = [_rec(success=False, deep=False, area="near"),
             _rec(success=False, deep=False, area="near")]
    decision = rules.evaluate_step("3", stuck, cfg, 10, remaining_areas=["near"] * 8)
    assert decision["status"] == "stopped"


def test_step3_single_failure_is_not_all_in_one_area():
    cfg = LADDER
    records = [_rec(area=f"a{i}") for i in range(9)] + [
        _rec(success=False, deep=False, area="left")]
    decision = rules.evaluate_step("3", records, cfg, 10)
    assert decision["status"] == "passed" and decision["successes"] == 9


def test_setting_rules_gate_and_early_stop():
    cfg = LADDER
    pass5 = [_rec() for _ in range(5)]
    fail2 = [_rec(success=False, deep=False) for _ in range(5)]
    rules_b2 = [
        {"start_setting": 0, "step": "2", "total": 5, "gate": True},
        {"start_setting": 1, "step": "scored", "total": 50, "gate": False},
    ]
    out = rules.evaluate_setting_rules([fail2, pass5, pass5, pass5, pass5, pass5], rules_b2, cfg)
    assert out["executed"] == [0]
    assert out["outcomes"][0]["status"] != "passed"
    assert set(out["skipped"]) == {1, 2, 3, 4, 5}
    scored_rule = [{"start_setting": 0, "step": "scored", "total": 50, "gate": False}]
    batch0 = [_rec() for _ in range(9)] + [_rec(success=False, deep=False)]
    batch1 = [_rec(success=False, deep=False) for _ in range(5)] + [_rec() for _ in range(5)]
    batches = [batch0, batch1, pass5 + pass5, pass5 + pass5, pass5 + pass5]
    report_only = [{**rules_b2[0], "gate": False, "report_only": True}, *rules_b2[1:]]
    assert rules.evaluate_setting_rules([fail2, pass5, pass5, pass5, pass5, pass5], report_only, cfg)["skipped"] == {}
    out2 = rules.evaluate_setting_rules(batches, scored_rule, cfg)
    assert out2["executed"] == [0, 1]
    assert set(out2["skipped"]) == {2, 3, 4}
    assert out2["outcomes"][0]["status"] == "stopped"
    assert out2["outcomes"][0]["report"].startswith("stopped at 20 of 50")
    assert out2["outcomes"][0]["successes"] == 14


def test_scored_stops_at_sixth_failure_and_needs_45_of_50():
    cfg = LADDER
    passing = [_rec(success=i < 45, deep=i < 45, slip=0.0005 if i < 45 else 0.01) for i in range(50)]
    decision = rules.evaluate_step("scored", passing, cfg, 50)
    assert decision["status"] == "passed" and decision["successes"] == 45
    early = [_rec() for _ in range(5)] + [_rec(success=False, deep=False) for _ in range(6)]
    decision = rules.evaluate_step("scored", early, cfg, 50)
    assert decision["status"] == "stopped"
    assert decision["report"].startswith("stopped at 11 of 50")
    assert "11 of 50" in decision["report"]
    assert "%" not in decision["report"] and "rate" not in decision["report"].lower()


def test_step_gate_and_no_force_for_scored():
    assert rules.step_gate("1", [])[0]
    assert not rules.step_gate("2", [])[0]
    assert rules.step_gate("2", ["1"])[0]
    assert not rules.step_gate("3", ["1"])[0]
    assert rules.step_gate("3", ["1", "2"])[0]
    ok, why = rules.step_gate("scored", ["1", "2", "3"])
    assert not ok and "phase B" in why


def test_fix_allowed_caps_at_three():
    assert rules.fix_allowed(0, 3) and rules.fix_allowed(2, 3)
    assert not rules.fix_allowed(3, 3)


def _go_doc(**overrides):
    doc = {
        "skills": ["floor_pick", "drawer"],
        "bodies": {
            "joint": {
                "card": "go2_arx5_joint_body_v6_candidate",
                "checkpoint": "data:s27/checkpoints/v6/model_200.pt",
                "fallback": {"card": "go2_arx5_joint_body_v5",
                             "checkpoint": "data:s26/checkpoints/J2/train/model_8977.pt"},
            },
            "separate": {
                "card": "go2_arx5_separate_body_practice_v2",
                "checkpoint": "data:s27/checkpoints/sep/model_200.pt",
                "fallback": {"card": "go2_arx5_separate_body_practice",
                             "checkpoint": "data:s26/checkpoints/J2b/train/model_1000.pt"},
            },
        },
    }
    doc.update(overrides)
    return doc


def test_go_file_validation_and_b2_body_choice():
    check = rules.validate_go_file(_go_doc(), LADDER["skills"])
    assert check["valid"], check["errors"]
    assert check["skills"] == ["drawer", "floor_pick"]
    bad = rules.validate_go_file({"skills": ["floor_pick"]}, LADDER["skills"])
    assert not bad["valid"]
    bad_skill = rules.validate_go_file(_go_doc(skills=["floor_pick", "weld"]), LADDER["skills"])
    assert not bad_skill["valid"] and any("weld" in e for e in bad_skill["errors"])
    compact = {"skills": ["floor_pick"],
               "bodies": {"joint": "data:s26/checkpoints/J2/train/model_8977.pt",
                          "separate": "data:s26/checkpoints/J2b/train/model_1000.pt"}}
    defaults = {
        "joint": {"card": "go2_arx5_joint_body_v6_candidate", "fallback_card": "go2_arx5_joint_body_v5",
                  "fallback_checkpoint": "data:s26/checkpoints/J2/train/model_8977.pt"},
        "separate": {"card": "go2_arx5_separate_body_practice_v2",
                     "fallback_card": "go2_arx5_separate_body_practice",
                     "fallback_checkpoint": "data:s26/checkpoints/J2b/train/model_1000.pt"},
    }
    assert rules.validate_go_file(compact, LADDER["skills"], defaults)["valid"]
    go = rules.validate_go_file(_go_doc(), LADDER["skills"])
    b1 = {"bodies": {"joint": {"goals_met": False}, "separate": {"goals_met": True}}}
    joint = rules.select_b2_body(b1, "joint", go["bodies"])
    sep = rules.select_b2_body(b1, "separate", go["bodies"])
    assert joint["card"] == "go2_arx5_joint_body_v5" and not joint["used_candidate"]
    assert sep["card"] == "go2_arx5_separate_body_practice_v2" and sep["used_candidate"]


def _speed_doc(forward=0.16, drift=0.01):
    cells = {
        "forward_0p2": {"asked": 0.2, "mean": forward, "sd": 0.01, "n": 256, "falls": 0},
        "forward_0p1": {"asked": 0.1, "mean": 0.07, "sd": 0.01, "n": 256, "falls": 0},
        "forward_0p3": {"asked": 0.3, "mean": 0.25, "sd": 0.01, "n": 256, "falls": 0},
    }
    return {"cells": cells, "standing_drift": {"mean_m": drift, "n": 256},
            "reach": {"share": 0.97, "n": 256, "falls": 0}}


def test_b1_goals_v6_and_separate_references():
    scenarios = {
        "standing_normal": {"reached_rate": 0.97, "no_fall_rate": 0.99},
        "standing_low": {"reached_rate": 0.96, "no_fall_rate": 0.99},
        "standing_floor": {"reached_rate": 0.94, "no_fall_rate": 0.99},
        "walking_reach": {"reached_rate": 0.92, "no_fall_rate": 0.99},
    }
    terrain = {cell: {"success_rate": 0.96, "no_fall_rate": 0.99}
               for cell in ("stairs_10_up", "stairs_10_down", "stairs_15_up", "stairs_15_down", "box_20")}
    good = rules.evaluate_b1_body("joint", scenarios, terrain, _speed_doc(), LADDER)
    assert good["goals_met"], good["missed_goals"]
    slow = rules.evaluate_b1_body("joint", scenarios, terrain, _speed_doc(forward=0.12), LADDER)
    assert not slow["goals_met"]
    assert "speed:forward_0p2" in slow["missed_goals"]
    drift = rules.evaluate_b1_body("joint", scenarios, terrain, _speed_doc(drift=0.03), LADDER)
    assert "standing_drift" in drift["missed_goals"]
    sep_scenarios = {
        "standing_normal": {"reached_rate": 0.99, "no_fall_rate": 0.99},
        "standing_low": {"reached_rate": 0.99, "no_fall_rate": 0.99},
        "standing_floor": {"reached_rate": 0.995, "no_fall_rate": 0.99},
        "walking_reach": {"reached_rate": 0.99, "no_fall_rate": 0.99},
    }
    sep_terrain = {cell: {"success_rate": 0.99, "no_fall_rate": 0.99}
                   for cell in ("stairs_10_up", "stairs_10_down", "stairs_15_up", "stairs_15_down", "box_20")}
    sep_ok = rules.evaluate_b1_body("separate", sep_scenarios, sep_terrain, _speed_doc(), LADDER)
    assert sep_ok["goals_met"], sep_ok["missed_goals"]
    sep_scenarios["standing_normal"]["reached_rate"] = 0.95
    sep = rules.evaluate_b1_body("separate", sep_scenarios, sep_terrain, _speed_doc(), LADDER)
    assert not sep["goals_met"] and "standing_normal" in sep["missed_goals"]


def test_training_checks_table_and_speed_loss_pause():
    cfg = LADDER
    assert rules.speed_loss_pauses(1000.0, 400.0, 0.5)
    assert not rules.speed_loss_pauses(1000.0, 500.0, 0.5)
    assert not rules.speed_loss_pauses(None, 500.0, 0.5)
    base = {"reach_normal_rate": 0.97, "fall_rate": 0.01}
    assert rules.training_decision([{**base, "speed_mps": 0.16}], 0.5, 1.8, cfg)["action"] == "go_on"
    goal = rules.training_decision([{**base, "speed_mps": 0.15}, {**base, "speed_mps": 0.15}],
                                   0.8, 1.8, cfg)
    assert goal["action"] == "goal_met"
    half = rules.training_decision([{**base, "speed_mps": 0.09}, {**base, "speed_mps": 0.08}],
                                   1.0, 1.8, cfg)
    assert half["action"] == "stop_lane" and "half time" in half["reason"]
    rising = rules.training_decision([{**base, "speed_mps": 0.08}, {**base, "speed_mps": 0.11}],
                                     1.0, 1.8, cfg)
    assert rising["action"] == "go_on"
    reach = rules.training_decision([{**base, "reach_normal_rate": 0.90, "speed_mps": 0.18}],
                                    1.2, 1.8, cfg)
    assert reach["action"] == "stop_lane" and reach["keep_last_good"]
    falls = rules.training_decision([{**base, "fall_rate": 0.06, "speed_mps": 0.18}],
                                    1.2, 1.8, cfg)
    assert falls["action"] == "stop_lane"


def test_ladder_steps_ready_needs_steps_1_and_2_on_every_card():
    state = {"passed": {
        "a|floor_pick": ["1", "2"], "b|floor_pick": ["1", "2"],
        "a|drawer": ["1", "2"], "b|drawer": ["1"],
    }}
    assert not rules.ladder_steps_ready(state, ["floor_pick", "drawer"], ["a", "b"])
    state["passed"]["b|drawer"] = ["1", "2"]
    assert rules.ladder_steps_ready(state, ["floor_pick", "drawer"], ["a", "b"])
    assert not rules.ladder_steps_ready(state, ["floor_pick"], [])


def test_b1_skipped_stairs_decides_on_measured_goals_only():
    scenarios = {
        "standing_normal": {"reached_rate": 0.99, "no_fall_rate": 0.99},
        "standing_low": {"reached_rate": 0.99, "no_fall_rate": 0.99},
        "standing_floor": {"reached_rate": 0.99, "no_fall_rate": 0.99},
        "walking_reach": {"reached_rate": 0.99, "no_fall_rate": 0.99},
    }
    ev = rules.evaluate_b1_body("joint", scenarios, {}, _speed_doc(), LADDER,
                                skipped_tests=["stairs"])
    assert ev["goals_met"], ev["missed_goals"]
    assert ev["not_measured"] and all("stairs" in n or "box_20" in n for n in ev["not_measured"])
    assert "measured goals only" in ev["decision_basis"]
    go = rules.validate_go_file(_go_doc(), LADDER["skills"])
    b1 = {"bodies": {"joint": ev, "separate": dict(ev, kind="separate")}}
    chosen = rules.select_b2_body(b1, "joint", go["bodies"])
    assert chosen["decision_basis"].startswith("measured goals only")
    assert chosen["not_measured"]
