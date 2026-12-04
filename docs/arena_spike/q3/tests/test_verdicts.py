"""Unit tests for every tag and every branch in :mod:`verdicts` (Track Q3 Stage 0d).

Synthetic metrics only: no Isaac, no GPU. Every branch of the Stage-1 tree in the brief has one test that would fail
if the rule were inverted or the threshold moved.
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import verdicts as V

WIDTH = 0.052


def trial(**close_over):
    base = {
        "variant": "V0",
        "trial": 0,
        "cube_width_m": WIDTH,
        "close": {
            "sep_end_m": WIDTH,
            "stopped_s": 1.0,
            "at_limit": False,
            "cube_disp_m": 0.001,
            "finger_travel_m": {"joint7": 0.018, "joint8": 0.018},
            "force_filtered_n": {"joint7": 5.0, "joint8": 5.0},
            "force_raw_n": {"link7": 5.0, "link8": 5.0},
            "pads_in_sensor": True,
            "pads_with_contact": 2,
        },
        "lift": {"cube_z_rise_m": 0.0, "pad_mid_dist_top_m": 0.05, "stable_s": 0.0},
    }
    base["close"].update(close_over)
    return base


def held_trial():
    t = trial()
    t["lift"] = {"cube_z_rise_m": 0.09, "pad_mid_dist_top_m": 0.004, "stable_s": 1.2}
    return t


def summary(trials):
    return V.summarize_variant(trials)


# --- tags -----------------------------------------------------------------------------------------------------

def test_held_requires_rise_radius_and_stability():
    assert "HELD" in V.trial_tags(held_trial())
    t = held_trial()
    t["lift"]["pad_mid_dist_top_m"] = 0.02
    assert "HELD" not in V.trial_tags(t)
    t = held_trial()
    t["lift"]["cube_z_rise_m"] = 0.05
    assert "HELD" not in V.trial_tags(t)
    t = held_trial()
    t["lift"]["stable_s"] = 0.4
    assert "HELD" not in V.trial_tags(t)


def test_blocked_needs_width_match_stop_and_no_limit():
    assert "BLOCKED" in V.trial_tags(trial(sep_end_m=WIDTH + 0.002))
    assert "BLOCKED" not in V.trial_tags(trial(sep_end_m=WIDTH + 0.010))
    assert "BLOCKED" not in V.trial_tags(trial(stopped_s=0.2))
    assert "BLOCKED" not in V.trial_tags(trial(at_limit=True))


def test_penetration_requires_short_separation_and_still_cube():
    assert "PENETRATION" in V.trial_tags(trial(sep_end_m=WIDTH - 0.01, cube_disp_m=0.002))
    assert "PENETRATION" not in V.trial_tags(trial(sep_end_m=WIDTH - 0.01, cube_disp_m=0.04))


def test_expelled_threshold():
    assert "EXPELLED" in V.trial_tags(trial(cube_disp_m=0.021))
    assert "EXPELLED" not in V.trial_tags(trial(cube_disp_m=0.019))


def test_one_finger_ratio():
    assert "ONE_FINGER" in V.trial_tags(trial(finger_travel_m={"joint7": 0.030, "joint8": 0.005}))
    assert "ONE_FINGER" not in V.trial_tags(trial(finger_travel_m={"joint7": 0.030, "joint8": 0.012}))


def test_contact_ok_needs_both_pads():
    assert "CONTACT_OK" in V.trial_tags(trial())
    assert "CONTACT_OK" not in V.trial_tags(trial(force_filtered_n={"joint7": 5.0, "joint8": 0.2}))


def test_sensor_mismatch_three_ways():
    assert "CONTACT_SENSOR_MISMATCH" in V.trial_tags(trial(pads_in_sensor=False))
    assert "CONTACT_SENSOR_MISMATCH" in V.trial_tags(
        trial(force_filtered_n={"joint7": 0.0, "joint8": 0.0})
    )
    assert "CONTACT_SENSOR_MISMATCH" not in V.trial_tags(
        trial(force_raw_n={"link7": 0.0, "link8": 0.0},
              force_filtered_n={"joint7": 0.0, "joint8": 0.0})
    )


# --- branches -------------------------------------------------------------------------------------------------

def test_branch_v0_holds_goes_to_stage3():
    res = {"V0": summary([held_trial() for _ in range(3)])}
    out = V.branch_s1(res)
    assert out["verdict_tag"] == "HELD_BASELINE"
    assert out["next_stage"] == "stage3"


def test_branch_single_lead_wins_over_sink():
    res = {
        "V0": summary([trial() for _ in range(3)]),
        "V1": summary([held_trial() for _ in range(2)] + [trial()]),
        "V8": summary([held_trial() for _ in range(3)]),
    }
    out = V.branch_s1(res)
    assert out["next_stage"] == "stage3"
    assert out["lead_variant"] == "V1"


def test_branch_sink_only_runs_leave_one_out():
    res = {
        "V0": summary([trial() for _ in range(3)]),
        "V1": summary([trial() for _ in range(3)]),
        "V8": summary([held_trial() for _ in range(3)]),
    }
    out = V.branch_s1(res)
    assert out["next_stage"] == "s1_loo"
    assert out["verdict_tag"] == "KITCHEN_SINK"


def test_branch_penetration_majority_runs_pad_boxes():
    bad = [trial(sep_end_m=WIDTH - 0.01, cube_disp_m=0.001) for _ in range(3)]
    res = {"V0": summary(bad), "V8": summary(bad)}
    out = V.branch_s1(res)
    assert out["verdict_tag"] == "PENETRATION"
    assert out["next_stage"] == "s1b"


def test_branch_one_finger_majority_runs_s1c():
    bad = [trial(finger_travel_m={"joint7": 0.03, "joint8": 0.002}) for _ in range(3)]
    res = {"V0": summary(bad)}
    out = V.branch_s1(res)
    assert out["verdict_tag"] == "ONE_FINGER"
    assert out["next_stage"] == "s1c"


def test_branch_expelled_one_pad_goes_to_geometry():
    bad = [
        trial(cube_disp_m=0.03, pads_with_contact=1,
              force_filtered_n={"joint7": 5.0, "joint8": 0.0})
        for _ in range(3)
    ]
    res = {"V0": summary(bad)}
    out = V.branch_s1(res)
    assert out["verdict_tag"] == "EXPELLED_ONE_PAD"
    assert out["next_stage"] == "stage3"
    assert "geometry_only" in out["actions"]


def test_branch_blocked_with_contact_extends_force():
    bad = [trial(sep_end_m=WIDTH + 0.001) for _ in range(3)]
    res = {"V0": summary(bad)}
    out = V.branch_s1(res)
    assert out["verdict_tag"] == "BLOCKED_NO_HOLD"
    assert out["next_stage"] == "s1_extend"


def test_branch_sensor_mismatch_first():
    bad = [trial(pads_in_sensor=False) for _ in range(3)]
    res = {
        "V0": summary(bad),
        "V1": summary([held_trial() for _ in range(3)]),
    }
    out = V.branch_s1(res)
    assert out["next_stage"] == "s1b_fix_sensor"


def test_branch_no_explanation_goes_to_stage5_with_attach_first():
    # Cube moves 5 mm, separation far from the cube (pads on air), no contact at all.
    bad = [
        trial(sep_end_m=0.006, cube_disp_m=0.015,
              force_filtered_n={"joint7": 0.0, "joint8": 0.0},
              force_raw_n={"link7": 0.0, "link8": 0.0}, pads_with_contact=0)
        for _ in range(3)
    ]
    res = {"V0": summary(bad)}
    out = V.branch_s1(res)
    assert out["verdict_tag"] == "NO_EXPLANATION"
    assert out["next_stage"] == "stage5"
    assert out["actions"][0] == "run:attach_test"


def test_summarize_is_pure_and_does_not_mutate():
    t = held_trial()
    before = copy.deepcopy(t)
    V.summarize_variant([t])
    assert t == before


def test_verdict_json_has_required_fields():
    doc = V.verdict_json("S1", "V0", {"x": 1}, "LEAD", "stage3", ["a.json"])
    for key in ("stage", "variant", "metrics", "verdict_tag", "next_stage", "evidence_paths"):
        assert key in doc


# --- geometry branch (pads measured off the cube) -------------------------------------------------------------

def _untagged_results():
    # separation far from the width and a 15 mm cube move: no tag fires.
    bad = [trial(sep_end_m=0.030, cube_disp_m=0.015,
                 force_filtered_n={"joint7": 0.0, "joint8": 0.0},
                 force_raw_n={"link7": 0.0, "link8": 0.0}, pads_with_contact=0) for _ in range(3)]
    return {"V0": summary(bad)}


def test_geometry_offset_routes_to_z_test():
    geo = {"close_axis_offset_m": 0.00025, "approach_axis_offset_m": 0.0239}
    out = V.branch_s1(_untagged_results(), geometry=geo)
    assert out["verdict_tag"] == "GEOMETRY_OFFSET"
    assert out["next_stage"] == "s2z"
    assert any("z_offset" in a for a in out["actions"])


def test_small_geometry_offset_keeps_the_old_fallback():
    geo = {"close_axis_offset_m": 0.001, "approach_axis_offset_m": 0.002}
    out = V.branch_s1(_untagged_results(), geometry=geo)
    assert out["verdict_tag"] == "NO_EXPLANATION"
    assert out["next_stage"] == "stage5"


def test_no_geometry_unchanged():
    out = V.branch_s1(_untagged_results(), geometry=None)
    assert out["next_stage"] == "stage5"
