"""Every Q4 ladder branch and boundary, on CPU (PLAN.md section 4, brief section 2)."""

from __future__ import annotations

import sys
from pathlib import Path

Q4 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Q4))

import q4_rules as R


def variant(rises, held=0, tags=None, slip=None, attempts=None):
    trials = []
    for i, rise in enumerate(rises):
        trial_tags = list((tags or {}).get(i, []))
        if i < held:
            trial_tags.append("HELD")
        trial = {"rise_mm": rise, "tags": trial_tags, "held": "HELD" in trial_tags}
        if slip is not None:
            trial["cube_slip_m"] = slip[i] if isinstance(slip, list) else slip
        trials.append(trial)
    return {"trials": trials, "held": held, "n": len(trials), "attempts": len(trials) if attempts is None else attempts}


def series(**variants):
    return {name: (value if isinstance(value, dict) else variant(value)) for name, value in variants.items()}


def rung1_all(**override):
    """A full rung-1 series where G0 and every other variant fail with a 24 mm rise unless overridden."""
    out = {name: variant([24.0, 23.0, 25.0]) for name in ["G0", "G1", "G2", "G3", "G4", "G5", "G6", "G7", "G8"]}
    out.update(override)
    return out


# --- rung 1 ----------------------------------------------------------------------------------------------------
def test_g0_holds_two_of_three_goes_to_rung2_with_g0_physics():
    d = R.rung1_decision(rung1_all(G0=variant([1.0, 1.2, 0.8], held=2)))
    assert d["decision"] == "GOTO_RUNG2" and d["next"] == "rung2" and d["adopt"] == "G0"


def test_exactly_two_of_three_is_a_hold_and_one_is_not():
    assert R.rung1_decision(rung1_all(G0=variant([1.0, 1.0, 1.0], held=2)))["adopt"] == "G0"
    assert R.rung1_decision(rung1_all(G0=variant([1.0, 1.0, 1.0], held=1)))["adopt"] != "G0"


def test_g0_fails_and_g3_holds_adopts_the_single_physics_fix():
    d = R.rung1_decision(rung1_all(G3=variant([1.0, 1.5, 0.5], held=2)))
    assert d["decision"] == "GOTO_RUNG2" and d["adopt"] == "G3"


def test_two_winners_tie_break_on_mean_rise_then_index():
    d = R.rung1_decision(rung1_all(G2=variant([4.0, 4.0, 4.0], held=2),
                                   G3=variant([2.0, 2.0, 2.0], held=2)))
    assert d["adopt"] == "G3"  # lower mean rise
    d = R.rung1_decision(rung1_all(G2=variant([2.0, 2.0, 2.0], held=2),
                                   G3=variant([2.0, 2.0, 2.0], held=2)))
    assert d["adopt"] == "G2"  # same held, same mean -> lower index


def test_only_g8_holds_runs_leave_one_out():
    d = R.rung1_decision(rung1_all(G8=variant([1.0, 1.0, 1.0], held=2)))
    assert d["decision"] == "RUN_LEAVE_ONE_OUT" and d["next"] == "rung1_loo"
    assert d["evidence"]["loo"] == [f"G8-G{i}" for i in range(1, 8)]


def test_g0_missing_is_a_stop():
    series_ = rung1_all()
    series_.pop("G0")
    assert R.rung1_decision(series_)["decision"] == "STOP"


def test_g8_missing_with_nothing_held_is_uncovered():
    series_ = rung1_all()
    series_.pop("G8")
    assert R.rung1_decision(series_)["decision"] == "STOP_UNCOVERED"


def test_penetration_branch_runs_g2_10mm_and_can_be_adopted():
    s = rung1_all(G8=variant([24.0, 24.0, 24.0], tags={0: ["PENETRATION"], 1: ["PENETRATION"]}))
    d = R.rung1_decision(s)
    assert d["decision"] == "RUN_EXTRA" and d["next"] == "G2_10mm"
    s["G2_10mm"] = variant([1.0, 1.0, 1.0], held=2)
    assert R.rung1_after_extra(s, "PENETRATION")["adopt"] == "G2_10mm"
    s["G2_10mm"] = variant([24.0, 24.0, 24.0])
    assert R.rung1_after_extra(s, "PENETRATION")["next"] == "rungR"


def test_penetration_branch_is_read_from_all_variants_when_g8_has_no_tag():
    s = rung1_all(G3=variant([24.0, 24.0, 24.0], tags={0: ["PENETRATION"]}))
    assert R.rung1_decision(s)["next"] == "G2_10mm"


def test_expelled_branch_runs_pad_boxes_with_friction():
    s = rung1_all(G8=variant([24.0, 24.0, 24.0], tags={0: ["EXPELLED"]}))
    d = R.rung1_decision(s)
    assert d["decision"] == "RUN_EXTRA" and d["next"] == "G2G3"
    s["G2G3"] = variant([1.0, 1.0, 1.0], held=2)
    assert R.rung1_after_extra(s, "EXPELLED")["adopt"] == "G2G3"


def test_blocked_with_slipping_runs_x10_then_half_speed():
    s = rung1_all(G8=variant([24.0, 24.0, 24.0], tags={0: ["BLOCKED"]}, slip=0.02))
    d = R.rung1_decision(s)
    assert d["decision"] == "RUN_EXTRA" and d["next"] == "G34x10"
    assert d["evidence"]["failure"]["kind"] == "BLOCKED"
    s["G34x10"] = variant([24.0, 24.0, 24.0], tags={0: ["BLOCKED"]})
    s["G34x10_half"] = variant([1.0, 1.0, 1.0], held=2)
    assert R.rung1_after_extra(s, "BLOCKED")["adopt"] == "G34x10_half"


def test_blocked_without_slipping_is_unexplained():
    s = rung1_all(G8=variant([24.0, 24.0, 24.0], tags={0: ["BLOCKED"]}, slip=0.0))
    assert R.rung1_decision(s)["next"] == "rungR"


def test_no_tag_goes_to_rung_r():
    s = rung1_all()
    d = R.rung1_decision(s)
    assert d["decision"] == "GOTO_RUNGR" and d["next"] == "rungR"


def test_leave_one_out_finds_removable_knobs_then_verifies():
    s = rung1_all(G8=variant([1.0, 1.0, 1.0], held=2))
    s["G8-G1"] = variant([1.0, 1.0, 1.0], held=2)
    s["G8-G2"] = variant([1.0, 1.0, 1.0], held=2)
    for i in (3, 4, 5, 6, 7):
        s[f"G8-G{i}"] = variant([24.0, 24.0, 24.0])
    d = R.rung1_loo_decision(s)
    assert d["decision"] == "RUN_VERIFY_MIN" and d["evidence"]["remove"] == ["G1", "G2"]
    s["G8_min"] = variant([1.0, 1.0, 1.0], held=2)
    assert R.rung1_min_decision(s)["adopt"] == "G8_min"
    s["G8_min"] = variant([24.0, 24.0, 24.0])
    assert R.rung1_min_decision(s)["adopt"] == "G8"


def test_leave_one_out_with_no_removable_knob_adopts_g8():
    s = rung1_all(G8=variant([1.0, 1.0, 1.0], held=2))
    for i in range(1, 8):
        s[f"G8-G{i}"] = variant([24.0, 24.0, 24.0])
    d = R.rung1_loo_decision(s)
    assert d["decision"] == "GOTO_RUNG2" and d["adopt"] == "G8"


def test_early_stop_only_when_g0_holds():
    assert R.rung1_can_stop_early(rung1_all(G0=variant([1.0, 1.0, 1.0], held=2)))
    assert not R.rung1_can_stop_early(rung1_all())


# --- rung 2 (coordinator update 2026-12-07: K0 = as_run) --------------------------------------------------------
def k_series(**override):
    out = {name: variant([23.0, 24.0, 22.0]) for name in ("K0", "K0z", "K1", "K2", "K3", "K3z")}
    out.update(override)
    return out


def test_k0_as_run_mean_under_10mm_stops_as_unstable():
    d = R.rung2_decision(k_series(K0=variant([9.0, 9.5, 9.0])), g0_held=False)
    assert d["decision"] == "STOP"
    assert "not stable" in d["reason"]


def test_k0z_under_10mm_is_a_finding_not_a_stop():
    d = R.rung2_decision(k_series(K0=variant([24.0, 24.0, 24.0]),
                                  K0z=variant([4.0, 4.0, 4.0]),
                                  K1=variant([2.0, 2.0, 2.0], held=2)), g0_held=True)
    assert d["decision"] == "GOTO_RUNG4" and d["adopt"] == "K1"


def test_k3z_under_10mm_is_also_only_a_finding():
    d = R.rung2_decision(k_series(K3z=variant([3.0, 3.0, 3.0]),
                                  K1=variant([2.0, 2.0, 2.0], held=2)), g0_held=True)
    assert d["decision"] == "GOTO_RUNG4"


def test_k0_exactly_10mm_is_stable_and_continues():
    d = R.rung2_decision(k_series(K0=variant([10.0, 10.0, 10.0]),
                                  K1=variant([1.0, 1.0, 1.0], held=2)), g0_held=False)
    assert d["decision"] == "GOTO_RUNG4" and d["adopt"] == "K1"


def test_any_rung2_variant_that_holds_is_adopted_with_k1_k2_preferred():
    d = R.rung2_decision(k_series(K0=variant([24.0, 24.0, 24.0]),
                                  K0z=variant([1.0, 1.0, 1.0], held=2),
                                  K2=variant([2.0, 2.0, 2.0], held=2)), g0_held=True)
    assert d["decision"] == "GOTO_RUNG4" and d["adopt"] == "K2"
    d = R.rung2_decision(k_series(K0=variant([24.0, 24.0, 24.0]),
                                  K0z=variant([1.0, 1.0, 1.0], held=2),
                                  K1=variant([24.0, 24.0, 24.0]), K2=variant([24.0, 24.0, 24.0])), g0_held=True)
    assert d["decision"] == "GOTO_RUNG4" and d["adopt"] == "K0z"


def test_k3_as_run_with_gains_x3_can_be_the_fix():
    d = R.rung2_decision(k_series(K0=variant([24.0, 24.0, 24.0]),
                                  K3=variant([1.0, 1.2, 0.8], held=2)), g0_held=True)
    assert d["decision"] == "GOTO_RUNG4" and d["adopt"] == "K3"


def test_k1_preferred_over_k2_on_held_then_lowest_rise():
    d = R.rung2_decision(k_series(K1=variant([1.0, 1.2, 0.8], held=2),
                                  K2=variant([0.5, 0.5, 0.5], held=3)), g0_held=True)
    assert d["adopt"] == "K2"
    d = R.rung2_decision(k_series(K1=variant([1.0, 1.0, 1.0], held=2),
                                  K2=variant([2.0, 2.0, 2.0], held=2)), g0_held=True)
    assert d["adopt"] == "K1"


def test_exactly_5mm_rise_is_not_gone_and_falls_in_the_gap():
    d = R.rung2_decision(k_series(K1=variant([5.0, 5.0, 5.0], held=2)), g0_held=True)
    assert d["decision"] == "STOP_UNCOVERED"
    assert "5.0" in d["reason"]


def test_exactly_15mm_with_g0_held_requests_absolute_ik():
    d = R.rung2_decision(k_series(K1=variant([15.0, 15.0, 15.0]),
                                  K2=variant([15.0, 15.0, 15.0])), g0_held=True)
    assert d["decision"] == "RUN_EXTRA" and d["next"] == "K_absIK"
    assert d["evidence"]["then"] == "STOP"


def test_high_rise_without_g0_holding_is_uncovered():
    d = R.rung2_decision(k_series(K1=variant([15.0, 15.0, 15.0]),
                                  K2=variant([15.0, 15.0, 15.0])), g0_held=False)
    assert d["decision"] == "STOP_UNCOVERED"


def test_after_absolute_ik_the_driver_stops():
    s = k_series(K_absIK=variant([1.0, 1.0, 1.0], held=2))
    assert R.rung2_after_absik(s)["decision"] == "STOP"


def test_rise_gone_but_not_held_goes_to_rung3():
    d = R.rung2_decision(k_series(K1=variant([3.0, 3.0, 3.0], held=1)), g0_held=True)
    assert d["decision"] == "GOTO_RUNG3" and d["next"] == "rung3"


def test_k0_missing_is_a_stop():
    s = k_series()
    s.pop("K0")
    assert R.rung2_decision(s, g0_held=True)["decision"] == "STOP"


def test_missing_k1_and_k2_is_uncovered_not_a_crash():
    s = {"K0": variant([23.0, 24.0, 22.0])}
    assert R.rung2_decision(s, g0_held=True)["decision"] == "STOP_UNCOVERED"


# --- rung 3 ----------------------------------------------------------------------------------------------------
def test_rung3_picks_most_held_then_lowest_rise():
    s = {name: variant([24.0, 24.0, 24.0]) for name in
         ("R3_off0", "R3_off-0.012", "R3_off-0.019", "R3_timing", "R3_mount0.0", "R3_mount0.07")}
    s["R3_off-0.012"] = variant([2.0, 2.0, 2.0], held=2)
    s["R3_off-0.019"] = variant([2.5, 2.5, 2.5], held=2)
    d = R.rung3_decision(s, list(s))
    assert d["decision"] == "GOTO_RUNG4" and d["adopt"] == "R3_off-0.012"


def test_rung3_with_nothing_run_is_uncovered():
    d = R.rung3_decision({}, ["R3_off0", "R3_off-0.012"])
    assert d["decision"] == "STOP_UNCOVERED"


# --- rung 4 and rung R -----------------------------------------------------------------------------------------
def test_acceptance_boundary_exactly_five_of_ten_passes():
    assert R.rung4_decision(5, 10)["decision"] == "ACCEPT_PASS"
    assert R.rung4_decision(4, 10)["decision"] == "ACCEPT_FAIL"


def test_acceptance_with_a_partial_run_is_a_failed_acceptance():
    # C2: a 9-trial acceptance is a failed acceptance run, not an uncovered result.
    d = R.rung4_decision(3, 9)
    assert d["decision"] == "ACCEPT_FAIL" and "incomplete" in d["reason"]


def test_rung_r_boundaries():
    assert R.rungr_decision(5, 10)["decision"] == "REF_STACK_FINE"
    assert R.rungr_decision(4, 10)["decision"] == "REF_STACK_PROBLEM"
    missing = R.rungr_decision(None, None, not_run_reason="no launcher")
    assert missing["decision"] == "STOP_UNCOVERED" and "no launcher" in missing["reason"]


def test_every_result_has_the_five_keys():
    results = [
        R.rung1_decision(rung1_all()),
        R.rung2_decision(k_series(), g0_held=True),
        R.rung3_decision({}, []),
        R.rung4_decision(5, 10),
        R.rungr_decision(5, 10),
    ]
    for doc in results:
        assert set(doc) == {"decision", "next", "adopt", "reason", "evidence"}, doc


# --- C2: a variant with fewer trials than requested never feeds a rule --------------------------------
def test_short_g0_is_not_available_so_rung1_stops():
    s = rung1_all(G0={"trials": [{"rise_mm": 1.0, "tags": ["HELD"], "held": True},
                                 {"rise_mm": 1.0, "tags": ["HELD"], "held": True}],
                     "held": 2, "attempts": 3})
    assert R.available(s, "G0") is False
    assert R.rung1_decision(s)["decision"] == "STOP"


def test_short_k1_is_never_adopted():
    s = k_series(K1={"trials": [{"rise_mm": 0.5, "tags": ["HELD"], "held": True},
                                {"rise_mm": 0.5, "tags": ["HELD"], "held": True}],
                    "held": 2, "attempts": 3})
    d = R.rung2_decision(s, g0_held=True)
    assert d["decision"] != "GOTO_RUNG4"


def test_a_short_rung3_variant_is_not_compared():
    s = {name: variant([24.0, 24.0, 24.0]) for name in
         ("R3_off0", "R3_off-0.012", "R3_off-0.019", "R3_timing", "R3_mount0.0", "R3_mount0.07")}
    s["R3_off-0.012"] = {"trials": [{"rise_mm": 2.0, "tags": ["HELD", "HELD"], "held": True},
                                    {"rise_mm": 2.0, "tags": ["HELD"], "held": True}],
                         "held": 2, "attempts": 3}
    assert R.rung3_decision(s, list(s))["adopt"] != "R3_off-0.012"


# --- H1: a perfect 0.0 mm rise must win, not read as "no result" --------------------------------------
def test_zero_rise_k1_is_adopted_over_a_worse_k2():
    d = R.rung2_decision(k_series(K1=variant([0.0, 0.0, 0.0], held=2),
                                  K2=variant([24.0, 24.0, 24.0])), g0_held=True)
    assert d["decision"] == "GOTO_RUNG4" and d["adopt"] == "K1"


def test_zero_rise_wins_rung3_tie_break():
    s = {name: variant([4.0, 4.0, 4.0]) for name in
         ("R3_off0", "R3_off-0.012", "R3_off-0.019", "R3_timing", "R3_mount0.0", "R3_mount0.07")}
    s["R3_off0"] = variant([0.0, 0.0, 0.0], held=2)
    s["R3_off-0.012"] = variant([2.0, 2.0, 2.0], held=2)
    assert R.rung3_decision(s, list(s))["adopt"] == "R3_off0"
