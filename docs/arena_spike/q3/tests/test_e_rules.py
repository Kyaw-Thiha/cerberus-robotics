"""Every pre-registered E-series branch, on CPU (Track Q3 review item 4)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import q3_e_rules as E


def variant(rises, held=0, tags=None):
    trials = [{"eef_rise_mm": r, "tags": (tags or (["HELD"] if i < held else []))} for i, r in enumerate(rises)]
    return {"trials_detail": trials, "held": held, "trials": len(trials)}


def series(**variants):
    return {name: variant(*value) if isinstance(value, tuple) else variant(value)
            for name, value in variants.items()}


# --- R4 ---------------------------------------------------------------------------------------------------------
def test_r4_fires_below_10mm_and_stops():
    out = E.rule_after_e4(series(E4=([4.0, 5.0, 3.0], 0)))
    assert out["rule"] == "R4" and out["fired"] and out["action"] == "stop"
    assert out["spread"]["range_mm"] == 2.0


def test_r4_does_not_fire_when_stage_a_repeats():
    out = E.rule_after_e4(series(E4=([22.0, 24.0, 21.0], 0)))
    assert not out["fired"]


def test_r4_no_measurement_does_not_stop():
    out = E.rule_after_e4(series(E4=([None], 0)))
    assert not out["fired"]


# --- R5 ---------------------------------------------------------------------------------------------------------
def test_r5_h1_support():
    out = E.rule_after_e5(series(E5=([3.0, 4.0, 2.0], 2)))
    assert out["tag"] == "R5_H1_SUPPORT" and out["fired"]


def test_r5_low_rise_without_holds_is_intermediate():
    out = E.rule_after_e5(series(E5=([3.0, 4.0, 2.0], 0)))
    assert out["tag"] == "R5_INTERMEDIATE" and not out["fired"]


def test_r5_wedge_not_primary_at_15mm():
    out = E.rule_after_e5(series(E5=([16.0, 20.0, 15.0], 0)))
    assert out["tag"] == "R5_WEDGE_NOT_PRIMARY"


def test_r5_intermediate_between_5_and_15():
    out = E.rule_after_e5(series(E5=([9.0, 10.0, 8.0], 3)))
    assert out["tag"] == "R5_INTERMEDIATE"


# --- R1 ---------------------------------------------------------------------------------------------------------
def test_r1_arm_hold_chain_after_a_high_no_cube_rise():
    out = E.rule_after_fixed(series(E0=([22.0, 23.0, 21.0], 0), E4=([24.0, 25.0, 24.0], 0),
                                    E2=([23.0, 24.0, 23.0], 0)))
    assert out["rule"] == "R1" and out["action"] == "arm_hold_chain"
    assert [s["spec"]["arm_drive_scale"] for s in out["screen"]] == [3.0, 10.0]
    assert all(s["spec"]["cube"] == "none" for s in out["screen"])
    assert out["repeat_offsets"] == [0.0, -0.012]
    assert out["stop_below_mm"] == 5.0


# --- R2 ---------------------------------------------------------------------------------------------------------
def test_r2_wedge_confirmed():
    out = E.rule_after_fixed(series(E0=([2.0, 3.0, 1.0], 0), E4=([24.0, 25.0, 23.0], 0),
                                    E2=([2.0, 3.0, 2.0], 0)))
    assert out["rule"] == "R2" and out["action"] == "wedge_confirmed"
    assert out["offsets"] == [-0.012, -0.019] and out["best10"] is True


# --- R3 ---------------------------------------------------------------------------------------------------------
def test_r3_flat_pad_contact():
    out = E.rule_after_fixed(series(E0=([2.0, 1.0, 3.0], 0), E4=([24.0, 23.0, 25.0], 0),
                                    E2=([18.0, 20.0, 16.0], 0)))
    assert out["rule"] == "R3" and out["action"] == "flat_pad_contact"
    assert out["variant"]["spec"]["pad_friction"] == 2.0


def test_anything_else_stops():
    out = E.rule_after_fixed(series(E0=([7.0, 8.0, 6.0], 0), E4=([24.0, 23.0, 25.0], 0),
                                    E2=([8.0, 9.0, 7.0], 0)))
    assert out["rule"] == "NONE" and out["action"] == "stop"


def test_e4_below_15_with_low_e0_and_e2_does_not_confirm_the_wedge():
    out = E.rule_after_fixed(series(E0=([2.0, 1.0, 2.0], 0), E4=([10.0, 9.0, 11.0], 0),
                                    E2=([2.0, 3.0, 2.0], 0)))
    assert out["action"] == "stop"


def test_missing_e0_stops():
    out = E.rule_after_fixed(series(E4=([24.0], 0), E2=([2.0], 0)))
    assert out["action"] == "stop"


# --- verdict labels ---------------------------------------------------------------------------------------------
def test_verdict_tags():
    assert E.verdict_tag({"rule_events": [{"rule": "R2"}]}) == "WEDGE_CONFIRMED"
    assert E.verdict_tag({"rule_events": [{"rule": "R3"}]}) == "FLAT_PAD_CONTACT"
    assert E.verdict_tag({"rule_events": [{"rule": "R1"}]}) == "ARM_CONTROLLER"
    assert E.verdict_tag({"stopped_before_fixed": True, "rule_events": [{"rule": "R4"}]}) == "STOPPED"
    assert E.verdict_tag({}) == "NO_RULE"
