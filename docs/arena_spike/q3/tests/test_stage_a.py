"""Stage A rule tests (pre-registered outcomes), synthetic metrics only."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import q3_stage_a as A


def t(cmd=0.0, ach=None, tags=(), trial=0, variant="Z0p0"):
    return {"variant": variant, "trial": trial, "commanded_offset_m": cmd,
            "achieved_offset_m": cmd if ach is None else ach, "tags": list(tags)}


def ev(trials, elapsed=0.2, spent=None):
    return A.evaluate(trials, elapsed_h=elapsed, spent_usd=(elapsed if spent is None else spent) * 1.086559,
                      base_h=3.054, base_usd=3.319)


def test_rule_d_mismatch_stops():
    out = ev([t(0.0, ach=0.024, tags=("PENETRATION",))])
    assert out["rule"] == "D" and out["action"] == "stop"
    assert "0.024" in out["reason"]


def test_rule_d_takes_precedence_over_held():
    out = ev([t(-0.012, ach=0.0, tags=("HELD",))])
    assert out["rule"] == "D"


def test_rule_a_any_hold_runs_ten_at_best():
    trials = [t(0.0, tags=("BLOCKED",)), t(-0.012, tags=("HELD",)), t(-0.012, tags=("HELD",), trial=1),
              t(-0.019, tags=("EXPELLED",))]
    out = ev(trials)
    assert out["rule"] == "A" and out["action"] == "run10"
    assert out["best_offset_m"] == -0.012


def test_rule_b_stage_b_when_budget_allows():
    trials = [t(0.0, tags=("EXPELLED",)), t(-0.012, tags=("BLOCKED",))]
    out = ev(trials, elapsed=0.3)  # 3.054+0.3 = 3.35 h, 3.319+0.33 = 3.65 USD
    assert out["rule"] == "B" and out["action"] == "stage_b"
    assert out["offsets_m"] == [-0.012, 0.0]


def test_rule_b_stops_over_budget():
    out = ev([t(0.0, tags=("EXPELLED",))], elapsed=1.2)  # 4.25 h > 4.2
    assert out["rule"] == "B" and out["action"] == "stop"
    assert "limit" in out["reason"]


def test_rule_c_no_movement_stops():
    out = ev([t(0.0, tags=("PENETRATION",)), t(-0.024, tags=())])
    assert out["rule"] == "C" and out["action"] == "stop"


def test_missing_offsets_do_not_trigger_d():
    trials = [{"variant": "Z0p0", "trial": 0, "commanded_offset_m": None, "achieved_offset_m": None,
               "tags": ["EXPELLED"]}]
    out = ev(trials)
    assert out["rule"] == "B"
