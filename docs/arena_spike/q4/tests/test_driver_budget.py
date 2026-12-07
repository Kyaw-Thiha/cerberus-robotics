"""Budget arithmetic and both cap boundaries (PLAN.md section 5)."""

from __future__ import annotations

import sys
from pathlib import Path

Q4 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Q4))

import q4_budget as B

START = 1_800_000_000.0


def budget_at(hours: float, **kwargs) -> B.Budget:
    clock = lambda: START + hours * 3600.0
    return B.Budget(START, clock=clock, **kwargs)


def test_caps_and_price_are_the_plan_numbers():
    assert B.LADDER_CAP_H == 2.5 and B.LADDER_CAP_USD == 2.7 and B.PRICE_USD_H == 1.086559


def test_exactly_80_percent_of_hours_warns_but_is_not_exhausted():
    b = budget_at(2.0, cap_usd=10.0)  # isolate the hours cap; with the real caps USD binds first
    assert b.fraction_used() == 0.8
    assert b.at_80_percent() is True
    assert b.exhausted() is False


def test_just_below_80_percent_does_not_warn():
    assert budget_at(1.99, cap_usd=10.0).at_80_percent() is False


def test_exactly_100_percent_is_exhausted():
    b = budget_at(2.5)
    assert b.exhausted() is True
    assert b.remaining_h() == 0.0
    assert b.at_80_percent() is True


def test_the_usd_cap_binds_first_at_this_price():
    # 2.7 / 1.086559 = 2.4849 h, so the money runs out before the 2.5 h.
    b = budget_at(2.49)
    assert b.doc()["binding"] == "usd"
    assert b.spent_usd() >= 2.7 and b.exhausted() is True


def test_80_percent_of_usd_warns_while_hours_are_under_80_percent():
    b = budget_at(2.7 * 0.8 / B.PRICE_USD_H)
    assert b.fraction_of_hours() < 0.8
    assert b.fraction_of_usd() == pytest_approx(0.8)
    assert b.at_80_percent() is True


def pytest_approx(value):
    import pytest

    return pytest.approx(value, abs=1e-9)


def test_can_start_respects_both_caps_and_the_estimate():
    b = budget_at(2.4)
    assert b.can_start(0.05) is True
    assert b.can_start(0.2) is False       # would cross 2.5 h
    assert b.can_start(0.01, est_usd=0.5) is False  # would cross 2.7 USD
    assert budget_at(2.6).can_start(0.0) is False


def test_clock_is_injected_and_documented():
    b = budget_at(0.5)
    doc = b.doc()
    assert doc["elapsed_h"] == 0.5
    assert doc["remaining_h"] == 2.0
    assert doc["binding"] == "usd"  # 0.5 h x 1.086559 = $0.543, 20.1 % of the USD cap vs 20.0 % of the hours
    assert doc["at_80_percent"] is False and doc["exhausted"] is False
    assert doc["started_epoch"] == START


def test_negative_elapsed_is_clamped():
    clock = lambda: START - 60.0
    b = B.Budget(START, clock=clock)
    assert b.elapsed_h() == 0.0 and b.spent_usd() == 0.0
