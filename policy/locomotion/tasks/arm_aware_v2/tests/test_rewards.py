"""Tests for the HIT graded manipulability penalty and optional tilt slot."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

_PATH = Path(__file__).resolve().parents[1] / "rewards.py"
_spec = importlib.util.spec_from_file_location("_rewards_under_test", _PATH)
rw = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = rw
_spec.loader.exec_module(rw)

CONFIG = {
    "reference_manipulability": 0.1,
    "hit": {"rho_critical": 0.10, "rho_soft": 0.20, "kappa": 0.3, "lambda": 0.15},
    "base_tilt_tolerance": {"enabled": False, "tolerance_rad": 0.25, "weight": 1.0},
}
MAX_PEN = 0.3 * 0.15


def _pen(rho):
    return rw.graded_manipulability_penalty(
        rho, rho_critical=0.10, rho_soft=0.20, kappa=0.3, lam=0.15
    )


def test_zero_above_soft_threshold_and_max_below_critical():
    assert _pen(0.20) == pytest.approx(0.0, abs=1e-15)
    assert _pen(0.50) == pytest.approx(0.0, abs=1e-15)
    assert _pen(0.10) == pytest.approx(MAX_PEN, abs=1e-15)
    assert _pen(0.0) == pytest.approx(MAX_PEN, abs=1e-15)
    assert _pen(-1.0) == pytest.approx(MAX_PEN, abs=1e-15)


def test_smooth_monotone_between_thresholds():
    rhos = np.linspace(0.05, 0.30, 51)
    pens = _pen(rhos)
    assert np.all(pens >= 0.0)
    assert np.all(pens <= MAX_PEN + 1e-15)
    mid = (rhos >= 0.10) & (rhos <= 0.20)
    # non-increasing with rho
    assert np.all(np.diff(pens[mid]) <= 1e-15)
    # strict interior change: midpoint of the band gives half the maximal penalty (smoothstep)
    assert _pen(0.15) == pytest.approx(MAX_PEN * 0.5, abs=1e-15)
    # continuous at both edges
    assert _pen(0.20 - 1e-9) == pytest.approx(0.0, abs=1e-6)
    assert _pen(0.10 + 1e-9) == pytest.approx(MAX_PEN, abs=1e-6)
    # not a step: two distinct interior values
    assert _pen(0.12) > _pen(0.18) > 0.0


def test_manipulability_penalty_uses_reference_ratio():
    ref = 0.1
    # 0.02 -> rho 0.2 -> 0; 0.01 -> rho 0.1 -> max
    assert rw.manipulability_penalty(0.02, ref, rho_critical=0.10, rho_soft=0.20, kappa=0.3, lam=0.15) == pytest.approx(0.0)
    assert rw.manipulability_penalty(0.01, ref, rho_critical=0.10, rho_soft=0.20, kappa=0.3, lam=0.15) == pytest.approx(MAX_PEN)
    with pytest.raises(ValueError):
        rw.manipulability_penalty(0.01, 0.0, rho_critical=0.1, rho_soft=0.2, kappa=0.3, lam=0.15)


def test_batch_support():
    rhos = np.array([[0.05, 0.15], [0.20, 0.40]])
    out = _pen(rhos)
    assert out.shape == (2, 2)
    assert out[0, 0] == pytest.approx(MAX_PEN)
    assert out[0, 1] == pytest.approx(MAX_PEN * 0.5)
    assert out[1, 0] == 0.0 and out[1, 1] == 0.0


def test_invalid_parameters_raise():
    with pytest.raises(ValueError):
        rw.graded_manipulability_penalty(0.1, rho_critical=0.2, rho_soft=0.2, kappa=0.3, lam=0.15)
    with pytest.raises(ValueError):
        rw.graded_manipulability_penalty(np.nan, rho_critical=0.1, rho_soft=0.2, kappa=0.3, lam=0.15)


def test_base_tilt_slot_disabled_by_default():
    assert rw.base_tilt_penalty(1.0, 1.0, tolerance_rad=0.25, weight=2.0) == 0.0
    assert rw.base_tilt_penalty(0.1, 0.1, tolerance_rad=0.25, weight=2.0, enabled=True) == 0.0
    assert rw.base_tilt_penalty(0.5, 0.1, tolerance_rad=0.25, weight=2.0, enabled=True) == pytest.approx(0.5)
    arr = rw.base_tilt_penalty(np.array([0.0, 0.5]), np.array([0.0, 0.0]), tolerance_rad=0.25, weight=2.0, enabled=True)
    np.testing.assert_allclose(arr, [0.0, 0.5])


def test_total_composition_reads_config():
    # disabled tilt + rho 0.15 -> max_pen/2
    m = 0.015  # /0.1 = 0.15
    assert rw.total_arm_aware_penalty(m, config=CONFIG) == pytest.approx(MAX_PEN * 0.5)
    cfg = {**CONFIG, "base_tilt_tolerance": {"enabled": True, "tolerance_rad": 0.25, "weight": 2.0}}
    got = rw.total_arm_aware_penalty(m, config=cfg, roll=0.5, pitch=0.0)
    assert got == pytest.approx(MAX_PEN * 0.5 + 0.5)
