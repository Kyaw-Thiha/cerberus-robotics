"""Tests for the throughput projection skeleton (pure python)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

_PATH = Path(__file__).resolve().parents[1] / "throughput_projection.py"
_spec = importlib.util.spec_from_file_location("_throughput_projection_under_test", _PATH)
tp = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = tp
_spec.loader.exec_module(tp)


def test_project_hours_basic():
    assert tp.project_hours(1000.0, 3_600_000.0) == pytest.approx(1.0)
    assert tp.project_hours(1000.0, 1_800_000.0) == pytest.approx(0.5)
    # 294,912,000 env steps at 12,000 env steps/s = 24,576 s = 6.826666... h
    assert tp.project_hours(12000.0, 294912000) == pytest.approx(294912000 / (12000.0 * 3600.0))


def test_project_hours_invalid():
    with pytest.raises(ValueError):
        tp.project_hours(0.0, 100)
    with pytest.raises(ValueError):
        tp.project_hours(-1.0, 100)
    with pytest.raises(ValueError):
        tp.project_hours(100.0, -1)


def test_shorten_to_cap_defaults():
    # cap 6h, setup 0.3h, eval 0.5h -> 5.2h = 18720 s; at 1000 steps/s -> 18,720,000 steps
    assert tp.shorten_to_cap(1000.0, 6.0) == 18_720_000
    assert tp.shorten_to_cap(1000.0, 6.0, setup_hours=0.3, eval_hours=0.5) == 18_720_000
    # projected hours of the returned steps <= available window
    steps = tp.shorten_to_cap(1234.5, 2.0, setup_hours=0.1, eval_hours=0.2)
    assert tp.project_hours(1234.5, steps) <= (2.0 - 0.1 - 0.2) + 1e-12


def test_shorten_to_cap_no_room_and_invalid():
    assert tp.shorten_to_cap(1000.0, 0.7, setup_hours=0.3, eval_hours=0.5) == 0
    assert tp.shorten_to_cap(1000.0, 1.0, setup_hours=0.6, eval_hours=0.4) == 0
    with pytest.raises(ValueError):
        tp.shorten_to_cap(0.0, 6.0)
    with pytest.raises(ValueError):
        tp.shorten_to_cap(1000.0, -1.0)
    with pytest.raises(ValueError):
        tp.shorten_to_cap(1000.0, 6.0, setup_hours=-0.1)


def test_updates_helper():
    steps = 4096 * 24
    assert tp.shorten_to_cap_updates(1000.0, 3.0, num_envs=4096, num_steps_per_env=24) == (
        tp.shorten_to_cap(1000.0, 3.0) // steps
    )
