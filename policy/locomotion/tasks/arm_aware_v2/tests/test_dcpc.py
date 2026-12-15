"""Tests for the 5-D DCPC arm-to-base message."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

_PATH = Path(__file__).resolve().parents[1] / "dcpc.py"
_spec = importlib.util.spec_from_file_location("_dcpc_under_test", _PATH)
dcpc = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = dcpc
_spec.loader.exec_module(dcpc)


def _jac(seed: int = 0):
    rng = np.random.default_rng(seed)
    # a reasonable full-rank 6x6 Jacobian
    return rng.normal(size=(6, 6))


def test_single_message_shape_and_values():
    j = _jac(1)
    goal = np.array([0.3, 0.1, 0.25])
    cur = np.array([0.25, 0.0, 0.2])
    out = dcpc.dcpc_message(goal, cur, j)
    assert out.shape == (5,)
    expected_delta = goal - cur
    np.testing.assert_allclose(out[:3], expected_delta, atol=1e-12)
    assert out[3] == pytest.approx(np.linalg.norm(expected_delta), abs=1e-12)
    expected_m = np.sqrt(max(float(np.linalg.det(j @ j.T)), 0.0))
    assert out[4] == pytest.approx(expected_m, abs=1e-12)


def test_norm_term_tracks_distance():
    j = _jac(2)
    base = np.zeros(3)
    a = dcpc.dcpc_message(np.array([0.1, 0.0, 0.0]), base, j)
    b = dcpc.dcpc_message(np.array([0.3, 0.4, 0.0]), base, j)
    assert a[3] == pytest.approx(0.1)
    assert b[3] == pytest.approx(0.5)
    np.testing.assert_allclose(b[:3], [0.3, 0.4, 0.0])


def test_batch_support_matches_elementwise():
    js = np.stack([_jac(i) for i in range(4)])
    goals = np.array([[0.1 * i, 0.0, 0.2] for i in range(4)])
    curs = np.array([[0.0, 0.0, 0.1] for _ in range(4)])
    out = dcpc.dcpc_message(goals, curs, js)
    assert out.shape == (4, 5)
    for i in range(4):
        np.testing.assert_allclose(out[i], dcpc.dcpc_message(goals[i], curs[i], js[i]), atol=1e-12)


def test_extra_batch_dims():
    js = np.stack([_jac(i) for i in range(6)]).reshape(2, 3, 6, 6)
    goals = np.zeros((2, 3, 3))
    goals[..., 0] = np.arange(6).reshape(2, 3) * 0.01
    curs = np.zeros((2, 3, 3))
    out = dcpc.dcpc_message(goals, curs, js)
    assert out.shape == (2, 3, 5)
    np.testing.assert_allclose(out[..., :3], goals)
    np.testing.assert_allclose(out[..., 3], np.linalg.norm(goals, axis=-1))


def test_broadcast_single_goal_over_batch():
    js = np.stack([_jac(i) for i in range(3)])
    goal = np.array([0.2, 0.0, 0.3])
    curs = np.zeros((3, 3))
    out = dcpc.dcpc_message(goal, curs, js)
    assert out.shape == (3, 5)
    np.testing.assert_allclose(out[:, :3], np.broadcast_to(goal, (3, 3)))


def test_bad_shapes_raise():
    j = _jac(0)
    with pytest.raises(ValueError):
        dcpc.dcpc_message(np.zeros(2), np.zeros(3), j)
    with pytest.raises(ValueError):
        dcpc.dcpc_message(np.zeros((2, 3)), np.zeros((2, 3)), np.zeros((3, 6, 6)))
    with pytest.raises(ValueError):
        dcpc.dcpc_message(np.array([np.nan, 0.0, 0.0]), np.zeros(3), j)
