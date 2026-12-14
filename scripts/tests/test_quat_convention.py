"""The recorder's quaternion boundary must be xyzw (Track Q3 review item 1).

A 90-degree rotation about +z is (0, 0, sin45, cos45) in (x, y, z, w); the recorder's writer must emit exactly that
order under an xyzw name, and must never emit a *_wxyz field.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import scripts.arena_mimic_go2_arx5 as rec


def test_convention_constant_is_xyzw():
    assert rec.QUAT_CONVENTION == "xyzw"


def test_quarter_turn_about_z_reads_xyzw():
    s = math.sin(math.pi / 4)
    c = math.cos(math.pi / 4)
    x, y, z, w = rec.quat_xyzw((0.0, 0.0, s, c))
    assert abs(x) < 1e-12 and abs(y) < 1e-12
    assert abs(z - 0.7071067811865476) < 1e-12
    assert abs(w - 0.7071067811865476) < 1e-12


def test_trace_row_emits_xyzw_and_no_wxyz():
    q = (0.0, 0.0, math.sin(math.pi / 4), math.cos(math.pi / 4))
    row = rec._trace_row(
        step=1, phase="close", finger_m=(0.03, 0.03), eef_z=0.33, pick_z=0.324, pick_xy=(0.4, 0.0),
        success=False, pad_w=((0.4, 0.02, 0.33), (0.4, -0.02, 0.33)), pad_q=(q, q), eef_quat=q,
    )
    assert row["eef_quat_xyzw"] == [0.0, 0.0, 0.70711, 0.70711]
    assert row["pad_q_xyzw"] == [[0.0, 0.0, 0.70711, 0.70711], [0.0, 0.0, 0.70711, 0.70711]]
    assert not any("wxyz" in key for key in row)


def test_invalid_quaternions_raise():
    for bad in ((0.0, 0.0, 1.0), (0.0, 0.0, 0.0, float("nan"))):
        try:
            rec.quat_xyzw(bad)
        except ValueError:
            continue
        raise AssertionError(f"expected ValueError for {bad!r}")
