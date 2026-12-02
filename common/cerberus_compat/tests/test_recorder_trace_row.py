"""(c) Exercise the recorder's REAL trace-row builder with a fake env — no simulator.

The q13 smoke died on a leftover attribute inside this code path, which the geometry tests never executed. This test
calls the same function the recorder calls, with stand-in objects that expose only the fields the row needs, and
asserts the row is complete and JSON-serialisable.
"""
import json

import numpy as np

from common.cerberus_compat.contact_geometry import pad_cube_geometry
from scripts.arena_mimic_go2_arx5 import _trace_row


class _T:
    """Minimal tensor stand-in: indexing [0] returns another _T, .tolist()/norm() work like torch."""

    def __init__(self, v):
        self.v = np.asarray(v, dtype=float)

    def __getitem__(self, i):
        return _T(self.v[i])

    def __iter__(self):
        return iter(_T(row) for row in self.v)

    def __float__(self):
        return float(self.v)

    def tolist(self):
        return self.v.tolist()

    def norm(self, dim=-1):
        return _T(np.linalg.norm(self.v, axis=-1))


def test_trace_row_from_fake_env():
    row = _trace_row(
        step=7,
        phase="lift",
        finger_m=[0.0259, 0.0242],
        eef_z=0.3521,
        pick_z=0.3240,
        pick_xy=[1.8455, -2.4921],
        success=False,
        pad_w=[_T([1.84, -2.5645, 0.3927]), _T([1.84, -2.4355, 0.3927])],
        pad_q=[_T([0.0, 0.0, 0.7071, 0.7071]), _T([0.0, 0.0, 0.7071, 0.7071])],
        eef_quat=_T([0.0, 0.0, 0.7071, 0.7071]),
        extra={
            "contact": "unavailable: KeyError",
            "finger_vel_m_s": [0.0, 0.0],
            "pad_cube_geometry": pad_cube_geometry(
                [[1.84, -2.5645, 0.3927], [1.84, -2.4355, 0.3927]],
                [[0.0, 0.0, 0.7071, 0.7071], [0.0, 0.0, 0.7071, 0.7071]],
                [0.0, 0.0, 0.7071, 0.7071],
                [1.8455, -2.4921, 0.3240],
                0.042,
            ),
        },
    )
    assert row["step"] == 7 and row["phase"] == "lift"
    assert len(row["pad_w"]) == 2
    assert row["contact"].startswith("unavailable")
    g = row["pad_cube_geometry"]
    assert g["gap_m"] > 0.1
    json.dumps(row)  # the writer must be able to serialise it unchanged
