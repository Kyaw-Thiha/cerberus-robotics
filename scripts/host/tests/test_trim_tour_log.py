"""trim_tour_log: per-step arrays are sliced together, shared arrays survive."""

from __future__ import annotations

import numpy as np

import trim_tour_log as trim


def test_slices_per_step_arrays_and_keeps_shared_ones():
    log = {
        "t": np.linspace(0.0, 10.0, 101),
        "pose_xyzw": np.zeros((101, 7)),
        "cmd": np.zeros((101, 3)),
        "grid": np.zeros((10, 10), dtype=np.int8),
        "grid_origin_xy": np.array([-1.0, -2.0]),
        "path_xy": np.zeros((4, 2)),
    }
    out = trim.trim(log, 5.0)
    assert len(out["t"]) == 51
    assert out["pose_xyzw"].shape == (51, 7)
    assert out["cmd"].shape == (51, 3)
    assert out["grid"].shape == (10, 10)
    assert out["grid_origin_xy"].tolist() == [-1.0, -2.0]
    assert out["path_xy"].shape == (4, 2)


def test_too_late_a_start_fails():
    import pytest

    with pytest.raises(ValueError, match="rows"):
        trim.trim({"t": np.array([0.0, 1.0])}, 5.0)
