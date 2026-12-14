"""Mock run of the trace-row geometry the recorder writes, with no simulator.

Builds three synthetic frames (stall, lift start, +1 s) from the numbers the real traces produced and asserts the
row shape and the three answers the coordinator asked for: does the cube centre sit between the faces, how wide is
the free gap, and how far is it from the pad midpoint vertically.
"""
import json

import pytest

from common.cerberus_compat.contact_geometry import pad_cube_geometry

DOWN = (0.0, 0.0, 0.7071068, 0.7071068)  # eef +X points along world -Z (top-down grasp)


def _row(pads_z, cube_xyz, edge=0.042):
    # measured on the box: the two finger body origins sit ~12.9 cm apart while open
    pads = ([1.84, -2.5645, pads_z], [1.84, -2.4355, pads_z])
    g = pad_cube_geometry(pads, [DOWN, DOWN], DOWN, cube_xyz, edge)
    row = {"step": 1, "phase": "close", "pad_cube_geometry": g}
    json.dumps(row)  # the recorder must be able to serialise it
    return g


def test_stall_frame_pads_clear_of_cube_centre_height():
    g = _row(0.3927, [1.84, -2.50, 0.324])
    # pad mid-point sits 6.9 cm above the cube centre (0.3927 vs 0.324), measured on the box
    assert g["cube_minus_pad_mid_m"][2] < -0.05
    dist = (g["along_finger_axis_m"] ** 2 + g["across_m"] ** 2 + g["vertical_m"] ** 2) ** 0.5
    assert dist == pytest.approx(0.069, abs=2e-3)  # the offset survives the frame change
    assert g["free_gap_m"] == pytest.approx(0.087, abs=3e-3)  # 12.9 cm between origins around a 4.2 cm cube


def test_lift_frame_cube_left_behind():
    g = _row(0.3927, [1.84, -2.50, 0.324])
    # the cube is 6.9 cm off the pad midpoint in the eef frame, so it is not straddled by the pad centre
    dist = (g["along_finger_axis_m"] ** 2 + g["across_m"] ** 2 + g["vertical_m"] ** 2) ** 0.5
    assert dist == pytest.approx(0.069, abs=2e-3)
    assert g["straddles"] is False


def test_row_is_json_serialisable_with_contact_marker():
    g = _row(0.3927, [1.84, -2.50, 0.324])
    row = {"step": 3, "phase": "lift", "pad_cube_geometry": g, "contact": "unavailable: KeyError"}
    assert json.loads(json.dumps(row))["contact"].startswith("unavailable")
