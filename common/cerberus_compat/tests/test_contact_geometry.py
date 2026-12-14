"""Mock-based test: the geometry arithmetic the recorder runs on the box (no simulator)."""

import pytest

from common.cerberus_compat.contact_geometry import pad_cube_geometry

DOWN = (0.0, 0.0, 0.7071068, 0.7071068)  # 90 deg about X: eef +X -> world -Z


def test_gap_and_centred_cube_straddles():
    pads = ([0.0, 0.05, 0.32], [0.0, -0.05, 0.32])
    g = pad_cube_geometry(pads, [DOWN, DOWN], DOWN, [0.0, 0.0, 0.324], 0.042)
    assert g["gap_m"] == pytest.approx(0.10, abs=1e-6)
    assert g["cube_minus_pad_mid_m"] == pytest.approx([0.0, 0.0, 0.004], abs=1e-6)
    assert g["free_gap_m"] == pytest.approx(0.058, abs=1e-6)
    assert g["straddles"] is True


def test_cube_off_axis_is_not_straddled():
    pads = ([0.0, 0.05, 0.32], [0.0, -0.05, 0.32])
    g = pad_cube_geometry(pads, [DOWN, DOWN], DOWN, [0.03, 0.0, 0.324], 0.042)
    assert g["straddles"] is False
    assert abs(g["along_finger_axis_m"]) > 0.02


def test_identity_quat_reports_world_axes():
    pads = ([0.0, 0.05, 0.32], [0.0, -0.05, 0.32])
    g = pad_cube_geometry(pads, [(1, 0, 0, 0), (1, 0, 0, 0)], (1, 0, 0, 0), [0.0, 0.0, 0.334], 0.04)
    assert g["along_finger_axis_m"] == pytest.approx(0.0, abs=1e-6)
    assert g["vertical_m"] == pytest.approx(0.014, abs=1e-6)


def test_two_pads_required():
    with pytest.raises(ValueError):
        pad_cube_geometry([[0, 0, 0]], [(1, 0, 0, 0)], (1, 0, 0, 0), [0, 0, 0], 0.04)
