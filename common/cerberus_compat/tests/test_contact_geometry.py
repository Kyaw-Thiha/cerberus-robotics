"""Mock-based tests for the pad/cube geometry arithmetic the recorder runs on the box (no simulator).

Convention under test: quaternions are (x, y, z, w), the Isaac Lab 3.0 storage order and the order the recorder
writes (`*_xyzw`). The module used to unpack (w, x, y, z); these tests pin the corrected order with a known rotation.
"""

import pytest

from common.cerberus_compat.contact_geometry import pad_cube_geometry, vector_in_frame

# 90 deg about +y in xyzw: maps the eef +X axis (finger/approach) to world -Z (top-down grasp).
DOWN = (0.0, 0.7071068, 0.0, 0.7071068)


class TensorLike:
    """Mimics a torch scalar tensor: supports arithmetic and __float__, but has no __round__."""

    def __init__(self, value):
        self.value = float(value)

    def __float__(self):
        return self.value

    def __repr__(self):
        return f"TensorLike({self.value})"

    def __neg__(self):
        return TensorLike(-self.value)

    def __add__(self, other):
        return TensorLike(self.value + float(other))

    def __radd__(self, other):
        return TensorLike(float(other) + self.value)

    def __sub__(self, other):
        return TensorLike(self.value - float(other))

    def __rsub__(self, other):
        return TensorLike(float(other) - self.value)

    def __mul__(self, other):
        return TensorLike(self.value * float(other))

    def __rmul__(self, other):
        return TensorLike(float(other) * self.value)

    def __truediv__(self, other):
        return TensorLike(self.value / float(other))

    def __rtruediv__(self, other):
        return TensorLike(float(other) / self.value)


def _seq(values):
    return [TensorLike(v) for v in values]


def test_known_rotation_90_deg_about_z_reads_xyzw():
    """(0, 0, 0.7071, 0.7071) is +90 deg about z: world +X is the eef frame's -Y."""
    pads = ([0.0, 0.05, 0.32], [0.0, -0.05, 0.32])
    q = (0.0, 0.0, 0.7071068, 0.7071068)
    g = pad_cube_geometry(pads, [q, q], q, [0.03, 0.0, 0.32], 0.042)
    assert g["along_finger_axis_m"] == pytest.approx(0.0, abs=1e-5)
    assert g["across_m"] == pytest.approx(-0.03, abs=1e-5)
    assert g["vertical_m"] == pytest.approx(0.0, abs=1e-5)
    assert g["quat_order"] == "xyzw"
    # The old (w, x, y, z) reading of the same tuple would put the cube on the +X axis instead; it must not.
    assert g["along_finger_axis_m"] != pytest.approx(-0.03, abs=1e-3)


def test_known_rotation_90_deg_about_y_puts_the_finger_axis_down():
    pads = ([0.0, 0.05, 0.32], [0.0, -0.05, 0.32])
    # cube 4 mm above the pad midpoint: along the approach axis that is -4 mm (the fingers point down)
    g = pad_cube_geometry(pads, [DOWN, DOWN], DOWN, [0.0, 0.0, 0.324], 0.042)
    assert g["along_finger_axis_m"] == pytest.approx(-0.004, abs=1e-6)
    assert g["across_m"] == pytest.approx(0.0, abs=1e-6)
    assert g["vertical_m"] == pytest.approx(0.0, abs=1e-6)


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
    # with the fingers pointing down, a world +x offset lands on the eef frame's +Z (vertical) axis
    assert abs(g["vertical_m"]) > 0.02


def test_identity_quat_reports_world_axes():
    pads = ([0.0, 0.05, 0.32], [0.0, -0.05, 0.32])
    g = pad_cube_geometry(pads, [(0, 0, 0, 1), (0, 0, 0, 1)], (0, 0, 0, 1), [0.0, 0.0, 0.334], 0.04)
    assert g["along_finger_axis_m"] == pytest.approx(0.0, abs=1e-6)
    assert g["vertical_m"] == pytest.approx(0.014, abs=1e-6)


def test_two_pads_required():
    with pytest.raises(ValueError):
        pad_cube_geometry([[0, 0, 0]], [(0, 0, 0, 1)], (0, 0, 0, 1), [0, 0, 0], 0.04)


def test_tensor_like_inputs_are_coerced_before_arithmetic_and_round():
    """The box failed with TypeError: type Tensor doesn't define __round__ method."""
    with pytest.raises(TypeError):
        round(TensorLike(1.0), 5)  # proves the fake reproduces the failure
    pads = [[0.0, 0.05, 0.32], [0.0, -0.05, 0.32]]
    g = pad_cube_geometry(
        [_seq(p) for p in pads],
        [_seq(DOWN), _seq(DOWN)],
        _seq(DOWN),
        _seq([0.0, 0.0, 0.324]),
        TensorLike(0.042),
    )
    assert g["gap_m"] == pytest.approx(0.10, abs=1e-6)
    assert g["cube_minus_pad_mid_m"] == pytest.approx([0.0, 0.0, 0.004], abs=1e-6)
    assert g["along_finger_axis_m"] == pytest.approx(-0.004, abs=1e-6)
    assert g["cube_edge_m"] == pytest.approx(0.042, abs=1e-6)
    assert g["straddles"] is True
    assert all(isinstance(v, float) for v in g["pad_mid_w"])
    assert all(isinstance(v, float) for q in g["pad_quat_w"] for v in q)


def test_vector_in_frame_accepts_tensor_like_values():
    """Public helper used for cube_in_eef_m: tensors in, plain floats out."""
    q = (TensorLike(0.0), TensorLike(0.7071068), TensorLike(0.0), TensorLike(0.7071068))
    v = (TensorLike(0.0), TensorLike(0.0), TensorLike(-0.01))
    out = vector_in_frame(q, v)
    assert out == pytest.approx((0.01, 0.0, 0.0), abs=1e-6)
    assert all(isinstance(c, float) for c in out)


def test_vector_in_frame_is_inverse_rotation_for_general_quat():
    """Components in the frame are R(q)^T v, checked against the independent rotation helper."""
    from common.cerberus_description.sensors.arm_camera_config import quat_rotate_xyzw

    norm = (0.2 ** 2 + 0.3 ** 2 + 0.4 ** 2 + 0.5 ** 2) ** 0.5
    q = (0.2 / norm, 0.3 / norm, 0.4 / norm, 0.5 / norm)
    v = (0.3, -0.4, 0.5)
    local = vector_in_frame(q, v)
    world_again = quat_rotate_xyzw(q, local)
    assert world_again == pytest.approx(v, abs=1e-9)
    # Not the forward rotation: R(q) v differs from the frame components for this q.
    forward = quat_rotate_xyzw(q, v)
    assert max(abs(a - b) for a, b in zip(forward, local)) > 1e-3
