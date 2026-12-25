"""Body command spec tests (CPU, numpy and torch)."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from policy.interfaces.body_command import ARM_MODES, HAND_POSE_BASE_VEL, CommandField, CommandSpec, arm_mode


def test_hand_pose_base_vel_fields_and_slices():
    spec = HAND_POSE_BASE_VEL
    assert spec.dim == 10
    assert [(f.name, f.dim, f.unit, f.frame) for f in spec.fields] == [
        ("hand_pos", 3, "m", "heading"),
        ("hand_quat", 4, "-", "heading"),
        ("base_lin_vel", 2, "m/s", "base"),
        ("base_yaw_rate", 1, "rad/s", "base"),
    ]
    assert spec.slices == {
        "hand_pos": slice(0, 3),
        "hand_quat": slice(3, 7),
        "base_lin_vel": slice(7, 9),
        "base_yaw_rate": slice(9, 10),
    }
    assert HAND_POSE_BASE_VEL.names == ("hand_pos", "hand_quat", "base_lin_vel", "base_yaw_rate")


def test_validate_accepts_numpy_and_torch_batches():
    row = [0.4, 0.0, 0.1, 0.0, 0.0, 0.0, 1.0, 0.3, -0.1, 0.2]
    np_cmd = np.tile(np.array(row), (4, 1))
    out = HAND_POSE_BASE_VEL.validate(np_cmd)
    np.testing.assert_allclose(out, np_cmd)
    t_cmd = torch.tensor(np_cmd, dtype=torch.float32)
    assert torch.allclose(HAND_POSE_BASE_VEL.validate(t_cmd), t_cmd)
    assert HAND_POSE_BASE_VEL.validate(torch.tensor(row)).shape == (10,)


def test_validate_rejects_bad_shape_bounds_quat_and_nan():
    with pytest.raises(ValueError, match="last dimension"):
        HAND_POSE_BASE_VEL.validate(np.zeros(9))
    with pytest.raises(ValueError, match="hand_pos"):
        HAND_POSE_BASE_VEL.validate(np.array([2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]))
    with pytest.raises(ValueError, match="hand_quat"):
        HAND_POSE_BASE_VEL.validate(np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0]))
    with pytest.raises(ValueError, match="non-finite"):
        HAND_POSE_BASE_VEL.validate(np.array([0.0, 0.0, np.nan, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]))
    with pytest.raises(ValueError, match="base_yaw_rate"):
        HAND_POSE_BASE_VEL.validate(torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 4.0]))


def test_command_spec_is_frozen_and_field_validates_dim():
    spec = CommandSpec(
        name="tiny",
        fields=(CommandField("a", 1, "-", "base", -1.0, 1.0), CommandField("b", 2, "-", "base", -2.0, 2.0)),
    )
    assert spec.dim == 3
    assert spec.slices == {"a": slice(0, 1), "b": slice(1, 3)}
    np.testing.assert_allclose(spec.validate(np.array([0.5, -1.0, 2.0])), [0.5, -1.0, 2.0])
    with pytest.raises(AttributeError):
        spec.name = "other"  # frozen dataclass


def test_arm_mode_is_exposed_once_and_rejects_unknown_values():
    assert ARM_MODES == ("lock", "reach")
    assert arm_mode("lock") == "lock"
    assert arm_mode("reach") == "reach"
    with pytest.raises(ValueError, match="arm_mode"):
        arm_mode("teleport")
