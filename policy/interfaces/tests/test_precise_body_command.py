"""Precise body command spec tests (CPU, numpy and torch)."""

from __future__ import annotations

import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from policy.interfaces.body_command import PRECISE_BODY_COMMAND


def _valid_row() -> list[float]:
    return [0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.3, -0.1, 0.2, 0.1, -0.2, 0.32]


def test_precise_body_command_fields_units_and_frames():
    spec = PRECISE_BODY_COMMAND
    assert spec.dim == 13
    assert [(f.name, f.dim, f.unit, f.frame) for f in spec.fields] == [
        ("arm_joint_pos", 6, "rad", "joint"),
        ("gripper", 1, "-", "hand"),
        ("base_lin_vel", 2, "m/s", "base"),
        ("base_yaw_rate", 1, "rad/s", "base"),
        ("body_roll", 1, "rad", "world"),
        ("body_pitch", 1, "rad", "world"),
        ("body_height", 1, "m", "world"),
    ]
    assert spec.slices["body_height"] == slice(12, 13)
    assert spec.slices["arm_joint_pos"] == slice(0, 6)
    # Ranges match the joint body's real use: standing height band and 25 degree tilt.
    fields = {f.name: f for f in spec.fields}
    assert fields["body_height"].low == pytest.approx(0.20)
    assert fields["body_height"].high == pytest.approx(0.42)
    assert fields["body_roll"].high == pytest.approx(math.radians(25.0), abs=1e-5)
    assert fields["body_pitch"].low == pytest.approx(-math.radians(25.0), abs=1e-5)
    assert fields["arm_joint_pos"].low <= -1.6 and fields["arm_joint_pos"].high >= 3.0


def test_precise_validate_accepts_batches_and_rejects_bad_values():
    row = _valid_row()
    np_cmd = np.tile(np.array(row), (3, 1))
    np.testing.assert_allclose(PRECISE_BODY_COMMAND.validate(np_cmd), np_cmd)
    t_cmd = torch.tensor(np_cmd, dtype=torch.float32)
    assert torch.allclose(PRECISE_BODY_COMMAND.validate(t_cmd), t_cmd)

    with pytest.raises(ValueError, match="last dimension"):
        PRECISE_BODY_COMMAND.validate(np.zeros(12))
    bad = list(row)
    bad[12] = 0.1  # crouch below the joint body's standing band
    with pytest.raises(ValueError, match="body_height"):
        PRECISE_BODY_COMMAND.validate(np.array(bad))
    bad = list(row)
    bad[10] = 0.6  # 34 deg roll, above 25 deg
    with pytest.raises(ValueError, match="body_roll"):
        PRECISE_BODY_COMMAND.validate(torch.tensor(bad))
    bad = list(row)
    bad[7] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        PRECISE_BODY_COMMAND.validate(np.array(bad))
