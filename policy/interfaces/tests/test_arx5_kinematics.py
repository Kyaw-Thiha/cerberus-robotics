import math
from pathlib import Path

import numpy as np
import pytest

from common.cerberus_description.go2_arx5_spec import ARX5_ARM_JOINTS
from policy.interfaces.arx5_kinematics import (
    DEFAULT_CHAIN_PATH,
    fk_position,
    forward_kinematics,
    load_arx5_chain,
    load_chain_from_urdf,
    load_chain_yaml,
)
from policy.interfaces.structured_arm_rollpitch import StructuredArmRollPitch


def _t(xyz):
    m = np.eye(4)
    m[:3, 3] = xyz
    return m


def _rx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0, 0.0], [0.0, c, -s, 0.0], [0.0, s, c, 0.0], [0.0, 0.0, 0.0, 1.0]])


def _ry(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s, 0.0], [0.0, 1.0, 0.0, 0.0], [-s, 0.0, c, 0.0], [0.0, 0.0, 0.0, 1.0]])


def _rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0, 0.0], [s, c, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]])


def _hand_zero_pose():
    """Zero-pose EE position composed by hand from the URDF joint origins/rpy (no project FK code)."""
    steps = [
        ((0.0, 0.0, 0.0605), (0.0, 0.0, 0.0)),
        ((0.02, 0.0, 0.04), (0.0, 0.0, 0.0)),
        ((-0.264, 0.0, 0.0), (3.1416, 0.0, 0.0)),
        ((0.245, 0.0, -0.056), (0.0, 0.0, 0.0)),
        ((0.06775, 0.0005, -0.0865), (0.0, 0.0, 0.0)),
        ((0.02895, 0.0, 0.0865), (-3.1416, 0.0, 0.0)),
        ((0.1502, 0.0, 0.0), (0.0, 0.0, 0.0)),  # fixed eef_link
    ]
    m = np.eye(4)
    for xyz, (roll, pitch, yaw) in steps:
        m = m @ _t(xyz) @ _rz(yaw) @ _ry(pitch) @ _rx(roll)
    return m[:3, 3]


def test_zero_pose_fk_matches_hand_composed_urdf_transforms():
    chain = load_chain_yaml(DEFAULT_CHAIN_PATH)
    assert chain.joint_names == ARX5_ARM_JOINTS
    zero = {j: 0.0 for j in ARX5_ARM_JOINTS}
    got = fk_position(chain, zero)
    expected = _hand_zero_pose()
    np.testing.assert_allclose(got, expected, atol=1e-6)
    # The hand result is the documented URDF zero-pose EE point.
    np.testing.assert_allclose(expected, [0.2479, -0.00050041, 0.1565], atol=1e-5)

    iface = StructuredArmRollPitch()
    np.testing.assert_allclose(iface.dcpc_goal_from_fk(zero), expected, atol=1e-6)


def test_fk_changes_with_joint1_and_matrix_translation():
    chain = load_chain_yaml()
    zero = {j: 0.0 for j in ARX5_ARM_JOINTS}
    q = dict(zero, joint1=math.pi / 2.0)
    p0 = fk_position(chain, zero)
    p1 = fk_position(chain, q)
    assert not np.allclose(p0, p1)
    t = forward_kinematics(chain, zero)
    assert t.shape == (4, 4)
    np.testing.assert_allclose(t[:3, 3], p0)
    with pytest.raises(ValueError, match="missing joint value"):
        fk_position(chain, {"joint1": 0.0})


def test_urdf_parser_matches_yaml_chain(tmp_path: Path):
    chain = load_chain_yaml()
    lines = ['<?xml version="1.0"?>', '<robot name="arx5_test">']
    for jt in chain.joints:
        xyz = " ".join(repr(v) for v in jt.origin_xyz)
        rpy = " ".join(repr(v) for v in jt.origin_rpy)
        lines.append(f'  <joint name="{jt.name}" type="{jt.kind}">')
        lines.append(f'    <parent link="{jt.parent}"/>')
        lines.append(f'    <child link="{jt.child}"/>')
        lines.append(f'    <origin xyz="{xyz}" rpy="{rpy}"/>')
        if jt.axis is not None:
            axis = " ".join(repr(v) for v in jt.axis)
            lines.append(f'    <axis xyz="{axis}"/>')
        lines.append("  </joint>")
    lines.append("</robot>")
    urdf = tmp_path / "arx5.urdf"
    urdf.write_text("\n".join(lines))
    parsed = load_chain_from_urdf(urdf)
    zero = {j: 0.0 for j in ARX5_ARM_JOINTS}
    np.testing.assert_allclose(fk_position(parsed, zero), _hand_zero_pose(), atol=1e-6)
    loaded = load_arx5_chain(urdf_path=urdf)
    np.testing.assert_allclose(fk_position(loaded, zero), _hand_zero_pose(), atol=1e-6)
