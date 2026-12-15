import numpy as np
import pytest

from common.cerberus_description.go2_arx5_spec import (
    ARX5_ARM_JOINTS,
    ARX5_JOINT_LIMITS_RAD,
)
from planning.interfaces.capabilities import load_capabilities
from policy.interfaces import (
    EePoseBaseVel,
    StructuredArmRollPitch,
    sanitize_base_velocity,
)


def test_jeplo_base_rule_edge_cases():
    caps = load_capabilities("jeplo_adapted")
    # hard zero stop stays zero
    np.testing.assert_array_equal(sanitize_base_velocity(0.0, 0.0, 0.0, caps), [0.0, 0.0, 0.0])
    # nonzero planar speed below min_nonzero_speed (0.5) -> 0
    np.testing.assert_array_equal(sanitize_base_velocity(0.49, 0.0, 0.0, caps), [0.0, 0.0, 0.0])
    np.testing.assert_array_equal(sanitize_base_velocity(0.5, 0.0, 0.0, caps), [0.5, 0.0, 0.0])
    # max clamp
    np.testing.assert_array_equal(sanitize_base_velocity(1.7, 0.0, 0.0, caps), [1.0, 0.0, 0.0])
    # jeplo_adapted vy max is 0
    np.testing.assert_array_equal(sanitize_base_velocity(0.6, 0.6, 0.0, caps), [0.6, 0.0, 0.0])
    # backward range [-1.0, -0.5]
    np.testing.assert_array_equal(sanitize_base_velocity(-0.3, 0.0, 0.0, caps), [0.0, 0.0, 0.0])
    np.testing.assert_array_equal(sanitize_base_velocity(-0.5, 0.0, 0.0, caps), [-0.5, 0.0, 0.0])
    np.testing.assert_array_equal(sanitize_base_velocity(-0.7, 0.0, 0.0, caps), [-0.7, 0.0, 0.0])
    np.testing.assert_array_equal(sanitize_base_velocity(-1.5, 0.0, 0.0, caps), [-1.0, 0.0, 0.0])
    # yaw limit: drive 1.0 while translating, in-place 2.0
    np.testing.assert_array_equal(sanitize_base_velocity(0.6, 0.0, 1.5, caps), [0.6, 0.0, 1.0])
    np.testing.assert_array_equal(sanitize_base_velocity(0.0, 0.0, 1.5, caps), [0.0, 0.0, 1.5])

    # ppo forbids backward motion
    ppo = load_capabilities("ppo")
    np.testing.assert_array_equal(sanitize_base_velocity(-0.7, 0.0, 0.0, ppo), [0.0, 0.0, 0.0])


def test_ee_pose_interface_limits_and_action_layout():
    iface = EePoseBaseVel()
    spec = iface.command_spec()
    assert spec["names"][0] == "ee_dx"
    assert spec["names"][-3:] == ["vx", "vy", "wz"]
    assert spec["limits"]["ee_dpos_norm_m"] == pytest.approx(0.03)
    assert spec["limits"]["ee_drot_norm_rad"] == pytest.approx(0.08)
    assert spec["limits"]["gripper"] == [-1.0, 1.0]
    assert spec["limits"]["base_vel"]["min_nonzero_speed"] == pytest.approx(0.5)
    assert spec["capabilities"] == "jeplo_adapted"

    ok = np.array([0.03, 0.0, 0.0, 0.0, 0.0, 0.08, -1.0, 0.6, 0.0, 0.0])
    arr = iface.validate(ok)
    np.testing.assert_allclose(arr, ok)
    action = iface.to_env_action(ok)
    assert action.shape == (10,)
    np.testing.assert_allclose(action[0:7], ok[0:7])
    np.testing.assert_allclose(action[7:10], [0.6, 0.0, 0.0])

    # base velocity JEPLO rule applied in to_env_action
    gap = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.2, 0.0, 0.0])
    np.testing.assert_allclose(iface.to_env_action(gap)[7:10], [0.0, 0.0, 0.0])
    stop = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
    np.testing.assert_allclose(iface.to_env_action(stop)[7:10], [0.0, 0.0, 0.0])

    with pytest.raises(ValueError, match="ee_dpos norm"):
        iface.validate(np.array([0.031, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.6, 0.0, 0.0]))
    with pytest.raises(ValueError, match="ee_drot norm"):
        iface.validate(np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.081, 1.0, 0.6, 0.0, 0.0]))
    with pytest.raises(ValueError, match="gripper"):
        iface.validate(np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.5, 0.6, 0.0, 0.0]))
    with pytest.raises(ValueError, match="shape"):
        iface.validate(np.zeros(9))
    desc = iface.describe()
    assert desc["env_action"]["dim"] == 10
    assert "action[0:3]" in desc["env_action"]["layout"][0]


def _named_cmd(q, grip=-1.0, vx=0.7, vy=0.0, wz=0.0):
    return {**q, "gripper": grip, "vx": vx, "vy": vy, "wz": wz}


Q = {
    "joint1": 0.10,
    "joint2": 0.50,
    "joint3": 0.40,
    "joint4": -0.20,
    "joint5": 0.30,
    "joint6": -0.10,
}


def test_structured_joint_limits_clamped():
    iface = StructuredArmRollPitch()
    q = {
        "joint1": 0.0,
        "joint2": -0.5,  # lower limit 0.0
        "joint3": 0.2,
        "joint4": -2.0,  # lower -1.570796...
        "joint5": 0.1,
        "joint6": 5.0,  # upper 1.57
    }
    action = iface.to_env_action(_named_cmd(q))
    expected = [
        0.0,
        ARX5_JOINT_LIMITS_RAD["joint2"][0],
        0.2,
        ARX5_JOINT_LIMITS_RAD["joint4"][0],
        0.1,
        ARX5_JOINT_LIMITS_RAD["joint6"][1],
    ]
    np.testing.assert_allclose(action[0:6], expected)
    assert action.shape == (10,)
    assert iface.clamp_joint_targets(_named_cmd(q))["joint6"] == pytest.approx(1.57)
    with pytest.raises(ValueError, match="gripper"):
        iface.validate(_named_cmd(Q, grip=2.0))
    with pytest.raises(ValueError, match="missing"):
        bad = _named_cmd(Q)
        del bad["joint3"]
        iface.validate(bad)


def test_structured_name_indexing_is_order_independent():
    iface = StructuredArmRollPitch()
    shuffled_map = {
        "wz": 0.0,
        "joint6": Q["joint6"],
        "vx": 0.7,
        "joint3": Q["joint3"],
        "gripper": -1.0,
        "joint1": Q["joint1"],
        "vy": 0.0,
        "joint5": Q["joint5"],
        "joint2": Q["joint2"],
        "joint4": Q["joint4"],
    }
    seq = [Q[j] for j in ARX5_ARM_JOINTS] + [-1.0, 0.7, 0.0, 0.0]
    a_map = iface.to_env_action(shuffled_map)
    a_seq = iface.to_env_action(seq)
    np.testing.assert_allclose(a_map, a_seq)

    # A sequence supplied in a different configured joint order maps to the same canonical action.
    reversed_order = list(reversed(ARX5_ARM_JOINTS))
    rev_iface = StructuredArmRollPitch(joint_order=reversed_order)
    seq_rev = [Q[j] for j in reversed_order] + [-1.0, 0.7, 0.0, 0.0]
    np.testing.assert_allclose(rev_iface.to_env_action(seq_rev), a_map)

    # state['arm_joint_names'] shuffles the output env-action joint order by name.
    state_order = ["joint3", "joint1", "joint6", "joint2", "joint5", "joint4"]
    a_state = iface.to_env_action(shuffled_map, state={"arm_joint_names": state_order})
    np.testing.assert_allclose(a_state[0:6], [Q[j] for j in state_order])
    np.testing.assert_allclose(a_state[6:], a_map[6:])


def test_structured_dcpc_goal_from_named_and_sequence():
    iface = StructuredArmRollPitch()
    zero_named = {j: 0.0 for j in ARX5_ARM_JOINTS}
    g_named = iface.dcpc_goal_from_fk(zero_named)
    g_seq = iface.dcpc_goal_from_fk([0.0] * 6)
    np.testing.assert_allclose(g_named, g_seq)
    assert g_named.shape == (3,)
    desc = iface.describe()
    assert desc["roll_pitch_deg"] == [0.0, 0.0]
    assert "roll/pitch fixed at 0" in desc["notes"]
    assert "DCPC-from-FK" in desc["notes"]
