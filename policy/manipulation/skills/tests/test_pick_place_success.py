import numpy as np
import pytest

from policy.manipulation.skills.pick_place import success as pick_success

PARAMS = pick_success.load_strict_success()
DT = 0.1
PICK = np.array([0.38, 0.04, 0.32])
PLATE_CENTER = np.array([0.20, 0.10, 0.30])  # plate top surface z
PLATE_HALF = np.array([0.05, 0.05])


def _make_traj(rest_samples=12, slip=None, roll_off=False, never_release=False):
    cube = []
    ee = []
    closed = []
    contact = []

    def add(c, e, cl, ct):
        cube.append(np.array(c, dtype=float))
        ee.append(np.array(e, dtype=float))
        closed.append(cl)
        contact.append(ct)

    # pre-grasp: 3 samples, gripper open, ee above the cube
    for _ in range(3):
        add(PICK, PICK + [0.0, 0.0, 0.10], False, False)
    # grasp: closed and in contact at the pick pose
    for _ in range(3):
        add(PICK, PICK, True, True)
    # lift from z=0.32 to 0.42
    for k in range(1, 7):
        z = PICK[2] + 0.10 * k / 6.0
        p = np.array([PICK[0], PICK[1], z])
        add(p, p, True, True)
    # transport at z=0.42 to the plate xy
    top = np.array([PLATE_CENTER[0], PLATE_CENTER[1], PICK[2] + 0.10])
    for k in range(1, 5):
        a = k / 4.0
        p = (1 - a) * np.array([PICK[0], PICK[1], top[2]]) + a * top
        add(p, p, True, True)
    # descend to rest height
    rest = np.array([PLATE_CENTER[0], PLATE_CENTER[1], PLATE_CENTER[2] + 0.02])
    for k in range(1, 5):
        a = k / 4.0
        p = (1 - a) * top + a * rest
        add(p, p, True, True)
    # release + rest
    if never_release:
        for _ in range(rest_samples):
            add(rest, rest, True, True)
    else:
        for k in range(rest_samples):
            pos = rest.copy()
            if roll_off and k >= 3:
                pos = rest + np.array([0.10, 0.0, 0.0])  # outside the plate footprint
            add(pos, rest + [0.0, 0.0, 0.05], False, False)

    cube_pos = np.asarray(cube)
    ee_pos = np.asarray(ee)
    closed_arr = np.asarray(closed, dtype=bool)
    contact_arr = np.asarray(contact, dtype=bool)
    cube_vel = np.zeros_like(cube_pos)

    if slip == "contact":
        # contact drops for one lift sample
        contact_arr[9] = False
    elif slip == "distance":
        # cube jumps 5 cm away from the TCP for one lift sample
        cube_pos[9] = cube_pos[9] + np.array([0.05, 0.0, 0.0])

    return {
        "cube_pos": cube_pos,
        "cube_vel": cube_vel,
        "gripper_closed": closed_arr,
        "gripper_contact": contact_arr,
        "ee_pos": ee_pos,
        "plate_center": PLATE_CENTER,
        "plate_half_extents": PLATE_HALF,
        "dt": DT,
    }


def test_cube_placed_and_rests_one_second_passes():
    res = pick_success.pick_place_success(_make_traj(), PARAMS)
    assert res.picked
    assert res.lifted
    assert res.transported
    assert res.descended
    assert res.released
    assert res.rests_on_plate
    assert res.held_through
    assert res.strict_success is True
    assert res.rest_held_s >= 1.0


def test_cube_slips_during_lift_fails():
    for slip in ("contact", "distance"):
        res = pick_success.pick_place_success(_make_traj(slip=slip), PARAMS)
        assert res.held_through is False
        assert res.lifted is False
        assert res.strict_success is False


def test_released_but_rolls_off_plate_fails():
    res = pick_success.pick_place_success(_make_traj(roll_off=True), PARAMS)
    assert res.released is True
    assert res.lifted and res.transported and res.descended
    assert res.rests_on_plate is False
    assert res.strict_success is False


def test_never_released_fails():
    res = pick_success.pick_place_success(_make_traj(never_release=True), PARAMS)
    assert res.released is False
    assert res.rests_on_plate is False
    assert res.strict_success is False


def test_gripper_contact_during_rest_fails():
    traj = _make_traj()
    traj["gripper_contact"] = traj["gripper_contact"].copy()
    traj["gripper_contact"][-5] = True
    res = pick_success.pick_place_success(traj, PARAMS)
    assert res.rests_on_plate is False
    assert res.strict_success is False


def test_short_rest_fails():
    # 5 rest samples at dt=0.1 = 0.5 s < 1.0 s
    res = pick_success.pick_place_success(_make_traj(rest_samples=5), PARAMS)
    assert res.rests_on_plate is False
    assert res.strict_success is False


def test_trajectory_validation_errors():
    traj = _make_traj()
    del traj["cube_pos"]
    with pytest.raises(ValueError, match="missing required keys"):
        pick_success.pick_place_success(traj, PARAMS)
    bad = _make_traj()
    bad["cube_pos"] = bad["cube_pos"][:, :2]
    with pytest.raises(ValueError, match="cube_pos"):
        pick_success.pick_place_success(bad, PARAMS)
    bad_dt = _make_traj()
    bad_dt["dt"] = 0.0
    with pytest.raises(ValueError, match="dt"):
        pick_success.pick_place_success(bad_dt, PARAMS)
