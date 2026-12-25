import numpy as np
import pytest

from policy.manipulation.skills.counter_pick import success as counter_success
from policy.manipulation.skills.floor_pick import success as floor_success

SKILLS = (floor_success, counter_success)
DT = 0.02
START_Z = 0.02


def _call(mod, traj, params=None):
    name = "floor_pick_success" if mod is floor_success else "counter_pick_success"
    return getattr(mod, name)(traj, params)


class _Builder:
    def __init__(self, start_z=START_Z):
        self.start_z = start_z
        self.obj = []
        self.ee = []
        self.contact = []
        self.fallen = []

    def add(self, z, contact=(True, True), ee_offset=(0.0, 0.0, 0.0), fallen=False):
        self.obj.append([0.5, 0.0, z])
        self.ee.append([0.5 + ee_offset[0], ee_offset[1], z + ee_offset[2]])
        self.contact.append(contact)
        self.fallen.append(fallen)

    def lift(self, lift_m=0.15, ramp=5):
        for _ in range(5):
            self.add(self.start_z, (False, False), (0.0, 0.0, 0.3))
        for k in range(1, ramp + 1):
            self.add(self.start_z + lift_m * k / ramp)

    def hold(self, samples, z=None, contact=(True, True)):
        z = self.start_z + 0.15 if z is None else z
        for _ in range(samples):
            self.add(z, contact)

    def build(self):
        return {
            "object_pos": np.asarray(self.obj, dtype=float),
            "ee_pos": np.asarray(self.ee, dtype=float),
            "finger_contact": np.asarray(self.contact, dtype=bool),
            "fallen": np.asarray(self.fallen, dtype=bool),
            "dt": DT,
        }


def _success_traj(hold_samples=61, lift_m=0.15):
    b = _Builder()
    b.lift(lift_m=lift_m)
    b.hold(hold_samples, z=START_Z + lift_m)
    return b.build()


def test_both_skills_pass_after_one_second_at_15_cm():
    for mod in SKILLS:
        params = mod.load_strict_success()
        assert params["lift_height_m"] == 0.15
        assert params["hold_time_s"] == 1.0
        assert params["contact_gap_s"] == 0.06
        assert params["max_grasp_distance_m"] > 0.0
        out = _call(mod, _success_traj())
        assert out.lifted is True
        assert out.held_for is True
        assert out.not_dropped is True
        assert out.not_fallen is True
        assert out.strict_success is True, out.reason
        assert out.held_up_s >= 1.0


def test_skill_yaml_rule_blocks_are_equal():
    assert floor_success.load_strict_success() == counter_success.load_strict_success()


def test_14_9_cm_fails():
    for mod in SKILLS:
        out = _call(mod, _success_traj(lift_m=0.149))
        assert out.lifted is False
        assert out.strict_success is False


def test_held_0_98_s_fails():
    # the lift ramp ends at target height; 49 more samples give 50 held-and-up samples = 0.98 s
    for mod in SKILLS:
        out = _call(mod, _success_traj(hold_samples=49))
        assert out.held_for is False
        assert out.strict_success is False
        assert out.held_up_s == pytest.approx(0.98)


def test_reached_15_cm_then_dropped_before_end_fails():
    for mod in SKILLS:
        b = _Builder()
        b.lift()
        b.hold(61)
        for _ in range(3):
            b.add(START_Z + 0.15, (False, False), (0.0, 0.0, 0.2))
        out = _call(mod, b.build())
        assert out.lifted is True
        assert out.not_dropped is False
        assert out.strict_success is False


def test_robot_fell_after_success_fails():
    for mod in SKILLS:
        b = _Builder()
        b.lift()
        b.hold(61)
        b.fallen[-1] = True
        out = _call(mod, b.build())
        assert out.held_for is True
        assert out.not_fallen is False
        assert out.strict_success is False


def test_object_thrown_up_without_contact_fails():
    for mod in SKILLS:
        b = _Builder()
        for _ in range(5):
            b.add(START_Z, (False, False), (0.0, 0.0, 0.3))
        for k in range(1, 6):
            b.add(START_Z + 0.50 * k / 5.0, (False, False), (0.0, 0.0, 0.3))
        b.hold(61, z=START_Z + 0.50, contact=(False, False))
        out = _call(mod, b.build())
        assert out.lifted is False
        assert out.held_for is False
        assert out.strict_success is False


def test_up_1_2_s_then_lowered_to_10_cm_still_held_passes():
    for mod in SKILLS:
        b = _Builder()
        b.lift()
        b.hold(61)
        for k in range(1, 6):
            b.add(START_Z + 0.15 - 0.05 * k / 5.0)
        b.hold(10, z=START_Z + 0.10)
        out = _call(mod, b.build())
        assert out.lifted is True
        assert out.held_for is True
        assert out.not_dropped is True
        assert out.strict_success is True, out.reason


def test_up_1_2_s_let_go_regrasp_without_1_s_up_again_fails():
    for mod in SKILLS:
        b = _Builder()
        b.lift()
        b.hold(61)
        for _ in range(3):
            b.add(START_Z + 0.15, (False, False), (0.0, 0.0, 0.2))
        b.hold(20)
        out = _call(mod, b.build())
        assert out.not_dropped is True
        assert out.held_for is False
        assert out.strict_success is False


def test_only_one_finger_in_contact_is_not_held():
    for mod in SKILLS:
        b = _Builder()
        for _ in range(5):
            b.add(START_Z, (True, False), (0.0, 0.0, 0.0))
        for k in range(1, 6):
            b.add(START_Z + 0.15 * k / 5.0, (True, False))
        b.hold(61, z=START_Z + 0.15, contact=(True, False))
        out = _call(mod, b.build())
        assert out.lifted is False
        assert out.strict_success is False


def test_contact_flicker_of_0_04_s_is_not_a_release():
    for mod in SKILLS:
        b = _Builder()
        b.lift()
        b.hold(30)
        b.hold(2, z=START_Z + 0.15, contact=(False, False))
        b.hold(29)
        out = _call(mod, b.build())
        assert out.held_for is True
        assert out.strict_success is True, out.reason
        assert out.held_up_s >= 1.0


def test_contact_gap_of_0_1_s_is_a_release():
    for mod in SKILLS:
        b = _Builder()
        b.lift()
        b.hold(30)
        for _ in range(5):
            b.add(START_Z + 0.15, (False, False), (0.0, 0.0, 0.0))
        b.hold(29)
        out = _call(mod, b.build())
        assert out.held_up_s < 1.0
        assert out.held_for is False
        assert out.strict_success is False


def test_object_resting_beyond_grasp_distance_is_not_held():
    for mod in SKILLS:
        b = _Builder()
        for _ in range(10):
            b.add(START_Z, (True, True), (0.0, 0.0, 0.20))
        out = _call(mod, b.build())
        assert out.lifted is False
        assert out.strict_success is False


def test_trajectory_validation_errors():
    for mod in SKILLS:
        traj = _success_traj()
        del traj["object_pos"]
        with pytest.raises(ValueError, match="missing required keys"):
            _call(mod, traj)
        bad = _success_traj()
        bad["object_pos"] = bad["object_pos"][:, :2]
        with pytest.raises(ValueError, match="object_pos"):
            _call(mod, bad)
        bad_contact = _success_traj()
        bad_contact["finger_contact"] = bad_contact["finger_contact"][:, :1]
        with pytest.raises(ValueError, match="finger_contact"):
            _call(mod, bad_contact)
        bad_dt = _success_traj()
        bad_dt["dt"] = 0.0
        with pytest.raises(ValueError, match="dt"):
            _call(mod, bad_dt)


def test_contact_flicker_in_the_last_samples_is_not_a_release():
    for mod in SKILLS:
        for gap, expected in ((2, True), (10, False)):
            traj = _success_traj(hold_samples=70)
            traj["finger_contact"][-gap:] = False
            assert _call(mod, traj).strict_success is expected


def test_contact_gap_at_0_04_s_recording_dt_spans_one_missed_sample():
    # Recorded at 25 Hz: dt 0.04 s. contact_gap_s 0.06 spans one missed sample (0.04 s),
    # not two (0.08 s).
    for mod in SKILLS:
        params = mod.load_strict_success()
        b = _Builder()
        b.lift()
        b.hold(30)
        b.hold(25)  # extra hold after ramp: held-up run 56 samples at 0.04 s = 2.2 s
        traj = b.build()
        traj["dt"] = 0.04
        out = _call(mod, traj, params)
        assert out.strict_success is True, out.reason

        b2 = _Builder()
        b2.lift()
        b2.hold(10)
        b2.hold(1, contact=(False, False))  # 0.04 s flicker bridged
        b2.hold(30)
        traj2 = b2.build()
        traj2["dt"] = 0.04
        out2 = _call(mod, traj2, params)
        assert out2.strict_success is True, out2.reason

        b3 = _Builder()
        b3.lift()
        b3.hold(10)
        b3.hold(2, contact=(False, False))  # 0.08 s > contact_gap_s -> release
        b3.hold(20)
        traj3 = b3.build()
        traj3["dt"] = 0.04
        out3 = _call(mod, traj3, params)
        assert out3.strict_success is False
        assert out3.held_for is False
