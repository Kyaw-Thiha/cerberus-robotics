"""Q4 PLAN C1: the hold modes on a fake relative-IK arm (Lab semantics, pure Python).

The plant is `q4_hold.FakeServoArm`::

    desired = current + ik_scale * action        # Lab DiffIK action term, relative mode, scale 0.5
    current = desired + push / K                  # quasi-static PD arm under a constant external push

Derivation of the as-run equilibrium (used as the tolerance source in the assertions):

    as_run commands action = clip(err, limit/ik_scale), so the commanded delta is ik_scale*err = 0.5*err.
    One step: e' = e - 0.5*e + d = 0.5*e + d   (d = push/K, the arm's deflection under the push)
    Fixed point: e* = d / (1 - 0.5) = 2d = 2*push/K.

    closed_loop commands delta = clip(err, limit), i.e. e' = e - e + d = d -> e* = d = push/K.
    zero_delta commands 0, i.e. e' = e + d -> e grows by d every step, unbounded.

With push = 3 N and K = 300 N/m: d = 10 mm, so as_run settles at 20 mm and closed_loop at 10 mm, both below the
15 mm per-step command limit (the saturation case is covered separately).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

_Q4 = Path(__file__).resolve().parents[1]
_REPO = _Q4.parents[2]
for _p in (str(_Q4), str(_REPO)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import q4_hold as hold

from policy.manipulation.go2_arx5_stack import layout
from policy.manipulation.go2_arx5_stack import waypoints as wp

PICK = (0.25, 0.0, 0.30)
PLACE = (0.35, 0.0, 0.30)
CFG_KW = {"cube_size": 0.04, "hover_height": layout.HOVER_HEIGHT, "ik_scale": layout.IK_ACTION_SCALE}


def cfg(mode, **kw):
    return wp.PickPlaceConfig(**CFG_KW, hold_mode=mode, **kw)


# ---------------------------------------------------------------------------------------------------------
# 1. the three hold modes under a constant push
# ---------------------------------------------------------------------------------------------------------
def test_closed_loop_converges_and_stays_within_tolerance_under_a_push():
    rows = hold.run_close(cfg("closed_loop"), steps=40)
    pred = hold.predicted_steady_state_error(cfg("closed_loop"))
    assert pred["closed_loop_m"] == pytest.approx(0.010)  # F/K, the stated model
    tail = rows[-5:]
    for row in tail:
        assert row["err_norm"] == pytest.approx(pred["closed_loop_m"], abs=1e-9), row
    # and it got there quickly: within the first 5 steps
    assert rows[4]["err_norm"] == pytest.approx(pred["closed_loop_m"], abs=1e-9)
    stats = hold.summarize(rows)
    assert stats["zero_commands_with_error"] == 0  # PLAN C1 forbids a zero hold while the error is nonzero


def test_zero_delta_drifts_without_bound():
    rows = hold.run_close(cfg("zero_delta"), steps=40)
    closed = hold.run_close(cfg("closed_loop"), steps=40)
    drift = rows[-1]["err_norm"]
    assert drift == pytest.approx(40 * 0.010, rel=0.05)  # d per step, 40 steps (the approach leaves a ~0 error)
    assert drift > 10 * closed[-1]["err_norm"]
    # every single command in the phase is the literal zero pose command
    assert all(a == 0.0 for r in rows for a in r["action"])


def test_as_run_settles_at_the_derived_equilibrium():
    rows = hold.run_close(cfg("as_run"), steps=40)
    pred = hold.predicted_steady_state_error(cfg("as_run"))
    assert pred["as_run_m"] == pytest.approx(0.020)  # 2F/K
    for row in rows[-5:]:
        assert row["err_norm"] == pytest.approx(pred["as_run_m"], abs=1e-9)
    assert not pred["saturated"]


def test_saturated_case_matches_the_closed_form():
    # 5 N at K=300 -> d = 16.7 mm > the 15 mm per-step limit: the command cannot overcome it, so the error grows
    # by d - limit every step instead of settling (the closed form says so, and the plant must agree)
    cfg_ = cfg("closed_loop")
    pred = hold.predicted_steady_state_error(cfg_, push=(0.0, 0.0, 5.0))
    assert pred["saturated"] and pred["closed_loop_m"] is None
    rows = hold.run_close(cfg_, steps=40, push=(0.0, 0.0, 5.0))
    # first step jumps to the raw deflection d, then every step adds d - limit
    assert rows[1]["err_norm"] == pytest.approx(pred["deflection_m"], abs=1e-6)
    per_step = rows[-1]["err_norm"] - rows[-2]["err_norm"]
    assert per_step == pytest.approx(pred["closed_loop_drift_per_step_m"], rel=1e-3)


def test_a_lagging_plant_reaches_the_same_steady_state():
    rows = hold.run_close(cfg("closed_loop"), steps=80, alpha=0.25)
    assert rows[-1]["err_norm"] == pytest.approx(0.010, abs=5e-4)


# ---------------------------------------------------------------------------------------------------------
# 2. as_run must stay byte-identical, and the modes must differ only where the plan says
# ---------------------------------------------------------------------------------------------------------
def _reference_as_run(err, rot, cfg_):
    """The pre-Q4 formula, copied from the module's git history (`relative_ik_action` + clip)."""
    pos = wp.clip_norm((err[0] * cfg_.gain_pos, err[1] * cfg_.gain_pos, err[2] * cfg_.gain_pos),
                       cfg_.max_pos_action)
    rotv = wp.clip_norm((rot[0] * cfg_.gain_rot, rot[1] * cfg_.gain_rot, rot[2] * cfg_.gain_rot),
                        cfg_.max_rot_action)
    return pos, rotv


@pytest.mark.parametrize("mode", ["as_run", "zero_delta", "closed_loop"])
def test_defaults_reproduce_the_pre_q4_behaviour_for_as_run(mode):
    machine = wp.ScriptedPickPlace(cfg("as_run"))
    machine.reset(PICK, PLACE)
    eef, rot = (0.25, 0.0, 0.56), (0.0, 1.5, 0.0)
    for _ in range(400):
        act = machine.step(eef, rot)
        if machine.finished:
            break
        if mode == "as_run":
            ref_pos, ref_rot = _reference_as_run(
                (machine.target[0] - eef[0], machine.target[1] - eef[1], machine.target[2] - eef[2])
                if machine.phase not in (wp.Phase.LIFT,) else
                (machine.command_target[0] - eef[0], machine.command_target[1] - eef[1],
                 machine.command_target[2] - eef[2]),
                rot,
                machine.cfg,
            )
            assert act.pos == pytest.approx(ref_pos, abs=1e-12)
            assert act.rot == pytest.approx(ref_rot, abs=1e-12)
        eef = (eef[0], eef[1], eef[2] + 0.5 * act.pos[2])
        rot = tuple(rot[i] - 0.5 * act.rot[i] for i in range(3))


def test_mode_only_changes_the_close_and_lift_commands():
    machines = {}
    for mode in ("as_run", "zero_delta", "closed_loop"):
        m = wp.ScriptedPickPlace(cfg(mode))
        m.reset(PICK, PLACE)
        machines[mode] = m
    eef = (0.25, 0.0, 0.56)
    # approach phases must be identical in every mode
    for _ in range(200):
        acts = {m: machines[m].step(eef, (0.0, 0.0, 0.0)) for m in machines}
        if machines["as_run"].phase is wp.Phase.CLOSE:
            break
        for mode in ("zero_delta", "closed_loop"):
            assert acts[mode].pos == pytest.approx(acts["as_run"].pos, abs=1e-12)
            assert acts[mode].rot == pytest.approx(acts["as_run"].rot, abs=1e-12)
        eef = (eef[0] + wp.commanded_delta(acts["as_run"].pos, 0.5)[0],
               eef[1], eef[2] + wp.commanded_delta(acts["as_run"].pos, 0.5)[2])
    # in CLOSE they differ
    acts = {m: machines[m].step(eef, (0.0, 0.0, 0.0)) for m in machines}
    assert acts["zero_delta"].pos == (0.0, 0.0, 0.0)
    assert all(acts["zero_delta"].rot[i] == 0.0 for i in range(3))
    assert acts["closed_loop"].pos != pytest.approx(acts["as_run"].pos)


def test_closed_loop_never_commands_a_zero_delta_while_the_error_is_nonzero():
    machine = wp.ScriptedPickPlace(cfg("closed_loop"))
    machine.reset(PICK, PLACE)
    eef = (0.25, 0.05, 0.33)
    seen = 0
    for _ in range(200):
        act = machine.step(eef, (0.01, 0.0, 0.0))
        if machine.finished:
            break
        err = machine.command_target
        if machine.phase in (wp.Phase.CLOSE, wp.Phase.LIFT) and err is not None:
            gap = math.dist(err, eef)
            if gap > 1e-9:
                assert math.dist(act.pos, (0.0, 0.0, 0.0)) > 0.0
                seen += 1
        eef = tuple(eef[i] + 0.5 * act.pos[i] for i in range(3))
    assert seen > 5


# ---------------------------------------------------------------------------------------------------------
# 3. lift ramp, settle delay, speed scale
# ---------------------------------------------------------------------------------------------------------
def _lift_targets(mode="closed_loop", **kw):
    machine = wp.ScriptedPickPlace(cfg(mode, **kw))
    machine.reset(PICK, PLACE)
    targets = []
    # jump straight into LIFT: drive the machine with the grasp pose so ABOVE_PICK/DESCEND pass instantly
    for _ in range(4000):
        if machine.phase is wp.Phase.LIFT:
            break
        pos = machine.target if machine.phase is not wp.Phase.CLOSE else machine.command_target
        leg = machine.phase
        machine.step(pos, (0.0, 0.0, 0.0))
        if leg is wp.Phase.CLOSE:
            pass
    while machine.phase is wp.Phase.LIFT and len(targets) < 200:
        targets.append(machine.command_target)
        machine.step(targets[-1], (0.0, 0.0, 0.0))
    return targets


def test_lift_target_rises_at_the_configured_speed():
    targets = _lift_targets("closed_loop", control_dt=0.05, lift_speed_m_s=0.10)
    zs = [t[2] for t in targets]
    step = 0.10 * 0.05
    for i in range(1, len(zs)):
        assert zs[i] - zs[i - 1] == pytest.approx(step, abs=1e-9)
    # the LIFT waypoint ends when the target is within hover_pos_tol of the hover height (waypoints.py:115-116)
    assert PICK[2] + 0.10 - zs[-1] <= 0.015 + 1e-9


def test_half_speed_lift_takes_twice_as_long():
    one = _lift_targets("closed_loop", lift_speed_scale=1.0)
    half = _lift_targets("closed_loop", lift_speed_scale=0.5)
    assert abs(half[-1][2] - one[-1][2]) <= 0.005 + 1e-9
    # the half-speed ramp covers 2.5 mm per step instead of 5 mm, so it needs about twice as many steps
    assert len(half) >= 1.8 * len(one)


def test_settle_delay_holds_the_grasp_pose_before_the_lift():
    targets = _lift_targets("closed_loop", settle_delay_s=0.3, control_dt=0.05)
    settle_steps = 6
    for t in targets[:settle_steps]:
        assert t[2] == pytest.approx(PICK[2], abs=1e-9)
    assert targets[settle_steps][2] > PICK[2]


def test_hold_mode_validation():
    with pytest.raises(ValueError):
        wp.PickPlaceConfig(hold_mode="nope")
    with pytest.raises(ValueError):
        wp.PickPlaceConfig(settle_delay_s=-0.1)
    with pytest.raises(ValueError):
        wp.PickPlaceConfig(lift_speed_scale=0.0)


# ---------------------------------------------------------------------------------------------------------
# 4. lift_speed_scale applies to every hold mode (Q4 review M4)
# ---------------------------------------------------------------------------------------------------------
def _machine_in_lift(mode: str, scale: float):
    machine = wp.ScriptedPickPlace(cfg(mode, lift_speed_scale=scale))
    machine.reset(PICK, PLACE)
    for _ in range(4000):
        if machine.phase is wp.Phase.LIFT:
            return machine
        pos = machine.target if machine.phase is not wp.Phase.CLOSE else machine.command_target
        machine.step(pos, (0.0, 0.0, 0.0))
    raise RuntimeError("never reached LIFT")


def test_lift_speed_scale_slows_the_command_limit_for_as_run_too():
    """Before the M4 fix the scale was inert for as_run: both commands were 15 mm. It now scales the limit."""
    full = _machine_in_lift("as_run", 1.0)
    half = _machine_in_lift("as_run", 0.5)
    eef = PICK  # the grasp pose: a 10 cm error to the hover target, i.e. well past the command limit
    act_full = full.step(eef, (0.0, 0.0, 0.0))
    act_half = half.step(eef, (0.0, 0.0, 0.0))
    delta_full = math.sqrt(sum(v * v for v in wp.commanded_delta(act_full.pos, 0.5)))
    delta_half = math.sqrt(sum(v * v for v in wp.commanded_delta(act_half.pos, 0.5)))
    assert delta_full == pytest.approx(0.015, abs=1e-12)
    assert delta_half == pytest.approx(0.0075, abs=1e-12)


def test_lift_speed_scale_does_not_touch_the_close_phase():
    """The scale is a LIFT-only limit: the same CLOSE step at 1.0 and 0.5 must be identical."""
    far = (PICK[0] - 0.10, PICK[1], PICK[2])
    for mode in ("as_run", "closed_loop"):
        acts = []
        for scale in (1.0, 0.5):
            machine = wp.ScriptedPickPlace(cfg(mode, lift_speed_scale=scale))
            machine.reset(PICK, PLACE)
            for _ in range(4000):
                if machine.phase is wp.Phase.CLOSE:
                    break
                machine.step(machine.target, (0.0, 0.0, 0.0))
            acts.append(machine.step(far, (0.0, 0.0, 0.0)))
        assert acts[0].pos == pytest.approx(acts[1].pos, abs=1e-12)
        assert acts[0].rot == pytest.approx(acts[1].rot, abs=1e-12)
        assert acts[0].gripper == wp.GRIPPER_ACTION_CLOSE


def test_zero_delta_stays_zero_at_half_speed():
    machine = _machine_in_lift("zero_delta", 0.5)
    act = machine.step(PICK, (0.0, 0.0, 0.0))
    assert act.pos == (0.0, 0.0, 0.0)
