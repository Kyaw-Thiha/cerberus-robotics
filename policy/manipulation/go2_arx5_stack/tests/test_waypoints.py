import math
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[4]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from policy.manipulation.go2_arx5_stack import layout
from policy.manipulation.go2_arx5_stack import waypoints as wp

PICK = layout.CUBE_2_DEFAULT_POS
PLACE = layout.CUBE_1_DEFAULT_POS
STOW_TCP = (0.25, 0.0, 0.56)  # roughly where the stowed TCP sits in the env frame
CFG = wp.PickPlaceConfig(
    cube_size=layout.CUBE_SIZE,
    hover_height=layout.HOVER_HEIGHT,
    ik_scale=layout.IK_ACTION_SCALE,
)


def _norm(v):
    return math.sqrt(sum(x * x for x in v))


def simulate(
    machine,
    eef0=STOW_TCP,
    rot0=(0.0, 1.5, 0.0),
    max_steps=3000,
    tracking=1.0,
    cfg=CFG,
):
    """First-order plant: the commanded pose moves by ik_scale * action and the TCP follows it (times `tracking`)."""
    eef, rot = list(eef0), list(rot0)
    log = []
    for _ in range(max_steps):
        act = machine.step(tuple(eef), tuple(rot))
        log.append((act, tuple(eef), tuple(rot)))
        if machine.finished:
            break
        cmd = wp.commanded_delta(act.pos, cfg.ik_scale)
        cmd_rot = wp.commanded_delta(act.rot, cfg.ik_scale)
        for i in range(3):
            eef[i] += tracking * cmd[i]
            rot[i] -= tracking * cmd_rot[i]
    return log


def make_machine(cfg=CFG, pick=PICK, place=PLACE):
    machine = wp.ScriptedPickPlace(cfg)
    machine.reset(pick, place)
    return machine


def test_clip_norm_preserves_direction_and_leaves_short_vectors():
    assert wp.clip_norm((0.0, 0.0, 0.0), 0.1) == (0.0, 0.0, 0.0)
    assert wp.clip_norm((0.03, 0.0, 0.04), 0.1) == (0.03, 0.0, 0.04)
    clipped = wp.clip_norm((0.3, 0.0, 0.4), 0.1)
    assert _norm(clipped) == pytest.approx(0.1)
    assert clipped[0] / clipped[2] == pytest.approx(0.3 / 0.4)


def test_relative_ik_action_is_clipped_to_the_ik_scale():
    pos, rot = wp.relative_ik_action((1.0, -2.0, 0.5), (0.0, 3.0, 0.0), CFG)
    assert _norm(pos) == pytest.approx(CFG.max_pos_action)
    assert _norm(rot) == pytest.approx(CFG.max_rot_action)
    # The commanded step (scale * action) stays within the configured per-step limits.
    assert (
        _norm(wp.commanded_delta(pos, CFG.ik_scale)) <= CFG.max_command_step_m + 1e-12
    )
    assert (
        _norm(wp.commanded_delta(rot, CFG.ik_scale)) <= CFG.max_command_rot_rad + 1e-12
    )
    # Small errors pass through unscaled (stock Mimic convention: action = target - current).
    pos, rot = wp.relative_ik_action((0.004, 0.0, -0.003), (0.0, 0.01, 0.0), CFG)
    assert pos == (0.004, 0.0, -0.003)
    assert rot == (0.0, 0.01, 0.0)


def test_config_validation():
    with pytest.raises(ValueError):
        wp.PickPlaceConfig(ik_scale=0.0)
    with pytest.raises(ValueError):
        wp.PickPlaceConfig(close_pause_steps=0)
    with pytest.raises(ValueError):
        wp.PickPlaceConfig(max_command_step_m=-0.01)


def test_step_before_reset_raises():
    with pytest.raises(RuntimeError):
        wp.ScriptedPickPlace(CFG).step(STOW_TCP)


def test_plan_waypoints():
    machine = make_machine()
    plan = {w.phase: w for w in machine.plan}
    assert tuple(w.phase for w in machine.plan) == wp.PHASE_ORDER
    hover = CFG.hover_height
    # above/descend the pick cube
    assert plan[wp.Phase.ABOVE_PICK].target == pytest.approx(
        (PICK[0], PICK[1], PICK[2] + hover)
    )
    assert plan[wp.Phase.DESCEND_PICK].target == pytest.approx(PICK)
    # the release pose is one cube side (plus margin) above the place cube's centre
    release_z = PLACE[2] + CFG.cube_size + CFG.grasp_z_offset + CFG.place_margin
    assert plan[wp.Phase.DESCEND_PLACE].target == pytest.approx(
        (PLACE[0], PLACE[1], release_z)
    )
    assert plan[wp.Phase.RETREAT].target == pytest.approx(
        (PLACE[0], PLACE[1], release_z + hover)
    )
    # gripper commands: open before the grasp, closed from the grasp until the release
    open_phases = {
        wp.Phase.ABOVE_PICK,
        wp.Phase.DESCEND_PICK,
        wp.Phase.OPEN,
        wp.Phase.RETREAT,
    }
    for w in machine.plan:
        assert w.gripper == (
            wp.GRIPPER_ACTION_OPEN
            if w.phase in open_phases
            else wp.GRIPPER_ACTION_CLOSE
        )
    assert machine.phase is wp.Phase.ABOVE_PICK
    assert not machine.finished


def test_grasp_z_offset_shifts_grasp_and_release():
    cfg = wp.PickPlaceConfig(cube_size=0.04, grasp_z_offset=0.01)
    machine = wp.ScriptedPickPlace(cfg)
    machine.reset(PICK, PLACE)
    plan = {w.phase: w for w in machine.plan}
    assert plan[wp.Phase.DESCEND_PICK].target[2] == pytest.approx(PICK[2] + 0.01)
    assert plan[wp.Phase.DESCEND_PLACE].target[2] == pytest.approx(
        PLACE[2] + 0.04 + 0.01 + cfg.place_margin
    )


def test_full_episode_visits_phases_in_order_and_finishes():
    machine = make_machine()
    log = simulate(machine)
    assert machine.done and not machine.failed
    seen = []
    for act, _, _ in log[:-1]:
        if not seen or seen[-1] is not act.phase:
            seen.append(act.phase)
    assert tuple(seen) == wp.PHASE_ORDER
    assert machine.failure_reason is None
    # the fake TCP ends over the place cube, at retreat height
    _, eef_end, _ = log[-1]
    retreat = machine.plan[-1].target
    assert _norm(tuple(a - b for a, b in zip(eef_end, retreat))) <= CFG.hover_pos_tol


def test_actions_stay_within_the_clip_and_have_seven_dims():
    machine = make_machine()
    log = simulate(machine)
    assert len(log) < 600
    for act, _, _ in log:
        vec = act.as_list()
        assert len(vec) == wp.ACTION_DIM == layout.ACTION_DIM
        assert _norm(act.pos) <= CFG.max_pos_action + 1e-9
        assert _norm(act.rot) <= CFG.max_rot_action + 1e-9
        assert act.gripper in (wp.GRIPPER_ACTION_OPEN, wp.GRIPPER_ACTION_CLOSE)


def test_close_and_open_hold_for_their_pause_steps():
    machine = make_machine()
    log = simulate(machine)
    counts = {}
    for act, _, _ in log[:-1]:
        counts[act.phase] = counts.get(act.phase, 0) + 1
    assert counts[wp.Phase.CLOSE] == CFG.close_pause_steps
    assert counts[wp.Phase.OPEN] == CFG.open_pause_steps


def test_gripper_only_closes_after_the_descent_and_opens_over_the_place_cube():
    machine = make_machine()
    log = simulate(machine)
    closing = [(act, eef) for act, eef, _ in log[:-1] if act.phase is wp.Phase.CLOSE]
    assert closing
    for _, eef in closing:
        # TCP is at the grasp pose (within the fine tolerance) while the gripper closes
        assert _norm(tuple(a - b for a, b in zip(eef, PICK))) <= CFG.fine_pos_tol + 1e-9
    opening = [eef for act, eef, _ in log[:-1] if act.phase is wp.Phase.OPEN]
    release = machine.plan[5].target
    for eef in opening:
        assert (
            _norm(tuple(a - b for a, b in zip(eef, release))) <= CFG.fine_pos_tol + 1e-9
        )


def test_rotation_error_blocks_advancing():
    machine = make_machine()
    target = machine.plan[0].target
    # position is right on the first waypoint but the hand is still 1 rad off: no transition
    act = machine.step(target, (0.0, 1.0, 0.0))
    assert act.phase is wp.Phase.ABOVE_PICK
    assert _norm(act.rot) > 0.0
    # rotation done as well: the next waypoint is active on the same call
    act = machine.step(target, (0.0, 0.0, 0.0))
    assert act.phase is wp.Phase.DESCEND_PICK


def test_sluggish_tracking_still_converges():
    machine = make_machine()
    log = simulate(machine, tracking=0.6, max_steps=4000)
    assert machine.done, machine.failure_reason


def test_timeout_fails_with_reason_and_then_holds_still():
    cfg = wp.PickPlaceConfig(cube_size=0.04, max_phase_steps=20)
    machine = wp.ScriptedPickPlace(cfg)
    machine.reset(PICK, PLACE)
    act = None
    for _ in range(25):
        act = machine.step(STOW_TCP, (0.0, 0.0, 0.0))  # the plant never moves
        if machine.finished:
            break
    assert machine.failed and not machine.done
    assert "timeout in above_pick" in machine.failure_reason
    assert act.phase is wp.Phase.FAILED
    assert act.pos == (0.0, 0.0, 0.0) and act.rot == (0.0, 0.0, 0.0)
    after = machine.step(STOW_TCP)
    assert after.pos == (0.0, 0.0, 0.0) and after.gripper == wp.GRIPPER_ACTION_OPEN


def test_done_state_is_inert():
    machine = make_machine()
    simulate(machine)
    assert machine.done and machine.target is None
    act = machine.step(STOW_TCP)
    assert act.phase is wp.Phase.DONE
    assert act.as_list() == [0.0] * 6 + [wp.GRIPPER_ACTION_OPEN]


def test_reset_clears_previous_episode():
    machine = make_machine()
    simulate(machine)
    machine.reset(PICK, PLACE)
    assert machine.phase is wp.Phase.ABOVE_PICK
    assert machine.total_steps == 0 and not machine.finished
    assert machine.failure_reason is None


# ---------------------------------------------------------------------------------------------------------
# S17 place-phase instrumentation: `place_hold_steps` and `descend_place_speed_scale`
# ---------------------------------------------------------------------------------------------------------
def _pre_s17_log(cfg, eef0=STOW_TCP, rot0=(0.0, 1.5, 0.0), max_steps=3000, tracking=1.0):
    """`ScriptedPickPlace.step` exactly as it stood before the S17 fields, drove by the same fake plant.

    S17 changed no planning code, so the plan (targets, tolerances, per-waypoint gripper) is taken from a real
    machine and only the stepping logic is reproduced here, line for line from the pre-S17 source.
    """
    builder = wp.ScriptedPickPlace(cfg)
    builder.reset(PICK, PLACE)
    plan = list(builder.plan)
    grasp = plan[1].target  # DESCEND_PICK target == the grasp pose
    settle_s = float(builder.settle_s)
    index = 0
    phase_steps = 0
    phase = plan[0].phase
    finished = False
    eef, rot = list(eef0), list(rot0)
    log = []

    def err_to(target):
        return (target[0] - eef[0], target[1] - eef[1], target[2] - eef[2])

    for _ in range(max_steps):
        if finished:
            log.append(
                wp.ScriptedAction(
                    (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), wp.GRIPPER_ACTION_OPEN, phase
                )
            )
            break
        w = plan[index]
        err = err_to(w.target)
        if w.hold_steps > 0:
            arrived = phase_steps >= w.hold_steps
        else:
            arrived = _norm(err) <= w.pos_tol and _norm(rot) <= cfg.rot_tol
        if arrived:
            index += 1
            phase_steps = 0
            if index >= len(plan):
                phase = wp.Phase.DONE
                finished = True
                log.append(
                    wp.ScriptedAction(
                        (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), wp.GRIPPER_ACTION_OPEN, phase
                    )
                )
                break
            w = plan[index]
            err = err_to(w.target)
            phase = w.phase
        elif phase_steps >= cfg.max_phase_steps:
            phase = wp.Phase.FAILED
            finished = True
            log.append(
                wp.ScriptedAction(
                    (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), wp.GRIPPER_ACTION_OPEN, phase
                )
            )
            break
        phase_steps += 1
        cmd_target = w.target
        if w.phase is wp.Phase.LIFT:
            elapsed = phase_steps * cfg.control_dt
            if elapsed < settle_s:
                cmd_target = grasp
            elif cfg.hold_mode == "closed_loop":
                speed = cfg.lift_speed_m_s * cfg.lift_speed_scale
                dz = min(cfg.hover_height, speed * (elapsed - settle_s))
                cmd_target = (grasp[0], grasp[1], grasp[2] + dz)
        cmd_err = err_to(cmd_target)
        limit_scale = cfg.lift_speed_scale if w.phase is wp.Phase.LIFT else 1.0
        if cfg.hold_mode == "zero_delta" and w.phase in (wp.Phase.CLOSE, wp.Phase.LIFT):
            pos_a, rot_a = (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
        elif cfg.hold_mode == "closed_loop" and w.phase in (wp.Phase.CLOSE, wp.Phase.LIFT):
            pos_a, rot_a = wp.closed_loop_action(cmd_err, tuple(rot), cfg, limit_scale)
        else:
            pos_a, rot_a = wp.relative_ik_action(cmd_err, tuple(rot), cfg, limit_scale)
        log.append(wp.ScriptedAction(pos_a, rot_a, w.gripper, w.phase))
        for i in range(3):
            eef[i] += tracking * wp.commanded_delta(pos_a, cfg.ik_scale)[i]
            rot[i] -= tracking * wp.commanded_delta(rot_a, cfg.ik_scale)[i]
    return log


def _machine(cfg):
    machine = wp.ScriptedPickPlace(cfg)
    machine.reset(PICK, PLACE)
    return machine


def _cfg(**kwargs):
    base = {
        "cube_size": layout.CUBE_SIZE,
        "hover_height": layout.HOVER_HEIGHT,
        "ik_scale": layout.IK_ACTION_SCALE,
    }
    base.update(kwargs)
    return wp.PickPlaceConfig(**base)


def test_place_hold_and_descend_scale_default_to_the_pre_s17_values():
    cfg = wp.PickPlaceConfig()
    assert cfg.place_hold_steps == 0
    assert cfg.descend_place_speed_scale == 1.0


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"hold_mode": "closed_loop", "lift_speed_scale": 0.5},
        {"hold_mode": "zero_delta", "settle_delay_s": 0.1},
        {"max_command_step_m": 0.02, "open_pause_steps": 5, "close_pause_steps": 10},
        {"max_phase_steps": 40},
    ],
)
def test_defaults_reproduce_the_pre_s17_action_sequence(kwargs):
    cfg = _cfg(**kwargs)
    log = simulate(_machine(cfg), cfg=cfg)
    ref = _pre_s17_log(cfg)
    assert [act.as_list() for act, _, _ in log] == [act.as_list() for act in ref]
    assert [act.phase for act, _, _ in log] == [act.phase for act in ref]


def test_place_hold_freezes_the_pose_with_the_gripper_closed_then_descends():
    n = 25
    reference = simulate(_machine(_cfg()))
    cfg = _cfg(place_hold_steps=n)
    machine = _machine(cfg)
    log = simulate(machine, cfg=cfg)
    assert machine.done, machine.failure_reason

    first_descend = next(
        i for i, (act, _, _) in enumerate(log) if act.phase is wp.Phase.DESCEND_PLACE
    )
    hold = log[first_descend - n : first_descend]
    assert len(hold) == n
    assert [act.phase for act, _, _ in hold] == [wp.Phase.ABOVE_PLACE] * n
    for act, eef, _ in hold:
        assert act.pos == (0.0, 0.0, 0.0) and act.rot == (0.0, 0.0, 0.0)
        assert act.gripper == wp.GRIPPER_ACTION_CLOSE
        assert eef == hold[0][1]  # zero motion: the TCP does not move for the whole hold
    # the hold sits between ABOVE_PLACE tracking and the descent, and adds exactly N steps to the episode
    assert log[first_descend - n - 1][0].phase is wp.Phase.ABOVE_PLACE
    assert len(log) == len(reference) + n
    # the counter is reset on phase entry: a second episode from reset() holds for the same N steps
    machine.reset(PICK, PLACE)
    assert len(simulate(machine, cfg=cfg)) == len(log)


def test_descend_place_speed_scale_slows_only_the_descent():
    base_cfg = _cfg()
    base_log = simulate(_machine(base_cfg), cfg=base_cfg)
    cfg = _cfg(descend_place_speed_scale=0.5)
    log = simulate(_machine(cfg), cfg=cfg)

    def first_descent(log_):
        return next(
            i for i, (act, _, _) in enumerate(log_) if act.phase is wp.Phase.DESCEND_PLACE
        )

    scaled_limit = 0.5 * cfg.max_pos_action
    descent = [(act, eef) for act, eef, _ in log if act.phase is wp.Phase.DESCEND_PLACE]
    assert descent
    for act, _ in descent:
        assert _norm(act.pos) <= scaled_limit + 1e-12
    # the descent starts a full hover height above the release pose, so its first action IS the halved clip
    assert _norm(descent[0][0].pos) == pytest.approx(scaled_limit)
    assert _norm(descent[0][0].rot) <= 0.5 * cfg.max_rot_action + 1e-12
    # everything before the descent is untouched ...
    cut_b, cut_s = first_descent(base_log), first_descent(log)
    assert [act.as_list() for act, _, _ in base_log[:cut_b]] == [
        act.as_list() for act, _, _ in log[:cut_s]
    ]
    # ... and the full clip is still used outside DESCEND_PLACE
    assert any(
        _norm(act.pos) == pytest.approx(cfg.max_pos_action) for act, _, _ in base_log
    )
    for act, _, _ in log:
        if act.phase is not wp.Phase.DESCEND_PLACE:
            assert _norm(act.pos) <= cfg.max_pos_action + 1e-12
    # the halved clip needs more descent steps, so the episode is longer
    assert len(descent) > len(
        [a for a, _, _ in base_log if a.phase is wp.Phase.DESCEND_PLACE]
    )
    assert len(log) > len(base_log)


def test_place_hold_zero_is_identical_to_omitting_it():
    a = _cfg()
    b = _cfg(place_hold_steps=0, descend_place_speed_scale=1.0)
    assert [act.as_list() for act, _, _ in simulate(_machine(a), cfg=a)] == [
        act.as_list() for act, _, _ in simulate(_machine(b), cfg=b)
    ]


def test_s17_config_validation():
    with pytest.raises(ValueError):
        wp.PickPlaceConfig(place_hold_steps=-1)
    with pytest.raises(ValueError):
        wp.PickPlaceConfig(descend_place_speed_scale=0.0)
    with pytest.raises(ValueError):
        wp.PickPlaceConfig(descend_place_speed_scale=-0.5)
    # a hold is a deliberate wait, so it must fit inside the phase timeout budget
    with pytest.raises(ValueError):
        wp.PickPlaceConfig(place_hold_steps=300, max_phase_steps=300)
    assert wp.PickPlaceConfig(place_hold_steps=299, max_phase_steps=300).place_hold_steps == 299


def test_place_rot_tol_loosens_only_the_place_arrival():
    """Q5: joint6 pins at its limit at the plate pose; a place-only rotation tolerance lets descend_place arrive."""
    from policy.manipulation.go2_arx5_stack.waypoints import Phase, PickPlaceConfig, ScriptedPickPlace

    def run(place_rot_tol):
        m = ScriptedPickPlace(PickPlaceConfig(place_rot_tol=place_rot_tol, close_pause_steps=1, open_pause_steps=1))
        m.reset((0.0, 0.0, 0.3), (0.5, 0.0, 0.3))
        # drive to DESCEND_PLACE by standing on every waypoint exactly, with a 0.2 rad rotation error only in place
        seen = set()
        for _ in range(400):
            tgt = m.target
            if tgt is None:
                break
            rot = (0.2, 0.0, 0.0) if m.phase in (Phase.ABOVE_PLACE, Phase.DESCEND_PLACE) else (0.0, 0.0, 0.0)
            m.step(tgt, rot)
            seen.add(m.phase)
        return Phase.OPEN in seen or Phase.DONE in seen

    assert run(None) is False  # default 0.08 rad: stuck in the place phases (the Q5 failure)
    assert run(0.3) is True


# ---------------------------------------------------------------------------------------------------------
# S18 strict-place flow: pre-registered placement footprint/z acceptance, then open -> retreat
# ---------------------------------------------------------------------------------------------------------
def _strict_cfg(**kwargs):
    base = {
        "cube_size": layout.CUBE_SIZE,
        "close_pause_steps": 1,
        "open_pause_steps": 1,
        "strict_place_flow": True,
        "max_phase_steps": 120,
    }
    base.update(kwargs)
    return wp.PickPlaceConfig(**base)


def _drive_to_descend(machine, eef=None, rot=(0.0, 0.0, 0.0)):
    for _ in range(200):
        if machine.phase is wp.Phase.DESCEND_PLACE:
            return
        target = machine.target
        assert target is not None, machine.failure_reason
        machine.step(target if eef is None else eef, rot)
    raise AssertionError(f"never reached DESCEND_PLACE: {machine.phase} {machine.failure_reason}")


def test_strict_place_defaults_match_pre_registered_t2_tolerances():
    from policy.manipulation.skills.pick_place.success import load_strict_success

    params = load_strict_success()
    cfg = wp.PickPlaceConfig()
    assert cfg.strict_place_flow is False  # old behavior by default
    assert list(cfg.strict_place_half_extents_m) == list(params["plate_half_extents_m"])
    assert cfg.strict_place_z_tol_m == params["place_z_tol_m"]


def test_strict_place_accepts_box_c_residual_and_runs_open_retreat_done():
    """Box C traces: descend stalls ~0.02 m short in xy with rot_err 0.08-0.14 rad."""
    cfg = _strict_cfg()
    m = wp.ScriptedPickPlace(cfg)
    m.reset(PICK, PLACE)
    _drive_to_descend(m)

    descend_target = m.target
    eef = (descend_target[0] + 0.020, descend_target[1] - 0.009, descend_target[2] + 0.0001)
    rot = (0.135, 0.0, 0.0)
    cube = (
        descend_target[0] + 0.018,
        descend_target[1] - 0.008,
        descend_target[2] - cfg.place_margin + 0.004,
    )
    open_action = m.step(eef, rot, cube_pos=cube)
    assert open_action.phase is wp.Phase.OPEN
    assert open_action.gripper == wp.GRIPPER_ACTION_OPEN
    assert m.phase is wp.Phase.OPEN

    # OPEN pauses for open_pause_steps and then moves to RETREAT.
    m.step(eef, rot)
    assert m.phase is wp.Phase.RETREAT
    retreat_target = m.target
    # first retreat step: still low in z -> not accepted even though xy/rot are off
    low = (eef[0], eef[1], retreat_target[2] - 0.05)
    act = m.step(low, rot)
    assert act.phase is wp.Phase.RETREAT and m.phase is wp.Phase.RETREAT
    # next step: z within hover_pos_tol despite the same xy/rot residual -> DONE
    high = (eef[0], eef[1], retreat_target[2] - 0.01)
    act = m.step(high, rot)
    assert act.phase is wp.Phase.DONE and m.done


def test_strict_place_rejects_cube_outside_footprint_or_rest_z_tolerance():
    cfg = _strict_cfg()
    rest_z = PLACE[2] + layout.CUBE_SIZE
    for cube in (
        (PLACE[0] + cfg.strict_place_half_extents_m[0] + 0.001, PLACE[1], rest_z),
        (PLACE[0], PLACE[1], rest_z + cfg.strict_place_z_tol_m + 0.001),
    ):
        m = wp.ScriptedPickPlace(cfg)
        m.reset(PICK, PLACE)
        _drive_to_descend(m)
        target = m.target
        act = m.step(target, (0.0, 0.0, 0.0), cube_pos=cube)
        assert act.phase is wp.Phase.DESCEND_PLACE
        assert m.phase is wp.Phase.DESCEND_PLACE


def test_default_non_strict_arrival_is_unchanged_and_fails_on_the_same_residual():
    cfg = wp.PickPlaceConfig(cube_size=layout.CUBE_SIZE, close_pause_steps=1, open_pause_steps=1)
    m = wp.ScriptedPickPlace(cfg)
    m.reset(PICK, PLACE)
    _drive_to_descend(m)
    target = m.target
    eef = (target[0] + 0.020, target[1] - 0.009, target[2] + 0.0001)
    cube = (target[0] + 0.018, target[1] - 0.008, target[2] - cfg.place_margin + 0.004)
    act = m.step(eef, (0.135, 0.0, 0.0), cube_pos=cube)
    assert act.phase is wp.Phase.DESCEND_PLACE
    assert m.phase is wp.Phase.DESCEND_PLACE


def test_strict_place_config_validation():
    with pytest.raises(ValueError):
        wp.PickPlaceConfig(strict_place_half_extents_m=(0.05,))
    with pytest.raises(ValueError):
        wp.PickPlaceConfig(strict_place_half_extents_m=(0.05, 0.0))
    with pytest.raises(ValueError):
        wp.PickPlaceConfig(strict_place_z_tol_m=0.0)
    with pytest.raises(ValueError):
        wp.PickPlaceConfig(strict_place_z_tol_m=-0.01)
