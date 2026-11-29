"""Follower state machine, stuck recovery and the full chain on the harness. HARNESS, NOT SIMULATOR."""

import math

import numpy as np
import pytest

from planning.interfaces.capabilities import load_capabilities
from planning.interfaces.config import footprint_from_config, load_planning_config
from planning.interfaces.protocols import LocalStatus
from planning.interfaces.types import Cmd, GridMap, Pose2D, Route, RoutePose
from planning.local_planner.core.chain import FollowerChain
from planning.local_planner.core.follower import Follower
from planning.local_planner.core.stuck_recovery import StuckParams, StuckRecovery
from planning.tests.harness.kinematic_sim import HarnessConfig, rect_collides, run_episode
from planning.tests.harness.maps import RES

CFG = load_planning_config()
CAPS = load_capabilities("jeplo")
FP = footprint_from_config(CFG)
LOCAL = CFG["local"]


def straight_route(length=4.0, yaw=0.0):
    return Route((RoutePose(Pose2D(0, 0, yaw)), RoutePose(Pose2D(length * math.cos(yaw), length * math.sin(yaw), yaw), stop_here=True)))


def L_route():
    return Route((RoutePose(Pose2D(0, 0, 0.0)),
                  RoutePose(Pose2D(3, 0, math.pi / 2), rotate_here=True, stop_here=True),
                  RoutePose(Pose2D(3, 3, math.pi / 2), stop_here=True)))


def test_align_when_heading_error_large_then_drive():
    f = Follower(CAPS, LOCAL)
    f.reset(straight_route(4.0))
    cmd, st, _ = f.step(Pose2D(0, 0, math.radians(120)), 0.0)
    assert st == LocalStatus.ALIGN and cmd.vx == 0.0 and 0 < abs(cmd.wz) <= CAPS.yaw_rate_inplace_max
    cmd, st, _ = f.step(Pose2D(0, 0, math.radians(20)), 0.1)   # below enter (30) but above exit (10): stays ALIGN
    assert st == LocalStatus.ALIGN
    cmd, st, _ = f.step(Pose2D(0, 0, math.radians(5)), 0.2)    # below exit: DRIVE
    assert st == LocalStatus.DRIVE and cmd.vx >= CAPS.min_nonzero_speed


def test_align_hysteresis_does_not_chatter():
    f = Follower(CAPS, LOCAL)
    f.reset(straight_route(4.0))
    f.step(Pose2D(0, 0, 0.0), 0.0)
    states = []
    for i, deg in enumerate([5, 15, 25, 29, 31, 25, 15, 11, 9, 15, 25]):
        _, st, _ = f.step(Pose2D(0, 0, math.radians(deg)), 0.02 * i)
        states.append(st)
    assert states[:4] == [LocalStatus.DRIVE] * 4
    assert states[4] == LocalStatus.ALIGN and states[5:8] == [LocalStatus.ALIGN] * 3  # held until below exit (10)
    assert states[8] == LocalStatus.DRIVE


def test_stop_is_a_hard_zero_and_at_goal_the_route_completes():
    f = Follower(CAPS, LOCAL)
    f.reset(straight_route(2.0))
    cmd, st, note = f.step(Pose2D(1.97, 0, 0.0), 0.0)
    assert st == LocalStatus.STOP and cmd.is_zero()
    assert f.step(Pose2D(2.0, 0, 0), 0.1)[0].is_zero()
    cmd, st, _ = f.step(Pose2D(2.0, 0, 0), 0.5)
    assert st == LocalStatus.DONE and cmd.is_zero()


def test_speeds_follow_capabilities():
    f = Follower(CAPS, LOCAL)
    f.reset(straight_route(8.0))
    assert f.step(Pose2D(0, 0, 0), 0.0, clearance_m=2.0)[0].vx == CAPS.straight_speed_range[1]
    assert f.step(Pose2D(0, 0, 0), 0.02, clearance_m=0.6)[0].vx == CAPS.straight_speed_range[0]
    assert f.step(Pose2D(0, 0, 0), 0.04, clearance_m=0.3)[0].vx == CAPS.tight_speed


def test_corner_stops_then_rotates_in_place_then_goes():
    grid = GridMap(np.zeros((160, 160), dtype=bool), (-1.0, -1.0), RES)
    chain = FollowerChain(CAPS, LOCAL)
    res = run_episode(grid, FP, CAPS, L_route(), chain, HarnessConfig(seed=1), keep_trace=True)
    assert res.success and res.gap_ticks == 0 and res.n_rotations >= 1 and res.n_stops >= 2
    st = res.trace["status"]
    i = st.index("stop")
    assert "align" in st[i:] and res.trace["vx"][i] == 0.0


def test_stuck_recovery_sequence_and_failure_report():
    p = StuckParams(window_s=1.0, min_progress_m=0.05, backup_s=0.5, rotate_s=0.4, max_failures=2, stop_s=0.1)
    rec = StuckRecovery(CAPS, p)
    pose, t, cmds, replans = Pose2D(0, 0, 0), 0.0, [], 0
    while t < 10.0:
        out = rec.update(t, pose, moving_state=True)
        if out.cmd is not None:
            cmds.append(out.cmd)
        replans += out.replan
        t += 0.02
        if replans:
            break
    assert any("STUCK" in e for e in rec.events)
    assert any(c.vx <= -CAPS.min_nonzero_speed for c in cmds)     # backed up inside the allowed range
    assert any(abs(c.wz) > 0 and c.vx == 0 for c in cmds)         # rotated a little
    assert replans == 1 and any("replan" in e for e in rec.events)
    # a second stall with no progress reaches max_failures
    failed = False
    while t < 20.0:
        out = rec.update(t, pose, moving_state=True)
        failed |= out.failed
        t += 0.02
        if failed:
            break
    assert failed and any("reporting failure" in e for e in rec.events)


def test_progress_prevents_stuck():
    rec = StuckRecovery(CAPS, StuckParams(1.0, 0.05, 0.5, 0.4, 2))
    for i in range(400):
        out = rec.update(i * 0.02, Pose2D(0.02 * i, 0, 0), True)
        assert out.cmd is None


def test_chain_reports_failure_against_a_blocked_route():
    """Robot is held still by a wall in front of it: the chain must recover, ask for replans, then FAIL."""
    occ = np.zeros((100, 100), dtype=bool)
    occ[:, 60:] = True
    grid = GridMap(occ, (0.0, 0.0), RES)
    route = Route((RoutePose(Pose2D(2.0, 2.0, 0)), RoutePose(Pose2D(4.5, 2.0, 0), stop_here=True)))
    chain = FollowerChain(CAPS, LOCAL)
    res = run_episode(grid, FP, CAPS, route, chain, HarnessConfig(max_time_s=60, seed=2),
                      replan=lambda pose: route)
    assert not res.success and res.reason in ("collision", "stuck_failed")


def test_chain_never_commands_the_gap_on_random_routes():
    grid = GridMap(np.zeros((200, 200), dtype=bool), (0, 0), RES)
    rng = np.random.default_rng(0)
    for k in range(5):
        pts = rng.uniform(1.5, 8.5, size=(4, 2))
        poses = []
        for i, p in enumerate(pts):
            nxt = pts[min(i + 1, len(pts) - 1)]
            yaw = math.atan2(nxt[1] - p[1], nxt[0] - p[0]) if i < len(pts) - 1 else poses[-1].pose.yaw
            poses.append(RoutePose(Pose2D(p[0], p[1], yaw), rotate_here=0 < i < len(pts) - 1, stop_here=i > 0))
        res = run_episode(grid, FP, CAPS, Route(tuple(poses)), FollowerChain(CAPS, LOCAL), HarnessConfig(seed=k))
        assert res.gap_ticks == 0


def test_rect_collision_exact():
    occ = np.zeros((60, 60), dtype=bool)
    occ[:, 40:] = True  # wall from x = 2.0
    grid = GridMap(occ, (0, 0), RES)
    assert not rect_collides(grid, FP, Pose2D(1.5, 1.5, 0.0))        # nose at 1.80
    assert rect_collides(grid, FP, Pose2D(1.75, 1.5, 0.0))           # nose at 2.05
    assert not rect_collides(grid, FP, Pose2D(1.5, 1.5, math.pi / 2))  # width axis toward the wall
    assert rect_collides(grid, FP, Pose2D(1.5, 1.5, 0.0 + 0.0) if False else Pose2D(-1, 1.5, 0))  # off-map
