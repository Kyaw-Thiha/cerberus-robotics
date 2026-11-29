"""Contract suite for local planners, run for every capability config. HARNESS, NOT SIMULATOR."""

import math

import numpy as np
import pytest

from planning.interfaces.capabilities import load_capabilities
from planning.interfaces.protocols import LocalPlanner, LocalStatus
from planning.interfaces.registry import LOCAL_PLANNERS
from planning.interfaces.types import GridMap, Pose2D, Route, RoutePose
from planning.tests.contract.conftest import CFG, FP
from planning.tests.harness.kinematic_sim import HarnessConfig, run_episode
from planning.tests.harness.maps import RES

CAPS_NAMES = ["jeplo", "jeplo_adapted", "jeplo_slow", "ppo"]


def make_local(caps):
    return LOCAL_PLANNERS.create("follower", caps, CFG["local"])


def zigzag():
    return Route((RoutePose(Pose2D(1, 1, 0.0)),
                  RoutePose(Pose2D(4, 1, math.pi / 2), rotate_here=True, stop_here=True),
                  RoutePose(Pose2D(4, 4, 0.0), rotate_here=True, stop_here=True),
                  RoutePose(Pose2D(7, 4, 0.0), stop_here=True)))


@pytest.mark.parametrize("caps_name", CAPS_NAMES)
def test_protocol_and_full_route_without_gap_commands(caps_name):
    caps = load_capabilities(caps_name)
    lp = make_local(caps)
    assert isinstance(lp, LocalPlanner)
    grid = GridMap(np.zeros((200, 200), dtype=bool), (0, 0), RES)
    res = run_episode(grid, FP, caps, zigzag(), lp, HarnessConfig(seed=1), keep_trace=True)
    assert res.gap_ticks == 0
    assert res.success, res.reason
    for vx, vy in zip(res.trace["vx"], res.trace["vy"]):
        for v in (vx, vy):
            assert v == 0.0 or abs(v) >= caps.min_nonzero_speed - 1e-12


@pytest.mark.parametrize("caps_name", CAPS_NAMES)
def test_stop_is_hard_zero_in_every_stop_state(caps_name):
    caps = load_capabilities(caps_name)
    lp = make_local(caps)
    grid = GridMap(np.zeros((200, 200), dtype=bool), (0, 0), RES)
    res = run_episode(grid, FP, caps, zigzag(), lp, HarnessConfig(seed=1), keep_trace=True)
    stops = [i for i, s in enumerate(res.trace["status"]) if s in ("stop", "done")]
    assert stops
    for i in stops:
        assert res.trace["vx"][i] == res.trace["vy"][i] == res.trace["wz"][i] == 0.0


@pytest.mark.parametrize("caps_name", CAPS_NAMES)
def test_align_hysteresis(caps_name):
    caps = load_capabilities(caps_name)
    lp = make_local(caps)
    lp.reset(Route((RoutePose(Pose2D(0, 0, 0)), RoutePose(Pose2D(5, 0, 0), stop_here=True))))
    enter, exit_ = CFG["local"]["align_enter_deg"], CFG["local"]["align_exit_deg"]
    seq = [(enter - 1, LocalStatus.DRIVE), (enter + 1, LocalStatus.ALIGN), (enter - 1, LocalStatus.ALIGN),
           ((enter + exit_) / 2, LocalStatus.ALIGN), (exit_ - 1, LocalStatus.DRIVE), (exit_ + 1, LocalStatus.DRIVE)]
    t = 0.0
    lp.step(Pose2D(0, 0, 0.0), t)
    for deg, expect in seq:
        t += 0.02
        out = lp.step(Pose2D(0, 0, math.radians(deg)), t)
        assert out.status == expect, (deg, out.status, expect)
        if expect == LocalStatus.ALIGN:
            assert out.cmd.vx == 0.0


@pytest.mark.parametrize("caps_name", CAPS_NAMES)
def test_stuck_recovery_triggers_and_is_logged(caps_name, caplog):
    caps = load_capabilities(caps_name)
    lp = make_local(caps)
    lp.reset(Route((RoutePose(Pose2D(0, 0, 0)), RoutePose(Pose2D(9, 0, 0), stop_here=True))))
    saw_replan = saw_recover = saw_fail = False
    t = 0.0
    with caplog.at_level("WARNING"):
        while t < 40.0 and not saw_fail:
            out = lp.step(Pose2D(0, 0, 0), t)  # the robot never moves
            saw_recover |= out.status == LocalStatus.RECOVER
            saw_replan |= out.replan_requested
            saw_fail |= out.status == LocalStatus.FAILED
            t += 0.02
    assert saw_recover and saw_replan and saw_fail
    assert any("STUCK" in r.message for r in caplog.records)
    assert any("replan" in r.message for r in caplog.records)
