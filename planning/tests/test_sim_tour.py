"""``planning.sim_tour`` drives a physics-shaped backend with the real planner stack: the loop is checked here on the
kinematic harness robot (no Isaac), so a bug in the loop shows up in seconds instead of on the GPU box."""

import math

import numpy as np
import pytest

from planning.interfaces.capabilities import load_capabilities
from planning.interfaces.config import load_planning_config
from planning.interfaces.factory import build_doors
from planning.sim_tour import PlannedTourConfig, run_planned_tour
from planning.tests.harness.kinematic_sim import HarnessConfig, KinematicRobot
from planning.tests.harness.maps import get_map


class _HarnessBackend:
    """The ``TourBackend`` protocol around one ``KinematicRobot`` (deterministic, no noise)."""

    def __init__(self, caps, pose):
        self.robot = KinematicRobot(caps, pose, HarnessConfig(turn_translation_m_per_rad=0.0), np.random.default_rng(0))
        self.dt = 1.0 / caps.command_rate_hz
        self.num_envs = 1

    def step(self, commands):
        from planning.interfaces.types import Cmd

        c = commands[0]
        self.robot.step(c if isinstance(c, Cmd) else Cmd(c["vx"], c["vy"], c["wz"]), self.dt)

    def poses(self):
        p = self.robot.pose
        return [(p.x, p.y, p.yaw)]

    def falls(self):
        return [False]


@pytest.mark.parametrize("planner", ["lattice_hull", "astar_se2_simple"])
def test_planned_tour_reaches_goal_and_never_commands_the_jeplo_gap(planner):
    cfg = load_planning_config()
    caps = load_capabilities("jeplo_adapted")
    grid, doors = get_map("corridor_house")
    doors = build_doors(cfg, grid, None) if doors is None else doors
    from planning.eval.planner_comparison import make_pairs

    pairs = make_pairs(grid, 1, 0)
    start, goal_pose = pairs[0]
    start, goal = (start.x, start.y), (goal_pose.x, goal_pose.y)
    backend = _HarnessBackend(caps, _pose(start))
    result, log = run_planned_tour(backend, grid, doors, [goal], cfg, caps, planner_name=planner,
                                   config=PlannedTourConfig(max_total_time_s=200.0))
    assert log["planner"] == planner and log["map_source"] == grid.label
    assert result.reached[0], (result.notes, result.final_distances_m)
    assert not result.fallen
    nz = np.abs(np.asarray(result.commands)[:, :2])
    assert ((nz == 0) | (nz >= caps.min_nonzero_speed - 1e-6)).all()
    assert result.rows[-1]["dwell"]  # a tour stops with a hard zero before the next leg
    assert result.duration_s > 0.0


def test_planned_tour_reports_unreachable_goal_instead_of_driving():
    cfg = load_planning_config()
    caps = load_capabilities("jeplo_adapted")
    grid, _ = get_map("two_rooms")
    # a wall cell as the goal: no route can end inside an obstacle
    iy, ix = map(int, np.argwhere(grid.occupied)[0])
    goal = grid.centre_of(iy, ix)
    free = np.argwhere(~grid.occupied)[0]
    backend = _HarnessBackend(caps, _pose(grid.centre_of(int(free[0]), int(free[1]))))
    result, log = run_planned_tour(backend, grid, [], [goal], cfg, caps, planner_name="lattice_hull",
                                   config=PlannedTourConfig(max_total_time_s=20.0))
    assert result.reached == [False]
    assert log["legs"] == [] and any("unreachable" in n for n in result.notes)
    assert len(result.commands) == 0


def _pose(xy):
    from planning.interfaces.types import Pose2D

    return Pose2D(float(xy[0]), float(xy[1]), math.pi / 2)


def test_plan_from_pose_retries_from_the_nearest_roomy_cell():
    """Measured failure (real house): the robot stops in a doorway where every lattice first step collides.

    The geometry case is covered by the run itself; this checks the retry logic - a first call that fails, then a
    plan from the roomiest cell within the search radius, recorded in the notes.
    """
    import numpy as np

    from planning.global_planner.core.footprints import clearance_map
    from planning.interfaces.types import GridMap, PlanResult, Pose2D, Route, RoutePose
    from planning.sim_tour import plan_from_pose

    blocked = np.zeros((60, 60), dtype=bool)
    blocked[0, :] = blocked[-1, :] = blocked[:, 0] = blocked[:, -1] = True   # walls all round
    grid = GridMap(blocked, (0.0, 0.0), 0.05)
    clr = clearance_map(grid.occupied, grid.resolution_m)

    calls: list[Pose2D] = []

    class _StubPlanner:
        name = "stub"

        def plan(self, _grid, start, goal, doors=()):
            calls.append(start)
            if len(calls) == 1:
                return PlanResult(False, None, "search exhausted or expansion limit reached")
            route = Route((RoutePose(Pose2D(start.x, start.y, start.yaw), False, True, ""),
                           RoutePose(Pose2D(goal.x, goal.y, 0.0), False, True, "")), {})
            return PlanResult(True, route, "ok")

    notes: list[str] = []
    result = plan_from_pose(_StubPlanner(), grid, clr, (0.30, 0.30, 0.0), (2.0, 2.0), [], notes, 2)
    assert result.success and len(calls) == 2
    assert notes and notes[0].startswith("goal 3:") and "no valid first step" in notes[0]
    # the retry starts away from the wall, facing the goal - not at the pressed pose
    assert calls[1].x > 0.30 and calls[1].y > 0.30
