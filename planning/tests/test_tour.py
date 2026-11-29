"""The chained exploration tour: goal picking, continuous driving, honest misses, and the record payload."""

import math

import numpy as np

from common.cerberus_eval.nav_loop import MockBackend
from planning.global_planner.core.astar import astar, path_is_collision_free
from planning.occupancy import BLOCKED, FREE, OccupancyConfig, OccupancyGrid, inflate
from planning.tour import TourConfig, pick_tour_goals, run_tour, tour_npz_payload
import itertools


def make_grid(mask, *, res=0.1, radius_m=0.2):
    grid = np.where(mask, FREE, BLOCKED).astype(np.int8)
    return OccupancyGrid(grid=grid, origin_xy=(0.0, 0.0), resolution_m=res, floor_z=0.0,
                         config=OccupancyConfig(resolution_m=res), scene_id="toy",
                         inflated=inflate(grid, radius_m, res))


def test_goal_picking_is_deterministic_reachable_and_long_enough():
    grid = make_grid(np.ones((120, 140), dtype=bool))
    start = (1.0, 1.0)
    a = pick_tour_goals(grid, start, seed=5, n=3, min_total_m=6.0)
    b = pick_tour_goals(grid, start, seed=5, n=3, min_total_m=6.0)
    assert a == b and len(a) >= 3
    total = 0.0
    pose = start
    for goal in a:
        assert grid.is_free(*goal)
        plan = astar(grid, pose, goal)
        assert plan.success
        total += plan.length_m
        pose = goal
    assert total >= 6.0


def test_tour_goes_round_a_wall_and_reaches_every_goal():
    mask = np.ones((100, 100), dtype=bool)
    mask[:, 50] = False          # a wall ...
    mask[40:60, 50] = True       # ... with one gap
    grid = make_grid(mask)
    backend = MockBackend(1)
    backend.reset([(1.0, 1.0, 0.0)])
    goals = [(1.0, 8.0), (8.0, 8.0), (8.0, 1.0)]
    result = run_tour(backend, grid, goals, config=TourConfig(goal_tolerance_m=0.3, max_leg_time_s=90.0,
                                                             max_total_time_s=240.0))
    assert result.success, (result.reached, result.final_distances_m, result.notes)
    assert result.net_displacement_m > 3.0
    # the inflation band is the planner's safety margin, not geometry: a corner cut through it is not a collision
    assert path_is_collision_free(grid, [(x, y) for x, y, _ in result.trace], inflated=False)
    assert len(result.rows) == len(result.commands) == len(result.trace) - 1


def test_unreachable_goal_is_reported_not_faked():
    mask = np.ones((60, 60), dtype=bool)
    mask[:, 30] = False
    grid = make_grid(mask)
    backend = MockBackend(1)
    backend.reset([(1.0, 1.0, 0.0)])
    result = run_tour(backend, grid, [(5.0, 5.0)], config=TourConfig(max_leg_time_s=5.0, max_total_time_s=10.0))
    assert not result.success
    assert result.reached == [False]
    assert result.notes and "unreachable" in result.notes[0]
    assert math.isclose(result.final_distances_m[0], math.hypot(4.0, 4.0), rel_tol=1e-6)


def test_stop_dwell_is_bounded_and_recorded_as_zero_command_rows():
    grid = make_grid(np.ones((60, 60), dtype=bool))
    backend = MockBackend(1)
    backend.reset([(0.5, 0.5, 0.0)])
    config = TourConfig(goal_tolerance_m=0.3, stop_dwell_s=0.8, max_total_time_s=60.0)
    result = run_tour(backend, grid, [(2.5, 2.5)], config=config)
    dwell = [row for row in result.rows if row.get("dwell")]
    assert result.reached == [True], result.notes
    assert dwell, "the reached stop must be recorded as a visible pause"
    assert all(row["vx"] == 0.0 and row["vy"] == 0.0 and row["wz"] == 0.0 for row in dwell)
    assert math.isclose(len(dwell) * config.dt, 0.8, abs_tol=config.dt)
    assert len(result.rows) == len(result.commands) == len(result.trace) - 1


def test_stop_dwell_cannot_exceed_one_second():
    import pytest

    with pytest.raises(ValueError):
        TourConfig(stop_dwell_s=1.5)


def test_payload_has_the_record_once_fields():
    grid = make_grid(np.ones((40, 40), dtype=bool))
    backend = MockBackend(1)
    backend.reset([(0.5, 0.5, 0.0)])
    result = run_tour(backend, grid, [(2.5, 2.5)], config=TourConfig(goal_tolerance_m=0.3))
    payload = tour_npz_payload(grid, result, scene_id="toy")
    for key in ("t", "pose_xyzw", "cmd", "goal_index", "goal_xy", "fallen", "contact", "goals_xy",
                "reached", "grid", "grid_origin_xy", "grid_resolution_m", "metrics",
                "path_xy", "path_leg", "path_offsets"):
        assert key in payload, key
    n = len(payload["t"])
    assert payload["pose_xyzw"].shape == (n, 7)
    assert payload["cmd"].shape == (n, 3)
    assert payload["grid"].shape == grid.grid.shape
    np.savez_compressed("/tmp/tour_test.npz", **payload)  # must be serialisable as-is


def _slew_limiter(max_vx: float = 0.6, accel: float = 1.0):
    from common.cerberus_policies.command_limiter import CommandRateLimiter

    return CommandRateLimiter(max_rate={"vx": accel, "vy": accel, "wz": 2.0},
                              max_abs={"vx": max_vx, "vy": max_vx, "wz": 1.0})


def test_slew_limiter_removes_the_step_to_zero_at_a_stop():
    """Session 12 A0: with the command slew on, no recorded step changes vx by more than rate x dt."""
    mask = np.ones((80, 80), dtype=bool)
    grid = make_grid(mask)
    backend = MockBackend(1)
    backend.reset([(1.0, 1.0, 0.0)])
    limiter = _slew_limiter(max_vx=0.6, accel=1.0)
    config = TourConfig(goal_tolerance_m=0.3, max_leg_time_s=60.0, max_total_time_s=120.0, stop_dwell_s=1.0)
    result = run_tour(backend, grid, [(6.0, 1.0)], config=config, limiter=limiter)
    assert result.success, (result.reached, result.notes)
    vx = [row["vx"] for row in result.rows]
    steps = [abs(b - a) for a, b in itertools.pairwise(vx)]
    assert max(steps) <= 1.0 * config.dt + 1e-9, max(steps)
    assert max(vx) > 0.3, "the tour still has to walk"
    assert abs(vx[-1]) < 1e-3, "the stop ends at zero"
    assert any(row.get("braking") for row in result.rows), "the deceleration is recorded as its own rows"
    # the first command after a stop is a ramp, not a jump
    resumed = [s for s in steps if s > 1e-9]
    assert resumed and max(resumed) <= 1.0 * config.dt + 1e-9


def test_hull_check_runs_on_every_leg_and_the_driven_plan_is_clear():
    """The tour's own plan must pass the hull test it hands to the controller."""
    from planning.footprint import Footprint
    from planning.local_planner.core.hull_path import HullPathConfig, check_path

    mask = np.ones((100, 100), dtype=bool)
    mask[:60, 50:52] = False      # a wall at x = 5.0 .. 5.2, open above y = 6.0: the route has to turn corners
    grid = make_grid(mask, res=0.1, radius_m=0.2)
    hull = Footprint.from_points(np.array([[-0.40, -0.18], [0.40, -0.18], [0.40, 0.18], [-0.40, 0.18]]))
    backend = MockBackend(1)
    backend.reset([(2.0, 2.0, 0.0)])
    config = TourConfig(goal_tolerance_m=0.3, max_leg_time_s=90.0, max_total_time_s=240.0,
                        hull=hull, hull_config=HullPathConfig(margin_m=0.0))
    result = run_tour(backend, grid, [(7.0, 2.2)], config=config)
    assert result.hull_reports, "a hull check must run on every leg"
    assert all(r["ok"] for r in result.hull_reports), result.hull_reports
    planned = result.leg_paths[0]
    assert check_path(grid, hull, planned, HullPathConfig(margin_m=0.0)).ok
    assert result.success, (result.reached, result.notes)


def test_a_leg_the_hull_cannot_clear_is_refused_not_driven():
    """A body far wider than the planner's circle: the repair cannot clear the plan, so the leg is refused."""
    from planning.footprint import Footprint
    from planning.local_planner.core.hull_path import HullPathConfig

    mask = np.ones((80, 80), dtype=bool)
    mask[:, :] = True
    mask[:, 0] = False
    mask[0, :] = False
    mask[:, -1] = False
    mask[-1, :] = False
    grid = make_grid(mask, res=0.1, radius_m=0.2)
    hull = Footprint.from_points(np.array([[-1.2, -1.2], [1.2, -1.2], [1.2, 1.2], [-1.2, 1.2]]))
    backend = MockBackend(1)
    backend.reset([(1.0, 1.0, 0.0)])
    config = TourConfig(goal_tolerance_m=0.3, max_leg_time_s=30.0, max_total_time_s=60.0,
                        hull=hull, hull_config=HullPathConfig(margin_m=0.0, max_iter=3))
    result = run_tour(backend, grid, [(3.0, 3.0)], config=config)
    assert not result.success
    assert result.reached == [False]
    assert any("hull path NOT clear" in note for note in result.notes), result.notes
    assert result.rows == [], "a refused leg must not drive the robot at all"


class FrozenBackend:
    """A robot that accepts commands and never moves: the session-11 stall, without the physics."""

    num_envs = 1

    def __init__(self) -> None:
        self.commands: list[dict] = []

    def step(self, commands) -> None:
        self.commands.append(dict(commands[0]))

    def poses(self):
        return [(1.0, 1.0, 0.0)]

    def falls(self):
        return [False]


def test_stuck_detector_backs_off_then_abandons_the_leg():
    mask = np.ones((80, 80), dtype=bool)
    grid = make_grid(mask)
    backend = FrozenBackend()
    limiter = _slew_limiter(max_vx=0.6, accel=1.0)
    config = TourConfig(goal_tolerance_m=0.3, max_leg_time_s=60.0, max_total_time_s=120.0, stop_dwell_s=1.0)
    result = run_tour(backend, grid, [(6.0, 6.0)], config=config, limiter=limiter)
    assert not result.success
    assert result.reached == [False]
    assert any("stuck" in note for note in result.notes), result.notes
    assert any("abandoned" in note for note in result.notes), result.notes
    assert any(row.get("backoff") for row in result.rows), "a back-off must be recorded"
    assert not result.fallen
    # the back-off is a real reverse command, not another forward push
    assert min(row["vx"] for row in result.rows if row.get("backoff")) < -0.05


def test_the_driven_path_ends_at_the_stop_even_when_the_repair_moved_it():
    """The controller stops at the end of the path: the path must end at the room stop (measured 12:35: 0.31 m short)."""
    import math as _math

    from planning.footprint import Footprint
    from planning.local_planner.core.hull_path import HullPathConfig

    mask = np.ones((60, 60), dtype=bool)
    mask[:, 0] = False
    grid = make_grid(mask, res=0.1, radius_m=0.2)
    hull = Footprint.from_points(np.array([[-0.30, -0.16], [0.30, -0.16], [0.30, 0.16], [-0.30, 0.16]]))
    backend = MockBackend(1)
    backend.reset([(1.0, 1.0, 0.0)])
    goal = (4.0, 1.0)
    config = TourConfig(goal_tolerance_m=0.3, max_leg_time_s=60.0, max_total_time_s=120.0,
                        hull=hull, hull_config=HullPathConfig(margin_m=0.06))
    result = run_tour(backend, grid, [goal], config=config)
    assert result.leg_paths
    end = result.leg_paths[0][-1]
    assert _math.dist(end, goal) <= 1e-9, end
    if result.reached[0]:
        last = result.trace[-1]
        assert _math.hypot(last[0] - goal[0], last[1] - goal[1]) <= config.goal_tolerance_m + 0.05


def test_the_controller_stops_closer_than_the_gate_counts():
    """The controller's 0.20 m stop plus a repaired end must still land inside the gate's 0.30 m."""
    import math as _math

    from planning.footprint import Footprint
    from planning.local_planner.core.hull_path import HullPathConfig

    mask = np.ones((60, 60), dtype=bool)
    mask[:, 0] = False
    grid = make_grid(mask, res=0.1, radius_m=0.2)
    hull = Footprint.from_points(np.array([[-0.30, -0.16], [0.30, -0.16], [0.30, 0.16], [-0.30, 0.16]]))
    backend = MockBackend(1)
    backend.reset([(1.0, 1.0, 0.0)])
    goal = (4.0, 1.0)
    config = TourConfig(goal_tolerance_m=0.3, max_leg_time_s=60.0, max_total_time_s=120.0,
                        hull=hull, hull_config=HullPathConfig(margin_m=0.06))
    result = run_tour(backend, grid, [goal], config=config)
    assert result.reached[0], (result.final_distances_m, result.notes)
    # arrival is the tour's own 0.30 m (0.9 x tolerance), which is what the gate counts
    assert result.final_distances_m[0] <= 0.30 + 1e-6, result.final_distances_m


def test_a_robot_that_circles_the_stop_is_counted_as_arrived():
    """JEPLO orbits a stop it cannot creep into; arrival is the tour's 0.30 m, not the controller's tolerance."""
    from planning.tour import TourConfig, run_tour
    from planning.occupancy import OccupancyConfig, OccupancyGrid, FREE
    import numpy as np

    class Orbiter:
        """Moves at 0.3 m/s on a 0.25 m circle around the goal: never closer than 0.22 m, never at rest."""

        num_envs = 1

        def __init__(self, goal):
            self.goal = goal
            self.theta = 0.0

        def step(self, commands):
            self.theta += 0.02

        def poses(self):
            import math as m
            x = self.goal[0] + 0.25 * m.cos(self.theta)
            y = self.goal[1] + 0.25 * m.sin(self.theta)
            return [(x, y, self.theta)]

        def falls(self):
            return [False]

    grid = np.full((80, 80), FREE, dtype=np.int8)
    g = OccupancyGrid(grid=grid, origin_xy=(0.0, 0.0), resolution_m=0.1, floor_z=0.0, config=OccupancyConfig())
    goal = (4.0, 4.0)
    result = run_tour(Orbiter(goal), g, [goal], config=TourConfig(goal_tolerance_m=0.3, max_leg_time_s=30.0,
                                                                 max_total_time_s=60.0))
    assert result.reached == [True], (result.reached, result.final_distances_m, result.notes)
    assert result.final_distances_m[0] <= 0.3


def test_snap_to_free_moves_a_start_out_of_the_inflated_band():
    """Session 14: a start a few centimetres inside the inflated band must not abandon the leg."""
    import numpy as np

    from planning.occupancy import BLOCKED, FREE, OccupancyConfig, OccupancyGrid
    from planning.tour import snap_to_free

    grid = np.full((40, 40), FREE, dtype=np.int8)
    grid[:, 0] = BLOCKED
    occ = OccupancyGrid(grid=grid, origin_xy=(0.0, 0.0), resolution_m=0.1, floor_z=0.0,
                        config=OccupancyConfig(resolution_m=0.1), scene_id="toy")
    inflated = np.zeros_like(grid, dtype=bool)
    inflated[:, 0] = True
    inflated[:, 1] = True  # a 0.2 m band the planner refuses
    occ.inflated = inflated
    snapped = snap_to_free(occ, (0.05, 1.0), max_radius_m=0.4)
    assert snapped != (0.05, 1.0)
    assert occ.is_free(snapped[0], snapped[1], inflated=True)
    # a healthy start is returned unchanged
    assert snap_to_free(occ, (2.0, 1.0)) == (2.0, 1.0)
