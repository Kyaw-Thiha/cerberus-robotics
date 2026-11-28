"""Chained exploration tour: pick reachable goals on a grid, plan A* between them, follow with pure pursuit.

This is the multi-goal counterpart of :func:`planning.kinematic_sim.run_episode` and the shared driver behind
`scripts/explore_tour.py` (kinematic upper bound and, with the Isaac backend, the physics tour). One backend, one
continuous run: the robot is never teleported between goals, so the travelled trail and the net displacement mean
what they say.

The record is the "record once, render many" source for the showcase clips: per control step it stores time, root
pose (XYZW), commands, the active goal, the planned path and contact/fall flags, plus the occupancy grid. Joint
state, the simulated LiDAR depth image and any other backend-specific fields enter through ``extra``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from common.cerberus_policies.command_limiter import CommandRateLimiter
from common.cerberus_policies.safety_limiter import (
    SafetyLimiterConfig,
    heading_clearance,
    limit_command,
)
from planning.footprint import clearance_field
from planning.global_planner.core.astar import astar, traversable_mask
from planning.local_planner.core.hull_path import HullPathConfig, repair_path
from planning.local_planner.core.path_centring import centre_on_passages
from planning.local_planner.core.pure_pursuit import (
    ZERO_COMMAND,
    PurePursuit,
    PurePursuitConfig,
)
from planning.local_planner.core.speed_cap import SpeedCapConfig, combined_cap
from planning.occupancy import OccupancyGrid


class TourBackend(Protocol):
    num_envs: int

    def step(self, commands: Sequence[dict[str, float]]) -> None: ...
    def poses(self) -> list[tuple[float, float, float]]: ...
    def falls(self) -> list[bool]: ...


@dataclass
class TourConfig:
    dt: float = 0.02
    goal_tolerance_m: float = 0.3
    max_leg_time_s: float = 60.0
    max_total_time_s: float = 180.0
    #: clearance/curvature speed cap (None keeps the controller's own slowdown)
    speed_cap: SpeedCapConfig | None = None
    #: control-barrier limiter between planner and command (None keeps the raw command)
    safety: SafetyLimiterConfig | None = None
    #: A* clearance bias: cost multiplier 1 + cost_weight * exp(-clearance / 0.5 m)
    cost_weight: float = 0.0
    #: pause at each reached stop, in seconds. Off by default (the kinematic callers want the clock to mean the
    #: drive); bounded at 1 s because a longer pause at five stops is a fifth of a tour standing still, and the
    #: gate measures that share (session 10).
    stop_dwell_s: float = 0.0
    #: nudge passage vertices toward the local clearance maximum (doorway centring, session 10 item 4a)
    centre_passages: bool = False
    #: the real oriented hull (planning.footprint.Footprint). When given, every planned leg is resampled at the
    #: path-tangent heading and repaired until the hull clears the walls (session 12 item A1).
    hull: Any = None
    #: tuning for that repair (planning.local_planner.core.hull_path.HullPathConfig)
    hull_config: HullPathConfig | None = None
    #: refuse a leg whose repaired path still collides, instead of driving it (the session-11 scrape)
    require_hull_clear: bool = True
    #: stuck detector (session 12 A2): the actual ground speed stays below this fraction of the commanded speed
    #: for ``stuck_detect_s`` seconds -> back off and re-aim, up to ``max_backoffs`` times per leg
    stuck_speed_fraction: float = 0.30
    stuck_detect_s: float = 3.0
    #: progress toward the active goal that a detection window must make, in metres (0.05 m over 3 s = 0.017 m/s)
    stuck_progress_m: float = 0.05
    backoff_s: float = 0.6
    backoff_speed_m_s: float = 0.18
    max_backoffs: int = 3
    #: how a stop is commanded. "slew" (default, the historical behaviour) walks the command to zero at the limiter's
    #: rate; "step" commands an exact zero immediately and holds it. Session 14: JEPLO was trained on step commands
    #: and never on planar speeds below 0.5 m/s, so the slew's ramp through 0-0.5 m/s is out of distribution and is
    #: what shook the robot after every move. JEPLO tours use "step".
    stop_mode: str = "slew"

    def __post_init__(self) -> None:
        if not 0.0 <= float(self.stop_dwell_s) <= 1.0:
            raise ValueError("stop_dwell_s must be within [0, 1] s")
        if not 0.0 < float(self.stuck_speed_fraction) < 1.0:
            raise ValueError("stuck_speed_fraction must be within (0, 1)")
        if float(self.stuck_detect_s) <= 0:
            raise ValueError("stuck_detect_s must be positive")
        if self.stop_mode not in ("slew", "step"):
            raise ValueError("stop_mode must be 'slew' or 'step'")


@dataclass
class TourResult:
    goals: list[tuple[float, float]]
    reached: list[bool]
    final_distances_m: list[float]
    net_displacement_m: float
    path_length_m: float
    duration_s: float
    fallen: bool
    trace: list[tuple[float, float, float]] = field(default_factory=list)
    commands: list[tuple[float, float, float]] = field(default_factory=list)
    rows: list[dict[str, Any]] = field(default_factory=list)
    leg_paths: list[list[tuple[float, float]]] = field(default_factory=list)
    hull_reports: list[dict[str, Any]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def success(self) -> bool:
        return bool(self.goals) and all(self.reached) and not self.fallen


def _reachable_goals(grid: OccupancyGrid, start: tuple[float, float], seed: int,
                     pool: int = 48, min_leg_m: float = 1.5,
                     max_leg_m: float = 15.0) -> list[tuple[tuple[float, float], float]]:
    """Reachable free-cell centres with their A* length from ``start`` (deterministic in ``seed``)."""
    import random

    free = traversable_mask(grid)
    ys, xs = np.nonzero(free)
    if len(ys) < 2:
        return []
    rng = random.Random(seed)
    candidates: list[tuple[tuple[float, float], float]] = []
    orders = list(range(len(ys)))
    rng.shuffle(orders)
    for index in orders[: pool * 3]:
        goal = grid.centre_of(int(ys[index]), int(xs[index]))
        if not grid.is_free(goal[0], goal[1]):
            continue
        plan = astar(grid, start, goal)
        if plan.success and min_leg_m <= plan.length_m <= max_leg_m:
            candidates.append((goal, float(plan.length_m)))
        if len(candidates) >= pool:
            break
    return candidates


def pick_tour_goals(grid: OccupancyGrid, start: tuple[float, float], *, seed: int = 0, n: int = 4,
                    min_total_m: float = 6.0, max_leg_m: float = 15.0) -> list[tuple[float, float]]:
    """``n`` reachable goals chosen farthest-first, so the tour covers the home instead of circling one corner.

    Returns fewer than ``n`` only when the grid offers too few reachable destinations; the caller reports that.
    """
    chosen: list[tuple[float, float]] = []
    current = start
    for _ in range(max(1, n)):
        candidates = _reachable_goals(grid, current, seed + len(chosen), max_leg_m=max_leg_m)
        if not candidates:
            break
        best, _length = max(candidates, key=lambda item: item[1])
        chosen.append(best)
        current = best
    # extend if the planned tour is shorter than the acceptance floor
    guard = 0
    while chosen and guard < 4:
        guard += 1
        total = 0.0
        pose = start
        for goal in chosen:
            plan = astar(grid, pose, goal)
            total += plan.length_m if plan.success else 0.0
            pose = goal
        if total >= min_total_m:
            break
        extra = _reachable_goals(grid, pose, seed + 100 + guard, max_leg_m=max_leg_m)
        if not extra:
            break
        chosen.append(max(extra, key=lambda item: item[1])[0])
    return _order_goals(start, chosen)


def _order_goals(start: tuple[float, float], goals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Nearest-neighbour order from the start, with the farthest goal last.

    Farthest-first picks a good *set*, but visiting it in pick order ping-pongs across the home (measured: 52 m of
    path for four goals in a 16 m house). Nearest-neighbour walks it as a loop; ending on the farthest goal keeps
    the tour's net displacement honest instead of finishing back at the start.
    """
    remaining = list(goals)
    ordered: list[tuple[float, float]] = []
    pose = start
    while remaining:
        nxt = min(remaining, key=lambda goal: math.hypot(goal[0] - pose[0], goal[1] - pose[1]))
        ordered.append(nxt)
        remaining.remove(nxt)
        pose = nxt
    if ordered:
        farthest = max(ordered, key=lambda goal: math.hypot(goal[0] - start[0], goal[1] - start[1]))
        last = ordered.index(farthest)
        ordered[last], ordered[-1] = ordered[-1], ordered[last]
    return ordered


@dataclass
class _Leg:
    index: int
    goal: tuple[float, float]
    path: list[tuple[float, float]]
    controller: PurePursuit
    t: float = 0.0


def snap_to_free(grid, xy: tuple[float, float], *, max_radius_m: float = 0.4) -> tuple[float, float]:
    """The nearest cell centre the planner accepts as a start, within ``max_radius_m`` of ``xy``.

    Returns ``xy`` unchanged when it is already passable (so a healthy tour is bit-for-bit the old tour) or when no
    passable cell is close enough.
    """
    x, y = float(xy[0]), float(xy[1])
    if grid.is_free(x, y, inflated=True):
        return (x, y)
    res = float(grid.resolution_m)
    steps = max(1, int(round(max_radius_m / res)))
    best = None
    best_d = float("inf")
    cx, cy = grid.cell_of(x, y)
    for iy in range(cy - steps, cy + steps + 1):
        for ix in range(cx - steps, cx + steps + 1):
            if not grid.inside(iy, ix):
                continue
            wx, wy = grid.centre_of(iy, ix)
            if not grid.is_free(wx, wy, inflated=True):
                continue
            d = math.hypot(wx - x, wy - y)
            if d < best_d:
                best_d, best = d, (wx, wy)
    return best if best is not None else (x, y)


def run_tour(
    backend: TourBackend,
    grid: OccupancyGrid,
    goals: Sequence[tuple[float, float]],
    *,
    config: TourConfig | None = None,
    pursuit: PurePursuitConfig | None = None,
    limiter: CommandRateLimiter | None = None,
    extra: Callable[[], dict[str, Any]] | None = None,
) -> TourResult:
    """Drive env 0 through ``goals`` without teleporting; one record row per control step."""
    config = config or TourConfig()
    pursuit_cfg = pursuit or PurePursuitConfig(dt=config.dt, goal_tolerance_m=config.goal_tolerance_m)
    # The controller stops at its own tolerance from the end of the path, and the telescope counts a stop from the
    # GOAL: with both at 0.30 m a repaired path whose end sits 0.05 m off the stop parks the robot 0.31 m out and
    # scores it MISSED (measured twice, 12:35 and 12:45). The controller therefore stops closer than the gate.
    import dataclasses as _dc

    # 0.20 m: JEPLO cannot creep below ~0.15 m/s, so a tighter tolerance makes it orbit the stop instead of
    # arriving (measured 12:55: circled at 0.22-0.32 m with a 0.10 m tolerance). 0.20 + a 0.05 m repaired-end
    # shift keeps every counted stop inside the gate's 0.30 m.
    leg_pursuit_cfg = _dc.replace(pursuit_cfg, goal_tolerance_m=min(float(pursuit_cfg.goal_tolerance_m), 0.20))
    pursuit_cfg = leg_pursuit_cfg
    trace: list[tuple[float, float, float]] = []
    commands: list[tuple[float, float, float]] = []
    rows: list[dict[str, Any]] = []
    reached: list[bool] = []
    distances: list[float] = []
    leg_paths: list[list[tuple[float, float]]] = []
    reports: list[dict[str, Any]] = []
    notes: list[str] = []
    fallen = False
    t_total = 0.0

    clearance = None
    cost_field = None
    if config.safety is not None or config.speed_cap is not None or config.cost_weight > 0:
        clearance = clearance_field(grid.grid, grid.resolution_m)
        if config.cost_weight > 0:
            cost_field = np.exp(-clearance / 0.5)

    pose = backend.poses()[0]
    trace.append(pose)
    anchor_start = snap_to_free(grid, (pose[0], pose[1]), max_radius_m=2.0)
    for index, goal in enumerate(goals):
        # Session 14: after a back-off or a doorway squeeze the robot can end up a few centimetres inside the
        # planner's inflated obstacle band, and every later leg then failed with "start_blocked" (measured: a
        # 4-stop tour abandoned goals 3 and 4 at 13 s). The leg is planned from the nearest passable cell within
        # 0.4 m of where the robot actually stands; the controller still drives the robot from its real pose.
        leg_start = snap_to_free(grid, (pose[0], pose[1]), max_radius_m=1.0)
        if leg_start != (float(pose[0]), float(pose[1])):
            notes.append(f"goal {index + 1}: planned from ({leg_start[0]:.2f},{leg_start[1]:.2f}), the nearest "
                         f"passable cell to the robot at ({pose[0]:.2f},{pose[1]:.2f})")
        if not grid.is_free(leg_start[0], leg_start[1], inflated=True):
            # This house's passages are 0.48-0.55 m: with a 0.25 m planning radius a whole corridor can be inside the
            # inflated band, so no near cell is passable (measured: 79 % of a 2 m window, and goals 3-4 abandoned).
            # The leg is then planned from the last stop, which the planner found passable when it planned the leg
            # that ended there; the controller still drives from the robot's real pose.
            leg_start = anchor_start
            notes.append(f"goal {index + 1}: the robot is inside the inflated band with no passable cell within "
                         f"1.0 m; planned from the last passable stop ({leg_start[0]:.2f},{leg_start[1]:.2f})")
        plan = astar(grid, leg_start, goal, cell_cost=cost_field, cost_weight=config.cost_weight)
        if not plan.success:
            leg_paths.append([])
            reached.append(False)
            distances.append(float(math.hypot(goal[0] - pose[0], goal[1] - pose[1])))
            notes.append(f"goal {index + 1} unreachable: {plan.reason}")
            continue
        leg_path = list(plan.path)
        if config.centre_passages:
            leg_path, centring = centre_on_passages(leg_path, grid)
            if centring.get("moved"):
                notes.append(f"goal {index + 1}: centred {centring['moved']} passage vertices "
                             f"(clearance {centring['clearance_before_min_m']} -> "
                             f"{centring['clearance_after_min_m']} m)")
        if config.hull is not None:
            leg_path, hull_report = repair_path(grid, config.hull, leg_path, config.hull_config)
            reports.append(hull_report.to_dict())
            if hull_report.ok:
                notes.append(f"goal {index + 1}: hull path clear ({hull_report.blocked_before} blocked samples "
                             f"repaired, worst margin {hull_report.worst_margin_after_m:.2f} m)")
            else:
                notes.append(f"goal {index + 1}: hull path NOT clear after repair "
                             f"({hull_report.blocked_after} of {hull_report.samples} samples, worst margin "
                             f"{hull_report.worst_margin_after_m:.2f} m)")
                if config.require_hull_clear:
                    leg_paths.append(list(leg_path))
                    reached.append(False)
                    distances.append(float(math.hypot(goal[0] - pose[0], goal[1] - pose[1])))
                    continue
        if leg_path and math.hypot(leg_path[-1][0] - goal[0], leg_path[-1][1] - goal[1]) > 0.05:
            # The repair may move the last vertex inside the stop tolerance. The controller stops at the END OF THE
            # PATH, so without this the robot parks 0.1-0.3 m short of the stop and the tour scores it MISSED
            # (measured 12:35: the robot stood still at 0.31 m from the Kitchen goal with a zero command).
            leg_path.append((float(goal[0]), float(goal[1])))
        leg_paths.append(list(leg_path))
        leg = _Leg(index=index, goal=goal, path=leg_path, controller=PurePursuit(pursuit_cfg, None))
        leg.controller.reset()
        stuck_steps = 0
        backoffs = 0
        abandoned = False
        window_start_t = 0.0
        window_start_d = float(math.hypot(goal[0] - pose[0], goal[1] - pose[1]))
        while leg.t < config.max_leg_time_s and t_total < config.max_total_time_s:
            command = leg.controller.command((pose[0], pose[1], pose[2]), leg.path, dt=config.dt)
            cap_row = None
            if clearance is not None:
                iy, ix = grid.cell_of(pose[0], pose[1])
                d_here = float(clearance[iy, ix]) if grid.inside(iy, ix) else 0.0
                if config.speed_cap is not None:
                    cap_row = combined_cap(leg.path, (pose[0], pose[1]), d_here, config.speed_cap)
                    command["vx"] = min(command["vx"], cap_row["cap"])
                if config.safety is not None:
                    speed = math.hypot(float(command["vx"]), float(command["vy"]))
                    heading = math.atan2(float(command["vy"]), float(command["vx"])) if speed > 1e-6 else pose[2]
                    d_head = heading_clearance(clearance, grid.origin_xy, pose[0], pose[1], heading,
                                               resolution_m=grid.resolution_m)
                    limited = limit_command(command, d_head, config.safety)
                    command = limited.command
                    cap_row = dict(cap_row or {})
                    cap_row["limiter_active"] = limited.active
                    cap_row["limiter_clearance_m"] = d_head
                    cap_row["limiter_cap_m_s"] = limited.cap_m_s
                cap_row = dict(cap_row or {})
                cap_row["clearance_m"] = d_here
            if limiter is not None:
                # the last stage before the policy: no step changes, whatever the cap or the limiter asked for
                command = limiter.apply(command, config.dt)
            previous = pose
            backend.step([command])
            pose = backend.poses()[0]
            fell = bool(backend.falls()[0])
            # Stuck detector, measured as PROGRESS TOWARD THE GOAL over a window. Session 12's first preview spun
            # in place for 25 s at the West Room doorway: the commanded speed was a tiny vx with a large wz, so a
            # "commanded but not moving" test never fired. Progress cannot be fooled that way.
            moved_speed = math.hypot(pose[0] - previous[0], pose[1] - previous[1]) / config.dt
            commanded_speed = math.hypot(float(command["vx"]), float(command["vy"]))
            if commanded_speed > 0.15 and moved_speed < config.stuck_speed_fraction * commanded_speed:
                stuck_steps += 1
            else:
                stuck_steps = 0
            d_now = float(math.hypot(goal[0] - pose[0], goal[1] - pose[1]))
            if t_total - window_start_t >= config.stuck_detect_s:
                progressed = window_start_d - d_now
                if progressed < config.stuck_progress_m and commanded_speed > 0.10:
                    stuck_steps = max(stuck_steps, int(config.stuck_detect_s / config.dt))
                window_start_t = t_total
                window_start_d = d_now
            leg.t += config.dt
            t_total += config.dt
            step_command = (float(command["vx"]), float(command["vy"]), float(command["wz"]))
            trace.append(pose)
            commands.append(step_command)
            row = {
                "t": round(t_total, 4), "x": pose[0], "y": pose[1], "yaw": pose[2],
                "vx": step_command[0], "vy": step_command[1], "wz": step_command[2],
                "goal_index": index, "goal_x": goal[0], "goal_y": goal[1], "fallen": fell,
                "contact": not grid.is_free(pose[0], pose[1], inflated=False),
            }
            if cap_row:
                row.update(cap_row)
            if extra is not None:
                row.update(extra())
            rows.append(row)
            if fell:
                fallen = True
                notes.append(f"fell during goal {index + 1}; legs after it were not run")
                break
            if stuck_steps * config.dt >= config.stuck_detect_s:
                stuck_steps = 0
                if backoffs >= config.max_backoffs:
                    notes.append(f"goal {index + 1}: stuck at ({pose[0]:.2f},{pose[1]:.2f}) after "
                                 f"{backoffs} back-offs; leg abandoned")
                    abandoned = True
                    break
                backoffs += 1
                notes.append(f"goal {index + 1}: stuck at ({pose[0]:.2f},{pose[1]:.2f}); backing off "
                             f"(#{backoffs} of {config.max_backoffs})")
                back = dict(ZERO_COMMAND)
                back["vx"] = -abs(config.backoff_speed_m_s)
                for _ in range(max(1, int(round(config.backoff_s / config.dt)))):
                    step_back = limiter.apply(back, config.dt) if limiter is not None else dict(back)
                    backend.step([step_back])
                    pose = backend.poses()[0]
                    fell = bool(backend.falls()[0])
                    t_total += config.dt
                    trace.append(pose)
                    commands.append((float(step_back["vx"]), float(step_back["vy"]), float(step_back["wz"])))
                    row = {
                        "t": round(t_total, 4), "x": pose[0], "y": pose[1], "yaw": pose[2],
                        "vx": float(step_back["vx"]), "vy": float(step_back["vy"]),
                        "wz": float(step_back["wz"]), "goal_index": index, "goal_x": goal[0],
                        "goal_y": goal[1], "fallen": fell, "backoff": True,
                        "contact": not grid.is_free(pose[0], pose[1], inflated=False),
                    }
                    if extra is not None:
                        row.update(extra())
                    rows.append(row)
                    if fell:
                        break
                if fell:
                    break
                leg.controller.reset()
                window_start_t = t_total
                window_start_d = float(math.hypot(goal[0] - pose[0], goal[1] - pose[1]))
            # Arrival is measured from the ROOM STOP, not from the path end: JEPLO cannot creep below ~0.15 m/s,
            # so with a tight controller tolerance it circles a stop instead of entering it (measured 13:06:
            # 0.22-0.32 m orbit with a live command). The tour's own tolerance (0.30 m) is the contract; take it.
            if math.hypot(goal[0] - pose[0], goal[1] - pose[1]) <= config.goal_tolerance_m * 0.9:
                notes.append(f"goal {index + 1}: arrived within {config.goal_tolerance_m * 0.9:.2f} m of the stop")
                break
            if leg.controller.at_goal(pose, goal):
                break
            if int(t_total * 50) % 250 == 0:
                print(f"[tour] t={t_total:5.1f}s goal {index + 1}/{len(goals)} "
                      f"pose=({pose[0]:.2f},{pose[1]:.2f}) d={math.hypot(goal[0] - pose[0], goal[1] - pose[1]):.2f}m "
                      f"cmd=({step_command[0]:.2f},{step_command[2]:.2f})", flush=True)
        final = float(math.hypot(goal[0] - pose[0], goal[1] - pose[1]))
        distances.append(final)
        reached.append(final <= config.goal_tolerance_m and not fallen and not abandoned)
        if reached[-1]:
            # the goal is a planned, passable cell: it is the next leg's anchor if the robot ends up in the
            # inflated band with no passable cell nearby (see the leg_start logic)
            anchor_start = (float(goal[0]), float(goal[1]))
        # A stop the viewer can see: a short, bounded pause. Rows are recorded like any other step (vx 0) so the
        # gate's standing-share measurement includes it honestly.
        if reached[-1] and not fallen and limiter is not None and config.stop_dwell_s > 0:
            # deceleration slew: the command walks to zero at the limiter's rate instead of stepping there, and the
            # steps are recorded like any other (vx falls, no discontinuity in the log)
            ramp_end = min(t_total + 1.5, config.max_total_time_s)
            while t_total < ramp_end - 1e-9:
                # "step": an exact zero, held -- the trained stop for JEPLO (no ramp through 0-0.5 m/s)
                ramp = (dict(ZERO_COMMAND) if config.stop_mode == "step"
                        else limiter.apply(dict(ZERO_COMMAND), config.dt))
                backend.step([ramp])
                pose = backend.poses()[0]
                fell = bool(backend.falls()[0])
                t_total += config.dt
                trace.append(pose)
                commands.append((float(ramp["vx"]), float(ramp["vy"]), float(ramp["wz"])))
                row = {
                    "t": round(t_total, 4), "x": pose[0], "y": pose[1], "yaw": pose[2],
                    "vx": float(ramp["vx"]), "vy": float(ramp["vy"]), "wz": float(ramp["wz"]),
                    "goal_index": index, "goal_x": goal[0], "goal_y": goal[1], "fallen": fell,
                    "contact": not grid.is_free(pose[0], pose[1], inflated=False), "dwell": True,
                    "braking": True,
                }
                if extra is not None:
                    row.update(extra())
                rows.append(row)
                if fell:
                    fallen = True
                    notes.append(f"fell while braking after goal {index + 1}")
                    break
                if abs(ramp["vx"]) < 1e-3 and abs(ramp["wz"]) < 1e-3:
                    break
            if fallen:
                for rest in goals[index + 1:]:
                    reached.append(False)
                    distances.append(float(math.hypot(rest[0] - pose[0], rest[1] - pose[1])))
                break
        if reached[-1] and not fallen and config.stop_dwell_s > 0:
            dwell_end = min(t_total + float(config.stop_dwell_s), config.max_total_time_s)
            while t_total < dwell_end - 1e-9:
                backend.step([dict(ZERO_COMMAND)])
                pose = backend.poses()[0]
                fell = bool(backend.falls()[0])
                t_total += config.dt
                trace.append(pose)
                commands.append((0.0, 0.0, 0.0))
                row = {
                    "t": round(t_total, 4), "x": pose[0], "y": pose[1], "yaw": pose[2],
                    "vx": 0.0, "vy": 0.0, "wz": 0.0,
                    "goal_index": index, "goal_x": goal[0], "goal_y": goal[1], "fallen": fell,
                    "contact": not grid.is_free(pose[0], pose[1], inflated=False), "dwell": True,
                }
                if extra is not None:
                    row.update(extra())
                rows.append(row)
                if fell:
                    fallen = True
                    notes.append(f"fell during the stop after goal {index + 1}")
                    break
        if fallen:
            for rest in goals[index + 1:]:
                reached.append(False)
                distances.append(float(math.hypot(rest[0] - pose[0], rest[1] - pose[1])))
            break

    steps = np.asarray([(x, y) for x, y, _ in trace], dtype=float)
    path = float(np.linalg.norm(np.diff(steps, axis=0), axis=1).sum()) if len(steps) > 1 else 0.0
    net = float(np.linalg.norm(steps[-1] - steps[0])) if len(steps) > 1 else 0.0
    return TourResult(goals=list(goals), reached=reached, final_distances_m=distances, net_displacement_m=net,
                      path_length_m=path, duration_s=t_total, fallen=fallen, trace=trace, commands=commands,
                      rows=rows, leg_paths=leg_paths, hull_reports=reports, notes=notes)


def tour_npz_payload(grid: OccupancyGrid, result: TourResult, *, extra_arrays: dict[str, np.ndarray] | None = None,
                     scene_id: str = "") -> dict[str, np.ndarray]:
    """A single dict ready for ``np.savez_compressed``: poses (XYZW), joints/commands, goals, grid, depth."""
    rows = result.rows
    payload: dict[str, np.ndarray] = {
        "scene_id": np.array([scene_id or grid.scene_id]),
        "t": np.asarray([row["t"] for row in rows], dtype=np.float32),
        "pose_xyzw": np.asarray([
            [*(row.get("root_pos") or [row["x"], row["y"], 0.0]),
             *(row.get("root_quat_xyzw") or [0.0, 0.0, 0.0, 1.0])]
            for row in rows], dtype=np.float32),
        "cmd": np.asarray([[row["vx"], row["vy"], row["wz"]] for row in rows], dtype=np.float32),
        "goal_index": np.asarray([row["goal_index"] for row in rows], dtype=np.int16),
        "goal_xy": np.asarray([[row["goal_x"], row["goal_y"]] for row in rows], dtype=np.float32),
        "fallen": np.asarray([bool(row["fallen"]) for row in rows], dtype=bool),
        "contact": np.asarray([bool(row["contact"]) for row in rows], dtype=bool),
        "goals_xy": np.asarray(result.goals, dtype=np.float32).reshape(-1, 2),
        "reached": np.asarray(result.reached, dtype=bool),
        "grid": np.asarray(grid.grid, dtype=np.int8),
        "grid_origin_xy": np.asarray(grid.origin_xy, dtype=np.float64),
        "grid_resolution_m": np.array([grid.resolution_m]),
        "grid_scene_id": np.array([grid.scene_id]),
        "metrics": np.asarray([result.net_displacement_m, result.path_length_m, result.duration_s,
                               float(result.fallen), float(result.success)], dtype=np.float64),
    }
    for key, dtype in (
        ("clearance_m", np.float32), ("cap_m_s", np.float32), ("cap_clearance_cap", np.float32),
        ("cap_curvature_cap", np.float32), ("curvature", np.float32), ("limiter_active", bool),
        ("limiter_clearance_m", np.float32), ("limiter_cap_m_s", np.float32),
        ("joint_vel", np.float32), ("joint_torque", np.float32), ("base_ang_vel", np.float32),
        ("foot_force_z", np.float32), ("foot_contact", bool),
    ):
        if rows and all(key in row for row in rows):
            payload[key] = np.asarray([row[key] for row in rows], dtype=dtype)
    if any("joint_pos" in row for row in rows):
        payload["joint_pos"] = np.asarray([row.get("joint_pos", []) for row in rows], dtype=np.float32)
        payload["root_quat_xyzw"] = np.asarray([row.get("root_quat_xyzw", []) for row in rows], dtype=np.float32)
        payload["root_pos"] = np.asarray([row.get("root_pos", []) for row in rows], dtype=np.float32)
    flat = [(leg, x, y) for leg, path in enumerate(result.leg_paths) for x, y in path]
    payload["path_xy"] = np.asarray([[x, y] for _leg, x, y in flat], dtype=np.float32).reshape(-1, 2)
    payload["path_leg"] = np.asarray([leg for leg, _x, _y in flat], dtype=np.int16)
    payload["path_offsets"] = np.asarray(
        np.cumsum([0] + [len(path) for path in result.leg_paths]), dtype=np.int32)
    if extra_arrays:
        payload.update(extra_arrays)
    return payload
