"""Drive a tour on a physics backend with the Session 16 planning stack (global planner + local follower + shaper).

Plain Python, no Isaac: ``backend`` is anything with ``step([cmd_dict])``, ``poses()`` and ``falls()`` (the same
``TourBackend`` the older ``planning.tour.run_tour`` drives), so the loop is testable against the kinematic harness
robot. The result is a ``planning.tour.TourResult`` so the existing npz writer and gates keep working.

Every command sent to the backend comes out of the local planner's capability shaper; this module adds no speed
logic of its own. Stops are hard zeros (JEPLO was never trained on speeds in (0, 0.5) m/s).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from planning.global_planner.core.footprints import clearance_map
from planning.global_planner.core.route_stops import (
    StopMergeConfig,
    merge_shallow_stops,
)
from planning.interfaces.capabilities import Capabilities
from planning.interfaces.factory import build_global_planner, build_local_planner
from planning.interfaces.protocols import LocalStatus
from planning.interfaces.types import Door, GridMap, Pose2D, Route
from planning.tour import TourBackend, TourResult

ZERO = {"vx": 0.0, "vy": 0.0, "wz": 0.0}
#: retry radii for the start pose (m): the physics robot can stop closer to a wall than one lattice step
START_RETRY_RADII_M = (0.3, 0.6, 1.0, 1.5)


def plan_from_pose(planner, grid: GridMap, clearance: np.ndarray, pose: Sequence[float],
                   goal: tuple[float, float], doors: Sequence[Door], notes: list[str], index: int,
                   stop_merge: StopMergeConfig | None = None):
    """Plan from the real pose; if the lattice has no valid first step there, retry from the nearest roomy cell.

    Measured (session 16, the real house): after a doorway the robot stands 0.05 m from the jamb, where every
    lattice step collides and the search dies after one expansion ("search exhausted"). The planner is right - that
    cell has no move - so the leg is planned from the nearest cell with room to move, facing the goal, and the note
    says so. The follower then drives the robot from where it actually is.

    ``stop_merge`` turns a hard stop at a shallow, roomy corner into a drive-through (see
    ``planning.global_planner.core.route_stops``); the route geometry is unchanged either way.
    """
    goal_pose = Pose2D(goal[0], goal[1], float("nan"))
    res = planner.plan(grid, Pose2D(float(pose[0]), float(pose[1]), float(pose[2])), goal_pose, doors)
    if res.success:
        return _with_merged_stops(res, grid, clearance, stop_merge, notes, index)
    for radius_m in START_RETRY_RADII_M:
        best = None
        r_cells = math.ceil(radius_m / grid.resolution_m)
        iy0, ix0 = grid.cell_of(float(pose[0]), float(pose[1]))
        for dy in range(-r_cells, r_cells + 1):
            for dx in range(-r_cells, r_cells + 1):
                iy, ix = iy0 + dy, ix0 + dx
                if not grid.inside(iy, ix) or grid.occupied[iy, ix]:
                    continue
                cx, cy = grid.centre_of(iy, ix)
                if math.hypot(cx - pose[0], cy - pose[1]) > radius_m:
                    continue
                room = float(clearance[iy, ix])
                if best is None or room > best[2]:
                    best = (cx, cy, room)
        if best is None:
            continue
        yaw = math.atan2(goal[1] - best[1], goal[0] - best[0])
        retry = planner.plan(grid, Pose2D(best[0], best[1], yaw), goal_pose, doors)
        if retry.success:
            notes.append(f"goal {index + 1}: the robot stands at ({pose[0]:.2f},{pose[1]:.2f}) where the planner has "
                         f"no valid first step ({res.reason}); planned from ({best[0]:.2f},{best[1]:.2f}) "
                         f"{radius_m:.1f} m away, facing the goal")
            return _with_merged_stops(retry, grid, clearance, stop_merge, notes, index)
    return res


def _with_merged_stops(res, grid: GridMap, clearance: np.ndarray, stop_merge: StopMergeConfig | None,
                       notes: list[str], index: int):
    """Apply the shallow-corner stop merge to a successful plan and put the count in the notes."""
    if stop_merge is None or not stop_merge.enabled:
        return res
    route, report = merge_shallow_stops(res.route, clearance=clearance, grid=grid, cfg=stop_merge)
    if report["merged"]:
        notes.append(f"goal {index + 1}: {report['merged']} shallow corner stop(s) turned into drive-throughs "
                     f"(<= {report['max_turn_deg']:.0f} deg, room to turn while driving); kept "
                     f"{sorted(report['kept_reasons'].items()) or 'none'}")
    res.route = route
    return res


@dataclass
class PlannedTourConfig:
    goal_tolerance_m: float = 0.30
    max_leg_time_s: float = 90.0
    max_total_time_s: float = 400.0
    stop_dwell_s: float = 0.8
    max_replans_per_leg: int = 4
    dt: float = 0.02


def _route_xy(route: Route) -> list[tuple[float, float]]:
    return [(p.pose.x, p.pose.y) for p in route.poses]


def _route_log(route: Route) -> list[dict[str, Any]]:
    return [{"x": p.pose.x, "y": p.pose.y, "yaw": p.pose.yaw, "rotate_here": p.rotate_here,
             "stop_here": p.stop_here, "door_segment": p.door_segment} for p in route.poses]


def run_planned_tour(
    backend: TourBackend,
    grid: GridMap,
    doors: Sequence[Door],
    goals: Sequence[tuple[float, float]],
    cfg: dict[str, Any],
    caps: Capabilities,
    *,
    planner_name: str | None = None,
    config: PlannedTourConfig | None = None,
    extra: Callable[[], dict[str, Any]] | None = None,
) -> tuple[TourResult, dict[str, Any]]:
    """Plan each goal from the robot's real pose, follow it, stop with a hard zero, go on. Returns (result, plan log)."""
    config = config or PlannedTourConfig()
    planner = build_global_planner(cfg, caps, planner_name)
    clearance = clearance_map(grid.occupied, grid.resolution_m)
    footprint_cfg = cfg.get("footprint") or {}
    stop_merge = StopMergeConfig.from_config(
        (cfg.get("local") or {}).get("stop_merge"),
        footprint_radius_m=0.5 * math.hypot(float(footprint_cfg.get("length_m", 0.0)),
                                            float(footprint_cfg.get("width_m", 0.0))))
    plan_log: dict[str, Any] = {"routes": [], "legs": [], "events": [], "planner": planner.name,
                                "capabilities": caps.name, "map_source": grid.label}
    notes: list[str] = []
    trace = [backend.poses()[0]]
    commands: list[tuple[float, float, float]] = []
    rows: list[dict[str, Any]] = []
    reached: list[bool] = []
    distances: list[float] = []
    leg_paths: list[list[tuple[float, float]]] = []
    fallen = False
    t_total = 0.0

    def record(pose, cmd, index, goal, fell, **flags) -> None:
        trace.append(pose)
        commands.append((cmd["vx"], cmd["vy"], cmd["wz"]))
        row = {"t": round(t_total, 4), "x": pose[0], "y": pose[1], "yaw": pose[2], "vx": cmd["vx"], "vy": cmd["vy"],
               "wz": cmd["wz"], "goal_index": index, "goal_x": goal[0], "goal_y": goal[1], "fallen": fell,
               "contact": grid.is_occupied_xy(pose[0], pose[1]), **flags}
        if extra is not None:
            row.update(extra())
        rows.append(row)

    def hold_zero(seconds: float, index: int, goal, **flags) -> bool:
        nonlocal t_total, fallen
        for _ in range(round(seconds / config.dt)):
            backend.step([dict(ZERO)])
            pose = backend.poses()[0]
            fell = bool(backend.falls()[0])
            t_total += config.dt
            record(pose, ZERO, index, goal, fell, dwell=True, **flags)
            if fell:
                fallen = True
                return False
        return True

    pose = trace[0]
    for index, goal in enumerate(goals):
        res = plan_from_pose(planner, grid, clearance, pose, (goal[0], goal[1]), doors, notes, index,
                             stop_merge=stop_merge)
        plan_log["events"] += [f"plan: {n}" for n in res.snapped]
        if not res.success:
            notes.append(f"goal {index + 1} unreachable: {res.reason}")
            leg_paths.append([])
            reached.append(False)
            distances.append(math.hypot(goal[0] - pose[0], goal[1] - pose[1]))
            continue
        route = res.route
        plan_log["routes"].append(_route_log(route))
        print(f"[s16-tour] t={t_total:5.1f}s goal {index + 1}/{len(goals)} at ({goal[0]:.2f},{goal[1]:.2f}): "
              f"route {len(route)} poses, {sum(1 for p in route.poses if p.door_segment)} door poses", flush=True)
        leg_paths.append(_route_xy(route))
        local = build_local_planner(cfg, caps)
        local.reset(route)
        replans, leg_t, status, done = 0, 0.0, None, False
        stops = 0
        while leg_t < config.max_leg_time_s and t_total < config.max_total_time_s:
            iy, ix = grid.cell_of(pose[0], pose[1])
            clr = float(clearance[iy, ix]) if grid.inside(iy, ix) else 0.0
            out = local.step(Pose2D(*pose), t_total, clr)
            if out.status != status and out.status in (LocalStatus.STOP, LocalStatus.RECOVER):
                stops += 1
            status = out.status
            if out.status in (LocalStatus.DONE, LocalStatus.FAILED):
                done = out.status == LocalStatus.DONE
                break
            if out.replan_requested and replans < config.max_replans_per_leg:
                replans += 1
                again = planner.plan(grid, Pose2D(*pose), Pose2D(goal[0], goal[1], float("nan")), doors)
                if again.success:
                    local.reset(again.route)
                    plan_log["routes"].append(_route_log(again.route))
                    notes.append(f"goal {index + 1}: replan #{replans} at ({pose[0]:.2f},{pose[1]:.2f})")
            if int(t_total * 50) % 250 == 0:
                print(f"[s16-tour] t={t_total:5.1f}s goal {index + 1} pose=({pose[0]:.2f},{pose[1]:.2f}) "
                      f"d={math.hypot(goal[0] - pose[0], goal[1] - pose[1]):.2f} m status={out.status.value} "
                      f"cmd=({out.cmd.vx:.2f},{out.cmd.wz:.2f})", flush=True)
            cmd = {"vx": float(out.cmd.vx), "vy": float(out.cmd.vy), "wz": float(out.cmd.wz)}
            backend.step([cmd])
            pose = backend.poses()[0]
            fell = bool(backend.falls()[0])
            leg_t += config.dt
            t_total += config.dt
            record(pose, cmd, index, goal, fell, status=out.status.value, note=out.note)
            if fell:
                fallen = True
                notes.append(f"fell during goal {index + 1}; legs after it were not run")
                break
        final = math.hypot(goal[0] - pose[0], goal[1] - pose[1])
        distances.append(final)
        ok = (final <= config.goal_tolerance_m) and not fallen
        reached.append(ok)
        print(f"[s16-tour] goal {index + 1}: {'reached' if ok else 'MISSED'} at {final:.2f} m, "
              f"{leg_t:.1f} s this leg, follower_done={done}", flush=True)
        plan_log["legs"].append({"goal": list(goal), "reached": ok, "follower_done": done, "time_s": leg_t,
                                 "stops": stops, "replans": replans, "final_distance_m": final})
        if fallen:
            for rest in goals[index + 1:]:
                reached.append(False)
                distances.append(math.hypot(rest[0] - pose[0], rest[1] - pose[1]))
            break
        if ok and not hold_zero(config.stop_dwell_s, index, goal):
            notes.append(f"fell during the stop after goal {index + 1}")
            for rest in goals[index + 1:]:
                reached.append(False)
                distances.append(math.hypot(rest[0] - pose[0], rest[1] - pose[1]))
            break

    xy = np.asarray([(x, y) for x, y, _ in trace], dtype=float)
    path = float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()) if len(xy) > 1 else 0.0
    net = float(np.linalg.norm(xy[-1] - xy[0])) if len(xy) > 1 else 0.0
    result = TourResult(goals=list(goals), reached=reached, final_distances_m=distances, net_displacement_m=net,
                        path_length_m=path, duration_s=t_total, fallen=fallen, trace=trace, commands=commands,
                        rows=rows, leg_paths=leg_paths, notes=notes)
    return result, plan_log
