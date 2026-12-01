"""``planning.global_planner.core.route_stops``: a shallow, roomy corner becomes a drive-through; nothing else changes."""

import math

import numpy as np

from planning.global_planner.core.route_stops import (
    StopMergeConfig,
    merge_shallow_stops,
    turn_at,
)
from planning.interfaces.types import GridMap, Pose2D, Route, RoutePose


def _grid(occupied: np.ndarray | None = None, resolution: float = 0.05) -> GridMap:
    if occupied is None:
        occupied = np.zeros((40, 40), dtype=bool)
    return GridMap(occupied, (0.0, 0.0), resolution, "test")


def _clearance(value: float) -> np.ndarray:
    return np.full((40, 40), float(value))


def _route(points: list[tuple[float, float]], stops: set[int]) -> Route:
    poses = []
    for i, (x, y) in enumerate(points):
        nxt = points[i + 1] if i + 1 < len(points) else points[i]
        yaw = math.atan2(nxt[1] - y, nxt[0] - x) if (nxt[0], nxt[1]) != (x, y) else 0.0
        poses.append(RoutePose(Pose2D(x, y, yaw), rotate_here=i in stops, stop_here=i in stops))
    return Route(tuple(poses), {"planner": "test"})


def test_turn_at_is_zero_on_a_straight_and_signed_on_a_corner():
    straight = _route([(1.0, 1.0), (1.5, 1.0), (2.0, 1.0)], set())
    assert abs(turn_at(straight.poses, 1)) < 1e-9
    corner = _route([(1.0, 1.0), (1.5, 1.0), (1.5, 1.5)], set())
    assert turn_at(corner.poses, 1) > 0  # left turn is positive


def test_shallow_roomy_corner_is_merged_and_geometry_is_unchanged():
    route = _route([(1.0, 1.0), (1.5, 1.0), (1.6, 1.2), (2.0, 1.4)], {2})
    cfg = StopMergeConfig(max_turn_deg=25.0, footprint_radius_m=0.34, open_clearance_m=0.9)
    merged, report = merge_shallow_stops(route, clearance=_clearance(1.2), grid=_grid(), cfg=cfg)
    assert report["merged"] == 1
    assert merged.poses[2].stop_here is False
    assert [(p.pose.x, p.pose.y) for p in merged.poses] == [(p.pose.x, p.pose.y) for p in route.poses]


def test_hard_corner_keeps_its_stop():
    route = _route([(1.0, 1.0), (1.5, 1.0), (1.5, 1.5)], {1})
    merged, report = merge_shallow_stops(route, clearance=_clearance(1.2), grid=_grid(),
                                        cfg=StopMergeConfig(max_turn_deg=25.0, footprint_radius_m=0.34))
    assert report["merged"] == 0 and report["kept_reasons"]["turn too large"] == 1
    assert merged.poses[1].stop_here is True


def test_open_area_allows_a_larger_turn_than_a_corridor():
    route = _route([(1.0, 1.0), (1.5, 1.0), (1.5, 1.5)], {1})  # 90 deg: kept either way
    assert merge_shallow_stops(route, clearance=_clearance(1.5), grid=_grid(),
                               cfg=StopMergeConfig(max_turn_deg=25.0, open_turn_deg=95.0))[1]["merged"] == 1
    assert merge_shallow_stops(route, clearance=_clearance(0.5), grid=_grid(),
                               cfg=StopMergeConfig(max_turn_deg=25.0, open_turn_deg=95.0))[1]["merged"] == 0


def test_tight_clearance_keeps_the_stop_even_when_shallow():
    route = _route([(1.0, 1.0), (1.5, 1.0), (1.57, 1.08)], {1})  # a 47 deg corner
    merged, report = merge_shallow_stops(route, clearance=_clearance(0.30), grid=_grid(),
                                         cfg=StopMergeConfig(max_turn_deg=60.0, open_turn_deg=60.0,
                                                             footprint_radius_m=0.34, clearance_margin_m=0.05))
    assert merged.poses[1].stop_here is True
    assert report["kept_reasons"]["not enough room to turn while driving"] == 1


def test_door_segments_keep_their_stop_and_goals_are_never_touched():
    route = Route(
        (
            RoutePose(Pose2D(1.0, 1.0, 0.0), False, True),
            RoutePose(Pose2D(1.5, 1.0, 0.0), True, True, door_segment="door_1"),
            RoutePose(Pose2D(1.6, 1.2, 0.0), False, True),
            RoutePose(Pose2D(2.0, 1.5, 0.0), False, True),
        ),
        {},
    )
    merged, report = merge_shallow_stops(route, clearance=_clearance(2.0), grid=_grid(),
                                         cfg=StopMergeConfig(max_turn_deg=90.0, open_turn_deg=90.0))
    assert merged.poses[0].stop_here is True      # first pose untouched
    assert merged.poses[1].stop_here is True      # door segment kept
    assert merged.poses[-1].stop_here is True     # goal untouched
    assert report["kept_reasons"]["door segment"] == 1


def test_disabled_config_is_a_no_op():
    route = _route([(1.0, 1.0), (1.5, 1.0), (1.6, 1.2)], {1})
    merged, report = merge_shallow_stops(route, clearance=_clearance(2.0), grid=_grid(),
                                         cfg=StopMergeConfig(enabled=False))
    assert merged is route and report["merged"] == 0


def test_config_defaults_come_from_the_yaml_block():
    cfg = StopMergeConfig.from_config({"max_turn_deg": 30, "open_turn_deg": 70, "open_clearance_m": 1.1},
                                     footprint_radius_m=0.34)
    assert (cfg.max_turn_deg, cfg.open_turn_deg, cfg.open_clearance_m, cfg.footprint_radius_m) == (30, 70, 1.1, 0.34)
    assert StopMergeConfig.from_config(None).enabled is True
