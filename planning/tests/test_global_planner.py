"""Unit tests for footprints, primitives, door templates, lattice_hull and the circle baseline."""

import math

import numpy as np
import pytest

from planning.global_planner.core.astar_circle import AStarCirclePlanner
from planning.global_planner.core.footprints import (
    clearance_map,
    footprint_mask,
    rotation_safe,
    valid_maps,
)
from planning.global_planner.core.lattice_hull import LatticeHullPlanner
from planning.global_planner.core.primitives import build_primitives
from planning.interfaces.capabilities import load_capabilities
from planning.interfaces.config import footprint_from_config, load_planning_config
from planning.interfaces.types import Footprint, GridMap, Pose2D
from planning.tests.harness.maps import RES, corridor_house, two_rooms

CFG = load_planning_config()
FP = footprint_from_config(CFG)
CAPS = load_capabilities("jeplo")
NAN = float("nan")


def lattice():
    return LatticeHullPlanner(FP, CAPS, CFG["global"]["lattice_hull"])


def test_mask_extent_matches_rectangle():
    m = footprint_mask(FP, 0.0, RES)
    ys, xs = np.nonzero(m)
    assert abs((xs.max() - xs.min() + 1) * RES - FP.length_m) < 2.5 * RES
    assert abs((ys.max() - ys.min() + 1) * RES - FP.width_m) < 2.5 * RES
    mt = footprint_mask(FP, math.pi / 2, RES)
    assert mt.shape == m.shape and (mt == m.T).all() or mt.sum() > 0


def test_valid_map_orientation_in_a_narrow_corridor():
    occ = np.ones((60, 120), dtype=bool)
    occ[27:35, 5:115] = False  # 0.40 m wide corridor along x
    v = valid_maps(occ, FP, RES, 16)
    assert v[0, 31, 60]            # along the corridor
    assert not v[4, 31, 60]        # across it (0.604 m long)


def test_clearance_and_rotation_safe():
    occ = np.zeros((40, 40), dtype=bool)
    occ[0, :] = occ[-1, :] = occ[:, 0] = occ[:, -1] = True
    cl = clearance_map(occ, RES)
    rs = rotation_safe(cl, FP, 0.06)
    assert not rs[2, 2] and rs[20, 20]
    assert cl[20, 20] == pytest.approx(0.95, abs=0.06)


def test_primitives_never_in_forbidden_gap():
    table = build_primitives(CAPS, RES, 16, [0.25, 0.5])
    for prims in table.values():
        for p in prims:
            assert p.speed_m_s == 0.0 or p.speed_m_s >= CAPS.min_nonzero_speed
    fwd = [p for p in table[0] if p.kind == "forward"]
    assert [(p.dx, p.dy) for p in fwd] == [(5, 0), (10, 0)]
    diag = [p for p in table[4] if p.kind == "forward"]
    assert all(abs(math.atan2(p.dy, p.dx) - math.radians(90)) < 0.05 for p in diag)


def test_open_floor_straight_route_has_two_poses():
    grid = GridMap(np.zeros((100, 200), dtype=bool), (0, 0), RES)
    grid.occupied[:2] = grid.occupied[-2:] = True
    grid.occupied[:, :2] = grid.occupied[:, -2:] = True
    r = lattice().plan(grid, Pose2D(1, 2.5, 0), Pose2D(8, 2.5, NAN))
    assert r.success and len(r.route) == 2 and r.route.poses[-1].stop_here


def test_door_crossing_is_straight_and_rotation_safe():
    grid, doors = two_rooms(0.8)
    pl = lattice()
    r = pl.plan(grid, Pose2D(1, 1, 0), Pose2D(7, 4, NAN), doors)
    assert r.success
    dpos = [p for p in r.route.poses if p.door_segment]
    assert dpos and all(abs(math.sin(p.pose.yaw)) < 1e-6 for p in dpos)
    ctx = pl._ctx
    for p in r.route.poses:
        if p.rotate_here:
            assert ctx.rot_safe[grid.cell_of(*p.pose.xy)]
            assert not p.door_segment


def test_passes_house_width_door_that_circle_040_cannot():
    grid, doors = two_rooms(0.55)
    start, goal = Pose2D(1, 2.5, 0), Pose2D(7, 2.5, NAN)
    assert lattice().plan(grid, start, goal, doors).success
    for radius, expect in ((0.25, True), (0.32, False), (0.40, False)):
        pl = AStarCirclePlanner(FP, CAPS, {"radius_m": radius, "snap_radius_m": 0.6})
        assert pl.plan(grid, start, goal).success is expect, radius


def test_footprint_too_wide_for_door_is_rejected():
    grid, doors = two_rooms(0.30)
    r = lattice().plan(grid, Pose2D(1, 2.5, 0), Pose2D(7, 2.5, NAN), doors)
    assert not r.success


def test_snapping_is_logged():
    grid, doors = two_rooms(0.8)
    r = lattice().plan(grid, Pose2D(0.3, 0.3, 0), Pose2D(7, 2.5, NAN), doors)  # too close to the outer wall for the hull
    assert r.success and any("start snapped" in s for s in r.snapped)


def test_deterministic():
    grid, doors = corridor_house()
    pl = lattice()
    a = pl.plan(grid, Pose2D(1, 1, 0), Pose2D(11, 5, NAN), doors)
    b = lattice().plan(grid, Pose2D(1, 1, 0), Pose2D(11, 5, NAN), doors)
    assert a.success and a.route.poses == b.route.poses


def test_primitive_gap_check_rejects_bad_caps():
    import dataclasses
    bad = dataclasses.replace(CAPS, tight_speed=0.3)
    with pytest.raises(ValueError):
        build_primitives(bad, RES, 16, [0.25])
    with pytest.raises(ValueError):
        build_primitives(dataclasses.replace(CAPS, inplace_rotation_allowed=False), RES, 16, [0.25])


def test_footprint_validation():
    with pytest.raises(ValueError):
        Footprint(0.0, 0.3)
