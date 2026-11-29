"""Contract suite: every registered global backend runs the same checks. HARNESS (grid geometry), NOT SIMULATOR.

Properties a backend must satisfy are declared by its ``guarantees`` set: ``footprint`` (no real-rectangle overlap),
``doors`` (door segments straight along the normal), ``rotation_safe`` (turn in place only where the circumscribed
disc is free). Baselines declare fewer guarantees and are reported, not excused: the generic checks (goal reached,
determinism, replan, honest failure) apply to all of them.
"""

import itertools
import math

import numpy as np
import pytest

from planning.global_planner.core.footprints import clearance_map
from planning.global_planner.nav2_smac_wrapper import BackendUnavailable
from planning.interfaces.factory import build_global_planner
from planning.interfaces.registry import GLOBAL_PLANNERS
from planning.interfaces.types import GridMap, Pose2D
from planning.local_planner.core.chain import FollowerChain
from planning.tests.contract.conftest import (
    CAPS,
    CFG,
    FP,
    IMPLEMENTED,
    MAP_NAMES,
    NAN,
    contract_map,
    make,
    pairs_for,
    route_samples,
)
from planning.tests.harness.kinematic_sim import (
    HarnessConfig,
    rect_collides,
    run_episode,
)

CASES = [(m, i) for m in MAP_NAMES for i in range(3)]


def plans_for(backend):
    cache = {}

    def get(mapname, idx):
        key = (mapname, idx)
        if key not in cache:
            grid, doors = contract_map(mapname)
            prs = pairs_for(mapname, grid)
            if idx >= len(prs):
                pytest.skip("fewer pairs on this map")
            s, g = prs[idx]
            cache[key] = (grid, doors, s, g, make(backend).plan(grid, s, g, doors))
        return cache[key]
    return get


@pytest.fixture
def plan_of(backend):
    return plans_for(backend)


@pytest.mark.parametrize("mapname,idx", CASES)
def test_goal_reached(backend, plan_of, mapname, idx):
    grid, doors, s, g, r = plan_of(mapname, idx)
    assert r.success, f"{backend} failed on {mapname}#{idx}: {r.reason}"
    end = r.route.goal
    snapped_goal = any(x.startswith("goal snapped") for x in r.snapped)
    assert math.hypot(end.x - g.x, end.y - g.y) <= (0.7 if snapped_goal else 0.1), (end, g)
    assert r.route.poses[-1].stop_here


@pytest.mark.parametrize("mapname,idx", CASES)
def test_no_footprint_overlap_at_any_pose(backend, plan_of, mapname, idx):
    if "footprint" not in make(backend).guarantees:
        pytest.skip(f"{backend} makes no footprint guarantee (baseline)")
    grid, doors, s, g, r = plan_of(mapname, idx)
    assert r.success
    for x, y, yaw in route_samples(r.route):
        assert not rect_collides(grid, FP, Pose2D(x, y, yaw)), (backend, mapname, idx, x, y, yaw)
    for rp in r.route.poses:
        if rp.rotate_here:  # sweep through headings at the turn point
            for yaw in np.linspace(0, 2 * math.pi, 73):
                if "rotation_safe" in make(backend).guarantees:
                    assert not rect_collides(grid, FP, Pose2D(rp.pose.x, rp.pose.y, yaw))


@pytest.mark.parametrize("mapname,idx", CASES)
def test_door_segments_straight_along_normal(backend, plan_of, mapname, idx):
    if "doors" not in make(backend).guarantees:
        pytest.skip(f"{backend} has no door templates")
    grid, doors, s, g, r = plan_of(mapname, idx)
    by_id = {d.id: d for d in doors}
    seg = [p for p in r.route.poses if p.door_segment]
    for p in seg:
        d = by_id[p.door_segment]
        assert abs(math.sin(p.pose.yaw - d.axis_yaw)) < 1e-6, "door pose heading is not along the normal"
        assert not p.rotate_here
    for a, b in itertools.pairwise(seg):
        if a.door_segment == b.door_segment:
            d = by_id[a.door_segment]
            cross = -(b.pose.x - a.pose.x) * d.normal[1] + (b.pose.y - a.pose.y) * d.normal[0]
            assert abs(cross) < 0.06, "door segment leaves the normal line"


@pytest.mark.parametrize("mapname,idx", CASES)
def test_rotate_in_place_only_in_rotation_safe_cells(backend, plan_of, mapname, idx):
    if "rotation_safe" not in make(backend).guarantees:
        pytest.skip(f"{backend} has no rotation-safe cells")
    grid, doors, s, g, r = plan_of(mapname, idx)
    cl = clearance_map(grid.occupied, grid.resolution_m)
    need = FP.circumscribed_radius_m + float(CFG["global"]["lattice_hull"]["rotation_safe_margin_m"])
    for p in r.route.poses:
        if p.rotate_here:
            assert cl[grid.cell_of(*p.pose.xy)] >= need - 1e-9


@pytest.mark.parametrize("mapname,idx", [c for c in CASES if c[1] == 0])
def test_chain_never_commands_the_forbidden_gap(backend, plan_of, mapname, idx):
    grid, doors, s, g, r = plan_of(mapname, idx)
    assert r.success
    res = run_episode(grid, FP, CAPS, r.route, FollowerChain(CAPS, CFG["local"]), HarnessConfig(seed=0))
    assert res.gap_ticks == 0


@pytest.mark.parametrize("mapname,idx", [c for c in CASES if c[1] == 0])
def test_deterministic(backend, plan_of, mapname, idx):
    grid, doors, s, g, r = plan_of(mapname, idx)
    again = make(backend).plan(grid, s, g, doors)
    assert again.success == r.success and again.route.poses == r.route.poses
    assert again.snapped == r.snapped


def test_replan_from_mid_route(backend, plan_of):
    grid, doors, s, g, r = plan_of("corridor_house", 0)
    assert r.success
    mid = r.route.poses[len(r.route) // 2].pose
    r2 = make(backend).plan(grid, mid, g, doors)
    assert r2.success and r2.route.goal.xy == pytest.approx(r.route.goal.xy, abs=0.1)


def test_replan_after_map_change_routes_around_new_obstacle(backend):
    grid, doors = contract_map("open_room")
    s, g = Pose2D(1, 3, 0.0), Pose2D(7, 3, NAN)
    pl = make(backend)
    first = pl.plan(grid, s, g, doors)
    assert first.success
    occ = grid.occupied.copy()
    occ[int(2.0 / 0.05):int(4.0 / 0.05), int(3.6 / 0.05):int(4.0 / 0.05)] = True  # new 0.4 m wall across the route
    new = GridMap(occ, grid.origin_xy, grid.resolution_m, grid.label)
    second = pl.plan(new, s, g, doors)
    assert second.success
    if "footprint" in pl.guarantees:
        for x, y, yaw in route_samples(second.route):
            assert not rect_collides(new, FP, Pose2D(x, y, yaw))


def test_unreachable_goal_fails_cleanly(backend):
    grid, doors = contract_map("two_rooms")
    occ = grid.occupied.copy()
    occ[:, int(3.8 / 0.05):int(4.2 / 0.05)] = True  # seal the door
    sealed = GridMap(occ, grid.origin_xy, grid.resolution_m, grid.label)
    r = make(backend).plan(sealed, Pose2D(1, 2.5, 0.0), Pose2D(7, 2.5, NAN), doors)
    assert not r.success and r.route is None and r.reason


def test_infeasible_start_is_snapped_with_a_logged_reason_or_rejected(backend):
    grid, doors = contract_map("open_room")
    r = make(backend).plan(grid, Pose2D(3.0, 2.0, 0.0), Pose2D(7, 5, NAN), doors)  # inside a pillar
    assert (r.success and any("snapped" in x for x in r.snapped)) or (not r.success and r.reason)


def test_swapping_backend_is_a_config_line():
    for name in IMPLEMENTED:
        pl = build_global_planner({**CFG, "global_planner": name}, CAPS)
        assert pl.name == name


def test_nav2_stub_is_registered_and_documented():
    assert "nav2_smac" in GLOBAL_PLANNERS.available()
    with pytest.raises(BackendUnavailable):
        make_stub = GLOBAL_PLANNERS.create("nav2_smac", FP, CAPS, {})


def test_at_least_two_backends_are_contract_tested():
    assert len([b for b in IMPLEMENTED if b != "astar_circle"]) >= 2
