import numpy as np
import screen_scenes as sc

from planning.occupancy import BLOCKED, FREE, OccupancyConfig, OccupancyGrid


def _grid(arr, res=0.1):
    return OccupancyGrid(grid=np.asarray(arr, dtype=np.int8), origin_xy=(0.0, 0.0), resolution_m=res, floor_z=0.0,
                         config=OccupancyConfig())


def _room_with_wall(ny=40, nx=60):
    """A rectangle split by one wall with a 1.0 m doorway gap."""
    a = np.full((ny, nx), FREE, dtype=np.int8)
    a[0, :] = BLOCKED
    a[-1, :] = BLOCKED
    a[:, 0] = BLOCKED
    a[:, -1] = BLOCKED
    a[:, 30] = BLOCKED
    a[18:28, 30] = FREE  # doorway
    return a


def test_connected_areas_counts_separate_regions():
    a = np.full((20, 20), BLOCKED, dtype=np.int8)
    a[1:6, 1:6] = FREE      # 25 cells
    a[10:18, 10:18] = FREE  # 64 cells
    areas = sc.connected_areas(a == FREE, 0.5)
    assert areas == [64 * 0.25, 25 * 0.25]


def test_run_lengths_is_the_longest_free_row():
    a = np.full((3, 10), BLOCKED, dtype=np.int8)
    a[1, 2:7] = FREE
    assert sc.run_lengths(a == FREE, 0.5) == 2.5


def test_sightline_finds_the_long_axis():
    a = np.full((40, 120), BLOCKED, dtype=np.int8)
    a[10:30, 2:118] = FREE
    length, deg = sc.sightline(a == FREE, 0.1, directions=8)
    assert length > 11.0          # the free box is 11.6 m along x, 2.0 m along y
    assert deg in (0, 90, 45, 135) and deg in (0,)


def test_metrics_report_aisles_areas_and_pass_flags():
    m = sc.metrics(_grid(_room_with_wall()), 0.1)
    assert m["free_fraction"] > 0.5
    assert m["aisle_p50_m"] > 0.0
    assert m["open_span_m"] > 2.0
    assert m["largest_area_m2"] > 20.0
    v = sc.verdict(m, min_aisle_m=1.0, min_areas=1, min_sightline_m=4.0)
    assert v["checks"]["sightline_ok"] is True
    assert v["checks"]["aisle_ok"] is True
    assert v["passes"] is True


def test_verdict_flags_a_narrow_sightline():
    m = sc.metrics(_grid(_room_with_wall()), 0.1)
    v = sc.verdict(m, min_aisle_m=1.0, min_areas=1, min_sightline_m=99.0)
    assert v["checks"]["sightline_ok"] is False
    assert v["passes"] is False


def test_verdict_requires_the_minimum_number_of_areas():
    m = sc.metrics(_grid(np.pad(np.full((4, 4), FREE), 1, constant_values=BLOCKED)), 0.05)
    v = sc.verdict(m, min_aisle_m=0.0, min_areas=3, min_sightline_m=0.0)
    assert v["checks"]["areas_ok"] is False


def test_pick_spawns_prefers_clearance_and_honours_separation():
    a = np.full((40, 40), BLOCKED, dtype=np.int8)
    a[2:18, 2:18] = FREE     # big open room
    a[24:36, 24:34] = FREE   # smaller room
    spawns = sc.pick_spawns(_grid(a), 0.1, count=2, separation_m=2.0)
    assert len(spawns) == 2
    assert spawns[0]["clearance_m"] >= spawns[1]["clearance_m"]
    assert spawns[0]["clearance_m"] > 0.5
    import math

    assert math.hypot(spawns[0]["x"] - spawns[1]["x"], spawns[0]["y"] - spawns[1]["y"]) >= 2.0


def test_pick_spawns_returns_nothing_for_a_fully_blocked_grid():
    assert sc.pick_spawns(_grid(np.full((5, 5), BLOCKED)), 0.1) == []


def _two_halls():
    """Two 3.6 m halls joined only by a 0.4 m wide, 0.4 m long door (4 x 4 cells at 0.1 m)."""
    a = np.full((60, 80), BLOCKED, dtype=np.int8)
    a[2:58, 2:38] = FREE
    a[2:58, 42:78] = FREE
    a[28:32, 38:42] = FREE      # a real doorway: pinched in y, so a disc > 0.4 m does not fit through it
    return a


def test_zones_split_at_a_narrow_neck():
    import planning.zones as zones

    # the 0.4 m corridor is narrower than the 1.0 m neck threshold, so the halls are separate zones
    recs = zones.zones_from_grid(_grid(_two_halls()), 0.1, neck_m=1.0, min_area_m2=1.0)
    assert len(recs) == 2
    assert all(r["area_m2"] > 10.0 for r in recs)


def test_zones_keep_a_wide_opening_together():
    from planning import zones

    a = np.full((60, 80), BLOCKED, dtype=np.int8)
    a[2:58, 2:38] = FREE
    a[2:58, 42:78] = FREE
    a[2:58, 38:42] = FREE       # a 0.4 m gap the full height: still one connected hall through it
    recs = zones.zones_from_grid(_grid(a), 0.1, neck_m=0.2, min_area_m2=1.0)
    assert len(recs) == 1


def test_zone_records_are_json_serialisable_and_offset_by_origin():
    import json

    from planning import zones

    a = np.full((20, 20), BLOCKED, dtype=np.int8)
    a[2:18, 2:18] = FREE
    from planning.occupancy import OccupancyConfig, OccupancyGrid

    g = OccupancyGrid(grid=a, origin_xy=(3.0, -2.0), resolution_m=0.1, floor_z=0.0, config=OccupancyConfig())
    recs = zones.zones_from_grid(g, 0.1, neck_m=0.5, min_area_m2=0.1)
    json.dumps(recs)  # no numpy scalars may survive
    assert recs[0]["bbox"][0] == 3.2 and recs[0]["bbox"][1] == -1.8
    assert len(recs[0]["polygon"]) == 4
