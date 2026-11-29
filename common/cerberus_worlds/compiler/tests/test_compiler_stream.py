"""Streaming primitives: per-prim geometry, decimation, and the heuristic tags the band stage writes."""

from __future__ import annotations

import numpy as np
import pytest

from common.cerberus_worlds.compiler import stream


def _square(z: float = 0.0, size: float = 2.0):
    points = np.array([[0.0, 0.0, z], [size, 0.0, z], [size, size, z], [0.0, size, z]])
    tris = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    return points, tris


def test_triangle_areas_and_compaction():
    points, tris = _square(size=2.0)
    np.testing.assert_allclose(stream.triangle_areas(points, tris), [2.0, 2.0])
    kept = np.array([[0, 1, 2]], dtype=np.int32)
    compact_points, compact_tris = stream.compact(points, kept)
    assert len(compact_points) == 3
    assert compact_tris.tolist() == [[0, 1, 2]]


def test_decimation_keeps_the_largest_triangles_and_is_deterministic():
    # two big triangles and eight tiny slivers
    big = np.array([[0, 0, 0], [4, 0, 0], [0, 4, 0], [10, 10, 0], [14, 10, 0], [10, 14, 0]], dtype=float)
    big_tris = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int32)
    sliver_points = []
    sliver_tris = []
    for index in range(8):
        base = len(big) + index * 3
        sliver_points.extend([[20 + index, 0, 0], [20 + index + 0.002, 0, 0], [20 + index, 0.002, 0]])
        sliver_tris.append([base, base + 1, base + 2])
    points = np.vstack([big, np.array(sliver_points)])
    tris = np.vstack([big_tris, np.array(sliver_tris, dtype=np.int32)])

    first = stream.decimate_by_area(points, tris, 2)
    second = stream.decimate_by_area(points, tris, 2)
    assert first.faces_in == 10 and first.faces_out == 2
    assert first.threshold_applied
    np.testing.assert_allclose(first.points[first.tris], second.points[second.tris])
    # the 8 m^2 and the 8 m^2 triangle survive, not a sliver
    assert stream.triangle_areas(first.points, first.tris).min() > 1.0


def test_decimation_below_budget_changes_nothing():
    points, tris = _square()
    result = stream.decimate_by_area(points, tris, 10)
    assert result.faces_out == 2 and not result.threshold_applied
    assert result.min_area_kept_m2 == 0.0


def test_decimation_with_a_min_area_floor():
    points, tris = _square()
    result = stream.decimate_by_area(points, tris, 10, min_area_m2=5.0)
    assert result.faces_out == 0
    assert result.threshold_applied


def test_name_tags_prefer_the_strongest_keyword_and_ignore_case():
    assert stream.name_tag("/World/Room/door_frame_0") == "door"
    assert stream.name_tag("/World/WALL_south") == "wall"
    assert stream.name_tag("/World/Kitchen/shelf_unit") == "storage"
    assert stream.name_tag("/World/thing_0123") is None


def test_geometry_tag_classifies_by_shape():
    floor_points, floor_tris = _square(z=0.0, size=4.0)
    assert stream.geometry_tag(floor_points, floor_tris, floor_z=0.0, band=(0.0, 0.8)) == "floor"

    wall_points = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 2.5], [4.0, 0.0, 2.5], [4.0, 0.0, 0.0]])
    wall_tris = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    assert stream.geometry_tag(wall_points, wall_tris, floor_z=0.0, band=(0.0, 0.8)) == "wall"

    high_points = np.array([[0.0, 0.0, 1.6], [1.0, 0.0, 1.6], [1.0, 1.0, 1.6], [0.0, 1.0, 1.6]])
    high_tris = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    assert stream.geometry_tag(high_points, high_tris, floor_z=0.0, band=(0.0, 0.8)) == "high_up"

    clutter_points, clutter_tris = _square(z=0.4, size=0.15)
    assert stream.geometry_tag(clutter_points, clutter_tris, floor_z=0.0, band=(0.0, 0.8)) in ("clutter", "furniture")


def test_stream_stats_counts_tags_and_faces():
    stats = stream.StreamStats()
    stats.add_tag("wall", 12)
    stats.add_tag("wall", 6)
    stats.add_tag("floor")
    data = stats.to_dict()
    assert data["prim_tags"]["wall"] == 2
    assert data["prim_tags"]["wall_faces"] == 18
    assert data["prim_tags"]["floor"] == 1


def test_triangle_z_range_per_triangle():
    points = np.array([[0, 0, 0], [1, 0, 1], [0, 1, 2]], dtype=float)
    tris = np.array([[0, 1, 2]], dtype=np.int32)
    zmin, zmax = stream.triangle_z_range(points[tris][:, :, 2])
    assert (float(zmin[0]), float(zmax[0])) == (0.0, 2.0)


def test_iter_mesh_prims_requires_a_valid_root(tmp_path):
    from pxr import Usd

    stage = Usd.Stage.CreateNew(str(tmp_path / "s.usd"))
    with pytest.raises(RuntimeError, match="not found"):
        list(stream.iter_mesh_prims(stage, "/Nope"))
