"""The floor-proxy plane mode, pinned: the height scanner needs a reference height, not the scene's floor triangles.

Session 17 D measured the cost of the triangle version on the household scene: 895,645 vertices / 2,950,056 faces, and
PhysX needed more than seven minutes to cook that collider before a job could take its first step. The plane is two
triangles at the floor height; training itself used a stock flat scanner, so the plane is also the more faithful proxy.

Skipped when pxr is unavailable.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

pytest.importorskip("pxr", reason="pxr is only available in a USD-capable interpreter")


def _scene_with_floor(tmp: Path) -> str:
    from pxr import Usd, UsdGeom

    path = tmp / "scene.usda"
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    floor = UsdGeom.Mesh.Define(stage, "/World/floor")
    floor.CreatePointsAttr([(0, 0, 0), (4, 0, 0), (4, 4, 0), (0, 4, 0), (0, 0, 0), (0, 0, 2), (4, 0, 2)])
    floor.CreateFaceVertexCountsAttr([4, 3])
    floor.CreateFaceVertexIndicesAttr([0, 1, 2, 3, 4, 5, 6])
    stage.Save()
    return stage.GetRootLayer().realPath


def test_plane_mode_writes_two_triangles_at_the_floor_height():
    from pxr import Usd, UsdGeom

    from common.cerberus_worlds.scene_geometry import (
        HEIGHT_FLOOR_MESH_PRIM,
        build_floor_proxy,
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        src = _scene_with_floor(tmp)
        out = tmp / "height_floor.usd"
        meta = build_floor_proxy(src, out, floor_z=0.0, plane=True)

        assert meta["triangles_out"] == 2
        assert meta["plane"] is True
        stage = Usd.Stage.Open(str(out))
        mesh = UsdGeom.Mesh(stage.GetPrimAtPath(HEIGHT_FLOOR_MESH_PRIM))
        points = mesh.GetPointsAttr().Get()
        assert len(points) == 4
        assert list(mesh.GetFaceVertexCountsAttr().Get()) == [3, 3]
        assert {round(float(p[2]), 6) for p in points} == {0.0}, "every vertex sits on the floor plane"
        xs = [float(p[0]) for p in points]
        ys = [float(p[1]) for p in points]
        assert min(xs) <= 0.0 and max(xs) >= 4.0, "the quad covers the floor footprint"
        assert min(ys) <= 0.0 and max(ys) >= 4.0


def test_triangle_mode_is_still_the_default():
    """The tour path is proven with the extracted mesh, so that stays the default; the plane is opt-in."""
    import inspect

    from common.cerberus_worlds.scene_geometry import build_floor_proxy

    default = inspect.signature(build_floor_proxy).parameters["plane"].default
    assert default is False
