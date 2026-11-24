"""collider_audit: mesh and non-mesh colliders are both counted, by category."""

from __future__ import annotations

import pytest

pxr = pytest.importorskip("pxr")

import collider_audit


def _cube(stage, path):
    from pxr import UsdGeom

    return UsdGeom.Cube.Define(stage, path)


def _mesh(stage, path):
    from pxr import UsdGeom

    return UsdGeom.Mesh.Define(stage, path)


def _build(tmp_path, *, furniture_collider: bool):
    from pxr import Usd, UsdPhysics

    stage = Usd.Stage.CreateNew(str(tmp_path / "scene.usd"))
    floor = _mesh(stage, "/World/Floor")
    UsdPhysics.CollisionAPI.Apply(floor.GetPrim())
    wall = _mesh(stage, "/World/Wall_1")
    UsdPhysics.CollisionAPI.Apply(wall.GetPrim())
    _mesh(stage, "/World/Wall_2")  # visual only: counted as a mesh without a collider
    if furniture_collider:
        sofa = _cube(stage, "/World/LivingRoom/sofa_collider")
        UsdPhysics.CollisionAPI.Apply(sofa.GetPrim())
    stage.GetRootLayer().Save()
    return tmp_path / "scene.usd"


def test_non_mesh_furniture_collider_satisfies_the_furniture_check(tmp_path):
    report = collider_audit.audit(_build(tmp_path, furniture_collider=True))
    assert report["checks"] == {"floor_colliders": True, "wall_colliders": True, "furniture_colliders": True}
    assert report["non_mesh_collision_prims"] == 1
    assert report["non_mesh_colliders_by_category"]["furniture"] == 1
    assert report["mesh_collider_share"] == pytest.approx(0.6667)
    assert report["passed"] is True


def test_visual_only_furniture_still_fails(tmp_path):
    report = collider_audit.audit(_build(tmp_path, furniture_collider=False))
    assert report["checks"]["furniture_colliders"] is False
    assert report["passed"] is False
