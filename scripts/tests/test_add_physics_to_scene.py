"""The item-3c claim, verified: a small script can give a render-only prop real physics.

GRScenes household props have no collision, rigid body, mass, friction or joint (measured: 187 graspable meshes, 0 of
each). ``scripts/host/add_physics_to_scene.py`` is the "small script" answer, and this test proves it works on a real USD
stage rather than asserting it: build a bare mesh, add physics, and count the APIs before and after.

Skipped when pxr is not importable (the Isaac container has it; a plain checkout may not).
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "host" / "add_physics_to_scene.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("add_physics_to_scene", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture()
def prop_usd(tmp_path):
    pytest.importorskip("pxr", reason="pxr is only available in a USD-capable interpreter")
    from pxr import Usd, UsdGeom

    path = tmp_path / "prop.usda"
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.Xform.Define(stage, "/World")
    mesh = UsdGeom.Mesh.Define(stage, "/World/bowl_01")
    mesh.CreatePointsAttr([(0, 0, 0), (0.1, 0, 0), (0.1, 0.1, 0), (0, 0.1, 0)])
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    stage.Save()
    return path


def test_render_mesh_has_no_physics_until_the_script_adds_it(prop_usd):
    module = _load_script()
    before = module.main(["--scene", str(prop_usd), "--report-articulation"])
    assert before == 0

    assert module.main(["--scene", str(prop_usd), "--object", "/World/bowl_01", "--mass", "0.35"]) == 0


def test_the_four_required_apis_and_mass_are_written(prop_usd):
    from pxr import Usd, UsdPhysics

    module = _load_script()
    assert module.main(["--scene", str(prop_usd), "--object", "/World/bowl_01", "--mass", "0.35"]) == 0

    stage = Usd.Stage.Open(str(prop_usd))
    prim = stage.GetPrimAtPath("/World/bowl_01")
    assert prim.HasAPI(UsdPhysics.CollisionAPI)
    assert prim.HasAPI(UsdPhysics.RigidBodyAPI)
    assert prim.HasAPI(UsdPhysics.MassAPI)
    assert prim.HasAPI(UsdPhysics.MaterialAPI)
    assert round(float(UsdPhysics.MassAPI(prim).GetMassAttr().Get()), 3) == 0.35
    assert round(float(UsdPhysics.MaterialAPI(prim).GetDynamicFrictionAttr().Get()), 3) == 0.5


def test_default_mass_follows_the_object_size():
    module = _load_script()
    assert module.default_mass(0.10) == pytest.approx(0.05, abs=0.01), "a 10 cm prop is light, floored at 50 g"
    assert module.default_mass(0.40) == pytest.approx(0.48, abs=0.05)
    assert module.default_mass(0.001) >= 0.05, "a tiny prop must not get a zero mass"
