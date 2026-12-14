"""The render layer must carry collision-off opinions BEFORE the stage is populated.

Measured session 17, round 6: writing the attribute after the spawn (``scene_env.author_collision_off``) cut PhysX
cooking from 282 warnings to 79 but did not remove it, because the cook happens when the prims are created. The compile
step is where it has to land, and this is the cheapest check that it does.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

from pxr import Usd, UsdGeom, UsdPhysics

_PATH = Path(__file__).resolve().parents[1] / "stages" / "materials.py"
_spec = importlib.util.spec_from_file_location("_materials_under_test", _PATH)
_mod = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _mod
_spec.loader.exec_module(_mod)


def test_collision_off_lands_on_every_prim_of_the_visual_layer(tmp_path: Path) -> None:
    stage = Usd.Stage.CreateNew(str(tmp_path / "render_layer.usd"))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/Scene")
    stage.SetDefaultPrim(root.GetPrim())
    UsdGeom.Mesh.Define(stage, "/Scene/shelf")
    UsdGeom.Mesh.Define(stage, "/Scene/table")

    n = _mod.author_collision_off_in_layer(stage, "/Scene")
    assert n >= 2
    for path in ("/Scene/shelf", "/Scene/table"):
        api = UsdPhysics.CollisionAPI(stage.GetPrimAtPath(path))
        assert api.GetCollisionEnabledAttr().Get() is False


def test_prim_outside_the_layer_is_left_alone(tmp_path: Path) -> None:
    stage = Usd.Stage.CreateNew(str(tmp_path / "render_layer.usd"))
    UsdGeom.Xform.Define(stage, "/Scene")
    ground = UsdGeom.Mesh.Define(stage, "/World/ground")
    assert ground
    _mod.author_collision_off_in_layer(stage, "/Scene")
    assert UsdPhysics.CollisionAPI(stage.GetPrimAtPath("/World/ground")).GetCollisionEnabledAttr().Get() is not False
