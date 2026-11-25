"""Door opening: the override layer must remove every door panel (visual AND collider) and keep the walls."""

from __future__ import annotations

from pathlib import Path

import open_doors


def make_home(path: Path) -> Path:
    from pxr import Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    scene = UsdGeom.Xform.Define(stage, "/Scene")
    stage.SetDefaultPrim(scene.GetPrim())
    UsdGeom.Cube.Define(stage, "/Scene/living/wall")
    door = UsdGeom.Cube.Define(stage, "/Scene/living/door_1")
    UsdPhysics.CollisionAPI.Apply(door.GetPrim())
    UsdGeom.Xform.Define(stage, "/Scene/living/doorframe")
    UsdGeom.Cube.Define(stage, "/Scene/living/door_handle")
    group = UsdGeom.Scope.Define(stage, "/Scene/living/entry_door")
    UsdGeom.Cube.Define(stage, "/Scene/living/entry_door/model_abc_0")
    UsdGeom.Cube.Define(stage, "/Scene/living/sofa")
    _ = group
    stage.Save()
    return path


def test_dry_run_finds_doors_but_does_not_write(tmp_path):
    scene = make_home(tmp_path / "home.usd")
    assert open_doors.main(["--usd", str(scene), "--dry-run"]) == 0
    assert not (tmp_path / "doors_open.usda").exists()


def test_apply_deactivates_the_doors_and_keeps_the_walls(tmp_path):
    from pxr import Usd

    scene = make_home(tmp_path / "home.usd")
    assert open_doors.main(["--usd", str(scene), "--apply", "--out-dir", str(tmp_path)]) == 0
    wrapper = tmp_path / "scene_doors_open.usd"
    assert wrapper.is_file()
    stage = Usd.Stage.Open(str(wrapper))
    assert stage is not None
    door = stage.GetPrimAtPath("/Scene/living/door_1")
    assert not door or not door.IsActive()
    frame = stage.GetPrimAtPath("/Scene/living/doorframe")
    assert not frame or not frame.IsActive()
    # hinge/handle trim is not a passage: it stays
    handle = stage.GetPrimAtPath("/Scene/living/door_handle")
    assert handle and handle.IsActive()
    # the leaf under the door group carries no "door" in its name; the group override must still remove it
    leaf = stage.GetPrimAtPath("/Scene/living/entry_door/model_abc_0")
    assert not leaf or not leaf.IsActive()
    assert stage.GetPrimAtPath("/Scene/living/wall").IsActive()
    assert stage.GetPrimAtPath("/Scene/living/sofa").IsActive()
    assert stage.GetDefaultPrim().GetName() == "Scene"


def test_no_doors_is_reported_as_a_failure(tmp_path):
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.CreateNew(str(tmp_path / "empty.usd"))
    scene = UsdGeom.Xform.Define(stage, "/Scene")
    stage.SetDefaultPrim(scene.GetPrim())
    UsdGeom.Cube.Define(stage, "/Scene/wall")
    stage.Save()
    assert open_doors.main(["--usd", str(tmp_path / "empty.usd"), "--dry-run"]) == 1
