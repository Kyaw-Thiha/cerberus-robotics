"""The loco env's spawn roles: raw scene = terrain (session-16 behaviour), compiled package = boxes + visual layer.

Runs on the laptop with no simulator: ``loco_scene_paths`` is pure, and the only Isaac Lab call in
``apply_loco_scene`` is the spawn config itself, which these tests never build.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

# Load scene_env by path: importing it as a package pulls isaaclab_tasks, which only exists on the simulator.
_PATH = Path(__file__).resolve().parents[1] / "scene_env.py"
_spec = importlib.util.spec_from_file_location("_scene_env_under_test", _PATH)
_mod = importlib.util.module_from_spec(_spec)
# dataclass() resolves its module through sys.modules; registering first is required for a path-loaded module.
import sys as _sys

_sys.modules[_spec.name] = _mod
_spec.loader.exec_module(_mod)

LocoScenePaths = _mod.LocoScenePaths
loco_scene_paths = _mod.loco_scene_paths


def _touch(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("# placeholder\n", encoding="utf-8")
    return path


def _raw_scene(tmp_path: Path) -> Path:
    scene = tmp_path / "scenes" / "MV1_usd"
    _touch(scene / "start_result_navigation.usd")
    _touch(scene / "scan_proxy.usd")
    _touch(scene / "height_floor.usd")
    return scene


def test_raw_scene_is_its_own_terrain_and_keeps_session16_behaviour(tmp_path: Path) -> None:
    scene = _raw_scene(tmp_path)
    paths = loco_scene_paths({"scene_id": "grscenes:MV1_usd", "usd_path": str(scene / "start_result_navigation.usd")})

    assert isinstance(paths, LocoScenePaths)
    assert paths.terrain_usd == scene / "start_result_navigation.usd"
    # no visual layer for a raw scene: the terrain IS the render geometry, exactly as in session 16
    assert paths.render_layer is None
    assert paths.scan_proxy == scene / "scan_proxy.usd"
    assert paths.floor_proxy == scene / "height_floor.usd"


def test_compiled_package_moves_physics_to_the_box_proxy(tmp_path: Path) -> None:
    scene = _raw_scene(tmp_path)
    pkg = tmp_path / "compiled" / "grscenes" / "MV1_usd" / "abc123"
    for name in ("render_layer.usd", "collision_proxy.usd", "lidar_proxy.usd", "floor_proxy.usd"):
        _touch(pkg / name)
    compiled = SimpleNamespace(
        collision_proxy=pkg / "collision_proxy.usd",
        render_layer=pkg / "render_layer.usd",
        lidar_proxy=pkg / "lidar_proxy.usd",
        floor_proxy=pkg / "floor_proxy.usd",
    )

    paths = loco_scene_paths({"scene_id": "grscenes:MV1_usd", "usd_path": str(scene / "start_result_navigation.usd")},
                             compiled=compiled)

    # the thing PhysX cooks is the box proxy, NOT the render geometry (the 8-minute cook of session 17)
    assert paths.terrain_usd == pkg / "collision_proxy.usd"
    assert paths.render_layer == pkg / "render_layer.usd"
    assert paths.scan_proxy == pkg / "lidar_proxy.usd"
    assert paths.floor_proxy == pkg / "floor_proxy.usd"


def test_scene_dict_from_the_backend_selects_the_package_without_a_kwarg(tmp_path: Path) -> None:
    scene = _raw_scene(tmp_path)
    pkg = tmp_path / "compiled" / "grscenes" / "MV1_usd" / "abc123"
    for name in ("render_layer.usd", "collision_proxy.usd", "lidar_proxy.usd", "floor_proxy.usd"):
        _touch(pkg / name)

    # what plain_usd_backend.load_scene returns for a scene that has a package
    scene_dict = {
        "scene_id": "grscenes:MV1_usd",
        "usd_path": str(scene / "start_result_navigation.usd"),
        "collision_proxy": str(pkg / "collision_proxy.usd"),
        "render_layer": str(pkg / "render_layer.usd"),
        "scan_proxy": str(pkg / "lidar_proxy.usd"),
        "floor_proxy": str(pkg / "floor_proxy.usd"),
    }
    paths = loco_scene_paths(scene_dict)

    assert paths.terrain_usd == pkg / "collision_proxy.usd"
    assert paths.render_layer == pkg / "render_layer.usd"


def test_a_package_missing_its_collider_is_refused_not_silently_raw(tmp_path: Path) -> None:
    scene = _raw_scene(tmp_path)
    compiled = SimpleNamespace(
        collision_proxy=tmp_path / "gone" / "collision_proxy.usd",
        render_layer=None,
        lidar_proxy=scene / "scan_proxy.usd",
        floor_proxy=scene / "height_floor.usd",
    )
    with pytest.raises(FileNotFoundError, match="collision_proxy"):
        loco_scene_paths({"scene_id": "grscenes:MV1_usd", "usd_path": str(scene / "start_result_navigation.usd")},
                         compiled=compiled)


def test_a_raw_scene_missing_its_proxies_names_the_builder(tmp_path: Path) -> None:
    scene = _raw_scene(tmp_path)
    (scene / "scan_proxy.usd").unlink()
    with pytest.raises(FileNotFoundError, match="build_scan_proxy"):
        loco_scene_paths({"scene_id": "grscenes:MV1_usd", "usd_path": str(scene / "start_result_navigation.usd")})


def test_author_collision_off_disables_every_collider_in_the_visual_layer(tmp_path: Path) -> None:
    """The render layer must not be cooked: measured 282 PhysX cook warnings past 7:55 with collision_props=None."""
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.CreateNew(str(tmp_path / "visual.usd"))
    UsdGeom.Xform.Define(stage, "/World")
    layer = UsdGeom.Xform.Define(stage, "/World/render_scene")
    mesh_a = UsdGeom.Mesh.Define(stage, "/World/render_scene/shelf")
    mesh_b = UsdGeom.Mesh.Define(stage, "/World/render_scene/table")
    other = UsdGeom.Mesh.Define(stage, "/World/ground")
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    assert layer and mesh_a and mesh_b and other

    changed = _mod.author_collision_off(stage, "/World/render_scene")
    assert changed > 0

    from pxr import UsdPhysics

    def enabled(prim) -> bool:
        api = UsdPhysics.CollisionAPI(prim)
        value = api.GetCollisionEnabledAttr().Get()
        return value is not False

    assert enabled(stage.GetPrimAtPath("/World/render_scene/shelf")) is False
    assert enabled(stage.GetPrimAtPath("/World/render_scene/table")) is False
    # the terrain proxy outside the visual layer is untouched
    assert enabled(stage.GetPrimAtPath("/World/ground")) is True
