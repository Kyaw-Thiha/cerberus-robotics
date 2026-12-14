"""CPU-only completeness test for a compiled package (usd-core, no Isaac, no GPU).

The rule this encodes: a package's status is decided by the FILES the loader opens, not by the stage table. The case that
reached a GPU session (session 17, round D's check) was a package whose stages all stopped at ``fetch_check``: it wrote a
manifest and a report, the queue accepted it, and the loader then refused it for a missing ``collision_proxy.usd``.

The negative case is the important one - remove the proxy and the whole chain (``complete``, ``status``, ``usable``) must
say so, and the check must name the file.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml
from pxr import Usd, UsdGeom

from common.cerberus_worlds.compiler.types import (
    REQUIRED_FILES,
    CompiledScene,
    Manifest,
    SceneRef,
    StageResult,
)


def _write_collision_proxy(path: Path, boxes: int = 3) -> int:
    """Write a box proxy the way the compiler's proxies stage does (Xform root + one Mesh)."""
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/CollisionProxy")
    stage.SetDefaultPrim(root.GetPrim())
    veins = 0
    for i in range(boxes):
        cube = UsdGeom.Cube.Define(stage, f"/CollisionProxy/box_{i}")
        cube.GetSizeAttr().Set(0.5)
        cube.AddTranslateOp().Set((float(i), 0.0, 0.0))
        veins += 1
    stage.GetRootLayer().Save()
    del stage
    return veins


def _make_package(root: Path, *, boxes: int = 3) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    m = Manifest(scene=SceneRef("P1_usd", "grscenes", "commercial"), profile_name="p", profile_hash="h",
                 tier=1, compiler_version="test")
    for name in ("fetch_check", "inspect", "materials", "band_geometry", "proxies", "occupancy", "doors_rooms",
                 "validate", "report"):
        m.record(StageResult(name, "ok"))
    m.save(root / "manifest.json")
    _write_collision_proxy(root / "collision_proxy.usd", boxes=boxes)
    for name in REQUIRED_FILES:
        if name != "collision_proxy.usd":
            (root / name).write_bytes(b"placeholder")
    # a real grid, so the npz is not a fake byte string for anything that opens it
    np.savez(root / "occupancy.npz", grid=np.zeros((4, 4), dtype=np.int8), resolution_m=np.asarray(0.05))
    (root / "doors.yaml").write_text(yaml.safe_dump({"doors": []}), encoding="utf-8")
    (root / "rooms.yaml").write_text(yaml.safe_dump({"rooms": []}), encoding="utf-8")
    return root


def test_a_complete_package_passes_every_check(tmp_path: Path) -> None:
    root = _make_package(tmp_path / "pkg")
    package = CompiledScene.open(root)

    assert package.missing_files == []
    assert package.complete is True
    assert package.status == "complete"
    assert package.usable is True
    # the proxy is a real USD that opens and carries proxy prims
    stage = Usd.Stage.Open(str(package.collision_proxy))
    assert stage is not None
    boxes = [p for p in stage.Traverse() if p.IsA(UsdGeom.Cube)]
    assert len(boxes) == 3, "the collision proxy must contain the boxes it claims"


def test_a_package_with_the_proxy_removed_must_fail_and_name_the_file(tmp_path: Path) -> None:
    root = _make_package(tmp_path / "pkg")
    (root / "collision_proxy.usd").unlink()
    package = CompiledScene.open(root)

    assert package.complete is False
    assert package.usable is False
    assert package.status == "incomplete", "the manifest says complete; the file check must override it"
    assert package.missing_files == ["collision_proxy.usd"]


def test_an_empty_required_file_counts_as_missing(tmp_path: Path) -> None:
    root = _make_package(tmp_path / "pkg")
    (root / "render_layer.usd").write_bytes(b"")
    package = CompiledScene.open(root)
    assert package.complete is False
    assert "render_layer.usd" in package.missing_files


def test_the_loader_refuses_the_incomplete_package_and_says_what_is_missing(tmp_path: Path) -> None:
    """The loader path, exercised without isaaclab: build the object it is handed and call the shared helper."""
    import importlib.util
    import sys

    spec = importlib.util.spec_from_file_location(
        "_scene_env_completeness", Path(__file__).resolve().parents[4] / "policy" / "locomotion" / "eval" / "scene_env.py")
    scene_env = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = scene_env
    spec.loader.exec_module(scene_env)

    root = _make_package(tmp_path / "pkg")
    (root / "collision_proxy.usd").unlink()
    package = CompiledScene.open(root)
    scene = {"scene_id": "grscenes:P1_usd", "usd_path": str(tmp_path / "scene.usd")}
    with pytest.raises(FileNotFoundError, match="collision_proxy.usd"):
        scene_env.loco_scene_paths(scene, compiled=package)


def test_a_manifest_that_claims_complete_is_not_enough(tmp_path: Path) -> None:
    """The exact round-D shape: every stage ok, no artefacts."""
    root = tmp_path / "pkg"
    root.mkdir()
    m = Manifest(scene=SceneRef("P2_usd", "grscenes", "commercial"), profile_name="p", profile_hash="h", tier=1,
                 compiler_version="test")
    for name in ("fetch_check", "inspect", "materials", "band_geometry", "proxies", "occupancy", "doors_rooms",
                 "validate", "report"):
        m.record(StageResult(name, "ok"))
    m.save(root / "manifest.json")
    package = CompiledScene.open(root)
    assert package.manifest["status"] == "complete"
    assert package.status == "incomplete"
    assert sorted(package.missing_files) == sorted(REQUIRED_FILES)
