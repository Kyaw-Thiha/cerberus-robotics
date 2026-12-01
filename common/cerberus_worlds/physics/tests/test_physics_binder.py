"""USD tests: controls, overlay composition strength, plan/write/validate, and the cases that must fail.

Run on a host with usd-core (``pip install usd-core``); skipped elsewhere. Nothing here needs Isaac or a GPU.
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("pxr")

from pxr import Sdf, Usd, UsdPhysics

from common.cerberus_worlds.physics import physics_audit
from common.cerberus_worlds.physics.core import overlay as overlay_mod
from common.cerberus_worlds.physics.core import validate_cpu
from common.cerberus_worlds.physics.core.targets import Target

MODEL = '''#usda 1.0
(
    defaultPrim = "Model"
    metersPerUnit = 1
)

def Xform "Model"
{
    def Mesh "body"
    {
        float3[] extent = [(-0.05, -0.05, -0.05), (0.05, 0.05, 0.05)]
        int[] faceVertexCounts = [4, 4, 4, 4, 4, 4]
        int[] faceVertexIndices = [0, 1, 2, 3, 4, 7, 6, 5, 0, 3, 7, 4, 1, 5, 6, 2, 0, 4, 5, 1, 3, 2, 6, 7]
        point3f[] points = [(-0.05, -0.05, -0.05), (0.05, -0.05, -0.05), (0.05, 0.05, -0.05), (-0.05, 0.05, -0.05),
                            (-0.05, -0.05, 0.05), (0.05, -0.05, 0.05), (0.05, 0.05, 0.05), (-0.05, 0.05, 0.05)]
    }
}
'''

SCENE = '''#usda 1.0
(
    defaultPrim = "Root"
    metersPerUnit = 1
)

def Xform "Root"
{
    def Xform "item" (
        prepend references = @model.usda@
    )
    {
    }

    def Xform "item2" (
        prepend references = @model.usda@
    )
    {
    }
}
'''

CATALOG = {
    "defaults": {"density_kg_m3": 400.0, "static_friction": 0.6, "dynamic_friction": 0.5, "restitution": 0.05},
    "categories": {"cup": {"density_kg_m3": 1000.0, "collider_hint": "box"}},
}
MANIPULATION = {
    "payload": {"max_object_mass_kg": 2.0},
    "size_band": {"min_extent_m": 0.02, "max_extent_m": 0.6},
    "collider_budget": {"max_colliders_per_scene": 100, "max_targets_per_scene": 10},
    "shapes": {"box_fill_ratio": 0.55, "box_max_extent_m": 0.35, "convex_fill_ratio": 0.25},
    "recipe": {"min_pickables_on_surface": 5},
    "arm": {"reach_m": 0.65, "stand_clearance_m": 0.75, "base_z_m": 0.33},
}


@pytest.fixture()
def scene(tmp_path: Path) -> tuple[Path, Path]:
    (tmp_path / "model.usda").write_text(MODEL)
    scene_path = tmp_path / "scene.usda"
    scene_path.write_text(SCENE)
    return scene_path, tmp_path


def _targets() -> list[Target]:
    return [Target("/Root/item", "cup"), Target("/Root/item2", "cup")]


def test_controls_pass(tmp_path: Path):
    report = physics_audit.run_controls(tmp_path / "controls")
    assert report["all_pass"] is True
    assert report["reference"]["composed_counts"]["collision"] == 1
    assert report["reference"]["missing_model_resolution"]["unresolved"] == 1


def test_overlay_beats_explicit_apis_in_scene_root(scene: tuple[Path, Path]):
    """The dataset authors explicit apiSchemas lists on meshes; the overlay must still add colliders."""
    scene_path, tmp_path = scene
    model = (tmp_path / "model.usda").read_text().replace(
        'def Mesh "body"\n    {',
        'def Mesh "body" (\n        apiSchemas = ["MaterialBindingAPI"]\n    )\n    {',
    )
    (tmp_path / "model.usda").write_text(model)
    stage = Usd.Stage.Open(str(scene_path))
    plan = overlay_mod.plan_scene(stage, _targets(), CATALOG, MANIPULATION)
    out = tmp_path / "physics_overlay.usda"
    overlay_mod.write_overlay(out, scene_path, plan, CATALOG)
    composed = overlay_mod.open_with_overlay(scene_path, out)
    mesh = composed.GetPrimAtPath("/Root/item/body")
    assert mesh.HasAPI(UsdPhysics.CollisionAPI)
    assert validate_cpu.validate(scene_path, out, plan, MANIPULATION)["ok"] is True


def test_plan_numbers_and_validation(scene: tuple[Path, Path]):
    scene_path, tmp_path = scene
    stage = Usd.Stage.Open(str(scene_path))
    plan = overlay_mod.plan_scene(stage, _targets(), CATALOG, MANIPULATION)
    assert len(plan.bindings) == 2
    assert plan.collider_total == 2
    for binding in plan.bindings:
        assert 0 < binding.mass["mass_kg"] <= MANIPULATION["payload"]["max_object_mass_kg"]
        assert binding.existing_body is False


def test_missing_target_fails_validation(scene: tuple[Path, Path]):
    scene_path, tmp_path = scene
    stage = Usd.Stage.Open(str(scene_path))
    plan = overlay_mod.plan_scene(stage, _targets(), CATALOG, MANIPULATION)
    out = tmp_path / "physics_overlay.usda"
    overlay_mod.write_overlay(out, scene_path, plan, CATALOG)
    plan.bindings[0].target = Target("/Root/removed_item", "cup")
    result = validate_cpu.validate(scene_path, out, plan, MANIPULATION)
    assert result["ok"] is False
    assert any(f["check"] == "prim_exists" for f in result["failures"])


def test_missing_collider_fails_validation(scene: tuple[Path, Path]):
    scene_path, tmp_path = scene
    stage = Usd.Stage.Open(str(scene_path))
    plan = overlay_mod.plan_scene(stage, _targets(), CATALOG, MANIPULATION)
    out = tmp_path / "physics_overlay.usda"
    overlay_mod.write_overlay(out, scene_path, plan, CATALOG)
    plan.bindings[0].collider_paths = []
    result = validate_cpu.validate(scene_path, out, plan, MANIPULATION)
    assert result["ok"] is False


def test_nested_body_is_detected(scene: tuple[Path, Path]):
    scene_path, tmp_path = scene
    stage = Usd.Stage.Open(str(scene_path))
    plan = overlay_mod.plan_scene(stage, _targets(), CATALOG, MANIPULATION)
    out = tmp_path / "physics_overlay.usda"
    overlay_mod.write_overlay(out, scene_path, plan, CATALOG)
    # Forge a body on the target root while the real body is its child: nested bodies must fail.
    composed = overlay_mod.open_with_overlay(scene_path, out)
    layer = composed.GetRootLayer().subLayerPaths[0]
    forged = Sdf.Layer.FindOrOpen(layer)
    composed.SetEditTarget(Usd.EditTarget(forged))
    UsdPhysics.RigidBodyAPI.Apply(composed.GetPrimAtPath("/Root"))
    forged.Save()
    result = validate_cpu.validate(scene_path, out, plan, MANIPULATION)
    assert result["ok"] is False
    assert any(f["check"] == "nested_body" for f in result["failures"])


def test_audit_counts_composed_physics(tmp_path: Path):
    report = physics_audit.run_controls(tmp_path / "controls2")
    assert report["negative"]["counts"]["collision"] == 0
    assert report["positive"]["counts"]["rigid_body"] == 1
