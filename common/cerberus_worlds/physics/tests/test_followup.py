"""Tests for the follow-up pieces: mass overlay, geometric support surfaces, readiness table, drop sampling."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("pxr")

from pxr import Gf, Usd, UsdGeom, UsdPhysics

from common.cerberus_worlds.physics import drop_test, mass_overlay, readiness, support

CATALOG = {
    "defaults": {"density_kg_m3": 400.0, "static_friction": 0.6, "dynamic_friction": 0.5, "restitution": 0.05},
    "categories": {"bottle": {"density_kg_m3": 200.0}, "cup": {"density_kg_m3": 1000.0}},
}
MANIPULATION = {
    "payload": {"grip_safety_factor": 2.5, "max_object_mass_kg": 2.0},
    "arm": {"reach_m": 1.0, "stand_clearance_m": 0.45, "base_z_m": 0.33},
    "recipe": {"min_pickables_on_surface": 5, "camera_back_m": 2.2, "camera_up_m": 1.5},
    "support": {"min_upward_fraction": 0.35, "min_area_m2": 0.10, "max_area_m2": 4.0, "near_radius_m": 1.5},
}


def _box(stage: Usd.Stage, path: str, centre: tuple[float, float, float], size: tuple[float, float, float]):
    mesh = UsdGeom.Mesh.Define(stage, path)
    x, y, z = centre
    sx, sy, sz = (s / 2.0 for s in size)
    points = [
        Gf.Vec3f(x - sx, y - sy, z - sz), Gf.Vec3f(x + sx, y - sy, z - sz),
        Gf.Vec3f(x + sx, y + sy, z - sz), Gf.Vec3f(x - sx, y + sy, z - sz),
        Gf.Vec3f(x - sx, y - sy, z + sz), Gf.Vec3f(x + sx, y - sy, z + sz),
        Gf.Vec3f(x + sx, y + sy, z + sz), Gf.Vec3f(x - sx, y + sy, z + sz),
    ]
    mesh.GetPointsAttr().Set(points)
    mesh.GetFaceVertexCountsAttr().Set([4, 4, 4, 4, 4, 4])
    mesh.GetFaceVertexIndicesAttr().Set([0, 3, 2, 1, 4, 5, 6, 7, 0, 1, 5, 4, 1, 2, 6, 5, 2, 3, 7, 6, 3, 0, 4, 7])
    return mesh


def _scene_with_table_and_bottles(tmp_path: Path, count: int = 6, mpu: float = 1.0) -> tuple[Path, Path]:
    scene_path = tmp_path / "scene.usda"
    stage = Usd.Stage.CreateNew(str(scene_path))
    stage.SetMetadata("metersPerUnit", mpu)
    UsdGeom.Xform.Define(stage, "/Root")
    _box(stage, "/Root/table", (0.0, 0.0, 0.72), (0.6, 0.5, 0.04))
    interactive = {"pickable": [], "articulated": []}
    for i in range(count):
        x = -0.2 + 0.08 * i
        root = f"/Root/Meshes/Furnitures/bottle/model_b{i}_0"
        prim = UsdGeom.Xform.Define(stage, root).GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(prim)
        _box(stage, f"{root}/body", (x, 0.0, 0.74 + 0.025 * mpu), (0.05 * mpu, 0.05 * mpu, 0.05 * mpu))
        interactive["pickable"].append(root)
    stage.GetRootLayer().Save()
    interactive_path = tmp_path / "interactive_obj_list.json"
    interactive_path.write_text(json.dumps(interactive))
    return scene_path, interactive_path


def test_payload_derived_from_embodiment():
    fake = SimpleNamespace(GRIPPER_ACTUATOR_GAINS=SimpleNamespace(effort_limit=50.0))
    out = mass_overlay.derive_payload_kg(CATALOG, MANIPULATION, fake)
    assert out["gripper_effort_n"] == 50.0
    assert out["friction"] == 0.6
    assert out["payload_limit_kg"] == pytest.approx(2 * 0.6 * 50 / 9.80665 / 2.5, abs=1e-3)


def _centimetre_scene(tmp_path: Path) -> tuple[Path, Path]:
    """A scene authored in centimetres: a 5-unit cube is 5 cm, so mpu^3 must be applied exactly once."""
    scene_path = tmp_path / "cm_scene.usda"
    stage = Usd.Stage.CreateNew(str(scene_path))
    stage.SetMetadata("metersPerUnit", 0.01)
    UsdGeom.Xform.Define(stage, "/Root")
    root = "/Root/Meshes/Furnitures/bottle/model_cm_0"
    prim = UsdGeom.Xform.Define(stage, root).GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(prim)
    _box(stage, f"{root}/body", (0.0, 0.0, 2.5), (5.0, 5.0, 5.0))
    stage.GetRootLayer().Save()
    interactive = tmp_path / "cm_interactive.json"
    interactive.write_text(json.dumps({"pickable": [root]}))
    return scene_path, interactive


def test_mass_overlay_respects_units(tmp_path: Path):
    scene, interactive = _centimetre_scene(tmp_path)
    stage = Usd.Stage.Open(str(scene))
    rows, skipped = mass_overlay.collect_rows(stage, json.loads(interactive.read_text()), CATALOG,
                                              mass_overlay.derive_payload_kg(CATALOG, MANIPULATION))
    assert len(rows) == 1 and not skipped
    assert rows[0].volume_m3 == pytest.approx(1.25e-4, rel=1e-6)
    assert rows[0].mass_kg == pytest.approx(0.025, rel=1e-6)


def test_mass_overlay_assigns(tmp_path: Path):
    scene, interactive = _scene_with_table_and_bottles(tmp_path, count=2)
    stage = Usd.Stage.Open(str(scene))
    rows, skipped = mass_overlay.collect_rows(stage, json.loads(interactive.read_text()), CATALOG,
                                              mass_overlay.derive_payload_kg(CATALOG, MANIPULATION))
    assert len(rows) == 2 and not skipped
    for row in rows:
        assert row.volume_m3 == pytest.approx(1.25e-4, rel=2e-2)
        assert row.mass_kg == pytest.approx(0.025, rel=5e-2)


def test_mass_overlay_clamps(tmp_path: Path):
    scene, interactive = _scene_with_table_and_bottles(tmp_path, count=1)
    stage = Usd.Stage.Open(str(scene))
    catalog = {"defaults": {"density_kg_m3": 4000.0}, "categories": {"bottle": {"density_kg_m3": 4000.0}}}
    rows, _ = mass_overlay.collect_rows(stage, json.loads(interactive.read_text()), catalog,
                                        {"payload_limit_kg": 0.001})
    assert rows[0].clamped and rows[0].mass_kg == pytest.approx(0.001)


def test_mass_overlay_writes_mass_api(tmp_path: Path):
    scene, interactive = _scene_with_table_and_bottles(tmp_path, count=2)
    stage = Usd.Stage.Open(str(scene))
    rows, _ = mass_overlay.collect_rows(stage, json.loads(interactive.read_text()), CATALOG,
                                        mass_overlay.derive_payload_kg(CATALOG, MANIPULATION))
    overlay = tmp_path / "mass.usda"
    mass_overlay.write_mass_overlay(overlay, scene, rows)
    from common.cerberus_worlds.physics.core.overlay import open_with_overlay

    composed = open_with_overlay(scene, overlay)
    for row in rows:
        prim = composed.GetPrimAtPath(row.body_path)
        assert prim.HasAPI(UsdPhysics.MassAPI)
        assert UsdPhysics.MassAPI(prim).GetMassAttr().Get() == pytest.approx(row.mass_kg)


def test_support_finds_table_and_recipe(tmp_path: Path):
    scene, interactive = _scene_with_table_and_bottles(tmp_path, count=6)
    stage = Usd.Stage.Open(str(scene))
    analysis = support.analyse(stage, json.loads(interactive.read_text()), MANIPULATION)
    assert analysis["candidates"] >= 1
    top = analysis["rows"][0]
    assert top["prim_path"] == "/Root/table"
    assert top["pickables_on_surface"] == 6
    assert top["pickables_reachable"] >= 5
    assert analysis["qualifying"]
    recipe = support.build_recipe("S", "scenes/S/start_result_interaction.usd", "mass.usda", analysis,
                                  MANIPULATION, masses={})
    assert recipe and recipe["support"]["prim_path"] == "/Root/table"
    assert recipe["support"]["inferred_from_object_bottoms"] is False
    assert len(recipe["pickables"]) == 6


def test_support_ignores_small_faces(tmp_path: Path):
    scene, interactive = _scene_with_table_and_bottles(tmp_path, count=1)
    stage = Usd.Stage.Open(str(scene))
    analysis = support.analyse(stage, json.loads(interactive.read_text()), MANIPULATION)
    paths = [row["prim_path"] for row in analysis["rows"]]
    assert all("bottle" not in path for path in paths)


def _readiness_fixture(tmp_path: Path):
    root = tmp_path / "home"
    scene = root / "scenes" / "A_usd"
    scene.mkdir(parents=True)
    stage = Usd.Stage.CreateNew(str(scene / "start_result_interaction.usd"))
    UsdGeom.Xform.Define(stage, "/Root")
    prim = UsdGeom.Xform.Define(stage, "/Root/item").GetPrim()
    prim.GetReferences().AddReference("models/thing/instance.usd")
    stage.GetRootLayer().Save()
    (root / "scenes" / "B_usd").mkdir()
    (root / "models" / "thing").mkdir(parents=True)
    (root / "models" / "thing" / "instance.usd").write_text("#usda 1.0\ndef Xform \"Thing\" {}\n")
    os.symlink("../../models", root / "scenes" / "A_usd" / "models")
    index = {
        "scenes/A_usd/start_result_interaction.usd": 100,
        "models/thing/instance.usd": 2000,
    }
    catalogue = tmp_path / "catalogue.csv"
    with open(catalogue, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["scene_id", "category", "status"])
        writer.writeheader()
        writer.writerow({"scene_id": "A_usd", "category": "home", "status": "complete"})
        writer.writerow({"scene_id": "B_usd", "category": "home", "status": "incomplete"})
        writer.writerow({"scene_id": "C_usd", "category": "commercial", "status": "complete"})
    return root, index, catalogue


def test_readiness_rows_and_budget(tmp_path: Path):
    root, index, catalogue = _readiness_fixture(tmp_path)
    closures = {"A_usd": readiness.closure(root / "scenes" / "A_usd" / "start_result_interaction.usd", root, index)}
    assert closures["A_usd"]["missing_count"] == 0
    plan = readiness.plan_fetch(closures, set(), 1e-9)
    assert plan == []  # 2000 bytes exceeds a 1e-9 GB budget
    plan = readiness.plan_fetch(closures, set(), 1.0)
    assert plan[0]["scene_id"] == "A_usd"
    rows = readiness.build_rows(catalogue, index, {"home": root}, closures, {}, plan, 3.0)
    by_id = {row["scene_id"]: row for row in rows}
    assert by_id["A_usd"]["status"] == "planned but not measured"
    assert by_id["B_usd"]["variant_on_r2"] is False
    assert by_id["B_usd"]["status"] == "not run: variant not available"
    assert by_id["C_usd"]["status"] == "not run: variant not available"


def test_drop_sampling_is_per_category(tmp_path: Path):
    _scene, interactive = _scene_with_table_and_bottles(tmp_path, count=4)
    args = SimpleNamespace(recipe=None, interactive=str(interactive), scene=str(_scene), samples_per_category=2,
                           height=0.2, settle=2.0, rest_tol=0.02, speed_tol=0.05, out=str(tmp_path))
    objects = drop_test.object_list(args)
    assert len(objects) == 2
    assert {obj["category"] for obj in objects} == {"bottle"}


def test_drop_extra_prim_is_forced_even_when_sampling_skips_it(tmp_path: Path):
    """The mass anomalies (a 3.1 g bottle, clamped keyboards) must be measurable even if sampling would skip them.

    Track V needs the simulator's behaviour for exactly those objects, so ``--extra-prim`` has to add them without
    duplicating an object that sampling already took.
    """
    scene, interactive = _scene_with_table_and_bottles(tmp_path, count=4)
    listed = sorted(json.loads(interactive.read_text(encoding="utf-8"))["pickable"])
    forced = listed[-1]
    args = SimpleNamespace(recipe=None, interactive=str(interactive), scene=str(scene), samples_per_category=1,
                           height=0.2, settle=2.0, rest_tol=0.02, speed_tol=0.05, out=str(tmp_path),
                           extra_prim=[forced, listed[-1]])
    objects = drop_test.object_list(args)
    paths = [obj["prim_path"] for obj in objects]
    assert len(paths) == len(set(paths)), "a forced prim must not be added twice"
    assert forced in paths
    assert len(objects) == 2, "one sampled bottle plus the forced one"


def test_drop_units_and_verdicts_are_pure():
    """The rules the GPU path feeds must be CPU-testable: units, teleport verification, row verdicts.

    Measured session 17: the first GPU table reported start heights of 81-110 because the stage is authored at
    ``metersPerUnit = 0.01``, and every settle row "passed" with a final height identical to the last digit because the
    values came from USD, which PhysX does not write back. These cases pin the conversion and the verdicts that a real
    simulator reading must produce.
    """
    assert abs(drop_test.to_metres(98.053, 0.01) - 0.98053) < 1e-9
    assert drop_test.to_metres(None, 0.01) is None
    assert drop_test.teleport_ok(1.20, 1.20, 0.02)
    assert not drop_test.teleport_ok(1.35, 1.20, 0.02)
    assert not drop_test.teleport_ok(None, 1.20, 0.02)

    assert drop_test.row_verdict("settle", 1.0, 0.999, 0.0, 0.02, 0.05) == (True, "rest")
    assert drop_test.row_verdict("settle", 1.0, 0.95, 0.0, 0.02, 0.05) == (False, "fell_through")
    assert drop_test.row_verdict("settle", 1.0, 1.05, 0.0, 0.02, 0.05) == (False, "rose")
    assert drop_test.row_verdict("settle", 1.0, 1.0, 0.4, 0.02, 0.05) == (False, "drifting")
    assert drop_test.row_verdict("drop", 1.0, 1.0, 0.0, 0.02, 0.05, teleported=False) == (False, "teleport_did_not_take")
    assert drop_test.row_verdict("drop", 1.0, 1.0, 0.0, 0.02, 0.05, teleported=True) == (True, "restored")
    assert drop_test.row_verdict("drop", 1.0, 1.2, 0.0, 0.02, 0.05, teleported=True) == (False, "did_not_return")
