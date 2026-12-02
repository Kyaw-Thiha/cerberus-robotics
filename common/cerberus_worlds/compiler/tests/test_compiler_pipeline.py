"""The compiler end to end on a synthetic GRScenes-shaped scene: every stage, the cache, and the failure paths.

These tests are the part of the track that runs without the dataset. The scene is generated here (see ``synth.py``) and
carries the dataset's awkward properties on purpose: centimetre units, an empty mesh prim, a ceiling, a shelf above the
band, a partition with a doorway.
"""

from __future__ import annotations

import json

import pytest
import yaml

from common.cerberus_worlds.compiler.pipeline import package_dir_for, run_scene
from common.cerberus_worlds.compiler.types import (
    DOORS,
    FLOOR_PROXY,
    LIDAR_PROXY,
    OCCUPANCY_META,
    OCCUPANCY_NPZ,
    REPORT_JSON,
    REPORT_MD,
    ROOMS,
    TOUR_CANDIDATES,
    Profile,
    SceneRef,
)
from synth import make_scene_root


@pytest.fixture(scope="module")
def compiled(tmp_path_factory):
    """One compiled package, shared by the assertions below (compiling is the expensive part)."""
    tmp = tmp_path_factory.mktemp("compile")
    root, scene_id = make_scene_root(tmp)
    profile = Profile.load()
    scene = SceneRef(scene_id, "grscenes", "home")
    manifest = run_scene(scene, profile, tier=1, root=root, compiled=tmp / "compiled")
    return {"tmp": tmp, "root": root, "scene": scene, "manifest": manifest, "profile": profile,
            "package": package_dir_for(scene, profile, tmp / "compiled")}


def test_every_stage_of_a_tier1_run_is_ok_or_deliberately_skipped(compiled):
    manifest = compiled["manifest"]
    assert manifest.status == "complete", manifest.blocking_failure()
    for name in ("fetch_check", "inspect", "materials", "band_geometry", "proxies", "occupancy", "doors_rooms",
                 "validate", "tour_candidates", "report"):
        assert manifest.stage_status(name) == "ok", name
    for name in ("lighting", "smoke"):
        assert manifest.stage_status(name) == "skipped"
        assert "tier 1" in manifest.detail(name, "reason")


def test_the_package_holds_every_product_a_consumer_reads(compiled):
    package = compiled["package"]
    for name in (LIDAR_PROXY, FLOOR_PROXY, OCCUPANCY_NPZ, OCCUPANCY_META, DOORS, ROOMS, TOUR_CANDIDATES,
                 "render_layer.usd", "band_mesh.usd", "collision_proxy.usd", "manifest.json", REPORT_JSON, REPORT_MD,
                 "source_files.json"):
        assert (package / name).is_file(), name


def test_centimetre_scene_is_compiled_in_metres(compiled):
    """GRScenes authors centimetres: a scene spawned raw is 100x too big. The grid proves the conversion."""
    meta = yaml.safe_load((compiled["package"] / OCCUPANCY_META).read_text())
    extent_x, extent_y = meta["metrics"]["extent_xy_m"]
    assert 5.5 < extent_x < 7.0, extent_x  # the room is 6 m wide, not 600
    assert 3.5 < extent_y < 5.0, extent_y
    assert meta["from_band_accounting"]["frame"]["resolution_m"] == 0.05
    assert meta["label"].startswith("ground-truth-derived")


def test_inspect_counts_the_empty_mesh_and_finds_the_floor(compiled):
    manifest = compiled["manifest"]
    assert manifest.detail("inspect", "empty_meshes") == 1  # the ray caster killer, counted not ignored
    assert manifest.detail("inspect", "triangles") > 50
    assert manifest.detail("inspect", "meters_per_unit") == pytest.approx(0.01)
    assert manifest.detail("inspect", "floor_z") == 0.0  # the ceiling (2.5 m) must not win the floor vote
    # ... and neither must the dataset's 516 m backdrop shell, whose bottom face is 5 m below the floor
    assert manifest.detail("inspect", "backdrop_prims") == 1
    assert manifest.detail("inspect", "bounds")["size_m"][0] < 50.0


def test_band_geometry_drops_high_up_geometry_without_reading_it(compiled):
    band = compiled["manifest"].result("band_geometry")
    assert band is not None
    detail = band.detail
    assert detail["skipped_high_up_prims"] >= 2  # the ceiling and the shelf
    assert detail["faces_out"] < compiled["manifest"].detail("inspect", "triangles")
    assert detail["faces_in_band"] >= detail["faces_out"]
    tags = detail["tags"]
    assert "wall" in tags and "floor" in tags
    assert tags["wall"]["prims"] >= 6


def test_proxies_are_slim_and_budgeted(compiled):
    detail = compiled["manifest"].result("proxies").detail
    assert detail["depth_proxy"]["within_budget"]
    assert detail["floor_proxy"]["within_budget"]
    assert detail["collision_proxy"]["within_budget"]
    # the ceiling is above the depth camera's reach, so it must not be in the proxy at all
    assert detail["depth_proxy"]["faces_out"] < compiled["manifest"].detail("inspect", "triangles")
    # the height scan must reach 0.45 m: a 0.30 m box's top face has to survive the floor filter
    assert detail["floor_proxy"]["scan_high_m"] == pytest.approx(0.45)


def test_occupancy_grid_is_walkable_and_described(compiled):
    meta = yaml.safe_load((compiled["package"] / OCCUPANCY_META).read_text())
    metrics = meta["metrics"]
    assert 0.5 < metrics["free_fraction"] < 0.95
    assert metrics["largest_area_m2"] > 10.0
    assert metrics["aisle_p90_m"] > 0.5
    assert metrics["footprint_feasible"]["feasible_area_m2"] > 1.0
    assert meta["spawn_candidates"]


def test_validate_passes_the_hard_checks_and_reports_the_band_loss(compiled):
    detail = compiled["manifest"].result("validate").detail
    assert detail["passes"] is True
    assert all(detail["hard"].values()), detail["hard"]
    recall = detail["checks"]["band_recall"]
    assert recall["blocked_recall_tol"] >= 0.99
    assert recall["cells_compared"] > 1000
    # the band is a subset of the scene, so it can only lose blocking -- and it reports how much it lost
    assert recall["missed_blocked_cells_tol"] <= recall["blocked_reference_cells"] * 0.01


def test_doors_and_rooms_come_from_the_grid_when_there_are_no_door_prims(compiled):
    doors = yaml.safe_load((compiled["package"] / DOORS).read_text())
    assert doors["source"] == "grid_gap"  # the fixture has a doorway, not a door prim
    assert doors["count"] >= 1
    assert doors["passable_count"] >= 1
    rooms = yaml.safe_load((compiled["package"] / ROOMS).read_text())
    assert rooms["count"] >= 2  # the partition splits the room
    assert rooms["fragmented"] is False


def test_tour_candidates_are_reachable_on_the_compiled_grid(compiled):
    tour = yaml.safe_load((compiled["package"] / TOUR_CANDIDATES).read_text())
    assert tour["attempted"] >= 1
    assert tour["reachable"] == tour["attempted"]
    assert tour["label"].startswith("HARNESS, NOT SIMULATOR")
    assert tour["artifacts"]["commands.npz"]


def test_report_json_carries_one_flat_catalogue_row(compiled):
    report = json.loads((compiled["package"] / REPORT_JSON).read_text())
    row = report["catalogue"]
    assert row["scene_id"] == compiled["scene"].scene_id
    assert row["status"] == "complete"
    assert row["triangles"] and row["free_fraction"] and row["depth_proxy_faces"]
    assert row["validate_passes"] is True
    assert (compiled["package"] / REPORT_MD).read_text().startswith("# Compiled scene")


def test_second_run_is_fully_cached(compiled):
    """Idempotence: re-running the same compile does nothing, and each stage says it was cached."""
    again = run_scene(compiled["scene"], compiled["profile"], tier=1, root=compiled["root"],
                      compiled=compiled["tmp"] / "compiled")
    for name in ("fetch_check", "inspect", "materials", "band_geometry", "proxies", "occupancy", "doors_rooms",
                 "validate", "tour_candidates"):
        assert again.stage_status(name) == "cached", name
    assert again.status == "complete"


def test_changing_the_scene_invalidates_every_stage(compiled):
    """The source hash chains into every stage key, so a changed scene re-runs the pipeline."""
    from pxr import Usd, UsdGeom, Vt

    usd = compiled["scene"].folder(compiled["root"]) / "start_result_navigation.usd"
    stage = Usd.Stage.Open(str(usd))
    extra = UsdGeom.Mesh.Define(stage, "/World/Prop_added")
    extra.CreatePointsAttr(Vt.Vec3fArray([(0, 0, 0), (10, 0, 0), (10, 10, 0)]))
    extra.CreateFaceVertexCountsAttr(Vt.IntArray([3]))
    extra.CreateFaceVertexIndicesAttr(Vt.IntArray([0, 1, 2]))
    stage.GetRootLayer().Save()
    del stage

    again = run_scene(compiled["scene"], compiled["profile"], tier=1, root=compiled["root"],
                      compiled=compiled["tmp"] / "compiled")
    assert again.source_hash != compiled["manifest"].source_hash
    assert again.stage_status("inspect") == "ok"  # ran, not cached
    assert again.detail("inspect", "mesh_prims") == compiled["manifest"].detail("inspect", "mesh_prims") + 1
    # leave the fixture as it was for the tests that run after this one
    cleanup = Usd.Stage.Open(str(usd))
    cleanup.RemovePrim("/World/Prop_added")
    cleanup.GetRootLayer().Save()
    del cleanup


def test_band_face_budget_decimates_instead_of_exploding(tmp_path):
    root, scene_id = make_scene_root(tmp_path)
    profile = Profile.load()
    data = dict(profile.data)
    data["budgets"] = {**profile.data["budgets"], "max_band_faces": 12}
    broken = Profile(name="tiny-band", data=data, path=profile.path)
    manifest = run_scene(SceneRef(scene_id, "grscenes", "home"), broken, tier=1, root=root,
                         compiled=tmp_path / "compiled")
    band = manifest.result("band_geometry")
    assert band is not None
    assert band.detail["faces_out"] <= 12
    assert band.detail["decimation"]["faces_in"] > 12  # it had to drop faces, and says how many


def test_a_missing_scene_is_reported_as_assets_missing_not_crashed(tmp_path):
    profile = Profile.load()
    scene = SceneRef("NOTFETCHEDANY0000000000000_usd", "grscenes", "commercial")
    manifest = run_scene(scene, profile, tier=1, root=tmp_path, compiled=tmp_path / "compiled")
    assert manifest.detail("fetch_check", "assets_present") is False
    assert manifest.detail("fetch_check", "problems")
    assert manifest.stage_status("inspect") == "skipped"
    assert "assets missing" in manifest.detail("inspect", "reason")
    assert manifest.status == "partial"
    packages = list((tmp_path / "compiled").rglob("manifest.json"))
    assert packages and json.loads(packages[0].read_text())["status"] == "partial"


def test_cli_exit_code_says_assets_missing(tmp_path, capsys):
    """A queue reads exit codes, not prose: a scene whose assets are missing must not exit 0 (`--allow-unresolved-assets`
    is the deliberate override)."""
    from common.cerberus_worlds.compiler import cli

    code = cli.main(["compile", "grscenes:NOTFETCHEDANY0000000000000_usd", "--category", "commercial",
                     "--scenes-root", str(tmp_path), "--compiled", str(tmp_path / "compiled")])
    assert code == 3
    out = capsys.readouterr().out
    assert "NOTFETCHEDANY0000000000000_usd" in out  # it still prints what it did, so a human can read the reason
