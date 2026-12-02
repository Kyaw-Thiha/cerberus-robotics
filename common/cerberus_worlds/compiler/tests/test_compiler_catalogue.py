"""Catalogue: the CSV, the generated doc, the heuristic commercial classification and the split proposal."""

from __future__ import annotations

import csv

from synth import make_scene_root

from common.cerberus_worlds.compiler.catalogue.build_catalogue import (
    CSV_COLUMNS,
    NOT_COMPILED,
    build,
    classify_commercial,
    collect,
    complete_by_type,
    four_status,
    propose_split,
)
from common.cerberus_worlds.compiler.pipeline import run_scene
from common.cerberus_worlds.compiler.types import Profile, SceneRef


def test_classifier_reads_merchandise_vs_seating_vs_workstations():
    retail = classify_commercial({}, {"shelf": 40, "display": 20, "checkout": 4, "table": 2})
    assert retail["kind"] == "retail"
    assert retail["scores"]["retail"] == 64
    assert "HEURISTIC" in retail["labelled"]

    restaurant = classify_commercial({}, {"table": 12, "chair": 40, "counter": 2})
    assert restaurant["kind"] == "restaurant"
    assert restaurant["chairs"] == 40 and restaurant["tables"] == 12

    office = classify_commercial({}, {"desk": 15, "monitor": 15, "whiteboard": 1, "chair": 5})
    assert office["kind"] == "office"

    # a hall of tables with no chairs is not a restaurant
    assert classify_commercial({}, {"table": 30})["kind"] == "other"
    assert classify_commercial({}, {})["kind"] == "other"


def test_catalogue_lists_compiled_and_uncompiled_scenes(tmp_path):
    root, home_id = make_scene_root(tmp_path, scene_id="HOME000000000000000000000001_usd", category="home")
    make_scene_root(tmp_path, scene_id="SHOP000000000000000000000001_usd", category="commercial",
                    name_prefix="shelf_display_")
    profile = Profile.load()
    for scene_id, category in ((home_id, "home"), ("SHOP000000000000000000000001_usd", "commercial")):
        manifest = run_scene(SceneRef(scene_id, "grscenes", category), profile, tier=1, root=root,
                             compiled=tmp_path / "compiled")
        assert manifest.status == "complete", manifest.blocking_failure()
    # a third scene exists on disk but was never compiled
    make_scene_root(tmp_path, scene_id="LATER00000000000000000000001_usd", category="home")

    out = build(compiled=tmp_path / "compiled", scenes_root_dir=tmp_path,
                csv_path=tmp_path / "catalogue.csv", doc_path=tmp_path / "scene_catalogue.md")
    assert out["rows"] == 3
    assert out["summary"]["complete"] == 2
    assert out["summary"]["not_compiled"] == 1

    with open(tmp_path / "catalogue.csv", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert list(rows[0].keys()) == list(CSV_COLUMNS)
    by_id = {r["scene_id"]: r for r in rows}
    assert by_id["SHOP000000000000000000000001_usd"]["commercial_kind_heuristic"] == "retail"
    assert by_id["HOME000000000000000000000001_usd"]["commercial_kind_heuristic"] == ""
    assert by_id["LATER00000000000000000000001_usd"]["status"] == NOT_COMPILED
    # measured columns are populated for a compiled scene, empty for an uncompiled one
    assert float(by_id["HOME000000000000000000000001_usd"]["free_fraction"]) > 0.0
    assert by_id["LATER00000000000000000000001_usd"]["free_fraction"] == ""

    doc = (tmp_path / "scene_catalogue.md").read_text(encoding="utf-8")
    assert "## Summary" in doc and "## Scenes" in doc
    assert "## Commercial classification (HEURISTIC)" in doc
    assert "## Proposed held-out split (PROPOSAL ONLY, not locked)" in doc
    assert home_id in doc and "LATER00000000000000000000001_usd" in doc


def test_collect_does_not_duplicate_a_compiled_scene_as_uncompiled(tmp_path):
    root, scene_id = make_scene_root(tmp_path, scene_id="ONLY000000000000000000000001_usd", category="home")
    run_scene(SceneRef(scene_id, "grscenes", "home"), Profile.load(), tier=1, root=root,
              compiled=tmp_path / "compiled")
    rows = collect(tmp_path / "compiled", tmp_path)
    assert [r["scene_id"] for r in rows] == [scene_id]


def test_split_proposal_spans_the_size_range_and_is_not_locked(tmp_path):
    rows = [{"scene_id": f"H{i:02d}", "category": "home", "status": "complete",
             "triangles": 1_000_000 * (i + 1), "free_fraction": 0.4, "largest_area_m2": 10.0} for i in range(20)]
    proposal = propose_split(rows, homes=5, commercial=0)
    assert proposal["locked"] is False
    picks = [int(p["scene_id"][1:]) for p in proposal["home"]]
    assert picks[0] == 0 and picks[-1] == 19  # the whole range, not the smallest first
    assert len(set(picks)) == 5


def test_a_run_that_died_before_report_still_gets_a_row_from_its_stage_details(tmp_path):
    """The fallback path: a manifest with no `report` stage (a run that stopped early) must not crash the catalogue."""
    import json as _json

    from common.cerberus_worlds.compiler.pipeline import package_dir_for
    from common.cerberus_worlds.compiler.types import (
        REQUIRED_TIER1,
        STATUS_OK,
        Manifest,
        Profile,
        SceneRef,
        StageResult,
    )

    profile = Profile.load()
    scene = SceneRef("EARLY0000000000000000000001_usd", "grscenes", "commercial")
    pkg = package_dir_for(scene, profile, tmp_path / "compiled")
    pkg.mkdir(parents=True)
    manifest = Manifest(scene=scene, profile_name=profile.name, profile_hash=profile.hash,
                        compiler_version="x", source_hash="s")
    for name in REQUIRED_TIER1:
        manifest.record(StageResult(name, STATUS_OK))
    manifest.record(StageResult("inspect", STATUS_OK, detail={"triangles": 123, "mesh_prims": 5,
                                                              "keyword_hits": {"shelf": 9}}))
    manifest.record(StageResult("proxies", STATUS_OK, detail={"depth_proxy": {"faces_out": 99}}))
    manifest.record(StageResult("occupancy", STATUS_OK, detail={"metrics": {"free_fraction": 0.5}}))
    (pkg / "manifest.json").write_text(_json.dumps(manifest.to_dict()), encoding="utf-8")

    rows = collect(tmp_path / "compiled", tmp_path)
    assert len(rows) == 1
    assert rows[0]["triangles"] == 123
    assert rows[0]["depth_proxy_faces"] == 99
    assert rows[0]["commercial_kind_heuristic"] == "retail"


def test_summary_counts_failed_and_assets_missing(tmp_path):
    root, _ = make_scene_root(tmp_path, scene_id="OK00000000000000000000000001_usd", category="home")
    run_scene(SceneRef("OK00000000000000000000000001_usd", "grscenes", "home"), Profile.load(), tier=1, root=root,
              compiled=tmp_path / "compiled")
    run_scene(SceneRef("MISSING00000000000000000001_usd", "grscenes", "commercial"), Profile.load(), tier=1,
              root=root, compiled=tmp_path / "compiled")
    out = build(compiled=tmp_path / "compiled", scenes_root_dir=root,
                csv_path=tmp_path / "c.csv", doc_path=tmp_path / "d.md")
    assert out["summary"]["assets_missing"] == 1
    assert out["summary"]["complete"] == 1


def test_four_status_labels_come_from_the_package_status():
    rows = [
        {"status": "complete"},
        {"status": "failed"},
        {"status": "incomplete"},
        {"status": NOT_COMPILED},
        {"status": "partial"},
    ]
    assert [four_status(r) for r in rows] == [
        "complete", "fetched but compile failed", "compiled but incomplete", "not fetched", "compiled but incomplete"]


def test_complete_by_type_splits_homes_and_commercial_kinds():
    rows = [
        {"status": "complete", "category": "home"},
        {"status": "complete", "category": "home"},
        {"status": "complete", "category": "commercial", "commercial_kind_heuristic": "retail"},
        {"status": "complete", "category": "commercial", "commercial_kind_heuristic": "office"},
        {"status": "complete", "category": "commercial", "commercial_kind_heuristic": None},
        {"status": "incomplete", "category": "home"},
    ]
    assert complete_by_type(rows) == {
        "commercial (unclassified)": 1, "home": 2, "office": 1, "retail": 1}
