"""Types, profile, manifest and package handle: the parts every other stage depends on."""

from __future__ import annotations

import json

import pytest
import yaml

from common.cerberus_worlds.compiler import COMPILER_VERSION
from common.cerberus_worlds.compiler.types import (
    REQUIRED_FILES,
    REQUIRED_TIER1,
    STATUS_BUDGET,
    STATUS_OK,
    STATUS_SKIPPED,
    CompiledScene,
    Manifest,
    Profile,
    SceneRef,
    StageResult,
    canonical_json,
)


def test_scene_ref_round_trips_and_parses_the_three_forms():
    ref = SceneRef.parse("grscenes:ABC_usd", category="home")
    assert (ref.source, ref.scene_id, ref.category) == ("grscenes", "ABC_usd", "home")
    assert ref.label == "grscenes:ABC_usd"
    assert SceneRef.parse("grscenes/ABC_usd").scene_id == "ABC_usd"
    assert SceneRef.parse("ABC_usd").scene_id == "ABC_usd"
    assert SceneRef.from_dict(ref.to_dict()) == ref


def test_scene_ref_rejects_an_empty_id():
    with pytest.raises(ValueError):
        SceneRef.parse("grscenes:")


def test_scene_folder_follows_the_dataset_layout(tmp_path):
    ref = SceneRef(scene_id="S1_usd", source="grscenes", category="commercial")
    assert ref.folder(tmp_path) == tmp_path / "grscenes" / "commercial" / "scenes" / "S1_usd"
    assert SceneRef("S1_usd", "grscenes", "").folder(tmp_path) == tmp_path / "grscenes" / "scenes" / "S1_usd"


def test_profile_loads_every_section_the_stages_ask_for():
    profile = Profile.load()
    assert profile.name == "go2_arx5_jeplo"
    assert len(profile.hash) == 16
    # one accessor per section: a stage must never reach into the raw dict for a name
    assert profile.height_band["body_high_m"] > profile.height_band["body_low_m"]
    assert profile.depth_camera["horizontal_rays"] == 60
    assert profile.occupancy_config().resolution_m == 0.05
    assert profile.budgets["max_depth_proxy_faces"] > 0
    assert profile.tier2_stages == ("lighting", "smoke")


def test_profile_hash_changes_with_content_and_footprint_comes_from_the_planning_config(tmp_path):
    data = yaml.safe_load(Profile.load().path.read_text())
    path = tmp_path / "p.yaml"
    path.write_text(yaml.safe_dump(data))
    first = Profile.load(path)
    assert first.hash == Profile.load().hash  # same content, different file
    data["height_band"]["body_high_m"] = 1.5
    path.write_text(yaml.safe_dump(data))
    assert Profile.load(path).hash != first.hash

    # the footprint is READ, with the profile's margin, and the source path is recorded
    length, width, radius = first.footprint()
    assert (length, width) == (0.604, 0.324)
    assert radius == pytest.approx(0.5 * (0.604**2 + 0.324**2) ** 0.5 + first.footprint_margin_m)
    assert first.footprint_source.name == "default.yaml"


def test_profile_refuses_a_planning_config_without_a_footprint(tmp_path):
    cfg = tmp_path / "planning.yaml"
    cfg.write_text(yaml.safe_dump({"footprint": {}}))
    data = yaml.safe_load(Profile.load().path.read_text())
    data["footprint"]["from"] = str(cfg)
    path = tmp_path / "p.yaml"
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match="will not invent a footprint"):
        Profile.load(path).footprint()


def _manifest() -> Manifest:
    return Manifest(scene=SceneRef("S1_usd", "grscenes", "home"), profile_name="p", profile_hash="h",
                    compiler_version=COMPILER_VERSION)


def test_manifest_status_ignores_tier_skips_but_not_real_gaps():
    m = _manifest()
    for name in REQUIRED_TIER1:
        m.record(StageResult(name, STATUS_OK))
    m.record(StageResult("lighting", STATUS_SKIPPED, detail={"reason": "tier 1: needs the Isaac app (tier 2)"}))
    m.record(StageResult("smoke", STATUS_SKIPPED, detail={"reason": "tier 1: needs the Isaac app (tier 2)"}))
    assert m.status == "complete"

    m.record(StageResult("inspect", STATUS_SKIPPED, detail={"reason": "assets missing (see fetch_check)"}))
    assert m.status == "partial"

    m.record(StageResult("band_geometry", STATUS_BUDGET, error="band_geometry: peak RSS 9,000 MiB over 8,192 budget"))
    assert m.status == "failed"
    assert "band_geometry" in m.blocking_failure()


def test_manifest_round_trips_through_json(tmp_path):
    m = _manifest()
    m.record(StageResult("inspect", STATUS_OK, seconds=1.5, peak_mib=12.0, key="k1", detail={"triangles": 7}))
    path = m.save(tmp_path / "manifest.json")
    again = Manifest.from_dict(json.loads(path.read_text()))
    assert again.scene == m.scene
    assert again.detail("inspect", "triangles") == 7
    assert again.stage_status("inspect") == STATUS_OK
    assert again.status == "partial"  # the other required stages are absent, so the package is not complete
    assert "validate" in again.missing_required()


def test_compiled_scene_exposes_product_paths_and_refuses_a_non_package(tmp_path):
    m = _manifest()
    for name in REQUIRED_TIER1:
        m.record(StageResult(name, STATUS_OK))
    m.save(tmp_path / "manifest.json")
    (tmp_path / "occupancy.npz").write_bytes(b"grid")
    # A "complete" stage table is NOT enough any more: `usable` is a file check, because a package whose stages stopped
    # early still writes a manifest and a report (the round-D GPU check). So write the loader's files here.
    for name in REQUIRED_FILES:
        (tmp_path / name).write_bytes(b"x")
    package = CompiledScene.open(tmp_path)
    assert package.scene_id == "grscenes:S1_usd"
    assert package.status == "complete"
    assert package.complete
    assert package.usable
    assert package.lidar_proxy == tmp_path / "lidar_proxy.usd"
    assert package.stage_detail("inspect", "triangles") is None
    with pytest.raises(FileNotFoundError):
        CompiledScene.open(tmp_path / "nope")


def test_a_package_missing_a_loader_file_is_not_usable(tmp_path):
    """The regression that reached a GPU session: complete status, no collision proxy."""
    m = _manifest()
    for name in REQUIRED_TIER1:
        m.record(StageResult(name, STATUS_OK))
    m.save(tmp_path / "manifest.json")
    for name in REQUIRED_FILES:
        (tmp_path / name).write_bytes(b"x")
    (tmp_path / "collision_proxy.usd").unlink()
    package = CompiledScene.open(tmp_path)
    # the stage table still says complete; the FILE-based status is what the repo must read
    assert package.manifest["status"] == "complete"
    assert package.status == "incomplete"
    assert not package.complete
    assert not package.usable
    assert package.missing_files == ["collision_proxy.usd"]


def test_compiled_scene_is_not_usable_without_a_grid(tmp_path):
    m = _manifest()
    m.save(tmp_path / "manifest.json")
    assert not CompiledScene.open(tmp_path).usable


def test_canonical_json_is_stable_and_key_sorted():
    assert canonical_json({"b": 1, "a": 2}) == '{"a":2,"b":1}'
