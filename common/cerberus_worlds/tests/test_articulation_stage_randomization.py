"""Tests for the opt-in articulation-audit compiler stage and the randomization profile stubs."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import yaml

from common.cerberus_worlds.compiler.articulation_audit.schema import (
    STAGE_CPU,
    STAGE_GPU,
    VERDICT_CANDIDATE,
    VERDICT_DRIVE,
    VERDICT_NOT_OPENABLE,
    AuditDocument,
    ObjectAudit,
)
from common.cerberus_worlds.compiler.stages import articulation_audit as stage
from common.cerberus_worlds.compiler.types import Profile

REPO_ROOT = Path(__file__).resolve().parents[3]
RANDOMIZATION = REPO_ROOT / "common" / "cerberus_worlds" / "randomization"


def _enabled_profile(tmp_path: Path, audit_path: Path) -> Profile:
    base = Profile.load()
    data = dict(base.data)
    data["articulation_audit"] = {
        "enabled": True,
        "audit_json": str(audit_path),
        "accept_verdicts": ["openable_by_drive", "openable_by_contact"],
    }
    return Profile(name="test-enabled", data=data, path=base.path)


def _ctx(tmp_path: Path, profile: Profile, scene_folder: Path):
    return SimpleNamespace(
        profile=profile,
        source=SimpleNamespace(folder=scene_folder),
        path=lambda name: tmp_path / name,
        log=lambda _message: None,
    )


def test_default_profile_keeps_articulation_audit_off_and_stage_skips_cleanly(tmp_path):
    profile = Profile.load()
    assert profile.articulation_audit["enabled"] is False
    result = stage.run(_ctx(tmp_path, profile, tmp_path / "scene"))
    assert result["status"] == "skipped"
    assert result["reason"].startswith("opt-in: ")
    assert not (tmp_path / stage.PRODUCT).exists()


def test_enabled_stage_filters_scene_objects_to_audited_openable(tmp_path):
    scene = tmp_path / "scene"
    scene.mkdir()
    (scene / "interactive_obj_list.json").write_text(json.dumps({
        "articulated": ["/Root/objA", "/Root/objB", "/Root/objC", "/Root/objD"],
    }))
    doc = AuditDocument(source_usd="synthetic", object_set="test", objects=[
        ObjectAudit(object_id="/Root/objA", object_kind="door", verdict=VERDICT_DRIVE, stage=STAGE_GPU),
        ObjectAudit(object_id="/Root/objB", object_kind="door", verdict=VERDICT_CANDIDATE, stage=STAGE_CPU),
        ObjectAudit(object_id="/Root/objC", object_kind="door", verdict=VERDICT_NOT_OPENABLE,
                    reason="locked_limits", stage=STAGE_CPU),
    ])
    audit_path = tmp_path / "audit.json"
    audit_path.write_text(json.dumps(doc.to_dict()))
    profile = _enabled_profile(tmp_path, audit_path)
    result = stage.run(_ctx(tmp_path, profile, scene))
    assert result["status"] == "ok"
    assert result["scene_listed_objects"] == 4
    assert result["allowed"] == 1
    assert result["blocked"] == 3
    product = yaml.safe_load((tmp_path / stage.PRODUCT).read_text())
    assert [a["object_path"] for a in product["allowed"]] == ["/Root/objA"]
    blocked = {b["object_path"]: b["reason"] for b in product["blocked"]}
    assert blocked["/Root/objC"] == "locked_limits"
    assert blocked["/Root/objD"] == "not_in_audit"
    assert blocked["/Root/objB"] == "not_checked_on_gpu"


def test_randomization_profiles_exist_and_off_disables_everything():
    profiles = {}
    for name in ("off", "light", "full"):
        path = RANDOMIZATION / f"{name}.yaml"
        assert path.is_file(), path
        profiles[name] = yaml.safe_load(path.read_text())
    for profile in profiles.values():
        assert "physics_events" in profile
        visual = profile["visual"]["replicator"]
        for key in ("pbr_materials", "dome_light_textures", "camera_jitter"):
            assert key in visual, key
    off = profiles["off"]

    def assert_all_disabled(node):
        if isinstance(node, dict):
            if "enabled" in node:
                assert node["enabled"] is False, node
            for value in node.values():
                assert_all_disabled(value)
        elif isinstance(node, list):
            for value in node:
                assert_all_disabled(value)

    assert_all_disabled(off["physics_events"])
    assert_all_disabled(off["visual"])
    assert profiles["full"]["physics_events"]["enabled"] is True
    assert profiles["full"]["visual"]["replicator"]["dome_light_textures"]["enabled"] is True


def test_articulated_ranges_values_are_todo_or_labelled_ours_inferred():
    doc = yaml.safe_load((RANDOMIZATION / "articulated_ranges.yaml").read_text())
    sections = doc["sections"]
    assert set(sections) == {"door", "drawer", "handle"}
    for section in sections.values():
        assert section, "every section must declare its keys"
        for key, entry in section.items():
            assert isinstance(entry, dict), key
            assert "value" in entry and "source" in entry
            if entry["value"] != "TODO_FROM_PAPER_TABLE_3":
                assert entry["source"] == "ours-INFERRED", key
                assert entry.get("reasoning"), key
