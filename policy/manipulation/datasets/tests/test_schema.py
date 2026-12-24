"""Tests for policy/manipulation/datasets/schema.py (pure python)."""

from __future__ import annotations

import json

import pytest

from policy.manipulation.datasets.schema import (
    DATA_SOURCES,
    REQUIRED_FIELDS,
    DatasetManifest,
    ManifestError,
    load_manifest,
    load_manifest_for_dataset,
    save_manifest,
    validate_manifest,
)


def valid_manifest(**overrides):
    data = {
        "data_source": "scripted",
        "skill": "pick_place",
        "task": "go2_arx5_stack",
        "n_episodes": 10,
        "camera_keys": ["wrist_cam_rgb"],
        "image_shape": [224, 224, 3],
        "fps": 20,
        "action_dim": 7,
        "obs_dim": 70,
        "success_only": True,
        "predicate_version": "pick_place_strict_v1",
        "created_with": "abc1234",
    }
    data.update(overrides)
    return data


def test_data_sources_are_the_five_contracted_sources():
    assert DATA_SOURCES == ("scripted", "rl_teacher", "mimic", "external", "human_teleop")


def test_required_fields_cover_the_manifest_contract():
    for field in (
        "data_source",
        "skill",
        "task",
        "n_episodes",
        "camera_keys",
        "image_shape",
        "fps",
        "action_dim",
        "obs_dim",
        "success_only",
        "predicate_version",
        "created_with",
    ):
        assert field in REQUIRED_FIELDS


def test_valid_manifest_roundtrips():
    data = valid_manifest()
    validate_manifest(data)
    manifest = DatasetManifest.from_dict(data)
    assert manifest.to_dict() == data
    assert manifest.camera_keys == ("wrist_cam_rgb",)


@pytest.mark.parametrize("source", DATA_SOURCES)
def test_all_known_sources_validate(source):
    validate_manifest(valid_manifest(data_source=source))


def test_missing_data_source_is_rejected():
    data = valid_manifest()
    del data["data_source"]
    with pytest.raises(ManifestError, match="missing required field"):
        validate_manifest(data)


@pytest.mark.parametrize("bad_source", ["", None, "unknown", "teleop", 3])
def test_missing_or_unknown_data_source_rejected(bad_source):
    with pytest.raises(ManifestError, match="data_source"):
        validate_manifest(valid_manifest(data_source=bad_source))


def test_missing_any_required_field_is_rejected():
    for field in REQUIRED_FIELDS:
        data = valid_manifest()
        del data[field]
        with pytest.raises(ManifestError, match="missing required field"):
            validate_manifest(data)


@pytest.mark.parametrize(
    "overrides",
    [
        {"n_episodes": 0},
        {"n_episodes": True},
        {"action_dim": -1},
        {"obs_dim": 0},
        {"fps": 0},
        {"fps": "20"},
        {"success_only": "yes"},
        {"skill": ""},
        {"camera_keys": "wrist_rgb"},
        {"camera_keys": ["wrist_rgb"], "image_shape": [224, 224]},
        {"image_shape": [224, 0, 3]},
    ],
)
def test_invalid_field_values_rejected(overrides):
    with pytest.raises(ManifestError):
        validate_manifest(valid_manifest(**overrides))


@pytest.mark.parametrize("legacy_key", ["global_rgb", "global_cam_rgb", "global_cam_depth"])
def test_legacy_global_camera_manifest_is_rejected_clearly(legacy_key):
    with pytest.raises(ManifestError, match="ARM-mounted only"):
        validate_manifest(valid_manifest(camera_keys=["wrist_cam_rgb", legacy_key]))


def test_empty_cameras_allows_empty_image_shape():
    validate_manifest(valid_manifest(camera_keys=[], image_shape=[]))


def test_save_and_load_yaml_and_json(tmp_path):
    manifest = DatasetManifest.from_dict(valid_manifest())
    yaml_path = tmp_path / "manifest.yaml"
    save_manifest(yaml_path, manifest)
    assert load_manifest(yaml_path) == manifest
    json_path = tmp_path / "manifest.json"
    save_manifest(json_path, manifest.to_dict())
    assert json.loads(json_path.read_text())["data_source"] == "scripted"
    assert load_manifest(json_path) == manifest


def test_save_manifest_refuses_invalid(tmp_path):
    bad = valid_manifest()
    del bad["data_source"]
    with pytest.raises(ManifestError):
        save_manifest(tmp_path / "manifest.yaml", bad)
    assert not (tmp_path / "manifest.yaml").exists()


def test_load_manifest_for_dataset_uses_explicit_then_on_disk(tmp_path):
    data = valid_manifest(data_source="mimic")
    manifest = load_manifest_for_dataset("/does/not/exist", manifest=data)
    assert manifest.data_source == "mimic"

    dataset_dir = tmp_path / "ds"
    dataset_dir.mkdir()
    save_manifest(dataset_dir / "manifest.yaml", valid_manifest(data_source="external"))
    assert load_manifest_for_dataset(dataset_dir).data_source == "external"


def test_load_manifest_for_dataset_refuses_when_manifest_missing(tmp_path):
    with pytest.raises(ManifestError, match="no manifest"):
        load_manifest_for_dataset(tmp_path / "nope")
