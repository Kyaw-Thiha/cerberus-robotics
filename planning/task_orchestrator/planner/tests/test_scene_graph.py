"""SceneGraph plain-data loader tests."""

from __future__ import annotations

import copy
import json

import pytest

from planning.task_orchestrator.planner.core.scene import (
    SceneGraph,
    SceneGraphError,
    load_scene_graph,
)


def _scene_dict(fixtures_dir):
    return json.loads((fixtures_dir / "scene_kitchen.json").read_text(encoding="utf-8"))


def test_load_scene_fixture(scene):
    assert scene.scene_id == "kitchen"
    assert set(scene.objects) == {"cube", "sponge"}
    assert scene.objects["cube"].category == "cube"
    assert scene.objects["cube"].pose.x == 1.2 and scene.objects["cube"].pose.y == 0.35
    assert scene.objects["cube"].location == "counter"
    assert scene.objects["sponge"].location == "drawer"
    assert scene.containers["drawer"].openable is True
    assert scene.containers["drawer"].open is False
    assert scene.containers["drawer"].contains == ("sponge",)
    assert scene.place_ids() == ("counter", "plate", "table")
    assert "drawer" in scene.known_place_ids()


def test_object_location_inferred_from_container_contains(fixtures_dir):
    data = _scene_dict(fixtures_dir)
    data["objects"]["cube"]["location"] = "counter"
    data["objects"]["sponge"].pop("location")
    scene = SceneGraph.from_dict(data)
    assert scene.objects["sponge"].location == "drawer"


def test_to_dict_roundtrip(scene):
    roundtrip = SceneGraph.from_dict(scene.to_dict())
    assert roundtrip == scene


def test_place_surface_false_parsed(fixtures_dir):
    data = _scene_dict(fixtures_dir)
    data["surfaces"]["shelf"] = {"category": "shelf", "pose": {"x": 0.0, "y": 1.0}, "place_surface": False}
    scene = SceneGraph.from_dict(data)
    assert "shelf" in scene.known_place_ids()
    assert "shelf" not in scene.place_ids()


def _mutations():
    return [
        lambda d: d.pop("scene_id"),
        lambda d: d.__setitem__("schema", "wrong"),
        lambda d: d.__setitem__("extra", 1),
        lambda d: d.__setitem__("objects", []),
        lambda d: d["objects"]["cube"].__setitem__("pose", {"x": 1.0}),
        lambda d: d["objects"]["cube"].__setitem__("pose", {"x": "a", "y": 0.0}),
        lambda d: d["objects"]["cube"].__setitem__("pose", {"x": float("nan"), "y": 0.0}),
        lambda d: d["objects"]["cube"].__setitem__("location", "balcony"),
        lambda d: d["objects"]["cube"].__setitem__("extra", True),
        lambda d: d["containers"]["drawer"].__setitem__("openable", "yes"),
        lambda d: d["containers"]["drawer"].__setitem__("contains", "sponge"),
        lambda d: d["containers"]["drawer"].__setitem__("contains", ["ghost"]),
        lambda d: d["surfaces"]["plate"].__setitem__("place_surface", "yes"),
        lambda d: d["surfaces"]["plate"].__setitem__("pose", {"x": True, "y": 0.0}),
    ]


@pytest.mark.parametrize("mutate", _mutations())
def test_invalid_scene_rejected(fixtures_dir, mutate):
    data = copy.deepcopy(_scene_dict(fixtures_dir))
    mutate(data)
    with pytest.raises(SceneGraphError):
        SceneGraph.from_dict(data)


def test_container_lists_object_twice_rejected(fixtures_dir):
    data = _scene_dict(fixtures_dir)
    data["containers"]["other"] = {
        "category": "drawer", "pose": {"x": 0.0, "y": 0.0}, "openable": True, "open": False, "contains": ["sponge"],
    }
    with pytest.raises(SceneGraphError):
        SceneGraph.from_dict(data)


def test_load_missing_or_malformed_file(tmp_path):
    with pytest.raises(SceneGraphError):
        load_scene_graph(tmp_path / "absent.json")
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    with pytest.raises(SceneGraphError):
        load_scene_graph(bad)
