"""CPU tests for the policy_camera.yaml loader and candidate prim paths."""

from __future__ import annotations

import math
import shutil
from pathlib import Path

import pytest
import yaml

from common.cerberus_description.sensors import arm_camera_config as cam


def test_policy_camera_config_is_single_source_and_valid():
    cfg = cam.load_policy_camera_config()
    assert cfg["schema"] == cam.POLICY_CAMERA_SCHEMA
    assert cfg["selected"] == "pi_wide_link6"
    assert set(cfg["camera_candidates"]) == {"d435", "d405", "pi_wide", "pi_wide_link6"}
    assert set(cfg["look_poses"]) == {"drawer", "pick", "place", "floor_pick"}
    for name, values in cfg["look_poses"].items():
        assert len(values) == 6, name
        assert values[0] == values[4] == values[5] == 0.0
        assert values[1:4] == [1.42, 1.96, -1.42]
    for name, entry in cfg["camera_candidates"].items():
        optics = entry["optics"]
        assert optics["focal_length"] == 24.0
        assert optics["clipping_range"][0] == entry["min_distance_m"] if "min_distance_m" in entry else isinstance(optics["clipping_range"], list)
        half = math.atan(float(optics["horizontal_aperture"]) / (2.0 * float(optics["focal_length"])))
        assert 2.0 * math.degrees(half) == pytest.approx(entry["field_of_view_deg"][0], abs=0.02)
        assert len(entry["housing_size_m"]) == 3
        assert float(entry["mass_kg"]) > 0
        assert str(entry["data_sheet_url"]).startswith("http")
    bounds = {name: e["parent_link"] for name, e in cfg["camera_candidates"].items()}
    assert bounds == {"d435": "link6", "d405": "link5", "pi_wide": "link5", "pi_wide_link6": "link6"}
    assert cfg["camera_candidates"]["pi_wide_link6"]["resolution"] == 384


def test_candidate_prim_paths_follow_parent_link():
    cfg = cam.load_policy_camera_config()
    for name, entry in cfg["camera_candidates"].items():
        spec = cam.policy_camera_tiled_spec(name, config=cfg, data_types=("rgb", "depth"))
        assert spec["prim_path"] == cam.arm_link_prim_path(entry["parent_link"]) + f"/candidate_{name}"
        assert spec["parent_link"] == entry["parent_link"]
        assert spec["height"] == spec["width"] == entry["resolution"]
        assert spec["focal_length"] == entry["optics"]["focal_length"]
    assert "/link6/candidate_d435" in cam.policy_camera_tiled_spec("d435", config=cfg)["prim_path"]
    assert "/link5/candidate_d435" not in cam.policy_camera_tiled_spec("d435", config=cfg)["prim_path"]


def test_candidate_specs_contain_all_named_cameras():
    specs = cam.candidate_camera_specs(config=cam.load_policy_camera_config())
    assert set(specs) == {"d435", "d405", "pi_wide", "pi_wide_link6"}
    assert all(spec["data_types"] == ["rgb", "depth"] for spec in specs.values())
    assert cam.arm_link_prim_path("base_link") == cam.ROBOT_PRIM_PATH + "/Geometry/base/base_link"
    with pytest.raises(ValueError, match="ARX5 arm link"):
        cam.arm_link_prim_path("base")


def test_invalid_policy_camera_config_fails_clearly(tmp_path):
    src = Path(cam.POLICY_CAMERA_CONFIG_PATH)
    data = yaml.safe_load(src.read_text())
    bad = tmp_path / "policy_camera.yaml"
    bad.write_text(yaml.safe_dump({**data, "look_poses": {**data["look_poses"], "drawer": [0.0, 1.42, 1.96, -1.42]}}))
    with pytest.raises(ValueError, match="6 joint angles"):
        cam.load_policy_camera_config(bad)
    bad.write_text(yaml.safe_dump({**data, "selected": "missing"}))
    with pytest.raises(ValueError, match="selected"):
        cam.load_policy_camera_config(bad)
    no_schema = dict(data)
    no_schema.pop("schema")
    bad.write_text(yaml.safe_dump(no_schema))
    with pytest.raises(ValueError, match="schema"):
        cam.load_policy_camera_config(bad)
    wrong = yaml.safe_load(src.read_text())
    wrong["camera_candidates"]["d435"]["parent_link"] = "base"
    bad.write_text(yaml.safe_dump(wrong))
    with pytest.raises(ValueError, match="ARX5 arm link"):
        cam.load_policy_camera_config(bad)
