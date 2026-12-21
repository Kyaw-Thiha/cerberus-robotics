"""Registry schema, params validation and start-region loading tests (CPU only)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from planning.task_orchestrator.core.skills import (
    REPO_ROOT,
    ParamValidationError,
    PredicateRef,
    RegistryError,
    StartRegionRef,
    load_registry,
    load_start_region,
    validate_params,
    validate_registry_dict,
)

REGISTRY_DIR = Path(__file__).resolve().parents[1]
REAL_REGIONS = REPO_ROOT / "outputs" / "s20_status" / "chain"


def test_default_registry_skills_predicates_and_retries():
    reg = load_registry()
    assert set(reg.names()) == {"navigate", "pick", "place", "articulated_open"}
    assert reg["navigate"].max_retries == 2
    for name in ("pick", "place", "articulated_open"):
        assert reg[name].max_retries == 1
        assert reg[name].timeout_s > 0
    assert reg["pick"].postconditions == (PredicateRef("pick_place_success", "pick_place_strict_v1"),)
    assert reg["place"].postconditions == (PredicateRef("pick_place_success", "pick_place_strict_v1"),)
    assert reg["articulated_open"].postconditions == (
        PredicateRef("articulated_open_success", "articulated_open_strict_v1"),
    )
    assert reg["navigate"].postconditions == (
        PredicateRef("navigation_arrival_success", "navigation_arrival_v1"),
    )
    assert reg["articulated_open"].start_region == StartRegionRef(
        path="outputs/s20_status/chain/skill_start_region_drawer.json",
    )
    assert reg["pick"].start_region is not None
    assert reg["pick"].start_region.loader == "start_region_json"


def test_schema_file_is_present_and_matches_field_names():
    schema = json.loads((REGISTRY_DIR / "skill_registry.schema.json").read_text())
    skill = schema["$defs"]["skill"]
    assert set(skill["required"]) == {
        "name", "params", "preconditions", "postconditions", "start_region",
        "max_retries", "timeout_s", "recoverable_failures",
    }
    assert schema["properties"]["schema"]["const"] == "cerberus.chain.skill_registry/1"


def test_params_schema_requires_object_id_and_target_or_pose():
    reg = load_registry()
    validate_params(reg["navigate"].params, {"target_id": "counter"})
    validate_params(reg["navigate"].params, {"pose": {"x": 1.0, "y": 2.0, "yaw": 0.0}})
    validate_params(reg["pick"].params, {"object_id": "cube", "target_id": "counter"})
    validate_params(reg["pick"].params, {"object_id": "cube", "pose": {"x": 1.0, "y": 2.0}})
    validate_params(reg["articulated_open"].params,
                    {"object_id": "drawer", "target_id": "handle", "action": "open"})

    bad = [
        ("navigate", {}),
        ("navigate", {"pose": {"x": 1.0}}),
        ("navigate", {"target_id": "counter", "extra": 1}),
        ("navigate", {"pose": {"x": "a", "y": 2.0}}),
        ("pick", {"target_id": "counter"}),
        ("pick", {"object_id": "cube"}),
        ("articulated_open", {"object_id": "drawer", "target_id": "handle", "action": "slam"}),
    ]
    for skill, params in bad:
        with pytest.raises(ParamValidationError):
            validate_params(reg[skill].params, params)


@pytest.mark.parametrize("mutate", [
    lambda d: d["skills"]["pick"]["postconditions"][0].pop("version"),
    lambda d: d["skills"]["pick"]["recoverable_failures"].append("exploded"),
    lambda d: d["skills"]["pick"].__setitem__("max_retries", -1),
    lambda d: d["skills"]["pick"].__setitem__("timeout_s", 0),
    lambda d: d["skills"]["pick"].__setitem__("surprise", True),
    lambda d: d["skills"]["pick"].__setitem__("name", "wrong"),
    lambda d: d["skills"]["pick"].__setitem__("params", {"type": "array"}),
    lambda d: d["skills"]["pick"].__setitem__("start_region", {"path": "x.json", "loader": "nope"}),
])
def test_registry_rejects_invalid_entries(mutate):
    data = json.loads((REGISTRY_DIR / "skill_registry.json").read_text())
    mutate(data)
    with pytest.raises(RegistryError):
        validate_registry_dict(data)


def _drawer_payload():
    return {
        "schema": "cerberus.chain.skill_start_region/1",
        "skill": "articulated_open",
        "task": "drawer",
        "single_point": True,
        "n": 1,
        "base_frame": {"root_pos_w_m": [0.0, 0.0, 0.335], "root_quat_w_xyzw": [0.0, 0.0, 0.0, 1.0]},
        "base_to_handle": {
            "bounds": {
                "x_m": [0.4435, 0.4435],
                "y_m": [0.0, 0.0],
                "z_m": [0.3922, 0.3922],
                "yaw_deg": [0.0, 0.0],
            },
            "spread": {"x_m": 0.0, "y_m": 0.0, "z_m": 0.0, "yaw_deg": 0.0},
        },
    }


def _pick_payload():
    return {
        "skill": "pick_place",
        "base_pose": {"xy_m": [1.5, -2.6], "yaw_deg": 0.0},
        "offsets": {
            "x_m": {"mean": -0.2978, "std": 0.0121, "min": -0.3244, "max": -0.2732},
            "y_m": {"mean": -0.1885, "std": 0.0165, "min": -0.2184, "max": -0.1532},
            "yaw_deg": {"mean": 17.1887, "std": 0.0, "min": 17.1887, "max": 17.1887},
        },
        "box_covering_95pct": {
            "x_min": -0.31845, "x_max": -0.27576,
            "y_min": -0.21836, "y_max": -0.15316,
            "width_x_m": 0.04270, "width_y_m": 0.06520,
            "n_covered": 190, "n_total": 200, "coverage": 0.95,
        },
    }


def test_start_region_loader_normalizes_both_file_shapes(tmp_path):
    drawer = tmp_path / "skill_start_region_drawer.json"
    pick = tmp_path / "skill_start_region_pick_place.json"
    drawer.write_text(json.dumps(_drawer_payload()))
    pick.write_text(json.dumps(_pick_payload()))

    region = load_start_region(drawer)
    assert region.skill == "articulated_open" and region.kind == "point" and region.n == 1
    assert region.bounds["x_m"] == pytest.approx((0.4435, 0.4435))
    assert region.bounds["z_m"] == pytest.approx((0.3922, 0.3922))

    region = load_start_region(pick)
    assert region.skill == "pick_place" and region.kind == "distribution" and region.n == 200
    assert region.bounds["x_m"] == pytest.approx((-0.31845, -0.27576))
    assert region.bounds["y_m"] == pytest.approx((-0.21836, -0.15316))
    assert region.bounds["yaw_deg"] == pytest.approx((17.1887, 17.1887))

    with pytest.raises(RegistryError):
        load_start_region(StartRegionRef(path=str(pick), loader="missing_loader"))
    with pytest.raises(RegistryError):
        load_start_region(tmp_path / "absent.json")


@pytest.mark.skipif(
    not (REAL_REGIONS / "skill_start_region_drawer.json").is_file()
    or not (REAL_REGIONS / "skill_start_region_pick_place.json").is_file(),
    reason="outputs/s20_status/chain start-region files are not present",
)
def test_real_start_region_files_load_through_default_registry():
    reg = load_registry()
    drawer = load_start_region(reg["articulated_open"].start_region)
    pick = load_start_region(reg["pick"].start_region)
    assert drawer.skill == "articulated_open" and "x_m" in drawer.bounds
    assert pick.skill == "pick_place" and pick.kind == "distribution"
    assert pick.bounds["x_m"][1] > pick.bounds["x_m"][0]
