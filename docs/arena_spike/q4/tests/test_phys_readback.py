"""Unit tests for the Q4 read-back gate (``q4_readback.verify``).

The point of the gate is the negative half: a knob that is requested but missing, unchanged from the baseline, or off
by more than its tolerance must FAIL. Every test below therefore pairs a passing observed document with the mutations
that must break it.
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
for _p in (REPO, REPO / "docs/arena_spike/q4", REPO / "docs/arena_spike/q3"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import q4_physics as Q
import q4_readback as R

PAD_BOX_SCALE = [0.015, 0.010, 0.018328]
PAD_BOX_TRANSLATE = {"link7": [0.0635, -0.026898, -0.001057], "link8": [0.0635, 0.026898, -0.001057]}


def _material(friction: float, combine: str = "max") -> dict:
    return {"path": "/World/envs/env_0/Robot/material", "static_friction": friction,
            "dynamic_friction": friction, "restitution": 0.0, "combine": combine}


def _pad_box_collider(link: str, thickness: float = 0.010, friction: float = 2.0) -> dict:
    scale = [0.015, thickness, 0.018328]
    translate = [0.0635, (-1 if link == "link7" else 1) * (0.021898 + thickness / 2.0), -0.001057]
    return {"path": f"/World/envs/env_0/Robot/.../{link}/colliders/{link}_pad_box", "type": "Cube",
            "scale": scale, "translate": translate, "active": True, "collision_enabled": True,
            "contact_offset": 0.01, "rest_offset": 0.0, "material": _material(friction),
            "instance_proxy": False}


def _drives(scale: float = 3.0, grip_stiffness: float = 3000.0) -> dict:
    from common.cerberus_description.go2_arx5_spec import ARX5_ACTUATOR_GAINS

    out = {f"arx5_{name}": {"stiffness": [g.stiffness * scale], "damping": [g.damping * scale],
                            "effort": [g.effort_limit]} for name, g in ARX5_ACTUATOR_GAINS.items()}
    out["arx5_gripper"] = {"stiffness": [grip_stiffness], "damping": [100.0], "effort": [150.0]}
    return out


def observed(**over) -> dict:
    doc = {
        "source": "env",
        "robot": {"usd_path": "/workspace/cerberus/data/assets/go2_arx5/go2_arx5_padboxes10.usd",
                  "layer": "/workspace/cerberus/data/assets/go2_arx5/go2_arx5_padboxes10.usd"},
        "asset": {"usd_path": "/workspace/cerberus/data/assets/go2_arx5/go2_arx5_padboxes10.usd",
                  "layer": "/workspace/cerberus/data/assets/go2_arx5/go2_arx5_padboxes10.usd",
                  "md5": "c531fc60c9efea74d05192dbbd3e27b8"},
        "sim": {"dt": 0.005, "decimation": 10, "control_dt": 0.05, "device": "cuda:0",
                "robot_prim": "/World/envs/env_0/Robot",
                "articulation_prims": ["/World/envs/env_0/Geometry/door", "/World/envs/env_0/Robot"],
                "robot_articulation_prims": ["/World/envs/env_0/Robot"],
                "other_articulation_prims": ["/World/envs/env_0/Geometry/door"],
                "articulation_selection": "robot",
                "articulation_prim": "/World/envs/env_0/Robot",
                "scene_solver": {"min_position_iteration_count": 64, "max_position_iteration_count": 64,
                                 "min_velocity_iteration_count": 16, "max_velocity_iteration_count": 16},
                "articulation_solver": {"solver_position_iteration_count": 64,
                                        "solver_velocity_iteration_count": 16},
                "enable_ccd": False, "gpu_dynamics": True},
        "pads": {"link7": {"colliders": [_pad_box_collider("link7")],
                           "hull_paths": [{"path": ".../link7/link7_1", "present": False, "active": None}]},
                 "link8": {"colliders": [_pad_box_collider("link8")],
                           "hull_paths": [{"path": ".../link8/link8_1", "present": False, "active": None}]}},
        "cube": {"path": "/World/envs/env_0/dex_cube", "mass": 0.2, "kinematic": False, "edge_m": 0.048,
                 "colliders": [{"path": "/World/envs/env_0/dex_cube/geometry/mesh", "type": "Mesh",
                                "material": _material(2.0), "collision_enabled": True}]},
        "drives": _drives(),
        "collision_offsets_scope": "finger_colliders",
        "robot_other_colliders": [
            {"path": "/World/envs/env_0/Robot/.../link6/colliders/link6_collision", "type": "Mesh",
             "contact_offset": None, "rest_offset": None},
        ],
        "engine": {},
    }
    doc.update(over)
    return doc


FULL_SPEC = {
    "asset": "padboxes",
    "pad_box_thickness_mm": 10.0,
    "pad_friction": 2.0,
    "cube_friction": 2.0,
    "combine": "max",
    "contact_offset": 0.01,
    "rest_offset": 0.0,
    "drive_stiffness": 3000.0,
    "drive_damping": 100.0,
    "drive_effort": 150.0,
    "arm_drive_scale": 3.0,
    "dt": 0.005,
    "decimation": 10,
    "solver": True,
    "cube_mass": 0.2,
    "cube_edge_m": 0.048,
}


def _names(result: dict) -> set:
    return {row["name"] for row in result["checks"]}


def test_full_spec_passes_against_matching_observed():
    out = Q.verify_physics(FULL_SPEC, observed())
    assert out["ok"], out["failures"]
    assert {"asset", "pad_friction", "cube_friction", "combine", "contact_offset", "rest_offset",
            "drive_stiffness", "drive_damping", "drive_effort", "dt", "decimation", "cube_edge_m",
            "pad_collider_count", "solver_articulation", "solver_scene", "solver_effective",
            "arm_drive_scale", "gripper_not_scaled_with_arm", "cube_mass",
            "pad_box_link7_thickness", "pad_box_link8_thickness",
            "pad_box_link7_inner_face", "pad_box_link8_inner_face",
            "pad_box_link7_no_active_hull", "pad_box_link8_no_active_hull"} <= _names(out)


def test_missing_colliders_fail_every_material_and_offset_check():
    doc = observed()
    doc["pads"] = {"link7": {"colliders": [], "hull_paths": []},
                   "link8": {"colliders": [], "hull_paths": []}}
    out = R.verify(FULL_SPEC, doc)
    assert not out["ok"]
    assert "pad_collider_count" in _names(out)
    failed = {row["name"] for row in out["checks"] if not row["ok"]}
    assert {"pad_friction", "combine", "contact_offset", "rest_offset"} <= failed


def test_pad_material_at_baseline_none_fails():
    doc = observed()
    for link in ("link7", "link8"):
        doc["pads"][link]["colliders"][0]["material"] = None
    out = R.verify({"pad_friction": 2.0, "combine": "max"}, doc)
    assert not out["ok"]
    failed = {row["name"] for row in out["checks"] if not row["ok"]}
    assert {"pad_friction", "combine"} <= failed


def test_friction_off_by_tolerance_fails():
    doc = observed()
    for link in ("link7", "link8"):
        doc["pads"][link]["colliders"][0]["material"] = _material(1.9)
    out = R.verify({"pad_friction": 2.0}, doc)
    assert not out["ok"]
    assert not next(row for row in out["checks"] if row["name"] == "pad_friction")["ok"]


def test_contact_offset_left_at_physx_default_fails():
    doc = observed()
    for link in ("link7", "link8"):
        doc["pads"][link]["colliders"][0]["contact_offset"] = None
        doc["pads"][link]["colliders"][0]["rest_offset"] = None
    out = R.verify({"contact_offset": 0.01, "rest_offset": 0.0}, doc)
    assert not out["ok"]
    failed = {row["name"] for row in out["checks"] if not row["ok"]}
    assert {"contact_offset", "rest_offset"} <= failed


def test_gripper_drive_at_baseline_fails_a_drive_request():
    doc = observed()
    doc["drives"]["arx5_gripper"] = {"stiffness": [1000.0], "damping": [100.0], "effort": [50.0]}
    out = R.verify({"drive_stiffness": 3000.0, "drive_effort": 150.0}, doc)
    assert not out["ok"]
    failed = {row["name"] for row in out["checks"] if not row["ok"]}
    assert {"drive_stiffness", "drive_effort"} <= failed


def test_arm_gains_at_baseline_fail_an_arm_scale_request():
    doc = observed()
    doc["drives"] = _drives(scale=1.0)
    out = R.verify({"arm_drive_scale": 3.0}, doc)
    assert not out["ok"]
    assert not next(row for row in out["checks"] if row["name"] == "arm_drive_scale")["ok"]


def test_arm_gain_missing_one_group_fails():
    doc = observed()
    doc["drives"].pop("arx5_joint4")
    out = R.verify({"arm_drive_scale": 3.0}, doc)
    assert not out["ok"]


def test_gripper_scaled_with_the_arm_fails():
    doc = observed()
    doc["drives"]["arx5_gripper"]["stiffness"] = [3000.0]  # the arm scale leaked onto the gripper
    out = R.verify({"arm_drive_scale": 3.0}, doc)
    failed = {row["name"] for row in out["checks"] if not row["ok"]}
    assert "gripper_not_scaled_with_arm" in failed


def test_rigid_gain_scale_applies_only_to_rung1():
    doc = observed()
    doc["drives"] = _drives(scale=10.0, grip_stiffness=1000.0)
    out = R.verify({"procedure": "rung1_rigid", "rigid_gain_scale": 10.0}, doc)
    assert out["ok"], out["failures"]
    # the same document must fail the plan's default procedure, where the x10 is not requested
    out2 = R.verify({"procedure": "pick_pipeline", "rigid_gain_scale": 10.0}, doc)
    assert not out2["ok"]


def test_solver_at_baseline_fails():
    doc = observed()
    doc["sim"]["articulation_solver"] = {"solver_position_iteration_count": 4,
                                         "solver_velocity_iteration_count": 0}
    doc["sim"]["scene_solver"] = {"min_position_iteration_count": 1, "max_position_iteration_count": 255,
                                 "min_velocity_iteration_count": 0, "max_velocity_iteration_count": 255}
    out = R.verify({"solver": True}, doc)
    assert not out["ok"]
    failed = {row["name"] for row in out["checks"] if not row["ok"]}
    assert {"solver_articulation", "solver_scene", "solver_effective"} <= failed


def test_solver_effective_clamp_is_computed_not_assumed():
    doc = observed()
    # root still 4/0, scene clamps to 64/16: the effective value is right but the root request was not applied
    doc["sim"]["articulation_solver"] = {"solver_position_iteration_count": 4,
                                         "solver_velocity_iteration_count": 0}
    out = R.verify({"solver": True}, doc)
    rows = {row["name"]: row for row in out["checks"]}
    assert rows["solver_effective"]["observed"] == {"position": 64, "velocity": 16}
    assert not rows["solver_articulation"]["ok"]


def test_solver_missing_everywhere_fails():
    doc = observed()
    doc["sim"].pop("scene_solver")
    doc["sim"].pop("articulation_solver")
    out = R.verify({"solver": True}, doc)
    assert not out["ok"]


def test_ccd_unavailable_on_gpu_is_a_failure_with_a_reason():
    out = R.verify({"ccd": True}, observed())
    assert not out["ok"]
    row = next(row for row in out["checks"] if row["name"] == "ccd")
    assert "ccd_unsupported_on_gpu" in (row.get("detail") or "")
    assert any(row["name"] == "ccd_gpu" for row in out["checks"])


def test_ccd_true_when_observed_true_passes():
    doc = observed()
    doc["sim"]["enable_ccd"] = True
    doc["sim"]["gpu_dynamics"] = False
    out = R.verify({"ccd": True}, doc)
    assert out["ok"], out["failures"]


def test_solver_gate_accepts_the_robot_root_with_a_door_beside_it():
    doc = observed()
    out = R.verify({"solver": True}, doc)
    assert out["ok"], out["failures"]
    row = next(row for row in out["checks"] if row["name"] == "solver_articulation_root")
    assert row["ok"] is True
    assert row["observed"]["all"][0].endswith("/door")  # the door IS in the stage; it just is not the gate's target


def test_solver_gate_fails_when_no_root_belongs_to_the_robot():
    doc = observed()
    doc["sim"]["articulation_selection"] = "no_robot_root"
    doc["sim"]["robot_articulation_prims"] = []
    doc["sim"]["articulation_solver"] = {}
    out = R.verify({"solver": True}, doc)
    assert not out["ok"]
    failed = {row["name"] for row in out["checks"] if not row["ok"]}
    assert {"solver_articulation_root", "solver_articulation"} <= failed


def test_solver_gate_fails_with_two_robot_roots():
    doc = observed()
    doc["sim"]["articulation_selection"] = "multiple_robot_roots"
    doc["sim"]["robot_articulation_prims"] = ["/World/envs/env_0/Robot", "/World/envs/env_0/Robot/go2_arx5"]
    out = R.verify({"solver": True}, doc)
    failed = {row["name"] for row in out["checks"] if not row["ok"]}
    assert "solver_articulation_root" in failed


def test_non_finger_collider_carrying_the_requested_offset_fails():
    """H3: a whole-robot fallback puts 0.01 on the feet; the pads still match, so only this check catches it."""
    doc = observed()
    doc["robot_other_colliders"][0]["contact_offset"] = 0.01
    out = R.verify({"contact_offset": 0.01, "rest_offset": 0.0}, doc)
    assert not out["ok"]
    row = next(row for row in out["checks"] if row["name"] == "collision_offsets_scope")
    assert row["ok"] is False
    assert row["observed"]["offenders"]


def test_missing_non_finger_census_fails_an_offset_request():
    doc = observed()
    doc.pop("robot_other_colliders")
    out = R.verify({"contact_offset": 0.01}, doc)
    assert not out["ok"]
    assert not next(row for row in out["checks"] if row["name"] == "collision_offsets_scope")["ok"]


def test_runner_recorded_whole_robot_scope_fails():
    doc = observed()
    doc["collision_offsets_scope"] = "all_robot_colliders"
    out = R.verify({"contact_offset": 0.01}, doc)
    assert not out["ok"]
    assert not next(row for row in out["checks"] if row["name"] == "collision_offsets_scope")["ok"]


def test_offset_requests_do_not_add_a_scope_check_when_not_asked():
    doc = observed()
    doc.pop("robot_other_colliders")
    out = R.verify({"cube_mass": 0.2}, doc)
    assert out["ok"], out["failures"]
    assert "collision_offsets_scope" not in {row["name"] for row in out["checks"]}


def test_pad_box_thickness_five_mm_fails_a_ten_mm_request():
    doc = observed()
    for link in ("link7", "link8"):
        doc["pads"][link]["colliders"] = [_pad_box_collider(link, thickness=0.005)]
    out = Q.verify_physics({"asset": "padboxes", "pad_box_thickness_mm": 10.0}, doc)
    assert not out["ok"]
    failed = {row["name"] for row in out["checks"] if not row["ok"]}
    assert {"pad_box_link7_thickness", "pad_box_link8_thickness"} <= failed


def test_pad_box_inner_face_can_come_from_the_parent_translate():
    doc = observed()
    for link in ("link7", "link8"):
        box = doc["pads"][link]["colliders"][0]
        box["parent_translate"] = box.pop("translate")  # split authoring: pose lives on the parent xform
        box["translate"] = None
    out = Q.verify_physics({"asset": "padboxes", "pad_box_thickness_mm": 10.0}, doc)
    assert out["ok"], out["failures"]


def test_pad_box_inner_face_shifted_fails():
    doc = observed()
    doc["pads"]["link7"]["colliders"][0]["translate"][1] += 0.004  # box pulled 4 mm off the pad face
    out = Q.verify_physics({"asset": "padboxes", "pad_box_thickness_mm": 10.0}, doc)
    failed = {row["name"] for row in out["checks"] if not row["ok"]}
    assert "pad_box_link7_inner_face" in failed


def test_pad_box_with_an_active_hull_fails():
    doc = observed()
    doc["pads"]["link7"]["colliders"].append(
        {"path": ".../link7/link7_1/link7", "type": "Mesh", "scale": None, "translate": None,
         "active": True, "material": None, "contact_offset": None, "rest_offset": None})
    out = Q.verify_physics({"asset": "padboxes", "pad_box_thickness_mm": 10.0}, doc)
    failed = {row["name"] for row in out["checks"] if not row["ok"]}
    assert "pad_box_link7_no_active_hull" in failed


def test_pad_box_hull_present_and_active_fails_by_path():
    doc = observed()
    doc["pads"]["link7"]["hull_paths"] = [{"path": ".../link7/link7_1", "present": True, "active": True}]
    out = Q.verify_physics({"asset": "padboxes", "pad_box_thickness_mm": 10.0}, doc)
    failed = {row["name"] for row in out["checks"] if not row["ok"]}
    assert "pad_box_link7_hull_inactive_by_path" in failed


def test_asset_basename_mismatch_fails():
    doc = observed()
    doc["asset"] = {"usd_path": "/workspace/.../go2_arx5_padboxes.usd",
                    "layer": "/workspace/.../go2_arx5_padboxes.usd"}
    out = Q.verify_physics({"asset": "padboxes", "pad_box_thickness_mm": 10.0}, doc)
    assert not out["ok"]
    row = next(row for row in out["checks"] if row["name"] == "asset_loaded")
    assert "go2_arx5_padboxes10.usd" == row["requested"]


def test_missing_asset_file_fails():
    doc = observed()
    doc["asset"] = {"missing": "/nowhere/go2_arx5_padboxes10.usd"}
    out = Q.verify_physics({"asset": "padboxes", "pad_box_thickness_mm": 10.0}, doc)
    assert not out["ok"]


def test_cube_mass_off_by_tolerance_fails():
    doc = observed()
    doc["cube"]["mass"] = 0.25
    out = R.verify({"cube_mass": 0.2}, doc)
    assert not out["ok"]


def test_engine_material_values_are_checked_when_present():
    # get_material_properties rows are [static, dynamic, restitution] per body.
    doc = observed()
    doc["engine"] = {"pad_friction": {"values": [1.0, 1.0, 0.0]},
                     "cube_friction": {"values": [2.0, 2.0, 0.0]}}
    out = R.verify({"pad_friction": 2.0, "cube_friction": 2.0}, doc)
    failed = {row["name"] for row in out["checks"] if not row["ok"]}
    assert "engine_pad_friction" in failed
    assert "engine_cube_friction" not in failed


def test_engine_material_ignores_restitution():
    """L2: a correct friction pair with a non-zero restitution must pass (restitution is not friction)."""
    doc = observed()
    doc["engine"] = {"pad_friction": {"values": [2.0, 2.0, 0.6]},
                     "cube_friction": {"values": [2.0, 2.0, 0.3]}}
    out = R.verify({"pad_friction": 2.0, "cube_friction": 2.0}, doc)
    assert out["ok"], out["failures"]


def test_engine_material_dynamic_column_mismatch_fails():
    doc = observed()
    doc["engine"] = {"pad_friction": {"values": [2.0, 1.0, 0.0]}}
    out = R.verify({"pad_friction": 2.0}, doc)
    failed = {row["name"] for row in out["checks"] if not row["ok"]}
    assert "engine_pad_friction" in failed


def test_engine_material_uninterpretable_shape_fails():
    doc = observed()
    doc["engine"] = {"pad_friction": {"values": [2.0, 2.0]}}
    out = R.verify({"pad_friction": 2.0}, doc)
    row = next(row for row in out["checks"] if row["name"] == "engine_pad_friction")
    assert not row["ok"]
    assert "cannot interpret" in (row.get("detail") or "")


def test_engine_material_unavailable_is_informational_not_a_pass_of_the_knob():
    doc = observed()
    doc["engine"] = {"pad_friction": {"error": "no get_material_properties on the PhysX view"}}
    out = R.verify({"pad_friction": 2.0}, doc)
    assert out["ok"], out["failures"]  # the USD attribute check still runs
    row = next(row for row in out["checks"] if row["name"] == "engine_pad_friction")
    assert row["ok"] and "USD attribute" in row["detail"]


def test_verify_result_shape_matches_the_contract():
    out = R.verify(FULL_SPEC, observed())
    assert set(out) >= {"ok", "checks", "failures"}
    for row in out["checks"]:
        assert set(row) >= {"name", "ok", "requested", "observed"}


def test_result_is_a_pure_function_of_its_inputs():
    doc = observed()
    before = copy.deepcopy(doc)
    R.verify(FULL_SPEC, doc)
    assert doc == before


def test_nothing_requested_is_a_failure_not_a_pass():
    out = R.verify({}, observed())
    assert not out["ok"]
    assert "nothing was requested" in out["failures"][0]
