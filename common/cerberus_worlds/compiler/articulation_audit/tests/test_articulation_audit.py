"""Synthetic-USD tests for the articulation audit (pxr/usd-core only, no Isaac).

Each synthetic stage has a drawer (prismatic), a door (revolute in degrees), a fixed joint, a no-collider object,
a zero-range joint, a locked joint, and handle-fit / handle-too-large cases. Every verdict, normalisation, overlay
plan, GPU-merge promotion and CLI/renderer path is exercised without any real scene data.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from pxr import Sdf, Usd, UsdGeom, UsdPhysics

from common.cerberus_worlds.compiler.articulation_audit import cli
from common.cerberus_worlds.compiler.articulation_audit.assign_missing_physics import (
    plan_overlay,
    write_overlay_plan,
)
from common.cerberus_worlds.compiler.articulation_audit.classify import verdict_for
from common.cerberus_worlds.compiler.articulation_audit.gpu_stage import (
    GPU_RESULT_SCHEMA_VERSION,
    author_isolated_object_usd,
    build_candidates,
    evaluate_limit_attempt,
    merge_gpu_results,
    reference_cabinet_candidate,
    resolve_object_load_plan,
    run_candidate_with_adapter,
    run_gpu_stage,
)
from common.cerberus_worlds.compiler.articulation_audit.opening_direction import (
    count_openable_joints_opening_to_lower,
    opening_direction_counts,
)
from common.cerberus_worlds.compiler.articulation_audit.schema import (
    STAGE_CPU,
    STAGE_GPU,
    STAGE_NOT_RUN,
    VERDICT_CANDIDATE,
    VERDICT_CONTACT,
    VERDICT_DRIVE,
    VERDICT_NOT_OPENABLE,
    AuditDocument,
    JointAudit,
    ObjectAudit,
    validate_document,
)
from common.cerberus_worlds.compiler.articulation_audit.table import (
    render_markdown,
    summarize_documents,
)
from common.cerberus_worlds.compiler.articulation_audit.usd_inspect import (
    gripper_opening,
    inspect_model_file,
    inspect_scene_interaction,
    load_config,
)


def make_stage(
    path: Path,
    *,
    joint_kind: str | None = "prismatic",
    lower: float = 0.0,
    upper: float = 0.4,
    enabled: bool | None = True,
    collider: bool = True,
    mass: bool = True,
    damping: bool = False,
    handle_size: float | None = None,
    handle_translate: tuple[float, float, float] = (0.0, 0.0, 0.15),
    drive: bool = False,
    friction: bool = False,
) -> Path:
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/Root").GetPrim()
    stage.SetDefaultPrim(root)
    static = UsdGeom.Xform.Define(stage, "/Root/Instance/Group_static").GetPrim()
    moving = UsdGeom.Xform.Define(stage, "/Root/Instance/Group_moving").GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(moving)
    body = UsdGeom.Cube.Define(stage, "/Root/Instance/Group_moving/body")
    body.GetSizeAttr().Set(0.2)
    if collider:
        UsdPhysics.CollisionAPI.Apply(body.GetPrim())
    if mass:
        UsdPhysics.MassAPI.Apply(moving).CreateMassAttr().Set(1.5)
    if damping:
        moving.CreateAttribute("physics:linearDamping", Sdf.ValueTypeNames.Float).Set(0.1)
    if handle_size is not None:
        handle = UsdGeom.Cube.Define(stage, "/Root/Instance/Group_moving/handle")
        handle.GetSizeAttr().Set(handle_size)
        handle.AddTranslateOp().Set(handle_translate)
    if joint_kind:
        if joint_kind == "fixed":
            joint = UsdPhysics.FixedJoint.Define(stage, "/Root/Instance/Constraint_moving")
        elif joint_kind == "revolute":
            joint = UsdPhysics.RevoluteJoint.Define(stage, "/Root/Instance/Constraint_moving")
            joint.CreateAxisAttr("Z")
            joint.CreateLowerLimitAttr(lower)
            joint.CreateUpperLimitAttr(upper)
        else:
            joint = UsdPhysics.PrismaticJoint.Define(stage, "/Root/Instance/Constraint_moving")
            joint.CreateAxisAttr("X")
            joint.CreateLowerLimitAttr(lower)
            joint.CreateUpperLimitAttr(upper)
        joint.CreateBody0Rel().SetTargets([Sdf.Path("/Root/Instance/Group_static")])
        joint.CreateBody1Rel().SetTargets([Sdf.Path("/Root/Instance/Group_moving")])
        joint.CreateJointEnabledAttr(bool(enabled if enabled is not None else True))
        if drive:
            drive_api = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "linear")
            drive_api.CreateTypeAttr("force")
            drive_api.CreateStiffnessAttr(12.0)
            drive_api.CreateDampingAttr(0.5)
            drive_api.CreateMaxForceAttr(7.0)
        if friction:
            joint.GetPrim().CreateAttribute(
                "physics:jointFriction", Sdf.ValueTypeNames.Float
            ).Set(0.25)
    stage.GetRootLayer().Save()
    del stage
    return path


def _inspect(tmp_path: Path, name: str, **kwargs):
    path = make_stage(tmp_path / f"{name}.usda", **kwargs)
    obj, _logs = inspect_model_file(path, cfg=load_config())
    return path, obj


def make_proxy_stage(
    path: Path,
    *,
    joint_kind: str = "prismatic",
    axis: str = "X",
    parts: tuple[tuple[str, tuple[float, float, float], tuple[float, float, float]], ...] = (
        ("body", (0.2, 0.2, 0.2), (0.0, 0.0, 0.0)),
        ("SM_00", (0.02, 0.02, 0.02), (0.15, 0.0, 0.0)),
    ),
    moving_translate: tuple[float, float, float] | None = None,
) -> Path:
    """Synthetic model with generic SM_xx sub-meshes (no handle-token prim name) for the geometry proxy."""
    from pxr import Gf

    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/Root").GetPrim()
    stage.SetDefaultPrim(root)
    UsdGeom.Xform.Define(stage, "/Root/Instance/Group_static")
    moving = UsdGeom.Xform.Define(stage, "/Root/Instance/Group_moving").GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(moving)
    if moving_translate is not None:
        UsdGeom.Xformable(moving).AddTranslateOp().Set(Gf.Vec3d(*moving_translate))
    for index, (name, size, pos) in enumerate(parts):
        cube = UsdGeom.Cube.Define(stage, f"/Root/Instance/Group_moving/{name}")
        cube.GetSizeAttr().Set(1.0)
        cube.AddTranslateOp().Set(Gf.Vec3d(*pos))
        cube.AddScaleOp().Set(Gf.Vec3f(*size))
        if index == 0:
            UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    UsdPhysics.MassAPI.Apply(moving).CreateMassAttr().Set(1.0)
    if joint_kind == "revolute":
        joint = UsdPhysics.RevoluteJoint.Define(stage, "/Root/Instance/Constraint_moving")
        joint.CreateLowerLimitAttr(0.0)
        joint.CreateUpperLimitAttr(90.0)
    else:
        joint = UsdPhysics.PrismaticJoint.Define(stage, "/Root/Instance/Constraint_moving")
        joint.CreateLowerLimitAttr(0.0)
        joint.CreateUpperLimitAttr(0.4)
    joint.CreateAxisAttr(axis)
    joint.CreateBody0Rel().SetTargets([Sdf.Path("/Root/Instance/Group_static")])
    joint.CreateBody1Rel().SetTargets([Sdf.Path("/Root/Instance/Group_moving")])
    joint.CreateJointEnabledAttr(True)
    stage.GetRootLayer().Save()
    del stage
    return path


# ---------------------------------------------------------------------------------------------------------
# synthetic verdicts
# ---------------------------------------------------------------------------------------------------------
def test_prismatic_drawer_is_candidate_with_normalised_metre_limits(tmp_path):
    _, obj = _inspect(tmp_path, "drawer", joint_kind="prismatic", lower=0.0, upper=0.4,
                      handle_size=0.02, drive=True, friction=True)
    assert obj.verdict == VERDICT_CANDIDATE, obj.all_reasons
    assert obj.reason is None
    joint = obj.joints[0]
    assert joint.joint_type == "prismatic"
    assert joint.raw_units == "stage_units"
    assert joint.normalized_units == "metres"
    assert joint.lower == pytest.approx(0.0)
    assert joint.upper == pytest.approx(0.4)
    assert joint.range == pytest.approx(0.4)
    assert joint.joint_enabled is True
    assert joint.drive["present"] is True
    assert joint.drive["type"] == "force"
    assert joint.drive["stiffness"] == pytest.approx(12.0)
    assert joint.drive["damping"] == pytest.approx(0.5)
    assert joint.drive["max_force"] == pytest.approx(7.0)
    assert joint.friction["present"] is True
    assert joint.friction["attrs"]["physics:jointFriction"] == pytest.approx(0.25)
    assert joint.moving_link == "/Root/Instance/Group_moving"
    assert joint.moving_link_source == "joint_body_relation"
    assert joint.handle is not None and joint.handle.fits_gripper is True
    assert obj.mass_present is True
    assert obj.colliders == 1


def test_revolute_door_limits_are_degrees_raw_and_radians_normalised(tmp_path):
    _, obj = _inspect(tmp_path, "door", joint_kind="revolute", lower=0.0, upper=90.0,
                      handle_size=0.02)
    assert obj.verdict == VERDICT_CANDIDATE
    joint = obj.joints[0]
    assert joint.joint_type == "revolute"
    assert joint.raw_units == "degrees"
    assert joint.normalized_units == "radians"
    assert joint.lower_raw == pytest.approx(0.0)
    assert joint.upper_raw == pytest.approx(90.0)
    assert joint.upper == pytest.approx(1.570796, abs=1e-5)
    assert joint.range == pytest.approx(1.570796, abs=1e-5)


def test_fixed_joint_is_not_openable_fixed_joint(tmp_path):
    _, obj = _inspect(tmp_path, "fixed", joint_kind="fixed")
    assert obj.verdict == VERDICT_NOT_OPENABLE
    assert obj.reason == "fixed_joint"


def test_no_collider_in_model_file_reports_collider_missing_in_model_file(tmp_path):
    _, obj = _inspect(tmp_path, "nocollider", joint_kind="prismatic", collider=False)
    assert obj.verdict == VERDICT_NOT_OPENABLE
    assert obj.reason == "collider_missing_in_model_file"


def test_zero_range_joint_is_not_openable_zero_range(tmp_path):
    _, obj = _inspect(tmp_path, "zerorange", joint_kind="prismatic", lower=0.0, upper=0.0)
    assert obj.verdict == VERDICT_NOT_OPENABLE
    assert obj.reason == "zero_range"


def test_disabled_joint_with_real_range_is_candidate_needs_enable(tmp_path):
    _, obj = _inspect(tmp_path, "disabled_drawer", joint_kind="prismatic", lower=0.0, upper=0.4,
                      enabled=False, handle_size=0.02)
    assert obj.verdict == VERDICT_CANDIDATE, obj.all_reasons
    assert obj.reason is None
    assert obj.needs_enable is True
    assert "joint_disabled_in_asset" in obj.all_reasons
    assert "locked_limits" not in obj.all_reasons
    assert obj.joints[0].joint_enabled is False


def test_disabled_revolute_door_0_to_90_is_candidate_needs_enable(tmp_path):
    _, obj = _inspect(tmp_path, "disabled_door", joint_kind="revolute", lower=0.0, upper=90.0,
                      enabled=False, handle_size=0.02)
    assert obj.verdict == VERDICT_CANDIDATE, obj.all_reasons
    assert obj.needs_enable is True
    assert obj.all_reasons == ["joint_disabled_in_asset"]
    assert obj.joints[0].joint_enabled is False
    assert obj.joints[0].range == pytest.approx(1.570796, abs=1e-5)


def test_below_min_range_is_not_openable_locked_limits(tmp_path):
    _, obj = _inspect(tmp_path, "tiny_range", joint_kind="prismatic", lower=0.0, upper=0.005,
                      enabled=True)
    assert obj.verdict == VERDICT_NOT_OPENABLE
    assert obj.reason == "locked_limits"


def test_handle_too_large_is_not_openable_handle_too_large(tmp_path):
    _, obj = _inspect(tmp_path, "big_handle", joint_kind="prismatic", handle_size=0.2)
    assert obj.joints[0].handle is not None
    assert obj.joints[0].handle.fits_gripper is False
    assert obj.verdict == VERDICT_NOT_OPENABLE
    assert obj.reason == "handle_too_large"


def test_no_joint_is_not_openable_no_joint(tmp_path):
    _, obj = _inspect(tmp_path, "nojoint", joint_kind=None)
    assert obj.verdict == VERDICT_NOT_OPENABLE
    assert obj.reason == "no_joint"
    assert "no_collider" not in obj.all_reasons
    assert "collider_missing_in_model_file" not in obj.all_reasons


def test_gripper_opening_comes_from_embodiment_spec():
    record = gripper_opening(load_config())
    assert record["status"] == "known"
    assert record["max_opening_m"] == pytest.approx(0.088)
    assert record["margin_m"] == pytest.approx(0.005)


def test_thresholds_are_in_config_not_code():
    cfg = load_config()
    assert cfg["thresholds"]["min_range_revolute_deg"] > 0
    assert cfg["thresholds"]["min_range_prismatic_m"] > 0
    assert cfg["gripper"]["margin_m"] >= 0
    assert cfg["handle"]["tokens"] == ["handle", "knob", "pull"]
    assert 0.0 < cfg["gpu"]["stall_fraction"] < 1.0


def test_classify_unknown_limits_as_locked():
    joint = JointAudit(prim_path="/j", joint_type="prismatic", range=None, joint_enabled=True)
    verdict, reason, reasons, needs_enable = verdict_for(
        [joint], colliders=1, thresholds=load_config()["thresholds"]
    )
    assert verdict == VERDICT_NOT_OPENABLE
    assert reason == "locked_limits"
    assert reasons == ["locked_limits"]
    assert needs_enable is False


# ---------------------------------------------------------------------------------------------------------
# scene interaction resolution (resolved + unresolved)
# ---------------------------------------------------------------------------------------------------------
def _make_composed_scene(tmp_path, *, scene_name: str, enabled: bool = True):
    scene = tmp_path / "home" / "scenes" / scene_name
    scene.mkdir(parents=True)
    model_path = make_stage(scene / "model_door.usda", joint_kind="revolute", lower=0.0, upper=90.0,
                            enabled=enabled, handle_size=0.02)
    object_path = "/Root/Meshes/BaseAnimation/door/model_abcdef0123456789_0"
    missing_path = "/Root/Meshes/BaseAnimation/door/model_ffffffffffffffff_0"
    interaction = Usd.Stage.CreateNew(str(scene / "start_result_interaction.usd"))
    UsdGeom.SetStageMetersPerUnit(interaction, 1.0)
    root = UsdGeom.Xform.Define(interaction, "/Root").GetPrim()
    interaction.SetDefaultPrim(root)
    obj = UsdGeom.Xform.Define(interaction, object_path).GetPrim()
    obj.GetReferences().AddReference(f"./{model_path.name}")
    missing = UsdGeom.Xform.Define(interaction, missing_path).GetPrim()
    missing.GetReferences().AddReference("./missing_model.usda")
    interaction.GetRootLayer().Save()
    (scene / "interactive_obj_list.json").write_text(json.dumps({
        "articulated": [object_path, missing_path],
    }))
    doc = inspect_scene_interaction(scene / "start_result_interaction.usd", cfg=load_config())
    return doc.objects


def test_composed_scene_resolves_model_and_marks_missing_references(tmp_path):
    objects = _make_composed_scene(tmp_path, scene_name="SYNTH_usd", enabled=True)
    assert len(objects) == 2
    resolved, missing = objects
    assert resolved.verdict == VERDICT_CANDIDATE
    assert resolved.joints[0].joint_type == "revolute"
    assert resolved.joints[0].joint_enabled is True
    assert resolved.colliders >= 1
    assert resolved.rigid_bodies >= 1
    assert resolved.needs_enable is False
    assert missing.verdict == VERDICT_NOT_OPENABLE
    assert missing.reason == "unresolved_references"


def test_composed_scene_disabled_joint_is_candidate_needs_enable(tmp_path):
    objects = _make_composed_scene(tmp_path, scene_name="SYNTH_disabled_usd", enabled=False)
    resolved, missing = objects
    assert resolved.verdict == VERDICT_CANDIDATE
    assert resolved.needs_enable is True
    assert resolved.joints[0].joint_enabled is False
    assert resolved.colliders >= 1
    assert "joint_disabled_in_asset" in resolved.all_reasons
    assert "locked_limits" not in resolved.all_reasons
    assert missing.reason == "unresolved_references"


# ---------------------------------------------------------------------------------------------------------
# schema / JSON contract
# ---------------------------------------------------------------------------------------------------------
def test_document_validates_against_schema_contract(tmp_path):
    path = make_stage(tmp_path / "schema.usda", joint_kind="prismatic", handle_size=0.02)
    doc = inspect_model_file(path, cfg=load_config())[0]
    from common.cerberus_worlds.compiler.articulation_audit.usd_inspect import utc_now

    document = AuditDocument(source_usd=str(path), generated_utc=utc_now(), objects=[doc])
    data = document.to_dict()
    assert validate_document(data) == []
    bad = json.loads(json.dumps(data))
    bad["objects"][0]["verdict"] = "made_up"
    bad["objects"][0]["reason"] = "made_up"
    errors = validate_document(bad)
    assert any("verdict" in e for e in errors)
    assert any("reason" in e for e in errors)
    bad_direction = json.loads(json.dumps(data))
    bad_direction["objects"][0]["joints"][0]["opening_direction"] = "sideways"
    assert any("opening_direction" in e for e in validate_document(bad_direction))


# ---------------------------------------------------------------------------------------------------------
# INFERRED handle proxy (moving-link geometry, no handle-name tokens)
# ---------------------------------------------------------------------------------------------------------
def test_handle_proxy_finds_protruding_graspable_submesh(tmp_path):
    path = make_proxy_stage(tmp_path / "proxy_fits.usda")
    obj, logs = inspect_model_file(path, cfg=load_config())
    assert obj.verdict == VERDICT_CANDIDATE
    joint = obj.joints[0]
    assert joint.handle_proxy_status == "protruding_graspable"
    handle = joint.handle
    assert handle is not None
    assert handle.source == "protruding_submesh_proxy"
    assert handle.label == "INFERRED proxy"
    assert handle.tokens_matched == []
    assert handle.prim_path.endswith("/SM_00")
    assert handle.grasp_dimension_m == pytest.approx(0.02)
    assert handle.fits_gripper is True
    assert handle.protrusion_m == pytest.approx(0.06, abs=1e-6)
    assert handle.moving_link_extent_along_pull_m == pytest.approx(0.26, abs=1e-6)
    assert handle.pull_direction_world == pytest.approx([1.0, 0.0, 0.0])
    assert handle.protruding_submesh_count == 1
    assert joint.moving_link_extent_along_pull_m == pytest.approx(0.26, abs=1e-6)
    assert joint.pull_direction_world == pytest.approx([1.0, 0.0, 0.0])
    proxy_logs = [row for row in logs if row.get("rule") == "handle_proxy"]
    assert len(proxy_logs) == 1
    assert proxy_logs[0]["label"] == "INFERRED proxy"
    assert proxy_logs[0]["status"] == "protruding_graspable"
    summary = summarize_documents([AuditDocument(source_usd=str(path), objects=[obj])])
    hp = summary["objects_sets"]["unlabelled"]["handle_proxy"]
    assert hp["evaluated"] == 1
    assert hp["graspable"] == 1
    assert hp["candidate_joints"] == 1
    assert hp["candidate_graspable"] == 1
    assert hp["candidate_none"] == 0


def test_handle_proxy_too_large_is_labelled_but_does_not_change_verdict(tmp_path):
    path = make_proxy_stage(
        tmp_path / "proxy_big.usda",
        parts=(
            ("body", (0.2, 0.2, 0.2), (0.0, 0.0, 0.0)),
            ("SM_00", (0.1, 0.1, 0.1), (0.25, 0.0, 0.0)),
        ),
    )
    obj, _ = inspect_model_file(path, cfg=load_config())
    joint = obj.joints[0]
    assert joint.handle_proxy_status == "protruding_too_large"
    assert joint.handle is not None
    assert joint.handle.source == "protruding_submesh_proxy"
    assert joint.handle.grasp_dimension_m == pytest.approx(0.1)
    assert joint.handle.fits_gripper is False
    # The INFERRED proxy is reported, not used to gate the CPU verdict (firm name-token handles still gate).
    assert obj.verdict == VERDICT_CANDIDATE


def test_handle_proxy_no_protruding_part(tmp_path):
    path = make_proxy_stage(
        tmp_path / "proxy_none.usda",
        parts=(("body", (0.2, 0.2, 0.2), (0.0, 0.0, 0.0)),),
    )
    obj, _ = inspect_model_file(path, cfg=load_config())
    joint = obj.joints[0]
    assert joint.handle is None
    assert joint.handle_proxy_status == "no_protruding_part"
    assert joint.moving_link_extent_along_pull_m == pytest.approx(0.2)
    assert joint.pull_direction_world == pytest.approx([1.0, 0.0, 0.0])
    summary = summarize_documents([AuditDocument(source_usd=str(path), objects=[obj])])
    hp = summary["objects_sets"]["unlabelled"]["handle_proxy"]
    assert hp["none"] == 1
    assert hp["candidate_none"] == 1
    assert hp["candidate_graspable"] == 0


def test_handle_proxy_revolute_rejects_part_near_hinge_axis(tmp_path):
    # Door panel 0.4 (X) x 0.05 (Y thickness) x 1.0 (Z height) centred at x=0.2; hinge axis Z at x=0.
    # A small part near the hinge axis (x=0.02) is a hinge; one far away (x=0.35) is the handle.
    path = make_proxy_stage(
        tmp_path / "proxy_door.usda",
        joint_kind="revolute",
        axis="Z",
        parts=(
            ("body", (0.4, 0.05, 1.0), (0.2, 0.0, 0.5)),
            ("SM_01", (0.01, 0.08, 0.14), (0.02, 0.0, 0.5)),
            ("SM_02", (0.012, 0.08, 0.05), (0.35, 0.0, 0.6)),
        ),
    )
    obj, _ = inspect_model_file(path, cfg=load_config())
    joint = obj.joints[0]
    assert joint.handle_proxy_status == "protruding_graspable"
    assert joint.handle is not None
    assert joint.handle.prim_path.endswith("/SM_02")
    assert joint.pull_direction_world == pytest.approx([0.0, 1.0, 0.0])
    assert joint.handle.grasp_dimension_m == pytest.approx(0.012)


def test_handle_proxy_config_thresholds_present():
    cfg = load_config()
    hp = cfg["handle_proxy"]
    assert hp["label"] == "INFERRED proxy"
    assert 0.0 < hp["body_min_dimension_fraction"] < 1.0
    assert hp["min_protrusion_m"] > 0.0
    assert hp["hinge_min_distance_m"] > 0.0
    assert hp["hinge_min_distance_fraction"] > 0.0


# ---------------------------------------------------------------------------------------------------------
# overlay plan
# ---------------------------------------------------------------------------------------------------------
def test_overlay_plan_assigns_labelled_mass_and_damping_without_touching_source(tmp_path):
    path = make_stage(tmp_path / "nomass.usda", joint_kind="prismatic", mass=False, damping=False)
    before = path.read_bytes()
    obj, _ = inspect_model_file(path, cfg=load_config())
    assert "mass" in obj.missing_physics
    assert "damping" in obj.missing_physics
    doc = AuditDocument(source_usd=str(path), objects=[obj])
    cfg = load_config()
    plan = plan_overlay(doc, cfg)
    assert plan["plan_type"] == "OVERLAY_PLAN_NOT_APPLIED"
    assert plan["objects_needing_overlay"] == 1
    link = plan["objects"][0]["links"][0]
    for key in ("mass_kg", "linear_damping", "angular_damping"):
        assert link[key]["label"] == "assigned"
        assert link[key]["measured"] is False
        assert isinstance(link[key]["value"], float)
    assert cfg["overlay"]["mass"]["min_kg"] <= link["mass_kg"]["value"] <= cfg["overlay"]["mass"]["max_kg"]
    out = write_overlay_plan(plan, tmp_path / "overlay.json")
    assert out.is_file()
    assert path.read_bytes() == before  # source USD never modified in place


# ---------------------------------------------------------------------------------------------------------
# GPU merge (pure)
# ---------------------------------------------------------------------------------------------------------
def _candidate_doc():
    return AuditDocument(source_usd="synthetic", objects=[
        ObjectAudit(object_id="o1", object_kind="drawer", verdict=VERDICT_CANDIDATE, stage=STAGE_CPU,
                    needs_enable=True,
                    joints=[JointAudit(prim_path="/j", joint_type="prismatic", lower=0.0, upper=0.4,
                                       range=0.4, normalized_units="metres")]),
        ObjectAudit(object_id="o2", object_kind="door", verdict=VERDICT_CANDIDATE, stage=STAGE_CPU),
        ObjectAudit(object_id="o3", object_kind="door", verdict=VERDICT_NOT_OPENABLE, reason="locked_limits",
                    stage=STAGE_CPU),
    ])


def test_build_candidates_only_returns_cpu_candidates():
    candidates = build_candidates(_candidate_doc())
    assert [c["object_id"] for c in candidates] == ["o1", "o2"]
    assert candidates[0]["needs_enable"] is True


def test_merge_gpu_results_promotes_drive_contact_and_rejects_failures():
    doc = _candidate_doc()
    results = {
        "o1": {"object_id": "o1", "drive": {"attempted": True, "stall": False, "max_penetration_m": 0.0,
                                            "joints": [{"opened_fraction": 0.9}]}},
        "o2": {"object_id": "o2", "drive": {"attempted": True, "stall": True, "max_penetration_m": 0.0,
                                            "joints": [{"opened_fraction": 0.1}]},
               "contact": {"attempted": True, "opened_fraction": 0.5, "stall": False, "max_penetration_m": 0.0}},
        "o3": {"object_id": "o3", "drive": {"attempted": True, "stall": False, "max_penetration_m": 0.0,
                                            "joints": [{"opened_fraction": 1.0}]}},
    }
    merged = merge_gpu_results(doc, results)
    by_id = {o.object_id: o for o in merged.objects}
    assert by_id["o1"].verdict == VERDICT_DRIVE
    assert by_id["o1"].stage == STAGE_GPU
    assert by_id["o2"].verdict == VERDICT_CONTACT
    assert by_id["o2"].stage == STAGE_GPU
    assert by_id["o3"].verdict == VERDICT_NOT_OPENABLE
    assert by_id["o3"].reason == "locked_limits"  # CPU rejection never promoted
    assert by_id["o3"].stage == STAGE_CPU


def test_merge_gpu_results_failure_reasons_and_not_checked_candidate():
    doc = _candidate_doc()
    results = {
        "o1": {"object_id": "o1", "drive": {"attempted": True, "stall": True, "max_penetration_m": 0.0,
                                            "joints": [{"opened_fraction": 0.1}]}},
        # o2 has no result -> stays a candidate with not_checked_on_gpu
    }
    merged = merge_gpu_results(doc, results)
    by_id = {o.object_id: o for o in merged.objects}
    assert by_id["o1"].verdict == VERDICT_NOT_OPENABLE
    assert by_id["o1"].reason == "gpu_stall"
    assert by_id["o2"].verdict == VERDICT_CANDIDATE
    assert by_id["o2"].gpu_status == "not_checked_on_gpu"
    assert by_id["o2"].stage == STAGE_CPU

    penetration = merge_gpu_results(_candidate_doc(), {
        "o1": {"object_id": "o1", "drive": {"attempted": True, "stall": False, "max_penetration_m": 0.05,
                                            "joints": [{"opened_fraction": 1.0}]}},
    })
    assert penetration.objects[0].reason == "gpu_penetration"
    error = merge_gpu_results(_candidate_doc(), {"o1": {"object_id": "o1", "error": "boom"}})
    assert error.objects[0].reason == "gpu_error"


# ---------------------------------------------------------------------------------------------------------
# Box A pure driver + isolated object load (stub sim adapter)
# ---------------------------------------------------------------------------------------------------------
def test_evaluate_limit_attempt_measures_from_start_and_never_false_stalls_at_limit():
    # start at the lower limit and commanded to lower: already there -> not a stall, fraction 1.0
    at_limit = evaluate_limit_attempt(0.0, 0.0, 0.0, 0.4, 0.05)
    assert at_limit["already_at_limit"] is True
    assert at_limit["opened_fraction"] == 1.0
    assert at_limit["stall"] is False
    # start mid-range, drive toward lower limit: 90% of start->lower distance -> no stall
    toward_lower = evaluate_limit_attempt(0.2, 0.02, 0.0, 0.4, 0.05)
    assert toward_lower["opened_fraction"] == pytest.approx(0.9)
    assert toward_lower["motion_toward_target"] == pytest.approx(0.18)
    assert toward_lower["stall"] is False
    # no motion toward limit -> stall
    stalled = evaluate_limit_attempt(0.2, 0.2, 0.0, 0.4, 0.05)
    assert stalled["opened_fraction"] == 0.0
    assert stalled["stall"] is True
    assert stalled["stall_reason"] == "motion_toward_limit_below_stall_fraction"
    # motion away from target -> 0 fraction and stall
    away = evaluate_limit_attempt(0.2, 0.15, 0.4, 0.4, 0.05)
    assert away["motion_toward_target"] == pytest.approx(-0.05)
    assert away["opened_fraction"] == 0.0
    assert away["stall"] is True
    # configured threshold: 5% vs 2.5%
    no_stall = evaluate_limit_attempt(0.2, 0.218, 0.4, 0.4, 0.05)
    stall = evaluate_limit_attempt(0.2, 0.205, 0.4, 0.4, 0.05)
    assert no_stall["stall"] is False and no_stall["opened_fraction"] == pytest.approx(0.09)
    assert stall["stall"] is True and stall["opened_fraction"] == pytest.approx(0.025)


class _StubAdapter:
    loaded_usd = "/tmp/isolated_stub.usda"
    load_mode = "isolated_scene_object"

    def __init__(self, names, starts, outcomes):
        self._names = names
        self._starts = starts
        self._outcomes = outcomes
        self.commands = []

    def joint_names(self):
        return list(self._names)

    def initial_joint_positions(self, joint_names):
        return {name: self._starts[name] for name in joint_names}

    def drive_joint(self, joint_name, initial_position, target, steps, settle_steps):
        self.commands.append((joint_name, initial_position, target, steps, settle_steps))
        outcome = self._outcomes.get((joint_name, target))
        if callable(outcome):
            return outcome(initial_position, target)
        if isinstance(outcome, Exception):
            raise outcome
        if outcome is None:
            return {"end_pos": initial_position, "max_penetration_m": 0.0}
        return {"end_pos": outcome, "max_penetration_m": 0.0}


def test_run_candidate_with_stub_adapter_fixes_false_stall_at_lower_limit():
    doc = _candidate_doc()
    candidates = build_candidates(doc)
    candidate = candidates[0]
    # start at lower=0; commanding lower keeps it at 0 (was a false stall); commanding upper reaches 0.4
    adapter = _StubAdapter(["j"], {"j": 0.0}, {("j", 0.0): 0.0, ("j", 0.4): 0.4})
    cfg = load_config()
    result = run_candidate_with_adapter(adapter, candidate, cfg)
    assert result["schema_version"] == GPU_RESULT_SCHEMA_VERSION
    assert result["object_id"] == "o1"
    assert result["load_mode"] == "isolated_scene_object"
    assert result["loaded_usd"] == "/tmp/isolated_stub.usda"
    assert adapter.commands == [
        ("j", 0.0, 0.0, cfg["gpu"]["drive_steps"], cfg["gpu"]["settle_steps"]),
        ("j", 0.0, 0.4, cfg["gpu"]["drive_steps"], cfg["gpu"]["settle_steps"]),
    ]
    joint = result["drive"]["joints"][0]
    assert joint["attempts"]["lower"]["already_at_limit"] is True
    assert joint["attempts"]["lower"]["stall"] is False
    assert joint["attempts"]["upper"]["opened_fraction"] == 1.0
    assert joint["stall"] is False
    assert joint["opened_fraction"] == 1.0
    assert result["drive"]["stall"] is False
    # schema remains merge-compatible
    merged = merge_gpu_results(_candidate_doc(), {"o1": result}, cfg)
    assert merged.objects[0].verdict == VERDICT_DRIVE


def test_run_candidate_with_stub_adapter_reports_stall_from_start_toward_both_limits():
    candidate = build_candidates(_candidate_doc())[0]
    cfg = load_config()
    adapter = _StubAdapter(["j"], {"j": 0.2}, {("j", 0.0): 0.2, ("j", 0.4): 0.2})
    result = run_candidate_with_adapter(adapter, candidate, cfg)
    joint = result["drive"]["joints"][0]
    assert joint["start_pos"] == 0.2
    assert joint["attempts"]["lower"]["motion_toward_target"] == 0.0
    assert joint["attempts"]["upper"]["motion_toward_target"] == 0.0
    assert joint["stall"] is True
    assert result["drive"]["stall"] is True
    merged = merge_gpu_results(_candidate_doc(), {"o1": result}, cfg)
    assert merged.objects[0].verdict == VERDICT_NOT_OPENABLE
    assert merged.objects[0].reason == "gpu_stall"


def test_run_candidate_at_limit_start_reports_zero_opened_when_other_limit_stalls():
    # Box C Lightwheel cab_1_main_group: start at the lower limit, command lower (trivial already-at-limit
    # 1.0) then upper (no motion). The joint must report opened_fraction 0.0 (no phantom opening credit) and
    # stall=true, so it can never merge as opened_by_drive.
    candidate = build_candidates(_candidate_doc())[0]
    cfg = load_config()
    adapter = _StubAdapter(["j"], {"j": 0.0}, {("j", 0.0): 0.0, ("j", 0.4): 0.0})
    result = run_candidate_with_adapter(adapter, candidate, cfg)
    joint = result["drive"]["joints"][0]
    assert joint["attempts"]["lower"]["already_at_limit"] is True
    assert joint["attempts"]["lower"]["stall"] is False
    assert joint["attempts"]["upper"]["stall"] is True
    assert joint["attempts"]["upper"]["opened_fraction"] == 0.0
    assert joint["opened_fraction"] == 0.0
    assert joint["stall"] is True
    assert result["drive"]["opened_fraction"] == 0.0
    assert result["drive"]["stall"] is True
    merged = merge_gpu_results(_candidate_doc(), {"o1": result}, cfg)
    assert merged.objects[0].verdict == VERDICT_NOT_OPENABLE
    assert merged.objects[0].reason == "gpu_stall"


def test_run_candidate_with_stub_adapter_leaves_unimplemented_contact_not_attempted():
    candidate = build_candidates(_candidate_doc())[0]
    candidate["handle_prim_path"] = "/h"
    cfg = load_config()
    adapter = _StubAdapter(["j"], {"j": 0.0}, {("j", 0.0): 0.0, ("j", 0.4): 0.4})
    result = run_candidate_with_adapter(adapter, candidate, cfg)
    assert result["contact"]["attempted"] is False
    assert result["drive"]["stall"] is False
    merged = merge_gpu_results(_candidate_doc(), {"o1": result}, cfg)
    assert merged.objects[0].verdict == VERDICT_DRIVE
    assert merged.objects[0].reason is None


def test_resolve_object_load_plan_and_author_isolated_object_only(tmp_path):
    objects = _make_composed_scene(tmp_path / "iso", scene_name="SYNTH_iso", enabled=False)
    scene = tmp_path / "iso" / "home" / "scenes" / "SYNTH_iso" / "start_result_interaction.usd"
    resolved, _missing = objects
    doc = AuditDocument(source_usd=str(scene), objects=[resolved])
    candidate = build_candidates(doc)[0]
    assert candidate["needs_enable"] is True
    plan = resolve_object_load_plan(candidate)
    assert plan["mode"] == "isolated_scene_object"
    assert plan["object_path"] == resolved.object_path
    out = tmp_path / "isolated" / "door.usda"
    meta = author_isolated_object_usd(plan, out, enable_joint_paths=[resolved.joints[0].prim_path])
    assert meta["load_mode"] == "isolated_scene_object"
    assert meta["loaded_usd"] == str(out)
    assert meta["enabled_joints"] == [resolved.joints[0].prim_path]
    stage = Usd.Stage.Open(str(out))
    assert stage.GetPrimAtPath(resolved.object_path).IsValid()
    assert list(stage.GetPrimAtPath(resolved.object_path).GetChildren())  # only the audited object subtree
    # sibling scene object is NOT referenced/loaded
    assert not stage.GetPrimAtPath("/Root/Meshes/BaseAnimation/door/model_ffffffffffffffff_0").IsValid()
    # joint enabled override from the audit record survives composition
    from pxr import UsdPhysics
    joint_prim = stage.GetPrimAtPath(resolved.joints[0].prim_path)
    assert joint_prim.IsValid()
    assert UsdPhysics.Joint(joint_prim).GetJointEnabledAttr().Get() is True
    # scene override (box-local scene path) is honoured
    override_plan = resolve_object_load_plan(candidate, scene_usd_override=str(scene))
    assert override_plan["source_usd"] == str(scene)


def test_resolve_object_load_plan_model_only_uses_model_usd(tmp_path):
    model = make_stage(tmp_path / "model_drawer.usda", joint_kind="prismatic", lower=0.0, upper=0.4,
                       handle_size=0.02, handle_translate=(0.15, 0.0, 0.0))
    obj, _ = inspect_model_file(model, cfg=load_config())
    candidate = build_candidates(AuditDocument(source_usd=str(model), objects=[obj]))[0]
    plan = resolve_object_load_plan(candidate)
    assert plan["mode"] == "isolated_model"
    assert plan["source_usd"] == str(model)
    assert plan["object_path"] is None
    out = tmp_path / "isolated" / "model_drawer.usda"
    meta = author_isolated_object_usd(plan, out)
    assert meta["load_mode"] == "isolated_model"
    stage = Usd.Stage.Open(str(out))
    assert stage.GetPrimAtPath("/Root").IsValid()
    assert stage.GetPrimAtPath(obj.joints[0].prim_path).IsValid()


def test_isolated_scene_object_authors_articulation_root_at_deep_object_prim(tmp_path):
    from pxr import UsdPhysics

    objects = _make_composed_scene(tmp_path / "rootfix", scene_name="SYNTH_rootfix", enabled=True)
    scene = tmp_path / "rootfix" / "home" / "scenes" / "SYNTH_rootfix" / "start_result_interaction.usd"
    resolved, _missing = objects
    doc = AuditDocument(source_usd=str(scene), objects=[resolved])
    candidate = build_candidates(doc)[0]
    plan = resolve_object_load_plan(candidate)
    out = tmp_path / "isolated" / "door_root.usda"
    meta = author_isolated_object_usd(plan, out)
    assert meta["articulation_root_present"] is False
    assert meta["articulation_root_authored"] is True
    static_path = resolved.object_path + "/Instance/Group_static"
    assert meta["promoted_joint_body_targets"] == [static_path]
    assert meta["assigned_mass_bodies"] == [static_path]
    assert meta["mass_assignment"]["label"] == "assigned"
    assert meta["mass_assignment"]["method"] == "density"
    assert meta["world_fixed_joints"] == [resolved.object_path + "/__audit_world_fixed_joint_0"]

    stage = Usd.Stage.Open(str(out))
    obj_prim = stage.GetPrimAtPath(resolved.object_path)
    assert obj_prim.HasAPI(UsdPhysics.ArticulationRootAPI)
    assert sum(1 for p in Usd.PrimRange(obj_prim) if p.HasAPI(UsdPhysics.ArticulationRootAPI)) == 1
    bodies = [p for p in Usd.PrimRange(obj_prim) if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    assert bodies and all(p.HasAPI(UsdPhysics.MassAPI) for p in bodies)
    assert stage.GetPrimAtPath(static_path).HasAPI(UsdPhysics.RigidBodyAPI)
    for jp in [p for p in Usd.PrimRange(obj_prim) if p.IsA("PhysicsJoint")]:
        joint = UsdPhysics.Joint(jp)
        targets = list(joint.GetBody0Rel().GetTargets()) + list(joint.GetBody1Rel().GetTargets())
        assert all(stage.GetPrimAtPath(t).HasAPI(UsdPhysics.RigidBodyAPI) for t in targets)
    fixed = UsdPhysics.FixedJoint(stage.GetPrimAtPath(meta["world_fixed_joints"][0]))
    assert list(fixed.GetBody0Rel().GetTargets()) == []
    assert list(fixed.GetBody1Rel().GetTargets()) == [static_path]

    # Imitate Lab 3.0 UsdFileCfg.spawn: AddReference(isolated_usd) onto /World/Audit/<safe>.
    spawn_path = "/World/Audit/safe_object"
    composed = Usd.Stage.CreateInMemory()
    spawned = UsdGeom.Xform.Define(composed, spawn_path).GetPrim()
    assert spawned.GetReferences().AddReference(str(out))
    assert composed.GetPrimAtPath(spawn_path).IsValid()
    roots = [p.GetPath().pathString for p in Usd.PrimRange(spawned)
             if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
    assert len(roots) == 1
    assert roots[0] == spawn_path + resolved.object_path[len("/Root"):]


def test_isolated_model_authors_force_drive_api_for_every_movable_joint(tmp_path):
    cfg = load_config()
    model = make_stage(tmp_path / "no_drive.usda", joint_kind="revolute", lower=0.0, upper=90.0,
                       drive=False, handle_size=0.02, handle_translate=(0.15, 0.0, 0.0))
    obj, _ = inspect_model_file(model, cfg=cfg)
    candidate = build_candidates(AuditDocument(source_usd=str(model), objects=[obj]))[0]
    out = tmp_path / "isolated" / "no_drive.usda"
    meta = author_isolated_object_usd(resolve_object_load_plan(candidate), out)
    assert meta["drive_assignment"]["label"] == "assigned"
    assert meta["drive_assignment"]["method"] == "force_drive_api"
    assert len(meta["authored_drives"]) == 1
    authored = meta["authored_drives"][0]
    assert authored["drive"] == "angular"
    assert authored["stiffness"] == cfg["gpu"]["drive_stiffness"]
    assert authored["damping"] == cfg["gpu"]["drive_damping"]
    assert authored["max_force"] == cfg["gpu"]["joint_effort_limit"]
    stage = Usd.Stage.Open(str(out))
    joint_prim = stage.GetPrimAtPath(obj.joints[0].prim_path)
    drive = UsdPhysics.DriveAPI.Get(joint_prim, "angular")
    assert drive is not None
    assert drive.GetTypeAttr().Get() == "force"
    assert drive.GetStiffnessAttr().Get() == pytest.approx(cfg["gpu"]["drive_stiffness"])
    assert drive.GetDampingAttr().Get() == pytest.approx(cfg["gpu"]["drive_damping"])
    assert drive.GetMaxForceAttr().Get() == pytest.approx(cfg["gpu"]["joint_effort_limit"])


def test_isolated_existing_root_assigns_missing_mass_and_drive(tmp_path):
    from pxr import UsdPhysics

    model = make_stage(tmp_path / "root_no_mass.usda", joint_kind="prismatic", lower=0.0, upper=0.4,
                       mass=False, drive=False)
    src = Usd.Stage.Open(str(model))
    UsdPhysics.ArticulationRootAPI.Apply(src.GetPrimAtPath("/Root"))
    src.GetRootLayer().Save()
    del src
    obj, _ = inspect_model_file(model, cfg=load_config())
    candidate = build_candidates(AuditDocument(source_usd=str(model), objects=[obj]))[0]
    out = tmp_path / "isolated" / "root_no_mass.usda"
    meta = author_isolated_object_usd(resolve_object_load_plan(candidate), out)
    assert meta["articulation_root_present"] is True
    moving = "/Root/Instance/Group_moving"
    assert moving in meta["assigned_mass_bodies"]
    assert meta["mass_assignment"]["label"] == "assigned"
    assert meta["world_fixed_joints"]
    stage = Usd.Stage.Open(str(out))
    assert stage.GetPrimAtPath(moving).HasAPI(UsdPhysics.MassAPI)
    assert UsdPhysics.Joint(stage.GetPrimAtPath(obj.joints[0].prim_path)).GetCollisionEnabledAttr().Get() is False
    drive = UsdPhysics.DriveAPI.Get(stage.GetPrimAtPath(obj.joints[0].prim_path), "linear")
    assert drive is not None and drive.GetTypeAttr().Get() == "force"
    assert drive.GetMaxForceAttr().Get() > 0.0


def test_isolated_model_keeps_existing_articulation_root_without_duplicate(tmp_path):
    from pxr import UsdPhysics

    model = make_stage(tmp_path / "model_with_root.usda", joint_kind="prismatic", lower=0.0, upper=0.4)
    src = Usd.Stage.Open(str(model))
    UsdPhysics.ArticulationRootAPI.Apply(src.GetPrimAtPath("/Root"))
    src.GetRootLayer().Save()
    del src
    obj, _ = inspect_model_file(model, cfg=load_config())
    candidate = build_candidates(AuditDocument(source_usd=str(model), objects=[obj]))[0]
    out = tmp_path / "isolated" / "model_with_root.usda"
    meta = author_isolated_object_usd(resolve_object_load_plan(candidate), out)
    assert meta["articulation_root_present"] is True
    assert meta["articulation_root_authored"] is False
    stage = Usd.Stage.Open(str(out))
    assert sum(1 for p in Usd.PrimRange(stage.GetPseudoRoot())
               if p.HasAPI(UsdPhysics.ArticulationRootAPI)) == 1


def test_gpu_stage_source_uses_lab30_articulation_props_and_absolute_usd():
    import ast

    source = Path(__file__).resolve().parents[1].joinpath("gpu_stage.py").read_text(encoding="utf-8")
    kwarg_sets = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Call):
            name = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
            if name == "ArticulationRootPropertiesCfg":
                kwarg_sets.append({kw.arg for kw in node.keywords})
    assert kwarg_sets and all("articulation_enabled" in k and "enabled" not in k for k in kwarg_sets)
    assert "Path(spawn_usd).resolve()" in source
    assert 'isolated.get("articulation_root_authored")' in source
    assert 'isolated.get("articulation_root_present")' in source
    # RemovePrim is only allowed in the batch release helper, and only AFTER sim.stop() invalidated the
    # PhysX tensor view (Box B: removing prims while a view is live kills every later articulation view).
    assert "stage.RemovePrim(" in source
    assert source.index("sim.stop()") < source.index("stage.RemovePrim(")
    assert source.index("def _release_batch_prims") < source.index("stage.RemovePrim(") < source.index("def _run_batch_in_sim")
    assert "_clear_callbacks" in source
    # every batch asset is spawned before the single sim.reset() call in the batch runner.
    batch_fn = source.index("def _run_batch_in_sim")
    assert source.index("sim.reset()", batch_fn) < source.index("_measure_candidate(sim, spawned", batch_fn)


# ---------------------------------------------------------------------------------------------------------
# GPU stage driver (stub Isaac app/sim; no Isaac import)
# ---------------------------------------------------------------------------------------------------------
class _StubApp:
    def __init__(self):
        self.close_codes = []

    def close(self, exit_code=0):
        self.close_codes.append(exit_code)


class _StubLauncher:
    def __init__(self, app):
        self.app = app


def _gpu_stage_args(tmp_path, *, reference=False, reference_usd=None):
    audit = tmp_path / "audit.json"
    audit.write_text(json.dumps(_candidate_doc().to_dict()), encoding="utf-8")
    return SimpleNamespace(
        audit=str(audit),
        out_dir=str(tmp_path / "out"),
        usd=None,
        config=None,
        device="cuda:0",
        reference_cabinet=reference,
        reference_cabinet_usd=reference_usd,
    )


def _ok_result(candidate):
    return {
        "schema_version": GPU_RESULT_SCHEMA_VERSION,
        "object_id": candidate["object_id"],
        "stage": STAGE_GPU,
        "error": None,
    }


def test_run_gpu_stage_writes_per_object_json_immediately_and_fails_loudly(tmp_path):
    args = _gpu_stage_args(tmp_path)
    app = _StubApp()
    sim_stub = object()
    seen = []
    out_dir = Path(args.out_dir)

    def runner(sim, candidate, cfg, stage_args):
        assert sim is sim_stub
        seen.append(candidate["object_id"])
        # o1.json must already be on disk before o2 starts (written right after each object)
        if candidate["object_id"] == "o1":
            assert not (out_dir / "o1.json").exists()
        if candidate["object_id"] == "o2":
            assert (out_dir / "o1.json").is_file()
            raise RuntimeError("sim boom")
        return _ok_result(candidate)

    rc = run_gpu_stage(
        args,
        load_config(),
        app_launcher_factory=lambda a: _StubLauncher(app),
        sim_factory=lambda a: sim_stub,
        candidate_runner=runner,
    )
    assert rc == 1
    assert app.close_codes == [1]
    assert seen == ["o1", "o2"]
    o1 = json.loads((out_dir / "o1.json").read_text(encoding="utf-8"))
    o2 = json.loads((out_dir / "o2.json").read_text(encoding="utf-8"))
    assert o1["error"] is None
    assert o2["object_id"] == "o2"
    assert "RuntimeError: sim boom" in o2["error"]
    assert o2["stage"] == STAGE_GPU
    assert o2["drive"]["attempted"] is False
    assert not list(out_dir.glob("*.tmp"))
    merged = merge_gpu_results(_candidate_doc(), out_dir, load_config())
    by_id = {o.object_id: o for o in merged.objects}
    assert by_id["o2"].verdict == VERDICT_NOT_OPENABLE
    assert by_id["o2"].reason == "gpu_error"


def test_run_gpu_stage_reports_runner_error_field_as_failure(tmp_path):
    args = _gpu_stage_args(tmp_path)
    app = _StubApp()
    out_dir = Path(args.out_dir)

    def runner(sim, candidate, cfg, stage_args):
        result = _ok_result(candidate)
        if candidate["object_id"] == "o2":
            result["error"] = "load failed"
        return result

    rc = run_gpu_stage(
        args,
        load_config(),
        app_launcher_factory=lambda a: _StubLauncher(app),
        sim_factory=lambda a: object(),
        candidate_runner=runner,
    )
    assert rc == 1
    assert app.close_codes == [1]
    o2 = json.loads((out_dir / "o2.json").read_text(encoding="utf-8"))
    assert o2["error"] == "load failed"
    assert (out_dir / "o1.json").is_file()


def test_run_gpu_stage_all_success_returns_zero_and_closes_app_zero(tmp_path):
    args = _gpu_stage_args(tmp_path)
    app = _StubApp()

    def runner(sim, candidate, cfg, stage_args):
        return _ok_result(candidate)

    rc = run_gpu_stage(
        args,
        load_config(),
        app_launcher_factory=lambda a: _StubLauncher(app),
        sim_factory=lambda a: object(),
        candidate_runner=runner,
    )
    assert rc == 0
    assert app.close_codes == [0]
    assert sorted(p.name for p in Path(args.out_dir).glob("*.json")) == ["o1.json", "o2.json"]


def test_run_gpu_stage_no_candidates_fails_nonzero(tmp_path):
    doc = AuditDocument(source_usd="synthetic", objects=[
        ObjectAudit(object_id="o3", object_kind="door", verdict=VERDICT_NOT_OPENABLE, reason="locked_limits",
                    stage=STAGE_CPU),
    ])
    audit = tmp_path / "audit.json"
    audit.write_text(json.dumps(doc.to_dict()), encoding="utf-8")
    args = SimpleNamespace(audit=str(audit), out_dir=str(tmp_path / "out"), usd=None, config=None,
                           device="cuda:0", reference_cabinet=False, reference_cabinet_usd=None)
    rc = run_gpu_stage(
        args,
        load_config(),
        app_launcher_factory=lambda a: _StubLauncher(_StubApp()),
        sim_factory=lambda a: object(),
        candidate_runner=lambda *a: pytest.fail("runner must not be called"),
    )
    assert rc == 2


class _StubBatchSim:
    """CPU stub for the Lab 3.0 SimulationContext lifecycle used by the batch runner."""

    def __init__(self, events, fail_reset_paths=()):
        self.events = events
        self.fail_reset_paths = list(fail_reset_paths)
        self.stage = self._Stage(events)
        self.assets: list = []

    class _Prim:
        def __init__(self):
            self.valid = True

        def IsValid(self):
            return self.valid

    class _Stage:
        def __init__(self, events):
            self.events = events
            self.prims = {}

        def GetPrimAtPath(self, path):
            return self.prims.get(path)

        def RemovePrim(self, path):
            self.events.append(("remove", path))
            if path in self.prims:
                self.prims[path].valid = False

    class _Asset:
        def __init__(self, path):
            self.path = path
            self._is_initialized = False
            self.cleared = 0

        def _clear_callbacks(self):
            self.cleared += 1

    def reset(self):
        self.events.append(("reset",))
        for asset in self.assets:
            if any(asset.path.startswith(p) for p in self.fail_reset_paths):
                asset._is_initialized = False
            else:
                asset._is_initialized = True
        if self.fail_reset_paths:
            raise RuntimeError(f"Failed to create articulation at: {self.fail_reset_paths[0]}")

    def stop(self):
        self.events.append(("stop",))


def _install_stub_batch(monkeypatch, events, *, fail_reset_paths=()):
    from common.cerberus_worlds.compiler.articulation_audit import gpu_stage

    sim = _StubBatchSim(events, fail_reset_paths=fail_reset_paths)

    def fake_spawn(sim_obj, candidate, stage_args):
        object_id = str(candidate["object_id"])
        path = f"/World/Audit/{object_id.strip('/').replace('/', '__')}"
        events.append(("spawn", object_id))
        asset = _StubBatchSim._Asset(path)
        sim_obj.assets.append(asset)
        sim_obj.stage.prims[path] = _StubBatchSim._Prim()
        return {"asset": asset, "isolated": {"loaded_usd": "stub.usda", "load_mode": "isolated_model"},
                "prim_path": path}

    def fake_measure(sim_obj, spawned, candidate, cfg, stage_args):
        events.append(("measure", str(candidate["object_id"])))
        return _ok_result(candidate)

    monkeypatch.setattr(gpu_stage, "_spawn_candidate_asset", fake_spawn)
    monkeypatch.setattr(gpu_stage, "_measure_candidate", fake_measure)
    return sim


def test_gpu_stage_batches_spawn_all_then_one_reset_and_release_after_stop(tmp_path, monkeypatch):
    args = _gpu_stage_args(tmp_path, reference=True, reference_usd="/local/cabinet.usd")
    args.batch_size = 2
    app = _StubApp()
    events: list = []
    sim = _install_stub_batch(monkeypatch, events)

    rc = run_gpu_stage(
        args,
        load_config(),
        app_launcher_factory=lambda a: _StubLauncher(app),
        sim_factory=lambda a: sim,
    )
    assert rc == 0
    assert app.close_codes == [0]
    # batch 1: [_reference_cabinet, o1]; batch 2: [o2]
    assert events == [
        ("spawn", "_reference_cabinet"),
        ("spawn", "o1"),
        ("reset",),
        ("measure", "_reference_cabinet"),
        ("measure", "o1"),
        ("stop",),
        ("remove", "/World/Audit/_reference_cabinet"),
        ("remove", "/World/Audit/o1"),
        ("spawn", "o2"),
        ("reset",),
        ("measure", "o2"),
        ("stop",),
        ("remove", "/World/Audit/o2"),
    ]
    out = Path(args.out_dir)
    assert sorted(p.name for p in out.glob("*.json")) == [
        "_reference_cabinet.json", "o1.json", "o2.json"
    ]
    assert all(a.cleared == 1 for a in sim.assets)


def test_gpu_stage_batch_reset_failure_isolates_uninitialized_asset(tmp_path, monkeypatch):
    args = _gpu_stage_args(tmp_path)
    app = _StubApp()
    events: list = []
    sim = _install_stub_batch(monkeypatch, events, fail_reset_paths=("/World/Audit/o2",))

    rc = run_gpu_stage(
        args,
        load_config(),
        app_launcher_factory=lambda a: _StubLauncher(app),
        sim_factory=lambda a: sim,
    )
    assert rc == 1
    assert app.close_codes == [1]
    o1 = json.loads((Path(args.out_dir) / "o1.json").read_text(encoding="utf-8"))
    o2 = json.loads((Path(args.out_dir) / "o2.json").read_text(encoding="utf-8"))
    assert o1["error"] is None
    assert "asset not initialized after sim.reset()" in o2["error"]
    assert "Failed to create articulation" in o2["error"]
    assert ("measure", "o1") in events and ("measure", "o2") not in events
    # all spawned before reset; prims released after the failed reset too
    assert events.index(("reset",)) > events.index(("spawn", "o2"))
    assert ("stop",) in events
    assert events.index(("stop",)) < max(i for i, e in enumerate(events) if e[0] == "remove")


def test_gpu_stage_object_id_flag_runs_one_candidate(tmp_path, monkeypatch):
    args = _gpu_stage_args(tmp_path)
    args.object_id = ["o2"]
    app = _StubApp()
    events: list = []
    sim = _install_stub_batch(monkeypatch, events)
    rc = run_gpu_stage(
        args,
        load_config(),
        app_launcher_factory=lambda a: _StubLauncher(app),
        sim_factory=lambda a: sim,
    )
    assert rc == 0
    assert [e for e in events if e[0] == "spawn"] == [("spawn", "o2")]
    assert sorted(p.name for p in Path(args.out_dir).glob("*.json")) == ["o2.json"]


def test_reference_cabinet_candidate_runs_first_when_enabled(tmp_path, monkeypatch):
    monkeypatch.setenv("CERBERUS_CABINET_USD", "/local/sektion_cabinet_instanceable.usd")
    candidate = reference_cabinet_candidate()
    assert candidate["reference"] is True
    assert candidate["object_id"] == "_reference_cabinet"
    assert candidate["source_usd"] == "/local/sektion_cabinet_instanceable.usd"
    assert [j["prim_path"].rsplit("/", 1)[-1] for j in candidate["joints"]] == [
        "door_left_joint", "door_right_joint", "drawer_top_joint", "drawer_bottom_joint",
    ]

    args = _gpu_stage_args(tmp_path, reference=True, reference_usd="/override/cabinet.usd")
    app = _StubApp()
    calls = []

    def runner(sim, cand, cfg, stage_args):
        calls.append((cand["object_id"], cand.get("reference")))
        return _ok_result(cand)

    rc = run_gpu_stage(
        args,
        load_config(),
        app_launcher_factory=lambda a: _StubLauncher(app),
        sim_factory=lambda a: object(),
        candidate_runner=runner,
    )
    assert rc == 0
    assert calls[0] == ("_reference_cabinet", True)
    assert [name for name, _ in calls[1:]] == ["o1", "o2"]
    ref = json.loads((Path(args.out_dir) / "_reference_cabinet.json").read_text(encoding="utf-8"))
    assert ref["object_id"] == "_reference_cabinet"
    assert ref["error"] is None


# ---------------------------------------------------------------------------------------------------------
# CLI + Markdown renderer
# ---------------------------------------------------------------------------------------------------------
def test_cli_summary_prints_openable_joints_opening_to_lower(tmp_path, capsys):
    usd = make_stage(
        tmp_path / "lower_drawer.usda", joint_kind="prismatic", lower=0.0, upper=0.4,
        handle_size=0.02, handle_translate=(-0.15, 0.0, 0.0),
    )
    summary = tmp_path / "summary.json"
    rc = cli.main(["--usd", str(usd), "--kind", "drawer", "--summary-out", str(summary)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "opening toward lower limit: 1" in out
    data = json.loads(summary.read_text())
    assert data["openable_joints_opening_to_lower"] == 1


def test_cli_contract_and_overlay_output(tmp_path):
    usd = make_stage(tmp_path / "cli.usda", joint_kind="prismatic", lower=0.0, upper=0.4,
                     handle_size=0.02)
    out = tmp_path / "audit.json"
    overlay = tmp_path / "overlay.json"
    rc = cli.main(["--usd", str(usd), "--kind", "drawer", "--out", str(out),
                   "--overlay-out", str(overlay), "--set-label", "synthetic drawer"])
    assert rc == 0
    data = json.loads(out.read_text())
    assert validate_document(data) == []
    assert data["objects"][0]["verdict"] == VERDICT_CANDIDATE
    assert overlay.is_file()


def test_table_renderer_has_one_table_per_set_and_stage_labels(tmp_path):
    usd = make_stage(tmp_path / "table.usda", joint_kind="prismatic", handle_size=0.02)
    obj = inspect_model_file(usd, cfg=load_config())[0]
    doc = AuditDocument(source_usd="SECRET/hash/should_not_appear", object_set="GRScenes interaction home",
                        gripper_opening=gripper_opening(load_config()), objects=[obj])
    md = tmp_path / "audit.md"
    render_markdown([doc], md)
    text = md.read_text()
    for heading in ("## Isaac Lab cabinet", "## Arena Lightwheel kitchen fixtures",
                    "## GRScenes interaction home", "## GRScenes interaction restaurant", "## GRScenes retail"):
        assert heading in text, heading
    assert STAGE_CPU in text
    assert STAGE_NOT_RUN in text
    assert "SECRET" not in text
    assert text.count("| object | kind |") == 5  # one table header per fixed set
    summary = summarize_documents([doc])
    assert "SECRET" not in json.dumps(summary)
    assert summary["objects_sets"]["GRScenes interaction home"]["objects"] == 1


# ---------------------------------------------------------------------------------------------------------
# opening direction (handle pull -> lower / upper limit)
# ---------------------------------------------------------------------------------------------------------
def test_prismatic_opening_direction_follows_handle_protrusion_along_joint_axis(tmp_path):
    path_up = make_stage(
        tmp_path / "drawer_up.usda", joint_kind="prismatic", lower=0.0, upper=0.4,
        handle_size=0.02, handle_translate=(0.15, 0.0, 0.0),
    )
    obj_up, _ = inspect_model_file(path_up, cfg=load_config())
    joint_up = obj_up.joints[0]
    assert joint_up.opening_direction == "upper"
    assert "handle_protrusion" in (joint_up.opening_direction_source or "")

    path_down = make_stage(
        tmp_path / "drawer_down.usda", joint_kind="prismatic", lower=0.0, upper=0.4,
        handle_size=0.02, handle_translate=(-0.15, 0.0, 0.0),
    )
    obj_down, _ = inspect_model_file(path_down, cfg=load_config())
    assert obj_down.joints[0].opening_direction == "lower"

    # handle off the joint axis cannot decide a direction -> unknown (never invented)
    path_unknown = make_stage(
        tmp_path / "drawer_unknown.usda", joint_kind="prismatic", lower=0.0, upper=0.4,
        handle_size=0.02, handle_translate=(0.0, 0.0, 0.15),
    )
    obj_unknown, _ = inspect_model_file(path_unknown, cfg=load_config())
    assert obj_unknown.joints[0].opening_direction is None
    assert (obj_unknown.joints[0].opening_direction_source or "").startswith("unknown")


def test_revolute_opening_direction_follows_handle_pull_torque_about_hinge(tmp_path):
    base_parts = (
        ("body", (0.4, 0.05, 1.0), (0.2, 0.0, 0.5)),
        ("hinge_tag", (0.4, 0.05, 1.0), (0.2, 0.0, 0.0)),
    )
    # handle protrudes +Y at x=0.35 relative to hinge Z at x=0 -> torque +Z -> upper
    up = make_proxy_stage(
        tmp_path / "door_up.usda", joint_kind="revolute", axis="Z",
        parts=(
            base_parts[0],
            ("handle", (0.012, 0.08, 0.05), (0.35, 0.05, 0.6)),
        ),
    )
    obj_up, _ = inspect_model_file(up, cfg=load_config())
    assert obj_up.joints[0].opening_direction == "upper"

    down = make_proxy_stage(
        tmp_path / "door_down.usda", joint_kind="revolute", axis="Z",
        parts=(
            base_parts[0],
            ("handle", (0.012, 0.08, 0.05), (0.35, -0.05, 0.6)),
        ),
    )
    obj_down, _ = inspect_model_file(down, cfg=load_config())
    assert obj_down.joints[0].opening_direction == "lower"


def test_count_openable_joints_opening_to_lower_from_audit_json_and_summary():
    doc = {
        "source_usd": "x",
        "object_set": "GRScenes interaction home",
        "objects": [
            {
                "object_id": "open_candidate", "object_kind": "drawer", "verdict": VERDICT_CANDIDATE,
                "joints": [
                    {"prim_path": "/j0", "joint_type": "prismatic", "lower": 0.0, "upper": 0.4, "range": 0.4,
                     "opening_direction": "lower"},
                    {"prim_path": "/j1", "joint_type": "prismatic", "lower": 0.0, "upper": 0.4, "range": 0.4,
                     "opening_direction": "upper"},
                    {"prim_path": "/j2", "joint_type": "fixed", "lower": None, "upper": None, "range": None,
                     "opening_direction": "lower"},
                ],
            },
            {
                "object_id": "open_gpu", "object_kind": "door", "verdict": VERDICT_DRIVE,
                "joints": [
                    {"prim_path": "/j3", "joint_type": "revolute", "lower": 0.0, "upper": 1.57, "range": 1.57,
                     "opening_direction": "lower"},
                    {"prim_path": "/j4", "joint_type": "revolute", "lower": 0.0, "upper": 1.57, "range": 1.57},
                ],
            },
            {
                "object_id": "rejected", "object_kind": "door", "verdict": VERDICT_NOT_OPENABLE,
                "joints": [
                    {"prim_path": "/j0", "joint_type": "prismatic", "lower": 0.0, "upper": 0.4, "range": 0.4,
                     "opening_direction": "lower"},
                ],
            },
        ],
    }
    assert count_openable_joints_opening_to_lower(doc) == 2
    counts = opening_direction_counts(doc)
    assert counts == {
        "openable_joints": 4,
        "lower": 2,
        "upper": 1,
        "unknown": 1,
        "openable_joints_opening_to_lower": 2,
    }
    summary = summarize_documents([doc])
    assert summary["openable_joints_opening_to_lower"] == 2
    assert summary["opening_direction"]["lower"] == 2
    assert summary["objects_sets"]["GRScenes interaction home"]["opening_direction"][
        "openable_joints_opening_to_lower"
    ] == 2


def test_runbook_documents_gpu_stage_schema_and_honesty():
    root = Path(__file__).resolve().parents[5]
    text = (root / "docs/articulation_audit_runbook.md").read_text(encoding="utf-8")
    for needle in (
        "AUDITED OBJECT ONLY",
        "isolated_scene_object",
        "stall_fraction",
        "already_at_limit",
        "UNTESTED IN SIMULATOR",
        "openable_joints_opening_to_lower",
        "v1.1",
    ):
        assert needle in text, needle
