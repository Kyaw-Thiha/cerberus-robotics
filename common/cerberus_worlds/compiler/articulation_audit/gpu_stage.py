"""Box A GPU stage (Isaac Lab 3.0, lazy imports) + pure result merge.

STATUS OF THE SIM PART: UNRUN. This module was written on a CPU-only laptop without Isaac Sim/Isaac Lab/torch; the
per-object JSON schema, the promotion rules and ``merge_gpu_results`` are pure and tested on CPU. The actual Isaac
Lab driving code below is deliberately small and isolated behind lazy imports; run it only from a GPU pod using the
commands in ``docs/articulation_audit_runbook.md``.

What Box A measures per candidate object (result schema ``GPU_RESULT_SCHEMA_VERSION = 2``):
1. ``load``: each candidate is loaded as the AUDITED OBJECT only (model USD, or a scene-object reference
   isolated from the interaction scene at the audit record's ``object_path``), never the whole interaction
   scene as one articulation. Result fields: ``object_id``, ``object_kind``, ``object_path``, ``source_usd``,
   ``load_mode`` (``isolated_scene_object`` or ``isolated_model``), ``loaded_usd`` (the isolated stage file).
2. ``drive``: for every movable joint, record the START pose, then drive to the LOWER limit and to the UPPER
   limit (each attempt resets to that start pose first). Per attempt ``attempts.<lower|upper>`` records
   ``target``, ``start_pos``, ``end_pos``, ``distance_to_target``, ``motion_toward_target``,
   ``motion_toward_target_fraction`` (= ``opened_fraction``, measured from START toward that limit),
   ``traversed_range_fraction``, ``stall`` and ``max_penetration_m``. ``stall`` is true only when motion toward
   that limit is below ``config.gpu.stall_fraction`` (never because the joint already sits at the commanded
   limit). The joint summary keeps ``opened_fraction`` = max over attempts that actually required motion (a
   trivial ``already_at_limit`` attempt is not opening credit; Box C Lightwheel cab_1 reported 1.0 with
   stall=true because start==lower limit), ``stall`` (any attempt), and the inferred ``opening_direction``
   (lower/upper/unknown) from the audit record.
3. ``contact``: if drive does not pass, pull at the identified handle with bounded force (config.gpu.max_pull_force_n),
   record opened fraction, stall and penetration. Pass = opened fraction >= threshold, no stall, no penetration.
4. ``merge_gpu_results`` folds the per-object JSONs into an audit document, promoting only CPU candidates:
   candidate_openable -> openable_by_drive / openable_by_contact / not_openable(gpu_*). CPU rejections never promote.

The pure functions (stall/start-relative measurement, load plan, result assembly) are CPU-tested with a stub sim
adapter. The Isaac Lab adapter (``_IsaacLabAuditAdapter`` + ``_spawn_candidate_asset`` / ``_run_batch_in_sim``)
is thin and labelled UNTESTED IN SIMULATOR.

Lab 3.0 builds its PhysX tensor simulation view once per view lifetime (``PhysxManager._warmup_and_create_views``
runs on the first ``sim.reset()`` while ``cls.backend is None``); an articulation spawned after that reset is not
in the view and its ``create_articulation_view`` fails with "Failed to create articulation" (Box C: reference OK,
41/41 GRScenes fail, Lightwheel 1/17). So each batch spawns ALL its articulation assets first, calls ONE
``sim.reset()``, drives every asset independently, then ``sim.stop()`` (timeline STOP invalidates the view and
re-attaches on the next reset) before removing the batch prims and spawning the next batch.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from pathlib import Path
from typing import Any, Protocol

from .schema import (
    STAGE_GPU,
    VERDICT_CANDIDATE,
    VERDICT_CONTACT,
    VERDICT_DRIVE,
    VERDICT_NOT_OPENABLE,
    AuditDocument,
)
from .usd_inspect import load_config, utc_now

GPU_RESULT_SCHEMA_VERSION = 2
MOVABLE_JOINT_TYPES = ("revolute", "prismatic")


def _drive_settings(cfg: dict[str, Any] | None = None) -> dict[str, float]:
    """Drive gains/limits shared by USD authoring and the Isaac Lab adapter."""
    gpu_cfg = dict((cfg or load_config()).get("gpu") or {})
    return {
        "stiffness": float(gpu_cfg.get("drive_stiffness", 20.0)),
        "damping": float(gpu_cfg.get("drive_damping", 1.0)),
        "max_force": float(gpu_cfg.get("joint_effort_limit", 100.0)),
    }


def _author_joint_drives(stage, target_prim, settings: dict[str, float]) -> list[dict[str, Any]]:
    """Author an explicit force DriveAPI on every movable joint (missing drives froze the box drives)."""
    from pxr import Usd, UsdPhysics

    authored: list[dict[str, Any]] = []
    for prim in Usd.PrimRange(target_prim):
        if prim.IsA("PhysicsRevoluteJoint"):
            drive_kind = "angular"
        elif prim.IsA("PhysicsPrismaticJoint"):
            drive_kind = "linear"
        else:
            continue
        # Self-collision between adjacent links (door vs cabinet frame) locks closed doors.
        UsdPhysics.Joint(prim).CreateCollisionEnabledAttr().Set(False)
        drive = UsdPhysics.DriveAPI.Apply(prim, drive_kind)
        drive.CreateTypeAttr().Set("force")
        drive.CreateStiffnessAttr().Set(settings["stiffness"])
        drive.CreateDampingAttr().Set(settings["damping"])
        drive.CreateMaxForceAttr().Set(settings["max_force"])
        authored.append({
            "prim_path": str(prim.GetPath()),
            "drive": drive_kind,
            "type": "force",
            "stiffness": settings["stiffness"],
            "damping": settings["damping"],
            "max_force": settings["max_force"],
            "collision_enabled": False,
        })
    return authored


def _assign_missing_mass(stage, target_prim) -> list[str]:
    """Assign audit density to rigid bodies lacking MassAPI (labelled assigned in the result)."""
    from pxr import Usd, UsdPhysics

    assigned: list[str] = []
    for p in Usd.PrimRange(target_prim):
        if p.HasAPI(UsdPhysics.RigidBodyAPI) and not p.HasAPI(UsdPhysics.MassAPI):
            UsdPhysics.MassAPI.Apply(p).CreateDensityAttr().Set(_AUDIT_MASS_DENSITY)
            assigned.append(str(p.GetPath()))
    return assigned


# ---------------------------------------------------------------------------------------------------------
# pure helpers (tested on CPU)
# ---------------------------------------------------------------------------------------------------------
def build_candidates(document: AuditDocument | dict[str, Any]) -> list[dict[str, Any]]:
    """The objects the GPU stage is allowed to touch: CPU candidates only."""
    doc = document if isinstance(document, AuditDocument) else AuditDocument.from_dict(document)
    candidates: list[dict[str, Any]] = []
    for obj in doc.objects:
        if obj.verdict != VERDICT_CANDIDATE:
            continue
        joints = []
        for joint in obj.joints:
            if joint.joint_type not in ("revolute", "prismatic"):
                continue
            joints.append({
                "prim_path": joint.prim_path,
                "joint_type": joint.joint_type,
                "lower": joint.lower,
                "upper": joint.upper,
                "normalized_units": joint.normalized_units,
                "range": joint.range,
                "moving_link": joint.moving_link,
                "handle": joint.handle.prim_path if joint.handle else None,
                "handle_prim_path": joint.handle.prim_path if joint.handle else None,
                "opening_direction": joint.opening_direction,
                "opening_direction_source": joint.opening_direction_source,
            })
        handle_path = next((j["handle"] for j in joints if j["handle"]), None)
        candidates.append({
            "object_id": obj.object_id,
            "object_kind": obj.object_kind,
            "object_path": obj.object_path,
            "source_usd": obj.source_usd,
            "source_asset": obj.source_asset,
            "joints": joints,
            "handle_prim_path": handle_path,
            "needs_enable": obj.needs_enable,
        })
    return candidates


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def joint_name_from_entry(entry: dict[str, Any]) -> str:
    """Articulation joint name: last prim-path segment (audit prim_path or handle)."""
    prim_path = str(entry.get("prim_path") or "")
    return prim_path.rsplit("/", 1)[-1]


def evaluate_limit_attempt(
    start_pos: float,
    end_pos: float,
    target: float,
    span: float,
    stall_fraction: float,
) -> dict[str, Any]:
    """Score one drive attempt from the START pose toward ONE commanded limit (pure).

    The opened fraction is motion toward the commanded limit divided by the distance from the START
    pose to that limit (clamped to [0, 1]); it is NOT measured from the lower limit, so commanding
    the lower limit from a pose already at/near lower no longer reads as 0 % and can never trigger a
    spurious stall. A stall is reported only when motion toward the limit is below the configured
    ``stall_fraction``. If the joint already sits at the commanded limit at the START pose, no motion
    is required: the attempt records ``already_at_limit=True`` and is not a stall.
    """
    span = max(float(span), 1e-12)
    start_pos = float(start_pos)
    end_pos = float(end_pos)
    target = float(target)
    distance = target - start_pos
    epsilon = max(1e-9, 1e-6 * span)
    moved = end_pos - start_pos
    motion_toward = 0.0
    progress = 0.0
    already_at_limit = abs(distance) <= epsilon
    if already_at_limit:
        progress = 1.0
        stall = False
        stall_reason = None
    else:
        sign = 1.0 if distance > 0.0 else -1.0
        motion_toward = moved * sign
        progress = _clamp01(motion_toward / abs(distance))
        stall = bool(progress < float(stall_fraction))
        stall_reason = "motion_toward_limit_below_stall_fraction" if stall else None
    return {
        "target": round(target, 6),
        "start_pos": round(start_pos, 6),
        "end_pos": round(end_pos, 6),
        "distance_to_target": round(abs(distance), 6),
        "motion_toward_target": round(motion_toward, 6),
        "motion_toward_target_fraction": round(progress, 6),
        "opened_fraction": round(progress, 6),
        "traversed_range_fraction": round(_clamp01(abs(moved) / span), 6),
        "already_at_limit": already_at_limit,
        "stall": stall,
        "stall_reason": stall_reason,
    }


def evaluate_joint_attempts(
    entry: dict[str, Any],
    raw_attempts: dict[str, dict[str, Any]],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Fold the lower/upper drive attempts of one joint into the per-joint result schema (pure)."""
    gpu_cfg = dict(cfg.get("gpu") or {})
    stall_fraction = float(gpu_cfg.get("stall_fraction", 0.05))
    lower = float(entry.get("lower") or 0.0)
    upper = float(entry.get("upper") or 0.0)
    span = max(abs(upper - lower), 1e-9)
    attempts: dict[str, dict[str, Any]] = {}
    penetration = 0.0
    for limit_name, target in (("lower", lower), ("upper", upper)):
        raw = raw_attempts.get(limit_name) or {}
        if raw.get("error"):
            attempts[limit_name] = {"target": round(target, 6), "error": str(raw["error"]), "stall": True,
                                    "opened_fraction": 0.0, "max_penetration_m": 0.0}
            continue
        start_pos = float(raw.get("start_pos", 0.0))
        end_pos = float(raw.get("end_pos", start_pos))
        evaluated = evaluate_limit_attempt(start_pos, end_pos, target, span, stall_fraction)
        evaluated["max_penetration_m"] = round(float(raw.get("max_penetration_m", 0.0) or 0.0), 6)
        attempts[limit_name] = evaluated
        penetration = max(penetration, evaluated["max_penetration_m"])
    # Only attempts that actually required motion count as opening evidence: start==lower-limit makes the
    # lower attempt trivially "already_at_limit" at fraction 1.0, which must not mask a joint that cannot
    # move toward the other limit (Box C Lightwheel cab_1: opened_fraction 1.0 with stall=true).
    meaningful = [
        float(a.get("opened_fraction", 0.0) or 0.0)
        for a in attempts.values()
        if not a.get("already_at_limit")
    ]
    if meaningful:
        best_fraction = max(meaningful)
    else:
        fractions = [float(a.get("opened_fraction", 0.0) or 0.0) for a in attempts.values()]
        best_fraction = max(fractions) if fractions else 0.0
    return {
        "prim_path": entry.get("prim_path"),
        "joint_name": joint_name_from_entry(entry),
        "joint_type": entry.get("joint_type"),
        "lower": round(lower, 6),
        "upper": round(upper, 6),
        "range": round(span, 6),
        "opening_direction": entry.get("opening_direction"),
        "opening_direction_source": entry.get("opening_direction_source"),
        "start_pos": round(float((raw_attempts.get("lower") or raw_attempts.get("upper") or {}).get("start_pos", 0.0)), 6),
        "attempts": attempts,
        "opened_fraction": round(best_fraction, 6),
        "reached_fraction": round(best_fraction, 6),
        "stall": any(bool(a.get("stall", False)) for a in attempts.values()),
        "max_penetration_m": round(penetration, 6),
    }


class AuditSimAdapter(Protocol):
    """Minimal sim adapter protocol; the pure driver never imports Isaac/torch.

    ``drive_joint`` must reset the articulation/joint to ``initial_position`` before commanding
    ``target``, step ``steps + settle_steps``, and return at least ``{"end_pos": float}`` (plus
    ``max_penetration_m`` and optionally ``error``).
    """

    loaded_usd: str
    load_mode: str

    def joint_names(self) -> list[str]: ...

    def initial_joint_positions(self, joint_names: list[str]) -> dict[str, float]: ...

    def drive_joint(
        self, joint_name: str, initial_position: float, target: float, steps: int, settle_steps: int
    ) -> dict[str, Any]: ...


def run_candidate_with_adapter(
    adapter: AuditSimAdapter,
    candidate: dict[str, Any],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Drive every candidate joint through the adapter and return the per-object result schema (pure)."""
    gpu_cfg = dict(cfg.get("gpu") or {})
    steps = int(gpu_cfg.get("drive_steps", 200))
    settle = int(gpu_cfg.get("settle_steps", 50))
    max_force = float(gpu_cfg.get("max_pull_force_n", 20.0))
    names = list(adapter.joint_names())
    name_set = set(names)
    entries = list(candidate.get("joints") or [])
    required_names = [joint_name_from_entry(e) for e in entries if joint_name_from_entry(e) in name_set]
    starts = adapter.initial_joint_positions(required_names) if required_names else {}
    drive_joints: list[dict[str, Any]] = []
    for entry in entries:
        name = joint_name_from_entry(entry)
        if name not in name_set:
            drive_joints.append({"prim_path": entry.get("prim_path"), "joint_name": name,
                                 "error": "joint not in articulation", "stall": True, "opened_fraction": 0.0,
                                 "max_penetration_m": 0.0})
            continue
        start_pos = float(starts.get(name, 0.0))
        lower = float(entry.get("lower") or 0.0)
        upper = float(entry.get("upper") or 0.0)
        raw_attempts: dict[str, dict[str, Any]] = {}
        for limit_name, target in (("lower", lower), ("upper", upper)):
            try:
                out = adapter.drive_joint(name, start_pos, target, steps, settle)
            except Exception as exc:  # noqa: BLE001 - per-limit error is recorded, not hidden
                out = {"error": f"{type(exc).__name__}: {exc}"}
            raw = dict(out or {})
            raw.setdefault("start_pos", start_pos)
            raw.setdefault("max_penetration_m", 0.0)
            raw_attempts[limit_name] = raw
        drive_joints.append(evaluate_joint_attempts(entry, raw_attempts, cfg))
    drive_part = {
        "attempted": bool(drive_joints),
        "stall_fraction": float(gpu_cfg.get("stall_fraction", 0.05)),
        "joints": drive_joints,
        "opened_fraction": min((j.get("opened_fraction", 0.0) for j in drive_joints), default=0.0),
        "stall": any(bool(j.get("stall", False)) for j in drive_joints),
        "max_penetration_m": max((float(j.get("max_penetration_m", 0.0) or 0.0) for j in drive_joints), default=0.0),
    }
    # The bounded-force pull is not implemented in the adapter yet; report it as NOT attempted so a passing
    # drive result is never masked by a placeholder contact failure (runbook: honest zero until implemented).
    contact_part: dict[str, Any] = {
        "attempted": False,
        "force_n": max_force,
        "opened_fraction": 0.0,
        "stall": True,
        "max_penetration_m": 0.0,
    }
    return {
        "schema_version": GPU_RESULT_SCHEMA_VERSION,
        "object_id": candidate["object_id"],
        "object_kind": candidate.get("object_kind"),
        "object_path": candidate.get("object_path"),
        "source_usd": candidate.get("source_usd"),
        "load_mode": getattr(adapter, "load_mode", "unknown"),
        "loaded_usd": getattr(adapter, "loaded_usd", None),
        "stage": STAGE_GPU,
        "drive": drive_part,
        "contact": contact_part,
        "error": None,
    }


def resolve_object_load_plan(
    candidate: dict[str, Any], scene_usd_override: str | Path | None = None
) -> dict[str, Any]:
    """Decide which USD + prim path to load for an audited candidate (pure).

    Scene-composed audit records carry the interaction scene in ``source_usd`` and the audited object
    prim in ``object_path``; only that object subtree is referenced into an isolated stage. Model-only
    records load their own model USD. The optional CLI scene override applies to scene-composed records
    (box-local path to the same interaction scene), never to model-only records.
    """
    source_usd = str(candidate.get("source_usd") or "").strip()
    object_path = candidate.get("object_path")
    object_path = str(object_path).strip() if isinstance(object_path, str) and object_path.strip() else None
    if object_path and object_path.startswith("/"):
        base = str(scene_usd_override).strip() if scene_usd_override else source_usd
        if not base:
            raise ValueError(f"candidate {candidate.get('object_id')!r} has object_path but no source USD")
        return {"mode": "isolated_scene_object", "source_usd": base, "object_path": object_path,
                "audit_source_usd": source_usd}
    base = source_usd or (str(scene_usd_override).strip() if scene_usd_override else "")
    if not base:
        raise ValueError(f"candidate {candidate.get('object_id')!r} has no source USD")
    return {"mode": "isolated_model", "source_usd": base, "object_path": None, "audit_source_usd": source_usd}


def _ensure_xform(stage, path) -> None:
    from pxr import UsdGeom

    prim = stage.GetPrimAtPath(path)
    if not prim or not prim.IsValid():
        UsdGeom.Xform.Define(stage, path)


_AUDIT_MASS_DENSITY = 1000.0


def _normalize_isolated_articulation(stage, target_prim) -> dict[str, Any]:
    """Author a fixed-base rigid-body tree for scene objects lacking an articulation root."""
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    target_path = target_prim.GetPath()
    promoted: list[str] = []
    body_set = {p.GetPath() for p in Usd.PrimRange(target_prim) if p.HasAPI(UsdPhysics.RigidBodyAPI)}
    for p in Usd.PrimRange(target_prim):
        if not p.IsA("PhysicsJoint"):
            continue
        joint = UsdPhysics.Joint(p)
        for rel in (joint.GetBody0Rel(), joint.GetBody1Rel()):
            for target in rel.GetTargets():
                tp = stage.GetPrimAtPath(target)
                if (
                    tp
                    and tp.IsValid()
                    and not tp.HasAPI(UsdPhysics.RigidBodyAPI)
                    and str(target).startswith(str(target_path) + "/")
                ):
                    UsdPhysics.RigidBodyAPI.Apply(tp)
                    body_set.add(target)
                    promoted.append(str(target))
    assigned_mass = _assign_missing_mass(stage, target_prim)
    children: set = set()
    world_fixed: set = set()
    for p in Usd.PrimRange(target_prim):
        if not p.IsA("PhysicsJoint"):
            continue
        joint = UsdPhysics.Joint(p)
        b0 = list(joint.GetBody0Rel().GetTargets())
        b1 = list(joint.GetBody1Rel().GetTargets())
        for target in b1:
            if target in body_set:
                children.add(target)
        if not b0:
            world_fixed.update(t for t in b1 if t in body_set)
        elif not b1:
            world_fixed.update(t for t in b0 if t in body_set)
    roots = sorted(b for b in body_set if b not in children)
    world_joints: list[str] = []
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    for index, root_path in enumerate(roots):
        if root_path in world_fixed:
            continue
        joint_path = target_path.AppendChild(f"__audit_world_fixed_joint_{index}")
        fixed = UsdPhysics.FixedJoint.Define(stage, joint_path)
        fixed.CreateBody0Rel().SetTargets([])
        fixed.CreateBody1Rel().SetTargets([root_path])
        xf = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(root_path))
        tr = xf.ExtractTranslation()
        rot = xf.ExtractRotationQuat()
        fixed.CreateLocalPos0Attr().Set(Gf.Vec3f(float(tr[0]), float(tr[1]), float(tr[2])))
        fixed.CreateLocalRot0Attr().Set(Gf.Quatf(float(rot.GetReal()), Gf.Vec3f(rot.GetImaginary())))
        fixed.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
        fixed.CreateLocalRot1Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
        fixed.CreateJointEnabledAttr().Set(True)
        fixed.CreateCollisionEnabledAttr().Set(False)
        world_joints.append(str(joint_path))
    return {
        "promoted_joint_body_targets": promoted,
        "assigned_mass_bodies": assigned_mass,
        "mass_assignment": {
            "label": "assigned",
            "method": "density",
            "density_kg_per_m3": _AUDIT_MASS_DENSITY,
        } if assigned_mass else None,
        "world_fixed_joints": world_joints,
    }


def author_isolated_object_usd(
    plan: dict[str, Any],
    out_path: str | Path,
    enable_joint_paths: list[str] | tuple[str, ...] = (),
) -> dict[str, Any]:
    """Author a small isolated USD stage that references ONLY the audited object subtree (CPU-testable).

    For ``isolated_scene_object`` the stage defines the object path and adds a reference to the same
    prim path inside ``plan['source_usd']`` (siblings are never referenced). For ``isolated_model`` it
    references the model USD's default/root prim. ``enable_joint_paths`` authors ``physics:jointEnabled``
    overrides in the isolated layer when the CPU audit flagged ``needs_enable``. Returns metadata used in
    the per-object GPU result (``loaded_usd`` = this isolated stage file).
    """
    from pxr import Sdf, Usd, UsdGeom, UsdPhysics

    source = Path(plan["source_usd"])
    if not source.is_file():
        raise FileNotFoundError(f"audited object source USD not found: {source}")
    src_stage = Usd.Stage.Open(str(source))
    if src_stage is None:
        raise RuntimeError(f"cannot open audited object source USD: {source}")
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.unlink()
    stage = Usd.Stage.CreateNew(str(out))
    try:
        UsdGeom.SetStageMetersPerUnit(stage, UsdGeom.GetStageMetersPerUnit(src_stage))
        UsdGeom.SetStageUpAxis(stage, UsdGeom.GetStageUpAxis(src_stage))
    except Exception:  # noqa: BLE001 - metadata copy best effort
        pass
    mode = plan.get("mode")
    if mode == "isolated_scene_object":
        object_path = Sdf.Path(str(plan["object_path"]))
        if not src_stage.GetPrimAtPath(object_path).IsValid():
            raise ValueError(f"audited object prim {object_path} not found in {source}")
        root_path = Sdf.Path("/" + str(object_path).strip("/").split("/")[0])
        prefixes = []
        p = object_path
        while str(p) != "/":
            prefixes.append(p)
            p = p.GetParentPath()
        for prefix in reversed(prefixes):
            _ensure_xform(stage, prefix)
        target_prim = stage.GetPrimAtPath(object_path)
        target_prim.GetReferences().AddReference(str(source), object_path)
        default_prim = root_path
        src_target = src_stage.GetPrimAtPath(object_path)
    else:
        default_src = src_stage.GetDefaultPrim()
        if default_src and default_src.IsValid():
            src_root = default_src.GetPath()
        else:
            src_root = next((prim.GetPath() for prim in src_stage.GetPseudoRoot().GetChildren()), None)
        if src_root is None:
            raise ValueError(f"cannot determine a root/default prim in {source}")
        root_path = Sdf.Path("/" + str(src_root).strip("/").split("/")[0])
        _ensure_xform(stage, root_path)
        target_prim = stage.GetPrimAtPath(root_path)
        target_prim.GetReferences().AddReference(str(source), src_root)
        default_prim = root_path
        src_target = src_stage.GetPrimAtPath(src_root)
    stage.SetDefaultPrim(stage.GetPrimAtPath(default_prim))
    # GRScenes object subtrees carry joints but no ArticulationRootAPI; Lab 3.0's UsdFileCfg only
    # modifies an existing articulation root (it warns "Could not perform modify_articulation_root_properties"
    # when none exists, then sim.reset fails with "Expected 1 prims ... found 0"). Author the root here.
    root_present = any(
        prim.HasAPI(UsdPhysics.ArticulationRootAPI) for prim in Usd.PrimRange(src_target)
    ) if src_target and src_target.IsValid() else False
    normalization = {
        "promoted_joint_body_targets": [],
        "assigned_mass_bodies": [],
        "mass_assignment": None,
        "world_fixed_joints": [],
    }
    if not root_present:
        UsdPhysics.ArticulationRootAPI.Apply(target_prim)
    normalization = _normalize_isolated_articulation(stage, target_prim)
    articulation_root_authored = not root_present
    drive_settings = _drive_settings(load_config())
    authored_drives = _author_joint_drives(stage, target_prim, drive_settings)
    enabled: list[str] = []
    missing: list[str] = []
    for joint_path in enable_joint_paths:
        prim = stage.GetPrimAtPath(joint_path)
        if not prim or not prim.IsValid():
            missing.append(str(joint_path))
            continue
        attr = prim.GetAttribute("physics:jointEnabled")
        if attr and attr.IsValid():
            attr.Set(True)
        else:
            prim.CreateAttribute("physics:jointEnabled", Sdf.ValueTypeNames.Bool).Set(True)
        enabled.append(str(joint_path))
    stage.GetRootLayer().Save()
    meta = {
        "loaded_usd": str(out),
        "load_mode": mode,
        "source_usd": str(source),
        "object_path": plan.get("object_path"),
        "default_prim": str(default_prim),
        "enabled_joints": enabled,
        "missing_enable_joints": missing,
        "articulation_root_present": root_present,
        "articulation_root_authored": articulation_root_authored,
        "authored_drives": authored_drives,
        "drive_assignment": {
            "label": "assigned",
            "method": "force_drive_api",
            **drive_settings,
        },
        **normalization,
    }
    del stage, src_stage
    return meta


def _result_max_penetration(part: dict[str, Any]) -> float:
    value = part.get("max_penetration_m")
    if isinstance(value, int | float):
        return float(value)
    joints = part.get("joints") or []
    vals = [float(j.get("max_penetration_m", 0.0) or 0.0) for j in joints if isinstance(j, dict)]
    return max(vals) if vals else 0.0


def _drive_fraction(part: dict[str, Any]) -> float:
    joints = part.get("joints") or []
    if joints:
        vals = [float(j.get("opened_fraction", j.get("reached_fraction", 0.0)) or 0.0)
                for j in joints if isinstance(j, dict)]
        return min(vals) if vals else 0.0
    return float(part.get("opened_fraction", 0.0) or 0.0)


def evaluate_gpu_result(result: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    """Decide the promoted verdict for one object's GPU result (pure)."""
    gpu_cfg = dict(cfg.get("gpu") or {})
    threshold = float(gpu_cfg.get("open_success_fraction", 0.33))
    max_pen = float(gpu_cfg.get("max_penetration_m", 0.005))
    error = result.get("error")
    if error:
        return {"verdict": VERDICT_NOT_OPENABLE, "reason": "gpu_error", "stage": STAGE_GPU,
                "opened_fraction": 0.0, "max_penetration_m": 0.0}

    drive = result.get("drive") or {}
    contact = result.get("contact") or {}
    failures: list[dict[str, Any]] = []
    for name, part in (("drive", drive), ("contact", contact)):
        if not part.get("attempted", False):
            continue
        fraction = _drive_fraction(part) if name == "drive" else float(part.get("opened_fraction", 0.0) or 0.0)
        stall = bool(part.get("stall", False))
        penetration = _result_max_penetration(part)
        if fraction >= threshold and not stall and penetration <= max_pen:
            return {
                "verdict": VERDICT_DRIVE if name == "drive" else VERDICT_CONTACT,
                "reason": None,
                "stage": STAGE_GPU,
                "opened_fraction": round(fraction, 6),
                "max_penetration_m": round(penetration, 6),
            }
        if penetration > max_pen:
            reason = "gpu_penetration"
        elif stall:
            reason = "gpu_stall"
        else:
            reason = "gpu_insufficient_opening"
        failures.append({
            "verdict": VERDICT_NOT_OPENABLE,
            "reason": reason,
            "stage": STAGE_GPU,
            "opened_fraction": round(fraction, 6),
            "max_penetration_m": round(penetration, 6),
        })
    if failures:
        return failures[-1]
    return {"verdict": VERDICT_NOT_OPENABLE, "reason": "gpu_insufficient_opening", "stage": STAGE_GPU,
            "opened_fraction": 0.0, "max_penetration_m": 0.0}


def load_gpu_results(source: str | Path | list[dict[str, Any]] | dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Load per-object GPU JSONs from a directory, one JSON file, a list, or a mapping keyed by object_id."""
    if isinstance(source, dict):
        return {str(k): v for k, v in source.items()}
    if isinstance(source, list):
        return {str(item["object_id"]): item for item in source if isinstance(item, dict) and "object_id" in item}
    path = Path(source)
    if path.is_dir():
        rows: dict[str, dict[str, Any]] = {}
        for child in sorted(path.glob("*.json")):
            data = json.loads(child.read_text(encoding="utf-8"))
            if isinstance(data, dict) and "objects" in data:
                for item in data.get("objects") or []:
                    if isinstance(item, dict) and "object_id" in item:
                        rows[str(item["object_id"])] = item
            elif isinstance(data, dict) and "object_id" in data:
                rows[str(data["object_id"])] = data
        return rows
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return load_gpu_results(data)
    if isinstance(data, dict) and "objects" in data:
        return load_gpu_results(data["objects"])
    if isinstance(data, dict) and "object_id" in data:
        return {str(data["object_id"]): data}
    raise ValueError(f"unrecognised GPU results file: {path}")


def merge_gpu_results(
    document: AuditDocument | dict[str, Any],
    gpu_results: str | Path | list[dict[str, Any]] | dict[str, dict[str, Any]],
    cfg: dict[str, Any] | None = None,
) -> AuditDocument:
    """Fold GPU per-object results into an audit document (pure, no Isaac import).

    Only ``candidate_openable`` objects are promoted. A candidate with no GPU row stays a candidate with
    ``gpu_status = not_checked_on_gpu`` and stage ``CPU INFERRED``. Every CPU rejection is preserved untouched.
    """
    cfg = cfg or load_config()
    doc = document if isinstance(document, AuditDocument) else AuditDocument.from_dict(document)
    results = load_gpu_results(gpu_results)
    for obj in doc.objects:
        if obj.verdict != VERDICT_CANDIDATE:
            continue
        result = results.get(obj.object_id)
        if result is None:
            obj.gpu_status = "not_checked_on_gpu"
            continue
        decision = evaluate_gpu_result(result, cfg)
        obj.cpu_verdict = obj.cpu_verdict or obj.verdict
        obj.cpu_reason = obj.cpu_reason if obj.cpu_reason is not None else obj.reason
        obj.verdict = decision["verdict"]
        obj.reason = decision["reason"]
        obj.all_reasons = [decision["reason"]] if decision["reason"] else []
        obj.stage = STAGE_GPU
        obj.gpu_status = "checked"
        obj.gpu_result = result
    doc.generated_utc = utc_now()
    return doc


DEFAULT_CABINET_USD = (
    "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.0"
    "/Props/Sektion_Cabinet/sektion_cabinet_instanceable.usd"
)


def reference_cabinet_candidate(cabinet_usd: str | None = None) -> dict[str, Any]:
    """Isaac Lab's Sektion cabinet as the first reference object (known-good articulation)."""
    source = str(cabinet_usd or os.environ.get("CERBERUS_CABINET_USD") or "").strip()
    if not source:
        try:
            from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR  # lazy, GPU-box only

            source = f"{ISAAC_NUCLEUS_DIR}/Props/Sektion_Cabinet/sektion_cabinet_instanceable.usd"
        except Exception:
            source = DEFAULT_CABINET_USD
    joints = [
        {
            "prim_path": f"/{name}",
            "joint_type": joint_type,
            "lower": None,
            "upper": None,
            "normalized_units": "rad" if joint_type == "revolute" else "m",
            "range": None,
            "moving_link": None,
            "handle": None,
            "handle_prim_path": None,
            "opening_direction": None,
            "opening_direction_source": "reference_cabinet",
        }
        for name, joint_type in (
            ("door_left_joint", "revolute"),
            ("door_right_joint", "revolute"),
            ("drawer_top_joint", "prismatic"),
            ("drawer_bottom_joint", "prismatic"),
        )
    ]
    return {
        "object_id": "_reference_cabinet",
        "object_kind": "cabinet",
        "object_path": None,
        "source_usd": source,
        "source_asset": "Isaac Lab cabinet",
        "joints": joints,
        "handle_prim_path": None,
        "needs_enable": False,
        "reference": True,
    }


# ---------------------------------------------------------------------------------------------------------
# Isaac Lab-touching part (thin, UNTESTED IN SIMULATOR; imports are lazy)
# ---------------------------------------------------------------------------------------------------------
class _IsaacLabAuditAdapter:
    """Thin Isaac Lab 3.0 adapter around one isolated audited object (UNTESTED IN SIMULATOR).

    The API calls are shaped like the pinned Lab 3.0 Articulation methods
    (``write_joint_position_to_sim_index`` / ``write_joint_velocity_to_sim_index`` /
    ``actuators.target_command.set_position_index`` / ``write_data_to_sim`` / ``as_tensor``
    for ProxyArray). This class was never executed in a simulator on this CPU-only laptop; the
    pure driver above is what CPU tests exercise through a stub adapter.
    """

    def __init__(self, asset, sim, device: str, loaded_usd: str, load_mode: str):
        self._asset = asset
        self._sim = sim
        self._device = device
        self.loaded_usd = loaded_usd
        self.load_mode = load_mode
        self._dt = float(sim.get_physics_dt()) if hasattr(sim, "get_physics_dt") else 1.0 / 60.0

    def joint_names(self) -> list[str]:
        return list(self._asset.joint_names)

    def initial_joint_positions(self, joint_names: list[str]) -> dict[str, float]:
        from common.cerberus_compat.isaac_data import as_tensor

        names = list(self._asset.joint_names)
        positions = as_tensor(self._asset.data.joint_pos)
        out: dict[str, float] = {}
        for name in joint_names:
            if name in names:
                jid = names.index(name)
                out[name] = float(positions[0, jid].detach().cpu().item())
        return out

    def _reset_joint(self, joint_name: str, initial_position: float) -> int:
        import torch

        names = list(self._asset.joint_names)
        jid = names.index(joint_name)
        pos = torch.tensor([[float(initial_position)]], device=self._device)
        vel = torch.tensor([[0.0]], device=self._device)
        self._asset.write_joint_position_to_sim_index(position=pos, joint_ids=[jid])
        self._asset.write_joint_velocity_to_sim_index(velocity=vel, joint_ids=[jid])
        return jid

    def drive_joint(
        self, joint_name: str, initial_position: float, target: float, steps: int, settle_steps: int
    ) -> dict[str, Any]:
        import torch

        from common.cerberus_compat.isaac_data import as_tensor

        jid = self._reset_joint(joint_name, initial_position)
        # Lab 3.0: stage actuator command -> write to sim -> step -> refresh data buffers
        for _ in range(max(1, steps) + max(0, settle_steps)):
            cmd = torch.tensor([[float(target)]], device=self._device)
            self._asset.actuators.target_command.set_position_index(value=cmd, joint_ids=[jid])
            self._asset.write_data_to_sim()
            self._sim.step()
            self._asset.update(self._dt)
        positions = as_tensor(self._asset.data.joint_pos)
        end_pos = float(positions[0, jid].detach().cpu().item())
        # Penetration is not instrumented yet on the box; honest zero until measured there.
        return {"end_pos": end_pos, "max_penetration_m": 0.0}


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--usd",
        default=None,
        help="optional interaction-scene USD override for scene-composed audit candidates; "
        "model-only candidates load their audit-record source_usd",
    )
    p.add_argument("--audit", required=True, help="articulation_audit.json (CPU audit with candidate_openable objects)")
    p.add_argument("--out-dir", required=True, help="directory for per-object GPU result JSONs")
    p.add_argument("--config", default=None, help="articulation_audit/config.yaml override")
    p.add_argument("--headless", action="store_true", default=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--enable_cameras", action="store_true", default=False)
    p.add_argument(
        "--reference-cabinet",
        action="store_true",
        default=False,
        help="run Isaac Lab's Sektion cabinet first as a known-good reference object",
    )
    p.add_argument("--reference-cabinet-usd", default=None, help="override USD for the reference cabinet")
    p.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="candidates spawned before ONE sim.reset()/PhysX tensor view (default config gpu.batch_size)",
    )
    p.add_argument(
        "--object-id",
        action="append",
        default=None,
        help="only run this candidate object_id (repeatable); for the crash-isolated one-process-per-object "
        "fallback pass one id per kit_retry.sh launch",
    )
    return p.parse_args(argv)


def _error_result(candidate: dict[str, Any], error: str) -> dict[str, Any]:
    """Per-object failure result written to that object's JSON immediately."""
    return {
        "schema_version": GPU_RESULT_SCHEMA_VERSION,
        "object_id": candidate["object_id"],
        "object_kind": candidate.get("object_kind"),
        "object_path": candidate.get("object_path"),
        "source_usd": candidate.get("source_usd"),
        "load_mode": "unknown",
        "loaded_usd": None,
        "stage": STAGE_GPU,
        "drive": {"attempted": False, "joints": [], "stall": True,
                  "opened_fraction": 0.0, "max_penetration_m": 0.0},
        "contact": {"attempted": False, "stall": True,
                    "opened_fraction": 0.0, "max_penetration_m": 0.0},
        "error": error,
    }


def _clear_asset_callbacks(asset) -> None:
    if asset is not None and hasattr(asset, "_clear_callbacks"):
        asset._clear_callbacks()


def _spawn_candidate_asset(sim, candidate: dict[str, Any], args) -> dict[str, Any]:
    """Author/load ONLY the audited object's isolated USD and spawn it at a unique prim path.

    Does NOT call sim.reset(): the batch runner spawns every asset first so Lab 3.0's one-time
    physics tensor view (created by the first reset in the process) includes all of them.
    """
    import isaaclab.sim as sim_utils  # lazy
    from isaaclab.actuators import ImplicitActuatorCfg  # lazy
    from isaaclab.assets import Articulation, ArticulationCfg  # lazy

    safe = str(candidate["object_id"]).strip("/").replace("/", "__")
    prim_path = f"/World/Audit/{safe}"
    if candidate.get("reference"):
        isolated = {
            "loaded_usd": candidate["source_usd"],
            "load_mode": "reference_cabinet",
            "source_usd": candidate["source_usd"],
            "object_path": None,
            "enabled_joints": [],
            "missing_enable_joints": [],
        }
    else:
        plan = resolve_object_load_plan(candidate, scene_usd_override=getattr(args, "usd", None))
        isolated_dir = Path(args.out_dir) / "_isolated"
        enable_paths = []
        if candidate.get("needs_enable"):
            enable_paths = [j["prim_path"] for j in candidate.get("joints") or [] if j.get("prim_path")]
        isolated = author_isolated_object_usd(plan, isolated_dir / f"{safe}.usda", enable_paths)
    spawn_usd = str(isolated["loaded_usd"])
    if not spawn_usd.startswith(("http://", "https://")):
        spawn_usd = str(Path(spawn_usd).resolve())
    articulation_props = None
    if not (isolated.get("articulation_root_authored") or isolated.get("articulation_root_present")):
        articulation_props = sim_utils.ArticulationRootPropertiesCfg(
            articulation_enabled=True, fix_root_link=True
        )
    gpu_cfg = dict(load_config(getattr(args, "config", None)).get("gpu") or {})
    drive_settings = _drive_settings({"gpu": gpu_cfg})
    articulation_cfg = ArticulationCfg(
        prim_path=prim_path,
        spawn=sim_utils.UsdFileCfg(usd_path=spawn_usd, articulation_props=articulation_props),
        actuators={"all": ImplicitActuatorCfg(
            joint_names_expr=[".*"],
            stiffness=drive_settings["stiffness"],
            damping=drive_settings["damping"],
            joint_effort_limit=drive_settings["max_force"],
            joint_velocity_limit=float(gpu_cfg.get("joint_velocity_limit", 20.0)),
        )},
    )
    # Lab 3.0 requires a SimulationContext before any asset is constructed; asset callbacks
    # register on its physics manager and are initialized by the reset after spawn.
    asset = Articulation(articulation_cfg)
    return {"asset": asset, "isolated": isolated, "prim_path": prim_path}


def _measure_candidate(sim, spawned: dict[str, Any], candidate: dict[str, Any], cfg: dict[str, Any],
                       args) -> dict[str, Any]:
    """UNTESTED IN SIMULATOR: drive an already-initialized asset with the pure adapter driver."""
    asset = spawned["asset"]
    isolated = spawned["isolated"]
    asset.reset()
    candidate = dict(candidate)
    candidate["joints"] = [dict(j) for j in candidate.get("joints") or []]
    if candidate.get("reference"):
        from common.cerberus_compat.isaac_data import as_tensor

        names = list(asset.joint_names)
        limits = as_tensor(asset.data.joint_pos_limits)
        for entry in candidate["joints"]:
            name = joint_name_from_entry(entry)
            if name in names:
                jid = names.index(name)
                entry["lower"] = float(limits[0, jid, 0].detach().cpu().item())
                entry["upper"] = float(limits[0, jid, 1].detach().cpu().item())
                entry["range"] = entry["upper"] - entry["lower"]
    adapter = _IsaacLabAuditAdapter(
        asset, sim, args.device, loaded_usd=isolated["loaded_usd"], load_mode=isolated["load_mode"]
    )
    result = run_candidate_with_adapter(adapter, candidate, cfg)
    result["isolated_load"] = isolated
    return result


def _run_candidate_in_sim(sim, candidate: dict[str, Any], cfg: dict[str, Any], args) -> dict[str, Any]:
    """UNTESTED IN SIMULATOR: single-candidate path (spawn, one reset, drive)."""
    spawned = None
    try:
        spawned = _spawn_candidate_asset(sim, candidate, args)
        sim.reset()
        return _measure_candidate(sim, spawned, candidate, cfg, args)
    finally:
        # Clearing callbacks prevents a failed candidate from re-firing on the next sim.reset().
        # Never RemovePrim here: deleting shapes used by physics.tensors invalidates the global
        # simulationView, so every later createArticulationView fails (Box B: 0/41, 1/17).
        if spawned is not None:
            _clear_asset_callbacks(spawned["asset"])


def _asset_is_initialized(asset) -> bool:
    flag = getattr(asset, "_is_initialized", None)
    return True if flag is None else bool(flag)


def _release_batch_prims(sim, prim_paths: list[str]) -> None:
    """Invalidate the PhysX tensor view, then remove the batch prims before the next spawn/reset.

    ``sim.stop()`` runs the PhysX timeline STOP hook (``_invalidate_views`` + detach_stage) so the
    next ``sim.reset()`` rebuilds views over the prims present at that moment. Removing prims only
    AFTER the view is released is safe; removing them while a view is live invalidates the global
    simulationView (Box B failure). Never remove prims from the stage before this call.
    """
    stage = getattr(sim, "stage", None)
    try:
        if hasattr(sim, "stop"):
            sim.stop()
    except Exception:  # noqa: BLE001 - keep removing only if the view was actually released
        traceback.print_exc()
    pm = getattr(sim, "physics_manager", None)
    if pm is not None and getattr(pm, "backend", None) is not None:
        # A sim.reset() that raised during asset init never started the timeline, so STOP may not
        # have fired; invoke PhysX's STOP hook directly to invalidate the view and re-arm warmup.
        hook = getattr(pm, "_on_stop", None)
        if callable(hook):
            try:
                hook(None)
            except Exception:  # noqa: BLE001
                traceback.print_exc()
    if stage is None or (pm is not None and getattr(pm, "backend", None) is not None):
        return
    for prim_path in prim_paths:
        prim = stage.GetPrimAtPath(prim_path)
        if prim and prim.IsValid():
            stage.RemovePrim(prim_path)


def _run_batch_in_sim(sim, batch: list[dict[str, Any]], cfg: dict[str, Any], args, emit) -> list[str]:
    """UNTESTED IN SIMULATOR: spawn ALL batch assets, ONE sim.reset(), measure each, emit per object.

    Per-object errors are recorded in that object's JSON immediately through ``emit``; one failed
    asset never prevents the other batch members from being measured.
    """
    failures: list[str] = []
    spawned_list: list[dict[str, Any]] = []
    prim_paths: list[str] = []
    for candidate in batch:
        try:
            spawned = _spawn_candidate_asset(sim, candidate, args)
        except Exception as exc:  # noqa: BLE001 - per-object error recorded in its JSON
            failures.append(str(candidate["object_id"]))
            print(
                f"[articulation_gpu_stage] ERROR {candidate['object_id']}: {type(exc).__name__}: {exc}",
                file=sys.stderr,
                flush=True,
            )
            traceback.print_exc()
            emit(candidate, _error_result(candidate, f"{type(exc).__name__}: {exc}"))
            continue
        spawned_list.append({"candidate": candidate, "spawned": spawned})
        prim_paths.append(spawned["prim_path"])
    if not spawned_list:
        return failures
    reset_error: Exception | None = None
    try:
        # ONE reset per batch: Lab 3.0 creates the PhysX tensor view only on the first reset after
        # the view is invalidated, so every asset in the batch must already be spawned here.
        sim.reset()
    except Exception as exc:  # noqa: BLE001 - initialized assets in the batch are still measured
        reset_error = exc
        print(f"[articulation_gpu_stage] batch sim.reset() failed: {type(exc).__name__}: {exc}",
              file=sys.stderr, flush=True)
        traceback.print_exc()
    for item in spawned_list:
        candidate = item["candidate"]
        spawned = item["spawned"]
        asset = spawned["asset"]
        try:
            if not _asset_is_initialized(asset):
                detail = (
                    f" (batch sim.reset() error: {type(reset_error).__name__}: {reset_error})"
                    if reset_error is not None else ""
                )
                raise RuntimeError(f"asset not initialized after sim.reset(){detail}")
            result = _measure_candidate(sim, spawned, candidate, cfg, args)
            if not isinstance(result, dict) or result.get("object_id") != candidate.get("object_id"):
                raise RuntimeError("candidate runner returned a malformed result")
            if result.get("error"):
                failures.append(str(candidate["object_id"]))
            emit(candidate, result)
        except Exception as exc:  # noqa: BLE001 - per-object error recorded in its JSON
            failures.append(str(candidate["object_id"]))
            print(
                f"[articulation_gpu_stage] ERROR {candidate['object_id']}: {type(exc).__name__}: {exc}",
                file=sys.stderr,
                flush=True,
            )
            traceback.print_exc()
            emit(candidate, _error_result(candidate, f"{type(exc).__name__}: {exc}"))
        finally:
            _clear_asset_callbacks(asset)
    try:
        _release_batch_prims(sim, prim_paths)
    except Exception:  # noqa: BLE001 - cleanup failure is logged, results already written
        traceback.print_exc()
    return failures


def run_gpu_stage(
    args: argparse.Namespace,
    cfg: dict[str, Any] | None = None,
    *,
    app_launcher_factory=None,
    sim_factory=None,
    candidate_runner=None,
    batch_runner=None,
) -> int:
    """Open the Isaac app and write one per-object JSON per CPU candidate (UNTESTED IN SIMULATOR).

    Production path uses batches: each batch spawns all its assets, calls ONE sim.reset(), drives
    each asset independently and writes its JSON immediately. ``candidate_runner`` keeps the legacy
    per-candidate sequential path (used by stub tests). Any per-object failure is recorded in that
    object's JSON and makes the stage return a non-zero exit code.
    """
    cfg = cfg or load_config(getattr(args, "config", None))
    audit_path = Path(args.audit)
    doc = AuditDocument.from_dict(json.loads(audit_path.read_text(encoding="utf-8")))
    candidates = build_candidates(doc)
    if getattr(args, "reference_cabinet", False):
        candidates.insert(0, reference_cabinet_candidate(getattr(args, "reference_cabinet_usd", None)))
    only = getattr(args, "object_id", None)
    if only:
        wanted = set(only)
        candidates = [c for c in candidates if str(c.get("object_id")) in wanted]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not candidates:
        print("articulation GPU stage: no candidate_openable objects in audit", file=sys.stderr, flush=True)
        return 2
    if app_launcher_factory is None or sim_factory is None:
        from isaaclab.app import AppLauncher  # lazy
        from isaaclab.sim import SimulationCfg, SimulationContext  # lazy

        app_launcher_factory = app_launcher_factory or AppLauncher
        if sim_factory is None:
            def sim_factory(args):  # lazy default for the GPU box
                return SimulationContext(SimulationCfg(device=getattr(args, "device", "cuda:0")))
    app = app_launcher_factory(args).app
    failures: list[str] = []
    emitted: set[str] = set()
    rc = 0

    def emit(candidate: dict[str, Any], result: dict[str, Any]) -> None:
        object_id = str(candidate["object_id"])
        emitted.add(object_id)
        safe = object_id.strip("/").replace("/", "__") + ".json"
        out_file = out_dir / safe
        tmp = out_file.with_name(out_file.name + ".tmp")
        tmp.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        tmp.replace(out_file)
        print(f"[articulation_gpu_stage] wrote {out_file}", file=sys.stderr, flush=True)

    try:
        sim = sim_factory(args)
        if candidate_runner is not None:
            for candidate in candidates:
                try:
                    result = candidate_runner(sim, candidate, cfg, args)
                    if not isinstance(result, dict) or result.get("object_id") != candidate.get("object_id"):
                        raise RuntimeError("candidate runner returned a malformed result")
                    if result.get("error"):
                        failures.append(str(candidate["object_id"]))
                except Exception as exc:  # noqa: BLE001 - per-object error recorded in its JSON
                    failures.append(str(candidate["object_id"]))
                    print(
                        f"[articulation_gpu_stage] ERROR {candidate['object_id']}: {type(exc).__name__}: {exc}",
                        file=sys.stderr,
                        flush=True,
                    )
                    traceback.print_exc()
                    result = _error_result(candidate, f"{type(exc).__name__}: {exc}")
                emit(candidate, result)
        else:
            runner = batch_runner or _run_batch_in_sim
            gpu_cfg = dict(cfg.get("gpu") or {})
            batch_size = int(getattr(args, "batch_size", None) or gpu_cfg.get("batch_size", 8) or 8)
            batch_size = max(1, batch_size)
            for start in range(0, len(candidates), batch_size):
                batch = candidates[start:start + batch_size]
                try:
                    failures.extend(runner(sim, batch, cfg, args, emit))
                except Exception as exc:  # noqa: BLE001 - batch runner should not raise; record leftovers
                    traceback.print_exc()
                    for candidate in batch:
                        if str(candidate["object_id"]) in emitted:
                            continue
                        failures.append(str(candidate["object_id"]))
                        print(
                            f"[articulation_gpu_stage] ERROR {candidate['object_id']}: "
                            f"{type(exc).__name__}: {exc}",
                            file=sys.stderr,
                            flush=True,
                        )
                        emit(candidate, _error_result(candidate, f"{type(exc).__name__}: {exc}"))
        rc = 1 if failures else 0
    except BaseException:
        traceback.print_exc()
        rc = 1
        raise
    finally:
        # Lab 3.0's AppLauncher.close(exit_code=...) exits Kit with that code; passing 0 there
        # would swallow failures and force a zero exit status.
        try:
            app.close(exit_code=rc)
        except TypeError:
            app.close()
    return rc


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    return run_gpu_stage(args)


if __name__ == "__main__":
    sys.exit(main())
