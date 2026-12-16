"""CPU-stage articulation inspector: ``pxr``/``usd-core`` only, never an Isaac Sim run.

For a standalone articulated model ``instance.usd`` it records every joint (path, type, axis, limits with units
normalised, enabled flag, drive, friction, body relationships, moving-link guess, handle bbox from name
heuristics), plus colliders, rigid bodies, MassAPI presence, links and the CPU verdict.

For a GRScenes ``start_result_interaction.usd`` it reads the sibling ``interactive_obj_list.json`` and
``metadata.json``, resolves each listed articulated prim to its model ``instance.usd`` (the asset path in
``metadata.json``), and audits the resolved model directly. This avoids opening the huge interaction stage and
avoids pxr's unresolved-reference warning wall; a reference that is not present locally becomes an object with
verdict ``not_openable(reason=unresolved_references)`` and is reported, not skipped silently.

Writing logs: every heuristic applied (handle name tokens, moving-link inference) is appended to
``heuristics_log`` in the document; the document is the evidence.
"""

from __future__ import annotations

import json
import math
import os
import re
import sys
from collections.abc import Iterable
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from .classify import verdict_for
from .schema import (
    STAGE_CPU,
    VERDICT_NOT_OPENABLE,
    AuditDocument,
    HandleGeometry,
    JointAudit,
    LinkInfo,
    ObjectAudit,
)

CONFIG_PATH = Path(__file__).with_name("config.yaml")
HANDLE_TOKEN_RE = re.compile(r"(?:^|[^a-z])(handle|knob|pull)(?:[^a-z]|$)")
MODEL_PATH_RE = re.compile(r"/articulated/([^/]+)/([0-9a-f]+)(?:/instance\.usd)?$")
SCENE_MODEL_RE = re.compile(r"/([^/]+)/model_([0-9a-fA-F]+)_")


def utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


@contextmanager
def _silence_native_stderr():
    """Suppress USD's C++ unresolved-reference warning wall while composing scenes with missing assets."""
    try:
        sys.stderr.flush()
        saved = os.dup(2)
        devnull = os.open(os.devnull, os.O_WRONLY)
    except OSError:
        yield
        return
    try:
        os.dup2(devnull, 2)
        yield
    finally:
        os.dup2(saved, 2)
        os.close(saved)
        os.close(devnull)


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    cfg_path = Path(path) if path is not None else CONFIG_PATH
    data = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{cfg_path} must contain a mapping")
    return data


def gripper_opening(cfg: dict[str, Any]) -> dict[str, Any]:
    """ARX5 max jaw opening, read from the embodiment spec; UNKNOWN if neither spec nor config override exists."""
    grip = cfg.get("gripper") or {}
    margin = grip.get("margin_m")
    source = str(grip.get("source", "common/cerberus_description/go2_arx5_spec.py"))
    try:
        from common.cerberus_description import go2_arx5_spec  # lazy: pure spec module

        max_opening = 2.0 * float(go2_arx5_spec.GRIPPER_OPEN_M)
        return {"max_opening_m": round(max_opening, 6), "status": "known", "source": source, "margin_m": margin}
    except (ImportError, AttributeError, TypeError, ValueError):
        override = grip.get("override_max_opening_m")
        if override is not None:
            return {"max_opening_m": float(override), "status": "known", "source": f"{source} (config override)",
                    "margin_m": margin}
        return {"max_opening_m": None, "status": "UNKNOWN", "source": source, "margin_m": margin}


def _thresholds_record(cfg: dict[str, Any]) -> dict[str, Any]:
    return {
        "classify": dict(cfg.get("thresholds") or {}),
        "handle_tokens": list((cfg.get("handle") or {}).get("tokens") or []),
        "handle_proxy": dict(cfg.get("handle_proxy") or {}),
        "gpu": dict(cfg.get("gpu") or {}),
    }


def _float_or_none(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return round(float(value), 6)
    except (TypeError, ValueError):
        return None


def _attr_authored(prim, name: str) -> Any:
    attr = prim.GetAttribute(name)
    if attr is None:
        return None
    try:
        if not attr.HasAuthoredValue():
            return None
        return attr.Get()
    except Exception:  # noqa: BLE001 - an odd authored value must not crash the audit
        return None


def _joint_kind(prim) -> str:
    from pxr import UsdPhysics

    if prim.IsA(UsdPhysics.RevoluteJoint):
        return "revolute"
    if prim.IsA(UsdPhysics.PrismaticJoint):
        return "prismatic"
    if prim.IsA(UsdPhysics.FixedJoint):
        return "fixed"
    type_name = prim.GetTypeName().lower()
    if "revolute" in type_name:
        return "revolute"
    if "prismatic" in type_name:
        return "prismatic"
    if "fixed" in type_name:
        return "fixed"
    return "other"


def _read_drive(prim) -> dict[str, Any]:
    """DriveAPI instances applied to a joint prim (type/stiffness/damping/max force)."""
    from pxr import UsdPhysics

    names: list[str] = []
    for schema in prim.GetAppliedSchemas():
        text = str(schema)
        if "DriveAPI" in text:
            names.append(text.split(":", 1)[1] if ":" in text else "")
    drives: list[dict[str, Any]] = []
    for name in names:
        try:
            drive = UsdPhysics.DriveAPI(prim, name)
            drives.append({
                "name": name,
                "type": str(drive.GetTypeAttr().Get()) if drive.GetTypeAttr().HasAuthoredValue() else None,
                "stiffness": _float_or_none(drive.GetStiffnessAttr().Get()),
                "damping": _float_or_none(drive.GetDampingAttr().Get()),
                "max_force": _float_or_none(drive.GetMaxForceAttr().Get()),
            })
        except Exception:  # noqa: BLE001, S112 - one bad drive schema must not hide the others
            continue
    first = drives[0] if drives else {}
    return {
        "present": bool(drives),
        "drives": drives,
        "type": first.get("type"),
        "stiffness": first.get("stiffness"),
        "damping": first.get("damping"),
        "max_force": first.get("max_force"),
    }


def _read_friction(prim) -> dict[str, Any]:
    attrs: dict[str, Any] = {}
    for attr in prim.GetAttributes():
        name = attr.GetName()
        if "friction" in name.lower():
            try:
                value = attr.Get()
            except Exception:  # noqa: BLE001
                value = None
            if isinstance(value, int | float):
                value = round(float(value), 6)
            else:
                value = str(value)
            attrs[name] = value
    return {"present": bool(attrs), "attrs": attrs}


def _body_targets(joint) -> tuple[str | None, str | None]:
    def first(rel) -> str | None:
        try:
            targets = rel.GetTargets()
        except Exception:  # noqa: BLE001
            return None
        return str(targets[0]) if targets else None

    return first(joint.GetBody0Rel()), first(joint.GetBody1Rel())


def _moving_link(prim, body0: str | None, body1: str | None) -> tuple[str | None, str]:
    if body1:
        return body1, "joint_body_relation"
    if body0:
        return body0, "joint_body_relation"
    name = prim.GetName()
    if name.startswith("Constraint_"):
        suffix = name[len("Constraint_"):]
        candidate = prim.GetParent().GetChild(f"Group_{suffix}")
        if candidate:
            return str(candidate.GetPath()), "constraint_to_group_heuristic"
    return None, "unknown"


def _bbox_m(prim, cache, mpu: float) -> tuple[list[float], list[float], list[float]] | None:
    """World-aligned bbox in metres; BBoxCache first, manual mesh-point fallback.

    GRScenes model USDs return the +-FLT_MAX sentinel from ``BBoxCache`` on the pinned usd-core (no authored
    ``extent`` on some meshes), so a sentinel/invalid box falls through to transforming the mesh points directly.
    """
    lo: list[float] | None = None
    hi: list[float] | None = None
    try:
        box = cache.ComputeWorldBound(prim).ComputeAlignedBox()
        b_lo, b_hi = box.GetMin(), box.GetMax()
        vals = [float(b_lo[0]), float(b_lo[1]), float(b_lo[2]), float(b_hi[0]), float(b_hi[1]), float(b_hi[2])]
        valid = all(math.isfinite(v) and abs(v) < 1e30 for v in vals)
        valid = valid and all(vals[3 + i] >= vals[i] - 1e-9 for i in range(3))
        if valid and any(vals[3 + i] > vals[i] + 1e-9 for i in range(3)):
            lo, hi = vals[:3], vals[3:]
    except Exception:  # noqa: BLE001
        lo = hi = None
    if lo is None or hi is None:
        from pxr import Usd, UsdGeom

        mesh_cls = UsdGeom.Mesh
        xform = UsdGeom.XformCache(Usd.TimeCode.Default())
        acc_lo = [math.inf, math.inf, math.inf]
        acc_hi = [-math.inf, -math.inf, -math.inf]
        found = False
        for desc in Usd.PrimRange(prim):
            if not desc.IsA(mesh_cls):
                continue
            points = mesh_cls(desc).GetPointsAttr().Get()
            if points is None or len(points) == 0:
                continue
            matrix = xform.GetLocalToWorldTransform(desc)
            for point in points:
                world = matrix.Transform(point)
                for i in range(3):
                    value = float(world[i])
                    acc_lo[i] = min(acc_lo[i], value)
                    acc_hi[i] = max(acc_hi[i], value)
                found = True
        if not found:
            return None
        lo, hi = acc_lo, acc_hi
    lo_m = [round(lo[i] * mpu, 6) for i in range(3)]
    hi_m = [round(hi[i] * mpu, 6) for i in range(3)]
    size_m = [round(hi_m[i] - lo_m[i], 6) for i in range(3)]
    return lo_m, hi_m, size_m


def _find_handle(
    root_prim,
    prims: Iterable,
    cache,
    mpu: float,
    tokens: list[str],
    gripper: dict[str, Any],
) -> tuple[HandleGeometry | None, list[str], dict[str, Any]]:
    matches: list[tuple[str, list[str], Any]] = []
    for prim in prims:
        low = prim.GetName().lower()
        if not low:
            continue
        hit_tokens = [tok for tok in tokens if HANDLE_TOKEN_RE.search(f" {low} ")]
        if not hit_tokens:
            continue
        matches.append((str(prim.GetPath()), hit_tokens, prim))
    matches.sort(key=lambda item: (not item[2].IsA(_usd_mesh()), item[0]))
    chosen: HandleGeometry | None = None
    for path, hit_tokens, prim in matches:
        bbox = _bbox_m(prim, cache, mpu)
        if bbox is None:
            continue
        lo_m, hi_m, size_m = bbox
        grasp = min(size_m)
        opening = gripper.get("max_opening_m")
        margin = gripper.get("margin_m")
        fits: bool | None = None
        if opening is not None and margin is not None:
            fits = bool(grasp <= float(opening) - float(margin))
        chosen = HandleGeometry(
            prim_path=path,
            tokens_matched=sorted(set(hit_tokens)),
            bbox_min_m=lo_m,
            bbox_max_m=hi_m,
            size_m=size_m,
            grasp_dimension_m=round(grasp, 6),
            fits_gripper=fits,
            source="name_tokens",
            label=None,
        )
        break
    log = {
        "rule": "handle_name_tokens",
        "tokens": list(tokens),
        "matches": [m[0] for m in matches[:20]],
        "match_count": len(matches),
        "chosen": chosen.prim_path if chosen else None,
    }
    return chosen, [m[0] for m in matches[:20]], log


def _quat_wxyz(value: Any) -> tuple[float, float, float, float]:
    """Read a USD quaternion attribute as (w, x, y, z) (Gf.Quat real-first or a 4-sequence)."""
    if value is None:
        return 1.0, 0.0, 0.0, 0.0
    real = getattr(value, "GetReal", None)
    imag = getattr(value, "GetImaginary", None)
    if real is not None and imag is not None:
        w = float(real())
        i = imag()
        return w, float(i[0]), float(i[1]), float(i[2])
    vals = [float(v) for v in value]
    if len(vals) != 4:
        return 1.0, 0.0, 0.0, 0.0
    return vals[0], vals[1], vals[2], vals[3]


def _joint_world_axis_anchor(stage, joint: JointAudit) -> tuple[list[float] | None, list[float] | None]:
    """Unit world direction of the joint axis and its world anchor from body0 + localPos0/localRot0.

    Returns ``(axis_world, anchor_world_stage_units)``; ``(None, None)`` when the axis attribute is absent.
    """
    from pxr import Gf, Usd, UsdGeom

    prim = stage.GetPrimAtPath(joint.prim_path) if joint.prim_path else None
    if prim is None or not prim.IsValid():
        return None, None
    axis_letter = joint.axis
    if not axis_letter:
        attr = prim.GetAttribute("physics:axis")
        axis_letter = attr.Get() if attr and attr.HasAuthoredValue() else None
    if not axis_letter:
        return None, None
    axis_letter = str(axis_letter).strip().upper()[:1]
    local_axis = {"X": (1.0, 0.0, 0.0), "Y": (0.0, 1.0, 0.0), "Z": (0.0, 0.0, 1.0)}.get(axis_letter)
    if local_axis is None:
        return None, None
    xc = UsdGeom.XformCache(Usd.TimeCode.Default())
    m0 = Gf.Matrix4d(1.0)
    if joint.body0:
        b0 = stage.GetPrimAtPath(joint.body0)
        if b0 is not None and b0.IsValid():
            m0 = xc.GetLocalToWorldTransform(b0)
    pos_attr = prim.GetAttribute("physics:localPos0")
    pos = pos_attr.Get() if pos_attr and pos_attr.HasAuthoredValue() else None
    pos_vec = Gf.Vec3d(float(pos[0]), float(pos[1]), float(pos[2])) if pos is not None else Gf.Vec3d(0, 0, 0)
    rot_attr = prim.GetAttribute("physics:localRot0")
    rot = rot_attr.Get() if rot_attr and rot_attr.HasAuthoredValue() else None
    w, x, y, z = _quat_wxyz(rot)
    r = Gf.Matrix4d(1.0)
    if rot is not None:
        r = Gf.Matrix4d(1.0)
        r.SetRotate(Gf.Quatd(w, Gf.Vec3d(x, y, z)))
    anchor = m0.Transform(pos_vec)
    axis_local = Gf.Vec3d(*local_axis)
    axis = r.TransformDir(axis_local)
    axis = m0.TransformDir(axis)
    norm = float(axis.GetLength())
    if norm < 1e-12:
        return None, None
    axis = axis / norm
    return [float(axis[0]), float(axis[1]), float(axis[2])], [float(anchor[0]), float(anchor[1]), float(anchor[2])]


def _dot3(a: list[float], b: list[float]) -> float:
    return float(a[0] * b[0] + a[1] * b[1] + a[2] * b[2])


def _cross3(a: list[float], b: list[float]) -> list[float]:
    return [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]


def _infer_opening_direction(
    stage,
    joint: JointAudit,
    handle: HandleGeometry | None,
    cache,
    mpu: float,
) -> tuple[str | None, str | None]:
    """INFERRED opening sign (lower/upper) from the handle pull direction relative to the joint.

    The sign convention follows UsdPhysics: prismatic coordinate increases body1 translation along the
    joint axis; revolute coordinate increases right-hand rotation about the joint axis. The handle is
    on the moving link, so:
      * prismatic: the handle protrudes from the moving body along the outward translation direction;
        its projection on the world joint axis picks upper (+axis) or lower (-axis);
      * revolute: the panel normal is the thinnest moving-link axis perpendicular to the hinge (or the
        stored pull_direction_world when present), oriented out through the handle; torque =
        (handle - hinge_anchor) x F, its sign along the hinge axis picks upper (+) or lower (-).
    Returns (None, "unknown: ...") when geometry/limits are insufficient; never invents a direction.
    """
    if joint.joint_type not in ("revolute", "prismatic"):
        return None, "not_applicable_non_movable_joint"
    if joint.lower is None or joint.upper is None or joint.range is None or joint.range <= 1e-9:
        return None, "unknown:missing_or_zero_limits"
    if handle is None or handle.bbox_min_m is None or handle.bbox_max_m is None:
        return None, "unknown:no_handle_bbox"
    handle_center = [(handle.bbox_min_m[i] + handle.bbox_max_m[i]) * 0.5 for i in range(3)]
    axis_world, anchor_world = _joint_world_axis_anchor(stage, joint)
    if axis_world is None or anchor_world is None:
        return None, "unknown:no_joint_axis"
    anchor_m = [anchor_world[i] * mpu for i in range(3)]
    moving_prim = stage.GetPrimAtPath(joint.moving_link) if joint.moving_link else None
    moving_bbox = _bbox_m(moving_prim, cache, mpu) if moving_prim is not None and moving_prim.IsValid() else None
    if moving_bbox is None:
        return None, "unknown:no_moving_link_bbox"
    moving_lo, moving_hi, moving_size = moving_bbox
    moving_center = [(moving_lo[i] + moving_hi[i]) * 0.5 for i in range(3)]
    outward = [handle_center[i] - moving_center[i] for i in range(3)]

    if joint.joint_type == "prismatic":
        proj = _dot3(outward, axis_world)
        if abs(proj) <= 1e-6:
            return None, "unknown:handle_not_protruding_along_joint_axis"
        return ("upper" if proj > 0.0 else "lower"), "INFERRED:handle_protrusion_vs_moving_link_along_joint_axis"

    # revolute: choose panel normal perpendicular to hinge axis
    normal: list[float] | None = None
    source = "INFERRED:handle_pull_about_joint_axis"
    pull = joint.pull_direction_world or (handle.pull_direction_world if handle else None)
    if pull is not None:
        norm = math.sqrt(_dot3(pull, pull))
        if norm > 1e-9:
            cand = [pull[i] / norm for i in range(3)]
            if abs(_dot3(cand, axis_world)) < 0.9:
                normal = cand
                source = "INFERRED:stored_pull_direction_about_joint_axis"
    if normal is None:
        # world-aligned thinnest moving-link axis that is not parallel to the hinge axis
        choices = [i for i in range(3) if abs(axis_world[i]) < 0.9]
        if not choices:
            return None, "unknown:no_panel_normal_perpendicular_to_axis"
        thin = min(choices, key=lambda i: moving_size[i])
        normal = [0.0, 0.0, 0.0]
        normal[thin] = 1.0
    signed = _dot3(outward, normal)
    if abs(signed) <= 1e-6:
        return None, "unknown:handle_not_protruding_along_panel_normal"
    pull_world = [normal[i] * (1.0 if signed > 0.0 else -1.0) for i in range(3)]
    r = [handle_center[i] - anchor_m[i] for i in range(3)]
    torque = _cross3(r, pull_world)
    sign = _dot3(torque, axis_world)
    if abs(sign) <= 1e-9:
        return None, "unknown:zero_torque_about_joint_axis"
    return ("upper" if sign > 0.0 else "lower"), source


def _projection_interval(lo: list[float], hi: list[float], direction: list[float]) -> tuple[float, float]:
    """Interval of a world-aligned bbox projected onto a unit direction."""
    centre = [(lo[i] + hi[i]) * 0.5 for i in range(3)]
    half = 0.5 * sum(abs(direction[i]) * (hi[i] - lo[i]) for i in range(3))
    mid = sum(centre[i] * direction[i] for i in range(3))
    return mid - half, mid + half


def _handle_proxy_for_joint(
    stage,
    joint: JointAudit,
    moving_prim,
    cache,
    mpu: float,
    gripper: dict[str, Any],
    cfg: dict[str, Any],
    object_id: str,
) -> tuple[HandleGeometry | None, dict[str, Any]]:
    """INFERRED handle proxy from moving-link geometry (used when no prim name matched the handle tokens).

    Finds small sub-meshes under the moving link that protrude beyond the union bbox of the large body parts
    along the pull direction (prismatic: world joint axis; revolute: thinnest moving-link bbox axis, the door
    panel normal), rejects revolute parts near the hinge axis, and picks the candidate with the smallest
    bbox cross-section (min bbox dimension) as the grasp dimension. Never changes the verdict/reason.
    """
    proxy_cfg = cfg.get("handle_proxy") or {}
    label = str(proxy_cfg.get("label", "INFERRED proxy"))
    meta: dict[str, Any] = {
        "rule": "handle_proxy",
        "object": object_id,
        "joint": joint.prim_path,
        "label": label,
        "source": "protruding_submesh_proxy",
    }
    if not bool(proxy_cfg.get("enabled", True)):
        meta["status"] = "disabled"
        return None, meta
    if moving_prim is None or not moving_prim.IsValid():
        meta["status"] = "no_moving_link"
        return None, meta
    moving_bbox = _bbox_m(moving_prim, cache, mpu)
    if moving_bbox is None:
        meta["status"] = "no_moving_link"
        return None, meta
    moving_lo, moving_hi, moving_size = moving_bbox
    moving_max = max(moving_size)
    parts: list[tuple[Any, tuple[list[float], list[float], list[float]]]] = []
    for child in moving_prim.GetChildren():
        bbox = _bbox_m(child, cache, mpu)
        if bbox is None or max(bbox[2]) <= 1e-9:
            continue
        parts.append((child, bbox))
    if not parts:
        meta["status"] = "no_submeshes"
        return None, meta

    axis_world, anchor_world = _joint_world_axis_anchor(stage, joint)
    if joint.joint_type == "prismatic":
        if axis_world is None:
            meta["status"] = "no_protruding_part"
            return None, meta
        pull = list(axis_world)
    else:
        # Door panel normal: the world-aligned bbox axis with the smallest moving-link extent.
        thinnest = min(range(3), key=lambda i: moving_size[i])
        pull = [0.0, 0.0, 0.0]
        pull[thinnest] = 1.0

    extent_along_pull = round(sum(abs(pull[i]) * moving_size[i] for i in range(3)), 6)
    pull_rounded = [round(v, 6) for v in pull]
    meta["moving_link_extent_along_pull_m"] = extent_along_pull
    meta["pull_direction_world"] = pull_rounded

    body_frac = float(proxy_cfg.get("body_min_dimension_fraction", 0.5))
    max_part_frac = float(proxy_cfg.get("max_part_fraction", 0.5))
    body_parts = [(child, b) for child, b in parts if max(b[2]) >= body_frac * moving_max]
    if body_parts:
        body_lo = [min(b[0][i] for _, b in body_parts) for i in range(3)]
        body_hi = [max(b[1][i] for _, b in body_parts) for i in range(3)]
    else:
        body_lo, body_hi = moving_lo, moving_hi
    body_proj_lo, body_proj_hi = _projection_interval(body_lo, body_hi, pull)

    hinge_min = 0.0
    anchor_m = None
    if joint.joint_type == "revolute" and anchor_world is not None and axis_world is not None:
        anchor_m = [anchor_world[i] * mpu for i in range(3)]
        perp_extent = max(moving_size[i] * (1.0 - abs(axis_world[i])) for i in range(3))
        hinge_min = max(
            float(proxy_cfg.get("hinge_min_distance_m", 0.05)),
            float(proxy_cfg.get("hinge_min_distance_fraction", 0.25)) * perp_extent,
        )
    min_protrusion = float(proxy_cfg.get("min_protrusion_m", 0.001))
    opening = gripper.get("max_opening_m")
    margin = gripper.get("margin_m")

    candidates: list[dict[str, Any]] = []
    for child, bbox in parts:
        size = bbox[2]
        if max(size) >= body_frac * moving_max:
            continue
        if max(size) > max_part_frac * moving_max + 1e-9:
            continue
        centre = [(bbox[0][i] + bbox[1][i]) * 0.5 for i in range(3)]
        if anchor_m is not None and axis_world is not None:
            d = [centre[i] - anchor_m[i] for i in range(3)]
            along = sum(d[i] * axis_world[i] for i in range(3))
            perp = math.sqrt(max(0.0, sum((d[i] - along * axis_world[i]) ** 2 for i in range(3))))
            if perp < hinge_min:
                continue
        part_lo, part_hi = _projection_interval(bbox[0], bbox[1], pull)
        protrusion = max(body_proj_lo - part_lo, part_hi - body_proj_hi, 0.0)
        if protrusion < min_protrusion - 1e-9:
            continue
        grasp = min(size)
        fits = None
        if opening is not None and margin is not None:
            fits = bool(grasp <= float(opening) - float(margin))
        candidates.append({
            "child": child,
            "bbox": bbox,
            "protrusion": protrusion,
            "grasp": grasp,
            "fits": fits,
            "prim_path": str(child.GetPath()),
        })
    meta["protruding_submesh_count"] = len(candidates)
    if not candidates:
        meta["status"] = "no_protruding_part"
        return None, meta
    candidates.sort(key=lambda c: (c["grasp"], -c["protrusion"], c["prim_path"]))
    best = candidates[0]
    bbox = best["bbox"]
    fits = best["fits"]
    if fits is True:
        status = "protruding_graspable"
    elif fits is False:
        status = "protruding_too_large"
    else:
        status = "protruding_fit_unknown"
    handle = HandleGeometry(
        prim_path=best["prim_path"],
        tokens_matched=[],
        bbox_min_m=bbox[0],
        bbox_max_m=bbox[1],
        size_m=bbox[2],
        grasp_dimension_m=round(float(best["grasp"]), 6),
        fits_gripper=fits,
        source="protruding_submesh_proxy",
        label=label,
        protrusion_m=round(float(best["protrusion"]), 6),
        moving_link_extent_along_pull_m=extent_along_pull,
        pull_direction_world=pull_rounded,
        protruding_submesh_count=len(candidates),
    )
    meta.update({
        "status": status,
        "prim_path": best["prim_path"],
        "protrusion_m": handle.protrusion_m,
        "grasp_dimension_m": handle.grasp_dimension_m,
        "fits_gripper": fits,
    })
    return handle, meta


def _usd_mesh():
    from pxr import UsdGeom

    return UsdGeom.Mesh


def _damping_present(prim) -> bool:
    from pxr import Usd

    for desc in Usd.PrimRange(prim):
        for attr in desc.GetAttributes():
            low = attr.GetName().lower()
            if "damping" in low:
                try:
                    if attr.HasAuthoredValue():
                        return True
                except Exception:  # noqa: BLE001
                    return True
    return False


def _mass_present_under(prim) -> bool:
    from pxr import Usd, UsdPhysics

    return any(desc.HasAPI(UsdPhysics.MassAPI) for desc in Usd.PrimRange(prim))


def _collect_links(
    prims: list,
    joints: list[JointAudit],
    cache,
    mpu: float,
) -> list[LinkInfo]:
    from pxr import Usd, UsdGeom, UsdPhysics

    prim_by_path = {str(p.GetPath()): p for p in prims}
    moving = {j.moving_link for j in joints if j.moving_link}
    base = {j.body0 for j in joints if j.body0} - moving
    link_paths: list[str] = []
    for joint in joints:
        for path in (joint.body0, joint.body1):
            if path and path not in link_paths:
                link_paths.append(path)
    for prim in prims:
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            path = str(prim.GetPath())
            if path not in link_paths:
                link_paths.append(path)
    if not link_paths:
        for prim in prims:
            if prim.GetName().startswith("Group_") and any(
                desc.IsA(UsdGeom.Mesh) for desc in Usd.PrimRange(prim)
            ):
                link_paths.append(str(prim.GetPath()))
    if not link_paths and prims:
        link_paths.append(str(prims[0].GetPath()))

    links: list[LinkInfo] = []
    for path in sorted(set(link_paths)):
        prim = prim_by_path.get(path)
        for candidate in prims:
            if str(candidate.GetPath()) == path:
                prim = candidate
                break
        bbox = _bbox_m(prim, cache, mpu) if prim is not None else None
        size_m = bbox[2] if bbox else None
        max_dim = round(max(size_m), 6) if size_m else None
        volume = round(size_m[0] * size_m[1] * size_m[2], 8) if size_m else None
        if path in moving:
            role = "moving"
        elif path in base or "static" in path.lower():
            role = "base"
        else:
            role = "other"
        has_mass = _mass_present_under(prim) if prim is not None else False
        has_damping = _damping_present(prim) if prim is not None else False
        links.append(LinkInfo(
            prim_path=path,
            role=role,
            bbox_size_m=size_m,
            max_dimension_m=max_dim,
            volume_m3=volume,
            has_mass=has_mass,
            has_damping=has_damping,
        ))
    return links


def _inspect_stage_prim(
    stage,
    *,
    usd_path_str: str,
    object_id: str,
    object_kind: str,
    object_path: str | None,
    source_asset: str | None,
    cfg: dict[str, Any],
    gripper: dict[str, Any],
    root_prim=None,
    model_only: bool = False,
) -> tuple[ObjectAudit, list[dict[str, Any]]]:
    from pxr import Usd, UsdGeom, UsdPhysics

    mpu = float(UsdGeom.GetStageMetersPerUnit(stage))
    if root_prim is not None and root_prim.IsValid():
        root = root_prim
        all_prims = list(Usd.PrimRange(root))
        prims = all_prims
    else:
        root = stage.GetDefaultPrim()
        all_prims = list(stage.Traverse())
        prims = list(Usd.PrimRange(root)) if root and root.IsValid() else all_prims
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.guide])
    thresholds = dict(cfg.get("thresholds") or {})
    tokens = list((cfg.get("handle") or {}).get("tokens") or ["handle", "knob", "pull"])
    logs: list[dict[str, Any]] = []
    joints: list[JointAudit] = []
    colliders = rigid_bodies = mass_api_count = 0
    damping_prim_found = False

    for prim in all_prims:
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            colliders += 1
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            rigid_bodies += 1
        if prim.HasAPI(UsdPhysics.MassAPI):
            mass_api_count += 1
        if not damping_prim_found:
            for attr in prim.GetAttributes():
                if "damping" in attr.GetName().lower():
                    try:
                        if attr.HasAuthoredValue():
                            damping_prim_found = True
                            break
                    except Exception:  # noqa: BLE001
                        damping_prim_found = True
                        break
        if not prim.IsA(UsdPhysics.Joint):
            continue
        kind = _joint_kind(prim)
        raw_lower = _float_or_none(_attr_authored(prim, "physics:lowerLimit"))
        raw_upper = _float_or_none(_attr_authored(prim, "physics:upperLimit"))
        axis = _attr_authored(prim, "physics:axis")
        raw_units: str | None = None
        norm_units: str | None = None
        lower = upper = None
        if kind == "revolute":
            raw_units, norm_units = "degrees", "radians"
            if raw_lower is not None:
                lower = round(math.radians(raw_lower), 6)
            if raw_upper is not None:
                upper = round(math.radians(raw_upper), 6)
        elif kind == "prismatic":
            raw_units, norm_units = "stage_units", "metres"
            if raw_lower is not None:
                lower = round(raw_lower * mpu, 6)
            if raw_upper is not None:
                upper = round(raw_upper * mpu, 6)
        rng = round(upper - lower, 6) if lower is not None and upper is not None else None
        enabled_raw = _attr_authored(prim, "physics:jointEnabled")
        joint_enabled = bool(enabled_raw) if enabled_raw is not None else None
        joint_obj = UsdPhysics.Joint(prim)
        body0, body1 = _body_targets(joint_obj)
        moving_link, moving_source = _moving_link(prim, body0, body1)
        joints.append(JointAudit(
            prim_path=str(prim.GetPath()),
            joint_type=kind,
            axis=str(axis) if axis is not None else None,
            lower_raw=raw_lower,
            upper_raw=raw_upper,
            raw_units=raw_units,
            lower=lower,
            upper=upper,
            normalized_units=norm_units,
            range=rng,
            joint_enabled=joint_enabled,
            drive=_read_drive(prim),
            friction=_read_friction(prim),
            body0=body0,
            body1=body1,
            moving_link=moving_link,
            moving_link_source=moving_source,
        ))
        logs.append({
            "rule": "moving_link",
            "object": object_id,
            "joint": str(prim.GetPath()),
            "source": moving_source,
            "moving_link": moving_link,
        })

    joints.sort(key=lambda j: j.prim_path)
    handle, handle_matches, handle_log = _find_handle(
        root if root and root.IsValid() else None, prims, cache, mpu, tokens, gripper
    )
    handle_log["object"] = object_id
    logs.append(handle_log)
    if handle is not None:
        for joint in joints:
            if joint.joint_type in ("revolute", "prismatic"):
                joint.handle = handle
                break
        if not any(j.handle is not None for j in joints):
            # A handle prim with no movable joint still belongs to the object; expose it on a synthetic entry only
            # through heuristics log; objects with no joints are already no_joint.
            pass
    # INFERRED geometry proxy for movable joints that got no name-token handle (GRScenes has no handle prim names).
    if bool((cfg.get("handle_proxy") or {}).get("enabled", True)):
        for joint in joints:
            if joint.joint_type not in ("revolute", "prismatic") or joint.handle is not None:
                continue
            moving_prim = stage.GetPrimAtPath(joint.moving_link) if joint.moving_link else None
            handle_proxy, proxy_meta = _handle_proxy_for_joint(
                stage, joint, moving_prim, cache, mpu, gripper, cfg, object_id
            )
            joint.handle_proxy_status = proxy_meta.get("status")
            joint.moving_link_extent_along_pull_m = proxy_meta.get("moving_link_extent_along_pull_m")
            joint.pull_direction_world = proxy_meta.get("pull_direction_world")
            if handle_proxy is not None:
                joint.handle = handle_proxy
            proxy_meta["object"] = object_id
            logs.append(proxy_meta)
    for joint in joints:
        direction, direction_source = _infer_opening_direction(stage, joint, joint.handle, cache, mpu)
        joint.opening_direction = direction
        joint.opening_direction_source = direction_source
    links = _collect_links(prims, joints, cache, mpu)
    mass_present = mass_api_count > 0
    damping_present = damping_prim_found or any(link.has_damping for link in links)
    missing_physics: list[str] = []
    if not mass_present:
        missing_physics.append("mass")
    if not damping_present:
        missing_physics.append("damping")
    if colliders == 0:
        missing_physics.append("collision")
    if rigid_bodies == 0:
        missing_physics.append("rigid_body")
    verdict, reason, all_reasons, needs_enable = verdict_for(
        joints, colliders=colliders, thresholds=thresholds, model_only=model_only
    )
    notes: list[str] = []
    if handle is None:
        notes.append("no handle prim matched name heuristics: " + "/".join(tokens))
    if not joints:
        notes.append("no UsdPhysics joint prim in object")
    if needs_enable:
        notes.append("joints are disabled in the asset (physics:jointEnabled=false); GPU stage must enable them")
    if model_only and colliders == 0:
        notes.append("model-only USD has no collision schemas; composed interaction stage may supply them")
    obj = ObjectAudit(
        object_id=object_id,
        object_kind=object_kind,
        object_path=object_path,
        source_usd=usd_path_str,
        source_asset=source_asset,
        joints=joints,
        links=links,
        colliders=colliders,
        rigid_bodies=rigid_bodies,
        mass_api_count=mass_api_count,
        mass_present=mass_present,
        damping_present=damping_present,
        missing_physics=missing_physics,
        verdict=verdict,
        reason=reason,
        all_reasons=all_reasons,
        needs_enable=needs_enable,
        stage=STAGE_CPU,
        gpu_status="not_checked_on_gpu",
        cpu_verdict=verdict,
        cpu_reason=reason,
        notes=notes,
    )
    return obj, logs


def _object_kind_from_path(path: Path) -> str:
    text = str(path).replace("\\", "/")
    match = MODEL_PATH_RE.search(text)
    if match:
        return match.group(1)
    return path.stem.lower() or "model"


def _model_source_asset(path: Path) -> str | None:
    text = str(path).replace("\\", "/")
    marker = "/models/"
    if marker in text:
        return "models/" + text.split(marker, 1)[1]
    return None


def _model_object_id(path: Path) -> str:
    text = str(path).replace("\\", "/")
    match = MODEL_PATH_RE.search(text)
    if match:
        return f"{match.group(1)}/{match.group(2)}"
    return path.name


def inspect_model_file(
    usd_path: str | Path,
    *,
    cfg: dict[str, Any] | None = None,
    object_id: str | None = None,
    object_kind: str | None = None,
    object_path: str | None = None,
    gripper: dict[str, Any] | None = None,
) -> tuple[ObjectAudit, list[dict[str, Any]]]:
    from pxr import Usd

    p = Path(usd_path)
    if not p.is_file():
        raise FileNotFoundError(f"USD file not found: {p}")
    cfg = cfg or load_config()
    gripper = gripper or gripper_opening(cfg)
    stage = Usd.Stage.Open(str(p))
    if stage is None:
        raise RuntimeError(f"cannot open USD: {p}")
    oid = object_id or _model_object_id(p)
    kind = object_kind or _object_kind_from_path(p)
    return _inspect_stage_prim(
        stage,
        usd_path_str=str(usd_path),
        object_id=oid,
        object_kind=kind,
        object_path=object_path,
        source_asset=_model_source_asset(p),
        cfg=cfg,
        gripper=gripper,
        model_only=True,
    )


def _model_index(metadata: dict[str, Any]) -> dict[tuple[str, str], str]:
    index: dict[tuple[str, str], str] = {}
    for rel in metadata.get("models") or []:
        parts = str(rel).strip("./").split("/")
        if "articulated" in parts:
            pos = parts.index("articulated")
            if len(parts) > pos + 2:
                index[(parts[pos + 1], parts[pos + 2])] = str(rel)
    return index


def inspect_scene_interaction(
    interaction_usd: str | Path,
    *,
    cfg: dict[str, Any] | None = None,
    object_set: str | None = None,
) -> AuditDocument:
    """Audit scene-listed articulated objects AS COMPOSED from the interaction scene USD.

    ``Usd.Stage.Open`` resolves references/payloads where the local model files exist; the object subtree in the
    composed stage is what is inspected (colliders, rigid bodies, jointEnabled, limits, drives, mass). A listed
    path with no composed descendants is reported as ``unresolved_references``. This is the variant that carries
    rigid bodies/colliders/enabled joints; the standalone model-only files are audited separately.
    """
    from pxr import Usd

    cfg = cfg or load_config()
    gripper = gripper_opening(cfg)
    interaction = Path(interaction_usd)
    scene_dir = interaction.parent
    interactive_file = scene_dir / "interactive_obj_list.json"
    metadata_file = scene_dir / "metadata.json"
    if not interactive_file.is_file():
        raise FileNotFoundError(f"no interactive_obj_list.json beside {interaction}")
    interactive = json.loads(interactive_file.read_text(encoding="utf-8"))
    metadata = json.loads(metadata_file.read_text(encoding="utf-8")) if metadata_file.is_file() else {}
    index = _model_index(metadata)
    objects: list[ObjectAudit] = []
    logs: list[dict[str, Any]] = []
    with _silence_native_stderr():
        stage = Usd.Stage.Open(str(interaction))
        if stage is None:
            raise RuntimeError(f"cannot open interaction USD: {interaction}")
        for obj_path in interactive.get("articulated") or []:
            obj_path = str(obj_path)
            match = SCENE_MODEL_RE.search(obj_path)
            kind = match.group(1) if match else "unknown"
            rel = index.get((kind, match.group(2))) if match else None
            prim = stage.GetPrimAtPath(obj_path)
            has_composed_children = bool(prim and prim.IsValid() and list(prim.GetChildren()))
            if has_composed_children:
                obj, obj_logs = _inspect_stage_prim(
                    stage,
                    usd_path_str=str(interaction),
                    object_id=obj_path,
                    object_kind=kind,
                    object_path=obj_path,
                    source_asset=rel,
                    cfg=cfg,
                    gripper=gripper,
                    root_prim=prim,
                    model_only=False,
                )
                objects.append(obj)
                logs.extend(obj_logs)
            else:
                objects.append(ObjectAudit(
                    object_id=obj_path,
                    object_kind=kind,
                    object_path=obj_path,
                    source_usd=str(interaction),
                    source_asset=rel,
                    verdict=VERDICT_NOT_OPENABLE,
                    reason="unresolved_references",
                    all_reasons=["unresolved_references"],
                    stage=STAGE_CPU,
                    gpu_status="not_checked_on_gpu",
                    cpu_verdict=VERDICT_NOT_OPENABLE,
                    cpu_reason="unresolved_references",
                    missing_physics=[],
                    notes=["model reference not resolved in composed interaction stage; audit target unresolved"],
                ))
        del stage
    label = object_set or _scene_set_label(scene_dir, interaction)
    return AuditDocument(
        source_usd=str(interaction),
        object_set=label,
        generated_utc=utc_now(),
        gripper_opening=gripper,
        thresholds=_thresholds_record(cfg),
        heuristics_log=logs,
        objects=objects,
    )


def _scene_set_label(scene_dir: Path, interaction: Path) -> str:
    parts = set(scene_dir.parts)
    if "home" in parts:
        return "GRScenes interaction home"
    if "commercial" in parts:
        return "GRScenes interaction commercial"
    return f"scene:{scene_dir.name or interaction.stem}"


def inspect_usd(
    usd_path: str | Path,
    *,
    cfg: dict[str, Any] | None = None,
    object_set: str | None = None,
    kind_hint: str | None = None,
) -> AuditDocument:
    """Inspect one USD: a scene interaction layer (sibling ``interactive_obj_list.json``) or a model stage."""
    p = Path(usd_path)
    if p.is_dir():
        candidate = p / "start_result_interaction.usd"
        if not candidate.is_file():
            raise FileNotFoundError(f"directory has no start_result_interaction.usd: {p}")
        p = candidate
    if not p.is_file():
        raise FileNotFoundError(f"USD path not found: {p}")
    cfg = cfg or load_config()
    if (p.parent / "interactive_obj_list.json").is_file():
        return inspect_scene_interaction(p, cfg=cfg, object_set=object_set)
    gripper = gripper_opening(cfg)
    obj, logs = inspect_model_file(p, cfg=cfg, object_kind=kind_hint, gripper=gripper)
    label = object_set or "GRScenes articulated model assets"
    return AuditDocument(
        source_usd=str(usd_path),
        object_set=label,
        generated_utc=utc_now(),
        gripper_opening=gripper,
        thresholds=_thresholds_record(cfg),
        heuristics_log=logs,
        objects=[obj],
    )
