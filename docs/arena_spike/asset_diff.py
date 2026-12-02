#!/usr/bin/env python3
"""Diff the two fused Go2+ARX5 assets where it matters for grasping.

W2a's successes (10/21 scripted demos, 20/151 Mimic successes) used the **assembler-built** fused USD with the arm
mount at z = 0.0; every failing run since (W2b 0/55, Q2 0/16) used the **URDF-converted** USD with the mount at
z = 0.07. This script reads both with usd-core (no Isaac, no GPU) and reports, for the gripper only, everything that
can change a grasp: pad collision geometry, the TCP frame relative to the pad centres, finger joint axes/limits/drives,
physics materials and friction, contact offsets, masses and inertia, self-collision filtering, and stage units.

    python docs/arena_spike/asset_diff.py --assembler <a.usd> --converted <b.usd> [--json out.json] [--cube <c.usd>]

Exit code 0 always unless an asset cannot be opened; the report is the product.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def _f(value, default=None):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _vec3(value):
    if value is None:
        return None
    try:
        return [round(float(v), 6) for v in value]
    except TypeError:
        return None


def _material(prim, UsdShade, UsdPhysics):
    """Physics material bound to a collision prim: friction lives on the MaterialAPI, values on its prim."""
    out = {}
    rel = prim.GetRelationship("material:binding:physics") or prim.GetRelationship("material:binding")
    if rel:
        targets = rel.GetTargets()
        if targets:
            mat = prim.GetStage().GetPrimAtPath(targets[0])
            out["material"] = str(mat.GetPath())
            api = UsdPhysics.MaterialAPI(mat)
            out["static_friction"] = _f(api.GetStaticFrictionAttr().Get()) if api.GetStaticFrictionAttr() else None
            out["dynamic_friction"] = _f(api.GetDynamicFrictionAttr().Get()) if api.GetDynamicFrictionAttr() else None
            out["restitution"] = _f(api.GetRestitutionAttr().Get()) if api.GetRestitutionAttr() else None
    return out


def describe(path: Path, kind: str) -> dict:
    from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

    stage = Usd.Stage.Open(str(path))
    if stage is None:
        raise SystemExit(f"cannot open {path}")
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    out: dict = {
        "kind": kind,
        "path": str(path),
        "bytes": path.stat().st_size,
        "meters_per_unit": _f(stage.GetMetadata("metersPerUnit")),
        "up_axis": stage.GetMetadata("upAxis"),
        "default_prim": str(stage.GetDefaultPrim().GetPath()),
        "joints": {},
        "bodies": {},
        "tcp": {},
        "filtering": {},
        "articulations": [],
    }

    for prim in stage.Traverse():
        name = prim.GetName()
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            out["articulations"].append(str(prim.GetPath()))
            for attr in ("physxArticulation:enabledSelfCollision", "physxArticulation:solverPositionIterations",
                         "physxArticulation:solverVelocityIterations", "physxArticulation:articulationEnabled"):
                value = prim.GetAttribute(attr).Get()
                if value is not None:
                    out["filtering"][attr] = value
        if prim.IsA(UsdPhysics.PrismaticJoint) or prim.IsA(UsdPhysics.RevoluteJoint):
            if name not in ("joint7", "joint8", "joint1", "joint2", "joint3", "joint4", "joint5", "joint6"):
                continue
            j = UsdPhysics.PrismaticJoint(prim) if prim.IsA(UsdPhysics.PrismaticJoint) else UsdPhysics.RevoluteJoint(prim)
            drive = UsdPhysics.DriveAPI.Get(prim, "linear" if prim.IsA(UsdPhysics.PrismaticJoint) else "angular")
            row = {
                "type": prim.GetTypeName(),
                "axis": str(j.GetAxisAttr().Get()) if j.GetAxisAttr() else None,
                "lower": _f(j.GetLowerLimitAttr().Get()),
                "upper": _f(j.GetUpperLimitAttr().Get()),
                "body0": str(j.GetBody0Rel().GetTargets()[0]) if j.GetBody0Rel().GetTargets() else None,
                "body1": str(j.GetBody1Rel().GetTargets()[0]) if j.GetBody1Rel().GetTargets() else None,
                "local_pos0": _vec3(j.GetLocalPos0Attr().Get()),
                "local_pos1": _vec3(j.GetLocalPos1Attr().Get()),
                "local_rot0": _vec3(j.GetLocalRot0Attr().Get().GetImaginary()) if j.GetLocalRot0Attr().Get() else None,
            }
            if drive and drive:
                row["drive"] = {
                    "stiffness": _f(drive.GetStiffnessAttr().Get()),
                    "damping": _f(drive.GetDampingAttr().Get()),
                    "max_force": _f(drive.GetMaxForceAttr().Get()),
                    "target_position": _f(drive.GetTargetPositionAttr().Get()),
                    "type": drive.GetTypeAttr().Get(),
                }
            for attr in ("physxJoint:maxJointVelocity", "physxJoint:jointFriction", "physics:excludeFromArticulation"):
                value = prim.GetAttribute(attr).Get()
                if value is not None:
                    row[attr] = value
            # mimic / coupling
            for attr in ("physxMimicJoint:mimicJoint", "physxMimicJoint:gearRatio", "physxMimicJoint:offset"):
                value = prim.GetAttribute(attr).Get()
                if value is not None:
                    row[attr] = str(value)
            out["joints"][name] = row

        if prim.HasAPI(UsdPhysics.RigidBodyAPI) and name in ("link6", "link7", "link8", "eef_link"):
            body = UsdPhysics.RigidBodyAPI(prim)
            mass_api = UsdPhysics.MassAPI(prim)
            row = {
                "mass_kg": _f(mass_api.GetMassAttr().Get()),
                "inertia": _vec3(mass_api.GetDiagonalInertiaAttr().Get()),
                "center_of_mass": _vec3(mass_api.GetCenterOfMassAttr().Get()),
                "kinematic": bool(body.GetKinematicEnabledAttr().Get()) if body.GetKinematicEnabledAttr() else None,
                "collisions": [],
            }
            for attr in ("physxRigidBody:disableGravity", "physxRigidBody:enableCCD",
                         "physxRigidBody:solverPositionIterationCount", "physxRigidBody:linearDamping"):
                value = prim.GetAttribute(attr).Get()
                if value is not None:
                    row[attr] = value
            for child in Usd.PrimRange(prim):
                if child == prim or not child.HasAPI(UsdPhysics.CollisionAPI):
                    continue
                coll = {"path": str(child.GetPath())}
                for type_name in ("Cube", "Sphere", "Capsule", "Cylinder", "Mesh"):
                    if child.IsA(getattr(UsdGeom, type_name)):
                        coll["shape"] = type_name
                        break
                if coll.get("shape") == "Cube":
                    coll["size_m"] = _f(UsdGeom.Cube(child).GetSizeAttr().Get())
                else:
                    box = cache.ComputeWorldBound(child).ComputeAlignedRange()
                    if not box.IsEmpty():
                        coll["extents_m"] = _vec3(box.GetSize())
                coll["approximation"] = child.GetAttribute("physics:approximation").Get()
                coll["contact_offset"] = _f(child.GetAttribute("physxCollision:contactOffset").Get())
                coll["rest_offset"] = _f(child.GetAttribute("physxCollision:restOffset").Get())
                coll.update(_material(child, UsdShade, UsdPhysics))
                row["collisions"].append(coll)
            # filtered pairs (self-collision filtering between fingers)
            pairs = []
            for child in Usd.PrimRange(prim):
                rel = child.GetRelationship("physics:filteredPairs")
                if rel:
                    pairs += [str(t) for t in rel.GetTargets()]
            if pairs:
                row["filtered_pairs"] = pairs
            out["bodies"][name] = row

    # TCP frame vs pad centres, in stage (metres) space at the default pose
    def world(path: str):
        prim = stage.GetPrimAtPath(path)
        if not prim or not prim.IsValid():
            return None
        m = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        return m.ExtractTranslation()

    pad_centres = {}
    for pad in ("link7", "link8"):
        body = out["bodies"].get(pad)
        if not body:
            continue
        if body.get("collisions"):
            # use the geometric centre of the pad collider where possible
            first = body["collisions"][0]
            pad_centres[pad] = world(first["path"])
        else:
            pad_centres[pad] = world(str(Path(out["default_prim"]) / f"{pad}"))
    tcp = world(str(Path(out["default_prim"]) / "eef_link")) or world(str(Path(out["default_prim"]) / "link6" / "eef_link"))
    out["tcp"]["world_m"] = _vec3(tcp)
    out["tcp"]["pad_centres_world_m"] = {k: _vec3(v) for k, v in pad_centres.items()}
    if tcp is not None and len(pad_centres) == 2:
        (p7, p8) = list(pad_centres.values())
        mid = [(p7[i] + p8[i]) / 2.0 for i in range(3)]
        out["tcp"]["tcp_to_pad_mid_m"] = round(math.dist(tcm := [float(tcp[i]) for i in range(3)], [float(v) for v in mid]), 6)
        out["tcp"]["tcp_minus_pad_mid_m"] = [round(float(tcp[i]) - float(mid[i]), 6) for i in range(3)]
        out["tcp"]["pad_gap_m"] = round(math.dist([float(p7[i]) for i in range(3)], [float(p8[i]) for i in range(3)]), 6)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--assembler", required=True, help="the W2a assembler-built fused USD")
    ap.add_argument("--converted", required=True, help="the current URDF-converted fused USD")
    ap.add_argument("--json", default="")
    args = ap.parse_args(argv)

    report = {}
    for kind, path in (("assembler_w2a", args.assembler), ("converted_current", args.converted)):
        report[kind] = describe(Path(path), kind)

    keys = [
        ("stage.meters_per_unit", lambda d: d["meters_per_unit"]),
        ("stage.up_axis", lambda d: d["up_axis"]),
        ("stage.default_prim", lambda d: d["default_prim"]),
        ("articulation roots", lambda d: d["articulations"]),
        ("finger joint types", lambda d: {k: d["joints"].get(k, {}).get("type") for k in ("joint7", "joint8")}),
        ("finger axes", lambda d: {k: d["joints"].get(k, {}).get("axis") for k in ("joint7", "joint8")}),
        ("finger limits", lambda d: {k: (d["joints"].get(k, {}).get("lower"), d["joints"].get(k, {}).get("upper")) for k in ("joint7", "joint8")}),
        ("finger drives", lambda d: {k: d["joints"].get(k, {}).get("drive") for k in ("joint7", "joint8")}),
        ("finger mimic/coupling", lambda d: {k: {a: v for a, v in d["joints"].get(k, {}).items() if "mimic" in a.lower() or "gear" in a.lower()} for k in ("joint7", "joint8")}),
        ("pad bodies", lambda d: {k: {kk: vv for kk, vv in d["bodies"].get(k, {}).items() if kk != "collisions"} for k in ("link7", "link8")}),
        ("pad collisions", lambda d: {k: d["bodies"].get(k, {}).get("collisions") for k in ("link7", "link8")}),
        ("tcp", lambda d: d["tcp"]),
        ("self-collision / articulation flags", lambda d: d["filtering"]),
    ]

    rows = []
    for label, getter in keys:
        a = getter(report["assembler_w2a"])
        b = getter(report["converted_current"])
        rows.append({"field": label, "assembler_w2a": a, "converted_current": b, "same": a == b})

    md = ["| field | assembler (W2a) | converted (current) | same |", "|---|---|---|---|"]
    for row in rows:
        md.append(f"| {row['field']} | `{json.dumps(row['assembler_w2a'], default=str)}` | "
                  f"`{json.dumps(row['converted_current'], default=str)}` | {'yes' if row['same'] else '**NO**'} |")
    text = "\n".join(md)
    print(text)
    if args.json:
        Path(args.json).write_text(json.dumps({"rows": rows, "raw": report}, indent=2, default=str))
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
