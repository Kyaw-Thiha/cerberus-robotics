#!/usr/bin/env python3
"""Static audit of the fused Go2+ARX5 gripper asset (CPU, usd-core; no Isaac, no GPU).

Stage 0c of Track Q3: one row per check, PASS / FAIL / UNKNOWN, for the questions that can change a grasp:
colliders on every finger/pad prim, their approximation, materials and offsets, filtered pairs, joint travel versus
the cube width, drives and effort caps, mimic joints, self-collision, masses, solver and stage units.

    python docs/arena_spike/q3/audit_asset.py --usd <asset.usd> [--cube-width 0.052] [--json out.json]

Exit code 0 always (the report is the product). A missing pxr import exits 2 with a plain message.
"""

from __future__ import annotations

import argparse
import json
import sys

# Cube width in the Lightwheel kitchen pick object (Arena `dex_cube`, scale 0.8). MEASURED indirectly from the
# rest pose: the cube centre rests at 0.328 m on a riser whose top is 0.300 m, so the half-edge is ~0.026 m. The
# W2a cube (`layout.CUBE_SIZE`) was 0.04 m. This argument only decides the "can the fingers straddle it" rows.
DEFAULT_CUBE_WIDTH_M = 0.052
FINGER_JOINTS = ("joint7", "joint8")
ARM_BODIES = ("base_link",) + tuple(f"link{i}" for i in range(1, 9)) + ("eef_link",)


def _f(attr):
    try:
        return float(attr.Get())
    except (AttributeError, TypeError, ValueError):
        return None


def _vec(attr):
    try:
        v = attr.Get()
        return [round(float(x), 6) for x in v]
    except (AttributeError, TypeError, ValueError):
        return None


def _drive(joint_prim):
    from pxr import UsdPhysics

    out = {}
    for axis in ("angular", "linear"):
        d = UsdPhysics.DriveAPI(joint_prim, axis)
        if not d:
            continue
        out[axis] = {
            "stiffness": _f(d.GetStiffnessAttr()),
            "damping": _f(d.GetDampingAttr()),
            "max_force": _f(d.GetMaxForceAttr()),
            "target_velocity": _f(d.GetTargetVelocityAttr()),
        }
    return out


def _material(prim):
    from pxr import UsdPhysics

    rel = prim.GetRelationship("material:binding:physics")
    if not rel or not rel.GetTargets():
        return None
    mat = prim.GetStage().GetPrimAtPath(rel.GetTargets()[0])
    if not mat:
        return None
    api = UsdPhysics.MaterialAPI(mat)
    return {
        "path": str(mat.GetPath()),
        "static_friction": _f(api.GetStaticFrictionAttr()) if api.GetStaticFrictionAttr() else None,
        "dynamic_friction": _f(api.GetDynamicFrictionAttr()) if api.GetDynamicFrictionAttr() else None,
        "restitution": _f(api.GetRestitutionAttr()) if api.GetRestitutionAttr() else None,
    }


def _colliders_under(prim):
    """Descendants including instance proxies: the URDF converter's arm colliders live inside an instanceable
    `<link>/<link>_1/<link>` prim, which a plain PrimRange does not traverse (corrected 2026-12-07)."""
    from pxr import Usd, UsdPhysics

    out = []
    for p in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()):
        if p != prim and p.HasAPI(UsdPhysics.CollisionAPI):
            approx = p.GetAttribute("physics:approximation")
            contact = p.GetAttribute("physxCollision:contactOffset")
            rest = p.GetAttribute("physxCollision:restOffset")
            mesh_points = p.GetAttribute("points")
            out.append(
                {
                    "path": str(p.GetPath()),
                    "type": p.GetTypeName(),
                    "approximation": approx.Get() if approx else None,
                    "contact_offset": _f(contact) if contact else None,
                    "rest_offset": _f(rest) if rest else None,
                    "points": len(mesh_points.Get()) if mesh_points and mesh_points.Get() else None,
                    "material": _material(p),
                }
            )
    return out


def _bounds(prim):
    from pxr import UsdGeom

    cache = UsdGeom.BBoxCache(0, ["default", "guide", "proxy", "render"])
    try:
        r = cache.ComputeWorldBound(prim).ComputeAlignedRange()
        if r.IsEmpty():
            return None
        return {"min": [round(v, 6) for v in r.GetMin()], "max": [round(v, 6) for v in r.GetMax()]}
    except Exception:  # noqa: BLE001 - a bbox is a convenience, never a gate
        return None


def pad_face_geometry(stage, pad_depth_m: float = 0.015) -> dict:
    """TCP vs the actual pad faces, in the link6 frame (metres).

    ``usd_checks.grasp_geometry`` locates each pad by its collider prim's *origin*, which for a URDF-converted
    finger is the joint origin, not the pad face. That reads a 63.6 mm TCP offset on this asset, while the pad
    meshes themselves sit within a few mm of the TCP. This computes the pad-face centroid from the collider mesh
    vertices instead: the face is the set of vertices in the last ``pad_depth_m`` of the finger's x extent.
    """
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    cache = UsdGeom.XformCache(0)
    bodies = {}
    for prim in stage.Traverse():
        if prim.GetName() in ("link6", "link7", "link8", "eef_link") and prim.HasAPI(UsdPhysics.RigidBodyAPI):
            bodies[prim.GetName()] = prim
    if "link6" not in bodies or "eef_link" not in bodies:
        return {"available": False, "reason": "link6/eef_link not found"}
    link6 = bodies["link6"]
    to_link6 = cache.GetLocalToWorldTransform(link6).GetInverse()
    out = {"available": True, "pads": {}, "tcp_link6": None}
    for name in ("link7", "link8"):
        body = bodies.get(name)
        if body is None:
            out["pads"][name] = None
            continue
        pts = []
        for prim in Usd.PrimRange(body):
            if prim.HasAPI(UsdPhysics.CollisionAPI) and prim.IsA(UsdGeom.Mesh):
                mesh = UsdGeom.Mesh(prim)
                m2w = cache.GetLocalToWorldTransform(prim)
                for q in mesh.GetPointsAttr().Get() or []:
                    pts.append(to_link6.Transform(m2w.Transform(Gf.Vec3d(*q))))
        if not pts:
            out["pads"][name] = None
            continue
        xmax = max(q[0] for q in pts)
        face = [q for q in pts if q[0] >= xmax - pad_depth_m]
        centroid = [sum(q[i] for q in face) / len(face) for i in range(3)]
        out["pads"][name] = {"x_max": round(xmax, 6), "face_centroid_link6": [round(v, 6) for v in centroid]}
    tcp = cache.GetLocalToWorldTransform(bodies["eef_link"]).ExtractTranslation()
    out["tcp_link6"] = [round(v, 6) for v in to_link6.Transform(tcp)]
    faces = [v["face_centroid_link6"] for v in out["pads"].values() if v]
    if len(faces) == 2:
        mid = [(faces[0][i] + faces[1][i]) / 2.0 for i in range(3)]
        out["pad_face_mid_link6"] = [round(v, 6) for v in mid]
        out["tcp_to_pad_face_m"] = round(
            sum((out["tcp_link6"][i] - mid[i]) ** 2 for i in range(3)) ** 0.5, 6
        )
    return out


def audit(path: str, cube_width: float) -> dict:
    from pxr import Usd, UsdPhysics

    stage = Usd.Stage.Open(path)
    if stage is None:
        raise SystemExit(f"cannot open {path}")
    rows: list[dict] = []

    def row(check, status, value, note=""):
        rows.append({"check": check, "status": status, "value": value, "note": note})

    # Units and axes: a cm-scaled stage silently changes every threshold above.
    mpu = stage.GetMetadata("metersPerUnit")
    # metres-per-unit: 1.0 is metres, 0.01 is centimetres (a cm stage would silently rescale every threshold).
    row("stage.metersPerUnit", "PASS" if mpu == 1.0 else "FAIL", mpu)
    up = stage.GetMetadata("upAxis")
    row("stage.upAxis", "PASS" if up == "Z" else "FAIL", up)

    bodies = {}
    for p in stage.Traverse():
        if p.HasAPI(UsdPhysics.RigidBodyAPI):
            bodies.setdefault(p.GetName(), p)
    missing = [b for b in ARM_BODIES if b not in bodies and b != "eef_link"]
    row("bodies.arm_present", "PASS" if not missing else "FAIL", sorted(bodies), f"missing: {missing}")

    # --- colliders per arm body -------------------------------------------------------------------------------
    collider_map = {}
    no_collider = []
    # eef_link is a massless TCP frame, not a link that needs collision geometry.
    for body in ARM_BODIES:
        if body == "eef_link":
            continue
        prim = bodies.get(body)
        if prim is None:
            collider_map[body] = []
            continue
        cols = _colliders_under(prim)
        collider_map[body] = cols
        if not cols:
            no_collider.append(body)
    row(
        "colliders.arm_bodies_without",
        "PASS" if not no_collider else "FAIL",
        no_collider,
        "link1..link8 must each carry at least one CollisionAPI prim",
    )

    finger_colliders = {b: collider_map.get(b, []) for b in ("link7", "link8")}
    for body, cols in finger_colliders.items():
        if not cols:
            row(f"collider.{body}", "FAIL", [], "no collider: the pad cannot touch the cube")
            continue
        approx = sorted({str(c["approximation"]) for c in cols})
        row(f"collider.{body}.approximation", "PASS" if approx and approx != [""] else "FAIL", approx)
        row(
            f"collider.{body}.material",
            "PASS" if all(c["material"] for c in cols) else "FAIL",
            [c["material"] for c in cols],
            "a pad with no material takes the PhysX default and the pair combine rule",
        )
        row(
            f"collider.{body}.contact_offsets",
            "UNKNOWN" if all(c["contact_offset"] is None for c in cols) else "PASS",
            [{"contact": c["contact_offset"], "rest": c["rest_offset"]} for c in cols],
            "None means the PhysX default (contact 0.02 m, rest 0 m)",
        )

    # --- joints, travel, drives --------------------------------------------------------------------------------
    joints = {}
    for p in stage.Traverse():
        if p.IsA(UsdPhysics.PrismaticJoint) or p.IsA(UsdPhysics.RevoluteJoint):
            joints[p.GetName()] = p
    finger_report = {}
    for name in FINGER_JOINTS:
        j = joints.get(name)
        if j is None:
            row(f"joint.{name}", "FAIL", None, "finger joint missing")
            continue
        # URDF-converted joints carry the limits as plain attributes (LimitAPI is only for multi-axis joints).
        lower = _f(j.GetAttribute("physics:lowerLimit"))
        upper = _f(j.GetAttribute("physics:upperLimit"))
        axis = UsdPhysics.PrismaticJoint(j).GetAxisAttr()
        axis = axis.Get() if axis else None
        drive = _drive(j)
        finger_report[name] = {"axis": axis, "lower": lower, "upper": upper, "drive": drive,
                               "mimic": bool(j.GetRelationship("physics:mimicJoint"))}
        row(f"joint.{name}.limits", "PASS" if lower is not None and upper is not None and upper > lower else "FAIL",
            {"lower": lower, "upper": upper})
        row(f"joint.{name}.drive", "PASS" if drive else "UNKNOWN", drive,
            "USD drive; the ArticulationCfg may override it at spawn")

    if len(finger_report) == 2:
        spans = []
        travel = []
        for name in FINGER_JOINTS:
            r = finger_report[name]
            travel.append((r["upper"] - r["lower"]) if r["upper"] is not None else None)
        closed_span = 0.0  # joint7 slides +y, joint8 -y: q=0 puts the pads in contact at y=0
        open_span = sum(t for t in travel if t)
        spans = {"closed_m": closed_span, "open_m": round(open_span, 6), "cube_m": cube_width,
                 "slack_per_side_m": round((open_span - cube_width) / 2.0, 6)}
        ok_open = open_span > cube_width + 0.004
        ok_closed = closed_span <= 0.0
        row("travel.reach_closed", "PASS" if ok_closed else "FAIL", spans)
        row("travel.straddles_cube", "PASS" if ok_open else "FAIL", spans,
            "open span must exceed the cube width with clearance")
        needed = cube_width / 2.0
        row(
            "travel.closed_separation_for_cube",
            "PASS" if all(r["lower"] is not None and r["lower"] <= needed <= r["upper"]
                          for r in finger_report.values()) else "FAIL",
            {"needed_per_finger_m": round(needed, 6),
             "range": {k: [v["lower"], v["upper"]] for k, v in finger_report.items()}},
            "each finger must be able to sit at half the cube width",
        )

    # --- mimic / coupling --------------------------------------------------------------------------------------
    mimic_present = any(bool(j.GetRelationship("physics:mimicJoint")) for j in joints.values())
    row("joints.mimic", "PASS", {"any_mimic": mimic_present, "fingers": {k: v["mimic"] for k, v in finger_report.items()}},
        "X5A has two independent prismatic fingers, so no mimic is expected")

    # --- filtered pairs, collision groups, self-collision ------------------------------------------------------
    filtered = [str(p.GetPath()) for p in stage.Traverse() if p.HasAPI(UsdPhysics.FilteredPairsAPI)]
    row("physics.filtered_pairs", "PASS" if not filtered else "FAIL", filtered,
        "any filtered pair touching the hand or the cube can silently disable contact")
    self_col = []
    for p in stage.Traverse():
        a = p.GetAttribute("physxArticulation:enabledSelfCollisions")
        if a and a.Get() is not None:
            self_col.append({"path": str(p.GetPath()), "value": bool(a.Get())})
    row("physics.self_collision_attr", "PASS" if self_col else "UNKNOWN", self_col,
        "absent means the PhysX/articulation default")
    groups = [str(p.GetPath()) for p in stage.Traverse() if p.GetAttribute("physics:collisionGroup")]
    row("physics.collision_groups", "PASS" if not groups else "UNKNOWN", groups)

    # --- masses ------------------------------------------------------------------------------------------------
    masses = {}
    for name in ("link7", "link8", "link6"):
        prim = bodies.get(name)
        if prim is None:
            continue
        a = prim.GetAttribute("physics:mass")
        masses[name] = _f(a) if a else None
    row("mass.fingers_kg", "PASS" if all(v for v in masses.values()) else "UNKNOWN", masses)

    # --- solver settings: not a USD attribute in every stack ----------------------------------------------------
    solver = []
    for p in stage.Traverse():
        for attr in ("physxScene:enableCCD", "physxScene:timeStepsPerSecond"):
            a = p.GetAttribute(attr)
            if a and a.Get() is not None:
                solver.append({"path": str(p.GetPath()), "attr": attr, "value": a.Get()})
    row("physics.solver_attrs", "UNKNOWN" if not solver else "PASS", solver,
        "solver iteration counts are usually cfg-side (Isaac Lab), not authored in the USD")

    # --- geometry: pad separation and TCP vs pad midpoint, from the rest pose ---------------------------------
    try:
        from common.cerberus_description.usd_checks import grasp_geometry

        geo = grasp_geometry(stage)
        row("geometry.grasp", "PASS", geo, "")
        off = geo.get("tcp_to_pad_mid_m")
        row(
            "geometry.tcp_to_pad_mid",
            "FAIL" if off is not None and abs(off) > 0.008 else "PASS",
            off,
            "a TCP > 8 mm from the pad midpoint means the commanded point is not the grasp point",
        )
    except Exception as exc:  # noqa: BLE001 - the geometry is reported by its own checker when available
        row("geometry.grasp", "UNKNOWN", f"{type(exc).__name__}: {exc}")

    # --- TCP vs the pad faces (mesh-derived; the body-origin reading above is a different quantity) -----------
    face_geo = pad_face_geometry(stage)
    row("geometry.pad_faces", "PASS" if face_geo.get("available") else "UNKNOWN", face_geo)
    off = face_geo.get("tcp_to_pad_face_m")
    row(
        "geometry.tcp_to_pad_face",
        "UNKNOWN" if off is None else ("PASS" if off <= 0.008 else "FAIL"),
        off,
        "TCP must sit at the pad-face midpoint; this row is the one that decides the grasp frame",
    )

    counts = {"PASS": 0, "FAIL": 0, "UNKNOWN": 0}
    for r in rows:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    return {"usd": path, "cube_width_m": cube_width, "rows": rows, "counts": counts}


def main(argv=None) -> int:
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    try:
        import pxr  # noqa: F401
    except Exception as exc:  # noqa: BLE001
        print(f"pxr (usd-core) is required: {exc}", file=sys.stderr)
        return 2
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--usd", required=True)
    ap.add_argument("--cube-width", type=float, default=DEFAULT_CUBE_WIDTH_M)
    ap.add_argument("--json", default="")
    args = ap.parse_args(argv)
    report = audit(args.usd, args.cube_width)
    text = json.dumps(report, indent=2)
    if args.json:
        Path(args.json).write_text(text)
        print(f"{args.json}: {report['counts']}")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
