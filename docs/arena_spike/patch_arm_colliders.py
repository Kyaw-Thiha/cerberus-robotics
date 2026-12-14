#!/usr/bin/env python3
"""Give the arm its collision geometry back, without Isaac and without changing the robot.

The fused USD built on 2026-10-05 has colliders on the Go2 legs only; `link1..link8` have none, so the gripper
cannot touch anything. Lab 3.0's `UrdfConverter` does not help: it dropped `collider_type` ("no such field") and
produces no arm colliders even with the meshes present (measured on the box, 2026-12-02: the intermediate
`go2_arx5.usda` has 0 Mesh prims).

This script takes the URDF's own `<collision><mesh>` entries for the arm links, imports each STL as a USD Mesh,
parents it under the matching body prim at the URDF `<origin>`, and marks it `physics:approximation = convexHull`.
PhysX builds the hull at load; the prim is collision-only (purpose `guide`) so nothing renders differently.
Same prims, same joints, same masses: the composition is untouched, and every joint is still addressed by name.

    python docs/arena_spike/patch_arm_colliders.py \
        --usd data/assets/go2_arx5/go2_arx5.usd \
        --urdf data/assets/go2_arx5/urdf/go2_arx5.urdf \
        --out data/assets/go2_arx5/go2_arx5_fixed.usd

CPU only (pxr + the STL files). Verifies the result with `common.cerberus_description.usd_checks`.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ARM_LINKS = tuple(f"link{i}" for i in range(1, 9))


def read_stl(path: Path) -> tuple[list[tuple[float, float, float]], list[tuple[int, int, int]]]:
    """Binary or ASCII STL -> (unique points, triangles). Small files only, which these are."""
    raw = path.read_bytes()
    if raw[:5] == b"solid" and b"facet" in raw[:200]:
        points: list[tuple[float, float, float]] = []
        tris: list[tuple[int, int, int]] = []
        verts: list[tuple[float, float, float]] = []
        for line in raw.decode("utf-8", "replace").splitlines():
            parts = line.split()
            if len(parts) == 4 and parts[0] == "vertex":
                verts.append(tuple(float(v) for v in parts[1:4]))
                if len(verts) == 3:
                    tris.append((len(points), len(points) + 1, len(points) + 2))
                    points.extend(verts)
                    verts = []
        return points, tris
    count = struct.unpack("<I", raw[80:84])[0]
    points = []
    tris = []
    for i in range(count):
        base = 84 + i * 50
        values = struct.unpack("<12fH", raw[base:base + 50])
        start = len(points)
        for k in range(3):
            points.append((values[3 + 3 * k], values[4 + 3 * k], values[5 + 3 * k]))
        tris.append((start, start + 1, start + 2))
    return points, tris


def urdf_arm_collisions(urdf: Path) -> dict[str, dict]:
    """link name -> {mesh, scale, xyz, rpy} from the URDF's collision elements."""
    root = ET.parse(str(urdf)).getroot()
    out: dict[str, dict] = {}
    for link in root.findall("link"):
        name = link.get("name")
        if name not in ARM_LINKS:
            continue
        collision = link.find("collision")
        if collision is None:
            continue
        geometry = collision.find("geometry")
        mesh = geometry.find("mesh") if geometry is not None else None
        if mesh is None:
            continue
        scale = tuple(float(v) for v in (mesh.get("scale") or "1 1 1").split())
        origin = collision.find("origin")
        xyz = tuple(float(v) for v in (origin.get("xyz") if origin is not None else "0 0 0").split())
        rpy = tuple(float(v) for v in (origin.get("rpy") if origin is not None else "0 0 0").split())
        out[name] = {"mesh": mesh.get("filename"), "scale": scale, "xyz": xyz, "rpy": rpy}
    return out


def _quat_from_rpy(rpy: tuple[float, float, float]):
    roll, pitch, yaw = rpy
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return (
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    )


def patch(usd_path: Path, urdf: Path, out_path: Path) -> dict:
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

    collisions = urdf_arm_collisions(urdf)
    stage = Usd.Stage.Open(str(usd_path))
    bodies = {p.GetName(): p for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)}
    report: dict = {"usd": str(usd_path), "out": str(out_path), "added": {}, "skipped": {}}

    for link in ARM_LINKS:
        body = bodies.get(link)
        if body is None:
            report["skipped"][link] = "body not in the stage"
            continue
        existing = [c for c in Usd.PrimRange(body) if c != body and c.HasAPI(UsdPhysics.CollisionAPI)]
        if existing:
            report["skipped"][link] = f"already has {len(existing)} collider(s)"
            continue
        entry = collisions.get(link)
        if entry is None:
            report["skipped"][link] = "URDF has no collision mesh for this link"
            continue
        mesh_path = Path(entry["mesh"])
        if not mesh_path.is_absolute():
            mesh_path = (urdf.parent / mesh_path)
        if not mesh_path.is_file():
            report["skipped"][link] = f"mesh missing: {mesh_path}"
            continue

        points, tris = read_stl(mesh_path)
        sx, sy, sz = entry["scale"]
        prim_path = f"{body.GetPath()}/colliders/{link}_collision"
        xform = UsdGeom.Xform.Define(stage, f"{body.GetPath()}/colliders").GetPrim()
        UsdGeom.Imageable(xform).CreatePurposeAttr(UsdGeom.Tokens.guide)
        mesh = UsdGeom.Mesh.Define(stage, prim_path)
        mesh.CreatePointsAttr([Gf.Vec3f(p[0] * sx, p[1] * sy, p[2] * sz) for p in points])
        mesh.CreateFaceVertexCountsAttr([3] * len(tris))
        mesh.CreateFaceVertexIndicesAttr([i for tri in tris for i in tri])
        mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        mesh.CreateDoubleSidedAttr(False)
        UsdGeom.Imageable(mesh.GetPrim()).CreatePurposeAttr(UsdGeom.Tokens.guide)
        xf = UsdGeom.Xformable(mesh.GetPrim())
        xf.AddTranslateOp().Set(Gf.Vec3d(*entry["xyz"]))
        q = _quat_from_rpy(entry["rpy"])
        xf.AddOrientOp().Set(Gf.Quatf(q[0], q[1], q[2], q[3]))
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
        mesh.GetPrim().CreateAttribute("physics:approximation", Sdf.ValueTypeNames.Token).Set("convexHull")
        report["added"][link] = {"prim": prim_path, "points": len(points), "triangles": len(tris),
                                 "mesh": str(mesh_path)}

    stage.Export(str(out_path))
    return report


def main(argv: list[str] | None = None) -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--usd", required=True)
    ap.add_argument("--urdf", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--json", default="")
    args = ap.parse_args(argv)

    report = patch(Path(args.usd), Path(args.urdf), Path(args.out))
    from common.cerberus_description.usd_checks import verify_grasp_asset

    check = verify_grasp_asset(args.out)
    report["check_ok"] = check["ok"]
    report["failures"] = check["failures"]
    report["grasp"] = check["grasp"]
    text = json.dumps(report, indent=2, default=str)
    print(text)
    if args.json:
        Path(args.json).write_text(text)
    return 0 if check["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
