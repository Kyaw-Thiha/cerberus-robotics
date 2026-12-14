#!/usr/bin/env python3
"""Pad-box diagnostic asset: replace each finger's convex hull with a flat box whose inner face is the pad face.

The patched asset collides each finger with a convex hull of the whole finger STL. That hull is a wedge: measured at
the pad tip it is 2.6 mm thick, and 1.5 cm behind the tip it is 19 mm thick with its inner face 3.4 mm closer to the
cube (see stage0_recovery.md). Closing therefore contacts the cube on a slanted face that pushes it out of the jaws.

This script keeps every other collider (arm hulls, legs) and, for link7/link8 only:
  * deactivates the existing hull colliders under `<body>/colliders`,
  * adds a Cube collider sized (pad depth, 5 mm thickness, pad height) whose INNER face lies exactly on the measured
    pad face plane, i.e. the highest-y vertex plane of the pad region for link7 and the lowest-y one for link8.

A Cube is convex by construction; `physics:approximation` is left off because PhysX treats a Cube as exact.
This is a DIAGNOSTIC asset (labelled "padboxes" in every result), never a proposed production asset.

    python docs/arena_spike/q3/make_pad_box_asset.py --usd <patched.usd> --urdf <go2_arx5.urdf> \
        --out <padboxes.usd> --json <report.json>
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

PAD_BOX_THICKNESS_M = 0.005  # along the closing axis (y in the finger frame); the brief's 5 mm floor
PAD_BOX_DEPTH_M = 0.015  # along the finger (x): the spec's 15 mm pad depth, measured back from the tip
PAD_TIP_X = 0.055  # vertices with x >= this are the pad region (matches the spec's 15 mm pad depth)

# The wedge cross-section this box replaces, measured in stage0_recovery.md from the same link7.STL convex hull:
# x (finger frame) -> (hull y extent, thickness), inner face receding 3.4 mm over 1.5 cm at ~31 deg.
WEDGE_HULL_SLICES = [
    {"x_m": 0.070, "y_min": -0.0255, "y_max": -0.0229, "thickness_m": 0.0026},
    {"x_m": 0.065, "y_min": -0.0285, "y_max": -0.0204, "thickness_m": 0.0081},
    {"x_m": 0.060, "y_min": -0.0314, "y_max": -0.0178, "thickness_m": 0.0136},
    {"x_m": 0.055, "y_min": -0.0344, "y_max": -0.0153, "thickness_m": 0.0191},
]


def read_stl(path: Path) -> list[tuple[float, float, float]]:
    raw = path.read_bytes()
    if raw[:5] == b"solid" and b"facet" in raw[:200]:
        pts = []
        for line in raw.decode("utf-8", "replace").splitlines():
            parts = line.split()
            if len(parts) == 4 and parts[0] == "vertex":
                pts.append((float(parts[1]), float(parts[2]), float(parts[3])))
        return pts
    count = struct.unpack("<I", raw[80:84])[0]
    pts = []
    for i in range(count):
        b = 84 + i * 50
        v = struct.unpack("<12fH", raw[b:b + 50])
        for k in range(3):
            pts.append((v[3 + 3 * k], v[4 + 3 * k], v[5 + 3 * k]))
    return pts


def urdf_mesh_for(urdf: Path, link: str) -> Path:
    root = ET.parse(str(urdf)).getroot()
    for entry in root.findall("link"):
        if entry.get("name") != link:
            continue
        col = entry.find("collision")
        if col is None:
            raise SystemExit(f"{link}: no collision element")
        mesh = col.find("geometry/mesh")
        if mesh is None:
            raise SystemExit(f"{link}: collision is not a mesh")
        return Path(mesh.get("filename"))
    raise SystemExit(f"{link}: link not found in {urdf}")


def pad_geometry(mesh_path: Path) -> dict:
    """Pad region of one finger STL: depth/height extents and the face plane closest to the gripper centreline."""
    pts = read_stl(mesh_path)
    face = [p for p in pts if p[0] >= PAD_TIP_X]
    if not face:
        raise SystemExit(f"{mesh_path}: no vertices at x >= {PAD_TIP_X}")
    x_max = max(p[0] for p in face)
    x_min = min(p[0] for p in face)
    y_min = min(p[1] for p in face)
    y_max = max(p[1] for p in face)
    z_min = min(p[2] for p in face)
    z_max = max(p[2] for p in face)
    # link7 (negative y) faces the cube with its max-y plane; link8 (positive y) with its min-y plane.
    inner_y = y_max if (y_min + y_max) < 0 else y_min
    return {
        "mesh": str(mesh_path),
        "pad_region": {
            "x_min": round(x_min, 6), "x_max": round(x_max, 6),
            "y_min": round(y_min, 6), "y_max": round(y_max, 6),
            "z_min": round(z_min, 6), "z_max": round(z_max, 6),
        },
        "pad_face_y": round(inner_y, 6),
        "pad_height_m": round(z_max - z_min, 6),
        "pad_depth_m": round(min(PAD_BOX_DEPTH_M, x_max - x_min), 6),
    }


def make_padboxes(usd_path: Path, urdf: Path, out_path: Path, thickness_m: float = PAD_BOX_THICKNESS_M,
                  split_translate_scale: bool = False) -> dict:
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.Open(str(usd_path))
    if stage is None:
        raise SystemExit(f"cannot open {usd_path}")
    bodies = {p.GetName(): p for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)}
    report: dict = {"usd": str(usd_path), "out": str(out_path), "pads": {}, "deactivated": [],
                    "wedge_hull_slices": WEDGE_HULL_SLICES, "box_thickness_m": float(thickness_m),
                    "split_translate_scale": bool(split_translate_scale)}

    for link in ("link7", "link8"):
        body = bodies.get(link)
        if body is None:
            raise SystemExit(f"{link}: body prim not found")
        # Deactivate EVERY existing finger collider, including the converter's instance-proxy hull
        # (`<body>/<link>_1/<link>`, which a plain PrimRange does not see — the 2026-12-07 gate caught it) and the
        # patch's `<body>/colliders/<link>_collision`. An instance-proxy collider is removed by deactivating its
        # nearest instance root.
        targets: set[str] = set()
        for prim in Usd.PrimRange(body, Usd.TraverseInstanceProxies()):
            if prim == body or not prim.HasAPI(UsdPhysics.CollisionAPI):
                continue
            q, inst_root = prim, None
            while q and q.GetPath() != body.GetPath():
                if q.IsInstance():
                    inst_root = q
                q = q.GetParent()
            targets.add(str((inst_root or prim).GetPath()))
        for path in sorted(targets):
            target = stage.GetPrimAtPath(path)
            if target and target.IsActive():
                target.SetActive(False)
                report["deactivated"].append(path)
        mesh = urdf_mesh_for(urdf, link)
        pad = pad_geometry(mesh)
        face_y = pad["pad_face_y"]
        thickness = float(thickness_m)
        # The inner face is the pad face; the box grows away from the gripper centreline.
        centre_y = face_y + (thickness / 2.0 if face_y > 0 else -thickness / 2.0)
        centre_x = pad["pad_region"]["x_max"] - pad["pad_depth_m"] / 2.0
        centre_z = (pad["pad_region"]["z_min"] + pad["pad_region"]["z_max"]) / 2.0
        size = (pad["pad_depth_m"], thickness, pad["pad_height_m"])
        if split_translate_scale:
            # Isaac Sim 6 guidance (physics-simulation skill, "Static Colliders with Scale"): translate on a
            # parent xform, scale on the child mesh. A translate AND scale authored on the same prim that carries
            # CollisionAPI is the pattern the guidance warns makes PhysX use the wrong collision bounds.
            holder_path = f"{body.GetPath()}/colliders/{link}_pad_box"
            holder = UsdGeom.Xform.Define(stage, holder_path)
            UsdGeom.Xformable(holder.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(centre_x, centre_y, centre_z))
            UsdGeom.Imageable(holder.GetPrim()).CreatePurposeAttr(UsdGeom.Tokens.guide)
            prim_path = f"{holder_path}/box"
            cube = UsdGeom.Cube.Define(stage, prim_path)
            cube.CreateSizeAttr(1.0)
            UsdGeom.Xformable(cube.GetPrim()).AddScaleOp().Set(Gf.Vec3f(*size))
            UsdGeom.Imageable(cube.GetPrim()).CreatePurposeAttr(UsdGeom.Tokens.guide)
            UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
            structure = "split_translate_scale"
        else:
            prim_path = f"{body.GetPath()}/colliders/{link}_pad_box"
            cube = UsdGeom.Cube.Define(stage, prim_path)
            cube.CreateSizeAttr(1.0)
            xf = UsdGeom.Xformable(cube.GetPrim())
            xf.AddTranslateOp().Set(Gf.Vec3d(centre_x, centre_y, centre_z))
            xf.AddScaleOp().Set(Gf.Vec3f(*size))
            UsdGeom.Imageable(cube.GetPrim()).CreatePurposeAttr(UsdGeom.Tokens.guide)
            UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
            structure = "single_prim_translate_and_scale"
        report["pads"][link] = {
            "prim": prim_path,
            "structure": structure,
            "centre_finger_frame": [round(centre_x, 6), round(centre_y, 6), round(centre_z, 6)],
            "size_m": [round(v, 6) for v in size],
            "inner_face_y": round(centre_y - (thickness / 2.0 if face_y > 0 else -thickness / 2.0), 6),
            "pad_face_y": face_y,
            "faces_y_finger_frame": [round(centre_y - thickness / 2.0, 6),
                                     round(centre_y + thickness / 2.0, 6)],
            "replaced_hull": {
                "approximation": "convexHull of the whole finger STL",
                "slice_at_pad_tip_m": WEDGE_HULL_SLICES[0],
                "slice_15mm_back_m": WEDGE_HULL_SLICES[-1],
                "inner_face_slope_note": "inner face recedes 3.4 mm over 1.5 cm (~31 deg from the closing axis)",
            },
            "mesh": str(mesh),
            "pad_region": pad["pad_region"],
        }
    stage.Export(str(out_path))
    return report


def main(argv=None) -> int:
    try:
        import pxr  # noqa: F401
    except Exception as exc:  # noqa: BLE001
        print(f"pxr (usd-core) is required: {exc}", file=sys.stderr)
        return 2
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--usd", required=True)
    ap.add_argument("--urdf", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--json", default="")
    ap.add_argument("--thickness-mm", type=float, default=PAD_BOX_THICKNESS_M * 1000.0,
                    help="pad box thickness along the closing axis (default 5.0, reproduces the original build)")
    ap.add_argument("--split-scale", action="store_true",
                    help="author translate on a parent xform and scale on the Cube (Isaac Sim 6 guidance); "
                         "default keeps the original single-prim authoring")
    args = ap.parse_args(argv)
    report = make_padboxes(Path(args.usd), Path(args.urdf), Path(args.out), thickness_m=args.thickness_mm / 1000.0,
                           split_translate_scale=args.split_scale)
    text = json.dumps(report, indent=2)
    if args.json:
        Path(args.json).write_text(text)
        print(f"{args.json}: pads={list(report['pads'])}, deactivated={len(report['deactivated'])}")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
