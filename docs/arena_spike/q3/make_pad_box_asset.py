#!/usr/bin/env python3
"""S1b diagnostic asset: replace the finger convex hulls with explicit flat pad boxes (CPU, usd-core).

The patched asset collides each finger with a convex hull of the whole finger STL. That hull is a wedge: measured at
the pad tip it is 2.6 mm thick, and 1.5 cm behind the tip it is 19 mm thick with its inner face 3.4 mm closer to the
cube (see stage0_recovery.md). Closing therefore contacts the cube on a slanted face that pushes it out of the jaws.

This script keeps every other collider (arm hulls, legs) and, for link7/link8 only:
  * deactivates the existing hull colliders under `<body>/colliders`,
  * adds a Cube collider of size (0.015, 0.005, 0.060) m at the measured pad-face centroid, flat face towards the cube.

A Cube is convex by construction; `physics:approximation` is left off because PhysX treats a Cube as exact.
This is a DIAGNOSTIC asset (labelled "padboxes" in every result), never a proposed production asset.

    python docs/arena_spike/q3/make_pad_box_asset.py --usd <patched.usd> --out <padboxes.usd> [--json report.json]
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

PAD_BOX_SIZE = (0.015, 0.005, 0.060)  # x (deep), y (thick, >= 5 mm), z (tall)
PAD_TIP_X = 0.055  # vertices with x >= this are the pad (matches the spec's 15 mm pad depth)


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


def pad_centre(mesh_path: Path) -> tuple[float, float, float]:
    pts = read_stl(mesh_path)
    face = [p for p in pts if p[0] >= PAD_TIP_X]
    if not face:
        raise SystemExit(f"{mesh_path}: no vertices at x >= {PAD_TIP_X}")
    n = len(face)
    return (
        (min(p[0] for p in face) + max(p[0] for p in face)) / 2.0,
        sum(p[1] for p in face) / n,
        sum(p[2] for p in face) / n,
    )


def make_padboxes(usd_path: Path, urdf: Path, out_path: Path) -> dict:
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.Open(str(usd_path))
    if stage is None:
        raise SystemExit(f"cannot open {usd_path}")
    bodies = {p.GetName(): p for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)}
    report: dict = {"usd": str(usd_path), "out": str(out_path), "pads": {}, "deactivated": []}

    for link in ("link7", "link8"):
        body = bodies.get(link)
        if body is None:
            raise SystemExit(f"{link}: body prim not found")
        # Deactivate the old finger hull colliders; they are the wedge this diagnostic removes.
        for prim in Usd.PrimRange(body):
            if prim == body:
                continue
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                prim.SetActive(False)
                report["deactivated"].append(str(prim.GetPath()))
        mesh = urdf_mesh_for(urdf, link)
        cx, cy, cz = pad_centre(mesh)
        prim_path = f"{body.GetPath()}/colliders/{link}_pad_box"
        cube = UsdGeom.Cube.Define(stage, prim_path)
        cube.CreateSizeAttr(1.0)
        xf = UsdGeom.Xformable(cube.GetPrim())
        xf.AddTranslateOp().Set(Gf.Vec3d(cx, cy, cz))
        xf.AddScaleOp().Set(Gf.Vec3f(*PAD_BOX_SIZE))
        UsdGeom.Imageable(cube.GetPrim()).CreatePurposeAttr(UsdGeom.Tokens.guide)
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        report["pads"][link] = {
            "prim": prim_path,
            "centre_finger_frame": [round(cx, 6), round(cy, 6), round(cz, 6)],
            "size_m": list(PAD_BOX_SIZE),
            "faces_y_finger_frame": [round(cy - PAD_BOX_SIZE[1] / 2.0, 6), round(cy + PAD_BOX_SIZE[1] / 2.0, 6)],
            "mesh": str(mesh),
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
    args = ap.parse_args(argv)
    report = make_padboxes(Path(args.usd), Path(args.urdf), Path(args.out))
    text = json.dumps(report, indent=2)
    if args.json:
        Path(args.json).write_text(text)
        print(f"{args.json}: pads={list(report['pads'])}, deactivated={len(report['deactivated'])}")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
