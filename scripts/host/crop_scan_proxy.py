#!/usr/bin/env python3
"""Crop a scene's LiDAR proxy to the corridor around its walkable area (the sensor's own range decides the margin).

Why: a commercial scene ships every product as its own mesh (the shop here: 25 k meshes, 155 M triangles, 402 MB),
and Isaac Lab's ray caster builds that mesh **in ISAA** -- the tour process was killed for running out of memory at
56 GB. The policy's depth camera reaches 2 m (``max_distance=2.0`` in the rig), so triangles further than a few metres
from any walkable cell can never be hit; keeping them costs memory and buys nothing.

The rule: dilate the occupancy grid's FREE cells by ``--margin`` metres and keep every triangle with at least one
vertex inside that mask. Walls, door jambs and furniture beside the route survive; the far side of the store and its
product shelving do not. The original is kept as ``scan_proxy_full.usd`` (once) and the sidecar records the crop.

Usage::

    python3 scripts/host/crop_scan_proxy.py --scene grscenes:<id> --margin 3.0 [--dry-run]
"""

from __future__ import annotations

import argparse
import json
import sys
from itertools import pairwise
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_REPO_ROOT), str(_REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

DEFAULT_MARGIN_M = 3.0


def triangulate(indices: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Fan-triangulate a mesh's polygons into an (N, 3) index array (a quad is not a triangle)."""
    if np.all(counts == 3):
        return indices.reshape(-1, 3)
    rows = []
    start = 0
    for count in counts:
        for k in range(1, int(count) - 1):
            rows.append((indices[start], indices[start + k], indices[start + k + 1]))
        start += int(count)
    return np.asarray(rows, dtype=np.int64)


def route_mask(points: np.ndarray, triangles: np.ndarray, route_json: Path, radius_m: float) -> np.ndarray:
    """Keep triangles with at least one vertex within ``radius_m`` of the route polyline.

    The route's stops are the tour's goals; the planner's actual path between them is not known here, so the corridor
    is drawn between consecutive stops (the path is inside the same stores) with a radius that covers the sensor's
    range (2 m) plus a margin.
    """
    stops = [(float(r["stop_xy"][0]), float(r["stop_xy"][1])) for r in json.loads(route_json.read_text())]
    tri = points[triangles]
    hit = np.zeros(len(triangles), dtype=bool)
    for a, b in pairwise(stops):
        ax, ay = a
        bx, by = b
        seg = np.array([bx - ax, by - ay])
        length2 = float(seg @ seg)
        for corner in range(3):
            px = tri[:, corner, 0] - ax
            py = tri[:, corner, 1] - ay
            t = np.clip((px * seg[0] + py * seg[1]) / length2, 0.0, 1.0) if length2 > 0 else np.zeros_like(px)
            dx = px - t * seg[0]
            dy = py - t * seg[1]
            hit |= (dx * dx + dy * dy) <= radius_m * radius_m
    return hit


def keep_mask(points: np.ndarray, triangles: np.ndarray, free: np.ndarray, origin: tuple[float, float],
              resolution_m: float, margin_m: float) -> np.ndarray:
    """Boolean per triangle: does any of its vertices fall inside the dilated free mask?"""
    ny, nx = free.shape
    mask = np.zeros((ny + 2 * int(np.ceil(margin_m / resolution_m)) + 2,
                     nx + 2 * int(np.ceil(margin_m / resolution_m)) + 2), dtype=bool)
    pad = int(np.ceil(margin_m / resolution_m))
    mask[pad:pad + ny, pad:pad + nx] = free
    import cv2

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pad + 1, 2 * pad + 1))
    grown = cv2.dilate(mask.astype(np.uint8), kernel).astype(bool)
    tri = points[triangles]
    ix = np.round((tri[:, :, 0] - origin[0]) / resolution_m).astype(np.int64) + pad
    iy = np.round((tri[:, :, 1] - origin[1]) / resolution_m).astype(np.int64) + pad
    inside = (ix >= 0) & (ix < grown.shape[1]) & (iy >= 0) & (iy < grown.shape[0])
    hit = np.zeros(len(triangles), dtype=bool)
    for corner in range(3):  # a triangle is kept when at least one vertex is inside the corridor
        c_in = inside[:, corner]
        ok = np.zeros(len(triangles), dtype=bool)
        ok[c_in] = grown[iy[c_in, corner], ix[c_in, corner]]
        hit |= ok
    return hit


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--scene", required=True)
    p.add_argument("--margin", type=float, default=DEFAULT_MARGIN_M)
    p.add_argument("--route-json", default=None,
                   help="crop to a corridor around this route file instead of the whole walkable area")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)

    from pxr import Usd, UsdGeom

    from common.cerberus_worlds.arena_assets import find_scene
    from common.cerberus_worlds.scene_geometry import (
        SCAN_PROXY_MESH_PRIM,
        SCAN_PROXY_ROOT_PRIM,
        write_triangle_mesh_usd,
    )
    from planning.occupancy import load_npz

    scene = find_scene(args.scene)
    proxy = scene.folder / "scan_proxy.usd"
    grid_path = scene.folder / "occupancy.npz"
    if not proxy.is_file():
        print("[crop] needs scan_proxy.usd beside the scene", file=sys.stderr)
        return 2
    if not args.route_json and not grid_path.is_file():
        print("[crop] the walkable-area mode needs occupancy.npz (or pass --route-json)", file=sys.stderr)
        return 2
    grid = load_npz(grid_path) if grid_path.is_file() else None
    free = np.asarray(grid.grid) == 0 if grid is not None else None

    stage = Usd.Stage.Open(str(proxy))
    mesh = None
    for prim in stage.Traverse():
        if prim.IsA(UsdGeom.Mesh):
            mesh = UsdGeom.Mesh(prim)
            break
    if mesh is None:
        print("[crop] no mesh in the proxy", file=sys.stderr)
        return 2
    points = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=np.int64)
    indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int64)
    triangles = triangulate(indices, counts)
    if args.route_json:
        keep = route_mask(points, triangles, Path(args.route_json), args.margin)
    else:
        keep = keep_mask(points, triangles, free, tuple(grid.origin_xy), float(grid.resolution_m), args.margin)
    print(f"[crop] {len(triangles)} triangles -> {int(keep.sum())} ({keep.mean():.1%}) with margin {args.margin} m",
          flush=True)
    if args.dry_run:
        return 0

    backup = scene.folder / "scan_proxy_full.usd"
    if not backup.exists():
        import shutil

        shutil.copy2(proxy, backup)
    kept = triangles[keep]
    if len(kept) == 0:
        print("[crop] nothing left; refusing to write an empty proxy", file=sys.stderr)
        return 1
    out = Path(str(proxy) + ".tmp.usd")
    write_triangle_mesh_usd(points, kept, out, meters_per_unit=1.0, root_prim=SCAN_PROXY_ROOT_PRIM,
                            mesh_prim=SCAN_PROXY_MESH_PRIM)
    out.replace(proxy)
    sidecar = proxy.with_name("scan_proxy.json")
    meta = json.loads(sidecar.read_text()) if sidecar.is_file() else {}
    meta.update({"cropped": True, "crop_margin_m": args.margin, "crop_source": str(backup),
                 "triangles_in": len(triangles), "triangles_out": len(kept),
                 "crop_rule": "any vertex inside the occupancy free mask dilated by crop_margin_m"})
    sidecar.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    print(f"[crop] wrote {proxy} (backup {backup.name})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
