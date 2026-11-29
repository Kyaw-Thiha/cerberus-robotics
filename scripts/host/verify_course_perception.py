#!/usr/bin/env python3
"""Prove the obstacle course is VISIBLE to the policy: cast its own rays at the course's sense proxies.

The height scan reads ``height_floor.usd`` and the JEPLO depth camera reads ``scan_proxy.usd``. An obstacle that is not
in those two files is invisible no matter how solid it looks, which is the failure mode the handoff calls out. This
script casts the policy's own geometry at both proxies, for the course scene and for its base scene, and reports:

* the 25 x 60 depth image (the authors' spherical-slice pattern, same maths as ``plugins/jeplo/pattern.py``): how many
  of the 1500 rays changed, and by how much;
* the downward height-scan rays over each element: the height returned above a box top versus beside it.

Runs with ``pxr`` only (no Kit, no GPU). Rays are intersected against the proxy mesh triangles near the robot, so it
stays a few seconds even on a 60 M-face proxy.

Usage::

    python3 scripts/host/verify_course_perception.py --course grscenes:retail_course \
        --base grscenes:MWF4WLIKTIFZIAABAAAAACY8_usd --pose 4.8,2.25,0.35,0.0 --out verify.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

VERTICAL_FOV_DEG = (-4.5, 45.5)
VERTICAL_RAYS = 25
HORIZONTAL_FOV_DEG = (-60.0, 60.0)
HORIZONTAL_RAYS = 60
SENSOR_HEIGHT_M = 0.30          # JEPLO's depth sensor sits just above the base
MAX_RANGE_M = 4.0               # the depth image is normalised against this in the training stack
LOCAL_RADIUS_M = 3.5           # triangles touching this box around the robot are the ones a ray can reach


def pattern_directions() -> np.ndarray:
    """The authors' 25 x 60 ray directions in the sensor frame, flattened row-major (vertical, horizontal)."""
    v = np.deg2rad(np.linspace(VERTICAL_FOV_DEG[0], VERTICAL_FOV_DEG[1], VERTICAL_RAYS))
    h = np.deg2rad(np.linspace(HORIZONTAL_FOV_DEG[0], HORIZONTAL_FOV_DEG[1], HORIZONTAL_RAYS))
    vert, horiz = np.meshgrid(v, h, indexing="ij")
    return np.stack([np.cos(vert) * np.cos(horiz), np.cos(vert) * np.sin(horiz), np.sin(vert)], axis=-1).reshape(-1, 3)


def yaw_matrix(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def load_mesh(usd_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """World-space (points, triangles) of the single mesh in a proxy USD."""
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(usd_path))
    if stage is None:
        raise RuntimeError(f"cannot open {usd_path}")
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        points = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
        counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=np.int64)
        indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int64)
        if len(points) == 0 or len(indices) == 0:
            continue
        offsets = np.concatenate(([0], np.cumsum(counts)[:-1]))
        triangles = indices[offsets[:, None] + np.arange(3)] if np.all(counts == 3) else None
        if triangles is None:  # fan-triangulate anything else
            rows = []
            for start, count in zip(offsets, counts, strict=True):
                for k in range(1, count - 1):
                    rows.append([indices[start], indices[start + k], indices[start + k + 1]])
            triangles = np.asarray(rows, dtype=np.int64)
        xform = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0.0)
        m = np.array(xform).T  # row-major 4x4 -> column transforms
        pts = points @ m[:3, :3].T + m[:3, 3]
        return pts, triangles.astype(np.int64)
    raise RuntimeError(f"no mesh with geometry in {usd_path}")


class TriangleIndex:
    """A 2D cell index over a triangle mesh: a ray only tests the triangles near its own projection.

    Brute force is O(rays x triangles) -- 1500 rays against 20 M triangles is 3e10 intersections, which never
    finishes. Cells of ``cell_m`` metres map to the triangles overlapping them; a triangle spanning more than
    ``MAX_CELLS_PER_TRIANGLE`` cells (a floor slab, a wall) goes into a *global* list that every ray tests, because
    there are only a few of them. A ray walks its own XY projection and tests the union of what it touches.
    """

    MAX_CELLS_PER_TRIANGLE = 16

    def __init__(self, points: np.ndarray, triangles: np.ndarray, *, cell_m: float = 0.4) -> None:
        self.points = points
        self.triangles = triangles
        self.cell_m = float(cell_m)
        tri = points[triangles]
        x0 = np.floor(tri[:, :, 0].min(axis=1) / cell_m).astype(np.int64)
        x1 = np.floor(tri[:, :, 0].max(axis=1) / cell_m).astype(np.int64)
        y0 = np.floor(tri[:, :, 1].min(axis=1) / cell_m).astype(np.int64)
        y1 = np.floor(tri[:, :, 1].max(axis=1) / cell_m).astype(np.int64)
        span = (x1 - x0 + 1) * (y1 - y0 + 1)
        local = span <= self.MAX_CELLS_PER_TRIANGLE
        self.global_ids = np.flatnonzero(~local)
        ids = np.flatnonzero(local)
        if len(ids) == 0:
            self.keys = np.zeros(0, dtype=np.int64)
            self.values = np.zeros(0, dtype=np.int64)
            return
        counts = span[ids]
        tri_ids = np.repeat(ids, counts)
        offsets = np.repeat(np.cumsum(counts) - counts, counts)
        k = np.arange(len(tri_ids)) - offsets
        nx = np.repeat(x1[ids] - x0[ids] + 1, counts)
        ix = np.repeat(x0[ids], counts) + (k % nx)
        iy = np.repeat(y0[ids], counts) + (k // nx)
        key = ix * 100_000 + iy
        order = np.argsort(key, kind="stable")
        self.keys = key[order]
        self.values = tri_ids[order]

    def candidates(self, origin: np.ndarray, direction: np.ndarray, *, steps: int = 40) -> np.ndarray:
        """Triangle indices a ray might hit: the cells along its 2D projection plus the global list."""
        reach = MAX_RANGE_M
        n = max(2, steps)
        t = np.linspace(0.0, reach, n)
        xs = np.floor((origin[0] + direction[0] * t) / self.cell_m).astype(np.int64)
        ys = np.floor((origin[1] + direction[1] * t) / self.cell_m).astype(np.int64)
        keys = np.unique(xs * 100_000 + ys)
        picked = []
        if len(self.keys):
            lo = np.searchsorted(self.keys, keys, side="left")
            hi = np.searchsorted(self.keys, keys, side="right")
            for a, b in zip(lo, hi, strict=True):
                if b > a:
                    picked.append(self.values[a:b])
        if picked:
            return np.unique(np.concatenate([np.concatenate(picked), self.global_ids]))
        return self.global_ids


def cast_indexed(index: TriangleIndex, origins: np.ndarray, directions: np.ndarray,
                 max_range: float = MAX_RANGE_M) -> np.ndarray:
    """Nearest hit per ray using the cell index (same Moller-Trumbore maths as the brute-force path)."""
    out = np.full(len(origins), np.inf)
    for i in range(len(origins)):
        ids = index.candidates(origins[i], directions[i])
        if len(ids) == 0:
            continue
        tri = index.points[index.triangles[ids]]
        v0, edge1, edge2 = tri[:, 0], tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
        d = directions[i]
        pvec = np.cross(np.broadcast_to(d, edge2.shape), edge2)
        det = np.einsum("tk,tk->t", pvec, edge1)
        with np.errstate(divide="ignore", invalid="ignore"):
            inv = 1.0 / det
        tvec = origins[i] - v0
        u = np.einsum("tk,tk->t", tvec, pvec) * inv
        qvec = np.cross(tvec, edge1)
        v = np.einsum("k,tk->t", d, qvec) * inv
        hit_t = np.einsum("tk,tk->t", edge2, qvec) * inv
        hit = ((np.abs(det) > 1e-12) & (u >= 0.0) & (u <= 1.0) & (v >= 0.0) & (u + v <= 1.0)
               & (hit_t > 1e-6) & (hit_t <= max_range))
        if hit.any():
            out[i] = hit_t[hit].min()
    return out


def local_triangles(points: np.ndarray, triangles: np.ndarray, centre: np.ndarray,
                    radius: float = LOCAL_RADIUS_M) -> tuple[np.ndarray, np.ndarray]:
    """Triangles whose XY bounding box overlaps a square of ``radius`` around ``centre``.

    Gathered per corner in float32: materialising ``points[triangles]`` (an (N, 3, 3) float64 array) is 1.4 GB for a
    20 M-triangle proxy and was what made this check crawl.
    """
    p32 = points.astype(np.float32, copy=False)
    a = p32[triangles[:, 0]]
    b = p32[triangles[:, 1]]
    c = p32[triangles[:, 2]]
    xmin = np.minimum(np.minimum(a[:, 0], b[:, 0]), c[:, 0])
    xmax = np.maximum(np.maximum(a[:, 0], b[:, 0]), c[:, 0])
    ymin = np.minimum(np.minimum(a[:, 1], b[:, 1]), c[:, 1])
    ymax = np.maximum(np.maximum(a[:, 1], b[:, 1]), c[:, 1])
    keep = ((xmax >= centre[0] - radius) & (xmin <= centre[0] + radius)
            & (ymax >= centre[1] - radius) & (ymin <= centre[1] + radius))
    return points, triangles[keep]


def depth_image(proxy: Path, pose: tuple[float, float, float, float], *, yaw_offset: float = math.pi) -> np.ndarray:
    """The 60x25 depth image a JEPLO-style sensor at ``pose`` would see against ``proxy`` (metres, inf = no hit)."""
    x, y, z, yaw = pose
    points, triangles = load_mesh(proxy)
    points, triangles = local_triangles(points, triangles, np.array([x, y, z]))
    dirs = pattern_directions() @ yaw_matrix(yaw + yaw_offset).T
    origin = np.array([x, y, z + SENSOR_HEIGHT_M])
    origins = np.broadcast_to(origin, dirs.shape)
    return cast_indexed(TriangleIndex(points, triangles), origins, dirs)


def height_scan(proxy: Path, x: float, y: float, *, z_top: float = 2.0) -> float:
    """Height above the floor a downward ray from ``z_top`` hits (inf when nothing is hit)."""
    points, triangles = load_mesh(proxy)
    points, triangles = local_triangles(points, triangles, np.array([x, y, 0.0]), radius=3.5)
    index = TriangleIndex(points, triangles)
    hit = cast_indexed(index, np.array([[x, y, z_top]]), np.array([[0.0, 0.0, -1.0]]), max_range=z_top + 1.0)[0]
    return float(z_top - hit) if math.isfinite(hit) else math.inf


def summarise(course: np.ndarray, base: np.ndarray, *, threshold_m: float = 0.05) -> dict:
    """How the course image differs from the base image (both flat 1500-ray arrays)."""
    both = np.isfinite(course) & np.isfinite(base)
    changed = both & (np.abs(course - base) > threshold_m)
    new_hits = np.isfinite(course) & ~np.isfinite(base)
    return {
        "rays": int(course.size),
        "changed_rays": int(changed.sum()),
        "rays_that_gain_a_hit": int(new_hits.sum()),
        "mean_abs_change_m": round(float(np.abs(course[both] - base[both]).mean()), 4) if both.any() else 0.0,
        "min_course_range_m": round(float(course.min()), 3) if np.isfinite(course).any() else None,
        "threshold_m": threshold_m,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--course", required=True, help="grscenes:<course scene>")
    p.add_argument("--base", required=True, help="grscenes:<base scene> the course was built on")
    p.add_argument("--pose", required=True, help="x,y,z,yaw of the robot on the course")
    p.add_argument("--elements", default="", help="x,y;x,y;... points to probe with the height scan (default: course route)")
    p.add_argument("--out", required=True, help="JSON report path")
    args = p.parse_args(argv)

    from common.cerberus_worlds.arena_assets import find_scene

    course_scene = find_scene(args.course)
    base_scene = find_scene(args.base)
    pose = tuple(float(v) for v in args.pose.split(","))
    if len(pose) != 4:
        print("verify_course_perception: --pose must be x,y,z,yaw", file=sys.stderr)
        return 2

    course_img = depth_image(course_scene.folder / "scan_proxy.usd", pose)
    base_img = depth_image(base_scene.folder / "scan_proxy.usd", pose)
    report: dict = {
        "course_scene": course_scene.scene_id,
        "base_scene": base_scene.scene_id,
        "pose": list(pose),
        "depth_image": {
            "shape": [VERTICAL_RAYS, HORIZONTAL_RAYS],
            "pattern": "JEPLO spherical slice -4.5..45.5 deg x -60..60 deg",
            **summarise(course_img, base_img),
        },
        "height_scan": [],
    }

    if args.elements:
        probes = [tuple(float(v) for v in pair.split(",")) for pair in args.elements.split(";") if pair]
    else:
        course_json = course_scene.folder / "course.json"
        probes = []
        if course_json.is_file():
            data = json.loads(course_json.read_text())
            for element in data["course"]["elements"]:
                box = element["boxes"][0]
                probes.append((float(box["center_xy"][0]), float(box["center_xy"][1])))
    for x, y in probes:
        report["height_scan"].append({
            "xy": [x, y],
            "course_height_m": round(height_scan(course_scene.folder / "height_floor.usd", x, y), 3),
            "base_height_m": round(height_scan(base_scene.folder / "height_floor.usd", x, y), 3),
        })

    Path(args.out).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    d = report["depth_image"]
    print(f"[verify] depth image {d['shape'][0]}x{d['shape'][1]}: {d['changed_rays']}/{d['rays']} rays changed, "
          f"{d['rays_that_gain_a_hit']} gained a hit, mean |change| {d['mean_abs_change_m']} m", flush=True)
    for row in report["height_scan"]:
        print(f"[verify] height at {row['xy']}: course {row['course_height_m']} m vs base {row['base_height_m']} m",
              flush=True)
    ok = d["changed_rays"] > 0 and any(
        (not math.isfinite(r["base_height_m"])) or r["course_height_m"] > r["base_height_m"] + 0.02
        for r in report["height_scan"])
    print(f"[verify] {'PASS: the course is in the policy senses' if ok else 'FAIL: the course is invisible'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
