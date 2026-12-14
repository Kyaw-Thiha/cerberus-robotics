"""Stage ``inspect``: what is in the scene, in metres, without merging anything.

Streams every Mesh prim once and records, in one pass:

* counts: mesh prims, triangles, vertices, **empty meshes** (GRScenes homes have thousands; an empty mesh kills
  ``MultiMeshRayCaster``, so the number belongs in the manifest rather than in a session log);
* bounds of the whole scene in metres, and the scene's own units;
* a histogram of up-facing area by height, which is how the floor level is decided (the dominant up-facing surface);
* prim categories by name keyword plus a geometry fallback (heuristic, labelled as such);
* the largest prims by triangle count, so the "why is this heavy" question has an answer without opening the scene again.

The expensive part of every later stage is reading points, so this stage deliberately reads *only* points, not indices:
triangle counts come from ``faceVertexCounts``, which is cheap.
"""

from __future__ import annotations

from typing import Any

from common.cerberus_worlds.compiler import stream

NAME = "inspect"
KIND = "cpu"
NEEDS: tuple[str, ...] = ("fetch_check",)
#: Below this the "floor" is the scene origin (GRScenes floors sit at z=0); above it, the estimate wins.
FLOOR_SNAP_M = 0.05
#: Bin width of the up-facing height histogram used to find the floor.
FLOOR_BIN_M = 0.02
#: An up-facing surface counts as "big enough to be a floor" at this share of the biggest one (see the comment in run()).
FLOOR_AREA_SHARE = 0.5
#: Backdrop shells are excluded from the bounds, the floor vote and the area accounting (see
#: ``stream.BACKDROP_MIN_EXTENT_M``).
BACKDROP_MIN_EXTENT_M = stream.BACKDROP_MIN_EXTENT_M
TOP_PRIMS = 12
#: Keywords counted over every prim path. The catalogue's commercial classification (retail/restaurant/office) rests on
#: these counts, so they are measured here once, in the same pass, rather than re-walking a scene later.
CLASSIFIER_KEYWORDS: tuple[str, ...] = (
    "shelf", "display", "checkout", "register", "counter", "rack", "freezer", "aisle",
    "table", "chair", "stool", "booth",
    "desk", "monitor", "whiteboard", "locker", "printer",
    "bed", "sofa", "toilet", "sink", "stove", "fridge", "oven", "bathtub",
)


def run(ctx) -> dict[str, Any]:
    import numpy as np
    from pxr import Usd, UsdGeom

    source = ctx.source
    if source.usd_path is None:
        raise RuntimeError("no scene USD to inspect (fetch_check reported the details)")
    guard = ctx.guard
    stage = Usd.Stage.Open(str(source.usd_path))
    if stage is None:
        raise RuntimeError(f"cannot open {source.usd_path}")
    mpu = float(UsdGeom.GetStageMetersPerUnit(stage))
    up_axis = str(UsdGeom.GetStageUpAxis(stage))
    if up_axis != "Z":
        raise RuntimeError(f"scene up axis is {up_axis!r}; every raster in this pipeline assumes Z-up")

    xform = UsdGeom.XformCache(Usd.TimeCode.Default())
    meshes = triangles = vertices = empty = 0
    backdrop_prims = 0
    backdrop_names: list[str] = []
    lo = np.array([np.inf, np.inf, np.inf])
    hi = np.array([-np.inf, -np.inf, -np.inf])
    top: list[tuple[int, str]] = []
    tags: dict[str, int] = {}
    keyword_hits: dict[str, int] = dict.fromkeys(CLASSIFIER_KEYWORDS, 0)
    up_hist: dict[int, float] = {}   # bin index -> up-facing area (m^2)
    down_area = vertical_area = slanted_area = 0.0

    for prim in stream.iter_mesh_prims(stage):
        meshes += 1
        low_path = str(prim.GetPath()).lower()
        for word in CLASSIFIER_KEYWORDS:
            if word in low_path:
                keyword_hits[word] += 1
        guard.checkpoint(where=f"inspect {prim.GetPath()}")
        mesh = UsdGeom.Mesh(prim)
        counts = mesh.GetFaceVertexCountsAttr().Get()
        points = mesh.GetPointsAttr().Get()
        if counts is None or points is None or len(counts) == 0 or len(points) == 0:
            empty += 1
            continue
        tris = sum(max(0, int(c) - 2) for c in counts)
        triangles += tris
        vertices += len(points)
        m = stream.world_matrix(prim, xform)
        pts = np.asarray(points, dtype=np.float64) @ m[:3, :3] + m[3, :3]
        pts *= mpu  # metres
        extent_xy = float(max(np.ptp(pts[:, 0]), np.ptp(pts[:, 1])))
        if stream.is_backdrop(pts.min(axis=0), pts.max(axis=0), BACKDROP_MIN_EXTENT_M):
            backdrop_prims += 1
            if len(backdrop_names) < 5:
                backdrop_names.append(f"{prim.GetPath()} ({extent_xy:.0f} m)")
            continue
        lo = np.minimum(lo, pts.min(axis=0))
        hi = np.maximum(hi, pts.max(axis=0))
        if len(top) < TOP_PRIMS or tris > top[0][0]:
            top.append((tris, str(prim.GetPath())))
            top.sort(reverse=True)
            top = top[:TOP_PRIMS]

        # up-facing AREA by height, for every prim: this is how the floor level is found, so it must not depend on a
        # prim's name (a prim called "Floor" is still the strongest evidence there is).
        geometry = None
        indices = mesh.GetFaceVertexIndicesAttr().Get()
        if indices is not None and len(indices):
            geometry = stream.mesh_world_geometry(prim, xform)
        if geometry is not None:
            world, faces = geometry
            tri = world[faces] * mpu
            normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            length = np.linalg.norm(normal, axis=1)
            area = 0.5 * length
            with np.errstate(invalid="ignore", divide="ignore"):
                nz = normal[:, 2] / np.maximum(length, 1e-12)
            up_sel = nz >= 0.9
            if up_sel.any():
                up_h = tri[up_sel][:, :, 2].mean(axis=1)
                for b, a in zip(np.floor(up_h / FLOOR_BIN_M).astype(int).tolist(), area[up_sel].tolist(),
                                strict=True):
                    up_hist[int(b)] = up_hist.get(int(b), 0.0) + float(a)
            down_area += float(area[nz <= -0.9].sum())
            vertical_area += float(area[np.abs(nz) <= 0.5].sum())
            slanted_area += float(area[(nz > -0.9) & (nz < 0.9) & (np.abs(nz) > 0.5)].sum())
        tag = stream.name_tag(str(prim.GetPath())) or "unclassified"
        tags[tag] = tags.get(tag, 0) + 1

    if triangles == 0:
        raise RuntimeError("no triangles with geometry: the scene would rasterise to an empty grid (empty fetch?)")
    if not np.isfinite(lo).all():
        raise RuntimeError("every mesh prim was classified as a backdrop; BACKDROP_MIN_EXTENT_M is wrong for this scene")

    # Floor level: among the up-facing surfaces that carry at least FLOOR_AREA_SHARE of the largest one, take the
    # LOWEST. "Largest area" alone is wrong the moment a scene has a ceiling: a ceiling covers at least the floor's
    # area (measured on the synthetic room: floor 24.0 m2, ceiling 24.0 m2 + 1.9 m2 of wall tops = 25.9 m2, so the
    # mode picks the ceiling at 2.5 m). The floor is the lowest surface with comparable area, which also keeps working
    # for a house whose largest horizontal surface is a roof slab.
    estimate = None
    if up_hist:
        biggest = max(up_hist.values())
        candidates = [b for b, area in up_hist.items() if area >= FLOOR_AREA_SHARE * biggest]
        estimate = float(min(candidates) * FLOOR_BIN_M + FLOOR_BIN_M / 2.0)
    floor_z = 0.0 if estimate is None or abs(estimate) < FLOOR_SNAP_M else float(estimate)

    bounds = {
        "min": [round(float(v), 3) for v in lo],
        "max": [round(float(v), 3) for v in hi],
        "size_m": [round(float(v), 3) for v in (hi - lo)],
    }
    ctx.log(f"inspect: {meshes:,} mesh prims, {triangles:,} triangles, {empty:,} empty; "
            f"floor_z={floor_z:.3f} (estimate {estimate}); bounds {bounds['size_m']}")
    return {
        "mesh_prims": meshes,
        "triangles": triangles,
        "vertices": vertices,
        "empty_meshes": empty,
        "backdrop_prims": backdrop_prims,
        "backdrop_sample": backdrop_names,
        "backdrop_min_extent_m": BACKDROP_MIN_EXTENT_M,
        "meters_per_unit": mpu,
        "up_axis": up_axis,
        "bounds": bounds,
        "floor_z": floor_z,
        "floor_z_estimate": estimate,
        "floor_snap_m": FLOOR_SNAP_M,
        "prim_tags": dict(sorted(tags.items())),
        "keyword_hits": {k: v for k, v in keyword_hits.items() if v},
        "surface_area_m2": {
            "up": round(sum(up_hist.values()), 2),
            "down": round(down_area, 2),
            "vertical": round(vertical_area, 2),
            "slanted": round(slanted_area, 2),
        },
        "largest_prims": [{"path": p, "triangles": n} for n, p in top],
    }
