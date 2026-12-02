"""Stage ``band_geometry``: keep the geometry a robot can touch, prim by prim, and write it as ONE mesh.

Why this stage exists (the measurement that started this track): the retail floor has 51.7 M triangles and a 155 M-face
depth proxy. The whole render geometry was used as the ray-caster target and the physics collider, and Isaac Lab's ray
caster was OOM-killed on a 56 GB host. The render layer must stay the full scene; *everything else* only needs what
sits in the vertical band the robot and its sensors occupy.

What it does, in one streaming pass:

1. for every Mesh prim, a cheap world box (local extent or point min/max under the prim's transform) -- no points are
   read for a prim whose box misses the band, which is what makes "high-up items" and "stuff under the floor" free;
2. for a prim that is in the band, its triangles are transformed once and filtered by z-range;
3. the prim is tagged (``wall``/``floor``/``furniture``/``storage``/``clutter``/``high_up``/``stairs``/``door``/
   ``window``/``ceiling``) from its name first and its shape second -- **heuristic, and labelled so**;
4. the kept triangles are accumulated and written as ``band_mesh.usd`` (metres, Z-up), decimated by smallest-triangle
   first if the face count is over the profile's ``max_band_faces``.

Why dropping the smallest triangles is the right loss: every consumer of the band mesh rasterises at 5 cm
(``occupancy``) or casts 1500 rays (``proxies``), so a triangle smaller than a cell cannot change a cell's state, while
a wall quad can.

The stage deliberately does NOT reason about ceilings or minimal-height furniture: the band is the only rule, and
``validate`` measures what the band lost against a full-scene raster on the same cells.
"""

from __future__ import annotations

from typing import Any

NAME = "band_geometry"
KIND = "cpu"
NEEDS: tuple[str, ...] = ("inspect",)
BAND_ROOT_PRIM = "/Band"
BAND_MESH_PRIM = "/Band/Proxy"
#: Chunks of triangles are dropped from memory as they are transformed; this is the accumulator granularity.
CHUNK_FACES = 1_000_000


def run(ctx) -> dict[str, Any]:
    import numpy as np
    from pxr import Usd, UsdGeom

    from common.cerberus_worlds.compiler import stream
    from common.cerberus_worlds.scene_geometry import write_triangle_mesh_usd

    source = ctx.source
    if source.usd_path is None:
        raise RuntimeError("no scene USD (fetch_check reported the details)")
    guard = ctx.guard
    stage = Usd.Stage.Open(str(source.usd_path))
    if stage is None:
        raise RuntimeError(f"cannot open {source.usd_path}")
    mpu = float(UsdGeom.GetStageMetersPerUnit(stage))
    band = ctx.profile.height_band
    floor_z = ctx.floor_z
    low = floor_z + band["body_low_m"] - band["band_margin_m"]
    high = floor_z + band["body_high_m"] + band["band_margin_m"]
    max_faces = ctx.faces_budget("band")

    xform = UsdGeom.XformCache(Usd.TimeCode.Default())
    stats = stream.StreamStats()
    kept_points: list[np.ndarray] = []
    kept_tris: list[np.ndarray] = []
    kept_faces = 0
    offset = 0
    per_tag: dict[str, dict[str, float]] = {}
    skipped_high = 0
    skipped_low = 0
    backdrops = 0

    def flush() -> None:
        """Keep the accumulator bounded: decimate everything kept so far down to the budget."""
        nonlocal kept_points, kept_tris, kept_faces, offset
        if kept_faces <= max_faces:
            return
        pts = np.concatenate(kept_points, axis=0)
        tris = np.concatenate(kept_tris, axis=0)
        dec = stream.decimate_by_area(pts, tris, max_faces)
        kept_points = [dec.points]
        kept_tris = [dec.tris]
        offset = len(dec.points)
        kept_faces = dec.faces_out
        ctx.log(f"band_geometry: decimated to {kept_faces:,} faces "
                f"(min kept area {dec.min_area_kept_m2:.2e} m2)")

    for prim in stream.iter_mesh_prims(stage):
        path = str(prim.GetPath())
        stats.prims_seen += 1
        guard.checkpoint(where=f"band {path}")
        mesh = UsdGeom.Mesh(prim)
        if mesh is None:
            continue
        stats.meshes_seen += 1
        box = stream.local_bounds_world_box(prim, xform)
        if box is None:
            stats.meshes_empty += 1
            continue
        bmin, bmax = box[0] * mpu, box[1] * mpu
        if stream.is_backdrop(bmin, bmax):
            backdrops += 1
            stats.add_tag("backdrop")
            continue  # the 516 m dataset shell is not scene structure (see stream.BACKDROP_MIN_EXTENT_M)
        if bmin[2] > high:
            skipped_high += 1
            stats.add_tag("high_up")
            continue
        if bmax[2] < low:
            skipped_low += 1
            stats.add_tag("below_floor")
            continue
        geom = stream.mesh_world_geometry(prim, xform)
        if geom is None:
            stats.meshes_empty += 1
            continue
        points, tris = geom
        points = points * mpu
        tri_z = points[tris][:, :, 2]
        zmin, zmax = tri_z.min(axis=1), tri_z.max(axis=1)
        keep = (zmax >= low) & (zmin <= high)
        n_keep = int(keep.sum())
        if n_keep == 0:
            stats.add_tag("high_up")
            continue
        points, tris = stream.compact(points, tris[keep])
        tag = stream.name_tag(path)
        if tag is None:
            tag = stream.geometry_tag(points, tris, floor_z=floor_z, band=(band["body_low_m"], band["body_high_m"]))
        rec = per_tag.setdefault(tag, {"prims": 0, "faces_kept": 0, "faces_in_prim": 0})
        rec["prims"] += 1
        rec["faces_kept"] += n_keep
        rec["faces_in_prim"] += len(tris)
        stats.add_tag(tag, n_keep)
        stats.meshes_in_band += 1
        kept_points.append(points)
        kept_tris.append(tris + offset)
        offset += len(points)
        kept_faces += n_keep
        stats.faces_in_band += n_keep
        if kept_faces > 2 * max_faces:
            flush()

    if not kept_tris:
        raise RuntimeError(f"no geometry inside the band {low:.2f}..{high:.2f} m: the scene is empty or mis-scaled")
    flush()

    pts = np.concatenate(kept_points, axis=0)
    tris = np.concatenate(kept_tris, axis=0)
    total_kept = int(stats.faces_in_band)  # what the band actually holds, before any decimation
    dec = stream.decimate_by_area(pts, tris, max_faces)
    dec.faces_in = total_kept  # report the band's real size, not the size of the last decimation round
    dec.threshold_applied = dec.threshold_applied or total_kept > max_faces
    out = ctx.path("band_mesh.usd")
    write_triangle_mesh_usd(dec.points, dec.tris, out, meters_per_unit=1.0,
                            root_prim=BAND_ROOT_PRIM, mesh_prim=BAND_MESH_PRIM)
    ctx.log(f"band_geometry: {dec.faces_out:,} faces ({dec.faces_in:,} in band) -> {out.name}; "
            f"skipped {skipped_high:,} high-up / {skipped_low:,} below-floor prims")
    bb = {"min": [round(float(v), 3) for v in dec.points.min(axis=0)],
          "max": [round(float(v), 3) for v in dec.points.max(axis=0)]}
    return {
        "band_m": [round(low, 3), round(high, 3)],
        "floor_z": floor_z,
        "faces_in_band": total_kept,
        "faces_out": dec.faces_out,
        "max_band_faces": max_faces,
        "decimation": dec.to_dict(),
        "skipped_high_up_prims": skipped_high,
        "skipped_backdrop_prims": backdrops,
        "skipped_below_floor_prims": skipped_low,
        "band_mesh": out.name,
        "band_bounds": bb,
        "tags": {k: {kk: int(vv) for kk, vv in v.items()} for k, v in sorted(per_tag.items())},
        "stream": stats.to_dict(),
    }
