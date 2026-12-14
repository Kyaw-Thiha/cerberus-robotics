"""Stage ``occupancy``: the planner's ground-truth grid, rasterised from the band mesh.

The grid itself is ``planning.occupancy``'s (same cell rules, same file format ``planning.occupancy.load_npz`` and
``GroundTruthMapSource`` already read), fed through ``GridAccumulator`` so the band mesh is never re-gathered into one
giant array. What this stage adds on top:

* ``occupancy.npz`` -- the grid, exactly the houses' format (0.05 m, FREE/BLOCKED/UNKNOWN, inflated mask);
* ``occupancy.meta.yaml`` -- every number a reader needs to interpret it: the profile's occupancy config, the shared
  frame (origin, shape, resolution, floor_z), the metrics (free fraction, aisle p50/p90, connected areas, largest area,
  open span, sight-line), spawn candidates and the footprint-feasible area;
* the *evidence* that the grid came from the band, not from the whole scene: that comparison is ``validate``'s job, and
  it re-rasterises the full scene on this same frame so the two are comparable cell for cell.

The grid is a GROUND-TRUTH-derived map (rasterised from the scene's own meshes), never a SLAM map: the label goes in the
metadata file so no later report can quietly call it what it is not.
"""

from __future__ import annotations

from typing import Any

NAME = "occupancy"
KIND = "cpu"
NEEDS: tuple[str, ...] = ("band_geometry",)
#: Cells big enough to stand in: below this the scene is not drivable and the report says so.
MIN_FREE_FRACTION = 0.05


def build_from_band(ctx, *, scene_usd, floor_z: float, origin_xy=None, shape=None,
                    band_filter: tuple[float, float] | None = None) -> tuple[Any, dict[str, Any]]:
    """Rasterise a mesh file into a grid; shared with ``validate`` so the band and full grids use one code path.

    ``band_filter=(low, high)`` applies the band rule to the scene IN MEMORY, before rasterising: that reproduces what
    ``band_geometry`` keeps without going through the USD file, which is exactly what ``validate`` needs to separate "did
    the write path lose anything" from "does the band rule differ from the whole scene".
    """
    from pxr import Usd, UsdGeom

    from common.cerberus_worlds.compiler import stream
    from planning.occupancy import GridAccumulator

    guard = ctx.guard
    stage = Usd.Stage.Open(str(scene_usd))
    if stage is None:
        raise RuntimeError(f"cannot open {scene_usd}")
    mpu = float(UsdGeom.GetStageMetersPerUnit(stage))
    config = ctx.profile.occupancy_config()
    acc = GridAccumulator(config=config, floor_z=floor_z, origin_xy=origin_xy, shape=shape)
    xform = UsdGeom.XformCache(Usd.TimeCode.Default())
    prims = 0
    backdrops = 0
    for prim in stream.iter_mesh_prims(stage):
        prims += 1
        guard.checkpoint(where=f"grid {scene_usd.name}:{prim.GetPath()}")
        geom = stream.mesh_world_geometry(prim, xform)
        if geom is None:
            continue
        points, tris = geom
        if abs(mpu - 1.0) > 1e-9:
            points = points * mpu
        if stream.is_backdrop(points.min(axis=0), points.max(axis=0)):
            backdrops += 1
            continue  # the ~516 m dataset shell is not scene structure (see stream.BACKDROP_MIN_EXTENT_M)
        if band_filter is not None:
            low, high = band_filter
            tri_z = points[tris][:, :, 2]
            keep = (tri_z.max(axis=1) >= low) & (tri_z.min(axis=1) <= high)
            if not keep.any():
                continue
            points, tris = stream.compact(points, tris[keep])
        acc.add(points, tris, where=str(prim.GetPath()))
    grid = acc.finish(scene_id=ctx.scene.scene_id, collect_diagnostics=False)
    stats = {"prims": prims, "backdrop_prims": backdrops, "triangles_fed": acc.triangles, "chunks": acc.chunks,
             "frame": {"origin_xy": [round(float(v), 4) for v in grid.origin_xy],
                       "shape": [int(v) for v in grid.shape], "resolution_m": grid.resolution_m,
                       "floor_z": round(float(grid.floor_z), 4)}}
    return grid, stats


def run(ctx) -> dict[str, Any]:
    import yaml

    from planning.metrics import footprint_feasible, grid_metrics, pick_spawns
    from planning.occupancy import save_npz

    band_mesh = ctx.path("band_mesh.usd")
    if not band_mesh.is_file():
        raise RuntimeError("band_mesh.usd is missing: band_geometry did not produce the band")
    floor_z = ctx.floor_z
    grid, stats = build_from_band(ctx, scene_usd=band_mesh, floor_z=floor_z)
    if grid.grid.size == 0:
        raise RuntimeError("empty grid")

    npz = save_npz(grid, ctx.path("occupancy.npz"))
    res = grid.resolution_m
    length, width, radius = ctx.profile.footprint()
    metrics = grid_metrics(grid, res)
    metrics["footprint_feasible"] = footprint_feasible(grid, res, radius)
    spawns = pick_spawns(grid, res, count=3)

    meta = {
        "schema_version": 1,
        "label": "ground-truth-derived occupancy grid (rasterised from the compiled band mesh), NOT a SLAM map",
        "scene_id": ctx.scene.label,
        "profile": ctx.profile.name,
        "source_mesh": "band_mesh.usd",
        "from_band_accounting": stats,
        "occupancy_config": grid.config.to_dict(),
        "frame": stats["frame"],
        "metrics": metrics,
        "spawn_candidates": spawns,
        "footprint": {"length_m": length, "width_m": width, "radius_m": round(radius, 3),
                      "source": str(ctx.profile.footprint_source)},
        "min_free_fraction": MIN_FREE_FRACTION,
        "passes": bool(metrics["free_fraction"] >= MIN_FREE_FRACTION),
    }
    ctx.path("occupancy.meta.yaml").write_text(yaml.safe_dump(meta, sort_keys=False), encoding="utf-8")
    ctx.log(f"occupancy: {grid.shape[0]}x{grid.shape[1]} cells at {res} m, free {metrics['free_fraction']:.4f}, "
            f"largest area {metrics['largest_area_m2']:.1f} m2, aisles p50/p90 "
            f"{metrics['aisle_p50_m']:.2f}/{metrics['aisle_p90_m']:.2f} m")
    return {
        "npz": npz.name,
        "shape": [int(v) for v in grid.shape],
        "resolution_m": res,
        "floor_z": round(float(grid.floor_z), 4),
        "metrics": metrics,
        "spawn_candidates": spawns,
        "triangles_fed": stats["triangles_fed"],
        "passes": meta["passes"],
        "check_summary": {"free_fraction": round(float(grid.free_fraction()), 4)},
    }
