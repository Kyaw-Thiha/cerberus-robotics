"""Stage ``proxies``: the three slim stand-ins for the render geometry — depth, floor and collision.

Physics colliders and ray-caster targets are never the raw render meshes (that is the session-16 failure: 51.7 M
triangles, a 155 M-face depth proxy, an OOM kill at 56 GB and a merged 50 M-triangle mesh that failed PhysX's tree
build). One streaming pass over the scene produces all three, so the expensive point reads happen once:

``lidar_proxy.usd``
    One triangle mesh. Everything from the floor up to ``depth_camera.range_m`` (the 60x25 pattern's 2 m reach) with
    ceilings/upper floors dropped by the same rule ``scene_geometry.filter_scan_triangles`` uses, decimated by smallest
    triangle until it fits ``max_depth_proxy_faces``. This is what the policy's depth camera ray-casts against.
``floor_proxy.usd``
    One triangle mesh of horizontal triangles within ``scan_high_m`` of the floor -- the height scan's target. The band
    matters: a 0.25 m ceiling over the proxy read 0.0 on a 0.30 m box in session 16, i.e. the policy was blind to the
    tallest obstacle; 0.45 m clears it (profile).
``collision_proxy.usd``
    One invisible static ``Cube`` per prim with band geometry (world-axis-aligned, minimum thickness, PhysX contact
    offset), ranked by footprint area and cut at ``max_collision_faces``. Boxes because the repo already learned this
    the hard way: the session-9 triangle fence ejected the robot at 315 m/s; the cuboids never did
    (``scripts/host/build_wall_cuboids.py``).

Every proxy's measured face count is checked against its budget in ``validate``; this stage reports whether it had to
decimate and by how much, so "slim" is never an assumption.
"""

from __future__ import annotations

from typing import Any

NAME = "proxies"
KIND = "cpu"
NEEDS: tuple[str, ...] = ("inspect", "band_geometry")
DEPTH_ROOT_PRIM = "/LidarProxy"
DEPTH_MESH_PRIM = "/LidarProxy/Proxy"
FLOOR_ROOT_PRIM = "/HeightFloor"
FLOOR_MESH_PRIM = "/HeightFloor/Proxy"
COLLISION_ROOT = "/CollisionProxy"


def _write_boxes(path, boxes: list[tuple[float, float, float, float, float, float]], *, contact_offset: float,
                 rest_offset: float) -> int:
    """One invisible static Cube per ``(x0, y0, z0, x1, y1, z1)`` box, with CollisionAPI and no rigid body."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.partial{path.suffix}")
    stage = Usd.Stage.CreateNew(str(tmp))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(root.GetPrim())
    UsdGeom.Xform.Define(stage, COLLISION_ROOT)
    for index, (x0, y0, z0, x1, y1, z1) in enumerate(boxes):
        prim = UsdGeom.Cube.Define(stage, f"{COLLISION_ROOT}/box_{index:05d}").GetPrim()
        UsdGeom.Cube(prim).CreateSizeAttr(1.0)
        xf = UsdGeom.Xformable(prim)
        xf.AddTranslateOp().Set(Gf.Vec3d((x0 + x1) / 2.0, (y0 + y1) / 2.0, (z0 + z1) / 2.0))
        xf.AddScaleOp().Set(Gf.Vec3f(float(x1 - x0), float(y1 - y0), float(z1 - z0)))
        UsdGeom.Imageable(prim).CreateVisibilityAttr().Set(UsdGeom.Tokens.invisible)
        UsdPhysics.CollisionAPI.Apply(prim)
        prim.CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float).Set(float(contact_offset))
        prim.CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(float(rest_offset))
    stage.GetRootLayer().Save()
    del stage
    tmp.replace(path)
    return len(boxes)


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
    prox = ctx.profile.section("proxies")
    floor_z = ctx.floor_z
    reach = floor_z + float(ctx.profile.depth_camera.get("range_m", 2.0))
    scan_high = floor_z + band["scan_high_m"]
    band_high = floor_z + band["body_high_m"]
    ceiling_area = float(prox["ceiling_min_area_m2"])
    ceiling_height = floor_z + float(prox["ceiling_min_height_m"])
    min_thickness = float(prox["collision_min_thickness_m"])
    min_footprint = float(prox["collision_min_footprint_m2"])
    max_depth = ctx.faces_budget("depth_proxy")
    max_floor = ctx.faces_budget("floor_proxy")
    max_collision = ctx.faces_budget("collision")

    xform = UsdGeom.XformCache(Usd.TimeCode.Default())
    depth_pts: list[np.ndarray] = []
    depth_tris: list[np.ndarray] = []
    depth_offset = 0
    depth_faces = 0
    floor_pts: list[np.ndarray] = []
    floor_tris: list[np.ndarray] = []
    floor_offset = 0
    floor_faces = 0
    boxes: list[tuple[float, float, float, float, float, float]] = []
    ceilings_dropped = 0
    prims_seen = 0
    backdrops = 0

    for prim in stream.iter_mesh_prims(stage):
        prims_seen += 1
        guard.checkpoint(where=f"proxies {prim.GetPath()}")
        geom = stream.mesh_world_geometry(prim, xform)
        if geom is None:
            continue
        points, tris = geom
        points = points * mpu
        if stream.is_backdrop(points.min(axis=0), points.max(axis=0)):
            backdrops += 1
            continue  # see stream.BACKDROP_MIN_EXTENT_M: the dataset's shell is not an obstacle
        tri = points[tris]
        zmin = tri[:, :, 2].min(axis=1)
        zmax = tri[:, :, 2].max(axis=1)
        normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        length = np.linalg.norm(normal, axis=1)
        area = 0.5 * length
        with np.errstate(invalid="ignore", divide="ignore"):
            nz = normal[:, 2] / np.maximum(length, 1e-12)
        horizontal = np.abs(nz) >= 0.9

        # ---- depth proxy: floor..reach, ceilings dropped -------------------------------------------------
        # A ray leaves a sensor mounted on the base and travels `reach` metres (the pattern's 2.0 m), so geometry
        # entirely above floor + reach can never be hit: dropping it is free, and it is what keeps a store's shelf
        # rows out of the proxy.
        in_reach = (zmax >= floor_z - 0.05) & (zmin <= floor_z + float(ctx.profile.depth_camera.get("range_m", 2.0)))
        is_ceiling = horizontal & (area >= ceiling_area) & (zmin > ceiling_height) & (zmin <= reach)
        keep = in_reach & ~is_ceiling
        ceilings_dropped += int((is_ceiling & in_reach).sum())
        n = int(keep.sum())
        if n:
            fp, ft = stream.compact(points, tris[keep])
            depth_pts.append(fp)
            depth_tris.append(ft + depth_offset)
            depth_offset += len(fp)
            depth_faces += n
            if depth_faces > 2 * max_depth:
                dec = stream.decimate_by_area(np.concatenate(depth_pts), np.concatenate(depth_tris), max_depth)
                depth_pts, depth_tris = [dec.points], [dec.tris]
                depth_offset = len(dec.points)
                depth_faces = dec.faces_out

        # ---- floor proxy: horizontal triangles near the floor ---------------------------------------------
        near_floor = (zmin >= floor_z - 0.05) & (zmax <= scan_high)
        keep = horizontal & near_floor
        n = int(keep.sum())
        if n:
            fp, ft = stream.compact(points, tris[keep])
            floor_pts.append(fp)
            floor_tris.append(ft + floor_offset)
            floor_offset += len(fp)
            floor_faces += n
            if floor_faces > 2 * max_floor:
                dec = stream.decimate_by_area(np.concatenate(floor_pts), np.concatenate(floor_tris), max_floor)
                floor_pts, floor_tris = [dec.points], [dec.tris]
                floor_offset = len(dec.points)
                floor_faces = dec.faces_out

        # ---- collision proxy: one box per prim whose band geometry blocks ---------------------------------
        in_band = zmax >= floor_z
        if in_band.any():
            band_pts = tri[in_band]
            x0, y0 = band_pts[:, :, 0].min(), band_pts[:, :, 1].min()
            x1, y1 = band_pts[:, :, 0].max(), band_pts[:, :, 1].max()
            if (x1 - x0) * (y1 - y0) >= min_footprint:
                z0 = max(floor_z, float(band_pts[:, :, 2].min()))
                z1 = min(band_high, float(band_pts[:, :, 2].max()))
                if z1 > z0 + 0.02:
                    # minimum thickness so a fast body cannot tunnel between contact offsets (the s10 lesson)
                    if x1 - x0 < min_thickness:
                        c = 0.5 * (x0 + x1)
                        x0, x1 = c - min_thickness / 2.0, c + min_thickness / 2.0
                    if y1 - y0 < min_thickness:
                        c = 0.5 * (y0 + y1)
                        y0, y1 = c - min_thickness / 2.0, c + min_thickness / 2.0
                    boxes.append((round(x0, 3), round(y0, 3), round(z0, 3),
                                  round(x1, 3), round(y1, 3), round(z1, 3)))

    if not depth_tris:
        raise RuntimeError("no geometry within the depth camera's reach: the scene is empty or mis-scaled")
    dpoints, dtris = stream.compact(np.concatenate(depth_pts), np.concatenate(depth_tris))
    ddec = stream.decimate_by_area(dpoints, dtris, max_depth)
    depth_out = ctx.path("lidar_proxy.usd")
    write_triangle_mesh_usd(ddec.points, ddec.tris, depth_out, meters_per_unit=1.0,
                            root_prim=DEPTH_ROOT_PRIM, mesh_prim=DEPTH_MESH_PRIM, purpose="guide")

    floor_meta: dict[str, Any]
    floor_out = ctx.path("floor_proxy.usd")
    if floor_tris:
        fpoints, ftris = stream.compact(np.concatenate(floor_pts), np.concatenate(floor_tris))
        fdec = stream.decimate_by_area(fpoints, ftris, max_floor)
        write_triangle_mesh_usd(fdec.points, fdec.tris, floor_out, meters_per_unit=1.0,
                                root_prim=FLOOR_ROOT_PRIM, mesh_prim=FLOOR_MESH_PRIM, purpose="guide")
        floor_meta = {**fdec.to_dict(), "written": True, "max_faces": max_floor,
                      "within_budget": fdec.faces_out <= max_floor}
    else:
        floor_meta = {"written": False, "max_faces": max_floor, "within_budget": True,
                      "reason": f"no horizontal triangles within {scan_high - floor_z:.2f} m of the floor "
                                f"(floor_z {floor_z})"}

    # The height scanner's consumer (policy/locomotion/eval/scene_env.apply_loco_scene) looks for the repo's established
    # name `height_floor.usd` NEXT TO THE SCENE USD, and the package's render layer is that USD. A relative symlink keeps
    # one file with two names instead of two copies that can drift; a filesystem without symlinks gets a copy.
    def _alias(alias_name: str, target) -> None:
        """Give a product the repo's established file name as well, as a relative symlink (one file, two names)."""
        if not target.is_file():
            return
        alias = ctx.path(alias_name)
        alias.unlink(missing_ok=True)
        try:
            alias.symlink_to(target.name)
        except OSError:  # a filesystem without symlinks gets a copy
            import shutil as _shutil

            _shutil.copyfile(target, alias)

    _alias("height_floor.usd", floor_out)   # the height scanner's target (scene_env.apply_loco_scene)
    _alias("scan_proxy.usd", depth_out)     # the depth camera's target (scene_env.apply_loco_scene)

    # collision budget: 1 box = 6 quads = 12 triangles, ranked by footprint area (largest first)
    boxes.sort(key=lambda b: -((b[3] - b[0]) * (b[4] - b[1])))
    max_boxes = max(1, max_collision // 12)
    kept_boxes = boxes[:max_boxes]
    collision_out = ctx.path("collision_proxy.usd")
    _write_boxes(collision_out, kept_boxes, contact_offset=float(prox["collision_contact_offset_m"]),
                 rest_offset=float(prox["collision_rest_offset_m"]))

    ctx.log(f"proxies: depth {ddec.faces_out:,} faces (budget {max_depth:,}), floor {floor_meta.get('faces_out', 0):,}"
            f" (budget {max_floor:,}), collision {len(kept_boxes):,} boxes of {len(boxes):,} candidates")
    return {
        "depth_proxy": {
            **ddec.to_dict(),
            "max_faces": max_depth,
            "within_budget": ddec.faces_out <= max_depth,
            "ceilings_dropped": ceilings_dropped,
            "reach_m": round(reach, 2),
            "file": depth_out.name,
        },
        "floor_proxy": {**floor_meta, "max_faces": max_floor, "scan_high_m": round(scan_high - floor_z, 3),
                        "file": floor_out.name},
        "collision_proxy": {
            "boxes": len(kept_boxes),
            "candidates": len(boxes),
            "faces": len(kept_boxes) * 12,
            "max_faces": max_collision,
            "within_budget": len(kept_boxes) * 12 <= max_collision,
            "min_footprint_m2": min_footprint,
            "file": collision_out.name,
        },
        "prims_streamed": prims_seen,
        "skipped_backdrop_prims": backdrops,
        "floor_z": floor_z,
    }
