"""Synthetic GRScenes-shaped scenes for the compiler's tests: tiny, generated in the test, no dataset needed.

The point of a synthetic scene is to exercise the failures the real dataset has, at a size a test can build in a second:

* **centimetre units** with no ``metersPerUnit`` authored -- the GRScenes convention that 100x-scales a scene if it is
  spawned raw, so the metric conversion is always under test;
* **empty Mesh prims** (GRScenes homes have thousands) which kill Isaac Lab's ray caster if they reach it;
* a **ceiling** (must be dropped from the depth proxy, and must not change the occupancy grid);
* **geometry above the band** (a shelf at 1.5 m) which ``band_geometry`` must skip without reading its points;
* an **obstructed room with a doorway**, so doors/rooms/tour have something real to find.

Nothing here is a scene anybody drives: it is a fixture. The real scenes are compiled on the dataset host.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

#: Room dimensions in metres (the fixture writes centimetres).
ROOM_X_M = 6.0
ROOM_Y_M = 4.0
WALL_H_M = 2.5
WALL_T_M = 0.10
DOOR_W_M = 1.0
MESH_PRIMS = 9  # floor, 5 wall segments, ceiling, table, shelf (+1 empty mesh = 10)


def _quad(points: list[tuple[float, float, float]], a, b, c, d) -> tuple[list, list]:
    """Append one quad (two triangles) to ``points``; return the updated point list and the face indices."""
    base = len(points)
    points.extend([a, b, c, d])
    return points, [base, base + 1, base + 2, base + 3]


def _box(points: list, faces: list, lo: tuple[float, float, float], hi: tuple[float, float, float]) -> None:
    """Append an axis-aligned box (12 triangles) to a point/face accumulator (indices into ``points``)."""
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    corners = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
               (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
    base = len(points)
    points.extend(corners)
    quads = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    for a, b, c, d in quads:
        faces.extend([base + a, base + b, base + c, base + a, base + c, base + d])


def write_room_scene(folder: Path, *, units_per_metre: float = 100.0, empty_mesh: bool = True,
                     ceiling: bool = True, high_shelf: bool = True,
                     partition_door_m: float = 1.2, name_prefix: str = "",
                     backdrop: bool = True) -> dict[str, Any]:
    """Write ``<folder>/start_result_navigation.usd`` and the files a GRScenes scene folder has.

    Returns a dict of what was written (geometry counts, the doorway rectangle), so a test can assert against it.
    """
    from pxr import Usd, UsdGeom, Vt

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    # the shared trees the source adapter requires to be non-empty
    # the shared trees sit beside the category folder: <root>/<source>/<category>/{models,Materials}
    category_root = folder.parent.parent
    for shared in ("Materials", "models"):
        (category_root / shared).mkdir(parents=True, exist_ok=True)
        (category_root / shared / "README.txt").write_text("synthetic fixture\n", encoding="utf-8")

    out = folder / "start_result_navigation.usd"
    stage = Usd.Stage.CreateNew(str(out))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    # deliberately do NOT author metersPerUnit: GRScenes does not, and USD then reports its 0.01 fallback
    root = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(root.GetPrim())

    def mesh(name: str, points: list, faces: list) -> None:
        prim = UsdGeom.Mesh.Define(stage, f"/World/{name_prefix}{name}")
        pts = [(p[0] * units_per_metre, p[1] * units_per_metre, p[2] * units_per_metre) for p in points]
        prim.CreatePointsAttr(Vt.Vec3fArray(pts))
        prim.CreateFaceVertexCountsAttr(Vt.IntArray([3] * (len(faces) // 3)))
        prim.CreateFaceVertexIndicesAttr(Vt.IntArray(faces))
        prim.CreateOrientationAttr(UsdGeom.Tokens.rightHanded)

    x, y = ROOM_X_M, ROOM_Y_M
    t, h = WALL_T_M, WALL_H_M
    floor_pts: list = []
    floor_pts, _ = _quad(floor_pts, (0, 0, 0), (x, 0, 0), (x, y, 0), (0, y, 0))
    mesh("Floor", floor_pts, [0, 1, 2, 0, 2, 3])

    # walls: -y, +y, -x, +x (the +x wall has a doorway gap of DOOR_W_M at y = 2.0 m)
    walls = {
        "Wall_south": ((0.0, 0.0, 0.0), (x, t, h)),
        "Wall_north": ((0.0, y - t, 0.0), (x, y, h)),
        "Wall_west": ((0.0, 0.0, 0.0), (t, y, h)),
    }
    for name, (lo, hi) in walls.items():
        pts, faces = [], []
        _box(pts, faces, lo, hi)
        mesh(name, pts, faces)
    # +x wall in two segments around the doorway
    door_y0, door_y1 = 1.5, 1.5 + DOOR_W_M
    for name, (lo, hi) in {
        "Wall_east_a": ((x - t, 0.0, 0.0), (x, door_y0, h)),
        "Wall_east_b": ((x - t, door_y1, 0.0), (x, y, h)),
        "Wall_east_lintel": ((x - t, door_y0, 2.0), (x, door_y1, h)),
    }.items():
        pts, faces = [], []
        _box(pts, faces, lo, hi)
        mesh(name, pts, faces)

    # an internal partition with its own (wider) doorway: two areas, so the room split and the tour have something real.
    # 1.2 m rather than the 1.0 m entrance: with the profile's footprint (0.604 x 0.324 m) and 0.25 m inflation a 1.0 m
    # opening is marginal for the lattice planner, and the fixture is here to exercise the success path too. It is also
    # inside the profile's geometry-gap door range (0.45-1.20 m), so the fallback detector finds it.
    part_y0, part_y1 = 1.8, 1.8 + partition_door_m
    for name, (lo, hi) in {
        "Wall_partition_s": ((3.2, 0.0, 0.0), (3.3, part_y0, h)),
        "Wall_partition_n": ((3.2, part_y1, 0.0), (3.3, y, h)),
        "Wall_partition_lintel": ((3.2, part_y0, 2.0), (3.3, part_y1, h)),
    }.items():
        pts, faces = [], []
        _box(pts, faces, lo, hi)
        mesh(name, pts, faces)

    if ceiling:
        pts: list = []
        _quad(pts, (0, 0, h), (x, 0, h), (x, y, h), (0, y, h))
        mesh("Ceiling", pts, [0, 1, 2, 0, 2, 3])

    # a table: a solid box whose top is 0.8 m up (inside the band)
    pts, faces = [], []
    _box(pts, faces, (2.0, 1.5, 0.0), (3.0, 2.3, 0.8))
    mesh("Table_dining", pts, faces)

    if high_shelf:
        pts, faces = [], []
        _box(pts, faces, (4.5, 0.3, 1.50), (5.5, 0.8, 2.00))
        mesh("Shelf_wall_unit", pts, faces)

    if backdrop:
        # GRScenes ships a ~516 m shell around every scene; its bottom face at z = -5 m must not win the floor vote
        pts, faces = [], []
        _box(pts, faces, (-258.0, -258.0, -5.0), (258.0, 258.0, 5.0))
        mesh("Backdrop_shell", pts, faces)

    if empty_mesh:
        empty = UsdGeom.Mesh.Define(stage, f"/World/{name_prefix}Door_empty_panel")
        empty.CreatePointsAttr(Vt.Vec3fArray([]))
        empty.CreateFaceVertexCountsAttr(Vt.IntArray([]))
        empty.CreateFaceVertexIndicesAttr(Vt.IntArray([]))

    stage.GetRootLayer().Save()
    del stage

    (folder / "metadata.json").write_text('{"scene": "synthetic", "rooms": 1}\n', encoding="utf-8")
    (folder / "interactive_obj_list.json").write_text('{"articulated": [], "pickable": []}\n', encoding="utf-8")
    return {"usd": out, "door_y": [door_y0, door_y1], "partition_door_y": [part_y0, part_y1],
            "room_m": [x, y], "units_per_metre": units_per_metre}


def make_scene_root(tmp: Path, *, scene_id: str = "SYNTH0000000000000000000000_usd",
                    category: str = "home", **kwargs) -> tuple[Path, str]:
    """Create ``<tmp>/grscenes/<category>/scenes/<scene_id>`` and return ``(scenes_root, scene_id)``."""
    root = Path(tmp)
    write_room_scene(root / "grscenes" / category / "scenes" / scene_id, **kwargs)
    return root, scene_id
