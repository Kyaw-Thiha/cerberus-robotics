#!/usr/bin/env python3
"""Materialise the obstacle course into a scene folder the pipeline can load like any house.

The course is :mod:`common.cerberus_worlds.obstacle_course` (pure layout) turned into real USD: one ``UsdGeom.Cube``
per box, each with ``PhysicsCollisionAPI`` so PhysX collides with the drawn box (a cube is convex, so PhysX uses a box
shape -- the same primitive the scenes' own furniture uses, and the one the session-9 fence measured as safe).

Why it becomes a WHOLE SCENE FOLDER instead of a prop list loaded next to the shop:

* the policy's height scan reads ``height_floor.usd`` and the LiDAR reads ``scan_proxy.usd``, both derived from the
  scene USD by :mod:`common.cerberus_worlds.scene_geometry`. If the obstacles only existed as free-floating prims,
  they would be invisible to the policy -- the exact failure the handoff warns about.
* so the course scene is ``start_result_navigation.usd`` = a wrapper that sublayers the base scene's doors-open
  wrapper and then the obstacle layer. Anything that rebuilds the sense proxies from that USD (``build_scan_proxy.py``,
  ``build_floor_proxy.py``) then sees shops AND obstacles, and ``--scene grscenes:<course>`` works in every existing
  script with no special handling.

``height_floor.usd`` must be rebuilt with ``--max-height`` above the tallest box (0.30 m), otherwise the floor-proxy
filter drops the box TOP faces (it keeps only horizontal triangles within ``floor_z + max_height``) and the policy
would look straight through a 0.30 m box. The command printed at the end passes 0.45 m.

Usage (on the pod)::

    CERBERUS_ON_POD=1 /isaac-sim/python.sh scripts/host/build_obstacle_course.py \
        --base-scene grscenes:MWF4WLIKTIFZIAABAAAAACY8_usd --name courtyard \
        --origin 5.4,2.0 --heading 0.0 --out-category experiments
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_REPO_ROOT), str(_REPO_ROOT / "scripts")):  # scripts/ for pod_guard
    if _p not in sys.path:
        sys.path.insert(0, _p)

from common.cerberus_worlds.obstacle_course import build_course, place_elements

WRAPPER_NAME = "start_result_navigation.usd"
COURSE_LAYER = "obstacle_course.usd"
COURSE_ROOT = "/World/ObstacleCourse"


def _relative(from_file: Path, to_file: Path) -> str:
    return os.path.relpath(to_file, from_file.parent)


def write_course_usd(course, out: Path) -> int:
    """Author one Cube per box with collision; returns the prim count."""
    from pxr import Usd, UsdGeom, UsdPhysics

    if out.exists():
        out.unlink()
    stage = Usd.Stage.CreateNew(str(out))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    group = UsdGeom.Xform.Define(stage, COURSE_ROOT)
    count = 0
    for box in course.boxes():
        prim_path = f"{COURSE_ROOT}/{box.name}"
        cube = UsdGeom.Cube.Define(stage, prim_path)
        cube.CreateSizeAttr(1.0)  # unit cube, placed by the transform
        xform = UsdGeom.Xformable(cube.GetPrim())
        xform.AddTranslateOp().Set((float(box.center_xy[0]), float(box.center_xy[1]),
                                    float(box.base_z + box.height / 2.0)))
        xform.AddScaleOp().Set((float(box.size_xy[0]), float(box.size_xy[1]), float(box.height)))
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        count += 1
    stage.GetRootLayer().Save()
    assert group  # the group prim keeps the course in one place for later edits
    return count


def write_scene_wrapper(base_usd: Path, course_usd: Path, out: Path) -> None:
    """``start_result_navigation.usd``: the base scene below, the obstacles above (relative sublayers)."""
    from pxr import Usd, UsdGeom

    if out.exists():
        out.unlink()
    stage = Usd.Stage.CreateNew(str(out))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    stage.GetRootLayer().subLayerPaths = [
        _relative(out, course_usd),
        _relative(out, base_usd),
    ]
    base = Usd.Stage.Open(str(base_usd))
    if base is not None:
        default = base.GetDefaultPrim()
        if default and default.IsValid():
            stage.GetRootLayer().defaultPrim = default.GetName()
    stage.GetRootLayer().Save()


def main(argv: list[str] | None = None) -> int:
    from pod_guard import require_pod

    require_pod("build_obstacle_course.py")
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--base-scene", required=True, help="grscenes:<folder> whose doors-open wrapper is the ground")
    p.add_argument("--name", required=True, help="course name (the scene folder becomes <name>_usd)")
    p.add_argument("--origin", required=True, help="x,y of the course centre in the base scene frame")
    p.add_argument("--heading", type=float, default=0.0, help="course heading in radians (lanes run along it)")
    p.add_argument("--pitch", type=float, default=1.2, help="lane pitch in metres (>= 1.2)")
    p.add_argument("--out-category", default="experiments", help="scene category folder to create")
    p.add_argument("--arrangement", default="grid", choices=("side_by_side", "in_line", "grid"),
                   help="lane arrangement before placement")
    p.add_argument("--auto-place", action="store_true",
                   help="place each lane in its own clear spot using the base scene's occupancy grid")
    p.add_argument("--min-approach", type=float, default=0.25,
                   help="clearance required at a lane's entry and exit (m); lower it for a cramped scene")
    p.add_argument("--search-m", type=float, default=12.0, help="how far a lane may move from where it starts")
    p.add_argument("--box-len", type=float, default=1.0, help="box length across the lane (0.6 for a house)")
    p.add_argument("--slalom-wall", type=float, default=1.0, help="how far a slalom wall reaches across the lane")
    p.add_argument("--gap-wall", type=float, default=0.8, help="thickness of each narrow-gap wall")
    args = p.parse_args(argv)

    from common.cerberus_worlds.arena_assets import find_scene, scenes_root

    base = find_scene(args.base_scene)
    base_usd = base.folder / "scene_doors_open.usd"
    if base_usd.is_file():
        ground = base_usd
    else:  # no doors layer yet: the metres-scale scene is still a valid ground
        ground = base.folder / "scene_metric.usd"
    if not ground.is_file():
        print(f"build_obstacle_course: no usable base scene USD in {base.folder}", file=sys.stderr)
        return 2

    origin = tuple(float(v) for v in args.origin.split(","))
    if len(origin) != 2:
        print("build_obstacle_course: --origin must be x,y", file=sys.stderr)
        return 2
    course = build_course(origin, float(args.heading), pitch_m=float(args.pitch), arrangement=args.arrangement,
                          box_len_m=float(args.box_len), slalom_wall_m=float(args.slalom_wall),
                          gap_wall_m=float(args.gap_wall))
    placement = "explicit origin, no collision check"
    if args.auto_place:
        from planning.occupancy import load_npz

        grid_path = base.folder / "occupancy.npz"
        if not grid_path.is_file():
            print(f"build_obstacle_course: --auto-place needs {grid_path}", file=sys.stderr)
            return 2
        course = place_elements(course, load_npz(grid_path), min_approach_m=float(args.min_approach),
                                step_m=0.2, search_m=float(args.search_m))
        placement = (f"auto-placed per lane on the base scene's occupancy grid (>=1.2 m gaps, "
                     f">={args.min_approach} m approach clearance, search {args.search_m} m)")

    folder = scenes_root() / base.source / args.out_category / "scenes" / f"{args.name}_usd"
    folder.mkdir(parents=True, exist_ok=True)
    course_usd = folder / COURSE_LAYER
    prims = write_course_usd(course, course_usd)
    wrapper = folder / WRAPPER_NAME
    write_scene_wrapper(ground, course_usd, wrapper)

    (folder / "course.json").write_text(json.dumps({
        "name": args.name,
        "base_scene": base.scene_id,
        "base_usd": str(ground),
        "course": course.to_dict(),
        "boxes": prims,
        "placement": placement,
        "route_waypoints_xy": [list(pt) for pt in course.route()],
    }, indent=2, sort_keys=True) + "\n")

    height = max((b.height for b in course.boxes()), default=0.0)
    print(f"[course] placement: {placement}")
    for element in course.elements:
        print(f"[course] {element.name:<10s} entry=({element.entry_xy[0]:6.2f},{element.entry_xy[1]:6.2f}) "
              f"exit=({element.exit_xy[0]:6.2f},{element.exit_xy[1]:6.2f}) boxes={len(element.boxes)}")
    print(f"[course] {prims} box prim(s) -> {course_usd}")
    print(f"[course] scene wrapper -> {wrapper}")
    print("[course] now rebuild the sense proxies from the COURSE scene so the policy can see the obstacles:")
    print(f"  python3 scripts/build_scan_proxy.py --scene {base.source}:{args.name}_usd --floor-z 0.0 --force")
    print(f"  python3 scripts/build_floor_proxy.py --scene {base.source}:{args.name}_usd --floor-z 0.0 "
          f"--max-height {max(0.45, round(height + 0.15, 2))} --force")
    print(f"[course] scene id for every script: {base.source}:{args.name}_usd")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
