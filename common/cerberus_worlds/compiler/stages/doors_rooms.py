"""Stage ``doors_rooms``: ``doors.yaml`` (real door prims, else the occupancy-gap fallback) and ``rooms.yaml``.

Doors, two providers with a documented order:

1. **door prims** -- GRScenes authors a door as a prim group whose path contains ``door``; the group's world box is the
   opening, so its thin horizontal axis is the travel normal and its long one is the clear width. The selection and the
   record shape are the repo's (``scripts/host/open_doors.find_doors`` and
   ``scripts/host/extract_doors.door_record``), reused rather than re-implemented. Door prims live in the *interaction*
   layer, and extraction therefore reads that layer when the dataset ships one.
2. **geometry-gap fallback** -- when a scene has no usable door prims (session 16: 24 prims matched "door" in the retail
   floor and every one was a 0.37 m cabinet panel), the planner's own gap detector (``planning.interfaces.doors``,
   ``grid_gap``) finds openings in the occupancy grid. That provider is the one the planning stack already trusts, and
   using it here keeps one detector instead of two that disagree.

Rooms: ``planning.zones`` -- free space split at necks narrower than the profile's ``neck_m``. These are *structural
areas*, not semantic rooms (GRScenes ids are hashes and carry no room labels), and ``rooms.yaml`` says so. When nothing
reaches ``min_area_m2`` the list is capped and ``fragmented: true`` is set, instead of reporting hundreds of slivers as
rooms (the bookshop's measured failure).

Both files are consumed by the planner (``door_provider: yaml``) and by ``tour_candidates``.
"""

from __future__ import annotations

from typing import Any

NAME = "doors_rooms"
KIND = "cpu"
NEEDS: tuple[str, ...] = ("occupancy", "materials")
MIN_HUMAN_WIDTH_M = 0.5


def _door_records_from_prims(ctx) -> list[dict[str, Any]]:
    """Doorway records from the scene's own door prims, in metres."""
    from pxr import Usd, UsdGeom

    from common.cerberus_worlds.compiler import repo_scripts, stream

    extract_doors = repo_scripts.load_script("extract_doors", "host/extract_doors.py")
    open_doors = repo_scripts.load_script("open_doors", "host/open_doors.py")
    find_doors = open_doors.find_doors

    source = ctx.source
    layer = source.interaction_usd or source.usd_path
    if layer is None or not layer.is_file():
        return []
    stage = Usd.Stage.Open(str(layer))
    if stage is None:
        return []
    mpu = float(UsdGeom.GetStageMetersPerUnit(stage))
    records: list[dict[str, Any]] = []
    for prim in find_doors(stage):
        path = prim["path"]
        usd_prim = stage.GetPrimAtPath(path)
        if not usd_prim or not usd_prim.IsValid():
            continue
        bound = stream.prim_world_bound(stage, usd_prim)
        if bound is None:
            continue
        lo, hi = bound[0] * mpu, bound[1] * mpu
        try:
            record = extract_doors.door_record({"path": path, "bounds_min": list(lo), "bounds_max": list(hi),
                                                "joints": prim.get("joints")})
        except ValueError:
            continue
        record["provider"] = "door_prim"
        records.append(record)
    return extract_doors.unique_ids(records)


def _door_records_from_gap(ctx, grid_path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """The planner's occupancy-gap detector on this scene's grid."""
    import planning.interfaces.doors as doors_mod
    from planning.interfaces.map_sources import GroundTruthMapSource
    from planning.interfaces.types import Door

    doors_cfg = ctx.profile.section("doors")
    grid = GroundTruthMapSource(grid_path).get_map()
    provider = doors_mod.GridGapDoorProvider(float(doors_cfg["gap_min_width_m"]), float(doors_cfg["gap_max_width_m"]))
    found: list[Door] = provider.doors(grid)
    records: list[dict[str, Any]] = []
    for index, door in enumerate(found):
        # a GridGap door is a doorway on the grid: centre, normal and the clear width it measured
        width = float(getattr(door, "width_m", 0.0) or 0.0)
        records.append({
            "id": f"gap_{index:03d}",
            "provider": "grid_gap",
            "center_xy": [round(float(door.center[0]), 3), round(float(door.center[1]), 3)],
            "normal": [round(float(door.normal[0]), 3), round(float(door.normal[1]), 3)],
            "width_m": round(width, 3),
            "passable": bool(MIN_HUMAN_WIDTH_M <= width <= float(doors_cfg["gap_max_width_m"])),
        })
    return records, {"provider": "grid_gap", "count": len(records),
                     "gap_range_m": [float(doors_cfg["gap_min_width_m"]), float(doors_cfg["gap_max_width_m"])]}


def run(ctx) -> dict[str, Any]:
    import yaml

    from planning.occupancy import load_npz
    from planning.zones import zones_from_grid

    cfg = ctx.profile.section("rooms")
    grid_path = ctx.path("occupancy.npz")
    if not grid_path.is_file():
        raise RuntimeError("occupancy.npz is missing: doors_rooms needs the grid")
    grid = load_npz(grid_path)

    prim_records: list[dict[str, Any]] = []
    prim_error = ""
    try:
        prim_records = _door_records_from_prims(ctx)
    except Exception as exc:  # noqa: BLE001 - a door-prim failure must fall back, not fail the scene
        prim_error = f"{type(exc).__name__}: {exc}"
    passable = [d for d in prim_records if d.get("passable")]

    provider = "door_prim"
    if passable:
        records = prim_records
        fallback: dict[str, Any] = {}
    else:
        records, fallback = _door_records_from_gap(ctx, grid_path)
        provider = "grid_gap"

    doors_doc = {
        "schema_version": 1,
        "scene_id": ctx.scene.label,
        "source": provider,
        "units": "m",
        "door_prim_count": len(prim_records),
        "door_prim_passable": len(passable),
        "door_prim_error": prim_error,
        "fallback": fallback,
        "min_human_width_m": MIN_HUMAN_WIDTH_M,
        "count": len(records),
        "passable_count": sum(1 for d in records if d.get("passable")),
        "doors": records,
    }
    ctx.path("doors.yaml").write_text(yaml.safe_dump(doors_doc, sort_keys=False), encoding="utf-8")

    zones = zones_from_grid(grid, grid.resolution_m, neck_m=float(cfg["neck_m"]),
                            min_area_m2=float(cfg["min_area_m2"]))
    fragmented = bool(zones) and float(zones[0]["area_m2"]) < float(cfg["min_area_m2"])
    rooms_doc = {
        "schema_version": 1,
        "scene_id": ctx.scene.label,
        "source": "planning.zones (structural areas split at necks; NOT semantic room labels)",
        "neck_m": float(cfg["neck_m"]),
        "min_area_m2": float(cfg["min_area_m2"]),
        "min_leg_m": float(cfg.get("min_leg_m", 2.0)),
        "fragmented": fragmented,
        "count": len(zones),
        "total_area_m2": round(sum(float(z["area_m2"]) for z in zones), 2),
        "rooms": zones,
    }
    ctx.path("rooms.yaml").write_text(yaml.safe_dump(rooms_doc, sort_keys=False), encoding="utf-8")

    ctx.log(f"doors_rooms: {doors_doc['count']} doors via {provider} "
            f"({doors_doc['passable_count']} passable; {doors_doc['door_prim_count']} door prims found), "
            f"{len(zones)} areas" + (" (fragmented)" if fragmented else ""))
    return {
        "doors": {"provider": provider, "count": doors_doc["count"], "passable": doors_doc["passable_count"],
                  "records": [{"id": d.get("id"), "width_m": d.get("width_m"), "passable": d.get("passable")}
                              for d in records[:64]],
                  "door_prims": len(prim_records), "door_prims_passable": len(passable),
                  "prim_error": prim_error, "fallback": fallback},
        "rooms": {"count": len(zones), "fragmented": fragmented,
                  "areas_m2": [z["area_m2"] for z in zones][:10],
                  "largest_m2": zones[0]["area_m2"] if zones else 0.0},
    }
