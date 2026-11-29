#!/usr/bin/env python3
"""Write ``rooms.yaml`` for a scene: the structural zones of its free space, with bounding polygons.

Areas come from :mod:`planning.zones` -- the free space split at necks narrower than ``--neck`` metres) -- not from
guessed rectangles, so a corridor between two halls becomes two areas plus a narrow link instead of one blob. GRScenes
ids are hashes and the scenes carry no room labels, so the ids are positional (``zone_0`` ...) and this file says so:
they are *structural* areas, not semantic rooms.

Usage::

    python3 scripts/host/extract_rooms.py --scene grscenes:<id> [--neck 1.0] [--out <scene>/rooms.yaml]

Exit codes: 0 wrote, 1 no free space found, 2 bad args.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

SCHEMA_VERSION = 1


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--scene", required=True, help="grscenes:<folder> (needs occupancy.npz beside the scene)")
    p.add_argument("--grid", default=None, help="occupancy npz (default: <scene folder>/occupancy.npz)")
    p.add_argument("--neck", type=float, default=1.0, help="metres; free space narrower than this separates areas")
    p.add_argument("--min-area", type=float, default=5.0, help="m^2; smaller zones are dropped")
    p.add_argument("--out", default=None, help="rooms.yaml path (default: beside the scene)")
    p.add_argument("--json", default=None)
    args = p.parse_args(argv)


    import yaml

    from common.cerberus_worlds.arena_assets import find_scene
    from planning.occupancy import load_npz
    from planning.zones import zones_from_grid

    scene = find_scene(args.scene)
    grid_path = Path(args.grid) if args.grid else scene.folder / "occupancy.npz"
    if not grid_path.is_file():
        print(f"extract_rooms: no occupancy grid at {grid_path}; run scripts/build_occupancy.py first", file=sys.stderr)
        return 2
    grid = load_npz(grid_path)
    zones = zones_from_grid(grid, grid.resolution_m, neck_m=args.neck, min_area_m2=args.min_area)
    if not zones:
        print("extract_rooms: no free space found", file=sys.stderr)
        return 1

    fragmented = len(zones) < 2 or (zones and max(z["area_m2"] for z in zones) < 0.5 * args.min_area)
    doc = {
        "schema_version": SCHEMA_VERSION,
        "scene_id": scene.scene_id,
        "grid": str(grid_path),
        "resolution_m": grid.resolution_m,
        "method": f"planning.zones neck split (neck={args.neck} m, min_area={args.min_area} m2)",
        "naming": "positional (zone_0 = largest); GRScenes scenes carry no room labels, so these are STRUCTURAL areas",
        "count": len(zones),
        "fragmented": bool(fragmented),
        "areas": [dict(z, name=z["id"]) for z in zones],
    }
    out = Path(args.out) if args.out else scene.folder / "rooms.yaml"
    out.write_text(yaml.safe_dump(doc, sort_keys=False, allow_unicode=True))
    if args.json:
        Path(args.json).write_text(json.dumps(doc, indent=2) + "\n")
    for z in zones:
        print(f"[rooms] {z['id']:<8s} area={z['area_m2']:7.1f} m2 centre=({z['centroid_xy'][0]:7.2f},"
              f"{z['centroid_xy'][1]:7.2f}) bbox={z['bbox']}")
    print(f"[rooms] {len(zones)} area(s) -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
