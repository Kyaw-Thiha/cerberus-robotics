#!/usr/bin/env python3
"""Turn a room inventory (``inspect_rooms.py``) into the tour route ``house_tour.py --route`` expects.

The tour wants 5-6 named stops in real rooms, each on a cell the planner can reach, ordered from the spawn.
``inspect_rooms`` gives prim names and world bounding boxes (centres may sit inside furniture); this picks, for
each room, the free cell nearest its centre and drops duplicate prims of the same room.

Usage:
  python3 scripts/host/room_route.py --rooms rooms.json --occupancy <scene>/occupancy.npz \
      --start -3.75,0.73 --max-stops 6 --out route.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# Prim names that describe structure, not a room to visit.
SKIP_WORDS = ("door", "window", "wall", "ceiling", "floor", "stair", "closet", "toilet", "bath", "balcony",
              "material", "preview", "surface", "mesh", "shader", "texture", "_pm_")


def clean_name(name: str) -> str:
    text = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", name)
    text = text.replace("_", " ").replace("-", " ").strip()
    return " ".join(word.capitalize() for word in text.split())


def base_key(name: str) -> str:
    """``Kitchen``, ``Kitchen_1`` and ``Kitchen 2`` are one room."""
    return re.sub(r"[_\-\s]*\d+$", "", name).strip().lower()


def nearest_free(grid, x: float, y: float, *, max_radius_m: float = 2.0) -> tuple[float, float] | None:
    """The free cell centre closest to (x, y), searched ring by ring on the inflated grid."""
    if grid.is_free(x, y):
        return float(x), float(y)
    iy, ix = grid.cell_of(x, y)
    ny, nx = grid.grid.shape
    steps = int(max_radius_m / grid.resolution_m)
    best = None
    for radius in range(1, steps + 1):
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                if max(abs(dx), abs(dy)) != radius:
                    continue
                cy, cx = iy + dy, ix + dx
                if not grid.inside(cy, cx):
                    continue
                wx, wy = grid.centre_of(cy, cx)
                if not grid.is_free(wx, wy):
                    continue
                distance = (wx - x) ** 2 + (wy - y) ** 2
                if best is None or distance < best[0]:
                    best = (distance, wx, wy)
        if best is not None:
            return best[1], best[2]
    return None


def choose_stops(rooms: list[dict], grid, start_xy: tuple[float, float], *, max_stops: int = 6,
                 min_room_area_m2: float = 3.0) -> list[dict]:
    """One free stop per distinct room name, largest room first, then greedily ordered from the start."""
    best_by_name: dict[str, dict] = {}
    for room in rooms:
        box = room.get("bbox") or {}
        name = str(room.get("name") or "")
        if not name or any(word in name.lower() for word in SKIP_WORDS):
            continue
        size = box.get("size") or [0.0, 0.0, 0.0]
        centre = box.get("centre")
        if not centre:
            continue
        values = [float(v) for v in [*size, *centre]]
        if any(not np.isfinite(v) or abs(v) > 200.0 for v in values):
            continue  # degenerate bounds (USD "empty" boxes are +-6.8e38)
        sx, sy, sz = (float(v) for v in size)
        if sx < 1.0 or sy < 1.0 or not 1.5 <= sz <= 5.0:
            continue
        area = sx * sy
        if area < min_room_area_m2 or area > 150.0:
            continue
        key = base_key(name)
        previous = best_by_name.get(key)
        if previous is None or area > previous["area"]:
            best_by_name[key] = {"name": name, "centre": centre, "area": area}
    stops = []
    for _key, item in sorted(best_by_name.items(), key=lambda kv: -kv[1]["area"]):
        name = item["name"]
        x, y = float(item["centre"][0]), float(item["centre"][1])
        free = nearest_free(grid, x, y)
        if free is None:
            continue
        stops.append({"name": clean_name(name), "stop_xy": [round(free[0], 3), round(free[1], 3)],
                      "face_xy": [round(x, 3), round(y, 3)]})
    if not stops:
        return []
    remaining = list(stops)
    ordered = []
    current = np.asarray(start_xy, dtype=float)
    while remaining and len(ordered) < max_stops:
        distances = [float(np.linalg.norm(np.asarray(s["stop_xy"]) - current)) for s in remaining]
        pick = int(np.argmin(distances))
        current = np.asarray(remaining[pick]["stop_xy"], dtype=float)
        ordered.append(remaining.pop(pick))
    return ordered


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--rooms", required=True, help="JSON from scripts/host/inspect_rooms.py")
    parser.add_argument("--occupancy", required=True, help="occupancy.npz from scripts/build_occupancy.py")
    parser.add_argument("--start", required=True, help="x,y of the spawn")
    parser.add_argument("--max-stops", type=int, default=6)
    parser.add_argument("--min-room-area", type=float, default=3.0)
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    from planning.occupancy import load_npz

    rooms = json.loads(Path(args.rooms).read_text(encoding="utf-8"))
    grid = load_npz(args.occupancy)
    start = tuple(float(v) for v in args.start.split(","))
    route = choose_stops(rooms, grid, start, max_stops=args.max_stops, min_room_area_m2=args.min_room_area)
    text = json.dumps(route, indent=2)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    print(text)
    print(f"[room_route] {len(route)} stops on free cells of {args.occupancy}", flush=True)
    return 0 if route else 1


if __name__ == "__main__":
    raise SystemExit(main())
