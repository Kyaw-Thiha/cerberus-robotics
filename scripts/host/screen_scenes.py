#!/usr/bin/env python3
"""Screen candidate GRScenes scenes on their top-down occupancy: aisles, distinct areas, clear sight-lines.

Item 2 of session 16 needs one commercial scene that is *usable*: aisles you can drive (>= 1 m), at least three
distinct areas to route through, and long clear sight-lines. Those are occupancy properties, not render properties,
so this script builds each candidate's grid with the SAME builder the houses use
(``scripts/build_occupancy.py``: ground-truth rasterisation, 0.05 m) and measures them:

``aisle_p50_m`` / ``aisle_p90_m``   local free width (2 x distance to the nearest blocked cell) over free cells;
``areas_ge_5m2``                    connected free components of at least 5 m2 (distinct areas to route through);
``largest_area_m2``                 the biggest one, which is where an obstacle course would fit;
``open_span_m``                     the widest open span (2 x the largest clearance) -- the biggest obstacle-free
                                    width anywhere;
``sightline_max_m``                 the longest straight run of free cells over 16 directions (clear line of
                                    sight), and ``sightline_axis`` which direction it runs along.

Runs inside the Isaac container (needs ``pxr`` for the grid and ``cv2`` for the distance transform), but no GPU.

Usage (in the container, one scene per argument)::

    python3 scripts/host/screen_scenes.py --out /workspace/cerberus-data/s16b/screen \
        grscenes:MWF4WLIKTIFZIAABAAAAAEA8_usd grscenes:MV7J6NIKTKJZ2AABAAAAAAA8_usd ...

Exit codes: 0 all candidates measured, 1 one failed (the rest are still reported), 2 bad args.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from planning.occupancy import load_npz

MIN_AREA_M2 = 5.0
SIGHTLINE_DIRECTIONS = 16


def connected_areas(free: np.ndarray, resolution_m: float) -> list[float]:
    """Areas (m^2) of the free 4-connected components, largest first."""
    import cv2

    count, labels, stats, _ = cv2.connectedComponentsWithStats(free.astype(np.uint8), connectivity=4)
    areas = []
    for idx in range(1, count):
        cells = int(stats[idx, cv2.CC_STAT_AREA])
        areas.append(cells * resolution_m * resolution_m)
    return sorted(areas, reverse=True)


def run_lengths(free: np.ndarray, resolution_m: float) -> float:
    """Longest run of free cells along a row (a straight sight-line along +x for an axis-aligned grid)."""
    best = 0
    for row in free:
        if not row.any():
            continue
        edges = np.flatnonzero(np.diff(np.concatenate(([0], row.astype(np.int8), [0]))))
        best = max(best, int((edges[1::2] - edges[0::2]).max()))
    return best * resolution_m


def sightline(free: np.ndarray, resolution_m: float, directions: int = SIGHTLINE_DIRECTIONS) -> tuple[float, int]:
    """Longest straight free run over ``directions`` evenly spaced directions (0 = +x), and that direction."""
    import cv2

    centre = (free.shape[1] / 2.0, free.shape[0] / 2.0)
    src = free.astype(np.uint8)
    best, best_deg = 0.0, 0
    for i in range(directions):
        deg = round(i * 180.0 / directions) % 180
        matrix = cv2.getRotationMatrix2D(centre, deg, 1.0)
        rotated = cv2.warpAffine(src, matrix, (src.shape[1], src.shape[0]),
                                 flags=cv2.INTER_NEAREST).astype(bool)
        length = run_lengths(rotated, resolution_m)
        if length > best:
            best, best_deg = length, deg
    return best, best_deg


def metrics(grid: Any, resolution_m: float) -> dict[str, Any]:
    """The screening numbers for one occupancy grid (any object with ``grid``/``free_fraction``)."""
    from planning.footprint import clearance_field

    free = np.asarray(grid.grid) == 0
    clearance = clearance_field(np.asarray(grid.grid), resolution_m)
    widths = 2.0 * clearance[free]
    areas = connected_areas(free, resolution_m)
    line, axis = sightline(free, resolution_m)
    return {
        "free_fraction": round(float(grid.free_fraction()), 4),
        "resolution_m": resolution_m,
        "shape": [int(free.shape[0]), int(free.shape[1])],
        "extent_m": [round(float(free.shape[0] * resolution_m), 2), round(float(free.shape[1] * resolution_m), 2)],
        "aisle_p50_m": round(float(np.percentile(widths, 50)), 3) if widths.size else 0.0,
        "aisle_p90_m": round(float(np.percentile(widths, 90)), 3) if widths.size else 0.0,
        "open_span_m": round(float(2.0 * clearance.max()), 2) if clearance.size else 0.0,
        "areas_ge_5m2": [round(a, 1) for a in areas if a >= MIN_AREA_M2],
        "largest_area_m2": round(areas[0], 1) if areas else 0.0,
        "sightline_max_m": round(line, 2),
        "sightline_axis_deg": axis,
    }


def pick_spawns(grid: Any, resolution_m: float, *, count: int = 3, separation_m: float = 2.0) -> list[dict[str, Any]]:
    """Up to ``count`` free cells with the largest clearance, at least ``separation_m`` apart, best first.

    A spawn needs room around it, so clearance (distance to the nearest blocked cell) is the ranking, and the
    separation keeps the picks in different places instead of three cells in the same open area.
    """
    from planning.footprint import clearance_field

    arr = np.asarray(grid.grid)
    clearance = clearance_field(arr, resolution_m)
    picked: list[dict[str, Any]] = []
    for flat in np.argsort(clearance.ravel())[::-1]:
        iy, ix = np.unravel_index(int(flat), arr.shape)
        if clearance[iy, ix] <= 0.0:
            break
        x, y = grid.centre_of(int(iy), int(ix))
        if all(math.hypot(x - p["x"], y - p["y"]) >= separation_m for p in picked):
            picked.append({"x": round(float(x), 3), "y": round(float(y), 3),
                           "clearance_m": round(float(clearance[iy, ix]), 3)})
        if len(picked) >= count:
            break
    return picked


def verdict(m: dict[str, Any], *, min_aisle_m: float, min_areas: int, min_sightline_m: float) -> dict[str, Any]:
    """The Item 2 criteria as explicit pass/fail flags (no silent scoring)."""
    checks = {
        "aisle_ok": m["aisle_p90_m"] >= min_aisle_m,
        "areas_ok": len(m["areas_ge_5m2"]) >= min_areas,
        "sightline_ok": m["sightline_max_m"] >= min_sightline_m,
        "course_space_ok": m["largest_area_m2"] >= 20.0,
    }
    return {"checks": checks, "passes": all(checks.values())}


def build(scene: str, out_dir: Path, *, resolution: float, robot_radius: float) -> Path:
    """Run the houses' own grid builder for one scene; return its occupancy.npz."""
    cmd = [sys.executable, str(_REPO_ROOT / "scripts" / "build_occupancy.py"), "--scene", scene,
           "--resolution", str(resolution), "--robot-radius", str(robot_radius),
           "--floor-z", "0.0", "--out-dir", str(out_dir)]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"build_occupancy failed for {scene}: {proc.stderr[-600:]}")
    from common.cerberus_worlds.arena_assets import find_scene

    return find_scene(scene).folder / "occupancy.npz"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("scenes", nargs="+", help="grscenes:<folder> ...")
    p.add_argument("--out", required=True, help="directory for the grids, PNG previews and the JSON report")
    p.add_argument("--resolution", type=float, default=0.05, help="grid resolution (houses use 0.05)")
    p.add_argument("--robot-radius", type=float, default=0.25, help="inflation radius (houses use 0.25)")
    p.add_argument("--min-aisle", type=float, default=1.0)
    p.add_argument("--min-areas", type=int, default=3)
    p.add_argument("--min-sightline", type=float, default=6.0)
    p.add_argument("--spawns", type=int, default=3, help="spawn candidates to report per scene")
    args = p.parse_args(argv)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {"criteria": {"min_aisle_m": args.min_aisle, "min_areas": args.min_areas,
                                         "min_sightline_m": args.min_sightline}, "scenes": {}}
    failures = 0
    for scene in args.scenes:
        try:
            npz = build(scene, out_dir, resolution=args.resolution, robot_radius=args.robot_radius)
            grid = load_npz(npz)
            m = metrics(grid, args.resolution)
            row = {**m, **verdict(m, min_aisle_m=args.min_aisle, min_areas=args.min_areas,
                                  min_sightline_m=args.min_sightline),
                   "spawns": pick_spawns(grid, args.resolution, count=args.spawns)}
        except Exception as exc:  # noqa: BLE001 - one bad candidate must not stop the screen
            failures += 1
            row = {"error": str(exc)[-400:]}
        report["scenes"][scene.split(":")[-1]] = row
        print(f"[screen] {scene.split(':')[-1]:<34s} {json.dumps(row)[:260]}", flush=True)
    (out_dir / "screen.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
