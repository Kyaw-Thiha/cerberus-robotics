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

from planning import metrics
from planning.metrics import grid_metrics as metrics_module_metrics
from planning.occupancy import load_npz

MIN_AREA_M2 = 5.0
SIGHTLINE_DIRECTIONS = metrics.SIGHTLINE_DIRECTIONS

# The measuring functions live in ``planning.metrics`` (the compiler's occupancy stage and the catalogue need the same
# numbers, and one implementation is how two tables cannot disagree). These names are kept because the session-16
# screen and its tests address them.
connected_areas = metrics.connected_areas
run_lengths = metrics.run_lengths
sightline = metrics.sightline
pick_spawns = metrics.pick_spawns


def metrics(grid: Any, resolution_m: float) -> dict[str, Any]:
    """The screening numbers for one occupancy grid (any object with ``grid``/``free_fraction``)."""
    return metrics_module_metrics(grid, resolution_m, min_area_m2=MIN_AREA_M2)


def verdict(m: dict[str, Any], *, min_aisle_m: float, min_areas: int, min_sightline_m: float) -> dict[str, Any]:
    """The Item 2 criteria as explicit pass/fail flags (no silent scoring)."""
    checks = {
        "aisle_ok": m["aisle_p90_m"] >= min_aisle_m,
        "areas_ok": int(m.get("n_areas_ge_min", len(m.get("areas_ge_min_m2") or []))) >= min_areas,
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
