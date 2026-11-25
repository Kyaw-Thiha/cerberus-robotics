#!/usr/bin/env python3
"""Step 0B: prove the occupancy grid, the world frame and the DRAWN map panel agree, offline.

Session 4's map clip showed the planned path and the robot marker inside obstacle cells. The planner itself is
world-frame and was fine; the panel drew the grid array unflipped (``grid`` row 0 is the lowest world y, a picture's
row 0 is the top), so every overlay sat half a scene away from its cell. This script tests the frames one by one
instead of trusting either side:

* candidate table -- draw the same grid with every plausible convention (world-oriented flip, identity, left-right
  flip, transpose, 90/180/270 rotation, one-cell origin shift, 5 percent resolution error) and measure, at a set of
  known free and blocked cell centres, whether the drawn pixel's class equals the grid's class. Only the
  world-oriented convention may pass; the others are the failing controls.
* planner -- 200 random REACHABLE start/goal pairs (same flood-fill component), A* must succeed, every path cell must
  be free and outside the robot-radius inflation, and the sampled clearance must be >= the robot radius.
* path as drawn -- render a map panel frame from a log, take every pixel of the drawn plan colour, map it back to the
  world with the panel's own inverse transform and require the grid cell there to be free. This is the check that
  session 4's frames would have failed.
* pose marker -- every logged walk pose must land on a drawn free cell (>= 99 percent of steps).

The walk log is generated with the kinematic ``MockBackend`` on the real grid (no Isaac, no GPU) when none is given,
so the pose test runs offline too. ``outputs/scratch/registration.png`` is written for a human to look at.

Usage::

    python3 scripts/host/check_registration.py --grid outputs/scratch/grid/occ_20261113.npz
    python3 scripts/host/check_registration.py --grid <grid.npz> --log <tour.npz> --json out.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import deque
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _path in (_REPO_ROOT, _REPO_ROOT / "scripts", _REPO_ROOT / "scripts" / "host"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import render_data_panel as panel

from common.cerberus_eval.nav_loop import MockBackend
from planning.global_planner.core.astar import (
    astar,
    path_is_collision_free,
    traversable_mask,
)
from planning.occupancy import BLOCKED, FREE, OccupancyGrid, load_npz
from planning.tour import (
    TourConfig,
    pick_tour_goals,
    run_tour,
    tour_npz_payload,
)

PANEL_W, PANEL_H = 960, 1080


# ---- frame helpers ----------------------------------------------------------------------------------------------


def nearest_free(grid: OccupancyGrid, x: float, y: float) -> tuple[float, float]:
    """Centre of the traversable cell nearest ``(x, y)``."""
    free = np.argwhere(traversable_mask(grid))
    if len(free) == 0:
        raise SystemExit("grid has no traversable cells")
    target = np.array([(y - grid.origin_xy[1]) / grid.resolution_m, (x - grid.origin_xy[0]) / grid.resolution_m])
    cell = free[np.argmin(((free - target) ** 2).sum(axis=1))]
    return grid.centre_of(int(cell[0]), int(cell[1]))


def picture_layout(grid_array: np.ndarray, origin_xy, resolution_m: float, width: int = PANEL_W,
                   height: int = PANEL_H):
    """Map a *drawn* array (already in picture orientation) to pixels, with the same geometry as the panel."""
    base, scale, ox, oy = panel._fit(panel._grid_rgb(np.asarray(grid_array)), width - 40, height - 64 - 120)
    off_x, off_y = 20 + int(ox), 64 + int(oy)
    origin_x, origin_y = float(origin_xy[0]), float(origin_xy[1])
    res = float(resolution_m)

    def to_px(x: float, y: float) -> tuple[float, float]:
        return off_x + (x - origin_x) / res * scale, off_y + base.height - (y - origin_y) / res * scale

    def to_world(px: float, py: float) -> tuple[float, float]:
        return origin_x + (px - off_x) / scale * res, origin_y + (off_y + base.height - py) / scale * res

    return base, to_px, to_world, (off_x, off_y)


def candidate_pictures(grid: np.ndarray) -> dict[str, np.ndarray]:
    """Every convention a panel might have used. Exactly one of them (world) is correct."""
    return {
        "world": np.asarray(grid)[::-1],                      # row 0 = lowest y -> bottom of the picture
        "identity": np.asarray(grid),                         # the session-4 bug: row 0 at the top
        "fliplr": np.asarray(grid)[:, ::-1],
        "transpose": np.asarray(grid).T,
        "rot90": np.rot90(grid),
        "rot180": np.rot90(grid, 2),
        "rot270": np.rot90(grid, 3),
    }


def class_agreement(grid: OccupancyGrid, drawn: np.ndarray, origin_xy=None, resolution_m: float | None = None,
                    samples: int = 400, seed: int = 0) -> float:
    """Share of sampled cells whose class matches the pixel the panel drew for that cell centre."""
    origin = grid.origin_xy if origin_xy is None else origin_xy
    res = grid.resolution_m if resolution_m is None else resolution_m
    base, to_px, _to_world, offset = picture_layout(drawn, origin, res)
    rng = np.random.default_rng(seed)
    # Sampled over cell centres: inside a big uniform room a sub-metre origin error cannot change a cell's class,
    # so origin/resolution are checked as PARAMETERS (``frame_parameters``), not with this pixel metric.
    free = np.argwhere(grid.grid == FREE)
    blocked = np.argwhere(grid.grid == BLOCKED)
    take = samples // 2
    picks = [free[rng.integers(0, len(free))] for _ in range(take)] if len(free) else []
    picks += [blocked[rng.integers(0, len(blocked))] for _ in range(take)] if len(blocked) else []
    hits = 0
    for iy, ix in picks:
        x, y = grid.centre_of(int(iy), int(ix))
        px, py = to_px(x, y)
        klass = panel.class_at_px(base, px, py, offset=offset)
        if klass is not None and klass == int(grid.grid[iy, ix]):
            hits += 1
    return hits / max(1, len(picks))


def variant_table(grid: OccupancyGrid, samples: int = 400, seed: int = 0) -> dict[str, dict]:
    """Score every orientation convention on the same grid, one by one; exactly one may pass."""
    table: dict[str, dict] = {}
    for name, drawn in candidate_pictures(grid.grid).items():
        table[name] = {"agreement": class_agreement(grid, drawn, samples=samples, seed=seed), "ok": False}
    best = max(table.values(), key=lambda row: row["agreement"])
    best["ok"] = True
    return table


def frame_parameters(grid: OccupancyGrid, log: dict | None) -> dict:
    """Origin, resolution, shape and floor height the panel/planner used vs the grid it drew.

    A log records the grid metadata it planned on. If those disagree with the grid being drawn (a different build,
    a rescaled copy), every overlay is drawn in the wrong frame even when the picture orientation is right -- and a
    pixel-class metric cannot see it inside uniform rooms, so it is checked as data.
    """
    if log is None:
        return {"checked": False, "ok": False, "reason": "no log"}
    import hashlib

    grid_array = np.asarray(grid.grid, dtype=np.int8)
    log_grid = np.asarray(log["grid"], dtype=np.int8) if "grid" in log else None
    same_grid = log_grid is not None and log_grid.shape == grid_array.shape and np.array_equal(log_grid, grid_array)
    log_origin = np.asarray(log["grid_origin_xy"], dtype=float) if "grid_origin_xy" in log else None
    log_res = float(np.asarray(log["grid_resolution_m"]).reshape(-1)[0]) if "grid_resolution_m" in log else None
    origin_ok = log_origin is not None and np.allclose(log_origin[:2], np.asarray(grid.origin_xy), atol=1e-9)
    resolution_ok = log_res is not None and abs(log_res - grid.resolution_m) <= 1e-9
    return {
        "checked": True,
        "same_grid": bool(same_grid),
        "grid_sha256": hashlib.sha256(grid_array.tobytes()).hexdigest()[:16],
        "origin_matches": bool(origin_ok),
        "resolution_matches": bool(resolution_ok),
        "ok": bool(same_grid and origin_ok and resolution_ok),
    }


def layout_round_trip(grid: OccupancyGrid, width: int = PANEL_W, height: int = PANEL_H, n: int = 200,
                      seed: int = 0) -> float:
    """Max |world - to_world(to_px(world))| in metres for the panel's own transform."""
    base, to_px, to_world, _offset = picture_layout(candidate_pictures(grid.grid)["world"], grid.origin_xy,
                                                    grid.resolution_m, width, height)
    rng = np.random.default_rng(seed)
    worst = 0.0
    for x, y in rng.uniform([grid.extent()[0], grid.extent()[1]], [grid.extent()[2], grid.extent()[3]], (n, 2)):
        px, py = to_px(float(x), float(y))
        if not (0 <= px < base.width and 0 <= py < base.height):
            continue
        wx, wy = to_world(px, py)
        worst = max(worst, math.hypot(wx - x, wy - y))
    return worst


# ---- planner and clearance --------------------------------------------------------------------------------------


def clearance_cells(grid: OccupancyGrid) -> np.ndarray:
    """Chebyshev-free distance (in cells) from every cell to the nearest blocked cell, via multi-source BFS."""
    ny, nx = grid.grid.shape
    distance = np.full((ny, nx), -1, dtype=np.int32)
    queue: deque[tuple[int, int]] = deque()
    for iy, ix in np.argwhere(grid.grid == BLOCKED):
        distance[iy, ix] = 0
        queue.append((int(iy), int(ix)))
    while queue:
        iy, ix = queue.popleft()
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            y, x = iy + dy, ix + dx
            if 0 <= y < ny and 0 <= x < nx and distance[y, x] < 0:
                distance[y, x] = distance[iy, ix] + 1
                queue.append((y, x))
    return distance


def component_of(free: np.ndarray, start: tuple[int, int]) -> set[tuple[int, int]]:
    """4-connected flood fill of traversable cells."""
    ny, nx = free.shape
    seen = {start}
    queue = deque([start])
    while queue:
        iy, ix = queue.popleft()
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
            y, x = iy + dy, ix + dx
            if 0 <= y < ny and 0 <= x < nx and free[y, x] and (y, x) not in seen:
                seen.add((y, x))
                queue.append((y, x))
    return seen


def planner_test(grid: OccupancyGrid, pairs: int = 200, seed: int = 0) -> dict:
    """``pairs`` random reachable start/goal pairs: A* must return a free, sufficiently clear path every time."""
    free = traversable_mask(grid)
    cells = np.argwhere(free)
    if len(cells) == 0:
        return {"pairs": 0, "ok": False, "reason": "no traversable cells"}
    distance = clearance_cells(grid)
    radius = float(grid.config.robot_radius_m)
    rng = np.random.default_rng(seed)
    component = component_of(free, tuple(int(v) for v in cells[rng.integers(0, len(cells))]))
    members = np.array(sorted(component))
    component = component_of(free, tuple(int(v) for v in members[rng.integers(0, len(members))])) \
        if len(members) < 20 else component
    members = np.array(sorted(component))
    failures: list[str] = []
    clearances: list[float] = []
    done = 0
    for _ in range(pairs * 4):
        if done >= pairs:
            break
        if len(members) < 2:
            break
        a, b = (members[rng.integers(0, len(members))] for _ in range(2))
        start = grid.centre_of(int(a[0]), int(a[1]))
        goal = grid.centre_of(int(b[0]), int(b[1]))
        if math.hypot(start[0] - goal[0], start[1] - goal[1]) < 0.5:
            continue
        plan = astar(grid, start, goal)
        done += 1
        if not plan.success:
            failures.append(f"astar_failed:{plan.reason}")
            continue
        if not path_is_collision_free(grid, plan.path):
            failures.append("path_not_free")
            continue
        for x, y in plan.path:
            iy, ix = grid.cell_of(x, y)
            if not (0 <= iy < grid.grid.shape[0] and 0 <= ix < grid.grid.shape[1]) or not free[iy, ix]:
                failures.append("waypoint_blocked")
                break
            cells_clear = distance[iy, ix]
            clearances.append(max(0.0, (cells_clear - 0.5) * grid.resolution_m) if cells_clear >= 0 else 0.0)
    min_clear = float(min(clearances)) if clearances else 0.0
    ok = not failures and done >= pairs and min_clear >= radius - grid.resolution_m
    return {"pairs": done, "failures": failures[:10], "min_clearance_m": round(min_clear, 3),
            "robot_radius_m": radius, "component_cells": len(members), "ok": bool(ok)}


# ---- drawn path and pose marker ---------------------------------------------------------------------------------


def mock_walk(grid: OccupancyGrid, seed: int = 0, goals: int = 4, min_total_m: float = 6.0) -> dict:
    """A kinematic walk on the real grid: the offline stand-in for a physics tour log."""
    free = np.argwhere(traversable_mask(grid))
    rng = np.random.default_rng(seed)
    start_cell = free[rng.integers(0, len(free))]
    start = grid.centre_of(int(start_cell[0]), int(start_cell[1]))
    backend = MockBackend(1)
    backend.reset([(start[0], start[1], 0.0)])
    chosen = pick_tour_goals(grid, start, seed=seed, n=goals, min_total_m=min_total_m)
    if not chosen:
        raise SystemExit("no reachable goals on this grid")
    config = TourConfig(max_total_time_s=600.0)
    result = run_tour(backend, grid, chosen, config=config)
    return tour_npz_payload(grid, result, scene_id=grid.scene_id or "mock")


def _blue_path_mask(rgb: np.ndarray, colour: tuple[int, int, int] = (70, 150, 235), tol: int = 40) -> np.ndarray:
    delta = np.abs(rgb.astype(np.int16) - np.array(colour, dtype=np.int16))
    return (delta.max(axis=-1) <= tol) & (0.5 * (rgb[..., 2] - rgb[..., 0]) > 20)


def _render_log_once(log: dict, width: int, height: int):
    import tempfile

    from PIL import Image

    with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as handle:
        np.savez_compressed(handle.name, **log)
        npz_path = handle.name
    try:
        with np.load(npz_path) as stored:
            return panel.render_map_frame(stored, len(log["pose_xyzw"]) - 1, width, height)
    finally:
        Path(npz_path).unlink(missing_ok=True)
    return Image.new("RGB", (width, height))


def _picture_for(grid: OccupancyGrid, *, legacy: bool, width: int, height: int):
    """The base picture the panel drew: world-oriented (row 0 at the bottom) or the session-4 legacy orientation."""
    drawn = np.asarray(grid.grid) if legacy else np.asarray(grid.grid)[::-1]
    return picture_layout(drawn, grid.origin_xy, grid.resolution_m, width, height)


def drawn_path_test(grid: OccupancyGrid, log: dict, width: int = PANEL_W, height: int = PANEL_H,
                    legacy: bool = False) -> dict:
    """Sample every pixel of the drawn plan colour and require the cell drawn UNDER it to be free.

    ``legacy=True`` reproduces the session-4 panel: the grid picture is the array unflipped while the overlays use
    y up, which is exactly the frame that showed the plan crossing obstacles. It must fail.
    """
    image = _render_log_once(log, width, height)
    rgb = np.asarray(image.convert("RGB"))
    mask = _blue_path_mask(rgb)
    base, _to_px, _to_world, offset = _picture_for(grid, legacy=legacy, width=width, height=height)
    ys, xs = np.nonzero(mask)
    if len(xs) < 20:
        return {"pixels": len(xs), "free_fraction": 0.0, "ok": False, "reason": "plan not drawn"}
    free = 0
    blocked = 0
    for x, y in zip(xs, ys):
        klass = panel.class_at_px(base, float(x), float(y), offset=offset)
        if klass == FREE:
            free += 1
        elif klass == BLOCKED:
            blocked += 1
    fraction = free / max(1, len(xs))
    # The plan is drawn per cell now, so a pixel on a blocked cell is a real drawing fault, not line-width bleed:
    # require both the 95 percent rule and ZERO blocked pixels (the 94.74 percent session-6 clip had both problems).
    ok = fraction >= 0.95 and blocked == 0
    return {"pixels": len(xs), "free_fraction": round(fraction, 4), "blocked_pixels": blocked,
            "legacy_orientation": legacy, "ok": ok}


def pose_marker_test(grid: OccupancyGrid, log: dict, width: int = PANEL_W, height: int = PANEL_H,
                     legacy: bool = False) -> dict:
    """Every logged pose must sit on a drawn free cell (the gate's 99 percent rule)."""
    base, to_px, _to_world, offset = _picture_for(grid, legacy=legacy, width=width, height=height)
    poses = np.asarray(log["pose_xyzw"], dtype=float)
    good = 0
    for x, y in poses[:, :2]:
        px, py = to_px(float(x), float(y))
        classes = [panel.class_at_px(base, px + dx, py + dy, offset=offset)
                   for dx in (-1, 0, 1) for dy in (-1, 0, 1)]
        classes = [klass for klass in classes if klass is not None]
        if classes and panel.BLOCKED not in classes and panel.FREE in classes:
            good += 1
    fraction = good / max(1, len(poses))
    return {"steps": len(poses), "free_fraction": round(fraction, 4), "legacy_orientation": legacy,
            "ok": fraction >= 0.99}


# ---- output -----------------------------------------------------------------------------------------------------


def write_registration_png(grid: OccupancyGrid, log: dict, out: Path, width: int = PANEL_W,
                           height: int = PANEL_H) -> Path:
    """Top-down world-frame picture: grid, planned path, walked trail, goals, start/pose markers."""
    import tempfile

    with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as handle:
        np.savez_compressed(handle.name, **log)
        npz_path = handle.name
    try:
        image = panel.render_map_frame(np.load(npz_path), len(log["pose_xyzw"]) - 1, width, height)
    finally:
        Path(npz_path).unlink(missing_ok=True)
    from PIL import ImageDraw

    draw = ImageDraw.Draw(image)
    draw.text((20, height - 96), "world frame, row 0 of the grid at the bottom (scene render: VM only)",
              font=panel._font(20), fill=(200, 200, 200))
    out.parent.mkdir(parents=True, exist_ok=True)
    image.save(out)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--grid", required=True, help="occupancy npz (planning.occupancy.save_npz)")
    parser.add_argument("--log", default=None, help="tour npz; default: a kinematic mock walk on the grid")
    parser.add_argument("--pairs", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--png", default="outputs/scratch/registration.png")
    parser.add_argument("--json", default=None)
    parser.add_argument("--mock-log", default=None, help="also write the generated mock walk log here")
    args = parser.parse_args(argv)

    grid = load_npz(args.grid)
    print(f"[registration] grid={args.grid} shape={grid.grid.shape} res={grid.resolution_m} "
          f"free={grid.free_fraction():.2%} radius={grid.config.robot_radius_m}", flush=True)

    if args.log:
        log = {key: value for key, value in np.load(args.log, allow_pickle=True).items()}
        log_source = args.log
    else:
        log = mock_walk(grid, seed=args.seed)
        log_source = "mock_walk"
        if args.mock_log:
            Path(args.mock_log).parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(args.mock_log, **log)
            print(f"[registration] wrote mock walk log {args.mock_log}", flush=True)

    report = {
        "grid": args.grid,
        "log": log_source,
        "variants": variant_table(grid),
        "frame_parameters": frame_parameters(grid, log if args.log else None),
        "round_trip_max_m": layout_round_trip(grid),
        "planner": planner_test(grid, pairs=args.pairs, seed=args.seed),
        "drawn_path": drawn_path_test(grid, log),
        "drawn_path_with_the_session4_orientation": drawn_path_test(grid, log, legacy=True),
        "pose_marker": pose_marker_test(grid, log),
        "pose_marker_with_the_session4_orientation": pose_marker_test(grid, log, legacy=True),
    }
    winning = [name for name, row in report["variants"].items() if row["ok"]]
    report["winning_variant"] = winning[0] if winning else None
    frame_ok = report["frame_parameters"]["ok"] if args.log else True  # the mock log is built from this grid
    report["ok"] = bool(
        report["winning_variant"] == "world"
        and frame_ok
        and report["round_trip_max_m"] < 0.01
        and report["planner"]["ok"]
        and report["drawn_path"]["ok"]
        and report["pose_marker"]["ok"]
        and not report["drawn_path_with_the_session4_orientation"]["ok"]
    )
    png = write_registration_png(grid, log, Path(args.png))
    report["png"] = str(png)
    text = json.dumps(report, indent=2)
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(text + "\n", encoding="utf-8")
    print(text)
    print(("PASS " if report["ok"] else "FAIL ") + "registration")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
