"""Measurable properties of an occupancy grid: aisles, open areas, sight-lines, where a body of a given size fits.

Why this is a module and not a script: three consumers need the same numbers -- the scene screen
(``scripts/host/screen_scenes.py``, which picked the session-16 commercial scenes), the scene compiler's ``occupancy``
stage (which writes them into ``occupancy.meta.yaml``) and the catalogue builder (which tabulates them over all 99
scenes). One implementation, one definition, so a catalogue number and a screening number cannot disagree.

Pure numpy + OpenCV. No USD, no simulator, so it is testable on a synthetic grid.

Every function returns a plain number or dict: these values end up in a CSV that people compare across sessions, so
they must not depend on a caller's grid conventions beyond ``resolution_m`` and the free/blocked encoding
(``grid == 0`` is free, anything else is not -- the same convention as ``planning.occupancy`` and ``GridMap``).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

FREE = 0
SIGHTLINE_DIRECTIONS = 16
MIN_AREA_M2 = 5.0


def free_mask(grid: Any) -> np.ndarray:
    """Boolean free mask from a grid array or an object with a ``grid`` attribute."""
    arr = np.asarray(getattr(grid, "grid", grid))
    return arr == FREE


def connected_areas(free: np.ndarray, resolution_m: float) -> list[float]:
    """Areas (m^2) of the free 4-connected components, largest first."""
    import cv2

    count, _labels, stats, _ = cv2.connectedComponentsWithStats(free.astype(np.uint8), connectivity=4)
    areas = [int(stats[idx, cv2.CC_STAT_AREA]) * resolution_m * resolution_m for idx in range(1, count)]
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


def grid_metrics(grid: Any, resolution_m: float, *, min_area_m2: float = MIN_AREA_M2) -> dict[str, Any]:
    """Free fraction, aisle widths, connected areas >= ``min_area_m2``, open span, longest sight-line."""
    from planning.footprint import clearance_field

    free = free_mask(grid)
    clearance = clearance_field(np.asarray(getattr(grid, "grid", grid)), resolution_m)
    widths = 2.0 * clearance[free]
    areas = connected_areas(free, resolution_m)
    line, axis = sightline(free, resolution_m)
    return {
        "free_fraction": round(float(free.sum() / max(free.size, 1)), 4),
        "resolution_m": float(resolution_m),
        "shape": [int(free.shape[0]), int(free.shape[1])],
        "extent_xy_m": [round(float(free.shape[1] * resolution_m), 2), round(float(free.shape[0] * resolution_m), 2)],
        "free_area_m2": round(float(free.sum()) * resolution_m * resolution_m, 2),
        "aisle_p50_m": round(float(np.percentile(widths, 50)), 3) if widths.size else 0.0,
        "aisle_p90_m": round(float(np.percentile(widths, 90)), 3) if widths.size else 0.0,
        "open_span_m": round(float(2.0 * clearance.max()), 2) if clearance.size else 0.0,
        "areas_ge_min_m2": [round(a, 1) for a in areas if a >= min_area_m2],
        "n_areas_ge_min": int(sum(1 for a in areas if a >= min_area_m2)),
        "largest_area_m2": round(areas[0], 1) if areas else 0.0,
        "n_components": len(areas),
        "sightline_max_m": round(line, 2),
        "sightline_axis_deg": axis,
    }


def pick_spawns(grid: Any, resolution_m: float, *, count: int = 3, separation_m: float = 2.0) -> list[dict[str, Any]]:
    """Up to ``count`` free cells with the largest clearance, at least ``separation_m`` apart, best first."""
    from planning.footprint import clearance_field

    arr = np.asarray(getattr(grid, "grid", grid))
    clearance = clearance_field(arr, resolution_m)
    picked: list[dict[str, Any]] = []
    for flat in np.argsort(clearance.ravel())[::-1]:
        iy, ix = np.unravel_index(int(flat), arr.shape)
        if clearance[iy, ix] <= 0.0:
            break
        x = float(getattr(grid, "origin_xy", (0.0, 0.0))[0] + (ix + 0.5) * resolution_m)
        y = float(getattr(grid, "origin_xy", (0.0, 0.0))[1] + (iy + 0.5) * resolution_m)
        if all(math.hypot(x - p["x"], y - p["y"]) >= separation_m for p in picked):
            picked.append({"x": round(x, 3), "y": round(y, 3),
                           "clearance_m": round(float(clearance[iy, ix]), 3)})
        if len(picked) >= count:
            break
    return picked


def footprint_feasible(grid: Any, resolution_m: float, radius_m: float) -> dict[str, Any]:
    """Where a disc of ``radius_m`` fits: its area, its share of free space, and whether that is enough to stand in.

    This is the footprint-feasible area of the compiler's ``validate`` stage: a cell whose clearance is at least the
    body's circumscribed radius can hold the robot at any heading, which is the condition the planner's inflation
    approximates with one number.
    """
    from planning.footprint import clearance_field

    arr = np.asarray(getattr(grid, "grid", grid))
    free = arr == FREE
    clearance = clearance_field(arr, resolution_m)
    fits = free & (clearance >= radius_m)
    cell = resolution_m * resolution_m
    free_area = float(free.sum()) * cell
    return {
        "radius_m": round(float(radius_m), 3),
        "feasible_area_m2": round(float(fits.sum()) * cell, 2),
        "feasible_share": round(float(fits.sum() / max(int(free.sum()), 1)), 4),
        "free_area_m2": round(free_area, 2),
    }


def grid_agreement(a: Any, b: Any, *, tolerance_cells: int = 1) -> dict[str, Any]:
    """Cell-wise agreement of two grids on the SAME frame (shapes must match).

    Reports blocked-cell recall/precision from ``a`` (the reference) to ``b`` (the filtered grid): "does the filtered
    geometry still block what the full geometry blocks". Session 16 rejected a valid scene with one whole-scene IoU of
    0.98; this splits that single number into the two questions that matter (missed obstacles vs extra blocking) and
    the compiler's validate gate uses the *recall* of blocked cells, because missing an obstacle is the dangerous error.

    ``tolerance_cells`` exists because a rasterised comparison at 5 cm has a sub-cell phase problem that is not a
    geometry loss: a surface lying EXACTLY on a cell boundary lands on one side or the other depending on the last bit
    of its coordinate (measured: a table edge at y = 2.30 m rasterises into cell 46 through one code path and cell 47
    through another, because (2.3 + 0.05) / 0.05 is 46.99999999999999 in one and 47.00000000000001 in the other). With
    ``tolerance_cells = 1`` a reference blocked cell counts as matched when the other grid blocks any cell within that
    many cells, so the number reports *lost surfaces* (a wall that disappeared is many cells wide) rather than *phase*.
    The exact, untolerated recall is reported alongside as ``blocked_recall``.
    """
    import cv2

    ga = np.asarray(getattr(a, "grid", a))
    gb = np.asarray(getattr(b, "grid", b))
    if ga.shape != gb.shape:
        raise ValueError(f"grids are on different frames: {ga.shape} vs {gb.shape}")
    known = (ga != -1) & (gb != -1)
    ba = ((ga == 1) & known).astype(np.uint8)
    bb = ((gb == 1) & known).astype(np.uint8)
    missed = int((ba.astype(bool) & ~bb.astype(bool)).sum())
    extra = int((bb.astype(bool) & ~ba.astype(bool)).sum())
    blocked_a = int(ba.sum())
    if tolerance_cells > 0:
        k = 2 * int(tolerance_cells) + 1
        kernel = np.ones((k, k), np.uint8)
        bb_grown = cv2.dilate(bb, kernel, iterations=1).astype(bool)
        ba_grown = cv2.dilate(ba, kernel, iterations=1).astype(bool)
        recall_tol = float((ba.astype(bool) & bb_grown).sum() / max(blocked_a, 1))
        precision_tol = float((bb.astype(bool) & ba_grown).sum() / max(int(bb.sum()), 1))
        missed_tol = int((ba.astype(bool) & ~bb_grown).sum())
    else:
        recall_tol = precision_tol = float("nan")
        missed_tol = missed
    return {
        "tolerance_cells": int(tolerance_cells),
        "cells_compared": int(known.sum()),
        "same_label_fraction": round(float(((ga == gb) & known).sum() / max(int(known.sum()), 1)), 5),
        "blocked_reference_cells": blocked_a,
        "blocked_recall": round(float((ba.astype(bool) & bb.astype(bool)).sum() / max(blocked_a, 1)), 5),
        "blocked_precision": round(float((ba.astype(bool) & bb.astype(bool)).sum() / max(int(bb.sum()), 1)), 5),
        "blocked_recall_tol": round(recall_tol, 5),
        "blocked_precision_tol": round(precision_tol, 5),
        "missed_blocked_cells": missed,
        "missed_blocked_cells_tol": missed_tol,
        "extra_blocked_cells": extra,
        "free_fraction_reference": round(float(((ga == 0) & (ga != -1)).sum() / max(int((ga != -1).sum()), 1)), 5),
        "free_fraction_other": round(float(((gb == 0) & (gb != -1)).sum() / max(int((gb != -1).sum()), 1)), 5),
    }
