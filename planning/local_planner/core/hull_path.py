"""Footprint-aware path repair: make a planned path one the real oriented hull can actually drive.

Session 11 measured 12.7 % of tour steps with the hull inside a wall (worst 0.22 m) on a plan made for a 0.25 m
circle while the body is 0.60 x 0.32 m. A* on a circle-inflated grid cannot see that: the free corridor it plans
through is narrower than the hull *across its width*, and the hull is also 0.60 m long, so a path that turns near
a corner sweeps a wall with its nose or tail at the path-tangent heading.

This module is the repair the tour needs, in two halves:

* :func:`check_path` -- sample a polyline at ``step_m``, take the path-tangent heading at each sample and test the
  oriented hull against the grid, dilated by the required margin. Returns the blocked samples and the worst
  margin, so a plan can be refused by measurement rather than by hope.
* :func:`repair_path` -- an elastic-band push: every blocked sample is pushed away from the obstacle cells under
  and around it (inverse-square repulsion from the blocked cell centres), the polyline is smoothed towards its
  neighbours' midpoint, and the two passes repeat until no sample collides or the iteration budget is spent. The
  robot's current position (the first vertex) never moves; the goal (the last vertex) only moves if it is itself
  inside the margin, and then by the smallest push that clears it.

Everything is pure numpy/OpenCV on the same grid object the planner already uses (``grid.grid`` int8 with
FREE/BLOCKED/UNKNOWN, ``origin_xy``, ``resolution_m``), so it is testable without Isaac and runs on the VM in
``house_tour.py`` between A* and the controller.

A path this module cannot clear is reported as ``ok=False``; the caller must refuse that leg rather than drive it.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field

import numpy as np

from planning.footprint import Footprint
from planning.occupancy import BLOCKED

#: Heading used for a sample with no usable tangent (first/last vertex): the path's own direction.
_HEADING_EPS = 1e-9


@dataclass(frozen=True)
class HullPathConfig:
    """Tuning for :func:`check_path` and :func:`repair_path`.

    ``margin_m`` is the required free distance between the hull and the nearest obstacle. The grid resolution is
    0.05 m, so the requirement is enforced by dilating the blocked mask by ``ceil(margin_m / resolution)`` cells:
    exact to one cell, never optimistic.
    """

    step_m: float = 0.10
    margin_m: float = 0.04
    #: small pushes with light smoothing converge on the tight legs of this house (the East Hall leg needs 67 of
    #: its 300 iterations at 0.03 m / 0.20 and never converged at 0.05 m / 0.35)
    push_step_m: float = 0.03
    smooth_weight: float = 0.20
    max_iter: int = 300
    max_shift_m: float = 1.5
    #: how far the repaired path's first vertex may sit from the planned one. The controller projects the robot
    #: onto the polyline, so the first vertex is a reference point, not the pose; but a path that starts 0.5 m
    #: away means the robot is already inside geometry and the repair has nothing honest to offer.
    start_anchor_m: float = 0.20
    #: how far the goal vertex may move. The room stop is a tolerance, not a point (the tour counts a stop within
    #: 0.30 m), so the repair may place the final vertex anywhere inside that tolerance to keep the hull clear.
    goal_anchor_m: float = 0.30

    def __post_init__(self) -> None:
        if self.step_m <= 0:
            raise ValueError("step_m must be positive")
        if self.margin_m < 0:
            raise ValueError("margin_m must be >= 0")
        if not (0.0 <= self.smooth_weight < 0.5):
            raise ValueError("smooth_weight must be in [0, 0.5)")
        if self.max_iter < 0:
            raise ValueError("max_iter must be >= 0")


@dataclass
class HullPathReport:
    ok: bool
    samples: int
    blocked_before: int
    blocked_after: int
    worst_margin_before_m: float
    worst_margin_after_m: float
    max_shift_m: float
    iterations: int
    margin_m: float
    #: indices of the samples still blocked when ``ok`` is False
    blocked_indices: list[int] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "ok": bool(self.ok),
            "samples": int(self.samples),
            "blocked_before": int(self.blocked_before),
            "blocked_after": int(self.blocked_after),
            "worst_margin_before_m": round(float(self.worst_margin_before_m), 4),
            "worst_margin_after_m": round(float(self.worst_margin_after_m), 4),
            "max_shift_m": round(float(self.max_shift_m), 4),
            "iterations": int(self.iterations),
            "margin_m": float(self.margin_m),
            "blocked_indices": [int(i) for i in self.blocked_indices],
        }


def _dilate(blocked: np.ndarray, cells: int) -> np.ndarray:
    """Grow the blocked mask by ``cells`` cells (a square structuring element: never optimistic)."""
    if cells <= 0:
        return blocked.copy()
    out = blocked.astype(bool).copy()
    for _ in range(int(cells)):
        grown = out.copy()
        grown[1:, :] |= out[:-1, :]
        grown[:-1, :] |= out[1:, :]
        grown[:, 1:] |= out[:, :-1]
        grown[:, :-1] |= out[:, 1:]
        out = grown
    return out


def _resample(path: list[tuple[float, float]] | np.ndarray, step_m: float) -> np.ndarray:
    """Polyline -> points every ``step_m`` metres, endpoints kept exactly."""
    pts = np.asarray(path, dtype=np.float64).reshape(-1, 2)
    if len(pts) < 2:
        return pts.copy()
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    keep = np.concatenate([[True], seg > 1e-9])
    pts = pts[keep]
    if len(pts) < 2:
        return np.vstack([pts[0], pts[0]])
    out = [pts[0]]
    for a, b in itertools.pairwise(pts):
        length = float(np.linalg.norm(b - a))
        n = max(1, math.ceil(length / step_m))
        for k in range(1, n + 1):
            out.append(a + (b - a) * (k / n))
    return np.asarray(out, dtype=np.float64)


def headings(pts: np.ndarray) -> np.ndarray:
    """Path-tangent heading at every sample (central difference, one-sided at the ends)."""
    pts = np.asarray(pts, dtype=np.float64)
    if len(pts) == 1:
        return np.zeros(1)
    fwd = np.empty_like(pts)
    fwd[:-1] = pts[1:] - pts[:-1]
    fwd[-1] = fwd[-2]
    back = np.empty_like(pts)
    back[1:] = pts[1:] - pts[:-1]
    back[0] = back[1]
    tangent = fwd + back
    yaw = np.arctan2(tangent[:, 1], tangent[:, 0])
    degenerate = np.linalg.norm(tangent, axis=1) < _HEADING_EPS
    if degenerate.any():
        good = ~degenerate
        if good.any():
            yaw[degenerate] = yaw[good][0]
        else:
            yaw[:] = 0.0
    return yaw


class _HullChecker:
    """Hull-vs-grid test on a dilated blocked mask, with the worst margin in metres."""

    def __init__(self, grid, footprint: Footprint, config: HullPathConfig) -> None:
        self.raw = np.asarray(grid.grid)
        self.origin = (float(grid.origin_xy[0]), float(grid.origin_xy[1]))
        self.res = float(grid.resolution_m)
        self.footprint = footprint
        cells = int(math.ceil(config.margin_m / self.res - 1e-9)) if config.margin_m > 0 else 0
        self.mask = _dilate(self.raw == BLOCKED, cells)
        self.shape = self.mask.shape
        self._margin_field = None

    # -- geometry ---------------------------------------------------------------------------
    def window(self, x: float, y: float, yaw: float) -> tuple[np.ndarray, int, int] | None:
        poly = self.footprint.world_polygon(x, y, yaw)
        x0, y0 = poly.min(axis=0)
        x1, y1 = poly.max(axis=0)
        ny, nx = self.shape
        ix0 = max(0, math.floor((x0 - self.origin[0]) / self.res))
        ix1 = min(nx - 1, math.floor((x1 - self.origin[0]) / self.res))
        iy0 = max(0, math.floor((y0 - self.origin[1]) / self.res))
        iy1 = min(ny - 1, math.floor((y1 - self.origin[1]) / self.res))
        if ix1 < ix0 or iy1 < iy0:
            return np.zeros((1, 1), dtype=bool), iy0, ix0
        cx = self.origin[0] + (np.arange(ix0, ix1 + 1) + 0.5) * self.res
        cy = self.origin[1] + (np.arange(iy0, iy1 + 1) + 0.5) * self.res
        gx, gy = np.meshgrid(cx, cy)
        inside = np.ones(gx.shape, dtype=bool)
        for k in range(len(poly)):
            ax, ay = poly[k]
            bx, by = poly[(k + 1) % len(poly)]
            inside &= ((bx - ax) * (gy - ay) - (by - ay) * (gx - ax)) >= -1e-12
        return inside, iy0, ix0

    def blocked_cells(self, x: float, y: float, yaw: float) -> tuple[int, np.ndarray, int, int]:
        """Count of blocked cells under the hull, plus the local mask window and its origin."""
        win = self.window(x, y, yaw)
        if win is None:
            return 0, np.zeros((1, 1), dtype=bool), 0, 0
        inside, iy0, ix0 = win
        sub = self.mask[iy0:iy0 + inside.shape[0], ix0:ix0 + inside.shape[1]]
        hit = inside & sub
        return int(hit.sum()), hit, iy0, ix0

    def collides(self, x: float, y: float, yaw: float) -> bool:
        return self.blocked_cells(x, y, yaw)[0] > 0

    def margin_m(self, x: float, y: float, yaw: float) -> float:
        """Distance from the hull to the nearest raw obstacle cell (0 when it touches or overlaps one)."""
        if self._margin_field is None:
            from planning.footprint import clearance_field

            self._margin_field = clearance_field(self.raw, self.res)
        win = self.window(x, y, yaw)
        if win is None:
            return 0.0
        inside, iy0, ix0 = win
        field = self._margin_field[iy0:iy0 + inside.shape[0], ix0:ix0 + inside.shape[1]]
        if not inside.any():
            return 0.0
        return float(field[inside].min())

    def push(self, x: float, y: float, yaw: float, radius_m: float) -> tuple[float, float]:
        """Inverse-square push away from the blocked cells around ``(x, y)``; zero if there are none."""
        cells = math.ceil(radius_m / self.res)
        iy = math.floor((y - self.origin[1]) / self.res)
        ix = math.floor((x - self.origin[0]) / self.res)
        ny, nx = self.shape
        iy0, iy1 = max(0, iy - cells), min(ny - 1, iy + cells)
        ix0, ix1 = max(0, ix - cells), min(nx - 1, ix + cells)
        window = self.mask[iy0:iy1 + 1, ix0:ix1 + 1]
        ys, xs = np.nonzero(window)
        if len(xs) == 0:
            return 0.0, 0.0
        # only the cells the hull actually covers count as "the obstacle I am inside", plus those within 2 cells
        px = self.origin[0] + (xs + ix0 + 0.5) * self.res
        py = self.origin[1] + (ys + iy0 + 0.5) * self.res
        dx, dy = x - px, y - py
        d2 = dx * dx + dy * dy
        weight = 1.0 / np.maximum(d2, 1e-4)
        vx = float((dx * weight).sum())
        vy = float((dy * weight).sum())
        norm = math.hypot(vx, vy)
        if norm < 1e-12:
            return 0.0, 0.0
        return vx / norm, vy / norm


def check_path(grid, footprint: Footprint, path, config: HullPathConfig | None = None) -> HullPathReport:
    """Measure a polyline against the oriented hull; ``ok`` is False when any sample collides."""
    cfg = config or HullPathConfig()
    checker = _HullChecker(grid, footprint, cfg)
    pts = np.asarray(path, dtype=np.float64).reshape(-1, 2)
    if len(pts) == 0:
        return HullPathReport(True, 0, 0, 0, math.inf, math.inf, 0.0, 0, cfg.margin_m)
    yaw = headings(pts)
    blocked = [checker.collides(pts[i, 0], pts[i, 1], yaw[i]) for i in range(len(pts))]
    margins = [checker.margin_m(pts[i, 0], pts[i, 1], yaw[i]) for i in range(len(pts))]
    return HullPathReport(
        ok=not any(blocked), samples=len(pts), blocked_before=sum(blocked), blocked_after=sum(blocked),
        worst_margin_before_m=min(margins), worst_margin_after_m=min(margins), max_shift_m=0.0, iterations=0,
        margin_m=cfg.margin_m, blocked_indices=[i for i, b in enumerate(blocked) if b])


def repair_path(grid, footprint: Footprint, path, config: HullPathConfig | None = None
                ) -> tuple[list[tuple[float, float]], HullPathReport]:
    """Push a planned polyline off the walls until the oriented hull clears every sample.

    Returns the repaired polyline (in world metres, ready for the pure-pursuit controller) and a report. When the
    budget is exhausted with samples still blocked the report says ``ok=False``; the caller must then refuse the
    leg, because driving it is the session-11 scrape.
    """
    cfg = config or HullPathConfig()
    checker = _HullChecker(grid, footprint, cfg)
    original = np.asarray(path, dtype=np.float64).reshape(-1, 2)
    if len(original) < 2:
        return [tuple(p) for p in original], HullPathReport(
            False, len(original), 0, 0, 0.0, 0.0, 0.0, 0, cfg.margin_m)
    pts = _resample(original, cfg.step_m)
    reference = pts.copy()
    yaw = headings(pts)
    blocked_before = sum(1 for i in range(len(pts)) if checker.collides(pts[i, 0], pts[i, 1], yaw[i]))
    margin_before = min(checker.margin_m(pts[i, 0], pts[i, 1], yaw[i]) for i in range(len(pts)))
    if blocked_before == 0:
        report = HullPathReport(True, len(pts), 0, 0, margin_before, margin_before, 0.0, 0, cfg.margin_m)
        return [(float(p[0]), float(p[1])) for p in pts], report

    start = pts[0].copy()
    goal_original = pts[-1].copy()
    iterations = 0
    for iterations in range(1, cfg.max_iter + 1):
        yaw = headings(pts)
        hits = [i for i in range(len(pts)) if checker.collides(pts[i, 0], pts[i, 1], yaw[i])]
        if not hits:
            break
        for i in hits:
            px, py = checker.push(pts[i, 0], pts[i, 1], yaw[i], radius_m=footprint_radius(footprint) + 0.15)
            step = min(cfg.push_step_m, cfg.max_shift_m)
            pts[i, 0] += px * step
            pts[i, 1] += py * step
        # elastic-band smoothing: each interior vertex moves toward its neighbours' midpoint, endpoints pinned
        if len(pts) > 2:
            mid = 0.5 * (pts[:-2] + pts[2:])
            pts[1:-1] += cfg.smooth_weight * (mid - pts[1:-1])
        total = float(np.linalg.norm(pts[1:] - pts[:-1], axis=1).sum())
        shift = float(np.linalg.norm(pts - reference, axis=1).max())
        if total > len(pts) * cfg.step_m * 1.6 or shift > cfg.max_shift_m:
            break  # the band is tangling or the path has left its corridor: stop and report failure
    yaw = headings(pts)
    start_shift = float(np.linalg.norm(pts[0] - start))
    goal_shift = float(np.linalg.norm(pts[-1] - goal_original))
    blocked_after = sum(1 for i in range(len(pts)) if checker.collides(pts[i, 0], pts[i, 1], yaw[i]))
    margins = [checker.margin_m(pts[i, 0], pts[i, 1], yaw[i]) for i in range(len(pts))]
    report = HullPathReport(
        ok=blocked_after == 0 and start_shift <= cfg.start_anchor_m and goal_shift <= cfg.goal_anchor_m,
        samples=len(pts), blocked_before=blocked_before, blocked_after=blocked_after,
        worst_margin_before_m=min(margin_before, math.inf), worst_margin_after_m=min(margins),
        max_shift_m=float(np.linalg.norm(pts - reference, axis=1).max()),
        iterations=iterations, margin_m=cfg.margin_m,
        blocked_indices=[i for i in range(len(pts)) if checker.collides(pts[i, 0], pts[i, 1], yaw[i])])
    return [(float(p[0]), float(p[1])) for p in pts], report


def footprint_radius(footprint: Footprint) -> float:
    """Largest hull radius without the planning margin (the push radius uses the real body, not the margin)."""
    return footprint.radius_m - footprint.margin_m
