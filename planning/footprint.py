"""Oriented 2-D footprint of the fused Go2 + ARX5 body, and its overlap with the occupancy grid.

Session 8 shipped a tour where the robot's body crossed a wall. The planner inflated the grid by a circle of
0.25 m while the body is ~0.70 m long, and nothing ever checked the *drawn* pose against the non-inflated grid
with the real footprint, so the circle was never wrong in a way a test could see.

This module is the one definition of "the robot's footprint":

* a convex hull of every rigid body's horizontal extent (the caller supplies the points, in the BASE frame, from
  the scene's own USD bounding boxes at the stowed pose -- see ``scripts/host/footprint_probe.py``);
* :meth:`Footprint.radius_m` = the largest hull radius plus the planning margin (0.10 m), the single number the
  grid inflation uses;
* :meth:`Footprint.overlap` = the cells a pose at ``(x, y, yaw)`` covers, and which of them are blocked.

Pure numpy + OpenCV rasterisation; no Isaac, no pxr, so the audit runs on recorded tours anywhere.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

#: Planning margin added to the true footprint radius (handoff: "max half-extent of body + stowed arm + 0.10 m").
DEFAULT_MARGIN_M = 0.10


def convex_hull(points: np.ndarray) -> np.ndarray:
    """Convex hull of ``points`` (N,2) as a counter-clockwise vertex loop (Andrew's monotone chain)."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(pts) < 3:
        raise ValueError("a footprint needs at least three points")
    pts = np.unique(pts, axis=0)
    if len(pts) < 3:
        raise ValueError("a footprint needs at least three distinct points")
    pts = pts[np.lexsort((pts[:, 1], pts[:, 0]))]

    def cross(o, a, b) -> float:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[np.ndarray] = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper: list[np.ndarray] = []
    for p in pts[::-1]:
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    hull = np.array(lower[:-1] + upper[:-1])
    if len(hull) < 3:
        raise ValueError("degenerate footprint: the points are collinear")
    return hull


@dataclass(frozen=True)
class FootprintOverlap:
    covered_cells: int
    blocked_cells: int
    area_m2: float
    blocked_area_m2: float

    @property
    def penetrates(self) -> bool:
        return self.blocked_cells > 0


@dataclass(frozen=True)
class Footprint:
    """Convex hull of the robot's horizontal extent, in the base frame (metres)."""

    hull: np.ndarray
    margin_m: float = DEFAULT_MARGIN_M

    def __post_init__(self) -> None:
        hull = np.asarray(self.hull, dtype=np.float64)
        if hull.ndim != 2 or hull.shape[1] != 2 or len(hull) < 3:
            raise ValueError(f"hull must be (N,2) with N>=3, got {hull.shape}")
        if self.margin_m < 0:
            raise ValueError("margin_m must be >= 0")
        object.__setattr__(self, "hull", hull)

    # -- construction ---------------------------------------------------------------------------
    @classmethod
    def from_points(cls, points: np.ndarray, *, margin_m: float = DEFAULT_MARGIN_M) -> Footprint:
        return cls(convex_hull(points), margin_m=margin_m)

    @classmethod
    def from_json(cls, data: dict) -> Footprint:
        return cls(np.asarray(data["hull"], dtype=np.float64), float(data.get("margin_m", DEFAULT_MARGIN_M)))

    def to_dict(self) -> dict:
        return {"hull": self.hull.tolist(), "margin_m": self.margin_m}

    # -- geometry -------------------------------------------------------------------------------
    @property
    def radius_m(self) -> float:
        """Largest distance from the base origin to any hull vertex, plus the planning margin."""
        return float(np.linalg.norm(self.hull, axis=1).max()) + self.margin_m

    def world_polygon(self, x: float, y: float, yaw: float) -> np.ndarray:
        c, s = np.cos(yaw), np.sin(yaw)
        rot = np.array([[c, -s], [s, c]])
        return self.hull @ rot.T + np.array([x, y])

    def overlap(
        self,
        grid: np.ndarray,
        origin_xy: tuple[float, float],
        resolution_m: float,
        x: float,
        y: float,
        yaw: float,
        *,
        blocked_value: int = 1,
    ) -> FootprintOverlap:
        """Cells covered by the pose and which of them are ``blocked_value`` in the NON-inflated grid."""
        poly = self.world_polygon(x, y, yaw)
        # a cell is covered when its CENTRE is inside the hull (the same convention the grid uses everywhere)
        signed = float(np.sum(poly[:, 0] * np.roll(poly[:, 1], -1) - np.roll(poly[:, 0], -1) * poly[:, 1]))
        if signed < 0:
            poly = poly[::-1]
        x0, y0 = poly.min(axis=0)
        x1, y1 = poly.max(axis=0)
        ny, nx = grid.shape
        ix0 = max(0, int(np.floor((x0 - origin_xy[0]) / resolution_m)))
        ix1 = min(nx - 1, int(np.floor((x1 - origin_xy[0]) / resolution_m)))
        iy0 = max(0, int(np.floor((y0 - origin_xy[1]) / resolution_m)))
        iy1 = min(ny - 1, int(np.floor((y1 - origin_xy[1]) / resolution_m)))
        if ix1 < ix0 or iy1 < iy0:
            return FootprintOverlap(0, 0, 0.0, 0.0)
        cx = origin_xy[0] + (np.arange(ix0, ix1 + 1) + 0.5) * resolution_m
        cy = origin_xy[1] + (np.arange(iy0, iy1 + 1) + 0.5) * resolution_m
        grid_x, grid_y = np.meshgrid(cx, cy)
        covered = np.ones(grid_x.shape, dtype=bool)
        for k in range(len(poly)):
            ax, ay = poly[k]
            bx, by = poly[(k + 1) % len(poly)]
            covered &= ((bx - ax) * (grid_y - ay) - (by - ay) * (grid_x - ax)) >= -1e-12
        window = grid[iy0:iy1 + 1, ix0:ix1 + 1]
        hit = covered & (window == blocked_value)
        return FootprintOverlap(
            covered_cells=int(covered.sum()),
            blocked_cells=int(hit.sum()),
            area_m2=float(covered.sum()) * resolution_m * resolution_m,
            blocked_area_m2=float(hit.sum()) * resolution_m * resolution_m,
        )


def blocked_distance_transform(grid: np.ndarray, resolution_m: float) -> np.ndarray:
    """For every cell, the distance (metres) to the nearest FREE cell; 0 on free cells.

    This is the penetration depth of a blocked cell that the footprint covers: how far inside the obstacle the
    footprint reaches. It is also the clearance the safety limiter uses (distance to the nearest obstacle) once
    inverted -- see :func:`clearance_field`.
    """
    import cv2

    blocked = (grid != 0).astype(np.uint8)
    if not blocked.any():
        return np.zeros(grid.shape, dtype=np.float64)
    # distanceTransform: every 1-pixel gets its distance to the nearest 0-pixel, i.e. blocked -> nearest free
    dist = cv2.distanceTransform(blocked, cv2.DIST_L2, 5) * float(resolution_m)
    return np.where(blocked.astype(bool), dist, 0.0)


def clearance_field(grid: np.ndarray, resolution_m: float) -> np.ndarray:
    """Distance (metres) from every free cell to the nearest non-free cell (0 elsewhere)."""
    import cv2

    free = (grid == 0).astype(np.uint8)
    dist = cv2.distanceTransform(free, cv2.DIST_L2, 5) * float(resolution_m)
    return np.where(free.astype(bool), dist, 0.0)
