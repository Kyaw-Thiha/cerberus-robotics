"""Plain-Python value types shared by every planning level. No ROS2, no Isaac."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np


def wrap_angle(a: float) -> float:
    """Wrap to (-pi, pi]."""
    return math.atan2(math.sin(a), math.cos(a))


@dataclass(frozen=True)
class Pose2D:
    x: float
    y: float
    yaw: float

    @property
    def xy(self) -> tuple[float, float]:
        return (self.x, self.y)


@dataclass(frozen=True)
class Cmd:
    """Body-frame velocity command. ``vx`` forward, ``vy`` left, ``wz`` yaw rate."""

    vx: float = 0.0
    vy: float = 0.0
    wz: float = 0.0

    def is_zero(self) -> bool:
        return self.vx == 0.0 and self.vy == 0.0 and self.wz == 0.0


@dataclass(frozen=True)
class Footprint:
    """Oriented rectangle centred on the base origin (stowed arm included in the measured extent)."""

    length_m: float
    width_m: float

    def __post_init__(self) -> None:
        if self.length_m <= 0 or self.width_m <= 0:
            raise ValueError("footprint extents must be positive")

    @property
    def circumscribed_radius_m(self) -> float:
        return 0.5 * math.hypot(self.length_m, self.width_m)

    def corners(self, pose: Pose2D) -> np.ndarray:
        hl, hw = 0.5 * self.length_m, 0.5 * self.width_m
        local = np.array([[hl, hw], [hl, -hw], [-hl, -hw], [-hl, hw]])
        c, s = math.cos(pose.yaw), math.sin(pose.yaw)
        rot = np.array([[c, -s], [s, c]])
        return local @ rot.T + np.array([pose.x, pose.y])


@dataclass(frozen=True)
class Door:
    """A doorway: ``center`` on the door line, ``normal`` the unit direction of travel through it."""

    id: str
    center: tuple[float, float]
    normal: tuple[float, float]
    width_m: float

    def __post_init__(self) -> None:
        n = math.hypot(*self.normal)
        if n < 1e-9:
            raise ValueError("door normal must be non-zero")
        object.__setattr__(self, "normal", (self.normal[0] / n, self.normal[1] / n))

    @property
    def axis_yaw(self) -> float:
        """Heading of the normal in (-pi, pi]; the opposite direction is axis_yaw + pi."""
        return math.atan2(self.normal[1], self.normal[0])


@dataclass(frozen=True)
class GridMap:
    """Boolean occupancy grid. ``occupied[iy, ix]``; ``origin_xy`` is the lower-left corner of cell (0, 0)."""

    occupied: np.ndarray
    origin_xy: tuple[float, float]
    resolution_m: float
    label: str = "ground_truth"  # map source label, carried into every report

    def __post_init__(self) -> None:
        object.__setattr__(self, "occupied", np.asarray(self.occupied, dtype=bool))

    @property
    def shape(self) -> tuple[int, int]:
        return self.occupied.shape

    def cell_of(self, x: float, y: float) -> tuple[int, int]:
        return (int(math.floor((y - self.origin_xy[1]) / self.resolution_m)),
                int(math.floor((x - self.origin_xy[0]) / self.resolution_m)))

    def centre_of(self, iy: int, ix: int) -> tuple[float, float]:
        return (self.origin_xy[0] + (ix + 0.5) * self.resolution_m,
                self.origin_xy[1] + (iy + 0.5) * self.resolution_m)

    def inside(self, iy: int, ix: int) -> bool:
        return 0 <= iy < self.shape[0] and 0 <= ix < self.shape[1]

    def is_occupied_xy(self, x: float, y: float) -> bool:
        iy, ix = self.cell_of(x, y)
        return (not self.inside(iy, ix)) or bool(self.occupied[iy, ix])

    @classmethod
    def from_occupancy(cls, occ: Any, *, unknown_blocked: bool = True, label: str = "ground_truth") -> GridMap:
        """Un-inflated view of ``planning.occupancy.OccupancyGrid`` (inflation is the planner's job)."""
        g = np.asarray(occ.grid)
        blocked = (g == 1) | ((g == -1) if unknown_blocked else False)
        return cls(blocked, tuple(occ.origin_xy), float(occ.resolution_m), label)


@dataclass(frozen=True)
class RoutePose:
    pose: Pose2D
    rotate_here: bool = False   # turn in place at this pose to the next pose's heading
    stop_here: bool = False     # hard stop before continuing
    door_segment: str = ""      # door id when inside a door template zone


@dataclass(frozen=True)
class Route:
    poses: tuple[RoutePose, ...]
    meta: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.poses)

    @property
    def length_m(self) -> float:
        return float(sum(math.dist(a.pose.xy, b.pose.xy) for a, b in zip(self.poses, self.poses[1:])))

    @property
    def goal(self) -> Pose2D:
        return self.poses[-1].pose


@dataclass
class PlanResult:
    success: bool
    route: Route | None = None
    reason: str = ""
    snapped: list[str] = field(default_factory=list)  # logged start/goal snaps
    planning_time_s: float = 0.0
    expansions: int = 0
