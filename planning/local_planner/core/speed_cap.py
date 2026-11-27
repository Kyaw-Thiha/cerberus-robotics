"""Speed caps for the tour: slow down where clearance is small or the path bends.

Both caps are *upper bounds* on ``vx``; the pure-pursuit controller still decides the direction. The handoff's
requirement is that the commanded speed fall with path curvature and with clearance near corners, so that a body
whose footprint is larger than the old 0.25 m inflation does not arrive at a corner at full speed.

Pure python + numpy; no Isaac.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SpeedCapConfig:
    max_vx: float = 0.8
    min_vx: float = 0.05
    d_slow_m: float = 0.90
    d_stop_m: float = 0.30
    max_lateral_accel_m_s2: float = 1.2
    #: Session 14: JEPLO was trained on step commands and never on planar speeds between 0 and 0.5 m/s, so a
    #: continuously ramped clearance cap feeds it an out-of-distribution command. With ``step_bands`` the clearance
    #: cap is a two-level switch -- ``min_vx`` inside ``d_slow_m``, ``max_vx`` outside -- and never anything between.
    step_bands: bool = False

    def __post_init__(self) -> None:
        if self.max_vx <= 0 or self.min_vx < 0 or self.min_vx > self.max_vx:
            raise ValueError("need 0 <= min_vx <= max_vx")
        if not (0 <= self.d_stop_m < self.d_slow_m):
            raise ValueError("need 0 <= d_stop_m < d_slow_m")
        if self.max_lateral_accel_m_s2 <= 0:
            raise ValueError("max_lateral_accel_m_s2 must be positive")


def clearance_cap(clearance_m: float, config: SpeedCapConfig) -> float:
    """Linear ramp from ``min_vx`` at ``d_stop`` to ``max_vx`` at ``d_slow``."""
    if not math.isfinite(clearance_m):
        return config.max_vx
    if config.step_bands:
        return config.min_vx if clearance_m < config.d_slow_m else config.max_vx
    if clearance_m <= config.d_stop_m:
        return config.min_vx
    if clearance_m >= config.d_slow_m:
        return config.max_vx
    t = (clearance_m - config.d_stop_m) / (config.d_slow_m - config.d_stop_m)
    return config.min_vx + t * (config.max_vx - config.min_vx)


def path_curvature(path: list[tuple[float, float]], start: int, *, window_m: float = 0.6) -> float:
    """Heading change per metre over ``window_m`` of path from vertex ``start`` (1/m)."""
    if start >= len(path) - 1:
        return 0.0
    pts = path[start:]
    acc = 0.0
    i = 0
    while i < len(pts) - 1 and acc < window_m:
        acc += math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1])
        i += 1
    if acc < 1e-6 or i < 1:
        return 0.0
    h0 = math.atan2(pts[1][1] - pts[0][1], pts[1][0] - pts[0][0])
    h1 = math.atan2(pts[i][1] - pts[i - 1][1], pts[i][0] - pts[i - 1][0])
    dh = (h1 - h0 + math.pi) % (2.0 * math.pi) - math.pi
    return abs(dh) / acc


def curvature_cap(curvature_per_m: float, config: SpeedCapConfig) -> float:
    """``sqrt(a_lat / kappa)``: the fastest speed whose lateral acceleration stays under the limit."""
    if curvature_per_m <= 1e-6:
        return config.max_vx
    return min(config.max_vx, math.sqrt(config.max_lateral_accel_m_s2 / curvature_per_m))


def nearest_path_index(path: list[tuple[float, float]], xy: tuple[float, float]) -> int:
    if not path:
        return 0
    arr = np.asarray(path, dtype=np.float64)
    return int(np.argmin(((arr[:, 0] - xy[0]) ** 2 + (arr[:, 1] - xy[1]) ** 2)))


def combined_cap(path: list[tuple[float, float]], xy: tuple[float, float], clearance_m: float,
                 config: SpeedCapConfig) -> dict:
    """The next ``vx`` bound plus the two components, for the tour log."""
    idx = nearest_path_index(path, xy)
    kappa = path_curvature(path, idx)
    c_cap = clearance_cap(clearance_m, config)
    k_cap = curvature_cap(kappa, config)
    return {"cap": min(c_cap, k_cap), "clearance_cap": c_cap, "curvature_cap": k_cap, "curvature": kappa}
