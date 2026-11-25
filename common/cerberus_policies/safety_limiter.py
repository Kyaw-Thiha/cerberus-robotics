"""Local safety limiter between the planner command and the policy: a control-barrier speed cap.

Form (handoff item 1d): ``v_cmd <= alpha * (d - d_min)`` where ``d`` is the distance from the footprint to the
nearest obstacle along the commanded heading. It is the Phase-3 seed: a one-line barrier on the velocity command,
not a new controller. Kept deliberately dumb so its effect is measurable:

* the *direction* of the requested twist is preserved; only its magnitude is scaled;
* yaw rate is left alone (the barrier bounds translation, and this body turns in place to clear corners);
* every activation is returned so the tour log can count them (a silent cap is not evidence).

Pure stdlib for the math; numpy only inside :func:`heading_clearance`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class SafetyLimiterConfig:
    """``alpha`` is 1/s, ``d_min`` metres."""

    alpha: float = 1.2
    d_min: float = 0.20
    max_vx_m_s: float = 0.8
    min_cap_m_s: float = 0.0
    enabled: bool = True

    def __post_init__(self) -> None:
        if not math.isfinite(self.alpha) or self.alpha <= 0:
            raise ValueError("alpha must be a positive finite number")
        if not math.isfinite(self.d_min) or self.d_min < 0:
            raise ValueError("d_min must be a non-negative finite number")
        for name in ("max_vx_m_s", "min_cap_m_s"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be a non-negative finite number")


@dataclass(frozen=True)
class LimitResult:
    command: dict
    cap_m_s: float
    requested_m_s: float
    active: bool
    clearance_m: float


def speed_cap(clearance_m: float, config: SafetyLimiterConfig) -> float:
    """``alpha * (d - d_min)`` floored at ``min_cap_m_s`` and capped at ``max_vx_m_s``."""
    if not math.isfinite(clearance_m) or clearance_m <= config.d_min:
        return config.min_cap_m_s
    return max(config.min_cap_m_s, min(config.max_vx_m_s, config.alpha * (clearance_m - config.d_min)))


def limit_command(command: dict, clearance_m: float, config: SafetyLimiterConfig) -> LimitResult:
    """Scale the translational part of ``command`` so its speed is at most the barrier cap."""
    out = dict(command)
    vx = float(out.get("vx", 0.0))
    vy = float(out.get("vy", 0.0))
    requested = math.hypot(vx, vy)
    cap = speed_cap(clearance_m, config)
    active = False
    if config.enabled and requested > cap and requested > 0:
        scale = cap / requested
        out["vx"] = vx * scale
        out["vy"] = vy * scale
        active = True
    return LimitResult(command=out, cap_m_s=cap, requested_m_s=requested, active=active, clearance_m=clearance_m)


def heading_clearance(
    clearance,
    origin_xy: tuple[float, float],
    x: float,
    y: float,
    heading: float,
    *,
    resolution_m: float,
    max_range_m: float = 2.0,
) -> float:
    """Distance along ``heading`` to the first cell with zero clearance (or the range limit).

    ``clearance`` is a 2-D array in metres per cell; cell ``(iy, ix)`` covers
    ``origin_xy + (ix, iy) * resolution_m``. Marching one cell at a time is exact enough at 5 cm and free at 50 Hz.
    """
    import numpy as np

    arr = np.asarray(clearance, dtype=np.float64)
    ny, nx = arr.shape
    costep, sinstep = math.cos(heading), math.sin(heading)
    steps = round(max_range_m / resolution_m)
    for k in range(1, max(1, steps) + 1):
        px = x + costep * k * resolution_m
        py = y + sinstep * k * resolution_m
        ix = int((px - origin_xy[0]) / resolution_m)
        iy = int((py - origin_xy[1]) / resolution_m)
        if not (0 <= iy < ny and 0 <= ix < nx):
            return k * resolution_m
        if arr[iy, ix] <= 0.0:
            return k * resolution_m
    return max_range_m
