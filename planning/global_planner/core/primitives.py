"""Motion primitives generated from the capability config and the footprint.

No primitive may imply a planar speed in (0, min_nonzero_speed): each forward primitive carries the speed it will be
executed at (taken from the capability config) and construction fails if that speed is in the forbidden gap.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from planning.global_planner.core.footprints import heading_of_bin
from planning.interfaces.capabilities import Capabilities


@dataclass(frozen=True)
class Primitive:
    kind: str            # "forward" | "rotate"
    dx: int = 0          # cell offset (forward only)
    dy: int = 0
    d_bin: int = 0       # +-1 for rotate
    length_m: float = 0.0
    speed_m_s: float = 0.0
    yaw_rate: float = 0.0


MAX_ANGLE_ERR_RAD = math.radians(3.0)  # a primitive whose lattice direction misses the heading bin by more is dropped


def lattice_offset(yaw: float, step_m: float, resolution_m: float, length_tol: float = 0.45, search: int = 40):
    """Integer cell offset whose direction matches ``yaw`` best (length within +-length_tol of ``step_m``), or None
    if no offset is within MAX_ANGLE_ERR_RAD (short steps are only exact on a few headings)."""
    target = step_m / resolution_m
    best, best_key = (0, 0), None
    for dy in range(-search, search + 1):
        for dx in range(-search, search + 1):
            n = math.hypot(dx, dy)
            if n == 0 or abs(n - target) > length_tol * target:
                continue
            err = abs(math.atan2(math.sin(math.atan2(dy, dx) - yaw), math.cos(math.atan2(dy, dx) - yaw)))
            key = (round(err, 6), abs(n - target))
            if err <= MAX_ANGLE_ERR_RAD and (best_key is None or key < best_key):
                best, best_key = (dx, dy), key
    return best if best_key is not None else None


def build_primitives(caps: Capabilities, resolution_m: float, n_bins: int, step_lengths_m: list[float]
                     ) -> dict[int, list[Primitive]]:
    """Forward primitives per heading bin (keyed by bin) plus the two rotations (same list, appended last)."""
    if not caps.inplace_rotation_allowed:
        raise ValueError("capabilities forbid in-place rotation; arc primitives are not implemented")
    steps = sorted(step_lengths_m)
    table: dict[int, list[Primitive]] = {}
    for k in range(n_bins):
        yaw = heading_of_bin(k, n_bins)
        prims: list[Primitive] = []
        for i, L in enumerate(steps):
            off = lattice_offset(yaw, L, resolution_m)
            if off is None:
                continue
            dx, dy = off
            # shortest step runs at the tight speed (door/tight spaces); longer steps at the straight speed
            speed = caps.tight_speed if L == steps[0] else caps.straight_speed_range[0]
            if 0.0 < speed < caps.min_nonzero_speed:
                raise ValueError(f"primitive speed {speed} lies in the forbidden gap (0, {caps.min_nonzero_speed})")
            prims.append(Primitive("forward", dx, dy, 0, math.hypot(dx, dy) * resolution_m, speed))
        for d in (+1, -1):
            prims.append(Primitive("rotate", 0, 0, d, 0.0, 0.0, caps.yaw_rate_inplace_max))
        table[k] = prims
    return table
