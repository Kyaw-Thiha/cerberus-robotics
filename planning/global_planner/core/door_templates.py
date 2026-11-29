"""Door templates (NEW, not from the cited techniques).

Inside a zone around each door line no in-place rotation is allowed, and in the core band (where the hull can straddle
the door line: half the hull length plus the wall half-thickness) only the two headings along the door normal are
allowed, so the route aligns before the door and exits straight. In the outer band the two headings along the door
line (pass-by) are also allowed, so corridors that run past a door stay usable. The zone half-length is the configured value (about 0.8 m),
shortened per side where the room leaves no space to rotate outside the zone (otherwise the door would be
unreachable): ``H_side = clamp(free_depth - (circumscribed_radius + margin) - 0.05, min_zone, H)``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from planning.global_planner.core.footprints import bin_of_heading
from planning.interfaces.types import Door, Footprint, GridMap

MIN_ZONE_M = 0.15
WALL_HALF_THICKNESS_M = 0.10  # assumed upper bound of half a wall's thickness (door line sits mid-wall)


@dataclass
class DoorZones:
    zone_id: np.ndarray                    # int16 (ny, nx); -1 outside every zone
    core: np.ndarray                       # bool (ny, nx): cells where the hull can straddle the door line
    pass_bins: list[frozenset[int]]        # headings allowed in the outer band (pass-by along the door line)
    allowed_bins: list[frozenset[int]]     # per door: the two headings along the normal
    door_ids: list[str]
    half_lengths: list[tuple[float, float]]  # (+normal side, -normal side) after shortening

    def empty(self) -> bool:
        return not self.door_ids


def _free_depth(grid: GridMap, centre: tuple[float, float], direction: tuple[float, float], limit_m: float) -> float:
    step = 0.5 * grid.resolution_m
    d = 0.0
    while d < limit_m:
        if grid.is_occupied_xy(centre[0] + direction[0] * d, centre[1] + direction[1] * d) and d > 0.0:
            return d
        d += step
    return limit_m


def build_door_zones(grid: GridMap, doors: Sequence[Door], footprint: Footprint, n_bins: int, half_length_m: float,
                     rotation_margin_m: float, zone_margin_m: float = 0.05) -> DoorZones:
    ny, nx = grid.shape
    zone = np.full((ny, nx), -1, dtype=np.int16)
    core = np.zeros((ny, nx), dtype=bool)
    allowed, passing, ids, halves = [], [], [], []
    ys, xs = np.mgrid[0:ny, 0:nx]
    cx = grid.origin_xy[0] + (xs + 0.5) * grid.resolution_m
    cy = grid.origin_xy[1] + (ys + 0.5) * grid.resolution_m
    need = footprint.circumscribed_radius_m + rotation_margin_m + 0.05
    for i, d in enumerate(doors):
        n = d.normal
        probe = 4.0 * half_length_m
        h_pos = float(np.clip(_free_depth(grid, d.center, n, probe) - need, MIN_ZONE_M, half_length_m))
        h_neg = float(np.clip(_free_depth(grid, d.center, (-n[0], -n[1]), probe) - need, MIN_ZONE_M, half_length_m))
        along = (cx - d.center[0]) * n[0] + (cy - d.center[1]) * n[1]
        cross = -(cx - d.center[0]) * n[1] + (cy - d.center[1]) * n[0]
        inside = ((along >= -h_neg) & (along <= h_pos) & (np.abs(cross) <= 0.5 * d.width_m + zone_margin_m)
                  & (zone < 0))
        core_half = 0.5 * footprint.length_m + WALL_HALF_THICKNESS_M
        core[inside & (along >= -min(core_half, h_neg)) & (along <= min(core_half, h_pos))] = True
        zone[inside] = i
        allowed.append(frozenset({bin_of_heading(d.axis_yaw, n_bins), bin_of_heading(d.axis_yaw + math.pi, n_bins)}))
        passing.append(frozenset({bin_of_heading(d.axis_yaw + math.pi / 2, n_bins),
                                  bin_of_heading(d.axis_yaw - math.pi / 2, n_bins)}))
        ids.append(d.id)
        halves.append((h_pos, h_neg))
    return DoorZones(zone, core, passing, allowed, ids, halves)
