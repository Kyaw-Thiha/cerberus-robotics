"""Per-heading footprint masks, footprint-valid pose maps and the clearance map.

Adapted from SCAN-Planner's yaw-aware whole-body collision checking: the oriented rectangle is rasterised once per
heading bin, so a pose check becomes a lookup. ``valid_maps`` dilates the occupancy grid by each mask once per map.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from planning.interfaces.types import Footprint


def heading_of_bin(k: int, n_bins: int) -> float:
    return k * 2.0 * math.pi / n_bins


def bin_of_heading(yaw: float, n_bins: int) -> int:
    return int(round((yaw % (2.0 * math.pi)) / (2.0 * math.pi / n_bins))) % n_bins


def footprint_mask(footprint: Footprint, yaw: float, resolution_m: float, extra_m: float = 0.0) -> np.ndarray:
    """Boolean kernel (odd size, centre = pose cell) of cells whose square overlaps the oriented rectangle.

    Conservative: the rectangle is grown by the projected half-cell extent on each of its own axes (SAT on the two
    rectangle axes), plus ``extra_m``.
    """
    hl, hw = 0.5 * footprint.length_m + extra_m, 0.5 * footprint.width_m + extra_m
    c, s = math.cos(yaw), math.sin(yaw)
    e = 0.5 * resolution_m * (abs(c) + abs(s))
    r = int(math.ceil(math.hypot(hl, hw) / resolution_m)) + 1
    ax = np.arange(-r, r + 1) * resolution_m
    gx, gy = np.meshgrid(ax, ax)  # gx along x (columns), gy along y (rows)
    u = gx * c + gy * s
    v = -gx * s + gy * c
    return (np.abs(u) <= hl + e) & (np.abs(v) <= hw + e)


def valid_maps(occupied: np.ndarray, footprint: Footprint, resolution_m: float, n_bins: int,
               extra_m: float = 0.0) -> np.ndarray:
    """``valid[k, iy, ix]``: the footprint at heading bin k centred on cell (iy, ix) overlaps no occupied cell
    and stays inside the map."""
    occ = np.pad(occupied.astype(np.uint8), 0)
    out = np.zeros((n_bins,) + occupied.shape, dtype=bool)
    for k in range(n_bins):
        kernel = footprint_mask(footprint, heading_of_bin(k, n_bins), resolution_m, extra_m).astype(np.uint8)
        # cv2.dilate with a border value of 1 treats outside-map cells as occupied.
        hit = cv2.dilate(occ, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=1)
        out[k] = hit == 0
    return out


def clearance_map(occupied: np.ndarray, resolution_m: float) -> np.ndarray:
    """Distance (m) from each cell centre to the nearest occupied cell's near edge (conservative: minus half a cell).
    Cells outside the map count as occupied. Occupied cells get 0."""
    padded = np.pad(occupied, 1, constant_values=True)
    free = (~padded).astype(np.uint8)
    dt = cv2.distanceTransform(free, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]
    return np.maximum(dt * resolution_m - 0.5 * resolution_m, 0.0) * (~occupied)


def rotation_safe(clearance: np.ndarray, footprint: Footprint, margin_m: float) -> np.ndarray:
    """In-place rotation is allowed only where the circumscribed disc (+margin) is obstacle-free."""
    return clearance >= footprint.circumscribed_radius_m + margin_m
