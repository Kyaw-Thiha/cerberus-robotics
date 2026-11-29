"""Shared fixtures for the contract suite. HARNESS, NOT SIMULATOR."""

import math

import cv2
import numpy as np
import pytest

from planning.global_planner.core.footprints import clearance_map
from planning.interfaces.capabilities import load_capabilities
from planning.interfaces.config import footprint_from_config, load_planning_config
from planning.interfaces.factory import build_global_planner
from planning.interfaces.registry import GLOBAL_PLANNERS
from planning.interfaces.types import Pose2D
from planning.tests.harness.maps import get_map

NAN = float("nan")
CFG = load_planning_config()
FP = footprint_from_config(CFG)
CAPS = load_capabilities("jeplo")
# Every IMPLEMENTED registered backend. nav2_smac is a documented stub (Nav2 not installed) and is checked separately.
IMPLEMENTED = [n for n in GLOBAL_PLANNERS.available() if n != "nav2_smac"]
MAP_NAMES = ["two_rooms", "two_rooms_narrow", "corridor_house", "open_room", "house_b"]


def contract_map(name):
    """(grid, doors). House map: the doors are [] here (contract pairs must be feasible for every backend)."""
    if name == "two_rooms_narrow":
        from planning.tests.harness.maps import two_rooms
        return two_rooms(0.55)
    grid, doors = get_map(name)
    return grid, ([] if doors is None else doors)


def make(name):
    # The circle baseline is contract-tested at the smallest compared radius (0.25 m): 0.32 / 0.40 close house doors
    # by construction (asserted in test_global_planner.py), so they cannot satisfy 'goal reached' on door maps.
    return build_global_planner(CFG, CAPS, name, {"radius_m": 0.25} if name == "astar_circle" else None)


def pairs_for(name, grid, n=4, seed=0):
    fixed = {
        "two_rooms": [((1, 2.5), (7, 2.5)), ((1, 1), (7, 4)), ((7, 1), (1, 4))],
        "two_rooms_narrow": [((1, 2.5), (7, 2.5)), ((1, 1), (7, 4))],
        "corridor_house": [((1, 1), (11, 5)), ((2, 1), (6, 1)), ((10, 1), (3, 5))],
        "open_room": [((1, 1), (7, 5)), ((7, 1), (1, 5))],
    }
    if name in fixed:
        return [(Pose2D(*s, 0.0), Pose2D(*g, NAN)) for s, g in fixed[name]]
    cl = clearance_map(grid.occupied, grid.resolution_m)
    count, lab = cv2.connectedComponents((cl >= 0.2).astype(np.uint8), connectivity=8)
    big = int(np.argmax(np.bincount(lab[lab > 0])))
    ys, xs = np.nonzero((lab == big) & (cl > 0.45))
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        a, b = rng.integers(len(ys)), rng.integers(len(ys))
        out.append((Pose2D(*grid.centre_of(ys[a], xs[a]), 0.0), Pose2D(*grid.centre_of(ys[b], xs[b]), NAN)))
    return out


def route_samples(route, step=0.05):
    """(x, y, yaw) along the route: travel heading on each leg, plus the pose headings at rotation corners."""
    pts = []
    for a, b in zip(route.poses, route.poses[1:]):
        dx, dy = b.pose.x - a.pose.x, b.pose.y - a.pose.y
        d = math.hypot(dx, dy)
        yaw = math.atan2(dy, dx) if d > 1e-9 else a.pose.yaw
        n = max(1, int(d / step))
        pts += [(a.pose.x + dx * i / n, a.pose.y + dy * i / n, yaw) for i in range(n + 1)]
    return pts


@pytest.fixture(params=IMPLEMENTED)
def backend(request):
    return request.param
