"""MapSource backends. ``ground_truth`` is the default and is always labelled as such; ``slam`` is a documented stub."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from planning.interfaces.types import GridMap


class GroundTruthMapSource:
    """Occupancy grid rasterised from the scene's own meshes (planning/occupancy.py npz), NOT a SLAM map.

    ``path`` is an npz written by ``planning.occupancy.save_npz`` or the tour/fixture layout (grid, origin_xy,
    resolution_m). Unknown cells are treated as blocked.
    """

    label = "ground_truth"

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def get_map(self) -> GridMap:
        with np.load(self.path, allow_pickle=False) as d:
            g = np.asarray(d["grid"])
            blocked = (g == 1) | (g == -1)
            return GridMap(blocked, tuple(float(v) for v in d["origin_xy"]), float(np.asarray(d["resolution_m"]).reshape(())),
                           self.label)


class SlamMapSource:
    """STUB (stretch item): reads a SLAM occupancy map from a file or an OccupancyGrid topic.

    Intended wiring: the SLAM node publishes ``nav_msgs/OccupancyGrid`` (-1 unknown, 0 free, 100 occupied);
    ``planning/global_planner/node.py`` subscribes and calls ``GridMap`` conversion. File mode below accepts a
    nav_msgs-style int8 array in an npz (``data``, ``origin_xy``, ``resolution_m``) and is the only part that runs
    off-ROS. Not wired into any demo yet; maps from it are labelled ``slam``.
    """

    label = "slam"

    def __init__(self, path: str | Path | None = None, occupied_threshold: int = 65):
        self.path, self.occupied_threshold = (Path(path) if path else None), occupied_threshold

    def get_map(self) -> GridMap:
        if self.path is None:
            raise NotImplementedError("SlamMapSource needs a file path off-ROS; the topic mode lives in the ROS2 node (stub)")
        with np.load(self.path, allow_pickle=False) as d:
            data = np.asarray(d["data"])
            blocked = (data >= self.occupied_threshold) | (data < 0)
            return GridMap(blocked, tuple(float(v) for v in d["origin_xy"]), float(np.asarray(d["resolution_m"]).reshape(())),
                           self.label)
