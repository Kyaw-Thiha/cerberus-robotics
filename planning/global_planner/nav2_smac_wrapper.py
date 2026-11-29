"""STUB: Nav2 SmacPlannerHybrid / Lattice wrapper behind the GlobalPlanner protocol.

Nav2 is not installed on the Session 16 machine (no ROS2 Nav2 under /opt/ros; the pixi ``sim-ros2`` env has rclpy
only), so this backend is a documented stub and ``astar_se2_simple`` is the working second backend.

Intended implementation: ``plan`` converts ``GridMap`` to ``nav_msgs/OccupancyGrid``, calls the
``compute_path_to_pose`` action of ``nav2_planner`` with the Smac plugin configured with this footprint, then
converts the smooth ``nav_msgs/Path`` into corner poses (a pose where the heading changes by more than one heading
bin, plus start and goal) with ``rotate_here`` / ``stop_here`` flags, so it is drop-in for the follower and shaper.
"""

from __future__ import annotations

from planning.interfaces.capabilities import Capabilities
from planning.interfaces.types import Footprint


class BackendUnavailable(RuntimeError):
    pass


class Nav2SmacPlanner:
    name = "nav2_smac"
    guarantees: frozenset[str] = frozenset()

    def __init__(self, footprint: Footprint, capabilities: Capabilities, params: dict):
        raise BackendUnavailable("nav2_smac is a documented stub: Nav2 is not installed on this machine")
