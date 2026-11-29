"""ROS2 node (thin): OccupancyGrid + goal + pose in, nav_msgs/Path out. All logic lives in the registry backend.

Parameters: ``planning_config`` (path, default configs/planning/default.yaml), ``capabilities`` (name, overrides the
config). Topics: ``map`` (OccupancyGrid), ``goal_pose`` and ``robot_pose`` (PoseStamped), ``replan`` (Empty), ``plan``
(Path; route flags in position.z, see planning/interfaces/conversions.py).
"""

from __future__ import annotations

import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import OccupancyGrid, Path
from rclpy.node import Node
from std_msgs.msg import Empty

from planning.interfaces import conversions as conv
from planning.interfaces.capabilities import load_capabilities
from planning.interfaces.config import load_planning_config
from planning.interfaces.factory import build_doors, build_global_planner
from planning.interfaces.types import Pose2D


def _pose(msg: PoseStamped) -> Pose2D:
    q = msg.pose.orientation
    return Pose2D(msg.pose.position.x, msg.pose.position.y, conv.yaw_from_quat(q.x, q.y, q.z, q.w))


class GlobalPlannerNode(Node):
    def __init__(self) -> None:
        super().__init__("global_planner")
        self.declare_parameter("planning_config", "")
        self.declare_parameter("capabilities", "")
        cfg = load_planning_config(self.get_parameter("planning_config").value or None)
        caps = load_capabilities(self.get_parameter("capabilities").value or cfg["capabilities"])
        self.cfg = cfg
        self.planner = build_global_planner(cfg, caps)
        self.grid = None
        self.pose = None
        self.goal = None
        self.pub = self.create_publisher(Path, "plan", 1)
        self.create_subscription(OccupancyGrid, "map", self._on_map, 1)
        self.create_subscription(PoseStamped, "robot_pose", lambda m: setattr(self, "pose", _pose(m)), 1)
        self.create_subscription(PoseStamped, "goal_pose", self._on_goal, 1)
        self.create_subscription(Empty, "replan", lambda _m: self._plan("replan requested"), 1)

    def _on_map(self, msg: OccupancyGrid) -> None:
        self.grid = conv.grid_from_msg(msg, label=self.cfg["map_source"])
        self.doors = build_doors(self.cfg, self.grid)

    def _on_goal(self, msg: PoseStamped) -> None:
        self.goal = _pose(msg)
        self._plan("new goal")

    def _plan(self, why: str) -> None:
        if self.grid is None or self.pose is None or self.goal is None:
            self.get_logger().warning(f"cannot plan ({why}): need map, robot_pose and goal_pose")
            return
        res = self.planner.plan(self.grid, self.pose, self.goal, self.doors)
        for note in res.snapped:
            self.get_logger().info(note)
        if not res.success:
            self.get_logger().error(f"planning failed ({why}): {res.reason}")
            return
        path = Path()
        path.header.frame_id = "map"
        path.header.stamp = self.get_clock().now().to_msg()
        for x, y, flags, qz, qw in conv.route_to_rows(res.route):
            ps = PoseStamped()
            ps.header = path.header
            ps.pose.position.x, ps.pose.position.y, ps.pose.position.z = x, y, flags
            ps.pose.orientation.z, ps.pose.orientation.w = qz, qw
            path.poses.append(ps)
        self.pub.publish(path)


def main() -> None:
    rclpy.init()
    rclpy.spin(GlobalPlannerNode())


if __name__ == "__main__":
    main()
