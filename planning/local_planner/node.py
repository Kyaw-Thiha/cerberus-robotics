"""ROS2 node (thin): nav_msgs/Path + robot pose in, geometry_msgs/Twist out (after the command shaper).

The Twist goes to the safety filter (``safety_filter/core/lidar_limiter.py``) and then to the robot. A stuck-recovery
replan request is published on ``replan``. Parameters as in global_planner/node.py.
"""

from __future__ import annotations

import rclpy
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import Path
from rclpy.node import Node
from std_msgs.msg import Empty

from planning.interfaces import conversions as conv
from planning.interfaces.capabilities import load_capabilities
from planning.interfaces.config import load_planning_config
from planning.interfaces.factory import build_local_planner
from planning.interfaces.protocols import LocalStatus
from planning.interfaces.types import Pose2D


class LocalPlannerNode(Node):
    def __init__(self) -> None:
        super().__init__("local_planner")
        self.declare_parameter("planning_config", "")
        self.declare_parameter("capabilities", "")
        cfg = load_planning_config(self.get_parameter("planning_config").value or None)
        self.caps = load_capabilities(self.get_parameter("capabilities").value or cfg["capabilities"])
        self.planner = build_local_planner(cfg, self.caps)
        self.pose = None
        self.active = False
        self.pub = self.create_publisher(Twist, "cmd_vel_planned", 1)
        self.replan_pub = self.create_publisher(Empty, "replan", 1)
        self.create_subscription(Path, "plan", self._on_path, 1)
        self.create_subscription(PoseStamped, "robot_pose", self._on_pose, 1)

    def _on_path(self, msg: Path) -> None:
        rows = [(p.pose.position.x, p.pose.position.y, p.pose.position.z, p.pose.orientation.z, p.pose.orientation.w)
                for p in msg.poses]
        self.planner.reset(conv.route_from_path_rows(rows))
        self.active = True

    def _on_pose(self, msg: PoseStamped) -> None:
        q = msg.pose.orientation
        pose = Pose2D(msg.pose.position.x, msg.pose.position.y, conv.yaw_from_quat(q.x, q.y, q.z, q.w))
        if not self.active:
            return
        t = self.get_clock().now().nanoseconds * 1e-9
        out = self.planner.step(pose, t)
        tw = Twist()
        tw.linear.x, tw.linear.y, tw.angular.z = out.cmd.vx, out.cmd.vy, out.cmd.wz
        self.pub.publish(tw)
        if out.replan_requested:
            self.replan_pub.publish(Empty())
        if out.status in (LocalStatus.DONE, LocalStatus.FAILED):
            self.active = False
            self.get_logger().info(f"route {out.status.value}: {out.note}")


def main() -> None:
    rclpy.init()
    rclpy.spin(LocalPlannerNode())


if __name__ == "__main__":
    main()
