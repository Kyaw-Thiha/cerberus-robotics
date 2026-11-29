"""ROS2 node (thin): runs a plain-data step list through the state machine, one navigate-to-pose action per step.

The action server is whatever sits below (Nav2, or the bridge that connects planning/global_planner and
planning/local_planner to the robot). ``nav2_msgs`` is imported lazily: it is not installed in the pixi ``sim-ros2``
env, so this node needs a ROS2 environment with Nav2 messages. Parameter ``steps_yaml``: path to a YAML list of steps.
"""

from __future__ import annotations

import math
from pathlib import Path

import rclpy
import yaml
from geometry_msgs.msg import PoseStamped
from rclpy.action import ActionClient
from rclpy.node import Node

from planning.interfaces.config import load_planning_config
from planning.task_orchestrator.core.state_machine import TaskStateMachine


class OrchestratorNode(Node):
    def __init__(self) -> None:
        super().__init__("task_orchestrator")
        from nav2_msgs.action import NavigateToPose  # lazy: see module docstring
        self.declare_parameter("planning_config", "")
        self.declare_parameter("steps_yaml", "")
        cfg = load_planning_config(self.get_parameter("planning_config").value or None)
        self.machine = TaskStateMachine(int(cfg["task"]["max_retries"]), cfg["task"]["on_failure"])
        self._action = NavigateToPose
        self.client = ActionClient(self, NavigateToPose, "navigate_to_pose")

    def navigate(self, step: dict) -> bool:
        goal = self._action.Goal()
        ps = PoseStamped()
        ps.header.frame_id = "map"
        x, y, *rest = step["goal"]
        yaw = float(rest[0]) if rest else 0.0
        ps.pose.position.x, ps.pose.position.y = float(x), float(y)
        ps.pose.orientation.z, ps.pose.orientation.w = math.sin(0.5 * yaw), math.cos(0.5 * yaw)
        goal.pose = ps
        self.client.wait_for_server()
        handle_future = self.client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, handle_future)
        handle = handle_future.result()
        if not handle.accepted:
            return False
        result_future = handle.get_result_async()
        rclpy.spin_until_future_complete(self, result_future)
        return result_future.result().status == 4  # GoalStatus.STATUS_SUCCEEDED

    def run(self, steps: list[dict]) -> dict:
        return self.machine.run(steps, self.navigate)


def main() -> None:
    rclpy.init()
    node = OrchestratorNode()
    path = node.get_parameter("steps_yaml").value
    steps = yaml.safe_load(Path(path).read_text())["steps"] if path else []
    report = node.run(steps)
    node.get_logger().info(f"mission report: {report}")


if __name__ == "__main__":
    main()
