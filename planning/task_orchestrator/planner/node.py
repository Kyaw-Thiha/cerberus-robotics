"""ROS2 node (thin): instruction String in, plan JSON String out; backend selected by planner config."""

from __future__ import annotations

import json
from pathlib import Path

import rclpy
from rclpy.node import Node
from std_msgs.msg import String

from planning.task_orchestrator.core.skills import load_registry
from planning.task_orchestrator.planner.core.config import load_planner_config
from planning.task_orchestrator.planner.core.factory import build_language_planner
from planning.task_orchestrator.planner.core.scene import (
    SceneGraphError,
    load_scene_graph,
)
from planning.task_orchestrator.planner.core.types import StepList


class LanguagePlannerNode(Node):
    def __init__(self) -> None:
        super().__init__("language_planner")
        self.declare_parameter("planner_config", "")
        self.declare_parameter("scene_path", "")
        self.declare_parameter("skill_registry", "")
        self.skills = load_registry(self.get_parameter("skill_registry").value or None)
        scene_path = self.get_parameter("scene_path").value
        self.scene = None
        self._init_error: str | None = None
        if not scene_path:
            self._init_error = "scene_path parameter is required"
        else:
            try:
                self.scene = load_scene_graph(Path(scene_path))
            except SceneGraphError as exc:
                self._init_error = str(exc)
        try:
            cfg = load_planner_config(self.get_parameter("planner_config").value or None)
            self.planner = build_language_planner(cfg)
        except ValueError as exc:
            self.planner = None
            self._init_error = str(exc)
        self.pub = self.create_publisher(String, "plan", 1)
        self.create_subscription(String, "instruction", self._on_instruction, 1)

    def _on_instruction(self, msg: String) -> None:
        if self.scene is None or self.planner is None:
            result = StepList.rejection(self._init_error or "planner is not configured")
        else:
            result = self.planner.plan(str(msg.data), self.scene, self.skills)
        out = String()
        out.data = json.dumps(result.to_dict(), sort_keys=True)
        self.pub.publish(out)


def main() -> None:
    rclpy.init()
    rclpy.spin(LanguagePlannerNode())


if __name__ == "__main__":
    main()
