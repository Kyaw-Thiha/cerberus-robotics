"""Launch the planning stack: global planner node, local planner node, optional task orchestrator.

    ros2 launch planning/launch/planning.launch.py capabilities:=jeplo

Nodes run as ``python -m`` modules (planning has no colcon package yet, see docs/project_structure.md). The orchestrator
needs nav2_msgs, so it is opt-in (``orchestrator:=true``) and takes ``steps_yaml``.
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PythonExpression


def _node(module: str, extra: list[str] | None = None, condition=None) -> ExecuteProcess:
    args = ["--ros-args", "-p", ["planning_config:=", LaunchConfiguration("planning_config")]]
    if extra:
        args += extra
    return ExecuteProcess(cmd=["python3", "-m", module, *args], output="screen", condition=condition)


def generate_launch_description() -> LaunchDescription:
    caps = ["-p", ["capabilities:=", LaunchConfiguration("capabilities")]]
    return LaunchDescription([
        DeclareLaunchArgument("planning_config", default_value=""),
        DeclareLaunchArgument("capabilities", default_value=""),
        DeclareLaunchArgument("orchestrator", default_value="false"),
        DeclareLaunchArgument("steps_yaml", default_value=""),
        _node("planning.global_planner.node", caps),
        _node("planning.local_planner.node", caps),
        _node("planning.task_orchestrator.node", ["-p", ["steps_yaml:=", LaunchConfiguration("steps_yaml")]],
              condition=IfCondition(PythonExpression(["'", LaunchConfiguration("orchestrator"), "' == 'true'"]))),
    ])
