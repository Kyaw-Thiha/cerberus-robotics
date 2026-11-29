"""The five seams of the planning stack. Backends implement a Protocol and are chosen by name in config."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from enum import Enum
from typing import Any, Protocol, runtime_checkable

from planning.interfaces.types import Cmd, Door, GridMap, PlanResult, Pose2D, Route


@runtime_checkable
class MapSource(Protocol):
    """Where the occupancy grid comes from. ``label`` is "ground_truth" or "slam" and is stamped on every report."""

    label: str

    def get_map(self) -> GridMap: ...


@runtime_checkable
class DoorProvider(Protocol):
    def doors(self, grid: GridMap) -> list[Door]: ...


@runtime_checkable
class GlobalPlanner(Protocol):
    """Level 2. ``plan`` is also the replan call: call it again from the current pose (and a fresh map)."""

    name: str

    def plan(self, grid: GridMap, start: Pose2D, goal: Pose2D, doors: Sequence[Door] = ()) -> PlanResult: ...


class LocalStatus(str, Enum):
    ALIGN = "align"
    DRIVE = "drive"
    STOP = "stop"
    RECOVER = "recover"
    DONE = "done"
    FAILED = "failed"


class LocalOutput:
    """One control tick: the command, the follower state, and whether a global replan is requested."""

    __slots__ = ("cmd", "status", "replan_requested", "note")

    def __init__(self, cmd: Cmd, status: LocalStatus, replan_requested: bool = False, note: str = ""):
        self.cmd, self.status, self.replan_requested, self.note = cmd, status, replan_requested, note


@runtime_checkable
class LocalPlanner(Protocol):
    """Level 3. ``step`` returns the command AFTER the capability command shaper."""

    def reset(self, route: Route) -> None: ...

    def step(self, pose: Pose2D, t: float, clearance_m: float | None = None) -> LocalOutput: ...


@runtime_checkable
class TaskPlanner(Protocol):
    """Level 1. ``steps`` is plain data (list of dicts); ``navigate`` calls the level below."""

    def run(self, steps: Sequence[dict[str, Any]],
            navigate: Callable[[dict[str, Any]], bool]) -> dict[str, Any]: ...
