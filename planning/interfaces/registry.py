"""Name -> backend class, chosen by config (same lazy ``module:Class`` pattern as WorldBackend / LOCO_BACKEND).

Backends are never imported outside this registry, so swapping one is a config line. Every backend class takes
``(footprint, capabilities, params)`` for planners and its own documented arguments for the other kinds.
"""

from __future__ import annotations

import importlib
from typing import Any


class Registry:
    def __init__(self, kind: str, entries: dict[str, str]):
        self.kind = kind
        self._entries = dict(entries)

    def register(self, name: str, target: str) -> None:
        if name in self._entries:
            raise ValueError(f"{self.kind} backend {name!r} already registered")
        self._entries[name] = target

    def available(self) -> list[str]:
        return sorted(self._entries)

    def get(self, name: str) -> type:
        if name not in self._entries:
            raise KeyError(f"unknown {self.kind} backend {name!r}; available: {self.available()}")
        module, _, cls = self._entries[name].partition(":")
        return getattr(importlib.import_module(module), cls)

    def create(self, name: str, *args: Any, **kwargs: Any) -> Any:
        return self.get(name)(*args, **kwargs)


GLOBAL_PLANNERS = Registry("global planner", {
    "lattice_hull": "planning.global_planner.core.lattice_hull:LatticeHullPlanner",
    "astar_circle": "planning.global_planner.core.astar_circle:AStarCirclePlanner",
    "astar_se2_simple": "planning.global_planner.core.astar_se2_simple:AStarSE2SimplePlanner",
    "nav2_smac": "planning.global_planner.nav2_smac_wrapper:Nav2SmacPlanner",
})
LOCAL_PLANNERS = Registry("local planner", {
    "follower": "planning.local_planner.core.chain:FollowerChain",
})
TASK_PLANNERS = Registry("task planner", {
    "state_machine": "planning.task_orchestrator.core.state_machine:TaskStateMachine",
})
MAP_SOURCES = Registry("map source", {
    "ground_truth": "planning.interfaces.map_sources:GroundTruthMapSource",
    "slam": "planning.interfaces.map_sources:SlamMapSource",
})
DOOR_PROVIDERS = Registry("door provider", {
    "yaml": "planning.interfaces.doors:YamlDoorProvider",
    "grid_gap": "planning.interfaces.doors:GridGapDoorProvider",
})
