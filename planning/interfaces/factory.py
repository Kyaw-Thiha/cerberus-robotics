"""Build the planning stack from config: one place that turns names in configs/planning/default.yaml into objects."""

from __future__ import annotations

from typing import Any

from planning.interfaces.capabilities import Capabilities
from planning.interfaces.config import footprint_from_config
from planning.interfaces.registry import DOOR_PROVIDERS, GLOBAL_PLANNERS, LOCAL_PLANNERS
from planning.interfaces.types import Door, GridMap


def build_global_planner(cfg: dict[str, Any], caps: Capabilities, name: str | None = None,
                         params: dict[str, Any] | None = None):
    name = name or cfg["global_planner"]
    p = dict(cfg.get("global", {}).get(name, {}))
    p.update(params or {})
    return GLOBAL_PLANNERS.create(name, footprint_from_config(cfg), caps, p)


def build_local_planner(cfg: dict[str, Any], caps: Capabilities, name: str | None = None):
    return LOCAL_PLANNERS.create(name or cfg["local_planner"], caps, cfg["local"])


def build_doors(cfg: dict[str, Any], grid: GridMap, provider: str | None = None) -> list[Door]:
    provider = provider or cfg["door_provider"]
    d = cfg.get("doors", {})
    if provider == "yaml":
        if not d.get("path"):
            raise ValueError("door_provider 'yaml' needs doors.path in the planning config")
        return DOOR_PROVIDERS.create("yaml", d["path"]).doors(grid)
    if provider == "none":
        return []
    return DOOR_PROVIDERS.create("grid_gap", float(d["gap_min_width_m"]), float(d["gap_max_width_m"])).doors(grid)
