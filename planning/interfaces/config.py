"""Planning config loading (configs/planning/default.yaml) and the embodiment footprint."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

from planning.interfaces.types import Footprint

DEFAULT_PLANNING_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "planning" / "default.yaml"


def load_planning_config(path: str | Path | None = None, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = yaml.safe_load(Path(path or DEFAULT_PLANNING_CONFIG).read_text())
    cfg = copy.deepcopy(cfg)
    for key, value in (overrides or {}).items():
        if isinstance(value, dict) and isinstance(cfg.get(key), dict):
            cfg[key].update(value)
        else:
            cfg[key] = value
    return cfg


def footprint_from_config(cfg: dict[str, Any]) -> Footprint:
    f = cfg["footprint"]
    return Footprint(float(f["length_m"]), float(f["width_m"]))
