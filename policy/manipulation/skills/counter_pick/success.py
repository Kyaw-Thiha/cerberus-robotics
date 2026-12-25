"""Pre-registered success predicate for the counter_pick skill."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from policy.manipulation.skills.object_lift.success import (
    ObjectLiftResult,
    load_strict_success as _load_strict_success,
    object_lift_success,
)


def load_strict_success(skill_yaml: str | Path | None = None) -> dict[str, Any]:
    """Return the ``strict_success`` mapping from the sibling skill.yaml."""
    path = Path(skill_yaml) if skill_yaml is not None else Path(__file__).with_name("skill.yaml")
    return _load_strict_success(path)


def counter_pick_success(
    traj: Mapping[str, Any], params: Mapping[str, Any] | None = None
) -> ObjectLiftResult:
    """Evaluate the pre-registered counter pick success predicate."""
    p = load_strict_success() if params is None else params
    return object_lift_success(traj, p)


def counter_pick_strict(traj: Mapping[str, Any], params: Mapping[str, Any] | None = None) -> bool:
    """Boolean wrapper for harnesses that expect predicate(traj) -> bool."""
    return counter_pick_success(traj, params).strict_success
