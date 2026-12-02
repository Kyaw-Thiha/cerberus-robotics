"""Targets: what a scene source says is an object, and what kind of physics it needs.

A target is one prim that should become a rigid body (or be counted and skipped). The library never guesses a prim
path from a file name; an adapter turns a scene's own metadata into targets, and the core applies rules to them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

KINDS = ("rigid", "articulated", "static")


@dataclass(frozen=True)
class Target:
    """One object prim the binder may bind.

    ``kind`` is ``rigid`` (bind a body and colliders), ``articulated`` (count and skip: joints are out of scope) or
    ``static`` (collider only, no body: shelves, walls, counters).
    """

    prim_path: str
    category: str
    kind: str = "rigid"
    label: str = ""

    def __post_init__(self) -> None:
        if not str(self.prim_path).startswith("/"):
            raise ValueError(f"prim path must be absolute, got {self.prim_path!r}")
        if self.kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}, got {self.kind!r}")
        object.__setattr__(self, "category", (self.category or "default").strip().lower())

    def as_dict(self) -> dict[str, str]:
        return {
            "prim_path": self.prim_path,
            "category": self.category,
            "kind": self.kind,
            "label": self.label,
        }


@runtime_checkable
class TargetSource(Protocol):
    """Anything that can name a scene's objects. One adapter per dataset; the core stays dataset-agnostic."""

    def targets(self) -> list[Target]: ...


@dataclass
class Limits:
    """Per-scene caps. Numbers come from ``configs/physics/manipulation.yaml``, never from this module."""

    max_targets: int = 400
    max_colliders: int = 6000
    per_category_cap: dict[str, int] = field(default_factory=dict)
    default_category_cap: int = 25

    def cap_for(self, category: str) -> int:
        return int(self.per_category_cap.get(category, self.default_category_cap))


def squash(text: str) -> str:
    """Category names are path segments; make them safe and stable as YAML keys and material names."""
    out = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in text.strip().lower())
    return out.strip("_") or "default"


def apply_limits(targets: list[Target], limits: Limits) -> tuple[list[Target], dict]:
    """Deterministic cap: sort by path, keep per-category caps, then the scene-wide target cap.

    The report says exactly what was capped, which is what the batch table must carry.
    """
    ordered = sorted(targets, key=lambda t: (t.prim_path, t.category))
    kept: list[Target] = []
    per_category: dict[str, int] = {}
    dropped: dict[str, int] = {}
    dropped_overall = 0
    for target in ordered:
        if len(kept) >= limits.max_targets:
            dropped_overall += 1
            continue
        used = per_category.get(target.category, 0)
        if used >= limits.cap_for(target.category):
            dropped[target.category] = dropped.get(target.category, 0) + 1
            continue
        per_category[target.category] = used + 1
        kept.append(target)
    return kept, {
        "input": len(targets),
        "kept": len(kept),
        "per_category_kept": per_category,
        "dropped_by_category_cap": dropped,
        "dropped_by_target_cap": dropped_overall,
        "caps": {
            "max_targets": limits.max_targets,
            "max_colliders": limits.max_colliders,
            "per_category_cap": dict(limits.per_category_cap),
            "default_category_cap": limits.default_category_cap,
        },
    }
