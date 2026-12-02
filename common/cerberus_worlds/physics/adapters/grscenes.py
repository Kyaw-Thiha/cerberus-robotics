"""GRScenes adapter: the scene's own ``interactive_obj_list.json`` is the target list.

The file names prims under ``/Root/Meshes/<group>/<category>/model_<hash>_0`` where group is ``Furnitures``,
``BaseAnimation`` or ``Animation``. ``pickable`` becomes a rigid body; ``articulated`` is counted and skipped (joints
are out of scope for this track, and pretending otherwise would put a wrong body under a jointed hierarchy).
"""

from __future__ import annotations

import json
from pathlib import Path

from ..core.targets import Target, squash

GROUPS = ("Furnitures", "BaseAnimation", "Animation")


def category_from_path(prim_path: str) -> str:
    parts = [p for p in str(prim_path).split("/") if p]
    for group in GROUPS:
        if group in parts:
            index = parts.index(group)
            if index + 1 < len(parts):
                return squash(parts[index + 1])
    if len(parts) >= 2:
        return squash(parts[-2])
    return "default"


def targets_from_interactive(path: str | Path) -> tuple[list[Target], dict]:
    """Read the scene's list: pickable -> rigid, articulated -> articulated (counted, skipped)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    targets: list[Target] = []
    counts = {"pickable": 0, "articulated": 0}
    for prim_path in data.get("pickable", []):
        targets.append(Target(str(prim_path), category_from_path(prim_path), "rigid", label="pickable"))
        counts["pickable"] += 1
    for prim_path in data.get("articulated", []):
        targets.append(Target(str(prim_path), category_from_path(prim_path), "articulated", label="articulated"))
        counts["articulated"] += 1
    return targets, counts


class GRScenesSource:
    """``TargetSource`` over one scene's interactive_obj_list.json."""

    def __init__(self, interactive_path: str | Path) -> None:
        self.interactive_path = Path(interactive_path)

    def targets(self) -> list[Target]:
        return targets_from_interactive(self.interactive_path)[0]
