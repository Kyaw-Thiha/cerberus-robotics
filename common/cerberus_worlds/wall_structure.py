"""Which scene meshes are structure the robot must not pass through: walls, door jambs, frames, casings.

One rule, used by everything that has to agree about "the wall":

* ``scripts/host/author_wall_colliders.py`` gives these meshes exact triangle colliders;
* ``common/cerberus_eval/link_penetration.py`` measures penetration against their triangles.

Door PANELS are excluded because the doors-open layer deactivates them (a collider there would block a doorway the
scene shows open); door jambs and frames are included because the old grid-derived cuboids missed them - that was the
blind spot the session-16 audit exists to close.

Pure: no ``pxr``, no stage. Callers pass the prim path, its type name and whether it is active.
"""

from __future__ import annotations

import re

WALL_PATTERN = re.compile(r"wall", re.IGNORECASE)
STRUCTURE_PATTERN = re.compile(r"(jamb|frame|casing|threshold)", re.IGNORECASE)
#: door/window parts that are NOT structure: the panel is a door, a pane is glass, handles move
PANEL_PATTERN = re.compile(r"(panel|blade|leaf|pane|glass|handle|knob|curtain|blind)", re.IGNORECASE)


def is_wall_structure_mesh(path: str, type_name: str, *, active: bool = True) -> bool:
    """True for a Mesh prim that is wall or door/window structure and must carry a collider."""
    if not active or type_name != "Mesh":
        return False
    if STRUCTURE_PATTERN.search(path):
        return True
    if not WALL_PATTERN.search(path):
        return False
    return not PANEL_PATTERN.search(path)
