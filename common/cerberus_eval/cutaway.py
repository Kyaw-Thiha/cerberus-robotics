"""Cutaway helpers for the dollhouse camera (session 16 item 2): which prims form the ceiling, and hiding them.

A camera above the ceiling cannot see the robot through a roof, so the dollhouse shot hides the ceiling and nothing
else: floors, walls and furniture stay. The rule is name-first (``ceiling``/``ceil``) and falls back to geometry for
scenes that do not name it: an Xform or Mesh whose world bounding box sits entirely above ``above_m`` (2.2 m by
default, i.e. above every door frame in this house) and is at least ``min_area_m2`` wide. A tabletop, a shelf or a
door frame is below that height, so furniture is never hidden by the fallback.

Pure helpers (``select_ceiling``) are testable without a stage; ``hide_prims`` needs ``pxr`` and a live stage.
"""

from __future__ import annotations

from dataclasses import dataclass

CEILING_NAME = ("ceiling", "ceil", "roof")


@dataclass(frozen=True)
class PrimBox:
    path: str
    type_name: str
    z_min: float
    z_max: float
    area_m2: float


def is_ceiling_name(path: str) -> bool:
    low = path.lower()
    return any(token in low for token in CEILING_NAME)


def select_ceiling(boxes: list[PrimBox], *, above_m: float = 2.2, min_area_m2: float = 3.0) -> list[str]:
    """Ceiling prim paths: named ones, plus unnamed slabs that sit entirely above ``above_m`` and cover the room."""
    chosen: list[str] = []
    for box in boxes:
        if box.type_name != "Mesh":
            continue
        if is_ceiling_name(box.path) or (box.z_min >= above_m and box.area_m2 >= min_area_m2):
            chosen.append(box.path)
    return chosen


def stage_prim_boxes(stage, root_path: str = "/World") -> list[PrimBox]:
    """World-space bounds of every Mesh under ``root_path`` that has points."""
    from pxr import Usd, UsdGeom

    out: list[PrimBox] = []
    root = stage.GetPrimAtPath(root_path)
    if not root or not root.IsValid():
        return out
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    for prim in Usd.PrimRange(root):
        if prim.GetTypeName() != "Mesh":
            continue
        try:
            aligned = cache.ComputeWorldBound(prim).ComputeAlignedRange()
        except Exception as exc:  # noqa: BLE001 - a prim with no points has no bounds; skip it and say so
            print(f"[cutaway] no bounds for {prim.GetPath()}: {type(exc).__name__}")
            continue
        if aligned.IsEmpty():
            continue
        lo = aligned.GetMin()
        hi = aligned.GetMax()
        area = float((hi[0] - lo[0]) * (hi[1] - lo[1]))
        out.append(PrimBox(str(prim.GetPath()), "Mesh", float(lo[2]), float(hi[2]), area))
    return out


def hide_prims(stage, paths: list[str]) -> int:
    """Make the given prims invisible in the live stage; returns how many were changed."""
    from pxr import UsdGeom

    changed = 0
    for path in paths:
        prim = stage.GetPrimAtPath(path)
        if prim and prim.IsValid():
            UsdGeom.Imageable(prim).MakeInvisible()
            changed += 1
    return changed


def hide_ceiling(root_path: str = "/World", *, above_m: float = 2.2) -> dict:
    """Convenience for a running Kit app: hide every ceiling prim under ``root_path`` and report what was hidden."""
    import omni.usd

    stage = omni.usd.get_context().get_stage()
    boxes = stage_prim_boxes(stage, root_path)
    paths = select_ceiling(boxes, above_m=above_m)
    changed = hide_prims(stage, paths)
    return {"candidates": len(boxes), "hidden": changed, "paths": paths[:10]}
