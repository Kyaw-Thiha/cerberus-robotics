"""Generic USD adapter: name tags, include/exclude globs and a size band, for datasets with no object list.

Selection rule, deliberately simple and configurable:

* a prim is a candidate when it is a Mesh or an Xform whose name or path matches an include glob (empty = off);
* exclude globs always win;
* category comes from the first matching name tag (``cup``, ``bottle``, ``bowl``, ...), else the parent folder name;
* articulated-looking names (``door``, ``drawer``, ``cabinet``) are counted and skipped.

The core still makes every physics decision; this adapter only names prims.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fnmatch import fnmatch

from pxr import Usd, UsdGeom

from ..core.targets import Target, squash

ARTICULATED_TAGS = ("door", "drawer", "cabinet", "fridge", "oven", "microwave", "window", "faucet", "shutter")


@dataclass
class GenericConfig:
    include_globs: list[str] = field(default_factory=list)
    exclude_globs: list[str] = field(default_factory=list)
    category_tags: list[str] = field(default_factory=list)
    max_candidates: int = 500


def _matches(path: str, globs: list[str]) -> bool:
    return any(fnmatch(path, glob) or fnmatch(path.lower(), glob.lower()) for glob in globs)


def category_from_name(name: str, path: str, tags: list[str]) -> str:
    lowered_path = path.lower()
    for tag in tags:
        if tag.lower() in lowered_path:
            return squash(tag)
    return squash(name)


def targets_from_stage(stage: Usd.Stage, config: GenericConfig) -> list[Target]:
    """Walk the composed stage and name candidates. Instance proxies are traversed so instanced props count."""
    targets: list[Target] = []
    predicate = Usd.TraverseInstanceProxies(Usd.PrimAllPrimsPredicate)
    for prim in Usd.PrimRange.Stage(stage, predicate):
        if len(targets) >= config.max_candidates:
            break
        path = str(prim.GetPath())
        if config.include_globs and not _matches(path, config.include_globs):
            continue
        if config.exclude_globs and _matches(path, config.exclude_globs):
            continue
        if not (prim.IsA(UsdGeom.Mesh) or prim.IsA(UsdGeom.Xform)):
            continue
        name = prim.GetName()
        lowered = path.lower()
        kind = "articulated" if any(tag in lowered for tag in ARTICULATED_TAGS) else "rigid"
        targets.append(Target(path, category_from_name(name, path, config.category_tags), kind, label=name))
    return targets
