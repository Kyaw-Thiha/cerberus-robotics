#!/usr/bin/env python3
"""Write ``doors.yaml`` for a GRScenes scene: one record per doorway, from the scene's own door prims.

The tour and the door templates need to know where the openings are, which way they face and how wide they are.
GRScenes authors a door as a prim group whose path contains ``door`` (the leaf carries the visual mesh, its collider
and often the revolute joint), so the prim's world bounding box IS the opening's box -- no gap-hunting needed. This
script reuses the door selection in :mod:`open_doors` (same prims, same skip rules) and reduces each box to a
record:

``id``          stable slug from the prim path;
``center_xy``   box centre in metres (stage frame);
``normal``      unit horizontal vector along the panel's thin axis (the direction you walk through);
``width_m``     the box's extent along the door line;
``thickness_m`` the box's extent along ``normal``;
``height_m``    the box's vertical extent;
``bbox``        the full box, so a consumer can re-derive anything else;
``joint``       the door's joint prim path when the asset authors one.

The stage must be the METRE-scale composed scene (``scene_preview_metric.usd``), i.e. BEFORE ``open_doors --apply``
deactivates the panels -- once the doors are open the geometry is gone and only this file remembers it.

Usage::

    python3 scripts/host/extract_doors.py --usd <scene>/scene_preview_metric.usd --out <scene>/doors.yaml
    python3 scripts/host/extract_doors.py --scene grscenes:<id>          # finds the scene and writes beside it

Exit codes: 0 wrote (or 1 record set), 1 no doors found, 2 bad args.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

SCHEMA_VERSION = 1
MIN_HUMAN_WIDTH_M = 0.5  # narrower than this is a cabinet door, a window shutter or trim -- reported, not used


def unit_axis(dx: float, dy: float) -> tuple[tuple[float, float], float, float]:
    """Normal (along the thin horizontal axis), width (along the door line) and thickness for a box ``dx`` x ``dy``."""
    if dx <= 0.0 and dy <= 0.0:
        raise ValueError(f"degenerate door box dx={dx} dy={dy}")
    if dx <= dy:  # thin in x -> the door line runs along y, the normal is +x
        return (1.0, 0.0), dy, dx
    return (0.0, 1.0), dx, dy


def door_id(path: str) -> str:
    """Stable slug from a prim path: the last two path components, non-alphanumerics collapsed to ``_``."""
    parts = [p for p in path.strip("/").split("/") if p][-2:]
    slug = "_".join(parts).lower()
    out = "".join(ch if ch.isalnum() else "_" for ch in slug)
    while "__" in out:
        out = out.replace("__", "_")
    return out.strip("_") or "door"


def door_record(prim: dict[str, Any]) -> dict[str, Any]:
    """Reduce one ``open_doors.find_doors`` entry (with ``bounds_min``/``bounds_max``) to a doorway record."""
    lo, hi = prim["bounds_min"], prim["bounds_max"]
    dx = float(hi[0]) - float(lo[0])
    dy = float(hi[1]) - float(lo[1])
    dz = float(hi[2]) - float(lo[2])
    normal, width, thickness = unit_axis(dx, dy)
    return {
        "id": door_id(prim["path"]),
        "prim": prim["path"],
        "center_xy": [round((float(lo[0]) + float(hi[0])) / 2.0, 3), round((float(lo[1]) + float(hi[1])) / 2.0, 3)],
        "normal": [round(normal[0], 3), round(normal[1], 3)],
        "width_m": round(width, 3),
        "thickness_m": round(thickness, 3),
        "height_m": round(dz, 3),
        "bbox": [[round(float(v), 3) for v in lo], [round(float(v), 3) for v in hi]],
        "joint": (prim.get("joints") or [None])[0],
        "passable": bool(width >= MIN_HUMAN_WIDTH_M),
    }


def unique_ids(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Make ids unique by appending an index to repeats (two doors can share their last two path components)."""
    seen: dict[str, int] = {}
    for rec in records:
        base = rec["id"]
        seen[base] = seen.get(base, 0) + 1
        if seen[base] > 1:
            rec["id"] = f"{base}_{seen[base]}"
    return records


def collect(stage: Any) -> list[dict[str, Any]]:
    """Door records for a pxr stage, using ``open_doors``' selection and world bounds."""
    from open_doors import find_doors
    from pxr import UsdGeom

    records = []
    for prim in find_doors(stage):
        path = prim["path"]
        usd_prim = stage.GetPrimAtPath(path)
        box = UsdGeom.Imageable(usd_prim).ComputeWorldBound(0.0, UsdGeom.Tokens.default_)
        rng = box.GetBox()
        if rng is None or rng.IsEmpty():
            continue
        prim = dict(prim, bounds_min=list(rng.GetMin()), bounds_max=list(rng.GetMax()))
        try:
            records.append(door_record(prim))
        except ValueError:
            continue
    return unique_ids(records)


def document(scene_usd: Path, records: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "scene_usd": str(scene_usd),
        "source": "door prims (open_doors.find_doors); boxes are world-space metres",
        "units": "m",
        "min_human_width_m": MIN_HUMAN_WIDTH_M,
        "count": len(records),
        "passable_count": sum(1 for r in records if r["passable"]),
        "doors": records,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--usd", help="the composed METRE scene (scene_preview_metric.usd)")
    group.add_argument("--scene", help="grscenes:<folder>; resolves scene_preview_metric.usd beside the scene")
    parser.add_argument("--out", default=None, help="doors.yaml path (default: beside the scene USD)")
    parser.add_argument("--json", default=None, help="also write the raw report here")
    args = parser.parse_args(argv)

    from pxr import Usd

    if args.scene:
        from common.cerberus_worlds.arena_assets import find_scene

        usd_path = find_scene(args.scene).folder / "scene_preview_metric.usd"
    else:
        usd_path = Path(args.usd).expanduser().resolve()
    if not usd_path.is_file():
        print(f"extract_doors: no such stage {usd_path}", file=sys.stderr)
        return 2
    stage = Usd.Stage.Open(str(usd_path))
    if stage is None:
        print(f"extract_doors: cannot open {usd_path}", file=sys.stderr)
        return 2

    doc = document(usd_path, collect(stage))
    out = Path(args.out) if args.out else usd_path.parent / "doors.yaml"
    import yaml

    out.write_text(yaml.safe_dump(doc, sort_keys=False, allow_unicode=True))
    if args.json:
        Path(args.json).write_text(json.dumps(doc, indent=2) + "\n")
    for d in doc["doors"]:
        print(f"[doors] {d['id']:<28s} centre=({d['center_xy'][0]:7.2f},{d['center_xy'][1]:7.2f}) "
              f"width={d['width_m']:5.2f} thick={d['thickness_m']:5.2f} normal={d['normal']} "
              f"passable={d['passable']}")
    print(f"[doors] {doc['count']} doorway(s), {doc['passable_count']} passable -> {out}")
    return 0 if doc["count"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
