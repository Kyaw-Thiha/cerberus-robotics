#!/usr/bin/env python3
"""List room-like prims in a scene stage (names + world bounds), so a tour route can target real rooms.

GRScenes homes carry their rooms as named prims/groups; the tour wants stops in rooms, not arbitrary farthest
points. This is a read-only inventory (pxr, no Kit): name, path, world-space bbox and centre.

Usage:
  python3 scripts/host/inspect_rooms.py --usd <scene>/scene_preview_metric.usd --json rooms.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOM_WORDS = ("room", "bedroom", "kitchen", "bath", "living", "dining", "office", "corridor", "hall",
              "lounge", "study", "closet", "toilet", "garage", "balcony", "stair")


def main(argv: list[str] | None = None) -> int:
    from pxr import Usd, UsdGeom

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--usd", required=True)
    parser.add_argument("--json", default=None)
    args = parser.parse_args(argv)
    stage = Usd.Stage.Open(str(Path(args.usd).expanduser().resolve()))
    if stage is None:
        print(f"inspect_rooms: cannot open {args.usd}", file=sys.stderr)
        return 2
    found = []
    for prim in stage.Traverse():
        label = f"{prim.GetName()} {prim.GetPath()}"
        if not any(word in label.lower() for word in ROOM_WORDS):
            continue
        box = None
        try:
            bound = UsdGeom.Imageable(prim).ComputeWorldBound(0.0, UsdGeom.Tokens.default_)
            if bound.GetBox() is not None:
                b = bound.GetBox()
                centre = (b.GetMin() + b.GetMax()) / 2.0
                size = b.GetSize()
                box = {"centre": [round(float(centre[i]), 3) for i in range(3)],
                       "size": [round(float(size[i]), 3) for i in range(3)]}
        except Exception:  # noqa: BLE001 - keep the name even without bounds
            box = None
        found.append({"path": str(prim.GetPath()), "name": prim.GetName(),
                      "type": str(prim.GetTypeName()), "bbox": box})
    if args.json:
        Path(args.json).write_text(json.dumps(found, indent=2) + "\n")
    for item in found:
        print(f"[room] {item['path']}  {item['bbox']}", flush=True)
    print(f"[room] {len(found)} room-like prims", flush=True)
    return 0 if found else 1


if __name__ == "__main__":
    raise SystemExit(main())
