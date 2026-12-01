#!/usr/bin/env python3
"""Build the FLOOR-ONLY height-scan proxy of a GRScenes scene: ``<scene folder>/height_floor.usd`` (+ sidecar).

The locomotion policy was trained on flat ground, where its 187-cell downward height scan reads one constant floor
height. The existing ``scan_proxy.usd`` keeps walls and furniture so a downward ray sees obstacles -- but that is
exactly what the frozen policy never saw, and in the house it produces tall spikes at furniture and wall tops. This
proxy keeps only HORIZONTAL triangles at the floor level, so the scan at the same pose in the house matches the flat
training ground. The LiDAR keeps using ``scan_proxy.usd`` (it needs walls and furniture).

Needs only ``pxr`` (no Kit app). Usage::

    /isaac-sim/python.sh scripts/build_floor_proxy.py --scene grscenes:<id> [--floor-z 0.0] [--force]

Exit codes: 0 built or cached, 1 failure, 2 bad args.
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from common.cerberus_worlds import registry
from common.cerberus_worlds.scene_geometry import (
    HEIGHT_FLOOR_NAME,
    build_floor_proxy,
    floor_proxy_path,
)

PLAIN_USD_BACKEND = "plain_usd"
DEFAULT_BUDGET_S = 1800.0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scene", required=True, help="grscenes:<folder> (resolved through the plain_usd backend)")
    parser.add_argument("--floor-z", type=float, default=None,
                        help="main floor height in the scene frame, metres (default: the occupancy grid's)")
    parser.add_argument("--max-height", type=float, default=0.25, help="metres above the floor still counted as floor")
    parser.add_argument("--plane", action="store_true",
                        help="write a flat quad at --floor-z instead of the floor's own triangles: 2 triangles instead of "
                             "millions, and the height scanner only needs a reference height")
    parser.add_argument("--budget_s", type=float, default=DEFAULT_BUDGET_S)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", dest="dry_run", action="store_true")
    return parser


def occupancy_floor_z(scene_usd: Path) -> float | None:
    grid = scene_usd.parent / "occupancy.npz"
    if not grid.is_file():
        return None
    try:
        import numpy as np

        with np.load(grid, allow_pickle=False) as data:
            return float(data["floor_z"]) if "floor_z" in data else None
    except Exception:  # noqa: BLE001
        return None


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    from pod_guard import require_pod

    require_pod("build_floor_proxy.py")
    try:
        backend = registry.get_backend(PLAIN_USD_BACKEND)
        info = backend.describe_scene(backend.normalize_scene_ref(args.scene))
    except ValueError as e:
        print(f"[build_floor_proxy] ERROR: {e}", file=sys.stderr)
        return 2
    if not info.get("usd_path"):
        print(f"[build_floor_proxy] ERROR: {info.get('error') or 'scene has no USD'}", file=sys.stderr)
        return 2
    source = Path(info["usd_path"])
    proxy = floor_proxy_path(source)
    floor_z = args.floor_z if args.floor_z is not None else occupancy_floor_z(source)
    if floor_z is None:
        print("[build_floor_proxy] ERROR: no --floor-z and no occupancy grid to read it from", file=sys.stderr)
        return 2
    print(f"[build_floor_proxy] scene={args.scene} source={source} proxy={proxy}", flush=True)
    if args.dry_run:
        return 0
    sidecar = proxy.with_name("height_floor.json")
    if proxy.is_file() and sidecar.is_file() and not args.force:
        try:
            meta = json.loads(sidecar.read_text())
            if (meta.get("source_mtime_ns") == source.stat().st_mtime_ns
                    and meta.get("floor_z") == float(floor_z) and meta.get("max_height_m") == float(args.max_height)):
                print(f"[build_floor_proxy] up to date: {sidecar.read_text()}")
                return 0
        except (OSError, ValueError):
            pass
    try:
        meta = build_floor_proxy(source, proxy, floor_z=float(floor_z), max_height_m=float(args.max_height),
                                 budget_s=args.budget_s, plane=bool(args.plane))
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        print(f"[build_floor_proxy] ERROR: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    print(f"[build_floor_proxy] wrote {proxy} ({HEIGHT_FLOOR_NAME}): {json.dumps(meta, sort_keys=True)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
