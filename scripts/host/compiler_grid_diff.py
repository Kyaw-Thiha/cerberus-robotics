#!/usr/bin/env python3
"""Why does the band grid block fewer cells than the full-scene grid? Name the rule, cell by cell.

``validate`` gates on blocked-cell recall, and when it fails the next question is always the same: which of the full
scene's blocks did the band lose, and under which rule. This script answers it with the rasteriser's own diagnostics:
both grids are built on the SAME frame (the package's), and the cells that disagree are counted by reason.

    python3 scripts/host/compiler_grid_diff.py --package <compiled>/grscenes/<id>/<hash> --out diff.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--package", required=True)
    p.add_argument("--out", default=None)
    p.add_argument("--limit", type=int, default=12, help="how many example cells to print")
    args = p.parse_args(argv)

    import numpy as np
    import yaml

    from common.cerberus_worlds.compiler.stages.occupancy import build_from_band
    from common.cerberus_worlds.compiler.types import Profile, SceneRef
    from planning.occupancy import REASON_NAMES, load_npz

    package = Path(args.package)
    manifest = json.loads((package / "manifest.json").read_text(encoding="utf-8"))
    meta = yaml.safe_load((package / "occupancy.meta.yaml").read_text(encoding="utf-8"))
    frame = meta["frame"]
    band = load_npz(package / "occupancy.npz")

    class _Ctx:
        def __init__(self) -> None:
            self.profile = Profile.load()
            self.scene = SceneRef.from_dict(manifest["scene"])
            self._guard = None

        @property
        def guard(self):
            from common.cerberus_worlds.compiler.budget import Budget, StageGuard

            if self._guard is None:
                self._guard = StageGuard("diff", Budget())
            return self._guard

    # both grids through the SAME rasteriser call, with diagnostics, on the band grid's frame: the band mesh (what the
    # package ships) and the whole scene (what the band must not lose). build_grid is used rather than the streaming
    # accumulator because only build_grid returns the per-cell reason labels; the host has the RAM for one house.
    from planning.occupancy import build_grid, scene_triangles_m

    source = manifest["source_usd"]
    band_points, band_faces = scene_triangles_m(package / "band_mesh.usd")
    full_points, full_faces = scene_triangles_m(source)
    both = {}
    for label, (points, faces) in (("band", (band_points, band_faces)), ("full", (full_points, full_faces))):
        both[label] = build_grid(points, faces, config=band.config, floor_z=float(frame["floor_z"]),
                                 origin_xy=frame["origin_xy"], shape=tuple(frame["shape"]), collect_diagnostics=True)
    full = both["full"]
    stats = {"band_triangles": len(band_faces), "full_triangles": len(full_faces)}
    from planning.occupancy import REASON_NAMES

    band = both["band"]
    missed = (full.grid == 1) & (band.grid != 1)
    extra = (band.grid == 1) & (full.grid != 1)
    ys, xs = np.nonzero(missed)
    ox, oy = float(frame["origin_xy"][0]), float(frame["origin_xy"][1])
    res = float(frame["resolution_m"])
    band_detail = (manifest["stages"].get("band_geometry") or {}).get("detail") or {}
    categories = full.diagnostics["category"]
    reason_counts: dict[str, int] = {}
    for y, x in zip(ys, xs):
        name = REASON_NAMES[int(categories[y, x])]
        reason_counts[name] = reason_counts.get(name, 0) + 1
    band_categories = band.diagnostics["category"]
    band_reason_counts: dict[str, int] = {}
    for y, x in zip(*np.nonzero((band.grid == 1) & (full.grid != 1))):
        name = REASON_NAMES[int(band_categories[y, x])]
        band_reason_counts[name] = band_reason_counts.get(name, 0) + 1
    report = {
        "package": str(package),
        "missed_reasons_in_full": dict(sorted(reason_counts.items(), key=lambda kv: -kv[1])),
        "extra_reasons_in_band": dict(sorted(band_reason_counts.items(), key=lambda kv: -kv[1])),
        "full": {"free": round(float((full.grid == 0).mean()), 4), **stats},
        "band": {"free": round(float((band.grid == 0).mean()), 4)},
        "missed_blocked_cells": int(missed.sum()),
        "extra_blocked_cells": int(extra.sum()),
        "band_geometry": {k: band_detail.get(k) for k in ("faces_in_band", "faces_out", "skipped_high_up_prims",
                                                          "skipped_below_floor_prims", "skipped_backdrop_prims",
                                                          "band_m")},
        "band_tags": band_detail.get("tags"),
        "examples": [
            {"xy": [round(ox + (x + 0.5) * res, 2), round(oy + (y + 0.5) * res, 2)],
             "full": int(full.grid[y, x]), "band": int(band.grid[y, x])}
            for y, x in list(zip(ys, xs))[: args.limit]
        ],
        "reason_hint": "cells blocked in the full scene and free in the band: the band dropped the geometry that "
                       f"blocked them (band kept {band_detail.get('faces_out')} of "
                       f"{band_detail.get('faces_in_band')} in-band faces)",
        "reason_names": {int(k): v for k, v in REASON_NAMES.items()},
    }
    text = json.dumps(report, indent=2) + "\n"
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print(text[:4000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
