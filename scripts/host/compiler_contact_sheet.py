#!/usr/bin/env python3
"""Contact sheet for a candidate set: one top-down map and one still per scene, with the measured numbers underneath.

Why a sheet and not a table: "pick the ones that look different" is a visual judgement, and the numbers that matter
(triangles, free fraction, aisle width, reachability) are only useful next to the picture they describe.

What it draws, per scene, with no simulator needed for the left half:

* **top-down map** -- rasterised from the package's ``occupancy.npz`` with the planner's own colours (free white, blocked
  black, unknown grey, the inflated band tinted red), so the picture and the grid the planner uses are the same thing;
* **still** -- the package's ``stills/`` image when the ``lighting`` stage ran, else a placeholder that SAYS it is missing
  (never a blank panel that looks like a render);
* a caption: scene id, category, the heuristic kind, variant, layout, triangles, free fraction, aisle p50/p90, rooms,
  passable doors, reachability (harness legs), status.

    python3 scripts/host/compiler_contact_sheet.py --compiled <root> --out sheet.png --csv rows.csv \
        --scenes id1 id2 ...          # or --all

Exit codes: 0 wrote, 1 nothing to draw (no packages).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

CELL_W, CELL_H = 360, 300
MAP_H = 210


def _row_for(package: Path) -> dict:
    """The catalogue row a package already wrote (report.json) or a minimal one from the manifest."""
    report = package / "report.json"
    if report.is_file():
        data = json.loads(report.read_text(encoding="utf-8"))
        row = data.get("catalogue") or {}
        if row:
            return row
    manifest = json.loads((package / "manifest.json").read_text(encoding="utf-8"))
    return {"scene_id": (manifest.get("scene") or {}).get("scene_id", package.parent.name),
            "category": (manifest.get("scene") or {}).get("category", ""),
            "status": manifest.get("status", "")}


def _map_png(package: Path, out: Path) -> Path | None:
    """Top-down PNG from the package grid, using planning.occupancy's own preview (same colours as every other map)."""
    npz = package / "occupancy.npz"
    if not npz.is_file():
        return None
    from planning.occupancy import load_npz, save_preview_png

    grid = load_npz(npz)
    return save_preview_png(grid, out, title="")


def _still(package: Path) -> Path | None:
    stills = package / "stills"
    if not stills.is_dir():
        return None
    for pattern in ("still_*.png", "smoke.png"):
        found = sorted(stills.glob(pattern))
        if found:
            return found[0]
    return None


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--compiled", required=True, help="compiled package root")
    p.add_argument("--out", required=True, help="contact sheet PNG")
    p.add_argument("--csv-out", default=None, help="also write the caption rows as CSV")
    p.add_argument("--scenes", nargs="*", default=None, help="scene ids to draw (default: every package)")
    p.add_argument("--all", action="store_true", help="draw every package (default when --scenes is empty)")
    p.add_argument("--columns", type=int, default=4)
    args = p.parse_args(argv)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.image as mpimg
    import matplotlib.pyplot as plt
    import numpy as np

    root = Path(args.compiled)
    packages = sorted(p.parent for p in root.glob("*/*/*/manifest.json"))
    if args.scenes:
        wanted = set(args.scenes)
        packages = [pkg for pkg in packages if pkg.parent.name in wanted]
    if not packages:
        print("no packages to draw", file=sys.stderr)
        return 1

    work = Path(args.out).parent / "_sheet_maps"
    work.mkdir(parents=True, exist_ok=True)
    rows = []
    for pkg in packages:
        row = _row_for(pkg)
        row["_map"] = _map_png(pkg, work / f"{pkg.parent.name}.png")
        row["_still"] = _still(pkg)
        rows.append(row)

    cols = max(1, int(args.columns))
    n = len(rows)
    rows_n = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows_n * 1, cols, figsize=(cols * 4.2, rows_n * 4.4), squeeze=False)
    for index, row in enumerate(rows):
        ax_map = axes[index // cols][index % cols]
        ax_map.axis("off")
        if row.get("_map"):
            ax_map.imshow(mpimg.imread(row["_map"]))
        else:
            ax_map.text(0.5, 0.5, "no grid", ha="center", va="center", fontsize=9, color="0.4")
        kind = row.get("commercial_kind_heuristic") or row.get("category") or ""
        tour = "-"
        if row.get("tour_attempted"):
            tour = f"{row.get('tour_reachable')}/{row.get('tour_attempted')} legs"
        caption = (
            f"{row.get('scene_id')}\n"
            f"{kind} | {row.get('usd_variant') or '?'} | {row.get('layout_type') or '?'}\n"
            f"{row.get('triangles') or '?'} tris | free {row.get('free_fraction') or '?'}\n"
            f"aisle p50/p90 {row.get('aisle_p50_m') or '?'}/{row.get('aisle_p90_m') or '?'} m | "
            f"rooms {row.get('rooms') or '?'}\n"
            f"doors {row.get('passable_doors') or '?'}/{row.get('doors') or '?'} passable | {tour}\n"
            f"{row.get('status')}"
        )
        has_still = row.get("_still") is not None
        ax_map.set_title(caption + ("" if has_still else "\n(still: lighting not run)"),
                         fontsize=6.4, loc="left", color="black" if has_still else "0.35")
    for index in range(n, rows_n * cols):
        axes[index // cols][index % cols].axis("off")
    fig.suptitle(f"Scene candidates: top-down map per compiled package ({n} scenes)", fontsize=11)
    fig.tight_layout()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)

    # a second sheet: the stills, when the lighting stage has produced them
    still_rows = [r for r in rows if r.get("_still")]
    if still_rows:
        fig2, axes2 = plt.subplots(max(1, (len(still_rows) + cols - 1) // cols), cols,
                                   figsize=(cols * 4.2, max(1, (len(still_rows) + cols - 1) // cols) * 3.2),
                                   squeeze=False)
        for index, row in enumerate(still_rows):
            ax = axes2[index // cols][index % cols]
            ax.axis("off")
            ax.imshow(mpimg.imread(row["_still"]))
            ax.set_title(f"{row.get('scene_id')} | {row.get('commercial_kind_heuristic') or row.get('category')}",
                         fontsize=6.5, loc="left")
        for index in range(len(still_rows), axes2.size):
            axes2[index // cols][index % cols].axis("off")
        stills_out = out.with_name(out.stem + "_stills.png")
        fig2.tight_layout()
        fig2.savefig(stills_out, dpi=150)
        plt.close(fig2)
        print(f"wrote {stills_out}")

    if args.csv_out:
        fields = ["scene_id", "category", "commercial_kind_heuristic", "usd_variant", "layout_type", "triangles",
                  "free_fraction", "aisle_p50_m", "aisle_p90_m", "rooms", "doors", "passable_doors",
                  "tour_reachable", "tour_attempted", "status"]
        with open(args.csv_out, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            for row in rows:
                writer.writerow({k: row.get(k) for k in fields})
    print(f"wrote {out} ({n} scenes, {len(still_rows)} with a still)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
