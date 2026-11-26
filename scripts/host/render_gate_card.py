#!/usr/bin/env python3
"""The plain results card: one line per delivered clip, its gate tier, and the numbers behind it.

The showcase needs a card a reviewer can check without watching anything: which clip is PASS and which is SOFT, at
what native frame rate, what share of frames passed the exposure band, how much of the tour the robot spent
standing, whether it fell, how far into a wall it got, and -- when the limiter A/B has been summarised -- the two
limiter lines. No chartjunk, no unverified numbers: every field comes from the clip's own ``.qa.json``, the run's
``penetration_audit.json`` next to it, or the A/B summary file.

Usage::

    python3 scripts/host/render_gate_card.py --clips outputs/videos/2026-11-25_s10 \
        --ab outputs/scratch/limiter_ab/summary.json --out outputs/videos/2026-11-25_s10/results.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

TIER_COLOURS = {"PASS": "#2E7D32", "SOFT": "#B26A00", "FAIL": "#B00020"}
COLUMNS = ("clip", "tier", "native fps", "still share", "standing", "fall", "penetration", "arm stowed")


def _penetration(clip_stem: Path) -> str:
    """Steps and worst depth from the run's audit, or a dash when the audit has not been run."""
    for name in (f"{clip_stem.name}.penetration_audit.json", "penetration_audit.json"):
        path = clip_stem.parent / name
        if path.is_file():
            audit = json.loads(path.read_text(encoding="utf-8"))
            steps = int(audit.get("penetrating_steps", 0))
            total = int(audit.get("steps", 0) or 0)
            share = f"{steps / total:.2%}" if total else "?"
            return f"{share} of steps, {audit.get('max_depth_m', '?')} m"
    return "--"


def row_for(qa: dict[str, Any], clip_path: Path | None = None) -> dict[str, Any]:
    """One card row from a clip's gate json."""
    media = qa.get("media") or {}
    v3 = qa.get("gate_v3") or {}
    motion = v3.get("motion") or {}
    fall = v3.get("fall") or {}
    stowed = v3.get("arm_stowed") or {}
    still = qa.get("still_share_passed")
    arm = "--"
    if not stowed.get("skipped"):
        deviations = stowed.get("max_deviation_rad") or []
        peaks = stowed.get("peak_to_peak_rad") or []
        if deviations and peaks:
            arm = f"{max(deviations):.3f} / {max(peaks):.3f} rad"
        elif stowed.get("reason"):
            arm = "not checkable"
    name = Path(qa.get("clip", "")).name or (clip_path.name if clip_path else "?")
    name = name.removesuffix(".mp4")
    return {
        "clip": name,
        "tier": qa.get("tier", "?"),
        "native fps": f"{media.get('fps', '?')}",
        "still share": f"{still:.0%}" if isinstance(still, (int, float)) else "--",
        "standing": f"{motion.get('stationary_fraction', 0):.0%}" if motion else "--",
        "fall": "yes" if fall.get("fallen") else "none",
        "penetration": _penetration(Path(qa["clip"]).with_suffix("")) if qa.get("clip") else "--",
        "arm stowed": arm,
        "soft_notes": len(qa.get("soft_problems") or []),
        "hard_problems": len(qa.get("problems") or []),
    }


def collect(clips_dir: Path) -> list[dict[str, Any]]:
    """Every ``*.qa.json`` in the folder, sorted by file name (the clips are numbered)."""
    rows = []
    for path in sorted(clips_dir.glob("*.qa.json")):
        qa = json.loads(path.read_text(encoding="utf-8"))
        rows.append(row_for(qa, path.with_suffix("")))
    return rows


def render(rows: list[dict[str, Any]], out: Path, *, ab: dict[str, Any] | None = None,
           title: str = "Session 10 clips: gate tier and the numbers behind it") -> Path:
    height = 2.2 + 0.35 * max(len(rows), 1) + (0.6 if ab else 0.0)
    fig, ax = plt.subplots(figsize=(16, height), dpi=200)
    ax.axis("off")
    ax.set_title(title, fontsize=13, loc="left", pad=14)
    table = [[row.get(column, "") for column in COLUMNS] for row in rows]
    cell = ax.table(cellText=table, colLabels=list(COLUMNS), loc="upper left", cellLoc="left",
                    colColours=["#F0F0F0"] * len(COLUMNS), bbox=[0.0, 0.30, 1.0, 0.60])
    cell.auto_set_font_size(False)
    cell.set_fontsize(9.0)
    cell.auto_set_column_width(col=list(range(len(COLUMNS))))
    cell.scale(1.0, 1.3)
    for index, row in enumerate(rows, start=1):
        colour = TIER_COLOURS.get(str(row.get("tier")), "#000000")
        cell[(index, 1)].set_text_props(color=colour, weight="bold")
    footer = []
    if rows:
        passes = sum(1 for row in rows if row.get("tier") == "PASS")
        softs = sum(1 for row in rows if row.get("tier") == "SOFT")
        footer.append(f"{len(rows)} clip(s): {passes} PASS, {softs} SOFT. SOFT means deliverable with the listed "
                      f"soft-gate notes; FAIL is never delivered.")
        footer.append("Tier, exposure and motion from each clip's .qa.json; penetration from the run's "
                      "penetration_audit.json; arm stowed = worst joint deviation / peak to peak against the "
                      "contract pose (0.10 rad tolerance).")
    if ab and ab.get("line"):
        footer.append(ab["line"])
    for line_index, line in enumerate(footer):
        fig.text(0.01, 0.03 + 0.045 * (len(footer) - line_index - 1), line, fontsize=8, color="#444444",
                 family="monospace" if "limiter" in line else None)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--clips", required=True, help="folder of delivered clips with their .qa.json")
    parser.add_argument("--ab", default=None, help="limiter_ab_summary.py json (optional)")
    parser.add_argument("--out", default=None)
    parser.add_argument("--json", dest="json_out", default=None, help="also write the collected rows")
    args = parser.parse_args(argv)
    rows = collect(Path(args.clips))
    ab = json.loads(Path(args.ab).read_text(encoding="utf-8")) if args.ab else None
    out = Path(args.out or Path(args.clips) / "results.png")
    render(rows, out, ab=ab)
    if args.json_out:
        Path(args.json_out).write_text(json.dumps({"rows": rows, "ab": ab}, indent=2) + "\n", encoding="utf-8")
    print(f"[results] {len(rows)} clip(s) -> {out}")
    for row in rows:
        print(f"  {row['tier']:4s} {row['clip']}  fps {row['native fps']}  still {row['still share']}  "
              f"standing {row['standing']}  fall {row['fall']}  penetration {row['penetration']}")
    return 0 if rows else 1


if __name__ == "__main__":
    raise SystemExit(main())
