"""``showcase`` command line: build a film, run the checks, or render a contact sheet.

    python3 -m showcase.cli build --plan configs/films/film_plan_s17b.yaml --data DIR --out DIR [--film short]
    python3 -m showcase.cli check --plan ... --copy ... --style ...
    python3 -m showcase.cli sheet --frames DIR --out PNG [--cols 6]

Run it with ``scripts`` on ``sys.path`` (``pytest.ini`` already sets that): ``PYTHONPATH=scripts python3 -m showcase.cli ...``
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .cerberus import readers
from .cerberus.readers import DEFAULT_COPY, DEFAULT_PLAN, DEFAULT_STYLE
from .engine import compose
from .engine.qa import dashes, overlap, residue
from .engine.qa.contact_sheet import sheet


def cmd_build(args) -> int:
    bundle = readers.load_bundle(args.plan, args.data, args.copy, args.style)
    keys = [args.film] if args.film else None
    only = [s.strip() for s in args.only.split(",") if s.strip()] or None
    result = compose.build_all(bundle, Path(args.out), keys=keys, only=only, force=args.force)
    print(json.dumps({"films": {k: v["duration_s"] for k, v in result["films"].items()}}, indent=2))
    return 0


def cmd_check(args) -> int:
    """Copy scan, beat overlap test and (if a built folder is given) the beat-residue check."""
    from .engine.beats import beat_layout
    from .engine.style import Style

    problems = dashes.scan_copy(args.copy)
    bundle = readers.load_bundle(args.plan, args.data, args.copy, args.style)
    style = Style(args.style)
    for beat in sorted({c.beat for c in bundle.chapters.values() if c.beat}):
        problems += [f"{beat}: overlap {p}" for p in overlap.check_overlaps(beat_layout(style, bundle.copy, beat))]
    if args.out and Path(args.out).is_dir():
        problems += [f"residue {r['stem']}: {r['max_diff']} > {residue.THRESHOLD}"
                     for r in residue.check_residue(Path(args.out)) if r.get("fail")]
    for line in problems:
        print(f"[check] FAIL {line}")
    print(f"[check] {'clean' if not problems else str(len(problems)) + ' problems'}")
    return 0 if not problems else 1


def cmd_sheet(args) -> int:
    frames = sorted(Path(args.frames).glob("*.png"))
    out = sheet(frames, Path(args.out), cols=args.cols, tile=tuple(int(v) for v in args.tile.split("x")),
                title=args.title, t0=args.t0, step=args.step)
    print(f"[sheet] {len(frames)} frames -> {out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    build = sub.add_parser("build", help="build the chapters and films from a recording bundle")
    build.add_argument("--plan", default=str(DEFAULT_PLAN))
    build.add_argument("--data", default=None, help="folder with the recordings and _clips/")
    build.add_argument("--copy", default=str(DEFAULT_COPY))
    build.add_argument("--style", default=str(DEFAULT_STYLE))
    build.add_argument("--out", required=True)
    build.add_argument("--film", default="", help="short | extended (default: both)")
    build.add_argument("--only", default="", help="comma list of chapter stems")
    build.add_argument("--force", action="store_true")
    build.set_defaults(func=cmd_build)

    check = sub.add_parser("check", help="copy, overlap and residue checks")
    check.add_argument("--plan", default=str(DEFAULT_PLAN))
    check.add_argument("--data", default=None)
    check.add_argument("--copy", default=str(DEFAULT_COPY))
    check.add_argument("--style", default=str(DEFAULT_STYLE))
    check.add_argument("--out", default="", help="built film folder, for the residue check")
    check.set_defaults(func=cmd_check)

    contact = sub.add_parser("sheet", help="tile frames into a contact sheet")
    contact.add_argument("--frames", required=True)
    contact.add_argument("--out", required=True)
    contact.add_argument("--cols", type=int, default=6)
    contact.add_argument("--tile", default="480x540")
    contact.add_argument("--title", default="")
    contact.add_argument("--t0", type=float, default=0.0)
    contact.add_argument("--step", type=float, default=0.25)
    contact.set_defaults(func=cmd_sheet)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
