#!/usr/bin/env python3
"""Catalogue the scenes of a GRScenes-100 archive by what they contain, reading only the small metadata files.

The scene ids are hashes and the dataset only labels scenes ``home`` or ``commercial``, so an office, a shop and a
restaurant cannot be told apart by name. Every scene ships a ``metadata.json`` (a few KB) that lists the model assets
it uses as ``models/<group>/<subgroup>/<kind>/<hash>/instance.usd``. This script reads the archive's central directory
over HTTP ranges (``remote_zip``), extracts ONLY those metadata files, and writes, per scene, the navigation-USD size
and the histogram of model kinds. Nothing large is downloaded and nothing is uploaded.

Usage (on the pod)::

    CERBERUS_ON_POD=1 python3 scripts/catalog_grscenes.py --category commercial --out catalog_commercial.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

KIND_DEPTH = 3  # models/<group>/<subgroup>/<kind>/<hash>/instance.usd -> index of <kind>


def model_kind(path: str) -> str | None:
    """The ``<kind>`` segment of a ``models/...`` asset path, or None when the path is not of that shape."""
    parts = path.strip("./").split("/")
    if len(parts) <= KIND_DEPTH + 1 or parts[0] != "models":
        return None
    return parts[KIND_DEPTH]


def kind_histogram(model_paths: list[str]) -> dict[str, int]:
    """Counts of model kinds over a metadata ``models`` list (every instance counts once), most common first."""
    counts = Counter(k for k in map(model_kind, model_paths) if k)
    return dict(counts.most_common())


def catalog(args: argparse.Namespace) -> list[dict]:
    import fetch_grscenes_to_r2 as fetch  # sibling script; the scripts directory is on sys.path when run directly

    parts, _ = fetch.CATEGORIES[args.category]
    info = fetch.fetch_hf_info(parts=parts)
    stage = Path(args.stage)
    stage.mkdir(parents=True, exist_ok=True)
    arc = fetch.open_archive(argparse.Namespace(all=False, skip_download=False), stage, info)
    members = fetch.list_members(arc)
    ranking = fetch.rank_scenes(members)
    extract_dir = stage / "extract"
    sizes = {m.name: m.size for m in members if not m.is_link}
    wanted = [f"{root}scenes/{sid}/metadata.json" for sid, _, _, root in ranking]
    wanted = [n for n in wanted if n in sizes]
    fetch.extract_needed(arc, wanted, sizes, extract_dir)
    rows = []
    for sid, size, usd, root in ranking:
        meta = fetch.read_scene_metadata(extract_dir, root, sid)
        models = meta.get("models", []) if isinstance(meta, dict) else []
        rows.append(
            {
                "scene_id": sid,
                "navigation_usd_bytes": size,
                "model_instances": len(models),
                "materials": len(meta.get("materials", [])) if isinstance(meta, dict) else 0,
                "kinds": kind_histogram(models),
            }
        )
    return rows


def main(argv: list[str] | None = None) -> int:
    from pod_guard import require_pod

    require_pod("catalog_grscenes.py")
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--category", choices=("home", "commercial"), default="commercial")
    p.add_argument("--stage", default="~/cerberus-data/gr_catalog", help="working directory for the metadata files")
    p.add_argument("--out", required=True, help="JSON file to write")
    p.add_argument("--top", type=int, default=8, help="kinds printed per scene")
    args = p.parse_args(argv)
    args.stage = str(Path(args.stage).expanduser())
    rows = catalog(args)
    Path(args.out).write_text(json.dumps(rows, indent=1) + "\n")
    for r in rows:
        top = ", ".join(f"{k}:{v}" for k, v in list(r["kinds"].items())[: args.top])
        print(f"{r['scene_id']}  nav={r['navigation_usd_bytes']:>9}  n={r['model_instances']:>4}  {top}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
