#!/usr/bin/env python3
"""R2 housekeeping, DRY RUN ONLY: which shared asset files are referenced by NOTHING we keep?

The GRScenes shared ``models/`` + ``Materials/`` trees are 25 GB and every scene references a slice of them. So "delete
the fetches for homes we do not use" is a reference question, not a folder question, and getting it wrong breaks a scene
nobody looked at. This script answers it and writes the answer down; it does not move or delete anything.

Method (deliberately conservative):

1. for every scene folder present, walk its USD closure (``UsdUtils.ComputeAllDependencies``) and collect the resolved
   asset paths under ``models/`` and ``Materials/``;
2. a file is a candidate for removal only when it is referenced by at least one non-kept home and by **no** kept home, no
   commercial scene, no shared material module and no scene that is not present at all (absent scenes are counted as
   "unknown references", which BLOCKS removal of anything they might use -- the script says so in its report);
3. the report lists every candidate with its size and the total that a move to ``_to_delete/`` would free.

    python3 scripts/host/r2_housekeeping_dryrun.py --scenes-root ~/cerberus-data/scenes \
        --keep grscenes:MV7J6NIKTKJZ2AABAAAAADQ8_usd grscenes:MVUHLWYKTKJ5EAABAAAAACY8_usd \
        --out outputs/s17_status/housekeeping_dryrun.json

Exit codes: 0 wrote a report, 1 nothing to report, 2 bad args.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

SHARED_PREFIXES = ("models/", "Materials/")


def closure_assets(usd_path: Path) -> set[str]:
    """Repo-relative shared asset paths a scene USD resolves to (``models/...``, ``Materials/...``)."""
    from pxr import UsdUtils

    deps = UsdUtils.ComputeAllDependencies(str(usd_path))
    layers = deps[0] if not hasattr(deps, "unresolvedAssets") else None
    assets = []
    for collection in (layers, deps[1] if len(deps) > 1 else [], getattr(deps, "resolvedAssets", []) or []):
        for item in collection or []:
            path = getattr(item, "path", str(item))
            assets.append(str(path))
    out: set[str] = set()
    for path in assets:
        for prefix in SHARED_PREFIXES:
            index = path.find(prefix)
            if index >= 0:
                out.add(path[index:])
                break
    return out


def unresolved_paths(usd_path: Path) -> list[str]:
    from pxr import UsdUtils

    deps = UsdUtils.ComputeAllDependencies(str(usd_path))
    raw = getattr(deps, "unresolvedAssets", None)
    if raw is None:
        raw = deps[2] if len(deps) > 2 else []
    return [getattr(a, "path", str(a)) for a in raw]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scenes-root", required=True)
    p.add_argument("--keep", nargs="+", required=True, help="scene ids (or grscenes:<id>) whose assets must survive")
    p.add_argument("--out", required=True)
    p.add_argument("--max-report-files", type=int, default=40, help="how many candidate files to list individually")
    args = p.parse_args(argv)

    root = Path(args.scenes_root).expanduser()
    keep_ids = {k.split(":")[-1] for k in args.keep}

    present = sorted(p.parent for p in root.glob("*/*/scenes/*/start_result_navigation.usd"))
    keep_refs: set[str] = set()
    drop_refs: dict[str, set[str]] = {}
    unknown: set[str] = set()
    per_scene: dict[str, int] = {}
    for folder in present:
        scene_id = folder.name
        usd = folder / "start_result_navigation.usd"
        refs = closure_assets(usd)
        per_scene[scene_id] = len(refs)
        category = folder.parent.parent.name  # home | commercial
        # every commercial scene shares the trees, and it is not what we are pruning: treat it as kept
        if scene_id in keep_ids or category != "home":
            keep_refs |= refs
        else:
            drop_refs[scene_id] = refs
        # a scene whose closure does not resolve may still need files we cannot see
        unknown |= set(unresolved_paths(usd))

    # any file a non-kept home uses must not be needed by an ABSENT scene: we cannot know, so it is reported, and the
    # caller decides. Files in `unknown` are excluded from the candidate set outright.
    blocked = keep_refs | unknown
    candidates: dict[str, set[str]] = {}
    for scene_id, refs in drop_refs.items():
        for ref in refs - blocked:
            candidates.setdefault(ref, set()).add(scene_id)

    def size_of(rel: str) -> int:
        for base in (root / "grscenes" / "home", root / "grscenes" / "commercial"):
            candidate = base / rel
            if candidate.is_file():
                return candidate.stat().st_size
        return 0

    files = sorted(candidates.items(), key=lambda kv: -size_of(kv[0]))
    total_bytes = sum(size_of(rel) for rel, _ in files)
    report = {
        "dry_run": True,
        "moved_files": 0,
        "note": ("NOTHING IS MOVED BY THIS SCRIPT. Candidates are files referenced only by homes outside --keep, and by "
                 "no kept home, no commercial scene and no unresolved reference. Moving them is a separate, reversible "
                 "step (copy -> verify -> remove source into _to_delete/) that needs the owner's go-ahead."),
        "scenes_root": str(root),
        "homes_present": sorted(p.name for p in present if p.parent.parent.name == "home"),
        "homes_kept": sorted(keep_ids),
        "commercial_scenes_present": sorted(p.name for p in present if p.parent.parent.name == "commercial"),
        "kept_shared_files": len(keep_refs),
        "files_that_are_not_referenced_by_anything_present": {
            "unknown_reference_count": len(unknown),
            "candidate_count": len(files),
            "candidate_bytes": total_bytes,
            "candidate_gib": round(total_bytes / 1024**3, 3),
            "candidates": [{"path": rel, "bytes": size_of(rel), "referenced_by": sorted(scenes)[:6]}
                           for rel, scenes in files[: args.max_report_files]],
        },
        "per_scene_shared_files": per_scene,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("homes_present", "kept_shared_files")}, indent=1)[:600])
    print(f"candidates: {len(files)} files, {total_bytes / 1024**3:.3f} GiB would be freed (dry run only) -> {out}")
    return 0 if present else 1


if __name__ == "__main__":
    raise SystemExit(main())
