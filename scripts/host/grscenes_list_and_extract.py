#!/usr/bin/env python3
"""List every GRScenes-100 scene id, and fetch ONLY the scene folders a host is missing.

Why this exists: the compiler's catalogue has to name all 99 scenes even when a host holds only some of them, and a
scene folder is tiny (a few MB) next to the shared ``models/`` + ``Materials/`` trees (25 GB). So the two questions are
separate: "which scenes exist" (the archive's central directory, a few hundred KB of range requests) and "which shared
assets do they reference" (whatever is already on disk).

    python3 scripts/host/grscenes_list_and_extract.py --category home --list
    python3 scripts/host/grscenes_list_and_extract.py --category commercial --extract-missing \
        --dest ~/cerberus-data/scenes/grscenes/commercial --ids-file ids.txt

``--list`` prints one ``<category>,<scene_id>`` per line (the format ``compile-all --scenes-file`` reads).
``--extract-missing`` writes ``scenes/<id>_usd/**`` members for the ids that are not already present. It never fetches
``models/`` or ``Materials/``: a scene whose references do not resolve is the compiler's ``fetch_check`` verdict to make
("assets missing", with counts), not this script's to guess.

Reads through ``scripts/remote_zip.py`` (HTTP range requests, so only the members asked for are transferred) with the
rate limiting it already implements. Needs no credentials: the dataset is not gated.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import remote_zip  # scripts/ is on sys.path via pytest.ini or the repo root

HF_REPO = "InternRobotics/GRScenes"
HF_API = f"https://huggingface.co/api/datasets/{HF_REPO}"
HF_RESOLVE = f"https://huggingface.co/datasets/{HF_REPO}/resolve/main"
PARTS_DIR = "scenes/GRScenes-100"


def part_sizes(timeout: float = 60.0) -> dict[str, int]:
    """``{filename: bytes}`` for every archive part, from the dataset's file listing (no download)."""
    with urllib.request.urlopen(f"{HF_API}?blobs=true", timeout=timeout) as resp:
        data = json.load(resp)
    out: dict[str, int] = {}
    for entry in data.get("siblings", []):
        name = entry.get("rfilename", "")
        size = entry.get("size")
        if size and name.startswith(f"{PARTS_DIR}/"):
            out[name.split("/")[-1]] = int(size)
    return out


def archive_urls(category: str, sizes: dict[str, int]) -> tuple[list[str], list[int]]:
    """The part URLs in volume order (``.z01``, ``.z02``, ..., ``.zip``) and their sizes."""
    if category == "commercial":
        names = ["commercial_scenes.zip"]
    else:
        names = sorted((n for n in sizes if n.startswith("home_scenes")),
                       key=lambda n: (n.endswith(".zip"), n))
    missing = [n for n in names if n not in sizes]
    if missing:
        raise SystemExit(f"the dataset listing has no {', '.join(missing)} (has: {', '.join(sorted(sizes))[:300]})")
    return ([f"{HF_RESOLVE}/{PARTS_DIR}/{n}" for n in names], [sizes[n] for n in names])


def scene_ids(members) -> list[str]:
    """``<id>_usd`` folder names found in the archive (deduped, sorted)."""
    found = set()
    for member in members:
        name = member.name
        if name.startswith("scenes/") or "/scenes/" in name:
            prefix = name if name.startswith("scenes/") else name[: name.index("/scenes/") + len("/scenes/")]
            rest = name[len(prefix):]
            folder = rest.split("/", 1)[0]
            if folder.endswith("_usd"):
                found.add(folder)
    return sorted(found)


def by_name_for(archive):
    return {m.name: m for m in archive.members()}


#: Top-level names of the category root that are NOT the archive's wrapper folder.
CATEGORY_DIRS = ("models", "Materials", "scenes", "fetch")


def move_into_place(dest: Path) -> int:
    """Move ``<dest>/<archive top>/{models,Materials}`` to ``<dest>/{models,Materials}``; returns files moved.

    The archive wraps everything in ONE top folder (``home_scenes/``, ``commercial_scenes/``). The scene-folder path
    already moves ``scenes/``; the shared assets need the same move, or a fetched model lands at
    ``commercial_scenes/models/x/instance.usd`` while the USD closure looks for ``models/x/instance.usd``. Measured in
    session 17: the retail store's 906 model references were reported "missing" with every file present on disk,
    under the wrapper folder, which is the same class of path error as the ``models/models`` double prefix.
    """
    moved = 0
    if not dest.is_dir():
        return 0
    for top in [p for p in dest.iterdir() if p.is_dir() and p.name not in CATEGORY_DIRS]:
        for child in [c for c in top.iterdir() if c.is_dir() and c.name in ("models", "Materials")]:
            target = dest / child.name
            for src in sorted(child.rglob("*")):
                if not src.is_file():
                    continue
                out = target / src.relative_to(child)
                if out.exists():
                    continue
                out.parent.mkdir(parents=True, exist_ok=True)
                src.rename(out)
                moved += 1
            for folder in sorted(child.rglob("*"), reverse=True):
                if folder.is_dir() and not any(folder.iterdir()):
                    folder.rmdir()
            if not any(child.iterdir()):
                child.rmdir()
        if not any(top.iterdir()):
            top.rmdir()
    return moved


def _extract_missing_assets(archive, wanted: list[str], dest: Path, by_name: dict, args) -> int:
    """Fetch the shared files each scene's closure names but does not resolve.

    A scene folder is a few MB and the shared ``models/`` + ``Materials/`` trees are 25 GB, so a host that fetched only
    some scenes holds only the model instances those scenes referenced. This walks each scene's USD closure
    (``UsdUtils.ComputeAllDependencies``), collects the unresolved paths, maps them to archive members
    (``<top>/models/...``) and extracts exactly those. Idempotent: an already-present file resolves and is skipped.
    """
    from pxr import UsdUtils

    total_files = 0
    total_bytes = 0
    for scene_id in wanted:
        scene_usd = dest / "scenes" / scene_id / "start_result_navigation.usd"
        if not scene_usd.is_file():
            continue
        deps = UsdUtils.ComputeAllDependencies(str(scene_usd))
        raw = getattr(deps, "unresolvedAssets", None)
        if raw is None:
            raw = deps[2] if len(deps) > 2 else []
        unresolved = sorted({getattr(a, "path", str(a)) for a in raw})
        members = []
        for path in unresolved:
            tail = next((path[i:] for i in range(len(path)) if path[i:].startswith(("models/", "Materials/"))), None)
            if tail is None:
                continue
            for name in by_name:
                if name.endswith("/" + tail):
                    members.append(name)
                    break
        if not members:
            continue
        print(f"[grscenes] {scene_id}: {len(unresolved)} unresolved path(s), extracting {len(members)} member(s)",
              file=sys.stderr)
        total_bytes += archive.extract(members, dest)
        total_files += len(members)
        moved = move_into_place(dest)
        if moved:
            print(f"[grscenes] moved {moved} extracted file(s) out of the archive wrapper into the category root",
                  file=sys.stderr)
    print(f"[grscenes] extracted {total_files} shared file(s), {total_bytes / 1e6:.1f} MB", file=sys.stderr)
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--category", choices=("home", "commercial"), required=True)
    p.add_argument("--list", action="store_true", help="print '<category>,<scene_id>' per line and exit")
    p.add_argument("--extract-missing", action="store_true", help="fetch the scene folders not already in --dest")
    p.add_argument("--extract-missing-assets", action="store_true",
                   help="fetch the SHARED model/material files a scene's USD closure cannot resolve (needs pxr)")
    p.add_argument("--dest", default=None, help="dataset category root (<dest>/scenes/<id>_usd)")
    p.add_argument("--ids-file", default=None, help="limit to these ids (one per line)")
    p.add_argument("--ids-out", default=None, help="also write the id list here")
    p.add_argument("--rps", type=float, default=6.0, help="range requests per second (HF rate limits aggressively)")
    p.add_argument("--max-scenes", type=int, default=None, help="stop after N scenes (smoke test)")
    args = p.parse_args(argv)

    sizes = part_sizes()
    urls, vols_sizes = archive_urls(args.category, sizes)
    vols = remote_zip.HttpVolumes(urls, vols_sizes, requests_per_s=args.rps)
    archive = remote_zip.RemoteZip(vols)
    ids = scene_ids(archive.members())
    wanted = ids
    if args.ids_file:
        wanted = [line.strip() for line in Path(args.ids_file).read_text().splitlines()
                  if line.strip() and not line.startswith("#")]
    if args.max_scenes:
        wanted = wanted[: args.max_scenes]
    if args.ids_out:
        Path(args.ids_out).write_text("\n".join(f"{args.category},{i}" for i in wanted) + "\n", encoding="utf-8")
    print(f"[grscenes] archive has {len(ids)} scene folder(s) in {len(urls)} part(s); selected {len(wanted)}",
          file=sys.stderr)
    if args.list:
        for scene_id in wanted:
            print(f"{args.category},{scene_id}")
        return 0
    if args.extract_missing_assets:
        return _extract_missing_assets(archive, wanted, Path(args.dest).expanduser(), by_name_for(archive), args)
    if not args.extract_missing:
        print("nothing to do: pass --list, --extract-missing or --extract-missing-assets", file=sys.stderr)
        return 2
    if not args.dest:
        raise SystemExit("--extract-missing needs --dest")

    dest = Path(args.dest).expanduser()
    dest.mkdir(parents=True, exist_ok=True)
    by_name = {m.name: m for m in archive.members()}
    missing: list[str] = []
    for scene_id in wanted:
        folder = dest / "scenes" / scene_id
        if (folder / "start_result_navigation.usd").is_file():
            continue
        members = [n for n in by_name if n.split(f"{scene_id}/")[0].endswith("scenes/") and f"{scene_id}/" in n]
        missing.extend(members)
    if not missing:
        print("[grscenes] every selected scene folder is already present", file=sys.stderr)
        return 0
    print(f"[grscenes] extracting {len(missing)} member file(s) into {dest}", file=sys.stderr)
    written = archive.extract(missing, dest)
    # The archive wraps everything in ONE top folder (``home_scenes/``, ``commercial_scenes/``, older notes say
    # ``target_69_new/``), so the members land at ``<dest>/<top>/scenes/<id>_usd``. The dataset layout every tool in
    # this repo expects is ``<dest>/scenes/<id>_usd``, so move the extracted scene folders into place.
    moved = 0
    for top in [p for p in dest.iterdir() if p.is_dir()]:
        scenes_dir = top / "scenes"
        if not scenes_dir.is_dir():
            continue
        (dest / "scenes").mkdir(exist_ok=True)
        for folder in scenes_dir.iterdir():
            target = dest / "scenes" / folder.name
            if target.exists():
                continue
            folder.rename(target)
            moved += 1
        try:
            scenes_dir.rmdir()
            top.rmdir()
        except OSError:
            pass
    print(f"[grscenes] wrote {written / 1e6:.1f} MB, moved {moved} scene folder(s) into {dest / 'scenes'}",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
