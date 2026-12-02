#!/usr/bin/env python3
"""Fetch the shared GRScenes assets ONE SCENE's USD closure names, from the R2 mirror.

The bug this exists for (session 17): a file list from ``worlds/grscenes/home/models`` was applied to a destination
whose R2 root already ended in ``models/``, so every key resolved to ``worlds/grscenes/home/models/models/...``.
rclone matched zero files and still exited 0, and the next compile reported "assets missing" while every file was
present in the bucket. Two rules follow and both are enforced here:

* keys are always made **relative to the source root that is actually passed** (``relative_key``), so a root that
  already ends in ``models`` strips that component instead of doubling it;
* a fetch is verified by counting the ``instance.usd`` files it produced and by re-computing the closure until the
  unresolved count stops falling - "rclone exited 0" is not evidence that anything arrived.

Usage (credentials come from the ``RCLONE_CONFIG_CR2_*`` environment; nothing is printed):

    python3 scripts/host/fetch_scene_assets_r2.py --scene grscenes:MV7J6...DQ8_usd --category home \
        --remote CR2:bucket/worlds/grscenes --dest data/scenes/grscenes/home
    python3 scripts/host/fetch_scene_assets_r2.py ... --check      # report resolution, fetch nothing

After a fetch it writes the links the release ships but R2 cannot store: ``scenes/<id>/models`` and
``scenes/<id>/Materials``, and a ``Materials`` link inside every fetched model folder (a model's ``instance.usd``
references ``./Materials/<hash>.mdl`` relative to its own folder).
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

USD_LAYERS = ("start_result_navigation.usd", "start_result_raw.usd", "start_result_interaction.usd")
MAX_PASSES = 4


def relative_key(path: str, root: str) -> str:
    """``path`` relative to ``root``, stripping root's own last component when ``path`` already carries it.

    ``("models/a/b.usd", "worlds/grscenes/home")`` -> ``models/a/b.usd`` (root's last component is ``home``).
    ``("models/a/b.usd", "worlds/grscenes/home/models")`` -> ``a/b.usd`` - the case that used to double ``models``.
    """
    path = path.strip().strip("/")
    root = root.strip().strip("/")
    last = root.rsplit("/", 1)[-1] if root else ""
    if last and (path == last or path.startswith(last + "/")):
        return path[len(last) + 1:]
    return path


def unresolved_paths(usd_path: Path) -> list[str]:
    """Every asset path this USD layer references and cannot resolve, deduped and sorted (usd-core only)."""
    from pxr import UsdUtils

    deps = UsdUtils.ComputeAllDependencies(str(usd_path))
    raw = getattr(deps, "unresolvedAssets", None)
    if raw is None:
        raw = deps[2] if len(deps) > 2 else []
    return sorted({getattr(a, "path", str(a)) for a in raw})


def scene_unresolved(scene_folder: Path) -> list[str]:
    found: set[str] = set()
    for name in USD_LAYERS:
        layer = scene_folder / name
        if layer.is_file():
            found.update(unresolved_paths(layer))
    return sorted(found)


def count_instance_usd(models_dir: Path) -> int:
    return sum(1 for _ in models_dir.rglob("instance.usd")) if models_dir.is_dir() else 0


def ensure_links(category_dir: Path) -> int:
    """Recreate the relative links the release ships and R2 cannot store. Returns the number made."""
    made = 0
    scenes = category_dir / "scenes"
    if scenes.is_dir():
        for folder in scenes.iterdir():
            if not folder.is_dir():
                continue
            for name, target in (("models", "../../models"), ("Materials", "../../Materials")):
                link = folder / name
                if not os.path.lexists(link):
                    link.symlink_to(target)
                    made += 1
    materials = category_dir / "Materials"
    models = category_dir / "models"
    if materials.is_dir() and models.is_dir():
        for instance in models.rglob("instance.usd"):
            link = instance.parent / "Materials"
            if not os.path.lexists(link):
                link.symlink_to(os.path.relpath(materials, link.parent))
                made += 1
    return made


def fetch_pass(keys: list[str], *, source_root: str, dest: Path, listfile: Path, rclone: str = "rclone",
               extra: tuple[str, ...] = ()) -> None:
    if not keys:
        return
    listfile.parent.mkdir(parents=True, exist_ok=True)
    listfile.write_text("\n".join(keys) + "\n", encoding="utf-8")
    dest.mkdir(parents=True, exist_ok=True)
    subprocess.run([rclone, "copy", *extra, "--files-from-raw", str(listfile), source_root, str(dest)],
                   check=True)


def parse_scene(value: str) -> str:
    return value.split(":", 1)[1] if ":" in value else value


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--scene", required=True, help="grscenes:<id>_usd (the prefix is optional)")
    p.add_argument("--category", choices=("home", "commercial"), required=True)
    p.add_argument("--remote", required=True, help="R2 category root, e.g. CR2:bucket/worlds/grscenes/home")
    p.add_argument("--dest", required=True, help="local <root>/grscenes/<category> directory")
    p.add_argument("--check", action="store_true", help="report the closure and the model count; fetch nothing")
    p.add_argument("--rclone", default="rclone")
    args = p.parse_args(argv)

    scene = parse_scene(args.scene)
    dest = Path(args.dest)
    folder = dest / "scenes" / scene
    if not folder.is_dir():
        print(f"[fetch] scene folder missing: {folder}; extract it first", file=sys.stderr)
        return 2

    ensure_links(dest)
    print(f"[fetch] {scene}: unresolved before = {len(scene_unresolved(folder))}, "
          f"instance.usd = {count_instance_usd(dest / 'models')}")
    if args.check:
        return 0

    # The unresolved count can RISE between passes: fetching a model's instance.usd makes the Materials modules that
    # instance references visible. So convergence is "no new key to ask for", not "the count fell".
    seen: set[str] = set()
    for n in range(1, MAX_PASSES + 1):
        paths = scene_unresolved(folder)
        if not paths:
            break
        keys = {relative_key(path, args.remote) for path in paths}
        new = sorted(keys - seen)
        if not new:
            print(f"[fetch] {scene}: no new key after pass {n - 1}; {len(keys)} key(s) are not in this source")
            break
        seen.update(new)
        print(f"[fetch] {scene} pass {n}: {len(paths)} unresolved -> {len(new)} new key(s) from {args.remote}")
        fetch_pass(new, source_root=args.remote, dest=dest,
                   listfile=dest / "fetch" / f"{scene}_pass{n}.txt", rclone=args.rclone)
        ensure_links(dest)

    remaining = scene_unresolved(folder)
    print(f"[fetch] {scene}: unresolved after = {len(remaining)}, instance.usd = "
          f"{count_instance_usd(dest / 'models')}")
    for path in remaining[:10]:
        print(f"[fetch]   still missing: {path}")
    return 0 if not remaining else 3


if __name__ == "__main__":
    raise SystemExit(main())
