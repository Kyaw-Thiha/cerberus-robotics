"""``python -m common.cerberus_worlds.compiler.cli`` -- compile scenes, compile them all, build the catalogue.

    compile <scene> [--tier 1|2] [--force STAGE]... [--skip STAGE]... [--only STAGE]... [--rebuild]
    compile-all [--category home|commercial|all] [--scenes-file FILE] [--limit N] [--tier 1|2] ...
    catalogue [--compiled DIR] [--csv PATH] [--doc PATH]
    status <scene>
    list [--scenes-root DIR]
    stages

Scenes are addressed as the rest of the repo does it: ``grscenes:<folder>``. ``--category`` is the dataset's own split
(``home`` / ``commercial``) and is only needed for a scene that is not on disk yet (the compiler then knows where it
*would* live, and ``fetch_check`` reports it as missing with the paths it looked at).

Exit codes: 0 success, 1 at least one scene failed (or a command found nothing to do), 2 bad arguments.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from common.cerberus_worlds.compiler import COMPILER_VERSION
from common.cerberus_worlds.compiler.pipeline import (
    STAGE_ORDER,
    package_dir_for,
    run_many,
    run_scene,
)
from common.cerberus_worlds.compiler.types import (
    CompiledScene,
    Profile,
    SceneRef,
    scenes_root,
)


def _scene_arg(text: str, category: str) -> SceneRef:
    return SceneRef.parse(text, category=category)


CATEGORY_NAMES = ("home", "commercial")


def _read_scenes_file(path: Path, default_category: str) -> list[SceneRef]:
    """One scene per line: ``grscenes:<id>``, ``<id>``, ``<id>,<category>`` or ``<category>,<id>``.

    The last two are both accepted because two producers exist: a hand-written list is usually ``<id>,<category>``, and
    ``scripts/host/grscenes_list_and_extract.py --list`` prints ``<category>,<id>`` (the order ``compile-all`` needs for
    a two-column file). Guessing from the field that names a known category is unambiguous; ``#`` starts a comment.
    """
    out: list[SceneRef] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        ident, category = line, default_category
        if "," in line:
            first, _, second = line.partition(",")
            first, second = first.strip(), second.strip()
            if first in CATEGORY_NAMES:
                category, ident = first, second
            else:
                ident, category = first, second
        out.append(SceneRef.parse(ident, category=category))
    return out


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--profile", default=None, help="consumer profile YAML (default configs/scene_profiles/go2_arx5_jeplo.yaml)")
    p.add_argument("--tier", type=int, default=1, choices=(1, 2), help="1 = CPU stages only, 2 = adds lighting + smoke")
    p.add_argument("--scenes-root", default=None, help="raw dataset root (default $CERBERUS_SCENES_DIR or data/scenes)")
    p.add_argument("--compiled", default=None, help="compiled package root (default data/scenes_compiled)")
    p.add_argument("--force", action="append", default=[], metavar="STAGE", help="rebuild this stage (repeatable)")
    p.add_argument("--skip", action="append", default=[], metavar="STAGE", help="do not run this stage (repeatable)")
    p.add_argument("--only", action="append", default=[], metavar="STAGE", help="run only this stage (repeatable)")
    p.add_argument("--rebuild", action="store_true", help="clear every stage marker for the scene (slow)")
    p.add_argument("--json", action="store_true", help="print the manifest as JSON instead of a summary")
    p.add_argument("--allow-unresolved-assets", action="store_true",
                   help="compile even when fetch_check cannot resolve every dependency (recorded as an override). Use it "
                        "only for a geometry-only question: missing material modules do not affect geometry or physics")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="scene-compiler", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)

    c = sub.add_parser("compile", help="compile one scene")
    c.add_argument("scene", help="grscenes:<folder>")
    c.add_argument("--category", default="", help="home | commercial (for a scene not on disk)")
    _add_common(c)

    ca = sub.add_parser("compile-all", help="compile every scene of a dataset (or a list)")
    ca.add_argument("--category", default="all", choices=("home", "commercial", "all"))
    ca.add_argument("--scenes-file", default=None, help="file with one scene per line (overrides discovery)")
    ca.add_argument("--limit", type=int, default=None, help="stop after N scenes (smoke test)")
    _add_common(ca)

    cat = sub.add_parser("catalogue", help="build catalogue.csv + docs/scene_catalogue.md from compiled packages")
    cat.add_argument("--compiled", default=None, help="compiled package root (default data/scenes_compiled)")
    cat.add_argument("--csv", default=None, help="output CSV (default <compiled>/catalogue.csv)")
    cat.add_argument("--doc", default=None, help="output markdown (default docs/scene_catalogue.md)")
    cat.add_argument("--scenes-root", default=None, help="raw dataset root (for scenes that were never compiled)")

    st = sub.add_parser("status", help="print one package's status")
    st.add_argument("scene", help="grscenes:<folder>")
    st.add_argument("--profile", default=None)
    st.add_argument("--compiled", default=None)

    ls = sub.add_parser("list", help="list the scenes present on disk")
    ls.add_argument("--source", default="grscenes")
    ls.add_argument("--scenes-root", default=None)

    sub.add_parser("stages", help="print the stage order")
    pb = sub.add_parser("publish", help="upload a package to object storage and VERIFY the copy (run before deleting a VM)")
    pb.add_argument("package", help="compiled package directory")
    pb.add_argument("--remote", required=True, help="rclone remote path, e.g. r2:bucket/s17/e/packages/<scene>")
    pb.add_argument("--rclone", default="rclone")
    pb.add_argument("--extra", action="append", default=[], help="extra rclone flag, e.g. --extra --s3-no-check-bucket")
    return ap


def cmd_publish(args) -> int:
    """Upload every file the loader opens, then verify the uploaded copy with the loader's own completeness check."""
    from common.cerberus_worlds.compiler.publish import publish

    result = publish(args.package, args.remote, rclone=args.rclone, extra=tuple(args.extra))
    for name in result["uploaded_missing"]:
        print(f"not uploaded (missing locally): {name}", file=sys.stderr)
    missing = result["missing_after_upload"]
    if missing:
        print(f"VERIFY FAILED: the uploaded copy is missing {', '.join(missing)} - do NOT delete the machine", file=sys.stderr)
        return 3
    print(f"published and verified: {args.remote}")
    return 0


def cmd_compile(args) -> int:
    profile = Profile.load(args.profile)
    scene = _scene_arg(args.scene, args.category)
    manifest = run_scene(scene, profile, tier=args.tier, root=args.scenes_root, compiled=args.compiled,
                         force=args.force, skip=args.skip, only=args.only, rebuild=args.rebuild,
                         allow_unresolved_assets=args.allow_unresolved_assets)
    if args.json:
        print(json.dumps(manifest.to_dict(), indent=2))
    else:
        pkg = package_dir_for(scene, profile, args.compiled)
        print(f"{scene.label}: {manifest.status}"
              + (f" -- {manifest.blocking_failure()}" if manifest.blocking_failure() else ""))
        for name, data in manifest.stages.items():
            print(f"  {name:<15s} {data.get('status')!s:<15s} {data.get('seconds', 0):>8.1f} s "
                  f"{data.get('peak_mib', 0):>8.0f} MiB  {str(data.get('error') or '')[:80]}")
        print(f"  package: {pkg}")
    from common.cerberus_worlds.compiler.types import CompiledScene

    pkg_obj = CompiledScene(root=package_dir_for(scene, profile, args.compiled), manifest=manifest.to_dict())
    if pkg_obj.missing_files:
        # An incomplete package is not a success: the loader refuses it by design, so a queue must see a non-zero exit.
        return 3
    if manifest.detail("fetch_check", "assets_present") is False:
        # A "partial" package whose assets are missing must not look like success to a script: the exit code is the
        # only signal a queue can read. --allow-unresolved-assets is the deliberate override and keeps exit 0.
        return 3
    return 0 if manifest.status in ("complete", "partial") else 1


def cmd_compile_all(args) -> int:
    profile = Profile.load(args.profile)
    if args.scenes_file:
        scenes = _read_scenes_file(Path(args.scenes_file), "" if args.category == "all" else args.category)
        for scene in scenes:
            if not scene.category and args.category != "all":
                scenes = [SceneRef(scene_id=s.scene_id, source=s.source, category=args.category) for s in scenes]
                break
    else:
        from common.cerberus_worlds.compiler.sources import get_source

        adapter = get_source("grscenes")
        scenes = adapter.discover(root=Path(args.scenes_root) if args.scenes_root else None)
        if args.category != "all":
            scenes = [s for s in scenes if s.category == args.category]
    if args.limit:
        scenes = scenes[: args.limit]
    if not scenes:
        print("no scenes found: nothing to compile (is the dataset present? see `list`)", file=sys.stderr)
        return 1
    print(f"[compile-all] {len(scenes)} scene(s), profile {profile.name}, tier {args.tier}", flush=True)
    results = run_many(scenes, profile, tier=args.tier, root=args.scenes_root, compiled=args.compiled,
                       force=args.force, skip=args.skip, rebuild=args.rebuild)
    ok = sum(1 for m in results.values() if m.status in ("complete", "partial"))
    for label, manifest in results.items():
        note = manifest.blocking_failure()
        print(f"  {label:<40s} {manifest.status:<10s}{(' ' + note) if note else ''}", flush=True)
    print(f"[compile-all] {ok}/{len(results)} compiled")
    return 0 if ok == len(results) else 1


def cmd_catalogue(args) -> int:
    from common.cerberus_worlds.compiler.catalogue.build_catalogue import build

    out = build(compiled=Path(args.compiled) if args.compiled else None,
                scenes_root_dir=Path(args.scenes_root) if args.scenes_root else None,
                csv_path=Path(args.csv) if args.csv else None,
                doc_path=Path(args.doc) if args.doc else None)
    print(json.dumps(out, indent=2))
    return 0 if out.get("rows") else 1


def cmd_status(args) -> int:
    profile = Profile.load(args.profile)
    scene = _scene_arg(args.scene, "")
    pkg = package_dir_for(scene, profile, args.compiled)
    if not (pkg / "manifest.json").is_file():
        print(f"{scene.label}: not compiled at {pkg}", file=sys.stderr)
        return 1
    compiled = CompiledScene.open(pkg)
    print(json.dumps({"root": str(pkg), "scene": compiled.scene_id, "status": compiled.status,
                      "usable": compiled.usable, "profile": compiled.profile_name,
                      "stages": {k: v.get("status") for k, v in compiled.manifest.get("stages", {}).items()}},
                     indent=2))
    return 0


def cmd_list(args) -> int:
    from common.cerberus_worlds.compiler.sources import get_source

    scenes = get_source(args.source).discover(root=Path(args.scenes_root) if args.scenes_root else None)
    for scene in scenes:
        print(f"{scene.label}\t{scene.category}")
    print(f"# {len(scenes)} scene(s) present under {Path(args.scenes_root) if args.scenes_root else scenes_root()}",
          file=sys.stderr)
    return 0 if scenes else 1


def cmd_stages(_args) -> int:
    print(f"compiler {COMPILER_VERSION}; stages in order:")
    for index, name in enumerate(STAGE_ORDER, start=1):
        print(f"  {index:2d}. {name}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    handlers = {"compile": cmd_compile, "compile-all": cmd_compile_all, "catalogue": cmd_catalogue,
                "status": cmd_status, "list": cmd_list, "stages": cmd_stages, "publish": cmd_publish}
    return handlers[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
