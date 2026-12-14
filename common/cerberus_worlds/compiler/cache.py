"""Stage cache: content-hash keys and ``.done`` markers, so re-running a compile does nothing.

A stage's key is a hash of exactly what its output depends on:

    sha256(compiler_version, profile_hash, source_hash, stage name, upstream stage keys)

* the **source hash** is a content hash of the scene's own files (the scene folder's layers: a few MB). The shared
  ``models/`` and ``Materials/`` trees are 25 GB and are NOT hashed on every run -- a change there is caught by
  ``--force <stage>``, which is what the catalogue's "rebuild everything" path uses. A sidecar (``source_files.json``)
  records what was fingerprinted so a reader can see the scope of the key.
* the **profile hash** covers every robot/policy number (a different robot is a different package).
* the **upstream keys** chain the stages: changing the band geometry invalidates the occupancy, the proxies' consumers
  and the report, without anyone having to remember the dependency graph.

Markers live in ``<package>/stages/<stage>.done`` and hold the key plus the stage's own JSON result, so a skipped stage
can still be *reported* (a cached stage is not a stage without evidence).
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

from common.cerberus_worlds.compiler.types import canonical_json, sha256_text

STAGES_DIR = "stages"
MARKER_SUFFIX = ".done"
#: Files larger than this are fingerprinted by (size, mtime_ns) instead of by content: the scene USDs are 1-2 MB, so
#: this only ever triggers on something unexpected (a texture or a model accidentally inside the scene folder).
CONTENT_HASH_MAX_BYTES = 64 * 1024 * 1024

#: Files the pipeline itself writes BESIDE a scene (the materials preview, the metric wrapper, the grid, doors, rooms).
#: They are products, not dataset content: fingerprinting them would make every run invalidate the next one (measured:
#: the second compile of a synthetic scene re-ran everything because the materials stage had added four files to the
#: scene folder). They are excluded by name from the source hash, and the pipeline's own products live in the package
#: directory anyway; these are the ones the repo's existing scripts insist on writing in place.
DERIVED_SCENE_FILES = frozenset({
    "scene_metric.usd", "scene_units.json", "materials_preview.usda", "scene_preview.usda",
    "scene_preview_metric.usd", "scene_doors_open.usd", "doors_open.usda", "scene_walls_colliders.usd",
    "wall_cuboids.usd", "lidar_proxy.usd", "lidar_proxy.json", "scan_proxy.usd", "scan_proxy.json",
    "height_floor.usd", "height_floor.json", "occupancy.npz", "doors.yaml", "rooms.yaml",
})


def file_fingerprint(path: Path) -> dict[str, Any]:
    """``{size, mtime_ns, sha256}`` for small files, ``{size, mtime_ns}`` for large ones, ``{missing: true}``."""
    path = Path(path)
    try:
        st = path.stat()
    except OSError:
        return {"name": path.name, "missing": True}
    rec: dict[str, Any] = {"name": path.name, "size": int(st.st_size), "mtime_ns": int(st.st_mtime_ns)}
    if st.st_size <= CONTENT_HASH_MAX_BYTES:
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                h.update(chunk)
        rec["sha256"] = h.hexdigest()
    return rec


def source_fingerprint(folder: Path, *, extra_files: tuple[Path, ...] = ()) -> tuple[str, list[dict[str, Any]]]:
    """Content hash of a scene folder's own files (not the shared asset trees) plus ``extra_files``.

    The pipeline's own products (``DERIVED_SCENE_FILES``) are excluded: they are outputs, and hashing them would make a
    compile invalidate itself. Returns ``(hash, records)`` so the caller can write the scope of the key into the
    manifest.
    """
    folder = Path(folder)
    records: list[dict[str, Any]] = []
    files = (sorted((p for p in folder.iterdir() if p.is_file() and p.name not in DERIVED_SCENE_FILES),
                    key=lambda p: p.name) if folder.is_dir() else [])
    for p in [*files, *map(Path, extra_files)]:
        rec = file_fingerprint(p)
        rec["relpath"] = rec["name"]
        records.append(rec)
    return sha256_text(canonical_json(records))[:32], records


def stage_key(*, compiler_version: str, profile_hash: str, source_hash: str, stage: str,
              upstream_keys: dict[str, str] | None = None, options: dict[str, Any] | None = None) -> str:
    """The cache key for one stage."""
    payload = {
        "compiler_version": compiler_version,
        "profile_hash": profile_hash,
        "source_hash": source_hash,
        "stage": stage,
        "upstream": upstream_keys or {},
        "options": options or {},
    }
    return sha256_text(canonical_json(payload))[:32]


class StageCache:
    """``.done`` markers under ``<package>/stages/``."""

    def __init__(self, package_dir: str | Path) -> None:
        self.package_dir = Path(package_dir)
        self.dir = self.package_dir / STAGES_DIR

    def marker_path(self, stage: str) -> Path:
        return self.dir / f"{stage}{MARKER_SUFFIX}"

    def read(self, stage: str) -> dict[str, Any] | None:
        path = self.marker_path(stage)
        if not path.is_file():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None  # a half-written marker is no marker

    def is_fresh(self, stage: str, key: str) -> bool:
        marker = self.read(stage)
        return bool(marker) and marker.get("key") == key

    def write(self, stage: str, key: str, data: dict[str, Any]) -> Path:
        self.dir.mkdir(parents=True, exist_ok=True)
        path = self.marker_path(stage)
        tmp = path.with_suffix(".partial")
        tmp.write_text(json.dumps({"key": key, **data}, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        tmp.replace(path)
        return path

    def clear(self, stage: str, *, products: tuple[str, ...] = ()) -> None:
        """Drop one stage's marker (and optionally its product files) so it rebuilds."""
        self.marker_path(stage).unlink(missing_ok=True)
        for name in products:
            target = self.package_dir / name
            if target.is_dir():
                shutil.rmtree(target, ignore_errors=True)
            else:
                target.unlink(missing_ok=True)

    def clear_all(self) -> None:
        for marker in self.dir.glob(f"*{MARKER_SUFFIX}") if self.dir.is_dir() else []:
            marker.unlink(missing_ok=True)
