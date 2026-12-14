"""Publish a compiled package to object storage and VERIFY the copy before anyone deletes the machine.

The bug this exists for (session 17): packages were compiled on VMs, three proxies were uploaded, `render_layer.usd` was
not, the exports excluded ``*.usd``, and the local catalogue then called fifteen packages "complete" while the loader
refused every one of them. Two rules follow, and both live here so a caller cannot forget one:

* upload **every** file the loader opens (``REQUIRED_FILES``) plus the manifest and the report - never a hand-picked list;
* **verify the uploaded copy** with the same completeness function the loader uses (`CompiledScene.complete`), and fail
  loudly if anything is missing, *before* the VM is deleted.

Storage is addressed the way the repo already does it (rclone against the R2 remote in the environment), but the verify
step takes a plain "remote root" directory so it can be tested on a laptop with no credentials: the test makes a directory
stand in for the bucket.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from common.cerberus_worlds.compiler.types import (
    MANIFEST,
    REPORT_JSON,
    REQUIRED_FILES,
    CompiledScene,
)

# Everything a published package must carry: the loader's files, the manifest (provenance) and the report (the numbers).
PUBLISHED_FILES: tuple[str, ...] = REQUIRED_FILES + (MANIFEST, REPORT_JSON)


def missing_from_package(package: CompiledScene) -> list[str]:
    """The published files this package lacks or holds empty."""
    out: list[str] = []
    for name in PUBLISHED_FILES:
        path = package.path(name)
        if not path.is_file() or path.stat().st_size == 0:
            out.append(name)
    return out


def upload(local_dir: str | Path, remote: str, *, rclone: str = "rclone", extra: tuple[str, ...] = ()) -> list[str]:
    """Copy every published file of ``local_dir`` to ``remote/<name>``; returns the files that failed to upload.

    ``remote`` is ``rclone`` syntax (``r2:bucket/s17/e/packages/<scene>``) or a plain directory for tests. Uses
    ``copyto`` per file on purpose: ``rclone copy`` with a file source creates a *directory* named after the file, which is
    how one restore attempt produced empty ``collision_proxy.usd/`` directories instead of files.
    """
    local = Path(local_dir)
    failed: list[str] = []
    for name in PUBLISHED_FILES:
        src = local / name
        if not src.is_file():
            failed.append(name)
            continue
        result = subprocess.run([rclone, "copyto", *extra, str(src), f"{remote}/{name}"],
                                capture_output=True, text=True, check=False)
        if result.returncode != 0:
            failed.append(name)
    return failed


def verify_uploaded(local_dir: str | Path, remote: str, *, rclone: str = "rclone",
                    extra: tuple[str, ...] = ()) -> list[str]:
    """Download ``remote`` into a temporary directory and run the loader's completeness check on the copy.

    Returns the missing files (empty list = the uploaded copy is a package the loader would accept). This is the check a
    compile job must run **before** deleting the machine it compiled on.
    """
    with tempfile.TemporaryDirectory(prefix="pkgverify-") as tmp:
        target = Path(tmp)
        for name in PUBLISHED_FILES:
            subprocess.run([rclone, "copyto", *extra, f"{remote}/{name}", str(target / name)],
                           capture_output=True, text=True, check=False)
        # A local directory stands in for the bucket in tests: copy it when it exists as a path.
        if Path(remote).is_dir():
            for name in PUBLISHED_FILES:
                src = Path(remote) / name
                if src.is_file():
                    shutil.copy2(src, target / name)
        package = CompiledScene.open(target)
        return [n for n in package.missing_files if n in PUBLISHED_FILES]


def publish(local_dir: str | Path, remote: str, *, rclone: str = "rclone",
            extra: tuple[str, ...] = ()) -> dict[str, Any]:
    """Upload then verify. Returns ``{"uploaded": [...missing at upload...], "missing_after_upload": [...]}``.

    A caller treats a non-empty ``missing_after_upload`` as fatal: the package is not published and the machine must not
    be deleted (the evidence lives there).
    """
    uploaded_missing = upload(local_dir, remote, rclone=rclone, extra=extra)
    return {"uploaded_missing": uploaded_missing,
            "missing_after_upload": verify_uploaded(local_dir, remote, rclone=rclone, extra=extra)}
