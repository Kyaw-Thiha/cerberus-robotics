"""Upload helper for Track Q3: rclone on the box, a plain directory for the CPU gate.

Security rules (binding): the box never holds the repo `.env`. It gets one scoped rclone config mounted read-only and
two non-secret environment values:

    RCLONE_CONFIG=/run/secrets/q3-rclone.conf    (mounted, mode 600 on the host)
    Q3_R2_TARGET=CR2:<bucket>/s17/q3             (remote:prefix; the bucket name is not a secret)

If ``Q3_R2_TARGET`` is an absolute path, files are copied there instead (the offline gate), so the same code path,
the same file naming and the same return value are exercised on the laptop.

No credential value is ever printed: rclone's exit status and stderr are reported with the config path redacted.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path


def target() -> str:
    return os.environ.get("Q3_R2_TARGET", "")


def _is_local(t: str) -> bool:
    return t.startswith(("/", "./", "file://"))


def upload_file(path: str | Path, remote_rel: str, tgt: str | None = None) -> dict:
    """Copy ``path`` to ``<target>/<remote_rel>``. Returns a small result dict; raises on failure.

    Local mode creates parent directories; remote mode uses rclone with ``--s3-no-check-bucket`` (the bucket exists
    and the token is bucket-scoped).
    """
    path = Path(path)
    tgt = target() if tgt is None else tgt
    if not path.is_file():
        raise FileNotFoundError(path)
    if not tgt:
        return {"mode": "none", "file": str(path), "reason": "Q3_R2_TARGET unset"}
    if _is_local(tgt):
        base = Path(tgt.removeprefix("file://"))
        dest = base / remote_rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dest)
        return {"mode": "local", "file": str(path), "dest": str(dest), "bytes": path.stat().st_size}
    dest = f"{tgt.rstrip('/')}/{remote_rel}"
    parent = dest.rsplit("/", 1)[0]
    proc = subprocess.run(
        ["rclone", "copyto", str(path), dest, "--s3-no-check-bucket", "--quiet"],
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    if proc.returncode != 0:
        err = (proc.stderr or "").strip().replace(os.environ.get("RCLONE_CONFIG", ""), "<config>")
        raise RuntimeError(f"rclone copyto failed ({proc.returncode}) for {dest}: {err[:400]}")
    return {"mode": "rclone", "file": str(path), "dest": dest, "parent": parent,
            "bytes": path.stat().st_size}


def upload_tree(directory: str | Path, remote_rel: str, tgt: str | None = None) -> dict:
    """Upload every file under ``directory``, preserving relative paths."""
    directory = Path(directory)
    tgt = target() if tgt is None else tgt
    done = []
    for f in sorted(directory.rglob("*")):
        if f.is_file():
            rel = f"{remote_rel.rstrip('/')}/{f.relative_to(directory).as_posix()}"
            done.append(upload_file(f, rel, tgt))
    return {"count": len(done), "files": done}
