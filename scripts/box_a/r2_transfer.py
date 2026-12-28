#!/usr/bin/env python3
"""Box-side R2 upload/fetch/check helper for Box A/B.

Builds a temporary rclone config **only** from the R2_* environment variables, mode 600, in a temp
directory outside any repo; never prints or logs the values. Small files are uploaded under the
caller-supplied prefix (Box A uses ``s18/leg/...``); ``--check`` verifies with ``rclone check``.

Usage (all values come from the environment; nothing secret is printed)::

    python3 scripts/box_a/r2_transfer.py smoke --track leg
    python3 scripts/box_a/r2_transfer.py upload outputs/s18_status/box_a/step1.json s18/leg/box_a/step1.json [--check]
    python3 scripts/box_a/r2_transfer.py fetch s12/b/jeplo/adapted_onnx /workspace/cerberus-data/s12b/jeplo/adapted_onnx
    python3 scripts/box_a/r2_transfer.py check <local_file_or_dir> <remote_prefix>
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

REQUIRED_ENV = ("R2_ACCOUNT_ID", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY", "R2_BUCKET")
REMOTE_NAME = "cerberus_s18q"
DEFAULT_TIMEOUT_S = 600.0


class R2Error(RuntimeError):
    pass


def _env_values() -> dict[str, str]:
    values = {name: os.environ.get(name, "") for name in REQUIRED_ENV}
    missing = [name for name, value in values.items() if not value]
    if missing:
        raise R2Error(f"missing required environment variables: {', '.join(missing)}")
    return values


def _redact(text: str, values: dict[str, str]) -> str:
    out = text
    for value in values.values():
        if value:
            out = out.replace(value, "<redacted>")
    return out


def _outside_repo() -> Path:
    base = Path(tempfile.gettempdir()).resolve()
    # tempfile.gettempdir() is normally /tmp; refuse a path inside the current repo.
    repo = Path(__file__).resolve().parents[2]
    if base == repo or repo in base.parents:
        raise R2Error("temporary directory is inside the repository; refusing to write rclone config there")
    return base


def _rclone_config(values: dict[str, str]) -> Path:
    base = _outside_repo()
    old_umask = os.umask(0o077)
    try:
        fd, name = tempfile.mkstemp(prefix="s18q-rclone-", suffix=".conf", dir=str(base), text=True)
    finally:
        os.umask(old_umask)
    path = Path(name)
    os.chmod(path, stat.S_IRUSR | stat.S_IWUSR)  # 0600
    content = (
        f"[{REMOTE_NAME}]\n"
        "type = s3\n"
        "provider = Cloudflare\n"
        f"access_key_id = {values['R2_ACCESS_KEY_ID']}\n"
        f"secret_access_key = {values['R2_SECRET_ACCESS_KEY']}\n"
        f"endpoint = https://{values['R2_ACCOUNT_ID']}.r2.cloudflarestorage.com\n"
        "acl = private\n"
        "no_check_bucket = true\n"
    )
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(content)
        handle.flush()
        os.fsync(handle.fileno())
    os.chmod(path, 0o600)
    return path


def _require_rclone() -> None:
    if shutil.which("rclone") is None:
        raise R2Error("rclone is not installed/on PATH")
    proc = subprocess.run(["rclone", "version"], capture_output=True, text=True, check=False, timeout=30)
    if proc.returncode != 0:
        raise R2Error("rclone is not runnable")


def _run_rclone(config: Path, values: dict[str, str], args: list[str], *, label: str,
                timeout_s: float = DEFAULT_TIMEOUT_S) -> None:
    cmd = ["rclone", "--config", str(config), *args]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=float(timeout_s))
    except subprocess.TimeoutExpired as exc:
        raise R2Error(f"rclone {label} timed out after {float(timeout_s):g}s") from exc
    if proc.returncode != 0:
        detail = _redact((proc.stderr or proc.stdout or "").strip(), values)
        raise R2Error(f"rclone {label} failed (exit {proc.returncode}): {detail[:800]}")


def _remote(values: dict[str, str], prefix: str) -> str:
    clean = prefix.lstrip("/")
    if not clean:
        raise R2Error("remote prefix must not be empty")
    return f"{REMOTE_NAME}:{values['R2_BUCKET']}/{clean}"


def _check_local(local: Path) -> None:
    if not local.exists():
        raise R2Error(f"local path does not exist: {local}")


def _with_config(fn):
    values = _env_values()
    _require_rclone()
    config = _rclone_config(values)
    try:
        return fn(values, config)
    finally:
        try:
            config.unlink(missing_ok=True)
        except OSError:
            pass


def upload(local: Path, prefix: str, *, check: bool = False, dry_run: bool = False,
           timeout_s: float = DEFAULT_TIMEOUT_S) -> dict:
    local = local.resolve()
    _check_local(local)
    if dry_run:
        return {"operation": "upload", "local": str(local), "prefix": prefix, "check": bool(check), "dry_run": True}

    def run(values, config):
        remote = _remote(values, prefix)
        if local.is_dir():
            _run_rclone(config, values, ["copy", str(local), remote, "--transfers", "4"],
                        label="upload", timeout_s=timeout_s)
        else:
            _run_rclone(config, values, ["copyto", str(local), remote], label="upload",
                        timeout_s=timeout_s)
        if check:
            args = ["check", str(local), remote]
            if not local.is_dir():
                # rclone check only compares folders: compare the parents, limited to this file.
                args = ["check", str(local.parent), remote.rsplit("/", 1)[0], "--include", f"/{local.name}"]
            _run_rclone(config, values, [*args, "--one-way", "--size-only"], label="check",
                        timeout_s=timeout_s)
        return {"operation": "upload", "local": str(local), "prefix": prefix, "check": bool(check), "ok": True}

    return _with_config(run)


def fetch(prefix: str, local: Path, *, is_dir: bool = True, dry_run: bool = False,
          timeout_s: float = DEFAULT_TIMEOUT_S) -> dict:
    if dry_run:
        return {"operation": "fetch", "prefix": prefix, "local": str(local), "dir": bool(is_dir), "dry_run": True}

    def run(values, config):
        remote = _remote(values, prefix)
        local.parent.mkdir(parents=True, exist_ok=True)
        if is_dir:
            local.mkdir(parents=True, exist_ok=True)
            _run_rclone(config, values, ["copy", remote, str(local), "--transfers", "4"],
                        label="fetch", timeout_s=timeout_s)
        else:
            _run_rclone(config, values, ["copyto", remote, str(local)], label="fetch",
                        timeout_s=timeout_s)
        return {"operation": "fetch", "prefix": prefix, "local": str(local), "dir": bool(is_dir), "ok": True}

    return _with_config(run)


def check(local: Path, prefix: str, *, dry_run: bool = False,
          timeout_s: float = DEFAULT_TIMEOUT_S) -> dict:
    local = local.resolve()
    _check_local(local)
    if dry_run:
        return {"operation": "check", "local": str(local), "prefix": prefix, "dry_run": True}

    def run(values, config):
        _run_rclone(
            config,
            values,
            ["check", str(local), _remote(values, prefix), "--one-way", "--size-only"],
            label="check", timeout_s=timeout_s,
        )
        return {"operation": "check", "local": str(local), "prefix": prefix, "ok": True}

    return _with_config(run)


def smoke(track: str, *, dry_run: bool = False, timeout_s: float = DEFAULT_TIMEOUT_S) -> dict:
    prefix = f"s18/{track}/box_a/smoke"
    if dry_run:
        return {"operation": "smoke", "track": track, "prefix": prefix, "dry_run": True}
    repo = Path(__file__).resolve().parents[2]
    tmp_root = _outside_repo()
    if repo in tmp_root.parents:
        raise R2Error("smoke temp path must be outside the repo")
    with tempfile.TemporaryDirectory(prefix="s18q-r2-smoke-", dir=str(tmp_root)) as tmp:
        local = Path(tmp)
        (local / "r2_smoke.json").write_text(
            json.dumps({"schema": "cerberus.box_a.r2_smoke/1", "track": track, "label": "MEASURED upload smoke"}),
            encoding="utf-8",
        )
        # Upload and verify the directory with rclone check (never print config values).
        result = upload(local, prefix + "/", check=True, timeout_s=timeout_s)
        result["track"] = track
        result["prefix"] = prefix + "/"
        return result


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)

    up = sub.add_parser("upload")
    up.add_argument("local", type=Path)
    up.add_argument("prefix")
    up.add_argument("--check", action="store_true")
    up.add_argument("--dry-run", action="store_true")

    fe = sub.add_parser("fetch")
    fe.add_argument("prefix")
    fe.add_argument("local", type=Path)
    fe.add_argument("--file", action="store_true", help="fetch one file instead of a directory")
    fe.add_argument("--dry-run", action="store_true")

    ch = sub.add_parser("check")
    ch.add_argument("local", type=Path)
    ch.add_argument("prefix")
    ch.add_argument("--dry-run", action="store_true")

    sm = sub.add_parser("smoke")
    sm.add_argument("--track", default="leg")
    sm.add_argument("--dry-run", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.cmd == "upload":
            result = upload(args.local, args.prefix, check=args.check, dry_run=args.dry_run)
        elif args.cmd == "fetch":
            result = fetch(args.prefix, args.local, is_dir=not args.file, dry_run=args.dry_run)
        elif args.cmd == "check":
            result = check(args.local, args.prefix, dry_run=args.dry_run)
        else:
            result = smoke(args.track, dry_run=args.dry_run)
    except R2Error as exc:
        print(f"[r2] ERROR: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
