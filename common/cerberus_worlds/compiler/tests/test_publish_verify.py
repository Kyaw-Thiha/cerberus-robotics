"""CPU test for publish/verify: the upload must carry every loader file, and the verification must fail when it does not.

Session 17's bug in one line: fifteen packages were compiled on VMs, three proxies were uploaded, `render_layer.usd` was
not, and the catalogue called them complete. `publish.publish()` uploads the full file list and then verifies the copy with
the same completeness function the loader uses. These tests use a local directory as the "remote" so they run without
credentials, and the negative case is the point.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from common.cerberus_worlds.compiler import publish
from common.cerberus_worlds.compiler.types import (
    MANIFEST,
    REPORT_JSON,
    REQUIRED_FILES,
    CompiledScene,
    Manifest,
    SceneRef,
    StageResult,
)


def _package(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    m = Manifest(scene=SceneRef("P9_usd", "grscenes", "commercial"), profile_name="p", profile_hash="h",
                 compiler_version="test")
    for name in ("fetch_check", "inspect", "materials", "band_geometry", "proxies", "occupancy", "doors_rooms",
                 "validate", "report"):
        m.record(StageResult(name, "ok"))
    m.compile_ran = True
    m.package_complete = True
    m.save(root / MANIFEST)
    for name in REQUIRED_FILES:
        (root / name).write_bytes(b"x")
    np.savez(root / "occupancy.npz", grid=np.zeros((2, 2), dtype=np.int8), resolution_m=np.asarray(0.05))
    (root / "doors.yaml").write_text(yaml.safe_dump({"doors": []}), encoding="utf-8")
    (root / "rooms.yaml").write_text(yaml.safe_dump({"rooms": []}), encoding="utf-8")
    (root / REPORT_JSON).write_text("{}", encoding="utf-8")
    return root


def _fake_rclone(local_root: Path, broken: str | None = None) -> str:
    """A stand-in for the rclone binary that 'uploads' by copying between two local paths."""
    script = local_root / "fake_rclone.sh"
    body = [
        "#!/usr/bin/env bash",
        "set -uo pipefail",
        "# args: copyto [extra...] SRC DEST   (extra flags are ignored)",
        "args=()",
        'for a in "$@"; do [[ "$a" == -* ]] || args+=("$a"); done',
        "src=${args[1]} dst=${args[2]}",   # args[0] is the subcommand ("copyto")
        f'if [[ "$(basename "$dst")" == "{broken}" ]]; then exit 1; fi',
        'mkdir -p "$(dirname "$dst")"',
        # emulate r2:anything/prefix by dropping the remote prefix up to the first slash after the bucket
        'if [[ "$src" == r2:* ]]; then echo "no remote in this test" >&2; exit 1; fi',
        'cp "$src" "$dst"',
    ]
    script.write_text("\n".join(body) + "\n", encoding="utf-8")
    script.chmod(0o755)
    return str(script)


def test_publish_uploads_every_loader_file_and_verifies(tmp_path: Path) -> None:
    pkg = _package(tmp_path / "pkg")
    remote = tmp_path / "remote"
    remote.mkdir()
    fake = _fake_rclone(tmp_path)

    # the fake rclone only understands local paths, so point it at the local dir: that is exactly what verify_uploaded
    # also supports for the "remote" side.
    result = publish.upload(pkg, str(remote), rclone=fake)
    assert result == [], f"nothing should have failed to upload: {result}"
    for name in publish.PUBLISHED_FILES:
        assert (remote / name).is_file(), f"{name} was not uploaded"

    assert publish.verify_uploaded(pkg, str(remote), rclone=fake) == []


def test_a_package_missing_a_file_fails_the_post_upload_check(tmp_path: Path) -> None:
    pkg = _package(tmp_path / "pkg")
    remote = tmp_path / "remote"
    remote.mkdir()
    (pkg / "render_layer.usd").unlink()          # the exact file that went missing in session 17
    fake = _fake_rclone(tmp_path)

    uploaded = publish.upload(pkg, str(remote), rclone=fake)
    assert "render_layer.usd" in uploaded
    missing = publish.verify_uploaded(pkg, str(remote), rclone=fake)
    assert "render_layer.usd" in missing
    # and the local package is incomplete too, by the same definition the loader uses
    assert "render_layer.usd" in CompiledScene.open(pkg).missing_files


def test_an_uploaded_copy_missing_one_file_is_caught(tmp_path: Path) -> None:
    """The upload claims success (all files present locally) but the copy in the bucket lacks one - the honest failure."""
    pkg = _package(tmp_path / "pkg")
    remote = tmp_path / "remote"
    remote.mkdir()
    fake = _fake_rclone(tmp_path)
    assert publish.upload(pkg, str(remote), rclone=fake) == []
    (remote / "collision_proxy.usd").unlink()

    missing = publish.verify_uploaded(pkg, str(remote), rclone=fake)
    assert missing == ["collision_proxy.usd"], f"got {missing}"


def test_compile_ran_and_package_complete_are_separate(tmp_path: Path) -> None:
    """The manifest must be able to say 'the compile ran' and 'the package is loadable' with different answers."""
    pkg = _package(tmp_path / "pkg")
    (pkg / "lidar_proxy.usd").unlink()
    m = Manifest.from_dict(__import__("json").loads((pkg / MANIFEST).read_text()))
    package = CompiledScene.open(pkg)
    m.package_complete = package.complete
    assert m.compile_ran is True
    assert m.package_complete is False
    assert "lidar_proxy.usd" in package.missing_files
