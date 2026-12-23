"""Real-logic tests for bootstrap_box.sh --box b fetching the Box A step-7 projection JSON."""

from __future__ import annotations

import io
import json
import os
import subprocess
import tarfile
from pathlib import Path

import pytest

_BOX_A = Path(__file__).resolve().parents[1]
_REPO = _BOX_A.parents[1]
_COMMIT = "a" * 40

_FAKE_HELPER = r'''
import os, shutil, sys
from pathlib import Path

fixture = Path(os.environ["FAKE_R2_FIXTURE"])
args = sys.argv[1:]
cmd = args[0]
if cmd == "smoke":
    sys.exit(0)
if cmd == "fetch":
    key, dest = args[1], Path(args[2])
    mapping = {
        "code": fixture / "code.tar.gz",
        "s18/leg/box_a/step6_reachable_pose_set.npz": fixture / "reachable_pose_set.npz",
        "s18/leg/box_a/step7_box_b_projection.json": fixture / "step7_box_b_projection.json",
        "s18/leg/box_a/phase0_baseline.json": fixture / "phase0_baseline.json",
    }
    src = mapping.get("code" if key.startswith("s18/code/") else key)
    if src is None or not src.is_file():
        sys.exit(1)
    if src.name == "code.tar.gz":
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copy(src, dest / "code.tar.gz")
    else:
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(src, dest)
    sys.exit(0)
sys.exit(2)
'''


def _make_fixture(
    tmp_path: Path, *, with_projection: bool = True, extra_files: tuple[tuple[str, bytes], ...] = ()
) -> Path:
    fixture = tmp_path / "fixture"
    fixture.mkdir()
    manifest = json.dumps({"commit": _COMMIT}).encode()
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        entries = (("manifest.json", manifest), ("repo/README.txt", b"marker\n")) + extra_files
        for name, data in entries:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    (fixture / "code.tar.gz").write_bytes(buf.getvalue())
    (fixture / "reachable_pose_set.npz").write_bytes(b"npz-bytes")
    (fixture / "phase0_baseline.json").write_text('{"eval_protocol": "jeplo_lab3_acceptance_v1"}\n')
    if with_projection:
        (fixture / "step7_box_b_projection.json").write_text(
            json.dumps({"decision": {"route": "warm_start"}, "box_b": {"updates_that_fit": 1}}) + "\n"
        )
    return fixture


def _fake_helper(tmp_path: Path) -> Path:
    helper = tmp_path / "fake_r2_transfer.py"
    helper.write_text(_FAKE_HELPER, encoding="utf-8")
    return helper


def _env(fixture: Path) -> dict[str, str]:
    env = dict(os.environ)
    env.update({
        "R2_ACCOUNT_ID": "acct",
        "R2_ACCESS_KEY_ID": "key",
        "R2_SECRET_ACCESS_KEY": "secret",
        "R2_BUCKET": "bucket",
        "FAKE_R2_FIXTURE": str(fixture),
    })
    return env


def test_bootstrap_box_b_fetches_step7_projection_json_with_real_script(tmp_path):
    fixture = _make_fixture(tmp_path)
    helper = _fake_helper(tmp_path)
    repo = tmp_path / "repo"
    proc = subprocess.run(
        [
            "bash", str(_BOX_A / "bootstrap_box.sh"), "--commit", _COMMIT, "--box", "b",
            "--repo-dir", str(repo), "--data-dir", str(tmp_path / "data"), "--helper", str(helper),
        ],
        env=_env(fixture),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    proj = repo / "outputs/s18_status/box_a/step7_box_b_projection.json"
    assert proj.is_file()
    assert json.loads(proj.read_text())["decision"]["route"] == "warm_start"
    assert (repo / "outputs/arm_aware_v2/reachable_pose_set/reachable_pose_set.npz").read_bytes() == b"npz-bytes"
    assert "secret" not in proc.stdout + proc.stderr


def test_bootstrap_box_allows_env_example_in_package(tmp_path):
    fixture = _make_fixture(
        tmp_path,
        extra_files=(
            ("repo/.env.example", b"EXAMPLE_ONLY=1\n"),
            ("repo/config/.env.example", b"EXAMPLE_ONLY=2\n"),
        ),
    )
    repo = tmp_path / "repo"
    proc = subprocess.run(
        [
            "bash", str(_BOX_A / "bootstrap_box.sh"), "--commit", _COMMIT, "--box", "a",
            "--repo-dir", str(repo), "--data-dir", str(tmp_path / "data"),
            "--helper", str(_fake_helper(tmp_path)),
        ],
        env=_env(fixture),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert (repo / ".env.example").read_text() == "EXAMPLE_ONLY=1\n"
    assert (repo / "config/.env.example").read_text() == "EXAMPLE_ONLY=2\n"


@pytest.mark.parametrize("name", ["repo/.env", "repo/.env.local", "repo/config/.env"])
def test_bootstrap_box_refuses_real_env_files_in_package(tmp_path, name):
    fixture = _make_fixture(tmp_path, extra_files=((name, b"SECRET=never-ship\n"),))
    repo = tmp_path / "repo"
    proc = subprocess.run(
        [
            "bash", str(_BOX_A / "bootstrap_box.sh"), "--commit", _COMMIT, "--box", "a",
            "--repo-dir", str(repo), "--data-dir", str(tmp_path / "data"),
            "--helper", str(_fake_helper(tmp_path)),
        ],
        env=_env(fixture),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 4
    assert "refusing: .env found in package" in proc.stderr
    assert not repo.exists()
    assert "never-ship" not in proc.stdout + proc.stderr


def test_bootstrap_box_b_fails_loudly_when_projection_missing(tmp_path):
    fixture = _make_fixture(tmp_path, with_projection=False)
    helper = _fake_helper(tmp_path)
    proc = subprocess.run(
        [
            "bash", str(_BOX_A / "bootstrap_box.sh"), "--commit", _COMMIT, "--box", "b",
            "--repo-dir", str(tmp_path / "repo"), "--data-dir", str(tmp_path / "data"),
            "--helper", str(helper),
        ],
        env=_env(fixture),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 5
    assert "step7_box_b_projection.json" in proc.stderr


def test_run_box_b_train_missing_projection_names_r2_source(tmp_path):
    proc = subprocess.run(
        ["bash", str(_BOX_A / "run_box_b_train.sh"), "--projection", str(tmp_path / "missing.json"), "--dry-run"],
        cwd=_REPO,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 2
    assert "s18/leg/box_a/step7_box_b_projection.json" in proc.stderr
    assert "bootstrap_box.sh --box b" in proc.stderr


def test_single_file_upload_is_checked_against_its_parent_folder(tmp_path, monkeypatch):
    from scripts.box_a import r2_transfer

    calls = []
    monkeypatch.setattr(r2_transfer, "_with_config", lambda fn: fn({}, tmp_path / "conf"))
    monkeypatch.setattr(r2_transfer, "_remote", lambda values, prefix: f"remote:bucket/{prefix}")
    monkeypatch.setattr(r2_transfer, "_run_rclone", lambda config, values, args, label: calls.append(args))
    probe = tmp_path / "probe.txt"
    probe.write_text("x", encoding="utf-8")
    r2_transfer.upload(probe, "s22/box_a/results/probe.txt", check=True)
    assert calls[-1][:3] == ["check", str(tmp_path), "remote:bucket/s22/box_a/results"]
    assert "/probe.txt" in calls[-1]
