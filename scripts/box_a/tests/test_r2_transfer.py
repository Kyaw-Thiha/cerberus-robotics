"""CPU tests for the env-only, mode-600 R2 transfer helper (fake rclone; no network)."""

from __future__ import annotations

import json
import pytest
import os
import subprocess
import sys
from pathlib import Path

_HELPER = Path(__file__).resolve().parents[1] / "r2_transfer.py"
_SECRETS = {
    "R2_ACCOUNT_ID": "acct-test-12345",
    "R2_ACCESS_KEY_ID": "AKIATESTKEYEXAMPLE",
    "R2_SECRET_ACCESS_KEY": "secret-test-value-DO-NOT-LEAK",
    "R2_BUCKET": "bucket-test-example",
}


def _fake_rclone(tmp_path: Path) -> Path:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    script = bin_dir / "rclone"
    script.write_text(
        "#!/usr/bin/env python3\n"
        "import os, shutil, sys\n"
        "args = sys.argv[1:]\n"
        "if args and args[0] == 'version':\n"
        "    print('rclone v1.75.1')\n"
        "    sys.exit(0)\n"
        "with open(os.environ['S18Q_FAKE_LOG'], 'a') as f:\n"
        "    f.write(' '.join(args) + '\\n')\n"
        "if '--config' in args:\n"
        "    cfg = args[args.index('--config') + 1]\n"
        "    capture = os.environ.get('S18Q_CAPTURE_CONFIG')\n"
        "    if capture:\n"
        "        shutil.copyfile(cfg, capture)\n"
        "        with open(capture + '.mode', 'w') as f:\n"
        "            f.write(oct(os.stat(cfg).st_mode & 0o777))\n"
        "        with open(capture + '.path', 'w') as f:\n"
        "            f.write(os.path.abspath(cfg))\n"
        "print('fake rclone ok')\n",
        encoding="utf-8",
    )
    script.chmod(0o755)
    return bin_dir


def test_smoke_builds_600_config_outside_repo_and_never_prints_values(tmp_path):
    bin_dir = _fake_rclone(tmp_path)
    env = os.environ.copy()
    env.update(_SECRETS)
    env["PATH"] = f"{bin_dir}:{env.get('PATH', '')}"
    capture = tmp_path / "capture.conf"
    log = tmp_path / "calls.log"
    env["S18Q_CAPTURE_CONFIG"] = str(capture)
    env["S18Q_FAKE_LOG"] = str(log)
    proc = subprocess.run(
        [sys.executable, str(_HELPER), "smoke", "--track", "leg"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    output = proc.stdout + proc.stderr
    for value in _SECRETS.values():
        assert value not in output
    assert capture.is_file()
    assert capture.with_suffix(capture.suffix + ".mode").read_text().strip() == "0o600"
    config_path = Path(capture.with_suffix(capture.suffix + ".path").read_text().strip())
    assert capture.name not in str(config_path)  # capture is a copy; the real temp config is elsewhere
    repo = _HELPER.resolve().parents[2]
    assert repo not in config_path.parents
    assert "access_key_id = AKIATESTKEYEXAMPLE" in capture.read_text()
    assert "secret_access_key = secret-test-value-DO-NOT-LEAK" in capture.read_text()
    assert "endpoint = https://acct-test-12345.r2.cloudflarestorage.com" in capture.read_text()
    calls = log.read_text()
    assert "copy" in calls and "check" in calls
    # Remote prefix is under s18/<track>/ and credentials never appear in command lines/output.
    assert "s18/leg/box_a/smoke" in calls
    for key in ("R2_ACCOUNT_ID", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY"):
        assert _SECRETS[key] not in calls
    assert _SECRETS["R2_BUCKET"] not in proc.stdout + proc.stderr


def test_smoke_dry_run_needs_no_env(tmp_path):
    env = {k: v for k, v in os.environ.items() if not k.startswith("R2_")}
    proc = subprocess.run(
        [sys.executable, str(_HELPER), "smoke", "--track", "leg", "--dry-run"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["dry_run"] is True
    assert payload["prefix"] == "s18/leg/box_a/smoke"


def test_missing_env_reports_names_not_values(tmp_path):
    env = {k: v for k, v in os.environ.items() if not k.startswith("R2_")}
    env["R2_ACCOUNT_ID"] = "acct-should-not-print"
    proc = subprocess.run(
        [sys.executable, str(_HELPER), "smoke", "--track", "leg"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1
    assert "R2_SECRET_ACCESS_KEY" in proc.stderr
    assert "acct-should-not-print" not in proc.stderr + proc.stdout


def test_rclone_timeout_is_configurable_and_reported_as_r2_error(monkeypatch, tmp_path):
    import importlib.util

    spec = importlib.util.spec_from_file_location("_r2_transfer_timeout", _HELPER)
    r2 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(r2)
    seen: list[float] = []

    def fake_run(cmd, **kwargs):
        seen.append(float(kwargs["timeout"]))
        raise subprocess.TimeoutExpired(cmd, kwargs["timeout"])

    monkeypatch.setattr(r2.subprocess, "run", fake_run)
    with pytest.raises(r2.R2Error, match="timed out"):
        r2._run_rclone(tmp_path / "c.conf", {}, ["copy", "a", "b"], label="upload", timeout_s=7.5)
    assert seen == [7.5]
