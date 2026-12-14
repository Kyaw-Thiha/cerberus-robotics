"""nvidia_key_env.sh exports only NVIDIA_API_KEY and never leaks its value."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "nvidia_key_env.sh"
FAKE_KEY = "fake-test-key-value-do-not-print"


def _run_source(env_file: Path, home: Path) -> subprocess.CompletedProcess[str]:
    # Print only variable names plus the set/unset marker; never values.
    cmd = (
        f'source "{SCRIPT}"\n'
        'printf "ENV_SET=%s\\n" "${NVIDIA_API_KEY:+1}"\n'
        "env | cut -d= -f1 | sort\n"
    )
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": str(home),
        "NVIDIA_KEY_ENV_FILE": str(env_file),
    }
    return subprocess.run(
        ["bash", "-c", cmd],
        env=env,
        text=True,
        capture_output=True,
        check=False,
        timeout=10,
    )


def test_exports_only_nvidia_api_key_and_never_prints_value(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "# decoy comment containing fake-test-key-value-do-not-print",
                "AWS_SECRET_ACCESS_KEY=decoy-aws-value",
                "NGC_API_KEY=decoy-ngc-value",
                "NVIDIA_API_KEY_BACKUP=decoy-backup-value",
                "DECOY_NVIDIA_API_KEY=decoy-prefixed-value",
                f'NVIDIA_API_KEY="{FAKE_KEY}"',
                "OTHER_SECRET=decoy-other-value",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    result = _run_source(env_file, tmp_path)

    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    assert FAKE_KEY not in result.stdout
    assert FAKE_KEY not in result.stderr
    assert "decoy-" not in result.stdout
    assert "decoy-" not in result.stderr

    lines = result.stdout.splitlines()
    assert lines[0] == "NVIDIA_API_KEY: set"
    assert "ENV_SET=1" in lines
    exported_names = set(lines[2:])
    assert "NVIDIA_API_KEY" in exported_names
    for decoy_name in (
        "AWS_SECRET_ACCESS_KEY",
        "NGC_API_KEY",
        "NVIDIA_API_KEY_BACKUP",
        "DECOY_NVIDIA_API_KEY",
        "OTHER_SECRET",
    ):
        assert decoy_name not in exported_names


def test_accepts_export_prefix_single_quotes_and_crlf(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_bytes(f"export NVIDIA_API_KEY='{FAKE_KEY}'\r\nNGC_API_KEY=x\r\n".encode())

    result = _run_source(env_file, tmp_path)

    assert result.returncode == 0
    assert result.stderr == ""
    assert result.stdout.splitlines()[0] == "NVIDIA_API_KEY: set"
    assert FAKE_KEY not in result.stdout
    assert "NGC_API_KEY" not in result.stdout.splitlines()[2:]


def test_missing_name_prints_unset_and_does_not_export(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "NVIDIA_API_KEY_BACKUP=decoy-backup-value\nDECOY_NVIDIA_API_KEY=decoy-prefixed-value\n",
        encoding="utf-8",
    )

    result = _run_source(env_file, tmp_path)

    assert result.returncode == 0
    assert result.stderr == ""
    lines = result.stdout.splitlines()
    assert lines[0] == "NVIDIA_API_KEY: unset"
    assert "ENV_SET=" in lines
    exported_names = set(lines[2:])
    assert "NVIDIA_API_KEY" not in exported_names
    assert "NVIDIA_API_KEY_BACKUP" not in exported_names
    assert "DECOY_NVIDIA_API_KEY" not in exported_names


def test_missing_env_file_prints_unset(tmp_path: Path) -> None:
    result = _run_source(tmp_path / "does-not-exist.env", tmp_path)

    assert result.returncode == 0
    assert result.stderr == ""
    assert result.stdout.splitlines()[0] == "NVIDIA_API_KEY: unset"
    assert "NVIDIA_API_KEY" not in set(result.stdout.splitlines()[2:])
