"""safe_cmd.sh: only requested variables load, and their values never reach the output."""

from __future__ import annotations

import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
SCRIPT = REPO / "scripts" / "host" / "safe_cmd.sh"
SECRET = "Zx9QwErTyUiOp123456"


def _env(tmp_path: Path) -> Path:
    path = tmp_path / "env"
    path.write_text(f"# comment\nFAKE_KEY={SECRET}\nOTHER_VAR=notneeded\n")
    return path


def _run(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run([str(SCRIPT), *args], capture_output=True, text=True, check=False)


def test_value_is_exported_but_redacted(tmp_path):
    res = _run(["--env-file", str(_env(tmp_path)), "--need", "FAKE_KEY", "--", "bash", "-c",
                'echo "v=$FAKE_KEY other=[${OTHER_VAR:-unset}]"'])
    assert res.returncode == 0
    assert SECRET not in res.stdout + res.stderr
    assert "v=***" in res.stdout
    assert "other=[unset]" in res.stdout


def test_nonzero_status_is_preserved_and_output_still_redacted(tmp_path):
    res = _run(["--env-file", str(_env(tmp_path)), "--need", "FAKE_KEY", "--", "bash", "-c",
                'echo "boom $FAKE_KEY"; exit 7'])
    assert res.returncode == 7
    assert SECRET not in res.stdout + res.stderr
    assert "boom ***" in res.stdout


def test_forbidden_session_keys_are_refused(tmp_path):
    for name in ("RUNPOD_API_KEY", "VAST_API_KEY"):
        res = _run(["--env-file", str(_env(tmp_path)), "--need", name, "--", "true"])
        assert res.returncode == 2
        assert "never loaded" in res.stderr


def test_missing_variable_fails_before_running(tmp_path):
    marker = tmp_path / "ran"
    res = _run(["--env-file", str(_env(tmp_path)), "--need", "NOT_THERE", "--", "touch", str(marker)])
    assert res.returncode == 2
    assert not marker.exists()
