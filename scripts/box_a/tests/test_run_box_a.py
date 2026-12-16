"""CPU tests for the Box A orchestrator (bash -n + dry-run plan; nothing is executed)."""

from __future__ import annotations

import subprocess
from pathlib import Path

_SCRIPT = Path(__file__).resolve().parents[1] / "run_box_a.sh"
_REPO = Path(__file__).resolve().parents[3]


def test_bash_syntax():
    proc = subprocess.run(["bash", "-n", str(_SCRIPT)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_dry_run_prints_plan_without_executing():
    proc = subprocess.run(
        ["bash", str(_SCRIPT), "--dry-run"],
        cwd=_REPO,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    out = proc.stdout
    for step in range(1, 8):
        assert f"[dry-run] step {step}:" in out
    assert "r2_transfer.py upload" in out
    assert "kit_retry" in out and "vm_container" in out
    assert "frozen_policy_in_skill_env.py" in out
    assert "box_b_projection.py" in out


def test_unknown_argument_is_rejected():
    proc = subprocess.run(
        ["bash", str(_SCRIPT), "--bogus"],
        cwd=_REPO,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 2


def test_script_uses_retry_wrapper_and_env_only_r2_helper():
    text = _SCRIPT.read_text(encoding="utf-8")
    assert "scripts/host/kit_retry.sh" in text
    assert "scripts/host/vm_container.sh" in text
    assert "scripts/box_a/r2_transfer.py" in text
    assert "outputs/s18_status/box_a" in text
    # The orchestrator itself must not print R2 variables.
    for secret_name in ("R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY", "R2_ACCOUNT_ID"):
        assert f"echo ${secret_name}" not in text
        assert f"echo \"${secret_name}\"" not in text
