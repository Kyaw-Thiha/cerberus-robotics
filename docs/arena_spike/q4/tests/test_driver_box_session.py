"""The Q4 box session script: syntax, its dry run, and that the dry run touches nothing."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
SCRIPT = REPO / "docs/arena_spike/q4/q4_box_session.sh"


def test_syntax_check():
    proc = subprocess.run(["bash", "-n", str(SCRIPT)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_dry_run_prints_every_command_and_creates_nothing(tmp_path):
    data = tmp_path / "data"
    conf = tmp_path / "absent-rclone.conf"  # dry run must not need the credential file
    env = dict(os.environ, DATA=str(data), RCLONE_CONF=str(conf))
    proc = subprocess.run(
        ["bash", str(SCRIPT), "my-bucket", "s17/q4/ladder", "1800000000", "2.5", "2.7", "--dry-run"],
        capture_output=True, text=True, timeout=120, check=False, cwd=REPO, env=env)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    out = proc.stdout
    assert "[dry-run] step prep start" in out
    assert "[dry-run] step gate start" in out
    assert "[dry-run] step ladder start" in out
    # the plan prints each docker argv shell-quoted (%q), so spaces are escaped: assert the tokens
    assert "q4_ladder_driver.py" in out and "--mode" in out
    assert "--session-start-epoch" in out and "1800000000" in out
    assert "--cap-h" in out and "2.5" in out and "--cap-usd" in out and "2.7" in out
    assert "nvidia-smi" in out and "torch.cuda.is_available" in out
    assert "rclone copy /data r2:my-bucket/s17/q4/ladder" in out
    assert "q4_video.py" in out
    assert "Q4_R2_TARGET=r2:my-bucket/s17/q4/ladder" in out
    assert not data.exists()
    assert not conf.exists()


def test_missing_arguments_exit_2(tmp_path):
    proc = subprocess.run(["bash", str(SCRIPT)], capture_output=True, text=True, timeout=60,
                          check=False, env=dict(os.environ, DATA=str(tmp_path / "d")))
    assert proc.returncode == 2
    assert "usage:" in proc.stderr
