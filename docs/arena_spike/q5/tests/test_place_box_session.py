"""Dry-run tests for the place session script (no Docker, no GPU, no credentials)."""

from __future__ import annotations

import os
import re
import subprocess
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
Q5 = REPO / "docs" / "arena_spike" / "q5"
SCRIPT = Q5 / "place_box_session.sh"
SECRET_PATTERNS = ("AKIA", "SECRET_KEY", "secret_key", "access_key", "ACCESS_KEY", "private_key", "password")


def _run_dry(tmp_path: Path, start: int | None = None):
    data = tmp_path / "data"
    env = dict(os.environ, DATA=str(data), RCLONE_CONF=str(tmp_path / "absent-rclone.conf"))
    argv = [
        "bash", str(SCRIPT), "my-bucket", "s17/q5/place",
        str(int(time.time()) if start is None else start), "--dry-run",
    ]
    proc = subprocess.run(argv, capture_output=True, text=True, timeout=180, check=False, cwd=REPO, env=env)
    return proc, data


def test_syntax_check():
    proc = subprocess.run(["bash", "-n", str(SCRIPT)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_dry_run_plans_every_step_and_creates_nothing(tmp_path):
    proc, data = _run_dry(tmp_path)
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    out = proc.stdout
    flat = re.sub(r"\\(.)", r"\1", out)
    assert "[dry-run] step prep start" in out and "[dry-run] step gate start" in out
    # specs: cameras on, fixed global tiled 224x224 (128 fallback), same seed every arm
    for token in ('"enable_cameras": true', '"camera_mode": "fixed"', '"camera_resolution": 224',
                  '"camera_resolution": 128', '"camera_proof_dir"', '"stills": false', '"seed": 1'):
        assert token in flat, token
    # run1 closeup, strict 10 attempts, arm knobs
    assert '"debug_closeup_camera": true' in flat
    for token in ('"place_forward_offset_m": 0.02', '"place_forward_offset_m": 0.04',
                  '"place_forward_offset_m": 0.06', '"pad_friction": 1.0', '"pad_friction": 2.0',
                  '"cube_friction": 1.0', '"cube_friction": 2.0', '"combine": "max"',
                  '"drive_stiffness": 2000.0', '"drive_effort": 100.0',
                  '"grasp_forward_offset_m": 0.02', '"grasp_forward_offset_m": 0.035',
                  '"grasp_forward_offset_m": 0.05', '"grasp_z_offset": -0.01',
                  '"descend_place_speed_scale": 0.5', '"descend_place_speed_scale": 0.25'):
        assert token in flat, token
    assert "--attempts 3" in flat and "--attempts 10" in flat
    assert "--max_attempts=3" in out and "--max_attempts=10" in out
    # order: run1, strict, armP, armB, armD, armA, armC
    order_tokens = ["--variant run1", "--variant strict", "--variant armP", "--variant armB",
                    "--variant armD", "--variant armA", "--variant armC"]
    positions = [flat.index(tok) for tok in order_tokens]
    assert positions == sorted(positions)
    assert "--out-dir /workspace/cerberus-data/s17/q5_place/armP/p0p02" in flat
    # OOM fallback specs must write proof into the directory that step's scorer/video copy reads.
    assert "/workspace/cerberus-data/s17/q5_place/run1/baseline_128/proof" in flat
    assert "/workspace/cerberus-data/s17/q5_place/run1/baseline_nostills/proof" in flat
    # proof clips copied to a flat videos dir per arm/param/attempt, then scored + swept after every step
    assert "side_by_side.mp4" in flat
    assert "videos/armP_p0p02_attempt<k>.mp4" in flat
    assert "place_score.py score" in flat and "--summary" in flat
    assert "place_score.py aggregate" in flat
    assert "rclone copy /data r2:my-bucket/s17/q5/place" in flat
    # conditional release/open check and skip rule, except armA
    assert "release/open check after armP/p0p02" in out
    assert "skip remaining lower-priority arms except armA" in out
    # final r2check is rclone check, not size totals
    assert "rclone check /data r2:my-bucket/s17/q5/place" in flat
    assert "step r2check start" in out
    # caps and stop rules
    assert "caps 1.5 h / $1.7" in out and "1.09 USD/h" in out
    assert "stop new launches at 80% (1.2 h)" in out
    assert "r2:my-bucket/s17/q5/place" in out
    assert re.search(r"timeout \d+s docker run", flat), "experiment launches are not wrapped in timeout"
    # dry run creates nothing and leaks no secrets
    assert not data.exists()
    assert not (tmp_path / "absent-rclone.conf").exists()
    for pattern in SECRET_PATTERNS:
        assert pattern not in out


def test_missing_arguments_exit_2(tmp_path):
    proc = subprocess.run(
        ["bash", str(SCRIPT), "bucket"], capture_output=True, text=True, timeout=60,
        check=False, env=dict(os.environ, DATA=str(tmp_path / "d")),
    )
    assert proc.returncode == 2
    assert "usage:" in proc.stderr


def test_past_80_percent_stops_new_launches_and_writes_marker(tmp_path):
    start = int(time.time()) - int(1.3 * 3600)
    proc, data = _run_dry(tmp_path, start=start)
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    out = proc.stdout
    assert "STOPPED_AT_80PCT" in out
    assert "step run1_baseline start" not in out
    assert "step strict_baseline start" not in out
    assert "step armP_p0p02 start" not in out
    assert not data.exists()


def test_session_docs_and_final_r2check_contract():
    source = SCRIPT.read_text()
    assert "--max_attempts" in source and "STOPPED_AT_80PCT" in source
    assert "rclone check" in source and "rclone copy" in source
    readme = (Q5 / "PLACE_SESSION.md").read_text()
    assert "80%" in readme and "STOPPED_AT_80PCT" in readme and "rclone check" in readme
    assert "place_box_session.sh" in readme and "1.2 h" in readme
