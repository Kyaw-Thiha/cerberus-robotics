"""The Q4 box session script: syntax, its dry run, and that the dry run touches nothing."""

from __future__ import annotations

import json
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


def test_dry_run_passes_resume_when_ladder_state_exists(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    (data / "ladder_state.json").write_text("{}")
    proc = subprocess.run(
        ["bash", str(SCRIPT), "b", "p", "1800000000", "2.5", "2.7", "--dry-run"],
        capture_output=True, text=True, timeout=120, check=False, cwd=REPO,
        env=dict(os.environ, DATA=str(data), RCLONE_CONF=str(tmp_path / "absent.conf")))
    assert proc.returncode == 0
    assert "--resume" in proc.stdout


def test_dry_run_sweep_has_a_timeout():
    proc = subprocess.run(
        ["bash", str(SCRIPT), "b", "p", "1800000000", "2.5", "2.7", "--dry-run"],
        capture_output=True, text=True, timeout=120, check=False, cwd=REPO,
        env=dict(os.environ, DATA=str(Path("/tmp") / "q4-no-data"), RCLONE_CONF="/nonexistent.conf"))
    assert proc.returncode == 0
    assert "timeout 180 rclone copy" in proc.stdout


def _docker_shim(tmp_path: Path, video_rc: int, video_line: str) -> Path:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    shim = bin_dir / "docker"
    shim.write_text(f"""#!/usr/bin/env bash
cmd="${{@: -1}}"
if [[ "$cmd" == *nvidia-smi* ]]; then echo "GPU 0: NVIDIA L40 (UUID: x)"; exit 0; fi
if [[ "$cmd" == *torch.cuda* ]]; then echo True; exit 0; fi
if [[ "$cmd" == *q4_video.py* ]]; then echo "{video_line}"; exit {video_rc}; fi
exit 0
""")
    shim.chmod(0o755)
    return bin_dir


def _run_session(tmp_path: Path, bin_dir: Path):
    data = tmp_path / "data"
    data.mkdir(exist_ok=True)
    (data / "video_plan.json").write_text(json.dumps(
        {"run": True, "entries": [{"name": "K0", "spec": {}, "attempts": 1}]}))
    conf = tmp_path / "rclone.conf"
    conf.write_text("[r2]\ntype = alias\nremote = /tmp\n")
    env = dict(os.environ, DATA=str(data), RCLONE_CONF=str(conf),
               PATH=f"{bin_dir}:{os.environ['PATH']}")
    proc = subprocess.run(
        ["bash", str(SCRIPT), "b", "p", str(int(__import__("time").time())), "2.5", "2.7"],
        capture_output=True, text=True, timeout=300, check=False, cwd=REPO, env=env)
    return proc, data


REAL_OOM_MESSAGE = ("NO VIDEO: RTX OOM signature in the log; the session may retry once at lower resolution")
REAL_NO_CAPTURE = ("NO VIDEO / NOT AVAILABLE: the runner produced no attempt_*.mp4 and there is no RTX OOM signature "
                   "(capture failed or unsupported); the session must not retry")


def test_video_retries_only_on_an_oom_signature(tmp_path):
    # N4: the shim prints exactly what q4_video.py prints for an OOM and exits 4.
    proc, data = _run_session(tmp_path, _docker_shim(tmp_path, 4, REAL_OOM_MESSAGE))
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    assert (data / "video_K0_single.log").is_file()   # retried once at lower resolution


def test_video_without_capture_support_is_not_retried(tmp_path):
    proc, data = _run_session(tmp_path, _docker_shim(tmp_path, 5, REAL_NO_CAPTURE))
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    assert not (data / "video_K0_single.log").exists()
    assert "NOT AVAILABLE" in (data / "session.log").read_text()
