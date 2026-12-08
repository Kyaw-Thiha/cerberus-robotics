"""The post-acceptance shell orchestrator: dry-run runs nothing, a failed acceptance is refused.

The dry-run assertion is behavioural, not textual: ``docker`` and ``python3`` are replaced by marker shims on PATH and
must not be executed. (``git`` stays real: the script resolves the repo root with it before anything else.)
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
SCRIPT = REPO / "docs/arena_spike/q4/post/q4_post_acceptance.sh"


def shims(tmp_path: Path) -> tuple[Path, Path, Path]:
    bindir = tmp_path / "bin"
    bindir.mkdir()
    docker_marker = tmp_path / "docker.marker"
    python_marker = tmp_path / "python.marker"
    for name, marker in (("docker", docker_marker), ("python3", python_marker)):
        path = bindir / name
        path.write_text(f"#!/usr/bin/env bash\necho \"{name} executed: $*\" >> {marker}\nexit 1\n")
        path.chmod(0o755)
    return bindir, docker_marker, python_marker


def run_script(tmp_path: Path, config: Path, *extra: str):
    bindir, docker_marker, python_marker = shims(tmp_path)
    env = dict(os.environ, PATH=f"{bindir}:{os.environ['PATH']}")
    proc = subprocess.run(["bash", str(SCRIPT), "bucket", "s17/q4", "1700000000", "2.5", "2.7", str(config),
                           *extra], capture_output=True, text=True, timeout=120, check=False, env=env)
    return proc, docker_marker, python_marker


def test_dry_run_prints_every_step_and_executes_nothing(tmp_path):
    config = tmp_path / "committed_config.json"
    config.write_text('{"passed": true, "held": 7, "trials": 10, "spec": {"hold": "closed_loop"}}')
    proc, docker_marker, python_marker = run_script(tmp_path, config, "--dry-run")
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert not docker_marker.exists(), "dry-run executed docker"
    assert not python_marker.exists(), "dry-run executed python3"
    out = proc.stdout
    for step in ("prep", "gate", "version", "seed", "annotate", "generate", "convert"):
        assert f"step {step} start" in out, step
    assert "budget gate generate" in out
    assert "r2:bucket/s17/q4/post" in out, "artefacts must land under <PREFIX>/post"
    assert out.count("[dry-run]") >= 20


def test_failed_acceptance_is_refused_before_any_container(tmp_path):
    config = tmp_path / "committed_config.json"
    config.write_text('{"passed": false, "held": 2, "trials": 10, "spec": {"hold": "closed_loop"}}')
    proc, docker_marker, _ = run_script(tmp_path, config)
    assert proc.returncode == 2
    assert "REFUSED" in proc.stdout + proc.stderr
    assert not docker_marker.exists(), "a failed acceptance must not cost a container launch"


def test_usage_error_without_arguments():
    proc = subprocess.run(["bash", str(SCRIPT)], capture_output=True, text=True, timeout=60, check=False)
    assert proc.returncode == 2
    assert "usage:" in proc.stderr
