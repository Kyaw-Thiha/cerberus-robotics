"""The Q5 camera session script and its two pure helpers (dry-run only; no Docker, no GPU)."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
Q5 = REPO / "docs" / "arena_spike" / "q5"
SCRIPT = Q5 / "cam_box_session.sh"
SECRET_PATTERNS = ("AKIA", "SECRET_KEY", "secret_key", "access_key", "ACCESS_KEY", "private_key", "password")


def run_dry(tmp_path: Path, start: int | None = None, extra: list[str] | None = None):
    data = tmp_path / "data"
    env = dict(os.environ, DATA=str(data), RCLONE_CONF=str(tmp_path / "absent-rclone.conf"))
    argv = [
        "bash",
        str(SCRIPT),
        "my-bucket",
        "s17/q5/cam",
        str(int(time.time()) if start is None else start),
        *(extra or []),
        "--dry-run",
    ]
    proc = subprocess.run(argv, capture_output=True, text=True, timeout=120, check=False, cwd=REPO, env=env)
    return proc, data


def test_syntax_check():
    proc = subprocess.run(["bash", "-n", str(SCRIPT)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_dry_run_plans_every_step_and_creates_nothing(tmp_path):
    proc, data = run_dry(tmp_path)
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    out = proc.stdout
    # container_cmd uses printf %q, so metacharacters inside the docker argv are backslash-escaped: compare flattened.
    flat = re.sub(r"\\(.)", r"\1", out)
    assert "[dry-run] step prep start" in out and "[dry-run] step gate start" in out
    for name in ("cam_fixed", "cam_fixed_128", "cam_fixed_nostills", "cam_body",
                 "place_baseline", "place_hold", "place_slow", "place_fwd"):
        assert f"--variant {name}" in flat
    # the dry run prints the q4_run invocation (the spec it carries); recorder flags are covered by
    # test_recorder_args_forward_camera_proof_and_place_knobs.
    assert '"enable_cameras": true' in flat
    assert '"camera_mode": "fixed"' in flat and '"camera_mode": "body"' in flat
    assert '"camera_resolution": 224' in flat and '"camera_resolution": 128' in flat
    assert '"camera_proof_dir"' in flat and '"no_stills": true' in flat
    assert '"place_hold_steps": 40' in flat
    assert '"descend_place_speed_scale": 0.5' in flat
    assert '"grasp_forward_offset_m": 0.0636' in flat
    assert "--pick_kind" not in flat  # q4_run defaults to the arena pick object
    assert "q4_run.py" in flat and "q5_place_check.py" in flat
    # caps and stop rule
    assert "caps 2.5 h / $2.8" in out and "1.09 USD/h" in out
    assert "stop new launches at 2.0 h" in out
    assert "r2:my-bucket/s17/q5/cam" in out
    assert "timeout 180 rclone copy" in out
    # every experiment container is bounded by the remaining session budget
    assert re.search(r"timeout \d+s docker run", flat), "experiment launches are not wrapped in timeout"
    assert "CAPPED" not in out  # dry run never executes, so nothing is capped
    # nothing created, nothing secret
    assert not data.exists()
    assert not (tmp_path / "absent-rclone.conf").exists()
    for pattern in SECRET_PATTERNS:
        assert pattern not in out


def test_missing_arguments_exit_2(tmp_path):
    proc = subprocess.run(["bash", str(SCRIPT), "bucket"], capture_output=True, text=True, timeout=60,
                          check=False, env=dict(os.environ, DATA=str(tmp_path / "d")))
    assert proc.returncode == 2
    assert "usage:" in proc.stderr


def test_urdf_check_accepts_the_repo_layout():
    source = (Q5 / "cam_box_session.sh").read_text()
    assert "base / 'urdf' / 'go2_arx5.urdf'" in source
    assert "required = ('go2_arx5_patched.usd', 'go2_arx5_padboxes.usd')" in source


def test_past_two_hours_stops_new_launches_and_prints_the_marker(tmp_path):
    start = int(time.time()) - int(2.25 * 3600)
    proc, data = run_dry(tmp_path, start=start)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    out = proc.stdout
    assert "STOPPED_AT_2H" in out
    # no experiment launch, only the marker line for each suppressed run
    assert "step cam_fixed start" not in out
    assert "step place_baseline start" not in out
    assert not data.exists()


def test_recorder_args_forward_camera_proof_and_place_knobs():
    sys.path.insert(0, str(REPO / "docs" / "arena_spike" / "q4"))
    import q4_run

    class Args:
        attempts = 1
        out_dir = "/tmp/out"
        pick_kind = "arena"

    spec = {
        "asset": "padboxes",
        "pad_box_thickness_mm": 5.0,
        "hold": "as_run",
        "stills": False,
        "enable_cameras": True,
        "camera_mode": "fixed",
        "camera_resolution": 128,
        "camera_proof_dir": "/tmp/out/proof",
        "place_hold_steps": 40,
        "descend_place_speed_scale": 0.5,
        "grasp_forward_offset_m": 0.0636,
    }
    argv = q4_run._recorder_args(Args(), spec)
    joined = " ".join(argv)
    assert "--enable_cameras" in argv
    assert "--stills" not in joined
    for token in ("--camera_mode fixed", "--camera_resolution 128",
                  "--camera-proof-dir /tmp/out/proof", "--place_hold_steps 40",
                  "--descend_place_speed_scale 0.5", "--grasp_forward_offset_m 0.0636"):
        assert token in joined
    # cameras-off spec: no camera flags at all
    off = q4_run._recorder_args(Args(), {"asset": "padboxes", "stills": False})
    assert "--enable_cameras" not in off and "--camera_mode" not in " ".join(off)


def test_q5_spec_uses_the_committed_working_config():
    sys.path.insert(0, str(Q5))
    import q5_spec

    base = q5_spec.committed_config()
    assert base["asset"] == "padboxes" and base["pad_box_thickness_mm"] == 5.0
    assert base["hold"] == "as_run"
    assert (base["drive_stiffness"], base["drive_damping"], base["drive_effort"]) == (1000.0, 100.0, 50.0)
    spec = q5_spec.pick_spec()
    assert spec["stills"] is False and "enable_cameras" not in spec
    fixed = q5_spec.pick_spec(camera_mode="fixed", camera_resolution=224, camera_proof_dir="/p")
    assert fixed["enable_cameras"] is True and fixed["camera_mode"] == "fixed"
    assert fixed["camera_resolution"] == 224 and fixed["camera_proof_dir"] == "/p"
    assert q5_spec.pick_spec(camera_mode="fixed", no_stills=True)["no_stills"] is True
    assert q5_spec.pick_spec(place_hold_steps=40)["place_hold_steps"] == 40
    assert q5_spec.pick_spec(descend_place_speed_scale=0.5)["descend_place_speed_scale"] == 0.5
    assert q5_spec.pick_spec(grasp_forward_offset_m=0.0636)["grasp_forward_offset_m"] == 0.0636


def test_place_check_reads_descend_place_height():
    sys.path.insert(0, str(Q5))
    import q5_place_check

    rows = [
        {"attempt": 0, "phase": "lift", "pick_z": 0.40},
        {"attempt": 0, "phase": "descend_place", "pick_z": 0.42},
        {"attempt": 0, "phase": "descend_place", "pick_z": 0.419},
    ]
    held = q5_place_check.descend_place_hold(rows)
    assert held["descend_place_rows"] == 2
    assert held["held_at_end_of_descend_place"] is True
    assert held["drop_m"] == pytest_approx(-0.001)
    rows[-1]["pick_z"] = 0.335
    dropped = q5_place_check.descend_place_hold(rows)
    assert dropped["held_at_end_of_descend_place"] is False
    assert dropped["drop_m"] == pytest_approx(-0.085)
    empty = q5_place_check.descend_place_hold([{"attempt": 0, "phase": "above_pick"}])
    assert empty["descend_place_rows"] == 0 and empty["held_at_end_of_descend_place"] is None


def pytest_approx(value):
    import pytest

    return pytest.approx(value)


def test_place_check_writes_a_jsonl_row(tmp_path):
    trace = tmp_path / "trace.jsonl"
    trace.write_text(json.dumps({"attempt": 0, "phase": "descend_place", "pick_z": 0.41}) + "\n")
    report = tmp_path / "report.json"
    report.write_text(json.dumps({"passed": False, "progress": {"attempts": [{"index": 0, "status": "script_failed"}]}}))
    out = tmp_path / "results.jsonl"
    proc = subprocess.run([sys.executable, str(Q5 / "q5_place_check.py"), str(trace), str(report), str(out)],
                          capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    row = json.loads(out.read_text().splitlines()[0])
    assert row["attempt"] == 0 and row["held_at_end_of_descend_place"] is True
    assert row["attempt_statuses"] == {"0": "script_failed"} and row["passed"] is False


def test_q5_spec_plumbs_place_forward_offset_and_debug_closeup():
    sys.path.insert(0, str(Q5))
    import q5_spec

    spec = q5_spec.pick_spec(place_forward_offset_m=0.04)
    assert spec["place_forward_offset_m"] == 0.04
    assert "grasp_forward_offset_m" not in spec
    spec2 = q5_spec.pick_spec(grasp_forward_offset_m=0.02, place_forward_offset_m=0.04)
    assert spec2["grasp_forward_offset_m"] == 0.02 and spec2["place_forward_offset_m"] == 0.04
    close = q5_spec.pick_spec(debug_closeup_camera=True, debug_closeup_resolution=256)
    assert close["debug_closeup_camera"] is True and close["debug_closeup_resolution"] == 256
    # off by default
    base = q5_spec.pick_spec()
    assert "debug_closeup_camera" not in base and "place_forward_offset_m" not in base
    # CLI
    args = q5_spec.build_parser().parse_args(
        ["--place-forward-offset-m", "0.03", "--debug-closeup-camera", "--debug-closeup-resolution", "320"]
    )
    assert args.place_forward_offset_m == 0.03 and args.debug_closeup_camera is True
    assert args.debug_closeup_resolution == 320
