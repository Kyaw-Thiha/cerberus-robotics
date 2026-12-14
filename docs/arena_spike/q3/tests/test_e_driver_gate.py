"""End-to-end CPU gate for the E-series driver: real writers, real read-back, real rclone uploads.

Each case runs `q3_arena_driver.py --mode fake --stage e` as a subprocess against an in-process rclone alias remote
named `r2` (a temp directory), exactly the remote name the box has. The assertions are on the verdict the driver
wrote and on the files that actually landed in the "bucket".
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
DRIVER = REPO / "docs/arena_spike/q3/q3_arena_driver.py"


def run_gate(tmp_path: Path, scenario: str, *, start_offset_s: float = 0.0):
    r2_root = tmp_path / "r2"
    r2_root.mkdir()
    conf = tmp_path / "rclone.conf"
    conf.write_text(f"[r2]\ntype = alias\nremote = {r2_root}\n")
    out = tmp_path / "out"
    env = dict(os.environ, RCLONE_CONFIG=str(conf))
    cmd = [sys.executable, str(DRIVER), "--mode", "fake", "--stage", "e", "--out", str(out),
           "--r2-target", "r2:gate-bucket/q3e", "--session-start", str(__import__("time").time() + start_offset_s),
           "--attempts", "3", "--fake-scenario", scenario]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180, env=env, check=False)
    assert proc.returncode == 0, proc.stderr[-3000:]
    verdict = json.loads((out / "verdict_E.json").read_text())
    return out, verdict, r2_root / "gate-bucket" / "q3e"


def test_default_scenario_runs_the_whole_tree_and_uploads(tmp_path):
    out, verdict, bucket = run_gate(tmp_path, "default")
    assert [e["rule"] for e in verdict["rule_events"]][:2] == ["R4", "R5"]
    assert verdict["extras_run"] == ["PZ_m12", "PZ_m19", "BEST10"]
    assert verdict["verdict_tag"] == "WEDGE_CONFIRMED"
    # every fixed variant has its own JSON and it reached the bucket before the next started
    for name in ("E4", "E5", "E0", "E1", "E2", "E3", "BEST10"):
        assert (out / name / "summary.json").is_file()
        for f in ("summary.json", "readback.json", "trace.jsonl", "physics_dump.json", "contact_normals.jsonl"):
            assert (bucket / "E" / name / f).is_file(), (name, f)
    assert (bucket / "verdict_E.json").is_file()
    assert verdict["video_plan"]["run"] is True
    # the read-back gate really ran and every fixed variant passed it
    for name in ("E4", "E5", "E0", "E1", "E2", "E3"):
        rb = json.loads((out / name / "readback.json").read_text())
        assert rb["ok"], (name, rb.get("error"))


def test_r4_stop_does_not_run_the_rest(tmp_path):
    out, verdict, _ = run_gate(tmp_path, "r4_stop")
    assert verdict["verdict_tag"] == "STOPPED"
    assert verdict["missing"] == ["E5", "E0", "E1", "E2", "E3"]
    assert not (out / "E5").exists()


def test_r1_chain_runs_the_x10_cube_repeats(tmp_path):
    out, verdict, _ = run_gate(tmp_path, "r1_chain")
    assert verdict["verdict_tag"] == "ARM_CONTROLLER"
    assert verdict["extras_run"] == ["A3n", "A10n", "CUBE_A10_0", "CUBE_A10_m12"]
    # the extra variants carry the arm scale and offset the rule asked for
    a10 = json.loads((out / "CUBE_A10_m12" / "summary.json").read_text())
    assert a10["spec"]["arm_drive_scale"] == 10.0
    assert a10["spec"]["grasp_z_offset"] == -0.012


def test_e5_readback_failure_falls_back_to_the_procedural_box(tmp_path):
    out, verdict, _ = run_gate(tmp_path, "e5_readback_fail")
    assert verdict["variants"]["E5"]["substitute"].startswith("E5B")
    rb = json.loads((out / "E5" / "readback.json").read_text())
    assert rb["ok"] is False and "cube_edge_m" in rb["error"]
    assert (out / "E5B" / "summary.json").is_file()


def test_budget_exhausted_stops_before_the_first_variant(tmp_path):
    out, verdict, _ = run_gate(tmp_path, "default", start_offset_s=-3600)
    assert verdict["stopped"] is True
    assert verdict["missing"] == ["E4", "E5", "E0", "E1", "E2", "E3"]
    assert verdict["video_plan"]["run"] is False
    assert not (out / "E4").exists()
