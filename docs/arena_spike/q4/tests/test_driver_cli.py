"""The driver's real-mode command, dry-run upload paths, pipeline conversion and video plan (no launch)."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

Q4 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Q4))
sys.path.insert(0, str(Q4.parent / "q3"))

import q4_ladder_driver as D
import q4_specs as S


def ladder(tmp_path, start_offset_h: float = 0.0, mode: str = "fake", r2: str = "r2:b/p",
           resume: bool = False, epoch: float | None = None) -> D.Ladder:
    args = argparse.Namespace(
        mode=mode, fake_scenario="default", out=str(tmp_path / "out"), r2_target=r2,
        only="", resume=resume, cap_h=2.5, cap_usd=2.7,
        session_start_epoch=(time.time() + start_offset_h * 3600) if epoch is None else epoch,
        stills=True,
    )
    return D.Ladder(args)


def summary(name: str, spec: dict, held: int = 2, not_run: bool = False) -> dict:
    return {"variant": name, "spec": spec, "held": held, "not_run": not_run,
            "trials_detail": [{"trial": 0}] if not not_run else []}


def test_real_runner_command_is_the_contract_3_3_cli(tmp_path):
    ladder_ = ladder(tmp_path, mode="real")
    spec = S.get("K1")
    cmd = ladder_.runner_cmd("K1", spec, tmp_path / "K1", 3)
    assert cmd[0] == "/isaac-sim/python.sh"
    assert cmd[1].endswith("docs/arena_spike/q4/q4_run.py")
    assert cmd[2:4] == ["--variant", "K1"]
    assert cmd[4] == "--spec-json"
    wire = json.loads(cmd[5])
    assert wire["procedure"] == "pick_pipeline" and wire["hold"] == "closed_loop"
    assert cmd[6:8] == ["--attempts", "3"]
    assert cmd[8] == "--out-dir"


def test_fake_runner_command_writes_the_same_artefacts_in_the_same_dir(tmp_path):
    ladder_ = ladder(tmp_path)
    cmd = ladder_.runner_cmd("G0", S.get("G0"), tmp_path / "G0", 3)
    assert cmd[1].endswith("q4_fake_run.py")
    assert "--scenario" in cmd and cmd[cmd.index("--out-dir") + 1] == str(tmp_path / "G0")


def test_dry_run_upload_paths_follow_the_variant_layout(tmp_path):
    ladder_ = ladder(tmp_path)
    ladder_.dry = True
    ladder_.run_variant("G0", S.get("G0"), 3)
    plan = "\n".join(ladder_.dry_lines)
    assert "LAUNCH G0" in plan
    assert f"UPLOAD {tmp_path / 'out' / 'G0' / 'summary.json'} -> r2:b/p/G0/summary.json" in plan
    assert "G0/readback.json" in plan and "G0/trace.jsonl" in plan


def test_as_pipeline_strips_rung1_keys_and_defaults_the_hold():
    spec = D.as_pipeline(S.get("G3"))
    assert spec["procedure"] == "pick_pipeline"
    assert "rigid_gain_scale" not in spec and "cube_start" not in spec
    assert spec["hold"] == "as_run" and spec["pad_friction"] == 2.0


def test_video_plan_picks_k0_and_the_best_variant_and_honours_the_budget(tmp_path):
    ladder_ = ladder(tmp_path)
    ladder_.series = {"K0": summary("K0", S.get("K0"), held=0),
                      "K1": summary("K1", S.get("K1"), held=3),
                      "K2": summary("K2", S.get("K2"), held=2)}
    ladder_.state["commit_src"] = "K1"
    plan = ladder_.video_plan()
    assert plan["run"] is True
    assert [e["name"] for e in plan["entries"]] == ["K0", "K1"]
    assert plan["entries"][0]["attempts"] == 1
    assert "640x360" in plan["views"]

    tight = ladder(tmp_path, start_offset_h=-2.45)  # 0.05 h left: below the 0.15 h video gate
    tight.series = ladder_.series
    tight.state["commit_src"] = "K1"
    assert tight.video_plan()["run"] is False


def test_video_plan_skips_variants_that_did_not_run(tmp_path):
    ladder_ = ladder(tmp_path)
    ladder_.series = {"K0": summary("K0", S.get("K0"), not_run=True),
                      "G0": {"variant": "G0", "spec": S.get("G0"), "held": 0, "not_run": False,
                             "trials_detail": [{"trial": 0}]}}
    ladder_.state["commit_src"] = "G0"
    plan = ladder_.video_plan()
    assert [e["name"] for e in plan["entries"]] == ["G0"]


def test_upload_without_a_target_is_not_reported_as_done(tmp_path, monkeypatch):
    # M1: upload_file returns mode "none" when no target is configured; that is not an upload.
    monkeypatch.delenv("Q3_R2_TARGET", raising=False)
    ladder_ = ladder(tmp_path, r2="")
    path = tmp_path / "x.json"
    path.write_text("{}")
    assert ladder_.upload(path, "x.json") is False


def test_resume_keeps_the_saved_session_start_unless_an_epoch_is_given(tmp_path):
    # H2
    out = tmp_path / "out"
    out.mkdir()
    (out / "ladder_state.json").write_text(json.dumps({
        "phase": "stopped", "session_start": 1796684573, "series": {}, "decisions": [],
        "stopped": True, "reason": "test"}))
    saved = ladder(tmp_path, resume=True, epoch=0.0)
    assert saved.budget.start == 1796684573
    explicit = ladder(tmp_path, resume=True, epoch=111.0)
    assert explicit.budget.start == 111.0


def test_launch_timeouts_exceed_the_estimates(tmp_path):
    # C1: 1800 s for a 3-trial variant, 3600 s for the 10-attempt acceptance
    ladder_ = ladder(tmp_path)
    assert ladder_.launch_timeout("G0") >= 1800.0
    assert ladder_.launch_timeout("ACCEPT10") == 3600.0
    assert D.EST_H["accept10"] * 3600.0 < ladder_.launch_timeout("ACCEPT10")


def test_resume_without_an_epoch_keeps_the_saved_clock(tmp_path):
    # H2 as the box sees it: --resume with no --session-start-epoch must not reset the budget to 0.
    import subprocess

    repo = Path(__file__).resolve().parents[4]
    driver = repo / "docs/arena_spike/q4/q4_ladder_driver.py"
    r2 = tmp_path / "r2"
    r2.mkdir()
    conf = tmp_path / "conf"
    conf.write_text(f"[r2]\ntype = alias\nremote = {r2}\n")
    out = tmp_path / "out"
    env = dict(os.environ, RCLONE_CONFIG=str(conf))
    base = [sys.executable, str(driver), "--mode", "fake", "--fake-scenario", "k0_unstable",
            "--out", str(out), "--r2-target", "r2:b/q4"]
    first = subprocess.run([*base, "--only", "G0", "--session-start-epoch", str(time.time() - 1.7 * 3600)],
                           capture_output=True, text=True, timeout=120, check=False, env=env)
    assert first.returncode == 0, first.stderr[-2000:]
    second = subprocess.run([*base, "--resume"], capture_output=True, text=True, timeout=120, check=False, env=env)
    assert second.returncode == 0, second.stderr[-2000:]
    verdict = json.loads((out / "ladder_verdict.json").read_text())
    assert verdict["budget"]["elapsed_h"] > 1.5  # the saved create epoch was kept, not reset to "now"


def test_scenario_file_reaches_the_fake_child(tmp_path):
    # N10: a scenario added through --scenario-file must not be silently vacuous.
    import subprocess

    repo = Path(__file__).resolve().parents[4]
    driver = repo / "docs/arena_spike/q4/q4_ladder_driver.py"
    r2 = tmp_path / "r2"
    r2.mkdir()
    conf = tmp_path / "conf"
    conf.write_text(f"[r2]\ntype = alias\nremote = {r2}\n")
    scenario = tmp_path / "scene.json"
    scenario.write_text(json.dumps({"default": {"G0": {"rise": 5.0, "held": 0}}}))
    out = tmp_path / "out"
    proc = subprocess.run(
        [sys.executable, str(driver), "--mode", "fake", "--fake-scenario", "default",
         "--scenario-file", str(scenario), "--only", "G0", "--out", str(out),
         "--r2-target", "r2:b/q4", "--session-start-epoch", str(time.time())],
        capture_output=True, text=True, timeout=120, check=False, env=dict(os.environ, RCLONE_CONFIG=str(conf)))
    assert proc.returncode == 0, proc.stderr[-2000:]
    g0 = json.loads((out / "G0" / "summary.json").read_text())
    assert g0["mean_rise_mm"] == 5.0


def test_resume_with_an_explicit_epoch_records_it_in_the_state(tmp_path):
    # N17: a later resume without the flag must keep the explicit epoch, not revert to the old one.
    out = tmp_path / "out"
    out.mkdir()
    (out / "ladder_state.json").write_text(json.dumps({
        "phase": "stopped", "session_start": 1000.0, "series": {}, "decisions": [],
        "stopped": True, "reason": "test"}))
    ladder_ = ladder(tmp_path, resume=True, epoch=2222.0)
    assert ladder_.budget.start == 2222.0
    ladder_.save_state()
    assert json.loads((out / "ladder_state.json").read_text())["session_start"] == 2222.0
