"""Non-dry paths of B1, B2, B3 and partial launches with fake executors."""

from __future__ import annotations

import importlib.util
import json
import shlex
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

REPO = Path(__file__).resolve().parents[3]
BOX = REPO / "scripts/box"
ROBOT = REPO / "data/assets/go2_arx5/go2_arx5_fingers.usd"


def _ladder():
    spec = importlib.util.spec_from_file_location("_ladder_non_dry", BOX / "ladder.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _go(tmp_path, skills=("floor_pick",)):
    doc = {
        "skills": list(skills),
        "bodies": {
            "joint": {
                "card": "go2_arx5_joint_body_v6",
                "checkpoint": "data:s26/box_a/checkpoints/runs/J2/train/model_8977.pt",
                "fallback": {"card": "go2_arx5_joint_body_v5",
                             "checkpoint": "data:s26/box_a/checkpoints/runs/J2/train/model_8977.pt"},
            },
            "separate": {
                "card": "go2_arx5_separate_body_practice_v2",
                "checkpoint": "data:s26/box_a/checkpoints/runs/J2b/train/model_1000.pt",
                "fallback": {"card": "go2_arx5_separate_body_practice",
                             "checkpoint": "data:s26/box_a/checkpoints/runs/J2b/train/model_1000.pt"},
            },
        },
    }
    path = tmp_path / "go.yaml"
    path.write_text(yaml.safe_dump(doc), encoding="utf-8")
    return path


def _arg(argv, flag):
    return argv[argv.index(flag) + 1]


def _parse_inner(inner):
    tokens = shlex.split(inner.split("scripts/host/kit_retry.sh", 1)[1])
    tokens = tokens[tokens.index("--") + 1:]
    pi = tokens.index("-p")
    return tokens[pi + 1], tokens[pi + 2:]


def _write_json(path, doc):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc), encoding="utf-8")


def _episodes(seeds, success=True):
    return [{
        "seed": int(seed), "success": bool(success), "failure_tag": None if success else "slip",
        "reason": "" if success else "slip",
        "diagnostics": {"hold_depth_m": 0.013 if success else 0.0,
                        "hold_depth_possible_m": 0.015,
                        "object_slip_m": 0.0005 if success else 0.01, "retries": 0,
                        "fail_reason": None if success else "slip"},
    } for seed in seeds]


def test_b1_non_dry_fake_executor_orders_stages_and_passes_goals(tmp_path, monkeypatch):
    from scripts.box import box_jobs

    ladder = _ladder()
    work = tmp_path / "work"
    data = tmp_path / "data"
    go = _go(tmp_path)
    env_argv = []
    monkeypatch.setenv("CERBERUS_GO2_ARX5_USD", str(ROBOT))

    def fake_run_inner(label, inner, log_path, **kwargs):
        assert not kwargs.get("dry_run")
        script_rel, argv = _parse_inner(inner)
        env_argv.append((Path(script_rel).name, argv))
        if script_rel.endswith("body_test.py"):
            body = _arg(argv, "--body")
            out_dir = box_jobs.to_host(_arg(argv, "--out-dir"), data)
            names = [s["name"] for s in yaml.safe_load(
                (REPO / "policy/locomotion/eval/configs/body_test.yaml").read_text())["scenarios"]]
            _write_json(out_dir / f"body_test_{body}.json", {
                "status": "MEASURED",
                "bodies": {body: {"scenarios": {
                    name: {"reached_rate": 0.99, "no_fall_rate": 0.99} for name in names}}},
            })
        elif script_rel.endswith("terrain_test.py"):
            body = _arg(argv, "--body")
            out_dir = box_jobs.to_host(_arg(argv, "--out-dir"), data)
            cells = [c["name"] for c in yaml.safe_load(
                (REPO / "policy/locomotion/eval/configs/terrain_test.yaml").read_text())["cells"]]
            _write_json(out_dir / f"terrain_test_{body}.json", {
                "status": "MEASURED",
                "bodies": {body: {"cells": {
                    name: {"success_rate": 0.99, "no_fall_rate": 0.99} for name in cells}}},
            })
        elif script_rel.endswith("weight_delay_test.py"):
            body = _arg(argv, "--body")
            out_dir = box_jobs.to_host(_arg(argv, "--out-dir"), data)
            _write_json(out_dir / f"weight_delay_test_{body}.json", {
                "status": "MEASURED", "script": "weight_delay_test", "body": body,
                "weight_cells": {}, "delay_jumps": {}, "delay_demos": {}, "old_official": {},
            })
        elif script_rel.endswith("speed_test.py"):
            out = box_jobs.to_host(_arg(argv, "--out"), data)
            _write_json(out, {
                "cells": {"forward_0p1": {"mean": 0.07}, "forward_0p2": {"mean": 0.16},
                          "forward_0p3": {"mean": 0.25}},
                "standing_drift": {"mean_m": 0.005}, "reach": {"share": 0.97, "n": 256, "falls": 0},
            })
        return 0, ""

    monkeypatch.setattr(box_jobs, "run_inner", fake_run_inner)
    args = ladder.build_parser().parse_args([
        "phase-b", "b1", "--work-dir", str(work), "--data-dir", str(data),
        "--result", str(work / "results" / "B1.json"), "--go-file", str(go),
    ])
    assert ladder.cmd_phase_b_b1(args) == 0
    doc = json.loads((work / "results" / "B1.json").read_text())
    assert doc["ok"] is True
    assert doc["dry_run"] is False
    assert all(body["rc"]["speed"] == 0 and body["goals_met"] for body in doc["bodies"].values())
    assert not doc.get("stairs_skipped")
    names = [name for name, _argv in env_argv]
    assert names[:2] == ["speed_test.py", "speed_test.py"]
    assert names[2:4] == ["body_test.py", "body_test.py"]
    assert names[4:6] == ["weight_delay_test.py", "weight_delay_test.py"]
    assert names[6:] == ["terrain_test.py", "terrain_test.py"]


@pytest.mark.parametrize("new_body", [True, False])
def test_b2_non_dry_one_launch_per_skill_body_with_rules(tmp_path, monkeypatch, new_body):
    ladder = _ladder()
    work = tmp_path / "work"
    data = tmp_path / "data"
    go = _go(tmp_path, skills=("floor_pick", "drawer"))
    monkeypatch.setenv("CERBERUS_GO2_ARX5_USD", str(ROBOT))
    monkeypatch.setenv("QUEUE_RUN_ID", "run-1")
    (work / "results").mkdir(parents=True)
    (work / "results" / "B1.json").write_text(json.dumps({
        "bodies": {"joint": {"goals_met": new_body}, "separate": {"goals_met": new_body}}}),
        encoding="utf-8")
    payloads = []
    launches = []

    def fake_run(cmd, **kwargs):
        assert Path(cmd[1]).name == "run_skill_demos.py"
        payload = json.loads(Path(_arg(cmd, "--settings-file")).read_text())
        payloads.append(payload)
        out_dir = Path(_arg(cmd, "--out"))
        launches.append((out_dir, _arg(cmd, "--body")))
        for item in payload["settings"]:
            seeds = item.get("seeds") or []
            summary = {
                "status": "OK", "seeds": seeds,
                "episodes": _episodes(seeds, success=True), "videos": [],
            }
            out_file = out_dir / Path(item["out"]).name
            out_file.parent.mkdir(parents=True, exist_ok=True)
            _write_json(out_file.with_suffix(".summary.json"), summary)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(ladder.subprocess, "run", fake_run)
    args = ladder.build_parser().parse_args([
        "phase-b", "b2", "--work-dir", str(work), "--data-dir", str(data),
        "--result", str(work / "results" / "B2.json"), "--go-file", str(go),
    ])
    assert ladder.cmd_phase_b_b2(args) == 0
    doc = json.loads((work / "results" / "B2.json").read_text())
    assert doc["ok"] is True and doc["dry_run"] is False
    assert (doc["job"], doc["run_id"], doc["status"]) == ("B2", "run-1", "OK")  # what the queue runner checks
    assert len(launches) == 4  # 2 skills x 2 bodies
    assert len(set(out for out, _body in launches)) == 4
    assert len(payloads) == 4
    for payload in payloads:
        assert len(payload["settings"]) == 6  # step 2 + 5 scored batches
        assert payload["step_rules"][0]["step"] == "2" and payload["step_rules"][0]["gate"] is new_body
        assert payload["step_rules"][0]["report_only"] is not new_body
        assert payload["step_rules"][1]["step"] == "scored"
    for body in doc["bodies"].values():
        for skill in ("floor_pick", "drawer"):
            entry = body["skills"][skill]
            assert entry["step2"]["report"] == "passed 5 of 5"
            assert entry["scored"]["report"] == "passed 50 of 50"
            assert entry["step2"]["tries"] == 5 and entry["scored"]["tries"] == 50


def test_b3_non_dry_fake_executor_demos_videos_lerobot_camera(tmp_path, monkeypatch):
    from scripts.box import box_jobs

    ladder = _ladder()
    work = tmp_path / "work"
    data = tmp_path / "data"
    go = _go(tmp_path, skills=("floor_pick",))
    monkeypatch.setenv("CERBERUS_GO2_ARX5_USD", str(ROBOT))
    (work / "results").mkdir(parents=True)
    (work / "results" / "B1.json").write_text(json.dumps({
        "bodies": {"joint": {"goals_met": True}, "separate": {"goals_met": True}}}),
        encoding="utf-8")

    def fake_run(cmd, **kwargs):
        if "-m" in cmd and "policy.manipulation.demo_collection.skill_videos" in cmd:
            out_dir = Path(_arg(cmd, "--out-dir"))
            (out_dir / "videos").mkdir(parents=True, exist_ok=True)
            (out_dir / "videos" / "clip.mp4").write_bytes(b"mp4")
            return subprocess.CompletedProcess(cmd, 0, "", "")
        assert Path(cmd[1]).name == "run_skill_demos.py"
        payload = json.loads(Path(_arg(cmd, "--settings-file")).read_text())
        out_dir = Path(_arg(cmd, "--out"))
        for item in payload["settings"]:
            seeds = item.get("seeds") or []
            _write_json(out_dir / Path(item["out"]).name.replace(".hdf5", ".summary.json"), {
                "status": "OK", "seeds": seeds, "episodes": _episodes(seeds, True), "videos": [],
            })
            (out_dir / Path(item["out"]).name).write_bytes(b"hdf5")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(ladder.subprocess, "run", fake_run)

    def fake_run_inner(label, inner, log_path, **kwargs):
        script_rel, argv = _parse_inner(inner)
        if script_rel.endswith("ladder.py") and argv and argv[0] == "lerobot-check":
            out = box_jobs.to_host(_arg(argv, "--out"), data)
            _write_json(out, {"ok": True, "length": 5})
            return 0, ""
        raise AssertionError((script_rel, argv))

    monkeypatch.setattr(box_jobs, "run_inner", fake_run_inner)
    monkeypatch.setattr(box_jobs, "_run_camera_check_s26", lambda *a, **k: {"rc": 0, "ran": True})
    args = ladder.build_parser().parse_args([
        "phase-b", "b3", "--work-dir", str(work), "--data-dir", str(data),
        "--result", str(work / "results" / "B3.json"), "--go-file", str(go),
    ])
    assert ladder.cmd_phase_b_b3(args) == 0
    doc = json.loads((work / "results" / "B3.json").read_text())
    assert doc["ok"] is True and doc["dry_run"] is False
    for kind in ("joint", "separate"):
        demos = doc["bodies"][kind]["demos"]
        assert demos["successes"] == 5
        assert demos["lerobot_load"]["ok"] is True
        assert any(Path(p).is_file() for p in demos["hdf5"])
    assert len(doc["videos"]) == 2
    for entry in doc["videos"]:
        assert entry["rc"] == 0 and entry["videos"] and Path(entry["videos"][0]).is_file()
    assert doc["camera_check"]["rc"] == 0


def test_partial_launch_failure_reports_finished_tries_plus_error(tmp_path, monkeypatch):
    ladder = _ladder()
    work = tmp_path / "work"
    go = _go(tmp_path)
    monkeypatch.setenv("CERBERUS_GO2_ARX5_USD", str(ROBOT))

    def fake_run(cmd, **kwargs):
        payload = json.loads(Path(_arg(cmd, "--settings-file")).read_text())
        out_dir = Path(_arg(cmd, "--out"))
        first = payload["settings"][0]
        seeds = first.get("seeds") or []
        _write_json(out_dir / Path(first["out"]).name.replace(".hdf5", ".summary.json"), {
            "status": "RUNNING", "seeds": seeds, "episodes": _episodes(seeds[:5], True), "videos": [],
        })
        return subprocess.CompletedProcess(cmd, 75, "", "Segmentation fault (forced)")

    monkeypatch.setattr(ladder.subprocess, "run", fake_run)
    out = tmp_path / "out"
    state = tmp_path / "state.json"
    args = ladder.build_parser().parse_args([
        "run", "--step", "1", "--skills", "floor_pick",
        "--bodies", "go2_arx5_joint_body_v5=data:s26/box_a/checkpoints/runs/J2/train/model_8977.pt,"
                    "go2_arx5_separate_body_practice=data:s26/box_a/checkpoints/runs/J2b/train/model_1000.pt",
        "--out", str(out), "--state-file", str(state), "--work-dir", str(work),
        "--data-dir", str(tmp_path / "data"),
    ])
    assert ladder.cmd_run(args) == 1
    report = json.loads((out / "report.json").read_text())
    for entry in report["skills"].values():
        assert entry["tries"] == 5 and entry["successes"] == 5
        assert "failed rc=75" in entry["error"]
    assert json.loads(state.read_text())["passed"] == {}


def test_b2_partial_launch_failure_keeps_finished_step2_and_first_batch(tmp_path, monkeypatch):
    ladder = _ladder()
    work = tmp_path / "work"
    data = tmp_path / "data"
    go = _go(tmp_path)
    monkeypatch.setenv("CERBERUS_GO2_ARX5_USD", str(ROBOT))
    (work / "results").mkdir(parents=True)
    (work / "results" / "B1.json").write_text(json.dumps({
        "bodies": {"joint": {"goals_met": True}, "separate": {"goals_met": True}}}),
        encoding="utf-8")

    def fake_run(cmd, **kwargs):
        payload = json.loads(Path(_arg(cmd, "--settings-file")).read_text())
        out_dir = Path(_arg(cmd, "--out"))
        for item in payload["settings"][:2]:
            seeds = item.get("seeds") or []
            _write_json(out_dir / Path(item["out"]).name.replace(".hdf5", ".summary.json"), {
                "status": "OK", "seeds": seeds, "episodes": _episodes(seeds, True), "videos": [],
            })
        return subprocess.CompletedProcess(cmd, 75, "", "launch crashed")

    monkeypatch.setattr(ladder.subprocess, "run", fake_run)
    args = ladder.build_parser().parse_args([
        "phase-b", "b2", "--work-dir", str(work), "--data-dir", str(data),
        "--result", str(work / "results" / "B2.json"), "--go-file", str(go),
    ])
    assert ladder.cmd_phase_b_b2(args) == 0
    doc = json.loads((work / "results" / "B2.json").read_text())
    for body in doc["bodies"].values():
        entry = body["skills"]["floor_pick"]
        assert entry["step2"]["report"] == "passed 5 of 5"
        assert entry["scored"]["tries"] == 10
        assert "launch crashed" in entry["step2"]["error"]
        assert "launch crashed" in entry["scored"]["error"]


def test_running_partial_summary_reports_finished_tries_and_never_passes(tmp_path, monkeypatch):
    ladder = _ladder()
    work = tmp_path / "work"
    monkeypatch.setenv("CERBERUS_GO2_ARX5_USD", str(ROBOT))

    def fake_run(cmd, **kwargs):
        payload = json.loads(Path(_arg(cmd, "--settings-file")).read_text())
        out_dir = Path(_arg(cmd, "--out"))
        first = payload["settings"][0]
        finished = (first.get("seeds") or [])[:2]
        _write_json(out_dir / Path(first["out"]).name.replace(".hdf5", ".summary.json"), {
            "status": "RUNNING", "seeds": first.get("seeds") or [],
            "episodes": _episodes(finished, True), "videos": [],
        })
        return subprocess.CompletedProcess(cmd, 75, "", "killed mid-run")

    monkeypatch.setattr(ladder.subprocess, "run", fake_run)
    out = tmp_path / "out"
    state = tmp_path / "state.json"
    args = ladder.build_parser().parse_args([
        "run", "--step", "1", "--skills", "floor_pick",
        "--bodies", "go2_arx5_joint_body_v5=data:s26/box_a/checkpoints/runs/J2/train/model_8977.pt,"
                    "go2_arx5_separate_body_practice=data:s26/box_a/checkpoints/runs/J2b/train/model_1000.pt",
        "--out", str(out), "--state-file", str(state), "--work-dir", str(work),
        "--data-dir", str(tmp_path / "data"),
    ])
    assert ladder.cmd_run(args) == 1
    report = json.loads((out / "report.json").read_text())
    assert report["passed"] is False
    for entry in report["skills"].values():
        assert entry["tries"] == 2 and entry["successes"] == 2
        assert entry["status"] == "running"
        assert entry["partial"] is True and entry["all_tries_present"] is False
        assert entry["passed"] is False
        assert "killed mid-run" in entry["error"]
    assert json.loads(state.read_text())["passed"] == {}


def test_all_tries_present_with_launch_error_is_never_passed_or_recorded(tmp_path, monkeypatch):
    ladder = _ladder()
    work = tmp_path / "work"
    monkeypatch.setenv("CERBERUS_GO2_ARX5_USD", str(ROBOT))
    state = tmp_path / "state.json"
    _write_json(state, {"schema": 1, "passed": {
        "go2_arx5_joint_body_v5|drawer": ["1"],
        "go2_arx5_separate_body_practice|drawer": ["1"],
    }})

    def fake_run(cmd, **kwargs):
        payload = json.loads(Path(_arg(cmd, "--settings-file")).read_text())
        out_dir = Path(_arg(cmd, "--out"))
        for item in payload["settings"]:
            seeds = item.get("seeds") or []
            _write_json(out_dir / Path(item["out"]).name.replace(".hdf5", ".summary.json"), {
                "status": "OK", "seeds": seeds, "episodes": _episodes(seeds, True), "videos": [],
            })
        return subprocess.CompletedProcess(cmd, 75, "", "crash after finish")

    monkeypatch.setattr(ladder.subprocess, "run", fake_run)
    out = tmp_path / "out"
    args = ladder.build_parser().parse_args([
        "run", "--step", "2", "--skills", "drawer",
        "--bodies", "go2_arx5_joint_body_v5=data:s26/box_a/checkpoints/runs/J2/train/model_8977.pt,"
                    "go2_arx5_separate_body_practice=data:s26/box_a/checkpoints/runs/J2b/train/model_1000.pt",
        "--out", str(out), "--state-file", str(state), "--work-dir", str(work),
        "--data-dir", str(tmp_path / "data"),
    ])
    assert ladder.cmd_run(args) == 1
    report = json.loads((out / "report.json").read_text())
    assert report["passed"] is False
    for entry in report["skills"].values():
        assert entry["status"] == "passed"
        assert entry["all_tries_present"] is True
        assert entry["passed"] is False
        assert "crash after finish" in entry["error"]
    doc = json.loads(state.read_text())
    assert all(v == ["1"] for v in doc["passed"].values())
