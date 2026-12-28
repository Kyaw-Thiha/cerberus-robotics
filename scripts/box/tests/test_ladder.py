"""Ladder dry-run, gating, fixes, robot env assertion and report format tests."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
LADDER = REPO / "scripts/box/ladder.py"
ROBOT = "data/assets/go2_arx5/go2_arx5_fingers.usd"
BODIES = ("go2_arx5_joint_body_v5=data:s26/checkpoints/J2/train/model_8977.pt,"
          "go2_arx5_separate_body_practice=data:s26/checkpoints/J2b/train/model_1000.pt")


def _run(tmp_path, args, *, env_extra=None, robot=ROBOT):
    env = os.environ.copy()
    env.pop("CERBERUS_PHASE_B_RUN", None)
    if robot is None:
        env.pop("CERBERUS_GO2_ARX5_USD", None)
    else:
        env["CERBERUS_GO2_ARX5_USD"] = robot
    env.update(env_extra or {})
    return subprocess.run([sys.executable, str(LADDER), *args], cwd=REPO, env=env,
                          capture_output=True, text=True, check=False)


def _state(tmp_path, passed=None):
    path = tmp_path / "state.json"
    path.write_text(json.dumps({"schema": 1, "passed": passed or {}}), encoding="utf-8")
    return path


def test_dry_run_step1_pass_reports_required_fields(tmp_path):
    out = tmp_path / "out"
    proc = _run(tmp_path, [
        "run", "--step", "1", "--skills", "floor_pick", "--bodies", BODIES,
        "--out", str(out), "--state-file", str(_state(tmp_path)),
        "--dry-run", "--simulate", "pass",
    ])
    assert proc.returncode == 0, proc.stderr
    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert not proc.stdout.lstrip().startswith("{")
    assert "floor_pick|go2_arx5_joint_body_v5" in proc.stdout
    assert "fails=none" in proc.stdout and "median_depth_m=" in proc.stdout
    assert "median_slip_m=" in proc.stdout and "clips good=" in proc.stdout
    assert report["settings"]["weight_estimator"] == "on"
    assert report["settings"]["command_guard"] == "on"
    assert report["settings"]["same_for_both_bodies"] is True
    assert report["settings"]["robot_usd_env"] == "CERBERUS_GO2_ARX5_USD"
    assert report["settings"]["robot_usd"].endswith(ROBOT)
    for key in ("floor_pick|go2_arx5_joint_body_v5", "floor_pick|go2_arx5_separate_body_practice"):
        entry = report["skills"][key]
        assert entry["report"] == "passed 20 of 20"
        assert entry["tries"] == 20 and entry["successes"] == 20
        assert entry["fail_reasons"] == {}
        assert entry["hold_depth"]["n"] == 20 and entry["hold_depth"]["median_m"] > 0.0
        assert len(entry["position_map"]["rows"]) == 5
        assert entry["clips"]["good"] and entry["clips"]["bad"]
        assert "success_rate" not in entry and "%" not in json.dumps(entry)
        pairs = entry["friction_pairs"]
        assert [p["object_friction"] for p in pairs] == [0.3, 1.0]
        assert all(p["finger_friction"] == 0.5 and p["combine_mode"] == "average" for p in pairs)
        assert [p["resulting_pair_friction"] for p in pairs] == pytest.approx([0.4, 0.75])


def test_dry_run_step1_fail_stops_at_first_failure(tmp_path):
    proc = _run(tmp_path, [
        "run", "--step", "1", "--skills", "floor_pick", "--bodies", BODIES,
        "--out", str(tmp_path / "out"), "--state-file", str(_state(tmp_path)),
        "--dry-run", "--simulate", "fail",
    ])
    assert proc.returncode == 1
    report = json.loads((tmp_path / "out" / "report.json").read_text(encoding="utf-8"))
    assert "stopped at 5 of 20" in proc.stdout and "fails=slip:" in proc.stdout
    for entry in report["skills"].values():
        assert entry["status"] == "stopped"
        assert entry["report"].startswith("stopped at 5 of 20")
        assert entry["tries"] == 5 and entry["successes"] == 0
        assert entry["skipped_settings"]
        assert entry["fail_reasons"]


def test_step2_requires_step1_state_and_fail_stops_at_two_of_five(tmp_path):
    refused = _run(tmp_path, [
        "run", "--step", "2", "--skills", "floor_pick", "--bodies", BODIES,
        "--out", str(tmp_path / "out0"), "--state-file", str(_state(tmp_path)),
        "--dry-run", "--simulate", "pass",
    ])
    report0 = json.loads((tmp_path / "out0" / "report.json").read_text(encoding="utf-8"))
    assert all("refused" in v and "step 1" in v["refused"] for v in report0["skills"].values())
    assert "refused" in refused.stdout and "step 1" in refused.stdout

    state = _state(tmp_path, {
        "go2_arx5_joint_body_v5|floor_pick": ["1"],
        "go2_arx5_separate_body_practice|floor_pick": ["1"],
    })
    fail = _run(tmp_path, [
        "run", "--step", "2", "--skills", "floor_pick", "--bodies", BODIES,
        "--out", str(tmp_path / "out1"), "--state-file", str(state),
        "--dry-run", "--simulate", "fail",
    ])
    assert fail.returncode == 1
    report = json.loads((tmp_path / "out1" / "report.json").read_text(encoding="utf-8"))
    assert "fails=slip:2" in fail.stdout
    for entry in report["skills"].values():
        assert entry["status"] == "failed"
        assert entry["report"].startswith("failed 3 of 5")
        assert entry["tries"] == 5 and entry["successes"] == 3
        assert entry["fail_reasons"] == {"slip": 2}
        assert "%" not in entry["report"]


def test_step2_pass_updates_state_only_when_not_dry_run(tmp_path):
    state = _state(tmp_path, {
        "go2_arx5_joint_body_v5|drawer": ["1"],
        "go2_arx5_separate_body_practice|drawer": ["1"],
    })
    proc = _run(tmp_path, [
        "run", "--step", "2", "--skills", "drawer", "--bodies", BODIES,
        "--out", str(tmp_path / "out"), "--state-file", str(state),
        "--dry-run", "--simulate", "pass",
    ])
    assert proc.returncode == 0, proc.stderr
    doc = json.loads(state.read_text())
    assert "2" not in doc["passed"]["go2_arx5_joint_body_v5|drawer"]


def test_scored_is_refused_without_phase_b_and_stops_early_via_phase_b(tmp_path):
    refused = _run(tmp_path, [
        "run", "--step", "scored", "--skills", "floor_pick", "--bodies", BODIES,
        "--out", str(tmp_path / "out0"), "--state-file", str(_state(tmp_path)), "--dry-run",
    ])
    assert refused.returncode == 2
    assert "phase B" in json.loads(refused.stdout)["refused"][0]["reason"]

    early = _run(tmp_path, [
        "run", "--step", "scored", "--skills", "floor_pick", "--bodies", BODIES,
        "--out", str(tmp_path / "out1"), "--state-file", str(_state(tmp_path)),
        "--dry-run", "--simulate", "early-stop",
    ], env_extra={"CERBERUS_PHASE_B_RUN": "1"})
    assert early.returncode == 1
    report = json.loads(early.stdout)
    for entry in report["skills"].values():
        assert entry["status"] == "stopped"
        assert entry["report"].startswith("stopped at 20 of 50")
        assert entry["tries"] == 20 and entry["successes"] == 14
        assert entry["fail_reasons"] == {"slip": 6}
        assert "rate" not in entry["report"].lower() and "%" not in entry["report"]


def test_robot_env_is_asserted_and_differing_bodies_abort(tmp_path):
    args = [
        "run", "--step", "1", "--skills", "floor_pick", "--bodies", BODIES,
        "--out", str(tmp_path / "out"), "--state-file", str(_state(tmp_path)), "--dry-run",
    ]
    missing = _run(tmp_path, args, robot=None)
    assert missing.returncode != 0 and "CERBERUS_GO2_ARX5_USD" in missing.stderr
    diff = _run(tmp_path, args, robot="data/assets/go2_arx5/go2_arx5.usd")
    assert diff.returncode != 0 and "differs" in diff.stderr
    same = _run(tmp_path, [
        "run", "--step", "1", "--skills", "floor_pick", "--bodies",
        "go2_arx5_joint_body_v5=a,go2_arx5_joint_body_v5=b",
        "--out", str(tmp_path / "out2"), "--state-file", str(_state(tmp_path)), "--dry-run",
    ])
    assert same.returncode != 0 and "two different body cards" in same.stderr


def test_fix_counter_allows_three_and_refuses_fourth(tmp_path):
    fixes = tmp_path / "fixes.json"
    for i in range(3):
        proc = _run(tmp_path, ["fix", "--skill", "floor_pick", "--note", f"fix {i}",
                               "--fix-file", str(fixes)])
        assert proc.returncode == 0, proc.stderr
        assert json.loads(proc.stdout)["count"] == i + 1
    fourth = _run(tmp_path, ["fix", "--skill", "floor_pick", "--note", "fix 3",
                             "--fix-file", str(fixes)])
    assert fourth.returncode == 1
    assert "refused" in json.loads(fourth.stdout)["error"]
    assert len(json.loads(fixes.read_text())["fixes"]["floor_pick"]) == 3


def test_no_force_option_exists(tmp_path):
    proc = _run(tmp_path, ["run", "--help"])
    assert "--force" not in proc.stdout


def test_parallel_default_and_one_launch_per_skill_body(tmp_path, monkeypatch):
    import importlib.util

    spec = importlib.util.spec_from_file_location("_ladder_mod", REPO / "scripts/box/ladder.py")
    ladder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ladder)
    cfg = ladder.load_config()
    args = ladder.build_parser().parse_args(["run", "--step", "1", "--skills", "floor_pick",
                                             "--bodies", BODIES, "--out", str(tmp_path / "o"),
                                             "--dry-run"])
    assert args.parallel == 2
    args.parallel = 2
    calls = []

    def fake_launch(a, config, settings, rules, out_dir, body, **kwargs):
        calls.append({"body": body["card"], "out": str(out_dir), "settings": len(settings),
                      "rules": rules})
        return {"records": [], "skipped": {}, "videos": []}

    monkeypatch.setattr(ladder, "_run_launch", fake_launch)
    bodies = ladder.parse_bodies(BODIES)
    out = tmp_path / "out"
    ladder.run_step_internal(args, cfg, "scored", ["floor_pick"], bodies, out,
                             phase_b=True, gate_required=False,
                             state_path=tmp_path / "state.json", persist_state=False)
    assert len(calls) == 2
    assert all(c["settings"] == 5 for c in calls)
    scored_rules = next(r for r in calls[0]["rules"] if r["step"] == "scored")
    assert scored_rules["total"] == 50
    assert calls[0]["out"].endswith("step_scored/floor_pick/go2_arx5_joint_body_v5")
    assert calls[1]["out"].endswith("step_scored/floor_pick/go2_arx5_separate_body_practice")


def test_run_parallel_limit_and_failure_isolation():
    import importlib.util
    import threading
    import time

    spec = importlib.util.spec_from_file_location("_ladder_par", REPO / "scripts/box/ladder.py")
    ladder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ladder)
    active = []
    peak = []
    lock = threading.Lock()

    def work(i):
        with lock:
            active.append(i)
            peak.append(len(active))
        time.sleep(0.05)
        with lock:
            active.remove(i)
        if i == 1:
            raise RuntimeError("boom")
        return i

    out = ladder._run_parallel([(f"t{i}", (lambda i=i: work(i))) for i in range(4)], 2, 0.0)
    assert max(peak) <= 2
    assert out["t1"][0] is False and "boom" in out["t1"][1]
    assert out["t0"][1] == 0 and out["t3"][1] == 3


def _ladder_module():
    import importlib.util

    spec = importlib.util.spec_from_file_location("_ladder_rework", REPO / "scripts/box/ladder.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_training_env_removes_robot_override_even_if_shell_exported(tmp_path, monkeypatch):
    ladder = _ladder_module()
    base = {"CERBERUS_GO2_ARX5_USD": "/tmp/new_fingers.usd", "OTHER": "1"}
    cleaned = ladder.training_env(base)
    assert "CERBERUS_GO2_ARX5_USD" not in cleaned and cleaned["OTHER"] == "1"
    captured = {}

    def fake_popen(cmd, **kwargs):
        captured["env"] = kwargs.get("env") or {}
        captured["cmd"] = cmd

        class Proc:
            pid = 1234

        return Proc()

    monkeypatch.setenv("CERBERUS_GO2_ARX5_USD", "/tmp/new_fingers.usd")
    monkeypatch.setattr(ladder.subprocess, "Popen", fake_popen)
    args = ladder.build_parser().parse_args(["phase-a", "train", "--work-dir", str(tmp_path / "w"),
                                             "--data-dir", str(tmp_path / "d")])
    assert ladder.cmd_phase_a_train(args) == 0
    assert "CERBERUS_GO2_ARX5_USD" not in captured["env"]
    assert len(list((tmp_path / "w" / "state").glob("*_lane.json"))) == 2
    start_doc = json.loads((tmp_path / "w" / "state" / "training_start.json").read_text())
    assert start_doc["epoch"] > 0


def test_ladder_cards_load_and_checkpoint_paths_match_cards():
    from policy.locomotion.eval.body_common import load_card

    ladder = _ladder_module()
    cfg = ladder.load_config()
    for kind in ("joint", "separate"):
        lane = cfg["training"]["lanes"][kind]
        card = load_card(lane["card"])
        fallback = load_card(lane["fallback_card"])
        assert card and fallback
    v5 = load_card(cfg["training"]["lanes"]["joint"]["fallback_card"])
    sep = load_card(cfg["training"]["lanes"]["separate"]["fallback_card"])
    assert cfg["training"]["lanes"]["joint"]["seed"] == "data:" + v5["checkpoint_path"]
    assert cfg["training"]["lanes"]["joint"]["fallback_checkpoint"] == "data:" + v5["checkpoint_path"]
    assert cfg["training"]["lanes"]["separate"]["seed"] == "data:" + sep["checkpoint_path"]
    assert cfg["training"]["lanes"]["separate"]["fallback_checkpoint"] == "data:" + sep["checkpoint_path"]
    assert v5["checkpoint_path"] == "s26/box_a/checkpoints/runs/J2/train/model_8977.pt"
    assert sep["checkpoint_path"] == "s26/box_a/checkpoints/runs/J2b/train/model_1000.pt"


def test_phase_a_watch_uses_64_robots_start_time_stopped_lane_and_last_good(tmp_path, monkeypatch):
    from scripts.box import box_jobs, second_lane

    ladder = _ladder_module()
    work = tmp_path / "work"
    data = tmp_path / "data"
    for rel in ("runs/A_joint/train/model_100.pt", "runs/A_separate/train/model_200.pt"):
        p = work / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"ckpt")
    for kind, cont in (("joint", "cerberus_ladder_joint_1"), ("separate", "cerberus_ladder_separate_1")):
        (work / "state").mkdir(parents=True, exist_ok=True)
        (work / "state" / f"{kind}_lane.json").write_text(json.dumps({
            "pid": 10, "container": cont, "container_prefix": cont.rsplit("_", 1)[0],
            "card": "card", "started_epoch": 1.0}), encoding="utf-8")
    start_epoch = 1_700_000_000.0
    (work / "state" / "training_start.json").write_text(json.dumps({"epoch": start_epoch}),
                                                       encoding="utf-8")
    # First reading is before half time with a good speed, so its checkpoint is the last good one.
    now = start_epoch + 0.4 * 3600.0
    monkeypatch.setattr(ladder.time, "time", lambda: now)
    speed_dir = work / "runs" / "watch"
    speed_dir.mkdir(parents=True, exist_ok=True)
    for kind in ("joint", "separate"):
        (speed_dir / f"speed_{kind}.json").write_text(json.dumps({
            "cells": {"forward_0p2": {"mean": 0.16}}, "standing_drift": {"mean_m": 0.0},
            "reach": {"share": 0.97, "n": 64, "falls": 0}}), encoding="utf-8")
    seen = {"argv": [], "stopped": [], "run_kwargs": []}

    def fake_container_inner(script, argv, **kwargs):
        seen["argv"].append((script, argv))
        return "inner"

    def fake_run_inner(*a, **k):
        seen["run_kwargs"].append(k)
        return 0, ""

    monkeypatch.setattr(box_jobs, "container_inner", fake_container_inner)
    monkeypatch.setattr(box_jobs, "run_inner", fake_run_inner)
    monkeypatch.setattr(second_lane, "stop_lane", lambda pid, **k: seen["stopped"].append((pid, k)))
    monkeypatch.setattr(second_lane, "docker_pause_names", lambda *a, **k: True)
    monkeypatch.setattr(second_lane, "docker_unpause_names", lambda *a, **k: True)
    args = ladder.build_parser().parse_args(["phase-a", "watch", "--work-dir", str(work),
                                             "--data-dir", str(data),
                                             "--ladder-state", str(tmp_path / "ladder_state.json")])
    rc = ladder.cmd_phase_a_watch(args)
    assert rc == 0
    speed_calls = [a for s, a in seen["argv"] if s.endswith("speed_test.py")]
    assert len(speed_calls) == 2
    for argv in speed_calls:
        assert argv[argv.index("--robots-per-cell") + 1] == "64"
    assert seen["run_kwargs"] and all(k.get("cache_suffix") == "-watch"
                                      for k in seen["run_kwargs"])
    state = json.loads((work / "state" / "watch_state.json").read_text())
    assert state["lanes"]["joint"]["last_good_checkpoint"].endswith("model_100.pt")
    # Now past half time, a newer checkpoint and a low non-rising speed stop the lane.
    now2 = start_epoch + 0.95 * 3600.0
    monkeypatch.setattr(ladder.time, "time", lambda: now2)
    for rel in ("runs/A_joint/train/model_200.pt", "runs/A_separate/train/model_300.pt"):
        p = work / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"ckpt")
    for kind in ("joint", "separate"):
        (speed_dir / f"speed_{kind}.json").write_text(json.dumps({
            "cells": {"forward_0p2": {"mean": 0.08}}, "standing_drift": {"mean_m": 0.0},
            "reach": {"share": 0.97, "n": 64, "falls": 0}}), encoding="utf-8")
    rc1 = ladder.cmd_phase_a_watch(args)
    assert rc1 == 0
    state = json.loads((work / "state" / "watch_state.json").read_text())
    joint = state["lanes"]["joint"]
    assert joint["last_good_checkpoint"].endswith("model_100.pt")
    assert joint["last_checkpoint"].endswith("model_200.pt")
    assert joint["history"][-1]["elapsed_h"] == pytest.approx(0.95, abs=0.001)
    assert joint["stopped"] == "stop_lane"
    assert seen["stopped"]
    # The stopped lane is not tested again.
    before = len(seen["argv"])
    rc2 = ladder.cmd_phase_a_watch(args)
    assert rc2 == 0
    assert len(seen["argv"]) == before


def test_phase_a_watch_pause_and_resume_use_docker(tmp_path, monkeypatch):
    from scripts.box import box_jobs, second_lane

    ladder = _ladder_module()
    work = tmp_path / "work"
    data = tmp_path / "data"
    for kind, model in (("joint", "model_100.pt"), ("separate", "model_200.pt")):
        p = work / "runs" / f"A_{kind}" / "train" / model
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"ckpt")
        (work / "state").mkdir(parents=True, exist_ok=True)
        (work / "state" / f"{kind}_lane.json").write_text(json.dumps({
            "pid": 10, "container": f"cerberus_ladder_{kind}_1",
            "container_prefix": f"cerberus_ladder_{kind}", "card": kind}), encoding="utf-8")
    start_epoch = 1_700_000_000.0
    now = start_epoch + 0.2 * 3600.0
    (work / "state" / "training_start.json").write_text(json.dumps({"epoch": start_epoch}),
                                                       encoding="utf-8")
    monkeypatch.setattr(ladder.time, "time", lambda: now)
    metrics = work / "runs" / "A_joint" / "train" / "metrics.jsonl"
    rows = "\n".join(json.dumps({"updates_per_hour": v}) for v in ([1000.0] * 12 + [400.0]))
    metrics.write_text(rows + "\n", encoding="utf-8")
    speed_dir = work / "runs" / "watch"
    speed_dir.mkdir(parents=True, exist_ok=True)
    for kind in ("joint", "separate"):
        (speed_dir / f"speed_{kind}.json").write_text(json.dumps({
            "cells": {"forward_0p2": {"mean": 0.16}},
            "standing_drift": {"mean_m": 0.0}, "reach": {"share": 0.97, "n": 64, "falls": 0}}),
            encoding="utf-8")
    watch_state = {"schema": 1, "lanes": {}, "paused": [], "throughput_baseline": 1000.0}
    (work / "state" / "watch_state.json").write_text(json.dumps(watch_state), encoding="utf-8")
    calls = {"pause": [], "unpause": []}
    monkeypatch.setattr(box_jobs, "container_inner", lambda *a, **k: "inner")
    monkeypatch.setattr(box_jobs, "run_inner", lambda *a, **k: (0, ""))
    containers = {"names": ["cerberus_ladder_separate_1", "cerberus_ladder_separate_2"]}
    monkeypatch.setattr(second_lane, "list_lane_containers",
                        lambda prefix, **k: list(containers["names"]) if prefix == "cerberus_ladder_separate" else [])
    monkeypatch.setattr(second_lane, "docker_pause_names",
                        lambda names, **k: calls["pause"].append(list(names)) or True)
    monkeypatch.setattr(second_lane, "docker_unpause_names",
                        lambda names, **k: calls["unpause"].append(list(names)) or True)
    monkeypatch.setattr(second_lane, "stop_lane", lambda *a, **k: {})
    args = ladder.build_parser().parse_args(["phase-a", "watch", "--work-dir", str(work),
                                             "--data-dir", str(data)])
    ladder.cmd_phase_a_watch(args)
    assert calls["pause"] == [["cerberus_ladder_separate_1", "cerberus_ladder_separate_2"]]
    # Mark ladder steps 1 and 2 passed on both cards for every skill; next check resumes the lane.
    cfg = ladder.load_config()
    state = {"passed": {}}
    for card in cfg["phase_a_ladder_bodies"]:
        for skill in cfg["skills"]:
            state["passed"][f"{card}|{skill}"] = ["1", "2"]
    (tmp_path / "ladder_state.json").write_text(json.dumps(state), encoding="utf-8")
    args.ladder_state = str(tmp_path / "ladder_state.json")
    ladder.cmd_phase_a_watch(args)
    assert calls["unpause"] == [["cerberus_ladder_separate_1", "cerberus_ladder_separate_2"]]


def test_floor_pick_demos_run_until_five_successes(tmp_path, monkeypatch):
    ladder = _ladder_module()
    seeds_calls = []

    def fake_seeds(name, count, *, dry_run=False):
        seeds_calls.append((name, count))
        base = 1000 if name == "dev_quick" else 2000
        return [base + i for i in range(count)]

    monkeypatch.setattr(ladder, "_dev_seeds", fake_seeds)
    launches = []

    def fake_launch(args, config, settings, rules, out_dir, body, **kwargs):
        chunk = settings[0]["seeds"]
        launches.append(chunk)
        if len(launches) == 1:
            flags = [True, True, True, False, False]
        else:
            flags = [True] * len(chunk)
        records = [{"success": f, "seed": s} for s, f in zip(chunk, flags)]
        return {"records": records, "skipped": {}, "videos": []}

    monkeypatch.setattr(ladder, "_run_launch", fake_launch)
    cfg = ladder.load_config()
    args = ladder.build_parser().parse_args(["phase-b", "b3", "--work-dir", str(tmp_path / "w"),
                                             "--dry-run", "--simulate", "pass"])
    out = ladder._run_floor_pick_demo_task(
        args, cfg, tmp_path / "w", "joint", {"card": "card", "checkpoint": "data:x.pt"},
        dry_run=True, simulate="pass")
    assert out["successes"] == 5
    assert [len(c) for c in launches] == [5, 2]
    assert launches[1] == [2000, 2001]


def test_skill_video_command_uses_video_runner(tmp_path, monkeypatch):
    import importlib.util

    from scripts.box import ladder as _unused  # noqa: F401

    spec = importlib.util.spec_from_file_location("_ladder_video", REPO / "scripts/box/ladder.py")
    ladder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ladder)
    captured = {}

    def fake_run(argv, **kwargs):
        captured["argv"] = argv
        out_dir = Path(argv[argv.index("--out-dir") + 1])
        (out_dir / "videos").mkdir(parents=True, exist_ok=True)
        (out_dir / "videos" / "one.mp4").write_bytes(b"mp4")

        class Proc:
            returncode = 0
            stdout = ""
            stderr = ""

        return Proc()

    monkeypatch.setattr(ladder.subprocess, "run", fake_run)
    monkeypatch.setattr(ladder, "_dev_seeds", lambda name, count, dry_run=False: [40000][:count])
    args = type("A", (), {"data_dir": str(tmp_path / "data"), "device": "cuda:0",
                          "b3_video_timeout_s": 30.0})()
    out = ladder._run_skill_video_task(
        args, tmp_path / "work", "joint", "floor_pick",
        {"card": "go2_arx5_joint_body_v6", "checkpoint": "data:s26/box_a/checkpoints/runs/J2/train/model_8977.pt"},
        dry_run=False)
    argv = captured["argv"]
    assert argv[:3] == [sys.executable, "-m", "policy.manipulation.demo_collection.skill_videos"]
    assert argv[argv.index("--skill") + 1] == "floor_pick"
    assert argv[argv.index("--body") + 1] == "go2_arx5_joint_body_v6"
    assert argv[argv.index("--seeds") + 1].isdigit()
    assert out["rc"] == 0 and out["videos"]


def test_seed_lists_are_real_and_no_synthetic_dry_fallback():
    from policy.manipulation.demo_collection import scenes

    ladder = _ladder_module()
    assert len(scenes.seed_list("dev_quick")) == 5
    assert len(scenes.seed_list("dev_hard")) == 10
    assert len(scenes.seed_list("scored")) == 50
    masses = [scenes.sample_layout("floor_pick", s).get("object_mass_kg")
              for s in scenes.seed_list("dev_hard")]
    assert sorted(set(masses)) == [0.1, 0.6] and len(masses) == 10
    with pytest.raises(ValueError):
        ladder._dev_seeds("not_a_seed_list", 5, dry_run=True)


def test_real_grip_test_expert_and_diagnostics():
    from policy.manipulation.demo_collection import scenes, skill_env
    from policy.manipulation.skills.object_lift import expert as expert_mod

    layout = {**scenes.sample_layout("floor_pick", scenes.seed_list("dev_quick")[0]),
              "layout_skill": "floor_pick"}
    experts = skill_env.make_experts(
        "grip_test", [layout], expert_mod.load_expert_config(), None, nominal_height=0.38,
    )
    assert len(experts) == 1
    diag = experts[0].diagnostics()
    assert set(("hold_depth_m", "hold_depth_possible_m", "object_slip_m", "retries",
                "fail_reason")) <= set(diag)
    from policy.manipulation.skills.floor_pick import success as floor_success

    lift = skill_env.make_experts(
        "floor_pick", [scenes.sample_layout("floor_pick", scenes.seed_list("dev_quick")[0])],
        expert_mod.load_expert_config(), floor_success.load_strict_success(), nominal_height=0.38,
    )[0]
    assert set(("hold_depth_m", "hold_depth_possible_m", "object_slip_m", "retries",
                "fail_reason")) <= set(lift.diagnostics())


def test_robot_env_falls_back_to_ladder_yaml_and_asserts_file_exists(monkeypatch, tmp_path):
    from scripts.box import box_jobs
    from scripts.box_g import run_skill_demos as runner

    ladder = _ladder_module()
    monkeypatch.delenv("CERBERUS_GO2_ARX5_USD", raising=False)
    data = tmp_path / "data"
    for env in (ladder._robot_extra_env(data), runner._robot_env_extra(data),
                box_jobs._robot_usd_extra_env(data)):
        assert env["CERBERUS_GO2_ARX5_USD"].endswith("go2_arx5_fingers.usd")
    assert box_jobs.configured_robot_usd().is_file()
    assert "CERBERUS_GO2_ARX5_USD" not in ladder.training_env({"CERBERUS_GO2_ARX5_USD": "x"})
    missing = tmp_path / "missing_robot.usd"
    monkeypatch.setenv("CERBERUS_GO2_ARX5_USD", str(missing))
    for fn in (ladder._robot_extra_env, runner._robot_env_extra, box_jobs._robot_usd_extra_env):
        with pytest.raises(RuntimeError, match="robot USD file missing"):
            fn(data)


def test_training_lanes_use_distinct_cache_suffixes_without_touching_parent_env(tmp_path, monkeypatch):
    import os as _os

    ladder = _ladder_module()
    captured: list[dict[str, str]] = []

    class Proc:
        pid = 1234

    def fake_popen(cmd, **kwargs):
        captured.append(dict(kwargs.get("env") or {}))
        return Proc()

    monkeypatch.setenv("CERBERUS_CACHE_SUFFIX", "-parent")
    monkeypatch.setattr(ladder.subprocess, "Popen", fake_popen)
    args = ladder.build_parser().parse_args(["phase-a", "train", "--work-dir", str(tmp_path / "w"),
                                             "--data-dir", str(tmp_path / "d")])
    assert ladder.cmd_phase_a_train(args) == 0
    assert sorted(env.get("CERBERUS_CACHE_SUFFIX") for env in captured) == ["-lane1", "-lane2"]
    assert _os.environ.get("CERBERUS_CACHE_SUFFIX") == "-parent"


def test_parallel_slots_get_distinct_cache_suffixes_and_reuse_slot_zero():
    import threading

    ladder = _ladder_module()
    results: dict[str, str | None] = {}
    second_started = threading.Event()
    third_started = threading.Event()

    def first():
        results["first"] = ladder._slot_cache_suffix()
        assert second_started.wait(2.0)

    def second():
        results["second"] = ladder._slot_cache_suffix()
        second_started.set()
        assert third_started.wait(2.0)

    def third():
        results["third"] = ladder._slot_cache_suffix()
        third_started.set()

    out = ladder._run_parallel([("first", first), ("second", second), ("third", third)], 2, 0.0)
    assert all(ok for ok, _ in out.values()), out
    assert results == {"first": "-slot0", "second": "-slot1", "third": "-slot0"}


def test_run_launch_sets_cache_suffix_in_child_env_only(tmp_path, monkeypatch):
    import os as _os
    import subprocess
    from types import SimpleNamespace

    ladder = _ladder_module()
    captured: dict = {}

    def fake_run(cmd, **kwargs):
        captured.update(kwargs)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(ladder.subprocess, "run", fake_run)
    monkeypatch.delenv("CERBERUS_CACHE_SUFFIX", raising=False)
    args = SimpleNamespace(work_dir=tmp_path / "w", data_dir=tmp_path / "d", device="cpu")
    body = {"card": "card", "checkpoint": "data:x.pt"}
    result = ladder._run_launch(args, ladder.load_config(), [], [], tmp_path / "out", body,
                                dry_run=False, simulate=None, cache_suffix="-slot1")
    assert result["error"] is None
    assert captured["env"]["CERBERUS_CACHE_SUFFIX"] == "-slot1"
    assert "CERBERUS_CACHE_SUFFIX" not in _os.environ
