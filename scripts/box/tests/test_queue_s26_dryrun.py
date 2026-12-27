"""S26 queue: dry-run scenarios with fake jobs, rule tests, and real-argparse command parsing."""

from __future__ import annotations

import importlib.util
import io
import json
import os
import shlex
import subprocess
import sys
import textwrap
import zipfile
from pathlib import Path

import pytest
import yaml

_REPO = Path(__file__).resolve().parents[3]
_BOX = _REPO / "scripts" / "box"
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from scripts.box import box_jobs, queue_runner as qr  # noqa: E402
from scripts.box import s26_rules as s26  # noqa: E402

FAKE_JOB = r'''
import json, os, sys, time
from pathlib import Path

work = Path(os.environ.get("QUEUE_WORK_DIR", "."))
job = os.environ.get("QUEUE_JOB_ID", "")
run_id = os.environ.get("QUEUE_RUN_ID")
result = Path(os.environ.get("QUEUE_RESULT_FILE", work / "results" / f"{job}.json"))
scenario = json.loads((work / "scenario.json").read_text(encoding="utf-8"))


def write(doc):
    result.parent.mkdir(parents=True, exist_ok=True)
    payload = {"schema": "cerberus.box.job_result/1", "job": job, "run_id": run_id,
               "status": "OK", "label": "OK"}
    payload.update(doc)
    tmp = result.with_name(result.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str), encoding="utf-8")
    os.replace(tmp, result)


def write_json(path, doc):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2, sort_keys=True), encoding="utf-8")


if job == "J0":
    probe = work / "results" / "J0_probe.txt"
    probe.parent.mkdir(parents=True, exist_ok=True)
    probe.write_text("probe\n", encoding="utf-8")
    write({"ok": True, "queue_ok": None, "upload_check": "results/J0_probe.txt"})
elif job == "J1":
    write({"ok": True, "complete": True})
elif job == "J2":
    if scenario.get("j2_fails"):
        if scenario.get("j2_fail_with_checkpoint"):
            ckpt = work / "runs" / "J2" / "train" / "model_100.pt"
            ckpt.parent.mkdir(parents=True, exist_ok=True)
            ckpt.write_bytes(b"x")
        sys.exit(1)
    if scenario.get("lane_a_crash") and not scenario.get("j2_crash_marker"):
        (work / "scenario.json").write_text(
            json.dumps({**scenario, "j2_crash_marker": True}), encoding="utf-8")
        write_json(work / "results" / "second_lane.json",
                   {"schema": 1, "job": "second_lane", "status": "j3_crashed",
                    "deferred": True, "reason": "j3_crashed"})
        sys.exit(1)
    if scenario.get("lane_b_slow"):
        write_json(work / "results" / "second_lane.json",
                   {"schema": 1, "job": "second_lane", "status": "slowed_down",
                    "deferred": True, "reason": "j3_slowdown_gt_20pct"})
    ckpt = work / "runs" / "J2" / "train" / "model_100.pt"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    ckpt.write_bytes(b"x")
    write({"ok": True, "has_checkpoint": True, "last_checkpoint": str(ckpt)})
elif job == "J3":
    if scenario.get("j3_fails") or (scenario.get("j2_fails") and not scenario.get("j2_fail_with_checkpoint")):
        sys.exit(1)
    if scenario.get("j2_fail_with_checkpoint"):
        ckpt = work / "runs" / "J2" / "train" / "model_100.pt"
        if not ckpt.is_file():
            sys.exit(3)
    chosen = "go2_arx5_joint_body_v4" if scenario.get("v5_misses_goal") else "go2_arx5_joint_body_v5"
    write_json(work / "results" / "body_choice.json",
               {"schema": 1, "chosen_body": chosen,
                "chosen_checkpoint": "data:s25/checkpoints/v4.pt" if scenario.get("v5_misses_goal")
                else "from_jobs:J2",
                "v5_goals_met": not scenario.get("v5_misses_goal"),
                "missed_goals": ["flat_reached:standing_normal"] if scenario.get("v5_misses_goal") else [],
                "reasons": ["missed"] if scenario.get("v5_misses_goal") else ["all card goals met"]})
    probe = work / "results" / "J3_body_choice_probe.txt"
    probe.parent.mkdir(parents=True, exist_ok=True)
    probe.write_text("body_choice uploaded\n", encoding="utf-8")
    write({"ok": True, "complete": True, "chosen_body": chosen,
           "v5_goals_met": not scenario.get("v5_misses_goal"),
           "saw_checkpoint": bool((work / "runs" / "J2" / "train" / "model_100.pt").is_file()),
           "upload_check": "results/J3_body_choice_probe.txt"})
elif job == "J4":
    skills = {"floor_pick": {"ran": True, "successes": 50},
              "counter_pick": {"ran": True, "successes": 47},
              "pick_place": {"ran": True, "successes": 46},
              "drawer": {"ran": True, "successes": 45}}
    if scenario.get("one_skill_fails"):
        skills["counter_pick"] = {"ran": False, "error": "simulated failure"}
    write({"ok": True, "skills": skills})
elif job == "J5":
    choice = "on" if scenario.get("estimator_on") else "off"
    write_json(work / "results" / "estimator_choice.json",
               {"schema": 1, "estimator": choice, "reasons": [f"chosen {choice}"]})
    write({"ok": True, "complete": True, "estimator_choice": {"estimator": choice}})
elif job == "J4b":
    if scenario.get("estimator_on"):
        write({"ok": True, "skills": {"floor_pick": {"ran": True, "successes": 49}},
               "estimator": "on"})
    else:
        write({"ok": True, "skipped": True, "reason": "estimator choice off != on",
               "estimator": "off"})
elif job == "J6":
    write({"ok": True, "skills": {"floor_pick": {"ran": True, "successes": 48}},
           "body": "go2_arx5_separate_body_practice"})
elif job == "J7":
    write({"ok": True, "camera_check": {"rc": 0}, "videos": [{"role": "success"}]})
elif job == "J0b":
    if scenario.get("j0b_crash"):
        sys.exit(1)
    if scenario.get("j0b_timeout"):
        time.sleep(5)
    if scenario.get("j0b_no_result"):
        sys.exit(0)
    write({"ok": True})
else:
    write({"ok": True})

with (work / "counts.txt").open("a", encoding="utf-8") as fh:
    fh.write(job + " ")
'''


def _fake_script(tmp_path: Path) -> str:
    path = tmp_path / "fake_job.py"
    path.write_text(textwrap.dedent(FAKE_JOB), encoding="utf-8")
    return f"{shlex.quote(sys.executable)} {shlex.quote(str(path))}"


def _fake_queue(tmp_path: Path, *, retries_override: dict[str, int] | None = None,
                timeout_override: dict[str, float] | None = None) -> Path:
    raw = yaml.safe_load((_BOX / "queue_s26.yaml").read_text(encoding="utf-8"))
    script = _fake_script(tmp_path)
    for job in raw["jobs"]:
        max_arg = " --max-minutes {max_minutes}" if "{max_minutes}" in job["cmd"] else ""
        job["cmd"] = f"{script}{max_arg}"
        if retries_override and job["id"] in retries_override:
            job["retries"] = retries_override[job["id"]]
        if timeout_override and job["id"] in timeout_override:
            job["timeout_s"] = timeout_override[job["id"]]
    out = tmp_path / "queue_fake.yaml"
    out.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return out


def _fakes(tmp_path: Path) -> dict[str, str]:
    docker_log = tmp_path / "docker.log"
    docker = tmp_path / "fake-docker"
    docker.write_text(
        "#!/usr/bin/env python3\n"
        "import sys\n"
        f"open({str(docker_log)!r}, 'a').write(' '.join(sys.argv[1:]) + '\\n')\n"
        "print('')\n", encoding="utf-8")
    docker.chmod(0o755)
    ps = tmp_path / "fake-ps"
    ps.write_text("#!/usr/bin/env python3\nprint('')\n", encoding="utf-8")
    ps.chmod(0o755)
    nvidia = tmp_path / "fake-nvidia"
    nvidia.write_text("#!/usr/bin/env python3\nprint('1920, 48000')\n", encoding="utf-8")
    nvidia.chmod(0o755)
    shader = tmp_path / "shader"
    shader.mkdir(exist_ok=True)
    return {"docker": str(docker), "ps": str(ps), "nvidia": str(nvidia), "shader": str(shader)}


def _runner(tmp_path: Path, queue: Path, *, work_dir: Path, **kwargs) -> qr.QueueRunner:
    fakes = _fakes(tmp_path)
    params = {
        "work_dir": work_dir,
        "nvidia_smi": fakes["nvidia"], "ps_bin": fakes["ps"], "docker_bin": fakes["docker"],
        "disk_path": tmp_path, "min_disk_free_gb": 0.0, "shader_cache_dir": fakes["shader"],
        "status_interval_s": 0.0, "sync_interval_s": 99999.0,
        "checkpoint_sync_interval_s": 99999.0,
        "min_launch_training_s": 0.0, "min_launch_other_s": 0.0,
    }
    params.update(kwargs)
    runner = qr.QueueRunner(queue, **params)
    runner._upload_dir = lambda *a, **k: True
    return runner


def _setup(tmp_path: Path, **scenario) -> Path:
    work = tmp_path / "work"
    work.mkdir(parents=True, exist_ok=True)
    (work / "scenario.json").write_text(json.dumps(scenario), encoding="utf-8")
    return work


def _run_all_jobs_done(runner: qr.QueueRunner) -> None:
    assert runner.run() == 0
    assert all(runner.state[j.id]["state"] == "done" for j in runner.spec.jobs), {
        j.id: (runner.state[j.id]["state"], runner.state[j.id]["reason"]) for j in runner.spec.jobs
    }
    assert (runner.work_dir / "QUEUE_DONE").is_file()


@pytest.mark.parametrize("scenario", [
    {},
    {"v5_misses_goal": True},
    {"lane_a_crash": True},
    {"lane_b_slow": True},
    {"one_skill_fails": True},
    {"estimator_on": True},
])
def test_s26_dryrun_scenarios_all_end_with_queue_done(tmp_path, scenario):
    work = _setup(tmp_path, **scenario)
    queue = _fake_queue(tmp_path)
    runner = _runner(tmp_path, queue, work_dir=work)
    _run_all_jobs_done(runner)
    done = json.loads((work / "QUEUE_DONE").read_text(encoding="utf-8"))
    assert set(done["jobs"]) == {"J0", "J0b", "J1", "J2", "J3", "J4", "J5", "J4b", "J6", "J7", "J3b"}
    assert "DELETE THE BOX NOW" in done["message"]
    counts = (work / "counts.txt").read_text().split()
    if scenario.get("v5_misses_goal"):
        choice = json.loads((work / "results" / "body_choice.json").read_text(encoding="utf-8"))
        assert choice["chosen_body"] == "go2_arx5_joint_body_v4"
        assert counts.count("J3") == 1 and counts.count("J4") == 1
    if scenario.get("lane_a_crash"):
        assert runner.state["J2"]["attempts"] == 2
        assert counts.count("J2") == 1
    if scenario.get("lane_b_slow"):
        lane = json.loads((work / "results" / "second_lane.json").read_text(encoding="utf-8"))
        assert lane["deferred"] is True and lane["status"] == "slowed_down"
    if scenario.get("one_skill_fails"):
        assert counts.count("J5") == 1 and counts.count("J6") == 1 and counts.count("J7") == 1
    if scenario.get("estimator_on"):
        result = json.loads((work / "results" / "J4b.json").read_text(encoding="utf-8"))
        assert result.get("skipped") is not True and result.get("estimator") == "on"


@pytest.mark.parametrize("scenario", [
    {"j2_fails": True},
    {"j3_fails": True},
])
def test_s26_dryrun_j2_or_j3_failure_still_runs_j4_with_v4_fallback(tmp_path, scenario):
    work = _setup(tmp_path, **scenario)
    queue = _fake_queue(tmp_path, retries_override={"J2": 0, "J3": 0})
    runner = _runner(tmp_path, queue, work_dir=work)
    assert runner.run() == 0
    assert (work / "QUEUE_DONE").is_file()
    failed = "J2" if scenario.get("j2_fails") else "J3"
    assert runner.state[failed]["state"] == "failed"
    for job in ("J4", "J5", "J4b", "J6", "J7"):
        assert runner.state[job]["state"] == "done", (job, runner.state[job]["reason"])


def test_s26_dryrun_j3_runs_after_j2_failure_with_existing_checkpoint(tmp_path):
    work = _setup(tmp_path, j2_fails=True, j2_fail_with_checkpoint=True)
    queue = _fake_queue(tmp_path, retries_override={"J2": 0})
    runner = _runner(tmp_path, queue, work_dir=work)
    assert runner.run() == 0
    assert runner.state["J2"]["state"] == "failed"
    assert runner.state["J3"]["state"] == "done"
    doc3 = json.loads((work / "results" / "J3.json").read_text(encoding="utf-8"))
    assert doc3["saw_checkpoint"] is True
    assert runner.state["J4"]["state"] == "done"


def test_s26_j3_resolves_j2_disk_checkpoint_after_crash_and_timeout(tmp_path):
    for result_doc in (
        None,
        {"schema": 1, "job": "J2", "status": "FAILED", "last_checkpoint": None},
        {"schema": 1, "job": "J2", "status": "FAILED",
         "last_checkpoint": "/workspace/missing/model_1.pt"},
    ):
        work = tmp_path / f"work_{len(str(result_doc))}_{result_doc is None}"
        work.mkdir(parents=True)
        ckpt = work / "runs" / "J2" / "train" / "model_100.pt"
        ckpt.parent.mkdir(parents=True)
        ckpt.write_bytes(b"x")
        if result_doc is not None:
            (work / "results").mkdir()
            (work / "results" / "J2.json").write_text(json.dumps(result_doc), encoding="utf-8")
        cpath, host, note = box_jobs._resolve_checkpoint_spec(
            "from_jobs:J2", work, tmp_path / "data", dry_run=False)
        assert cpath is not None and host is not None and Path(host).is_file(), note
        assert Path(host).name == "model_100.pt"


def test_s26_skill_falls_back_to_v4_with_reason_when_body_choice_missing(tmp_path, monkeypatch):
    work = tmp_path / "work"
    data = tmp_path / "data"
    v4 = data / s26.V4_CKPT_REL
    v4.parent.mkdir(parents=True)
    v4.write_bytes(b"x")
    seen = {}

    def fake_run(*args, **kwargs):
        seen.update(kwargs)
        return {"floor_pick": {"ran": True, "successes": 50, "videos": []}}

    monkeypatch.setattr(box_jobs, "_run_skills_s26", fake_run)
    args = box_jobs.build_parser().parse_args([
        "skill_s26", "--work-dir", str(work), "--data-dir", str(data),
        "--result", str(work / "results" / "J4.json"), "--job-id", "J4",
        "--body-choice", "results/body_choice.json", "--skills", "floor_pick",
    ])
    assert box_jobs.cmd_skill_s26(args) == 0
    doc = json.loads((work / "results" / "J4.json").read_text(encoding="utf-8"))
    assert doc["body"] == s26.JOINT_BODY_V4
    assert "body choice missing or invalid" in doc["fallback_reason"]
    assert seen["body"] == s26.JOINT_BODY_V4
    assert "go2_arx5_joint_body_v4_candidate" in seen["checkpoint"]
    assert seen["guard"] == "on"


def test_s26_skill_command_passes_estimator_guard_and_object_mass(tmp_path, monkeypatch):
    captured = {}
    monkeypatch.setattr(box_jobs, "run_inner",
                        lambda label, inner, log, **kwargs: (captured.update(inner=inner), (0, ""))[1])
    work = tmp_path / "work"
    args = box_jobs.build_parser().parse_args([
        "skill_s26", "--work-dir", str(work), "--data-dir", str(tmp_path / "data"),
        "--result", str(work / "J4.json"),
    ])
    box_jobs._skill_demo_one(
        args, work, tmp_path / "data", work / "logs", "J7", work / "out" / "floor.hdf5",
        skill="floor_pick", variant="nominal", body=s26.JOINT_BODY_V5,
        checkpoint="/workspace/ckpt.pt", episodes=1, seed_list="counted",
        weight_estimator="on", command_guard="on", object_mass_kg=0.6,
    )
    inner = captured["inner"]
    assert "--weight-estimator on" in inner and "--command-guard on" in inner
    assert "--object-mass-kg 0.6" in inner


def test_s26_j5_stairs_drop_rule():
    assert s26.j5_stairs_skipped(30.0, 25.0) == (True, "dropped: 5.0 min left (< 8 min)")
    skipped, reason = s26.j5_stairs_skipped(30.0, 10.0)
    assert skipped is False and reason == ""


def test_s26_j7_extra_videos_fail_alone(tmp_path, monkeypatch):
    work = tmp_path / "work"
    data = tmp_path / "data"
    data.mkdir()
    (data / "s25").mkdir()
    (data / "s25" / "v5.pt").write_bytes(b"x")
    (work / "results").mkdir(parents=True)
    (work / "results" / "body_choice.json").write_text(json.dumps({
        "chosen_body": s26.JOINT_BODY_V5, "chosen_checkpoint": "data:s25/v5.pt"}),
        encoding="utf-8")
    (work / "results" / "J4.json").write_text(json.dumps({
        "body": s26.JOINT_BODY_V5,
        "skills": {"floor_pick": {"body": s26.JOINT_BODY_V5, "best_variant": "deep",
                                  "counted": {"videos": []}}},
    }), encoding="utf-8")
    (work / "results" / "J6.json").write_text(json.dumps({
        "body": s26.SEPARATE_BODY_V2,
        "skills": {"floor_pick": {"body": s26.SEPARATE_BODY_V2, "best_variant": "shallow",
                                  "counted": {"videos": []}}},
    }), encoding="utf-8")
    (work / "results" / "estimator_choice.json").write_text(
        json.dumps({"estimator": "on"}), encoding="utf-8")
    fake_repo = tmp_path / "repo"
    cam_mod = fake_repo / "policy" / "manipulation" / "eval" / "camera_check.py"
    cam_mod.parent.mkdir(parents=True)
    cam_mod.write_text("# fake\n", encoding="utf-8")
    monkeypatch.setattr(box_jobs, "_REPO_ROOT", fake_repo)
    monkeypatch.setattr(box_jobs, "_lane_b_checkpoint_info", lambda w, d: {
        "container": "/workspace/sep.pt", "host": str(data / "s25" / "v5.pt"), "note": "test"})
    calls = []

    def fake_demo(*args, **kwargs):
        calls.append(kwargs.get("body"))
        if len(calls) == 1:
            raise RuntimeError("first video failed")
        return {"videos": ["/tmp/fake_video.mp4"], "ran": True, "rc": 0}

    monkeypatch.setattr(box_jobs, "_skill_demo_one", fake_demo)
    jump_calls = []

    def fake_jump(*args, **kwargs):
        body = args[6]
        jump_calls.append(body)
        if body == s26.SEPARATE_BODY_V2:
            raise RuntimeError("jump video failed")
        return {"kind": "jump_2cm", "body": body, "ok": True,
                "videos": [str(tmp_path / f"jump_{body}.mp4")]}

    monkeypatch.setattr(box_jobs, "_run_jump_video_s26", fake_jump)
    monkeypatch.setattr(box_jobs, "_run_camera_check_s26",
                        lambda *a, **k: {"rc": 0, "cmd": ["fake"]})
    args = box_jobs.build_parser().parse_args([
        "j7_s26", "--work-dir", str(work), "--data-dir", str(data),
        "--result", str(work / "results" / "J7.json"), "--job-id", "J7",
        "--body-choice", "results/body_choice.json",
        "--separate-body", s26.SEPARATE_BODY_V2,
    ])
    assert box_jobs.cmd_j7_s26(args) == 0
    doc = json.loads((work / "results" / "J7.json").read_text(encoding="utf-8"))
    assert doc["status"] == "OK"
    extras = doc["extra_videos"]
    assert len(extras) == 4
    by_key = {(e["body"], e["kind"]): e for e in extras}
    assert by_key[(s26.JOINT_BODY_V5, "pick_0p6kg")]["ok"] is False
    assert "first video failed" in by_key[(s26.JOINT_BODY_V5, "pick_0p6kg")]["error"]
    assert by_key[(s26.JOINT_BODY_V5, "jump_2cm")]["ok"] is True
    assert by_key[(s26.SEPARATE_BODY_V2, "pick_0p6kg")]["ok"] is True
    assert by_key[(s26.SEPARATE_BODY_V2, "jump_2cm")]["ok"] is False
    assert "jump video failed" in by_key[(s26.SEPARATE_BODY_V2, "jump_2cm")]["error"]
    assert calls == [s26.JOINT_BODY_V5, s26.SEPARATE_BODY_V2]
    assert jump_calls == [s26.JOINT_BODY_V5, s26.SEPARATE_BODY_V2]
    sources = {v["source"] for v in doc["videos"]}
    assert "J7_pick_0p6kg" in sources and "J7_jump_2cm" in sources


def test_s26_jump_video_command_parses_with_real_argparse(tmp_path):
    script = _REPO / "policy" / "locomotion" / "eval" / "jump_video.py"
    proc = subprocess.run(
        [sys.executable, str(script), "--body", "go2_arx5_joint_body_v4",
         "--checkpoint", "/workspace/ckpt.pt", "--out-dir", str(tmp_path / "jump"),
         "--dry-run"],
        cwd=str(_REPO), capture_output=True, text=True, timeout=120,
        env={**os.environ, "PYTHONPATH": str(_REPO)}, check=False,
    )
    assert proc.returncode == 0, proc.stderr[-1000:]
    plan = json.loads(proc.stdout)
    assert plan["jump_m"] == 0.02 and plan["steps"] == 150
    assert "go2_arx5_joint_body_v4" in plan["outputs"]


def test_s26_dryrun_time_running_out_still_writes_queue_done(tmp_path):
    work = _setup(tmp_path)
    queue = _fake_queue(tmp_path)
    created = "2026-12-26T00:00:00Z"
    base = qr._parse_utc(created)
    runner = _runner(tmp_path, queue, work_dir=work, box_created=created,
                     clock=lambda: base + 7.95 * 3600)
    assert runner.run() == 0
    assert (work / "QUEUE_DONE").is_file()
    assert all(runner.state[j.id]["state"] == "skipped" for j in runner.spec.jobs)


def test_s26_queue_limits_and_dependencies_fit_under_8_1_hours():
    spec = qr.load_queue(_BOX / "queue_s26.yaml")
    by_id = {j.id: j for j in spec.jobs}
    assert spec.start_deadline_box_hour == 8.1 and spec.stop_all_box_hour == 8.2
    assert set(by_id) == {"J0", "J0b", "J1", "J2", "J3", "J4", "J5", "J4b", "J6", "J7", "J3b"}
    # J3b is deferred/unreserved: it only launches at the queue end with 25 min left.
    assert by_id["J0"].timeout_s == 720 and by_id["J0b"].timeout_s == 2520
    assert by_id["J0b"].needs_finished == ["J0"]
    assert "results/J0b.json:num_envs" in by_id["J2"].cmd
    assert "--skill-smoke-episodes 2" in by_id["J0b"].cmd
    assert "--skill-smoke-steps 120" in by_id["J0b"].cmd
    reserved_h = sum(j.timeout_s for j in spec.jobs if j.id != "J3b") / 3600.0
    assert reserved_h + 0.2 <= spec.start_deadline_box_hour, reserved_h
    assert by_id["J0"].result == "results/J0.json"
    assert by_id["J1"].timeout_s == 1800 and by_id["J4"].timeout_s == 3960
    assert by_id["J5"].timeout_s == 2520
    assert by_id["J3"].needs_finished == ["J2"]
    assert by_id["J4"].needs_finished == ["J3"]
    assert by_id["J4b"].needs_finished == ["J5"]
    assert by_id["J6"].needs_finished == ["J4b"]
    assert by_id["J5"].stop_by_box_hour == 8.1
    assert by_id["J3b"].needs_finished == ["J7"]
    assert by_id["J3b"].min_minutes_left == 32
    assert by_id["J3b"].stop_by_box_hour == 8.1 and by_id["J3b"].timeout_s == 1920
    assert "--only-2p5x" in by_id["J3b"].cmd
    assert all("scripts/box/box_jobs.py" in j.cmd for j in spec.jobs)


def test_s26_rules_seed_guard_estimator_and_body_choice():
    assert s26.lane_b_seed_allowed("s25/checkpoints/go2_arx5_joint_body_v1_init.pt")
    assert s26.lane_b_seed_allowed("s25/box_a_b/checkpoints/runs/J8/train/model_322.pt")
    assert not s26.lane_b_seed_allowed(
        "s25/checkpoints/go2_arx5_joint_body_v4_candidate/checkpoint/model_8554.pt")
    assert not s26.lane_b_seed_allowed("s26/checkpoints/go2_arx5_joint_body_v5_candidate/model_500.pt")

    def weight_doc(off_drop: float, on_drop: float, on_jump: float = 0.002,
                   off_fall: float = 0.0, on_fall: float = 0.0) -> dict:
        cells = {}
        for family in s26.WEIGHT_FAMILIES:
            for mode, drop, jump, fall in (
                ("off", off_drop, 0.002, off_fall), ("on", on_drop, on_jump, on_fall)
            ):
                cells[f"weight_{family}_0.6kg_est_{mode}"] = {
                    "drop_after_2s_m": {"median": drop},
                    "release_jump_up_m": {"median": jump},
                    "no_fall_rate": 1.0 - fall, "estimator_called": True,
                }
        return {"status": "MEASURED", "weight_cells": cells}

    m_off = s26.weight_metrics(weight_doc(0.010, 0.010))
    assert s26.estimator_decision({"v4": m_off, "v5": m_off, "sep": m_off})["estimator"] == "off"
    m_needs = s26.weight_metrics(weight_doc(0.025, 0.010))
    # Only the chosen joint body and the separate body count; J1's v4 row is ignored for v5.
    dec = s26.estimator_decision(
        {"v4": m_needs, s26.JOINT_BODY_V5: m_off, "sep": m_off},
        chosen_joint_body=s26.JOINT_BODY_V5, separate_body="sep")
    assert dec["estimator"] == "off" and set(dec["bodies"]) == {s26.JOINT_BODY_V5, "sep"}
    dec_on = s26.estimator_decision(
        {"v4": m_off, s26.JOINT_BODY_V5: m_off, "sep": m_needs},
        chosen_joint_body=s26.JOINT_BODY_V5, separate_body="sep")
    assert dec_on["estimator"] == "on"
    # v4 has gravity help off, so the estimator cannot work there: off for both with that reason.
    dec_v4 = s26.estimator_decision(
        {s26.JOINT_BODY_V5: m_needs, "sep": m_needs},
        chosen_joint_body=s26.JOINT_BODY_V4, separate_body="sep")
    assert dec_v4["estimator"] == "off"
    assert "gravity help off" in dec_v4["reasons"][0]
    m_jump = s26.weight_metrics(weight_doc(0.025, 0.010, on_jump=0.04))
    assert s26.estimator_decision(
        {"v4": m_off, s26.JOINT_BODY_V5: m_off, "sep": m_jump},
        chosen_joint_body=s26.JOINT_BODY_V5, separate_body="sep")["estimator"] == "off"
    # Missing/incomplete weight numbers are off with the incomplete reason, never "on".
    incomplete = s26.weight_metrics({"status": "MEASURED", "weight_cells": {}})
    dec_inc = s26.estimator_decision(
        {s26.JOINT_BODY_V5: incomplete, "sep": m_off},
        chosen_joint_body=s26.JOINT_BODY_V5, separate_body="sep")
    assert dec_inc["estimator"] == "off"
    assert "incomplete weight metrics" in dec_inc["reasons"][0]
    dec_missing = s26.estimator_decision(
        {s26.JOINT_BODY_V5: m_off},
        chosen_joint_body=s26.JOINT_BODY_V5, separate_body="sep")
    assert dec_missing["estimator"] == "off"
    assert "incomplete weight metrics" in dec_missing["reasons"][0]
    # Falls with estimator on more than 2 points worse at 0.6 kg = unstable -> off for both.
    m_falls = s26.weight_metrics(weight_doc(0.010, 0.010, off_fall=0.0, on_fall=0.03))
    dec_falls = s26.estimator_decision(
        {s26.JOINT_BODY_V5: m_falls, "sep": m_off},
        chosen_joint_body=s26.JOINT_BODY_V5, separate_body="sep")
    assert dec_falls["estimator"] == "off"
    assert any("falls" in r for r in dec_falls["reasons"])
    m_small_falls = s26.weight_metrics(weight_doc(0.025, 0.010, off_fall=0.01, on_fall=0.025))
    dec_small = s26.estimator_decision(
        {s26.JOINT_BODY_V5: m_small_falls, "sep": m_off},
        chosen_joint_body=s26.JOINT_BODY_V5, separate_body="sep")
    assert dec_small["estimator"] == "on"

    flat = {name: {"reached_rate": 0.99, "no_fall_rate": 0.99} for name in s26.FLAT_REACHED_GOALS}
    terrain = {cell: {"success_rate": 0.99, "no_fall_rate": 0.99,
                      "speed_on_steps_median_all_mps": 0.5}
               for cell in s26.STAIR_GOAL_CELLS}
    wdoc = weight_doc(0.010, 0.010)
    wdoc["delay_jumps"] = {
        "jump_1cm": {"progress_at_0p5s": {"median": 0.9}, "time_to_fraction_s": {"63pct": {"median": 0.2}, "90pct": {"median": 0.4}},
                     "n": 128, "no_fall_rate": 1.0, "reached_fraction": {"63pct": {"rate": 1.0}},
                     "final_error_m": {"median": 0.005}, "overshoot_m": {"median": 0.002}},
        "jump_2cm": {"progress_at_0p5s": {"median": 0.9}, "time_to_fraction_s": {"63pct": {"median": 0.2}, "90pct": {"median": 0.4}},
                     "n": 128, "no_fall_rate": 1.0, "reached_fraction": {"63pct": {"rate": 1.0}},
                     "final_error_m": {"median": 0.005}, "overshoot_m": {"median": 0.002}},
    }
    wdoc["old_official"] = {"no_fall_rate": 0.98}
    wdoc["delay_demos"] = {"demo_path_2.5x": {"best_shift_s": {"median": 0.2}}}
    choice = s26.evaluate_v5_choice({"scenarios": flat}, terrain, wdoc)
    assert choice["chosen_body"] == s26.JOINT_BODY_V5 and choice["v5_goals_met"] is True
    flat_miss = {k: dict(v) for k, v in flat.items()}
    flat_miss["standing_normal"]["reached_rate"] = 0.90
    choice4 = s26.evaluate_v5_choice({"scenarios": flat_miss}, terrain, wdoc)
    assert choice4["chosen_body"] == s26.JOINT_BODY_V4
    assert "flat_reached:standing_normal" in choice4["missed_goals"]


def test_s26_every_queue_command_parses_with_box_jobs_argparse():
    raw = yaml.safe_load((_BOX / "queue_s26.yaml").read_text(encoding="utf-8"))
    parser = box_jobs.build_parser()
    for job in raw["jobs"]:
        cmd = str(job["cmd"]).replace("{max_minutes}", "87")
        argv = shlex.split(cmd)
        assert argv[:2] == ["python3", "scripts/box/box_jobs.py"], job["id"]
        parsed = parser.parse_args(argv[2:])
        assert callable(getattr(parsed, "func", None)), job["id"]


def test_s26_drawer_command_and_camera_check_parse_with_real_argparse(tmp_path):
    script = _REPO / "scripts" / "box_g" / "run_skill_demos.py"
    argv = [
        sys.executable, str(script), "--skill", "drawer", "--body", "go2_arx5_joint_body_v5",
        "--checkpoint", "/workspace/ckpt.pt", "--episodes", "20", "--seed-list", "variant_pick",
        "--variant", "teacher_path", "--out", str(tmp_path / "drawer.hdf5"),
        "--device", "cuda:0", "--dry-run",
    ]
    proc = subprocess.run(argv, cwd=str(_REPO), capture_output=True, text=True, timeout=120,
                          env={**os.environ, "PYTHONPATH": str(_REPO)}, check=False)
    assert proc.returncode == 0, proc.stderr[-1000:]
    # Real command of camera_check (fails until the file exists); empty runs give NOT RUN, exit 0.
    camera_path = _REPO / "policy" / "manipulation" / "eval" / "camera_check.py"
    assert camera_path.is_file(), "policy/manipulation/eval/camera_check.py missing"
    empty_runs = tmp_path / "runs"
    empty_runs.mkdir()
    cam = subprocess.run(
        [sys.executable, "-m", "policy.manipulation.eval.camera_check",
         "--runs", str(empty_runs), "--out", str(tmp_path / "camera_out"),
         "--bodies", "go2_arx5_joint_body_v5,go2_arx5_separate_body_practice"],
        cwd=str(_REPO), capture_output=True, text=True, timeout=120,
        env={**os.environ, "PYTHONPATH": str(_REPO)}, check=False,
    )
    assert cam.returncode == 0, cam.stderr[-1000:]


# ---- rework 2: inner commands, J0 parts, J3 deferral, fallback, J7, package/provision --------

_SCRIPT_MODULES: dict[str, object] = {}


def _load_script(rel: str):
    if rel not in _SCRIPT_MODULES:
        path = _REPO / rel
        name = "_s26_test_" + rel.replace("/", "_").replace(".", "_")
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        _SCRIPT_MODULES[rel] = module
    return _SCRIPT_MODULES[rel]


def _body_common_module():
    path = _REPO / "policy" / "locomotion" / "eval" / "body_common.py"
    name = "_s26_test_body_common"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def _write_zip(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("archive/data.pkl", b"torch-zip")
    path.write_bytes(buf.getvalue())
    return path


def _checkpoint_allowed(host: Path, *, work: Path, data: Path) -> bool:
    shipped = {
        (data / rel).resolve()
        for rel in (s26.V4_CKPT_REL, s26.CLEAN_INIT_REL, s26.S25_SEPARATE_CKPT_REL,
                    s26.DRAWER_TEACHER_REL)
    }
    if host.resolve() in shipped:
        return host.is_file()
    try:
        rel = host.resolve().relative_to((work / "runs").resolve())
    except ValueError:
        return False
    parts = rel.parts
    return bool(len(parts) == 3 and parts[0] in ("J2", "J2b") and parts[1] == "train"
                and parts[2].startswith("model_") and parts[2].endswith(".pt") and host.is_file())


def _validate_inner_command(script_rel: str, argv: list[str], *, data: Path, work: Path) -> None:
    """Parse one inner command with the real parser and check configs, bodies, names, checkpoints."""
    for i, token in enumerate(argv[:-1]):
        if token in ("--checkpoint", "--init", "--resume"):
            raw = argv[i + 1]
            if token == "--checkpoint" and "=" in raw:
                raw = raw.split("=", 1)[1]
            host = box_jobs.to_host(raw, data)
            assert _checkpoint_allowed(host, work=work, data=data), (script_rel, token, argv[i + 1])
    config_values = [argv[i + 1] for i, t in enumerate(argv[:-1]) if t == "--config"]
    if script_rel == "__camera_check__":
        camera = _load_script("policy/manipulation/eval/camera_check.py")
        args = camera.build_parser().parse_args(argv)
        for body in args.bodies.split(","):
            _body_common_module().load_card(body)
        return
    mod = _load_script(script_rel)
    args = mod.build_parser().parse_args(argv)
    name = Path(script_rel).name
    if config_values:
        assert name == "train_whole_body.py", (script_rel, config_values)
        for value in config_values:
            cfg = mod.load_training_config(value)
            task_cfg = cfg.get("task_config")
            assert task_cfg and (
                _REPO / "policy/locomotion/tasks/whole_body_v1/configs" / f"{task_cfg}.yaml"
            ).is_file(), (value, task_cfg)
    if name == "train_whole_body.py":
        cfg = mod.load_training_config(args.config)
        assert cfg["task_config"]
        return
    body_arg = getattr(args, "body", None)
    if body_arg:
        bodies = [body_arg] if isinstance(body_arg, str) else list(body_arg)
        for body in bodies:
            _body_common_module().load_card(body)
    if name == "body_test.py":
        body_cfg = yaml.safe_load(
            (_REPO / "policy/locomotion/eval/configs/body_test.yaml").read_text(encoding="utf-8"))
        names = {str(s["name"]) for s in body_cfg["scenarios"]}
        if getattr(args, "scenarios", None):
            requested = [s.strip() for s in str(args.scenarios).split(",") if s.strip()]
            assert set(requested) <= names, (requested, names)
        return
    if name == "body_videos.py":
        body_cfg = yaml.safe_load(
            (_REPO / "policy/locomotion/eval/configs/body_test.yaml").read_text(encoding="utf-8"))
        names = set(body_cfg.get("video_scenarios") or [])
        if args.scenarios:
            requested = [s.strip() for s in str(args.scenarios).split(",") if s.strip()]
            assert set(requested) <= names, (requested, names)
        return
    if name == "terrain_test.py":
        terrain_cfg = yaml.safe_load(
            (_REPO / "policy/locomotion/eval/configs/terrain_test.yaml").read_text(encoding="utf-8"))
        names = {str(c["name"]) for c in terrain_cfg["cells"]}
        requested = [c.strip() for c in str(args.cells).split(",") if c.strip()] if args.cells else []
        assert set(requested) <= names, (requested, names)
        return
    if name == "run_skill_demos.py":
        skill = str(args.skill)
        if skill == "drawer":
            variants = list(mod._drawer_variants())
        else:
            variants = list(mod.expert_mod.load_variants(skill))
        assert variants, skill
        assert str(args.variant) in variants, (skill, args.variant, variants)
        assert mod.scenes.seed_list(str(args.seed_list)), args.seed_list
        return


def _collect_s26_dryrun_commands(tmp_path: Path):
    work = tmp_path / "work"
    data = tmp_path / "data"
    (work / "results").mkdir(parents=True)
    for rel in (s26.V4_CKPT_REL, s26.CLEAN_INIT_REL, s26.S25_SEPARATE_CKPT_REL,
                s26.DRAWER_TEACHER_REL):
        _write_zip(data / rel)
    j2_ckpt = _write_zip(work / "runs" / "J2" / "train" / "model_100.pt")
    (work / "results" / "J2.json").write_text(json.dumps({
        "job": "J2", "status": "OK", "last_checkpoint": str(j2_ckpt)}), encoding="utf-8")
    (work / "results" / "J0.json").write_text(json.dumps({
        "job": "J0", "status": "OK", "ok": True, "queue_ok": True}), encoding="utf-8")
    (work / "results" / "J0b.json").write_text(json.dumps({
        "job": "J0b", "status": "OK", "ok": True, "num_envs": 4096}), encoding="utf-8")
    (work / "results" / "body_choice.json").write_text(json.dumps({
        "chosen_body": s26.JOINT_BODY_V5, "chosen_checkpoint": "from_jobs:J2"}), encoding="utf-8")
    (work / "results" / "estimator_choice.json").write_text(
        json.dumps({"estimator": "on"}), encoding="utf-8")
    raw = yaml.safe_load((_BOX / "queue_s26.yaml").read_text(encoding="utf-8"))
    env = {**os.environ, "PYTHONPATH": str(_REPO)}
    commands: list[tuple[str, list[str]]] = []
    out_dir = tmp_path / "out"
    out_dir.mkdir()

    def collect(block: str) -> None:
        for line in block.splitlines():
            if line.startswith("[dry-run] camera check: "):
                argv = shlex.split(line.split(": ", 1)[1])
                assert argv[1:3] == ["-m", "policy.manipulation.eval.camera_check"]
                commands.append(("__camera_check__", argv[3:]))
            elif line.startswith("[dry-run] ") and "kit_retry.sh -- " in line:
                payload = line.split(": ", 1)[1]
                inner = shlex.split(payload)[-1]
                tokens = shlex.split(inner)
                retry_i = next(i for i, tok in enumerate(tokens) if tok.endswith("kit_retry.sh"))
                launch = tokens[tokens.index("--", retry_i) + 1:]
                assert "-p" in launch[:3], launch[:4]
                pi = launch.index("-p")
                script_rel = launch[pi + 1]
                assert (_REPO / script_rel).is_file(), script_rel
                commands.append((script_rel, launch[pi + 2:]))

    for job in raw["jobs"]:
        cmd = str(job["cmd"])
        for key, value in (("{work_dir}", str(work)), ("{result}", str(out_dir / f"{job['id']}.json")),
                           ("{job_id}", job["id"]), ("{max_minutes}", "87")):
            cmd = cmd.replace(key, value)
        argv = shlex.split(cmd)
        assert argv[:2] == ["python3", "scripts/box/box_jobs.py"], job["id"]
        proc = subprocess.run(
            [sys.executable, str(_REPO / "scripts/box/box_jobs.py"), *argv[2:], "--dry-run"],
            cwd=str(_REPO), capture_output=True, text=True, timeout=180, env=env, check=False)
        assert proc.returncode == 0, (job["id"], proc.stderr[-2000:])
        collect(proc.stdout)
        for line in proc.stdout.splitlines():
            if line.startswith("[dry-run] second lane J2b: "):
                j2b = shlex.split(line.split(": ", 1)[1])
                assert Path(j2b[1]).name == "box_jobs.py", j2b[:2]
                j2b_args = list(j2b[2:])
                j2b_args[j2b_args.index("--result") + 1] = str(out_dir / "J2b.json")
                proc2 = subprocess.run(
                    [sys.executable, str(_REPO / "scripts/box/box_jobs.py"), *j2b_args, "--dry-run"],
                    cwd=str(_REPO), capture_output=True, text=True, timeout=180, env=env, check=False)
                assert proc2.returncode == 0, (j2b_args, proc2.stderr[-2000:])
                collect(proc2.stdout)
    return work, data, commands


def test_s26_inner_commands_parse_configs_bodies_names_and_checkpoints(tmp_path):
    work, data, commands = _collect_s26_dryrun_commands(tmp_path)
    names = set()
    train_v5 = None
    for script_rel, argv in commands:
        _validate_inner_command(script_rel, argv, data=data, work=work)
        names.add(Path(script_rel).name if script_rel != "__camera_check__" else "camera_check")
        if script_rel.endswith("train_whole_body.py") and "joint_body_v5" in argv:
            train_v5 = argv
    assert {
        "train_whole_body.py", "body_test.py", "terrain_test.py", "weight_delay_test.py",
        "body_videos.py", "jump_video.py", "run_skill_demos.py",
        "drawer_lidar_check.py", "drawer_teacher_path.py", "camera_check",
    } <= names, names
    assert any(script.endswith("weight_delay_test.py") and "--smoke" in argv
               for script, argv in commands)
    skill_smokes = [argv for script, argv in commands
                    if script.endswith("run_skill_demos.py") and "--max-steps" in argv]
    assert len(skill_smokes) == 4
    pairs = {(argv[argv.index("--skill") + 1], argv[argv.index("--body") + 1]) for argv in skill_smokes}
    assert pairs == {
        ("floor_pick", s26.JOINT_BODY_V5),
        ("counter_pick", s26.SEPARATE_BODY_V2),
        ("pick_place", s26.JOINT_BODY_V5),
        ("drawer", s26.SEPARATE_BODY_V2),
    }
    for argv in skill_smokes:
        assert argv[argv.index("--episodes") + 1] == "2"
        assert argv[argv.index("--max-steps") + 1] == "120"
        assert argv[argv.index("--weight-estimator") + 1] == "on"
        assert argv[argv.index("--command-guard") + 1] == "on"
    drawer_smoke = next(argv for argv in skill_smokes if "drawer" in argv)
    assert drawer_smoke[drawer_smoke.index("--variant") + 1] == "script"
    sep_trains = [argv for script, argv in commands
                  if script.endswith("train_whole_body.py")
                  and argv[argv.index("--config") + 1] == s26.SEPARATE_CONFIG_V2]
    assert any(argv[argv.index("--max-minutes") + 1] == "0.5" for argv in sep_trains)
    cam = next(argv for script, argv in commands if script == "__camera_check__")
    assert any("skill_smoke" in tok for tok in cam)
    assert any(script.endswith("run_skill_demos.py") and "drawer" in argv
               and "teacher_path" in argv for script, argv in commands)
    j3b_terrain = [argv for script, argv in commands
                   if script.endswith("terrain_test.py") and "2.5" in argv]
    assert j3b_terrain, "J3b 2.5x command missing"
    assert all("--resume" in argv for argv in j3b_terrain)
    assert train_v5 is not None
    # This is the bug rework 2 item 1: the card name is not a training config name.
    bad = list(train_v5)
    bad[bad.index("--config") + 1] = s26.JOINT_BODY_V5
    with pytest.raises(FileNotFoundError):
        _validate_inner_command(
            "policy/locomotion/plugins/jeplo_lab3/rl/train_whole_body.py", bad,
            data=data, work=work)


def _complete_parts(parts: dict | None = None) -> dict:
    base = {
        "drawer_lidar": {"ok": True}, "drawer_teacher": {"ok": True},
        "weight_delay": {"ok": True, "smoke": True}, "video": {"ok": True},
        "skills": {"ok": True, "results": []}, "smoke_separate": {"ok": True},
        "camera_check": {"ok": True}, "crash": {"ok": True},
        "speed": {"ok": True, "updates_per_hour": 400.0, "num_envs": 4096,
                  "lowered": False, "speed": {}},
    }
    base.update(parts or {})
    return base


def test_s26_j0_nonblocking_part_failure_keeps_j0_ok_for_j1_j3(tmp_path, monkeypatch):
    work = tmp_path / "work"
    data = tmp_path / "data"
    runs = work / "runs" / "J0b"
    runs.mkdir(parents=True)
    (runs / "parts.json").write_text(
        json.dumps({"parts": _complete_parts({"weight_delay": {"ok": False}})}), encoding="utf-8")
    monkeypatch.setattr(box_jobs, "_run_weight_delay", lambda *a, **k: (1, runs / "weight_delay"))
    args = box_jobs.build_parser().parse_args([
        "setup_proof_s26", "--work-dir", str(work), "--data-dir", str(data),
        "--result", str(work / "results" / "J0b.json"), "--job-id", "J0b", "--phase", "rest",
    ])
    assert box_jobs.cmd_setup_proof_s26(args) == 0
    doc = json.loads((work / "results" / "J0b.json").read_text(encoding="utf-8"))
    assert doc["status"] == "OK" and doc["parts_ok"]["weight_delay"] is False
    assert doc["nonblocking_failures"] == ["weight_delay"]
    assert doc["blocking_parts"] == [] and doc.get("num_envs") == 4096
    assert "upload_check" not in doc


def test_s26_j0_proof_runs_only_blocking_parts(tmp_path):
    work = tmp_path / "work"
    data = tmp_path / "data"
    args = box_jobs.build_parser().parse_args([
        "setup_proof_s26", "--work-dir", str(work), "--data-dir", str(data),
        "--result", str(work / "results" / "J0.json"), "--job-id", "J0", "--phase", "proof",
        "--dry-run",
    ])
    import contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        assert box_jobs.cmd_setup_proof_s26(args) == 0
    out = buf.getvalue()
    assert "smoke_v5" in out and "body_test" in out
    assert "weight_delay" not in out and "drawer" not in out and "speed" not in out


def test_s26_weight_smoke_complete_helper_requires_smoke_and_all_checks():
    body = s26.JOINT_BODY_V5
    doc = {
        "script": "weight_delay_test", "status": "SMOKE", "body": body,
        "weight_cells": {"smoke": {}}, "delay_jumps": {"smoke": {}},
        "delay_demos": {"smoke": {}}, "old_official": {"n": 8},
    }
    assert box_jobs._weight_delay_smoke_complete(doc, body) is True
    assert box_jobs._weight_delay_smoke_complete({**doc, "status": "MEASURED"}, body) is False
    assert box_jobs._weight_delay_smoke_complete({**doc, "old_official": {}}, body) is False
    assert box_jobs._weight_delay_complete(doc, body) is False


def test_s26_j0b_skill_smokes_write_ok_tail_bbox_to_j0_json(tmp_path, monkeypatch):
    work = tmp_path / "work"
    data = tmp_path / "data"
    data.mkdir()
    runs = work / "runs" / "J0b"
    runs.mkdir(parents=True)
    (work / "results").mkdir(parents=True)
    j0_path = work / "results" / "J0.json"
    j0_path.write_text(json.dumps({
        "job": "J0", "status": "OK", "ok": True, "queue_ok": True,
        "upload_check": "results/J0_probe.txt"}), encoding="utf-8")
    parts = _complete_parts({
        "skills": {"ok": False}, "smoke_separate": {"ok": False},
        "camera_check": {"ok": False}})
    (runs / "parts.json").write_text(json.dumps({"parts": parts}), encoding="utf-8")
    calls = []

    def fake_demo(args, work_, data_, logs, job_id, out_host, **kw):
        calls.append(kw)
        out_host.parent.mkdir(parents=True, exist_ok=True)
        summary_path = out_host.with_suffix(".summary.json")
        log_path = logs / f"fake_skill_{len(calls)}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        failed = kw["skill"] == "counter_pick"
        summary = {
            "skill": kw["skill"], "body": kw["body"], "variant": kw["variant"],
            "status": "FAILED" if failed else "OK",
            "episodes": [{"success": False}, {"success": False}],
            "object_bbox": {"ok": not failed, "object": "x", "local_size": [1, 2, 3]},
        }
        summary_path.write_text(json.dumps(summary), encoding="utf-8")
        log_path.write_text("line 1\nlast error line: boom\n", encoding="utf-8")
        return {"ran": True, "rc": 0, "successes": 0, "log": str(log_path)}

    monkeypatch.setattr(box_jobs, "_skill_demo_one", fake_demo)
    monkeypatch.setattr(box_jobs, "run_inner", lambda *a, **k: (0, "separate smoke ok"))
    cam_calls = []

    def fake_cam(args, work_, logs, job_id, runs_dirs, cam_dir, bodies):
        cam_calls.append(list(runs_dirs))
        cam_dir.mkdir(parents=True, exist_ok=True)
        (cam_dir / "camera_check.json").write_text(json.dumps({
            "table": {s26.JOINT_BODY_V5: {"floor_pick": {"episodes": 2}}}}), encoding="utf-8")
        return {"rc": 0, "ran": True}

    monkeypatch.setattr(box_jobs, "_run_camera_check_s26", fake_cam)
    args = box_jobs.build_parser().parse_args([
        "setup_proof_s26", "--work-dir", str(work), "--data-dir", str(data),
        "--result", str(work / "results" / "J0b.json"), "--job-id", "J0b",
        "--phase", "rest", "--skill-smoke-episodes", "2", "--skill-smoke-steps", "120",
    ])
    assert box_jobs.cmd_setup_proof_s26(args) == 0
    doc = json.loads(j0_path.read_text(encoding="utf-8"))
    assert doc["queue_ok"] is True and doc["upload_check"] == "results/J0_probe.txt"
    smokes = doc["skill_smokes"]
    assert len(smokes) == 4
    by = {(e["skill"], e["body"]): e for e in smokes}
    assert set(by) == {
        ("floor_pick", s26.JOINT_BODY_V5), ("counter_pick", s26.SEPARATE_BODY_V2),
        ("pick_place", s26.JOINT_BODY_V5), ("drawer", s26.SEPARATE_BODY_V2),
    }
    good = by[("floor_pick", s26.JOINT_BODY_V5)]
    assert good["ok"] is True and good["object_bbox"]["ok"] is True
    assert good["error_tail"] == "" and good["max_steps"] == 120 and good["episodes"] == 2
    bad = by[("counter_pick", s26.SEPARATE_BODY_V2)]
    assert bad["ok"] is False and bad["object_bbox"]["ok"] is False
    assert "last error line: boom" in bad["error_tail"]
    assert by[("drawer", s26.SEPARATE_BODY_V2)]["variant"] == "script"
    assert doc["separate_training_smoke"]["ok"] is True
    assert doc["j0b_parts_ok"]["skills"] is False
    assert doc["j0b_nonblocking_failures"] == ["skills"]
    assert cam_calls and "skill_smoke" in str(cam_calls[0])
    assert calls and all(k["weight_estimator"] == "on" and k["command_guard"] == "on"
                         for k in calls)
    j0b_doc = json.loads((work / "results" / "J0b.json").read_text(encoding="utf-8"))
    assert j0b_doc["skill_smokes"] == smokes


def test_s26_j7_missing_camera_check_still_records_videos(tmp_path, monkeypatch):
    work = tmp_path / "work"
    data = tmp_path / "data"
    (work / "results").mkdir(parents=True)
    ckpt = _write_zip(work / "runs" / "J2" / "train" / "model_100.pt")
    (work / "results" / "J2.json").write_text(json.dumps({"last_checkpoint": str(ckpt)}),
                                              encoding="utf-8")
    (work / "results" / "body_choice.json").write_text(json.dumps({
        "chosen_body": s26.JOINT_BODY_V5, "chosen_checkpoint": "from_jobs:J2"}), encoding="utf-8")
    (work / "results" / "J4.json").write_text(json.dumps({
        "body": s26.JOINT_BODY_V5,
        "skills": {"floor_pick": {"body": s26.JOINT_BODY_V5, "best_variant": "deep",
                                  "counted": {"videos": []}}}}), encoding="utf-8")
    (work / "results" / "J6.json").write_text(json.dumps({
        "body": s26.SEPARATE_BODY_V2,
        "skills": {"floor_pick": {"body": s26.SEPARATE_BODY_V2, "best_variant": "shallow",
                                  "counted": {"videos": []}}}}), encoding="utf-8")
    (work / "results" / "estimator_choice.json").write_text(
        json.dumps({"estimator": "off"}), encoding="utf-8")
    fake_repo = tmp_path / "repo"
    fake_repo.mkdir()
    monkeypatch.setattr(box_jobs, "_REPO_ROOT", fake_repo)
    monkeypatch.setattr(box_jobs, "_lane_b_checkpoint_info", lambda w, d: {
        "container": "/workspace/sep.pt", "host": str(data / "s25" / "v5.pt"),
        "source": "s25_separate_fallback", "note": "test"})
    monkeypatch.setattr(box_jobs, "_skill_demo_one", lambda *a, **k: {
        "videos": ["/tmp/fake_pick.mp4"], "ran": True, "rc": 0})
    monkeypatch.setattr(box_jobs, "_run_jump_video_s26", lambda *a, **k: {
        "kind": "jump_2cm", "body": a[6], "ok": True, "videos": [str(tmp_path / "jump.mp4")]})
    args = box_jobs.build_parser().parse_args([
        "j7_s26", "--work-dir", str(work), "--data-dir", str(data),
        "--result", str(work / "results" / "J7.json"), "--job-id", "J7",
        "--body-choice", "results/body_choice.json",
        "--separate-body", s26.SEPARATE_BODY_V2,
    ])
    assert box_jobs.cmd_j7_s26(args) == 1
    doc = json.loads((work / "results" / "J7.json").read_text(encoding="utf-8"))
    assert doc["videos"] and len(doc["extra_videos"]) == 4
    assert doc["camera_check"]["module_exists"] is False
    assert doc["camera_check"]["rc"] == 127


def test_s26_separate_fallback_is_s25_checkpoint_labelled(tmp_path):
    work = tmp_path / "work"
    data = tmp_path / "data"
    work.mkdir()
    s25 = _write_zip(data / s26.S25_SEPARATE_CKPT_REL)
    info = box_jobs._lane_b_checkpoint_info(work, data)
    assert info is not None and info["source"] == "s25_separate_fallback"
    assert Path(info["host"]) == s25 and info["updates"] == 322
    assert "trained without the v2 height weight" in info["note"]
    assert info["container"].endswith(s26.S25_SEPARATE_CKPT_REL)


def test_s26_j3_defers_2p5x_and_j3b_runs_it(tmp_path, monkeypatch):
    work = tmp_path / "work"
    data = tmp_path / "data"
    (work / "results").mkdir(parents=True)
    ckpt = _write_zip(work / "runs" / "J2" / "train" / "model_100.pt")
    (work / "results" / "J2.json").write_text(json.dumps({"last_checkpoint": str(ckpt)}),
                                              encoding="utf-8")
    body = s26.JOINT_BODY_V5
    required_scen = box_jobs._body_test_required_scenarios()
    required_cells = box_jobs._terrain_required_cells()
    calls: list[tuple] = []

    def fake_body(args, work, data, logs, job_id, out_dir, bodies, checkpoints, **kw):
        out_dir.mkdir(parents=True, exist_ok=True)
        scenarios = {n: {"reached_rate": 0.99, "no_fall_rate": 0.99,
                         "hand_position_error_m": {"median": 0.01},
                         "hand_orientation_error_deg": {"median": 1.0}}
                     for n in required_scen}
        (out_dir / f"body_test_{body}.json").write_text(json.dumps({
            "status": "MEASURED", "bodies": {body: {"scenarios": scenarios}}}), encoding="utf-8")
        calls.append(("body", job_id))
        return 0, out_dir

    def fake_terrain(args, work, data, logs, job_id, out_dir, bodies, checkpoints, **kw):
        cells = kw.get("cells")
        names = [c.strip() for c in cells.split(",")] if cells else list(required_cells)
        out_dir.mkdir(parents=True, exist_ok=True)
        cell_docs = {n: {"success_rate": 0.99, "no_fall_rate": 0.99,
                         "speed_on_steps": {"median_all_mps": 0.5, "median_mps": 0.5}}
                     for n in names}
        (out_dir / f"terrain_test_{body}.json").write_text(json.dumps({
            "status": "MEASURED", "bodies": {body: {"cells": cell_docs}}}), encoding="utf-8")
        calls.append(("terrain", job_id, kw.get("time_multiplier")))
        return 0, out_dir

    def fake_weight(args, work, data, logs, job_id, out_dir, bodies, checkpoints, **kw):
        out_dir.mkdir(parents=True, exist_ok=True)
        cells = {}
        for family in s26.WEIGHT_FAMILIES:
            for mode in ("off", "on"):
                cells[f"weight_{family}_0.6kg_est_{mode}"] = {
                    "drop_after_2s_m": {"median": 0.01},
                    "release_jump_up_m": {"median": 0.002},
                    "no_fall_rate": 1.0, "estimator_called": True,
                }
        (out_dir / f"weight_delay_test_{body}.json").write_text(json.dumps({
            "script": "weight_delay_test", "status": "MEASURED", "body": body,
            "weight_cells": cells, "delay_jumps": {},
            "old_official": {"no_fall_rate": 0.98}, "delay_demos": {}}), encoding="utf-8")
        calls.append(("weight", job_id))
        return 0, out_dir

    monkeypatch.setattr(box_jobs, "_run_body_test", fake_body)
    monkeypatch.setattr(box_jobs, "_run_terrain_test", fake_terrain)
    monkeypatch.setattr(box_jobs, "_run_weight_delay", fake_weight)
    args = box_jobs.build_parser().parse_args([
        "j3_s26", "--work-dir", str(work), "--data-dir", str(data),
        "--result", str(work / "results" / "J3.json"), "--job-id", "J3",
    ])
    assert box_jobs.cmd_j3_s26(args) == 0
    doc = json.loads((work / "results" / "J3.json").read_text(encoding="utf-8"))
    assert doc["status"] == "OK"
    assert doc["terrain_2p5x_skipped"] is True and doc["terrain_2p5x_deferred_to"] == "J3b"
    assert "J3b" in doc["terrain_2p5x_deferred_reason"]
    assert not any(c[0] == "terrain" and c[2] == 2.5 for c in calls)
    assert (work / "results" / "body_choice.json").is_file()
    calls.clear()
    # A partial J3b result keeps the cells that already finished when the rest fails.
    partial_dir = work / "runs" / "J3b_keep" / "terrain_test_2p5x"
    partial_dir.mkdir(parents=True)
    partial_cells = {"stairs_15_up": {"success_rate": 0.99, "no_fall_rate": 0.99}}
    partial_doc = {"status": "MEASURED", "bodies": {body: {"cells": partial_cells}}}
    (partial_dir / f"terrain_test_{body}.json").write_text(
        json.dumps(partial_doc), encoding="utf-8")

    def fake_terrain_keep(args, work, data, logs, job_id, out_dir, bodies, checkpoints, **kw):
        calls.append(("terrain", job_id, kw.get("time_multiplier")))
        assert (out_dir / f"terrain_test_{body}.json").is_file()
        return 1, out_dir

    monkeypatch.setattr(box_jobs, "_run_terrain_test", fake_terrain_keep)
    args_keep = box_jobs.build_parser().parse_args([
        "j3_s26", "--work-dir", str(work), "--data-dir", str(data),
        "--result", str(work / "results" / "J3b_keep.json"), "--job-id", "J3b_keep",
        "--only-2p5x",
    ])
    assert box_jobs.cmd_j3_s26(args_keep) == 1
    keep_doc = json.loads((work / "results" / "J3b_keep.json").read_text(encoding="utf-8"))
    assert keep_doc["terrain_2p5x_ok"] is False
    assert "stairs_15_up" in keep_doc["terrain_2p5x"][body]["cells"]
    monkeypatch.setattr(box_jobs, "_run_terrain_test", fake_terrain)
    calls.clear()
    args_b = box_jobs.build_parser().parse_args([
        "j3_s26", "--work-dir", str(work), "--data-dir", str(data),
        "--result", str(work / "results" / "J3b.json"), "--job-id", "J3b", "--only-2p5x",
    ])
    assert box_jobs.cmd_j3_s26(args_b) == 0
    docb = json.loads((work / "results" / "J3b.json").read_text(encoding="utf-8"))
    assert docb["status"] == "OK" and docb["terrain_2p5x_ok"] is True and docb["only_2p5x"] is True
    assert not any(c[0] in ("body", "weight") for c in calls)
    assert any(c[0] == "terrain" and c[2] == 2.5 for c in calls)


def test_s26_j0b_camera_check_requires_episode(tmp_path, monkeypatch):
    def run_rest(work_name: str, write_doc: bool):
        work = tmp_path / work_name / "work"
        data = tmp_path / work_name / "data"
        data.mkdir(parents=True)
        runs = work / "runs" / "J0b"
        runs.mkdir(parents=True)
        parts = _complete_parts({"camera_check": {"ok": False}})
        (runs / "parts.json").write_text(json.dumps({"parts": parts}), encoding="utf-8")
        cam_dir = runs / "camera_check"

        def fake_cam(args, work_, logs, job_id, runs_dirs, out_dir, bodies):
            out_dir.mkdir(parents=True, exist_ok=True)
            if write_doc:
                doc = {"table": {s26.JOINT_BODY_V5: {"floor_pick": {"episodes": 2}}}}
                (out_dir / "camera_check.json").write_text(json.dumps(doc), encoding="utf-8")
            return {"rc": 0, "ran": True}

        monkeypatch.setattr(box_jobs, "_run_camera_check_s26", fake_cam)
        args = box_jobs.build_parser().parse_args([
            "setup_proof_s26", "--work-dir", str(work), "--data-dir", str(data),
            "--result", str(work / "results" / "J0b.json"), "--job-id", "J0b",
            "--phase", "rest",
        ])
        assert box_jobs.cmd_setup_proof_s26(args) == 0
        return json.loads((work / "results" / "J0b.json").read_text(encoding="utf-8"))

    empty = run_rest("empty", False)
    assert empty["parts_ok"]["camera_check"] is False
    assert empty["camera_check"]["status"] == "NOT RUN"
    assert empty["camera_check"]["episodes_read"] == 0
    assert "camera_check" in empty["nonblocking_failures"]
    ok_doc = run_rest("ok", True)
    assert ok_doc["parts_ok"]["camera_check"] is True
    assert ok_doc["camera_check"]["status"] == "OK"
    assert ok_doc["camera_check"]["episodes_read"] == 2


def test_s26_skill_reuse_checks_seed_list_checkpoint_and_hdf5(tmp_path, monkeypatch):
    work = tmp_path / "work"
    data = tmp_path / "data"
    data.mkdir()
    logs = work / "logs"
    out_host = work / "out" / "floor.hdf5"
    out_host.parent.mkdir(parents=True)
    summary_path = out_host.with_suffix(".summary.json")
    base_summary = {
        "skill": "floor_pick", "body": s26.JOINT_BODY_V5, "variant": "nominal",
        "weight_estimator": "on", "command_guard": "on",
        "seed_list": "variant_pick", "checkpoint": "/workspace/v4.pt",
        "episodes": [{"success": True}, {"success": False}],
    }
    calls = []
    monkeypatch.setattr(box_jobs, "run_inner", lambda *a, **k: (calls.append(a), (0, ""))[1])
    args = box_jobs.build_parser().parse_args(["skill_s26", "--work-dir", str(work),
                                               "--data-dir", str(data)])
    kwargs = dict(skill="floor_pick", variant="nominal", body=s26.JOINT_BODY_V5,
                  checkpoint="/workspace/v4.pt", episodes=2, seed_list="variant_pick",
                  weight_estimator="on", command_guard="on")

    def write_summary(extra=None):
        doc = {**base_summary, **(extra or {})}
        summary_path.write_text(json.dumps(doc), encoding="utf-8")

    write_summary()
    # Seed list mismatch, checkpoint mismatch and missing HDF5 with a success all prevent reuse.
    for extra in ({"seed_list": "counted"}, {"checkpoint": "/workspace/other.pt"}, None):
        write_summary(extra)
        calls.clear()
        if out_host.exists():
            out_host.unlink()
        res = box_jobs._skill_demo_one(args, work, data, logs, "J4", out_host, **kwargs)
        assert res.get("reused") is not True and calls
    write_summary()
    out_host.write_bytes(b"hdf5")
    calls.clear()
    res = box_jobs._skill_demo_one(args, work, data, logs, "J4", out_host, **kwargs)
    assert res["reused"] is True and not calls


def test_s26_j2_num_envs_fallback_when_j0b_missing(tmp_path, monkeypatch):
    work = tmp_path / "work"
    data = tmp_path / "data"
    (work / "results").mkdir(parents=True)
    data.mkdir()
    inner_calls = []
    monkeypatch.setattr(box_jobs, "run_inner",
                        lambda label, inner, log, **kw: (inner_calls.append(inner), (0, ""))[1])

    def run_j2():
        args = box_jobs.build_parser().parse_args([
            "train_s26", "--work-dir", str(work), "--data-dir", str(data),
            "--result", str(work / "results" / "J2.json"), "--job-id", "J2",
            "--seed", "data:s25/checkpoints/go2_arx5_joint_body_v4_candidate/checkpoint/model_8554.pt",
            "--num-envs-from", "results/J0b.json:num_envs",
            "--max-minutes", "10", "--dry-run",
        ])
        assert box_jobs.cmd_train_s26(args) == 0
        return json.loads((work / "results" / "J2.json").read_text(encoding="utf-8"))

    doc = run_j2()
    assert doc["num_envs"] == 4096
    assert "unreadable" in doc["num_envs_from_fallback_reason"]
    assert any("--num-envs 4096" in inner for inner in inner_calls)
    (work / "results" / "J0b.json").write_text(json.dumps({
        "job": "J0b", "status": "OK", "num_envs": 3072}), encoding="utf-8")
    inner_calls.clear()
    doc2 = run_j2()
    assert doc2["num_envs"] == 3072 and doc2["num_envs_from_fallback_reason"] == ""
    assert any("--num-envs 3072" in inner for inner in inner_calls)


@pytest.mark.parametrize("scenario", [
    {"j0b_crash": True}, {"j0b_timeout": True}, {"j0b_no_result": True},
])
def test_s26_dryrun_j0b_failure_does_not_stop_j2_to_j7(tmp_path, scenario):
    work = _setup(tmp_path, **scenario)
    queue = _fake_queue(tmp_path, retries_override={"J0b": 0},
                        timeout_override={"J0b": 0.3} if scenario.get("j0b_timeout") else None)
    runner = _runner(tmp_path, queue, work_dir=work)
    assert runner.run() == 0
    assert (work / "QUEUE_DONE").is_file()
    assert runner.state["J0b"]["state"] == "failed"
    for job in ("J1", "J2", "J3", "J4", "J5", "J4b", "J6", "J7"):
        assert runner.state[job]["state"] == "done", (job, runner.state[job]["reason"])


def test_s26_package_and_provision_cover_all_s26_data_paths(tmp_path):
    repo = tmp_path / "gitrepo"
    (repo / "policy").mkdir(parents=True)
    (repo / "scripts" / "box").mkdir(parents=True)
    (repo / "scripts" / "box" / "s26_rules.py").write_text(
        (_BOX / "s26_rules.py").read_text(encoding="utf-8"), encoding="utf-8")
    (repo / "scripts" / "box" / "queue_s26.yaml").write_text(
        (_BOX / "queue_s26.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    (repo / "README.md").write_text("tiny\n", encoding="utf-8")
    git_env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@e",
               "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@e"}
    subprocess.run(["git", "init", "-q"], cwd=str(repo), check=True, env=git_env)
    subprocess.run(["git", "add", "."], cwd=str(repo), check=True, env=git_env)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=str(repo), check=True, env=git_env)
    assets = tmp_path / "assets"

    def write(path: Path, text: str) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path

    v4 = write(assets / "v4.pt", "v4")
    init = write(assets / "init.pt", "init")
    sep = write(assets / "sep.pt", "sep")
    drawer = write(assets / "drawer.pt", "drawer")
    replay = write(assets / "replay_arm.npz", "npz")
    reach = write(assets / "reachable.npz", "npz")
    pool2 = write(assets / "pool_v2.npz", "npz")
    pool3 = write(assets / "pool_v3.npz", "npz")
    usd = assets / "usd"
    write(usd / "go2_arx5.usd", "#usda 1.0\n")
    usd.mkdir(parents=True, exist_ok=True)
    write(usd / "go2_arx5.usd", "#usda 1.0\n")
    jeplo = assets / "jeplo"
    write(jeplo / "LICENSE", "GPL\n")
    write(jeplo / "training" / "lejepa" / "pyproject.toml", "name='lejepa'\n")
    write(jeplo / "training" / "go2_parkour" / "pyproject.toml", "name='parkour'\n")
    write(jeplo / "training" / "go2_parkour" / "go2_parkour" / "sensor" / "scan_mode" /
          "mid360.npy", "npy")
    write(jeplo / "training" / "rsl_rl" / "rsl_rl" / "algorithms" / "a.py", "x=1\n")
    out_tar = assets / "out" / "pkg.tar.gz"
    env_pkg = {**os.environ, "S24_REPO": str(repo)}
    proc = subprocess.run([
        "bash", str(_BOX / "package.sh"),
        "--init-ckpt", str(init), "--replay-arm", str(replay), "--reachable", str(reach),
        "--target-pool-v2", str(pool2), "--target-pool-v3", str(pool3),
        "--usd-dir", str(usd), "--jeplo-dir", str(jeplo),
        "--box-file", f"{v4}={s26.V4_CKPT_REL}",
        "--box-file", f"{sep}={s26.S25_SEPARATE_CKPT_REL}",
        "--box-file", f"{drawer}={s26.DRAWER_TEACHER_REL}",
        "--session", "s26", "--out", str(out_tar),
    ], capture_output=True, text=True, env=env_pkg, cwd=str(_REPO), check=False)
    assert proc.returncode == 0, proc.stderr[-2000:]
    missing_tar = assets / "out" / "pkg_missing.tar.gz"
    proc_missing = subprocess.run([
        "bash", str(_BOX / "package.sh"),
        "--init-ckpt", str(init), "--replay-arm", str(replay), "--reachable", str(reach),
        "--target-pool-v2", str(pool2), "--target-pool-v3", str(pool3),
        "--usd-dir", str(usd), "--jeplo-dir", str(jeplo),
        "--box-file", f"{drawer}={s26.DRAWER_TEACHER_REL}",
        "--session", "s26", "--out", str(missing_tar),
    ], capture_output=True, text=True, env=env_pkg, cwd=str(_REPO), check=False)
    assert proc_missing.returncode == 3, (proc_missing.stdout, proc_missing.stderr)
    assert "missing required box_data files" in proc_missing.stderr
    unpack = tmp_path / "unpack"
    import tarfile
    with tarfile.open(out_tar) as tf:
        tf.extractall(unpack)
        manifest = json.loads((unpack / "manifest.json").read_text(encoding="utf-8"))
    entries = {e["path"]: e for e in manifest["files"]}
    for rel in (s26.V4_CKPT_REL, s26.S25_SEPARATE_CKPT_REL, s26.DRAWER_TEACHER_REL):
        assert f"box_data/{rel}" in entries
        assert len(entries[f"box_data/{rel}"]["sha256"]) == 64
    assert "box_data/s25/checkpoints/go2_arx5_joint_body_v1_init.pt" in entries
    # Unpack the way provision.sh does: every top-level dir under box_data goes to the data root.
    provision_text = (_BOX / "provision.sh").read_text(encoding="utf-8")
    assert 'for box_dir in "$TMP/unpack/box_data"/*' in provision_text
    import shutil
    data_dst = tmp_path / "box_data_root"
    data_dst.mkdir()
    for box_dir in sorted((unpack / "box_data").iterdir()):
        if box_dir.is_dir():
            shutil.copytree(box_dir, data_dst / box_dir.name, dirs_exist_ok=True)
    raw = yaml.safe_load((_BOX / "queue_s26.yaml").read_text(encoding="utf-8"))
    data_paths = set()
    for job in raw["jobs"]:
        for token in shlex.split(str(job["cmd"])):
            if token.startswith("data:"):
                data_paths.add(token[len("data:"):])
    data_paths.update({
        s26.V4_CKPT_REL, s26.CLEAN_INIT_REL, s26.S25_SEPARATE_CKPT_REL,
        s26.DRAWER_TEACHER_REL, box_jobs.S24_REPLAY_ARM_REL,
    })
    for rel in sorted(data_paths):
        assert (data_dst / rel).is_file(), rel
    # --session s26 sets all four defaults; explicit flags override them.
    sha = "a" * 40
    dry = subprocess.run(
        ["bash", str(_BOX / "provision.sh"), "--session", "s26", "--commit", sha, "--dry-run",
         "--repo-dir", str(tmp_path / "repo"), "--data-dir", str(data_dst)],
        capture_output=True, text=True, cwd=str(_REPO), check=False)
    assert dry.returncode == 0, dry.stderr
    text = dry.stdout + dry.stderr
    assert f"s26/code/{sha}/code.tar.gz" in text
    assert "queue_s26.yaml" in text and "outputs/s26_status/queue" in text and "s26/box_a" in text
    over = subprocess.run(
        ["bash", str(_BOX / "provision.sh"), "--session", "s26", "--commit", sha, "--dry-run",
         "--repo-dir", str(tmp_path / "repo"), "--data-dir", str(data_dst),
         "--queue", "/tmp/q.yaml", "--work-dir", "/tmp/w", "--r2-prefix", "x/box_z",
         "--package-remote", "x/code/p.tar.gz"],
        capture_output=True, text=True, cwd=str(_REPO), check=False)
    assert over.returncode == 0, over.stderr
    otext = over.stdout + over.stderr
    assert "/tmp/q.yaml" in otext and "/tmp/w" in otext and "x/box_z" in otext
    assert "x/code/p.tar.gz" in otext
    bad = subprocess.run(
        ["bash", str(_BOX / "package.sh"), "--dry-run", "--box-file", f"{v4}=../evil.pt"],
        capture_output=True, text=True, cwd=str(_REPO), check=False)
    assert bad.returncode != 0
