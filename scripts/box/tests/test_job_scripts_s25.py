"""S25 queue structure, real-parser dry runs, replay-named videos and package path tests."""
from __future__ import annotations

import json
import os
import io
import shlex
import shutil
import zipfile
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest
import yaml

from scripts.box import box_jobs, queue_runner

REPO = Path(__file__).resolve().parents[3]
BOX = REPO / "scripts" / "box"
QUEUE = BOX / "queue_s25.yaml"


def _job_map() -> dict:
    spec = queue_runner.load_queue(QUEUE) if hasattr(queue_runner, "load_queue") else None
    if spec is not None:
        return {j.id: j for j in spec.jobs}
    raw = yaml.safe_load(QUEUE.read_text(encoding="utf-8"))
    return {j["id"]: j for j in raw["jobs"]}


def _run_box(argv: list[str], *, env_extra: dict | None = None) -> subprocess.CompletedProcess:
    env = {**os.environ, **(env_extra or {})}
    code = "import sys; from scripts.box import box_jobs; raise SystemExit(box_jobs.main(sys.argv[1:]))"
    return subprocess.run([sys.executable, "-c", code, *argv], capture_output=True, text=True,
                          env=env, cwd=str(REPO), check=False)


def test_queue_s25_structure_limits_conditions_and_sum(tmp_path):
    raw = yaml.safe_load(QUEUE.read_text(encoding="utf-8"))
    jobs = {j["id"]: j for j in raw["jobs"]}
    assert list(jobs) == ["J0", "J1", "J2", "J3a", "J3h", "J3c", "J4", "J5", "J3b", "J6", "J7", "J8"]
    assert raw["start_deadline_box_hour"] == 8.1
    assert raw["stop_all_box_hour"] == 8.2
    assert raw["sync"]["r2_prefix"] == "s25/box_a"
    assert sum(j["timeout_s"] for j in raw["jobs"] if j["id"] != "J3b") == int(7.5 * 3600)
    expected_limits = {"J0": 2880, "J1": 2160, "J2": 1440, "J3a": 4140, "J3h": 900,
                       "J3c": 3600, "J4": 3600, "J5": 1080, "J6": 2160, "J7": 1440,
                       "J8": 3600, "J3b": 3600}
    for name, seconds in expected_limits.items():
        assert jobs[name]["timeout_s"] == seconds, name
    assert jobs["J1"]["when"] == "results/J0.json:queue_ok == true"
    assert jobs["J3a"]["when"] == "results/J0.json:queue_ok == true"
    assert jobs["J3a"]["needs_finished"] == ["J2"]
    assert "--second-lane" in jobs["J3a"]["cmd"]
    assert "data:s24/checkpoints/go2_arx5_joint_body_v3_partial/checkpoint/model_7731.pt" in jobs["J3a"]["cmd"]
    assert jobs["J3h"]["needs_finished"] == ["J3a"]
    assert jobs["J3c"]["needs_finished"] == ["J3h"]
    assert "config-from results/J3h.json:config" in jobs["J3c"]["cmd"]
    assert "from-job J3a" in jobs["J3c"]["cmd"]
    assert jobs["J4"]["needs_finished"] == ["J3c"]
    assert jobs["J5"]["needs_finished"] == ["J4"]
    assert jobs["J3b"]["needs_finished"] == ["J5"]
    assert jobs["J3b"]["when"] == "results/second_lane.json:deferred == true"
    assert jobs["J6"]["needs_finished"] == ["J5"]
    assert jobs["J7"]["needs_finished"] == ["J6"]
    assert jobs["J8"]["needs_finished"] == ["J7"]
    assert jobs["J8"]["when"] == "results/second_lane.json:deferred == false"
    assert all(j["max_parallel_group"] == "gpu" for j in raw["jobs"])
    proc = subprocess.run([sys.executable, str(BOX / "queue_runner.py"), "--queue", str(QUEUE),
                           "--work-dir", str(tmp_path / "work"), "--dry-run"],
                          capture_output=True, text=True, cwd=str(REPO), check=False)
    assert proc.returncode == 0, proc.stderr
    for name in jobs:
        assert name in proc.stdout
        assert "cmd=" in proc.stdout
    assert "setup_proof_s25" in proc.stdout and "halfway_change_s25" in proc.stdout
    assert "cmd=python3 scripts/box/box_jobs.py" in proc.stdout


def test_every_s25_job_dry_runs_with_real_parser(tmp_path):
    raw = yaml.safe_load(QUEUE.read_text(encoding="utf-8"))
    work = tmp_path / "work"
    data = tmp_path / "data"
    (work / "results").mkdir(parents=True, exist_ok=True)
    (work / "results" / "J0.json").write_text(json.dumps({"num_envs": 4096}), encoding="utf-8")
    (work / "results" / "J3h.json").write_text(json.dumps({"config": "joint_body_v4"}), encoding="utf-8")
    (data / "s24" / "checkpoints" / "go2_arx5_joint_body_v3_partial" / "checkpoint").mkdir(parents=True)
    (data / "s24" / "checkpoints" / "go2_arx5_joint_body_v3_partial" / "checkpoint" /
     "model_7731.pt").write_bytes(b"ckpt")
    (work / "runs" / "J3a" / "train").mkdir(parents=True, exist_ok=True)
    (work / "runs" / "J3a" / "train" / "model_1.pt").write_bytes(b"ckpt")
    for job in raw["jobs"]:
        (work / "results" / "J0.json").write_text(json.dumps({"num_envs": 4096}), encoding="utf-8")
        (work / "results" / "J3h.json").write_text(json.dumps({"config": "joint_body_v4"}), encoding="utf-8")
        cmd = (job["cmd"].replace("{work_dir}", str(work))
               .replace("{result}", str(work / "results" / f"{job['id']}.json"))
               .replace("{max_minutes}", "60"))
        argv = shlex.split(cmd)
        assert argv[:2] == ["python3", "scripts/box/box_jobs.py"]
        proc = _run_box(argv[2:] + ["--data-dir", str(data), "--dry-run"])
        assert proc.returncode == 0, (job["id"], proc.stdout[-1000:], proc.stderr[-1000:])


def test_s25_video_names_follow_replay_label_and_mark_test_said(tmp_path):
    out = tmp_path / "videos"
    out.mkdir()
    old1 = out / "go2_arx5_joint_body_v4__standing_floor__ep00__not_reached.mp4"
    old1.write_bytes(b"video")
    old2 = out / "go2_arx5_joint_body_v4__box_20__ep01__success.mp4"
    old2.write_bytes(b"video")
    clips = [
        {"name": "go2_arx5_joint_body_v4__standing_floor__ep00__not_reached",
         "out": f"{box_jobs.CONTAINER_DATA}/videos/{old1.name}", "status": "RECORDED", "label": "not_reached",
         "bodies": [{"body": "go2_arx5_joint_body_v4", "expected_label": "not_reached",
                     "replay_label": "reached"}]},
        {"name": "go2_arx5_joint_body_v4__box_20__ep01__success",
         "out": f"{box_jobs.CONTAINER_DATA}/videos/{old2.name}", "status": "RECORDED", "label": "success",
         "bodies": [{"body": "go2_arx5_joint_body_v4", "expected_label": "success",
                     "replay_label": "success"}]},
    ]
    changes = box_jobs._rename_clips_by_replay(out, clips, tmp_path)
    new1 = out / ("go2_arx5_joint_body_v4__standing_floor__ep00__reached"
                  "__test_said_not_reached.mp4")
    assert new1.is_file() and not old1.exists()
    assert clips[0]["name"].endswith("__reached__test_said_not_reached")
    assert clips[0]["replay_label"] == "reached"
    assert clips[0]["test_said_label"] == "not_reached"
    assert old2.is_file() and clips[1]["name"].endswith("__success")
    assert clips[1].get("test_said_label") is None
    assert len(changes) == 1 and changes[0]["test_said"] == "not_reached"


def test_s25_missing_worker_scripts_skip_cleanly(tmp_path):
    work = tmp_path / "work"
    data = tmp_path / "data"
    data.mkdir()
    for sub, extra in (
        ("record_rollouts_s25", ["--script", "scripts/missing_no.py"]),
        ("practice_train_s25", ["--script", "scripts/missing_no.py"]),
        ("act_timing_s25", ["--script", "scripts/missing_no.py"]),
    ):
        res = work / "results" / f"{sub}.json"
        proc = _run_box([sub, "--work-dir", str(work), "--data-dir", str(data),
                         "--result", str(res), *extra])
        assert proc.returncode == 0, (sub, proc.stderr)
        doc = json.loads(res.read_text(encoding="utf-8"))
        assert doc["status"] == "skipped" and doc["skipped"] is True
        assert doc["reason"]


def test_s25_j6_skill_demos_aggregates_summaries(tmp_path, monkeypatch):
    work = tmp_path / "work"
    data = tmp_path / "data"
    ckpt = data / "s24" / "checkpoints" / "go2_arx5_joint_body_v3_partial" / "checkpoint" / "model_7731.pt"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    ckpt.write_bytes(b"v4")
    calls: list[str] = []

    def fake_run_inner(label, inner, log_path, **kwargs):
        calls.append(inner)
        argv = inner.split()
        out = argv[argv.index("--out") + 1]
        host = box_jobs.to_host(out, data)
        if host is None:
            raise AssertionError(out)
        skill = argv[argv.index("--skill") + 1]
        episodes = ([{"success": True, "failure_tag": None}] * (40 if skill == "floor_pick" else 30)
                    + [{"success": False, "failure_tag": "reach"}] * (10 if skill == "floor_pick" else 20))
        summary = {"skill": skill, "episodes": episodes, "successes": sum(e["success"] for e in episodes),
                   "success_rate": sum(e["success"] for e in episodes) / len(episodes),
                   "setup_failures": [], "videos": [str(Path(host).with_name(f"{skill}.mp4"))],
                   "video_errors": []}
        summary_path = Path(host).with_suffix(".summary.json")
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(summary), encoding="utf-8")
        return 0, ""

    monkeypatch.setattr(box_jobs, "run_inner", fake_run_inner)
    res = work / "results" / "J6.json"
    rc = box_jobs.main(["skill_demos_s25", "--work-dir", str(work), "--data-dir", str(data),
                        "--result", str(res), "--job-id", "J6",
                        "--body", box_jobs.JOINT_BODY_V4, "--checkpoint", "from_jobs:J3c",
                        "--out-subdir", "J6"])
    assert rc == 0
    doc = json.loads(res.read_text(encoding="utf-8"))
    assert doc["status"] == "OK" and doc["body"] == box_jobs.JOINT_BODY_V3
    assert doc["fallback_v3"] is True
    assert doc["skills"]["floor_pick"]["success_rate"] == pytest.approx(0.8)
    assert doc["skills"]["floor_pick"]["failure_tags"] == {"reach": 10}
    assert doc["skills"]["counter_pick"]["successes"] == 30
    assert doc["skills"]["floor_pick"]["videos"]
    assert len(calls) == 2 and all("run_skill_demos.py" in c for c in calls)


def test_s25_j1_j3h_j4_dry_runs_build_expected_commands(tmp_path, monkeypatch):
    work = tmp_path / "work"
    data = tmp_path / "data"
    res = work / "results"
    res.mkdir(parents=True, exist_ok=True)
    data.mkdir(parents=True, exist_ok=True)
    # J3a checkpoint for J3h dry-run
    ckpt = work / "runs" / "J3a" / "train" / "model_100.pt"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    ckpt.write_bytes(b"ckpt")
    (res / "J3a.json").write_text(json.dumps({"ok": True, "last_checkpoint": str(ckpt)}))
    calls: list[str] = []

    def fake_run_inner(label, inner, log_path, **kwargs):
        calls.append(inner)
        return 0, "[dry-run]"

    monkeypatch.setattr(box_jobs, "run_inner", fake_run_inner)

    assert box_jobs.main(["j1_s25", "--work-dir", str(work), "--data-dir", str(data),
                          "--result", str(res / "J1.json"), "--job-id", "J1", "--dry-run"]) == 0
    j1 = "\n".join(calls)
    assert "--policy-path teacher" in j1 and "--policy-path student" in j1
    assert "stairs_15_down,stairs_15_up,box_20" in j1
    assert "arm_sag_test.py" in j1 and "camera_stills.py" in j1
    assert j1.count("--setup") == 3

    calls.clear()
    assert box_jobs.main(["halfway_change_s25", "--work-dir", str(work), "--data-dir", str(data),
                          "--result", str(res / "J3h.json"), "--job-id", "J3h",
                          "--from-job", "J3a", "--dry-run"]) == 0
    j3h = "\n".join(calls)
    assert "stairs_10_up,stairs_10_down,stairs_15_down" in j3h
    assert "standing_normal,standing_floor" in j3h and "--n-override 256" in j3h

    calls.clear()
    (res / "J3c.json").write_text(json.dumps({"ok": True, "last_checkpoint": str(ckpt)}))
    assert box_jobs.main(["final_tests_s25", "--work-dir", str(work), "--data-dir", str(data),
                          "--result", str(res / "J4.json"), "--job-id", "J4",
                          "--body", box_jobs.JOINT_BODY_V4,
                          "--checkpoint", "from_jobs:J3c,J3a", "--dry-run"]) == 0
    j4 = "\n".join(calls)
    assert j4.count("body_test.py") == 1
    assert "--time-multiplier 2.5" in j4
    assert "stairs_15_up,stairs_15_down,stairs_15_diag" in j4
    assert "box_20,box_30,box_40" in j4


def test_s25_package_contains_every_queue_path(tmp_path):
    required_repo_paths = [
        "scripts/box/box_jobs.py", "scripts/box/second_lane.py",
        "scripts/box/queue_s25.yaml", "scripts/box/change_rule_s25.yaml",
        "scripts/box/arm_sag_test.py", "scripts/box/camera_stills.py",
        "scripts/box/act_timing_s25.py",
        "scripts/box_g/run_skill_demos.py",
        "policy/locomotion/tasks/whole_body_v1/configs/joint_body_v4.yaml",
        "policy/locomotion/tasks/whole_body_v1/configs/joint_body_v4_hard40.yaml",
        "policy/locomotion/tasks/whole_body_v1/configs/joint_body_v4_speed15.yaml",
        "policy/locomotion/tasks/whole_body_v1/configs/joint_body_v3.yaml",
        "policy/locomotion/tasks/whole_body_v1/configs/separate_body_v1.yaml",
        "policy/locomotion/tasks/precise_body_v1/configs/precise_body_v1.yaml",
        "policy/locomotion/tasks/precise_body_v1/record_rollouts.py",
        "policy/locomotion/tasks/precise_body_v1/configs/precise_controller_v1.yaml",
        "policy/locomotion/tasks/precise_body_v1/configs/precise_practice_v1.yaml",
        "policy/locomotion/tasks/precise_body_v1/configs/dataset_v1.yaml",
        "policy/locomotion/plugins/jeplo_lab3/configs/whole_body_precise_practice_v1.yaml",
        "policy/locomotion/plugins/jeplo_lab3/configs/whole_body_separate_body_v1.yaml",
        "policy/locomotion/plugins/jeplo_lab3/rl/whole_body_warm_start.py",
        "policy/locomotion/bodies/precise_body.py",
        "policy/locomotion/bodies/cards/go2_arx5_precise_practice_v1.yaml",
        "policy/manipulation/algorithms/act/skill_vision.yaml",
        "policy/locomotion/eval/configs/body_test.yaml",
        "policy/locomotion/eval/configs/terrain_test.yaml",
        "policy/locomotion/bodies/cards/go2_arx5_joint_body_v3.yaml",
        "policy/locomotion/bodies/cards/go2_arx5_joint_body_v4.yaml",
        "policy/manipulation/skills/policy_camera.yaml",
        "policy/manipulation/skills/camera_stills_motions.json",
        "policy/manipulation/skills/floor_pick/success.py",
        "policy/manipulation/skills/floor_pick/experts/scripted_expert.py",
        "policy/manipulation/skills/floor_pick/skill.yaml",
        "policy/manipulation/skills/floor_pick/randomization.yaml",
        "policy/manipulation/skills/counter_pick/success.py",
        "policy/manipulation/skills/counter_pick/experts/scripted_expert.py",
        "policy/manipulation/skills/counter_pick/skill.yaml",
        "policy/manipulation/skills/counter_pick/randomization.yaml",
        "policy/manipulation/skills/object_lift/expert.py",
        "policy/manipulation/skills/object_lift/expert.yaml",
        "policy/manipulation/skills/object_lift/whole_body_ik.py",
        "policy/manipulation/skills/object_lift/whole_body_ik.yaml",
        "policy/manipulation/skills/object_lift/success.py",
        "policy/manipulation/demo_collection/skill_runner.py",
        "policy/manipulation/demo_collection/skill_env.py",
        "policy/manipulation/demo_collection/skill_env.yaml",
        "policy/manipulation/demo_collection/scenes.py",
    ]
    repo = tmp_path / "gitrepo"
    repo.mkdir()
    for rel in required_repo_paths:
        src = REPO / rel
        assert src.is_file(), f"missing in repo: {rel}"
        dest = repo / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest)
    (repo / "README.md").write_text("tiny\n", encoding="utf-8")
    git_env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@e",
               "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@e"}
    subprocess.run(["git", "init", "-q"], cwd=str(repo), check=True, env=git_env)
    subprocess.run(["git", "add", "."], cwd=str(repo), check=True, env=git_env)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=str(repo), check=True, env=git_env)

    assets = tmp_path / "assets"
    assets.mkdir()
    v2 = assets / "model_5983.pt"
    v2.write_bytes(b"v2")
    v21 = assets / "v21.pt"
    v21.write_bytes(b"v21")
    v3 = assets / "model_7731.pt"
    v3.write_bytes(b"v3")
    init_ckpt = assets / "go2_arx5_joint_body_v1_init.pt"
    init_ckpt.write_bytes(b"init")
    replay = assets / "replay_arm.npz"
    replay.write_bytes(b"npz")
    reach = assets / "reachable.npz"
    reach.write_bytes(b"npz")
    pool2 = assets / "pool_v2.npz"
    pool2.write_bytes(b"npz")
    pool3 = assets / "pool_v3.npz"
    pool3.write_bytes(b"npz")
    usd = assets / "usd"
    (usd / "urdf").mkdir(parents=True)
    (usd / "go2_arx5.usd").write_text("#usda 1.0\n")
    (usd / "urdf" / "go2.urdf").write_text("<robot/>")
    jeplo = assets / "jeplo"
    (jeplo / "training" / "lejepa").mkdir(parents=True)
    (jeplo / "LICENSE").write_text("GPL\n")
    (jeplo / "training" / "lejepa" / "pyproject.toml").write_text("name='lejepa'\n")
    (jeplo / "training" / "go2_parkour" / "go2_parkour" / "sensor" / "scan_mode").mkdir(parents=True)
    (jeplo / "training" / "go2_parkour" / "pyproject.toml").write_text("name='parkour'\n")
    (jeplo / "training" / "go2_parkour" / "go2_parkour" / "sensor" / "scan_mode" /
     "mid360.npy").write_text("npy")
    (jeplo / "training" / "rsl_rl" / "rsl_rl" / "algorithms").mkdir(parents=True)
    (jeplo / "training" / "rsl_rl" / "rsl_rl" / "algorithms" / "a.py").write_text("x=1\n")
    out_tar = assets / "out" / "pkg.tar.gz"
    env = {**os.environ, "S24_REPO": str(repo)}
    proc = subprocess.run([
        "bash", str(BOX / "package.sh"),
        "--v2-ckpt", str(v2), "--v21-ckpt", str(v21), "--v3-ckpt", str(v3),
        "--init-ckpt", str(init_ckpt),
        "--replay-arm", str(replay), "--reachable", str(reach),
        "--target-pool-v2", str(pool2), "--target-pool-v3", str(pool3),
        "--usd-dir", str(usd), "--jeplo-dir", str(jeplo), "--out", str(out_tar),
    ], capture_output=True, text=True, env=env, cwd=str(REPO), check=False)
    assert proc.returncode == 0, proc.stderr[-2000:]
    with tarfile.open(out_tar) as tf:
        members = {m.name.lstrip("./"): m for m in tf.getmembers() if m.isfile()}
        manifest = json.load(tf.extractfile(members["manifest.json"]))
    listed = {entry["path"] for entry in manifest["files"]}
    for rel in required_repo_paths:
        assert f"repo/{rel}" in listed, rel
    for rel in (
        "box_data/s24/checkpoints/go2_arx5_joint_body_v3_partial/checkpoint/model_7731.pt",
        "box_data/s24/checkpoints/v21_model_20513.pt",
        "box_data/s24/checkpoints/model_5983.pt",
        "box_data/s24/body/replay_arm.npz",
        "box_data/s25/checkpoints/go2_arx5_joint_body_v1_init.pt",
        "repo/outputs/arm_aware_v2/reachable_pose_set/reachable_pose_set.npz",
        "repo/outputs/whole_body_v2/target_pool.npz",
        "repo/outputs/whole_body_v3/target_pool.npz",
        "repo/data/assets/go2_arx5/go2_arx5.usd",
    ):
        assert rel in listed, rel
    # Every repo path the S25 queue commands reference must exist in the package.
    raw = yaml.safe_load((REPO / "scripts/box/queue_s25.yaml").read_text(encoding="utf-8"))
    for job in raw["jobs"]:
        for token in shlex.split(job["cmd"]):
            if token.endswith((".py", ".yaml")) and token.startswith(("scripts/", "policy/")):
                assert f"repo/{token}" in listed, (job["id"], token)


# ---- rework 1: parts reuse, results-not-crashes, speed, labels, lane isolation ---------------

def _write_zip(path: Path, payload: bytes = b"torch-zip") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("archive/data.pkl", payload)
    path.write_bytes(buf.getvalue())
    return path



def _body_doc(body: str, scenarios: dict[str, dict]) -> dict:
    return {"status": "MEASURED", "bodies": {body: {"scenarios": scenarios}}}


def _row(reached: float = 0.95, no_fall: float = 0.98) -> dict:
    return {"no_fall_rate": no_fall, "reached_rate": reached,
            "hand_position_error_m": {"median": 0.02},
            "hand_orientation_error_deg": {"median": 5.0}}


def _terrain_doc(body: str, cells: dict[str, dict]) -> dict:
    return {"status": "MEASURED", "bodies": {body: {"cells": cells}}}


def _cell(speed_all: float = 0.4, speed_old: float = 0.45) -> dict:
    return {"success_rate": 0.92, "no_fall_rate": 0.98, "reached_finish_rate": 0.92,
            "signed_mean_roll_deg": -1.0,
            "speed_on_steps": {"median_all_mps": speed_all, "median_mps": speed_old}}


def _flag_value(argv: list[str], flag: str) -> str:
    return argv[argv.index(flag) + 1]


def test_j1_reuses_parts_in_order_and_goal_miss_is_not_crash(tmp_path, monkeypatch):
    work = tmp_path / "work"
    data = tmp_path / "data"
    res = work / "results"
    res.mkdir(parents=True, exist_ok=True)
    ckpt = data / "s24" / "checkpoints" / "go2_arx5_joint_body_v3_partial" / "checkpoint" / "model_7731.pt"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    ckpt.write_bytes(b"v3")
    labels: list[str] = []

    def fake_run_inner(label, inner, log_path, **kwargs):
        labels.append(label)
        argv = shlex.split(inner)
        if "terrain_test.py" in inner:
            out = Path(_flag_value(argv, "--out-dir"))
            out.mkdir(parents=True, exist_ok=True)
            body = _flag_value(argv, "--body")
            (out / f"terrain_test_{body}.json").write_text(
                json.dumps(_terrain_doc(body, {"stairs_15_down": _cell(),
                                               "stairs_15_up": _cell(), "box_20": _cell()})))
        elif "arm_sag_test.py" in inner:
            out = Path(_flag_value(argv, "--out"))
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps({"goal": {"pass": False}, "results": {"x": {}}}))
        elif "camera_stills.py" in inner:
            out = Path(_flag_value(argv, "--out"))
            out.mkdir(parents=True, exist_ok=True)
            setup = _flag_value(argv, "--setup")
            (out / f"stills_{setup}.json").write_text(json.dumps({"setup": setup, "images": {}}))
        return 0, ""

    monkeypatch.setattr(box_jobs, "run_inner", fake_run_inner)
    argv = ["j1_s25", "--work-dir", str(work), "--data-dir", str(data),
            "--result", str(res / "J1.json"), "--job-id", "J1",
            "--cells", "stairs_15_down,stairs_15_up,box_20",
            "--policy-paths", "student,teacher",
            "--camera-setups", "drawer,pick_place,floor_pick", "--camera-candidates", "all"]
    assert box_jobs.main(argv) == 0
    doc = json.loads((res / "J1.json").read_text())
    assert doc["status"] == "OK" and doc["all_parts_ran"] is True
    assert doc["arm_goal_pass"] is False and doc["arm_sag"]["ok"] is False
    assert doc["terrain_ok"] is True and doc["camera_ok"] is True
    assert labels == ["J1_terrain_student", "J1_terrain_teacher", "J1_arm_sag",
                      "J1_still_drawer", "J1_still_pick_place", "J1_still_floor_pick"]

    def fail_if_called(*args, **kwargs):
        raise AssertionError("J1 retry must reuse completed parts")

    monkeypatch.setattr(box_jobs, "run_inner", fail_if_called)
    assert box_jobs.main(argv) == 0
    doc2 = json.loads((res / "J1.json").read_text())
    assert doc2["status"] == "OK" and doc2["all_parts_ran"] is True
    assert all(item.get("reused") for item in doc2["terrain"].values())
    assert doc2["arm_sag"]["reused"] is True
    assert all(item.get("reused") for item in doc2["camera"].values())


def test_j3h_reuses_parts_and_uses_median_all_speed(tmp_path, monkeypatch):
    work = tmp_path / "work"
    data = tmp_path / "data"
    res = work / "results"
    res.mkdir(parents=True, exist_ok=True)
    (data / "s24" / "checkpoints" / "go2_arx5_joint_body_v3_partial" / "checkpoint").mkdir(parents=True)
    (data / "s24" / "checkpoints" / "go2_arx5_joint_body_v3_partial" / "checkpoint" /
     "model_7731.pt").write_bytes(b"v3")
    ckpt = work / "runs" / "J3a" / "train" / "model_100.pt"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    ckpt.write_bytes(b"ckpt")
    (res / "J3a.json").write_text(json.dumps({"ok": True, "last_checkpoint": str(ckpt)}))
    labels: list[str] = []

    def fake_run_inner(label, inner, log_path, **kwargs):
        labels.append(label)
        argv = shlex.split(inner)
        if "body_test.py" in inner:
            out = Path(_flag_value(argv, "--out-dir"))
            out.mkdir(parents=True, exist_ok=True)
            body = _flag_value(argv, "--body")
            (out / f"body_test_{body}.json").write_text(json.dumps(_body_doc(body, {
                "standing_normal": _row(0.95), "standing_floor": _row(0.90)})))
        elif "terrain_test.py" in inner:
            out = Path(_flag_value(argv, "--out-dir"))
            out.mkdir(parents=True, exist_ok=True)
            body = _flag_value(argv, "--body")
            cells = _flag_value(argv, "--cells").split(",")
            rows = {}
            for cell in cells:
                if cell == "stairs_10_up":
                    rows[cell] = _cell(speed_all=0.20, speed_old=0.46)  # refusing robots matter
                elif cell == "stairs_10_down":
                    rows[cell] = _cell(speed_all=0.24, speed_old=0.48)
                else:
                    rows[cell] = _cell(speed_all=0.30, speed_old=0.40)
            (out / f"terrain_test_{body}.json").write_text(json.dumps(_terrain_doc(body, rows)))
        return 0, ""

    monkeypatch.setattr(box_jobs, "run_inner", fake_run_inner)
    argv = ["halfway_change_s25", "--work-dir", str(work), "--data-dir", str(data),
            "--result", str(res / "J3h.json"), "--job-id", "J3h", "--from-job", "J3a"]
    assert box_jobs.main(argv) == 0
    doc = json.loads((res / "J3h.json").read_text())
    assert doc["status"] == "OK" and doc["measured"] is True
    assert doc["config"] == "joint_body_v4_speed15"
    assert doc["rule_applied"] == "speed15"
    assert doc["inputs"]["step_speeds_mps"] == {"stairs_10_up": 0.20, "stairs_10_down": 0.24}
    assert doc["verdicts"]["speed15"]["average_speed_mps"] == pytest.approx(0.22)
    assert labels == ["J3h_body_test", "J3h_terrain_test"]

    def fail_if_called(*args, **kwargs):
        raise AssertionError("J3h retry must reuse completed body/terrain JSON")

    monkeypatch.setattr(box_jobs, "run_inner", fail_if_called)
    assert box_jobs.main(argv) == 0
    doc2 = json.loads((res / "J3h.json").read_text())
    assert doc2["config"] == "joint_body_v4_speed15"
    assert doc2["inputs"]["body_reused"] is True and doc2["inputs"]["terrain_reused"] is True


def test_j4_v3_fallback_names_reuse_and_practice_time_gate(tmp_path, monkeypatch):
    work = tmp_path / "work"
    data = tmp_path / "data"
    res = work / "results"
    res.mkdir(parents=True, exist_ok=True)
    v3 = data / "s24" / "checkpoints" / "go2_arx5_joint_body_v3_partial" / "checkpoint" / "model_7731.pt"
    v3.parent.mkdir(parents=True, exist_ok=True)
    v3.write_bytes(b"v3")
    practice_ckpt = _write_zip(data / "s25" / "practice.pt")
    calls: list[tuple[str, str]] = []

    def fake_run_inner(label, inner, log_path, **kwargs):
        argv = shlex.split(inner)
        if "body_test.py" in inner:
            body = _flag_value(argv, "--body")
            out = Path(_flag_value(argv, "--out-dir"))
            out.mkdir(parents=True, exist_ok=True)
            calls.append(("body_test", body))
            (out / f"body_test_{body}.json").write_text(json.dumps(_body_doc(
                body, {"standing_normal": _row(0.95)})))
        elif "terrain_test.py" in inner:
            body = _flag_value(argv, "--body")
            out = Path(_flag_value(argv, "--out-dir"))
            out.mkdir(parents=True, exist_ok=True)
            cells = (_flag_value(argv, "--cells").split(",") if "--cells" in argv
                     else ["stairs_15_down"])
            calls.append(("terrain_test", body))
            (out / f"terrain_test_{body}.json").write_text(json.dumps(_terrain_doc(
                body, {c: _cell() for c in cells})))
        return 0, ""

    monkeypatch.setattr(box_jobs, "run_inner", fake_run_inner)
    monkeypatch.setenv("QUEUE_MAX_MINUTES", "60")
    argv = ["final_tests_s25", "--work-dir", str(work), "--data-dir", str(data),
            "--result", str(res / "J4.json"), "--job-id", "J4",
            "--body", box_jobs.JOINT_BODY_V4, "--checkpoint", "from_jobs:J3c,J3a"]
    assert box_jobs.main(argv) == 0
    doc = json.loads((res / "J4.json").read_text())
    assert doc["status"] == "OK"
    assert doc["body"] == box_jobs.JOINT_BODY_V3 and doc["fallback_v3"] is True
    assert doc["body_ok"] and doc["terrain_ok"] and doc["terrain_2p5x_ok"]
    assert calls and all(body == box_jobs.JOINT_BODY_V3 for _, body in calls)
    assert not (work / "runs" / "J4" / "body_test_go2_arx5_joint_body_v4.json").exists()
    assert (work / "runs" / "J4" / "body_test_go2_arx5_joint_body_v3.json").is_file()
    assert doc["practice"]["status"] == "skipped"
    assert "J3b checkpoint missing" in doc["practice"]["note"]

    def fail_if_called(*args, **kwargs):
        raise AssertionError("J4 retry must reuse completed body/terrain/terrain_2p5x JSON")

    monkeypatch.setattr(box_jobs, "run_inner", fail_if_called)
    assert box_jobs.main(argv) == 0
    doc2 = json.loads((res / "J4.json").read_text())
    assert doc2["parts_reused"]["body"] is True
    assert doc2["parts_reused"]["terrain"] is True
    assert doc2["parts_reused"]["terrain_2p5x"] is True

    # Practice test runs after all v4 tests when J3b checkpoint exists and >=12 min remain.
    (res / "J3b.json").write_text(json.dumps(
        {"ok": True, "last_checkpoint": "/workspace/cerberus-data/s25/practice.pt"}))
    practice_calls: list[list[str]] = []

    def fake_practice_inner(label, inner, log_path, **kwargs):
        argv = shlex.split(inner)
        if "body_test.py" in inner:
            body = _flag_value(argv, "--body")
            out = Path(_flag_value(argv, "--out-dir"))
            out.mkdir(parents=True, exist_ok=True)
            practice_calls.append(argv)
            scenarios = (_flag_value(argv, "--scenarios").split(",")
                         if "--scenarios" in argv else ["standing_normal"])
            (out / f"body_test_{body}.json").write_text(json.dumps(_body_doc(
                body, {name: _row(0.95) for name in scenarios})))
        return 0, ""

    monkeypatch.setattr(box_jobs, "run_inner", fake_practice_inner)
    assert box_jobs.main(argv) == 0
    doc3 = json.loads((res / "J4.json").read_text())
    assert doc3["practice"]["status"] == "ok" and doc3["practice_ran"] is True
    assert doc3["practice_required"] is True
    assert len(practice_calls) == 1
    pargv = practice_calls[0]
    assert _flag_value(pargv, "--body") == "go2_arx5_precise_practice_v1"
    assert _flag_value(pargv, "--checkpoint") == (
        "go2_arx5_precise_practice_v1=/workspace/cerberus-data/s25/practice.pt")
    assert _flag_value(pargv, "--scenarios") == (
        "standing_normal,standing_low_holdable,standing_floor,walking_stowed,"
        "walking_reach,replay_path_old")
    assert _flag_value(pargv, "--n-override") == "256"
    assert (work / "runs" / "J4" / "body_test_precise" /
            "body_test_go2_arx5_precise_practice_v1.json").is_file()

    # J3b.json has no checkpoint -> use newest readable runs/J3b/train/model_*.pt and note updates.
    (res / "J3b.json").write_text(json.dumps({"status": "FAILED"}))
    (work / "runs" / "J4" / "body_test_precise" /
     "body_test_go2_arx5_precise_practice_v1.json").unlink()
    j3b_train = work / "runs" / "J3b" / "train"
    j3b_train.mkdir(parents=True, exist_ok=True)
    (j3b_train / "model_100.pt").write_bytes(b"same-size-1")
    (j3b_train / "model_300.pt").write_bytes(b"same-size-2")
    (j3b_train / "model_500.pt").write_bytes(b"bad")
    practice_calls.clear()
    assert box_jobs.main(argv) == 0
    doc3b = json.loads((res / "J4.json").read_text())
    assert doc3b["practice"]["status"] == "ok"
    assert doc3b["practice"]["updates"] == 300
    assert doc3b["practice"]["checkpoint_source"] == "fallback_model_300"
    assert "300 updates" in doc3b["practice"]["note"]
    assert doc3b["practice_updates"] == 300
    assert len(practice_calls) == 1
    assert _flag_value(practice_calls[0], "--checkpoint").endswith("/model_300.pt")

    # Less than 12 minutes left -> practice is skipped, J4 still completes (not a crash).
    (work / "runs" / "J4" / "body_test_precise" /
     "body_test_go2_arx5_precise_practice_v1.json").unlink()
    monkeypatch.setenv("QUEUE_MAX_MINUTES", "5")
    monkeypatch.setattr(box_jobs, "run_inner", fail_if_called)
    assert box_jobs.main(argv) == 0
    doc4 = json.loads((res / "J4.json").read_text())
    assert doc4["practice"]["status"] == "skipped"
    assert "<12 min" in doc4["practice"]["note"]
    assert doc4["practice_required"] is False


def test_j5_j6_results_with_zero_success_are_not_crashes_and_reuse(tmp_path, monkeypatch):
    work = tmp_path / "work"
    data = tmp_path / "data"
    res = work / "results"
    res.mkdir(parents=True, exist_ok=True)
    v3 = data / "s24" / "checkpoints" / "go2_arx5_joint_body_v3_partial" / "checkpoint" / "model_7731.pt"
    v3.parent.mkdir(parents=True, exist_ok=True)
    v3.write_bytes(b"v3")
    calls: list[str] = []

    def fake_videos(label, inner, log_path, **kwargs):
        calls.append(inner)
        argv = shlex.split(inner)
        out = Path(_flag_value(argv, "--out-dir"))
        out.mkdir(parents=True, exist_ok=True)
        (out / "body_videos.json").write_text(json.dumps({"clips": []}))
        return 0, ""

    monkeypatch.setattr(box_jobs, "run_inner", fake_videos)
    j5 = ["body_videos_s25", "--work-dir", str(work), "--data-dir", str(data),
          "--result", str(res / "J5.json"), "--job-id", "J5", "--out-subdir", "J5",
          "--body-json-subdir", "J4", "--terrain-json-dir", "J4/terrain_test",
          "--both-passes", "--clips", "stairs_15_up:any"]
    assert box_jobs.main(j5) == 0
    d5 = json.loads((res / "J5.json").read_text())
    assert d5["status"] == "OK" and d5["all_parts_ran"] is True
    assert d5["body"] == box_jobs.JOINT_BODY_V3 and d5["fallback_v3"] is True
    assert d5["videos_ok"] is False and d5["recorded_clips"] == []

    def fail_if_called(*args, **kwargs):
        raise AssertionError("J5 retry must reuse readable body_videos.json")

    monkeypatch.setattr(box_jobs, "run_inner", fail_if_called)
    assert box_jobs.main(j5) == 0
    d5b = json.loads((res / "J5.json").read_text())
    assert d5b["main_reused"] is True

    def fake_demos(label, inner, log_path, **kwargs):
        calls.append(inner)
        argv = shlex.split(inner)
        out = Path(_flag_value(argv, "--out"))
        out.parent.mkdir(parents=True, exist_ok=True)
        episodes = [{"success": False, "failure_tag": "reach"} for _ in range(50)]
        out.with_suffix(".summary.json").write_text(json.dumps(
            {"skill": _flag_value(argv, "--skill"), "episodes": episodes,
             "successes": 0, "setup_failures": [], "videos": [], "video_errors": []}))
        return 0, ""

    monkeypatch.setattr(box_jobs, "run_inner", fake_demos)
    j6 = ["skill_demos_s25", "--work-dir", str(work), "--data-dir", str(data),
          "--result", str(res / "J6.json"), "--job-id", "J6",
          "--body", box_jobs.JOINT_BODY_V4, "--checkpoint", "from_jobs:J3c",
          "--skills", "floor_pick,counter_pick", "--episodes", "50", "--out-subdir", "J6"]
    assert box_jobs.main(j6) == 0
    d6 = json.loads((res / "J6.json").read_text())
    assert d6["status"] == "OK" and d6["all_parts_ran"] is True
    assert d6["body"] == box_jobs.JOINT_BODY_V3 and d6["fallback_v3"] is True
    assert d6["skills"]["floor_pick"]["success_rate"] == 0.0
    assert d6["skills"]["floor_pick"]["episodes"] == 50
    monkeypatch.setattr(box_jobs, "run_inner", fail_if_called)
    assert box_jobs.main(j6) == 0
    d6b = json.loads((res / "J6.json").read_text())
    assert all(item["reused"] for item in d6b["skills"].values())


def test_queue_preflight_and_cleanup_ignore_live_second_lane(tmp_path, monkeypatch):
    work = tmp_path / "work"
    containers = tmp_path / "containers.txt"
    containers.write_text("cerberus_lane2_j3b_1\n", encoding="utf-8")
    inspect = tmp_path / "inspect.txt"
    inspect.write_text("4242\n", encoding="utf-8")
    docker_log = tmp_path / "docker.log"
    docker = tmp_path / "fake-docker"
    docker.write_text(f"""#!/usr/bin/env python3
import sys
from pathlib import Path
args = sys.argv[1:]
Path({str(docker_log)!r}).open('a').write(' '.join(args) + '\\n')
names_p = Path({str(containers)!r})
def names():
    return [x.strip() for x in names_p.read_text().splitlines() if x.strip()] if names_p.exists() else []
if args[:1] == ['ps']:
    print('\\n'.join(names()))
elif args[:1] == ['inspect']:
    print(Path({str(inspect)!r}).read_text().strip())
elif args[:1] in (['stop'], ['kill'], ['rm']):
    name = args[-1]
    names_p.write_text(''.join(x + '\\n' for x in names() if x != name))
    sys.exit(0)
""", encoding="utf-8")
    docker.chmod(0o755)
    ps = tmp_path / "fake-ps"
    ps.write_text("#!/usr/bin/env python3\n"
                  "print('4242 1 /usr/bin/isaaclab.sh -p sim')\n"
                  "print('4243 4242 bash scripts/host/kit_retry.sh -- sim')\n",
                  encoding="utf-8")
    ps.chmod(0o755)
    nvi = tmp_path / "fake-nvidia-smi"
    nvi.write_text("#!/usr/bin/env python3\nprint('100, 45000')\n", encoding="utf-8")
    nvi.chmod(0o755)
    shader = tmp_path / "shader"
    shader.mkdir()
    pf = queue_runner.preflight_kit(
        nvidia_smi=str(nvi), ps_bin=str(ps), disk_path=str(tmp_path),
        min_disk_free_gb=0.0, shader_cache_dir=str(shader), fresh_gpu=True,
        active_pids=set(), active_containers=set(), docker_bin=str(docker),
        require_smoke=False, has_smoke=True,
    )
    assert pf["ok"] is True, pf
    assert pf["checks"]["no_stale_containers"]["ok"] is True
    assert pf["checks"]["no_stale_kit"]["ok"] is True
    assert pf["second_lane_containers"] == ["cerberus_lane2_j3b_1"]

    containers.write_text("", encoding="utf-8")
    pf2 = queue_runner.preflight_kit(
        nvidia_smi=str(nvi), ps_bin=str(ps), disk_path=str(tmp_path),
        min_disk_free_gb=0.0, shader_cache_dir=str(shader), fresh_gpu=True,
        active_pids=set(), active_containers=set(), docker_bin=str(docker),
        require_smoke=False, has_smoke=True,
    )
    assert pf2["checks"]["no_stale_kit"]["ok"] is False  # same process tree without lane container
    containers.write_text("cerberus_lane2_j3b_1\n", encoding="utf-8")

    q = tmp_path / "q.yaml"
    q.write_text(yaml.safe_dump({"queue": "test", "version": 1, "jobs": [
        {"id": "T", "cmd": ["python3", "-c", "pass"], "needs": [], "timeout_s": 30,
         "retries": 0, "max_parallel_group": None, "gpu_mem_gb": 0,
         "result": "results/T.json", "on_fail": "continue", "optional": True}]}), encoding="utf-8")
    runner = queue_runner.QueueRunner(
        q, work_dir=work, nvidia_smi=str(nvi), ps_bin=str(ps), docker_bin=str(docker),
        disk_path=tmp_path, min_disk_free_gb=0.0, shader_cache_dir=shader,
        status_interval_s=0.0, sync_interval_s=99999.0,
        checkpoint_sync_interval_s=99999.0, min_launch_training_s=0.01,
        min_launch_other_s=0.01,
    )
    runner._cleanup_leftovers()
    assert "cerberus_lane2_j3b_1" in containers.read_text()
    assert "kill cerberus_lane2" not in docker_log.read_text()
    assert "rm -f cerberus_lane2" not in docker_log.read_text()

    # J4 start calls second_lane control stop -> nothing of J3b is left.
    j3b = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"],
                           start_new_session=True)
    monkeypatch.setenv("DOCKER_BIN", str(docker))
    _state_p = work / "runs" / "J3a" / "second_lane_state.json"
    _state_p.parent.mkdir(parents=True, exist_ok=True)
    _state_p.write_text(json.dumps({"helper_pid": 999999, "j3b_pid": j3b.pid,
                                    "lane_prefix": "cerberus_lane2_j3b",
                                    "paused": False}))
    info = box_jobs._second_lane_control(work, "stop")
    assert info["ok"] is True and info["clean"] is True and info["left"] == []
    assert containers.read_text().strip() == ""
    assert "stop -t 60 cerberus_lane2_j3b_1" in docker_log.read_text()
    assert not second_lane_alive(j3b.pid)


def second_lane_alive(pid: int) -> bool:
    from scripts.box import second_lane
    return second_lane._pid_alive(pid)


def test_j5_records_practice_floor_clip_when_j3b_and_practice_json_exist(tmp_path, monkeypatch):
    work = tmp_path / "work"
    data = tmp_path / "data"
    res = work / "results"
    (res).mkdir(parents=True, exist_ok=True)
    v3 = data / "s24" / "checkpoints" / "go2_arx5_joint_body_v3_partial" / "checkpoint" / "model_7731.pt"
    v3.parent.mkdir(parents=True, exist_ok=True)
    v3.write_bytes(b"v3")
    practice_ckpt = _write_zip(data / "s25" / "practice.pt")
    practice_body = "go2_arx5_precise_practice_v1"
    pdir = work / "runs" / "J4" / "body_test_precise"
    pdir.mkdir(parents=True, exist_ok=True)
    (pdir / f"body_test_{practice_body}.json").write_text(
        json.dumps(_body_doc(practice_body, {"standing_floor": _row(0.9, 0.98)})), encoding="utf-8")
    (res / "J3b.json").write_text(json.dumps(
        {"ok": True, "last_checkpoint": "/workspace/cerberus-data/s25/practice.pt"}))
    seen: list[list[str]] = []

    def fake_run_inner(label, inner, log_path, **kwargs):
        argv = shlex.split(inner)
        out = Path(_flag_value(argv, "--out-dir"))
        out.mkdir(parents=True, exist_ok=True)
        (out / "body_videos.json").write_text(json.dumps({
            "clips": [{"name": f"{_flag_value(argv, '--body')}__standing_floor__ep00__success",
                       "out": str(out / "clip.mp4"), "status": "RECORDED",
                       "label": "success",
                       "bodies": [{"body": _flag_value(argv, "--body"),
                                   "expected_label": "success", "replay_label": "success"}]}]}))
        (out / "clip.mp4").write_bytes(b"x")
        if "practice" in label:
            seen.append(argv)
        return 0, ""

    monkeypatch.setattr(box_jobs, "run_inner", fake_run_inner)
    argv = ["body_videos_s25", "--work-dir", str(work), "--data-dir", str(data),
            "--result", str(res / "J5.json"), "--job-id", "J5", "--out-subdir", "J5",
            "--body-json-subdir", "J4", "--terrain-json-dir", "J4/terrain_test",
            "--both-passes", "--clips", "stairs_15_up:any"]
    assert box_jobs.main(argv) == 0
    doc = json.loads((res / "J5.json").read_text())
    assert doc["practice_required"] is True and doc["practice_status"] == "ok"
    assert len(seen) == 1
    pargv = seen[0]
    assert _flag_value(pargv, "--body") == practice_body
    # _run_body_videos passes "BODY=PATH" in --checkpoint, not a separate value.
    ck = _flag_value(pargv, "--checkpoint")
    assert ck == f"{practice_body}=/workspace/cerberus-data/s25/practice.pt"
    assert _flag_value(pargv, "--clips") == "standing_floor:pass"

    # No J3b.json -> J5 falls back to newest readable J3b model file, reporting its updates.
    (res / "J3b.json").write_text(json.dumps({"status": "FAILED"}))
    shutil.rmtree(work / "runs" / "J5" / "practice", ignore_errors=True)
    j3b_train = work / "runs" / "J3b" / "train"
    j3b_train.mkdir(parents=True, exist_ok=True)
    (j3b_train / "model_200.pt").write_bytes(b"same-size-a")
    (j3b_train / "model_400.pt").write_bytes(b"same-size-b")
    seen.clear()
    assert box_jobs.main(argv) == 0
    doc2 = json.loads((res / "J5.json").read_text())
    assert doc2["practice"]["status"] == "ok"
    assert doc2["practice"]["updates"] == 400
    assert doc2["practice"]["checkpoint_source"] == "fallback_model_400"
    assert doc2["practice_updates"] == 400
    assert len(seen) == 1
    assert _flag_value(seen[0], "--checkpoint").endswith("/model_400.pt")


def test_queue_j3h_j3c_launch_with_live_second_lane_and_j4_stop_leaves_nothing(tmp_path, monkeypatch):
    work = tmp_path / "work"
    containers = tmp_path / "containers.txt"
    containers.write_text("cerberus_lane2_j3b_1\n", encoding="utf-8")
    inspect = tmp_path / "inspect.txt"
    inspect.write_text("4242\n", encoding="utf-8")
    docker_log = tmp_path / "docker.log"
    docker = tmp_path / "fake-docker"
    docker.write_text(f"""#!/usr/bin/env python3
import sys
from pathlib import Path
args = sys.argv[1:]
Path({str(docker_log)!r}).open('a').write(' '.join(args) + '\\n')
names_p = Path({str(containers)!r})
def names():
    return [x.strip() for x in names_p.read_text().splitlines() if x.strip()] if names_p.exists() else []
if args[:1] == ['ps']:
    print('\\n'.join(names()))
elif args[:1] == ['inspect']:
    print(Path({str(inspect)!r}).read_text().strip())
elif args[:1] in (['stop'], ['kill'], ['rm']):
    names_p.write_text(''.join(x + '\\n' for x in names() if x != args[-1]))
    sys.exit(0)
""", encoding="utf-8")
    docker.chmod(0o755)
    ps = tmp_path / "fake-ps"
    ps.write_text("#!/usr/bin/env python3\n"
                  "print('4242 1 /usr/bin/isaaclab.sh -p sim')\n"
                  "print('4243 4242 bash scripts/host/kit_retry.sh -- sim')\n"
                  "print('5000 1 bash scripts/host/vm_container.sh isaaclab.sh')\n"
                  "print('5001 5000 bash scripts/host/kit_retry.sh -- isaaclab.sh')\n",
                  encoding="utf-8")
    ps.chmod(0o755)
    nvi = tmp_path / "fake-nvidia-smi"
    nvi.write_text("#!/usr/bin/env python3\nprint('100, 45000')\n", encoding="utf-8")
    nvi.chmod(0o755)
    shader = tmp_path / "shader"
    shader.mkdir()
    st = work / "runs" / "J3a" / "second_lane_state.json"
    st.parent.mkdir(parents=True, exist_ok=True)
    st.write_text(json.dumps({"helper_pid": 4000, "j3b_pid": 5000,
                              "lane_prefix": "cerberus_lane2_j3b", "paused": False}))
    job_script = tmp_path / "job.py"
    job_script.write_text(
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "p = Path(os.environ['QUEUE_RESULT_FILE'])\n"
        "p.parent.mkdir(parents=True, exist_ok=True)\n"
        "p.write_text(json.dumps({'schema': 'cerberus.box.job_result/1',\n"
        "  'job': os.environ['QUEUE_JOB_ID'], 'run_id': os.environ['QUEUE_RUN_ID'],\n"
        "  'status': 'OK', 'label': 'OK'}))\n",
        encoding="utf-8",
    )
    cmd = shlex.join([sys.executable, str(job_script)])
    q = tmp_path / "q.yaml"
    q.write_text(yaml.safe_dump({"queue": "lane-test", "version": 1, "jobs": [
        {"id": "J3h", "cmd": cmd, "needs": [], "timeout_s": 30, "retries": 0,
         "max_parallel_group": "gpu", "gpu_mem_gb": 1, "result": "results/J3h.json",
         "on_fail": "continue", "optional": False},
        {"id": "J3c", "cmd": cmd, "needs": [], "needs_finished": ["J3h"], "timeout_s": 30,
         "retries": 0, "max_parallel_group": "gpu", "gpu_mem_gb": 1,
         "result": "results/J3c.json", "on_fail": "continue", "optional": False},
    ]}), encoding="utf-8")
    runner = queue_runner.QueueRunner(
        q, work_dir=work, nvidia_smi=str(nvi), ps_bin=str(ps), docker_bin=str(docker),
        disk_path=tmp_path, min_disk_free_gb=0.0, shader_cache_dir=shader,
        status_interval_s=0.0, sync_interval_s=99999.0,
        checkpoint_sync_interval_s=99999.0, min_launch_training_s=0.01,
        min_launch_other_s=0.01,
    )
    assert runner.run() == 0
    assert runner.state["J3h"]["state"] == "done" and runner.state["J3c"]["state"] == "done"
    assert "cerberus_lane2_j3b_1" in containers.read_text()
    assert "kill cerberus_lane2" not in docker_log.read_text()
    assert "rm -f cerberus_lane2" not in docker_log.read_text()

    # J4 start calls control stop: no lane2 container remains.
    j3b = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"],
                           start_new_session=True)
    monkeypatch.setenv("DOCKER_BIN", str(docker))
    state_p = work / "runs" / "J3a" / "second_lane_state.json"
    state_p.parent.mkdir(parents=True, exist_ok=True)
    state_p.write_text(json.dumps({"helper_pid": 999999, "j3b_pid": j3b.pid,
                                   "lane_prefix": "cerberus_lane2_j3b", "paused": False}))
    info = box_jobs._second_lane_control(work, "stop")
    assert info["clean"] is True and info["left"] == []
    assert containers.read_text().strip() == ""
    assert "stop -t 60 cerberus_lane2_j3b_1" in docker_log.read_text()


def test_j8_missing_init_checkpoint_skips_cleanly(tmp_path):
    work = tmp_path / "work"
    data = tmp_path / "data"
    data.mkdir()
    res = work / "results" / "J8.json"
    proc = _run_box(["train", "--work-dir", str(work), "--data-dir", str(data),
                     "--result", str(res), "--job-id", "J8", "--config", "separate_body_v1",
                     "--stage", "long", "--seed",
                     "data:s25/checkpoints/go2_arx5_joint_body_v1_init.pt",
                     "--num-envs", "4096", "--max-minutes", "45",
                     "--quick-test-minutes", "99999", "--save-interval", "250"])
    assert proc.returncode == 0, proc.stderr
    doc = json.loads(res.read_text(encoding="utf-8"))
    assert doc["status"] == "skipped" and doc["skipped"] is True
    assert "J8 init checkpoint missing" in doc["reason"]


def test_j7_host_command_runs_without_hdf5_and_merges_timing_json(tmp_path, monkeypatch):
    work = tmp_path / "work"
    data = tmp_path / "data"
    res = work / "results" / "J7.json"
    calls: list[list[str]] = []

    class Done:
        returncode = 0

    def fake_run(cmd, **kwargs):
        calls.append(list(cmd))
        assert cmd[0] == "python3"
        assert cmd[1].endswith("scripts/box/act_timing_s25.py")
        out = Path(cmd[cmd.index("--out") + 1])
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({
            "status": "OK", "demo_source": "synthetic",
            "seconds_per_step_median": 0.25, "wall_seconds_per_step": 0.30,
            "peak_gpu_memory_gb": 2.0,
            "timing_selected": {"seconds_per_step_median": 0.25, "wall_seconds_per_step": 0.30},
            "timing_fast": {"seconds_per_step_median": 0.10, "wall_seconds_per_step": 0.12},
        }), encoding="utf-8")
        return Done()

    monkeypatch.setattr(box_jobs.subprocess, "run", fake_run)
    # No J6 HDF5 directory at all: J7 must still run (synthetic demos).
    rc = box_jobs.main(["act_timing_s25", "--work-dir", str(work), "--data-dir", str(data),
                        "--result", str(res), "--job-id", "J7",
                        "--script", "scripts/box/act_timing_s25.py", "--venv", "~/venv_act"])
    assert rc == 0
    assert len(calls) == 1
    cmd = calls[0]
    assert "scripts/box/act_timing_s25.py" in cmd[1]
    assert cmd[cmd.index("--venv") + 1] == "~/venv_act"
    assert cmd[cmd.index("--synthetic-episodes") + 1] == "10"
    assert cmd[cmd.index("--synthetic-frames") + 1] == "300"
    assert "--work-dir" in cmd and cmd[cmd.index("--work-dir") + 1] == str(work)
    doc = json.loads(res.read_text(encoding="utf-8"))
    assert doc["status"] == "OK" and doc["timing_ok"] is True
    assert doc["demo_source"] == "synthetic"
    assert doc["seconds_per_step_median"] == 0.25
    assert doc["wall_seconds_per_step"] == 0.30
    assert doc["timing_json"].endswith("/act_timing.json")


def test_practice_controller_waits_for_its_training_then_gets_its_own_test(tmp_path, monkeypatch):
    """While J3b is deferred J4 must not test a half-trained checkpoint; J4b tests the final one."""
    import argparse
    import zipfile

    work, data = tmp_path / "work", tmp_path / "data"
    train = work / "runs" / "J3b" / "train"
    train.mkdir(parents=True)
    data.mkdir()
    with zipfile.ZipFile(train / "model_7900.pt", "w") as archive:
        archive.writestr("x", "x")
    calls = []

    def fake_body_test(args, w, d, logs, job, out_dir, bodies, checkpoints, **kwargs):
        calls.append(checkpoints)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"body_test_{bodies[0]}.json").write_text("{}", encoding="utf-8")
        return 0, out_dir

    monkeypatch.setattr(box_jobs, "_run_body_test", fake_body_test)
    monkeypatch.setattr(box_jobs, "_run_body_videos", lambda *a, **k: (0, tmp_path))
    monkeypatch.setattr(box_jobs, "_body_complete", lambda doc, *a, **k: doc is not None)
    monkeypatch.setattr(box_jobs, "_summarize_body_doc", lambda *a, **k: {})
    base = argparse.Namespace(dry_run=False, replay_arm=None)
    held = box_jobs._practice_test(base, work, data, work, "J4", work / "runs" / "J4",
                                   minutes_left=30.0, blocked="deferred")
    assert held["status"] == "skipped" and not held["required"] and not calls
    result = work / "results" / "J4b.json"
    args = box_jobs.build_parser().parse_args(
        ["practice_test_s25", "--work-dir", str(work), "--data-dir", str(data), "--result", str(result)])
    assert box_jobs.cmd_practice_test_s25(args) == 0
    assert "model_7900.pt" in next(iter(calls[0].values()))
    assert json.loads(result.read_text(encoding="utf-8"))["practice"]["complete"] is True


def test_second_lane_control_works_when_run_as_a_plain_script(tmp_path):
    code = ("import runpy, sys, pathlib; sys.path = [p for p in sys.path if p not in ('', %r)]; "
            "m = runpy.run_path(%r); "
            "print(m['_second_lane_control'](pathlib.Path(%r), 'stop_helper'))")
    repo = Path(box_jobs.__file__).resolve().parents[2]
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    proc = subprocess.run([sys.executable, "-c", code % (str(repo), box_jobs.__file__, str(tmp_path))],
                          cwd=str(tmp_path), env=env, capture_output=True, text=True, timeout=60)
    assert "'ok': True" in proc.stdout, proc.stdout + proc.stderr
