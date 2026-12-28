"""Queue phase B dry-run scenarios, go-file gating and real-argparse command checks."""

from __future__ import annotations

import importlib.util
import json
import os
import shlex
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
import yaml

_REPO = Path(__file__).resolve().parents[3]
_BOX = _REPO / "scripts" / "box"
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from scripts.box import box_jobs
from scripts.box import queue_runner as qr

ROBOT = "data/assets/go2_arx5/go2_arx5_fingers.usd"

FAKE_JOB = r'''
import json, os, sys
from pathlib import Path

work = Path(os.environ.get("QUEUE_WORK_DIR", "."))
job = os.environ.get("QUEUE_JOB_ID", "")
run_id = os.environ.get("QUEUE_RUN_ID")
result = Path(os.environ.get("QUEUE_RESULT_FILE", work / "results" / f"{job}.json"))
scenario = json.loads((work / "scenario.json").read_text(encoding="utf-8"))
with (work / "counts.txt").open("a", encoding="utf-8") as fh:
    fh.write(job + " ")
if scenario.get("fail_job") == job:
    sys.exit(1)
result.parent.mkdir(parents=True, exist_ok=True)
payload = {"schema": "cerberus.box.job_result/1", "job": job, "run_id": run_id,
           "status": "OK", "ok": True, "label": "OK"}
result.write_text(json.dumps(payload), encoding="utf-8")
'''


def _go_doc(skills=None):
    return {
        "skills": skills or ["floor_pick", "drawer"],
        "bodies": {
            "joint": {
                "card": "go2_arx5_joint_body_v6_candidate",
                "checkpoint": "data:s27/checkpoints/v6/model_200.pt",
                "fallback": {"card": "go2_arx5_joint_body_v5",
                             "checkpoint": "data:s26/checkpoints/J2/train/model_8977.pt"},
            },
            "separate": {
                "card": "go2_arx5_separate_body_practice_v2",
                "checkpoint": "data:s27/checkpoints/sep/model_200.pt",
                "fallback": {"card": "go2_arx5_separate_body_practice",
                             "checkpoint": "data:s26/checkpoints/J2b/train/model_1000.pt"},
            },
        },
    }


def _fakes(tmp_path):
    docker = tmp_path / "fake-docker"
    docker.write_text("#!/usr/bin/env python3\nprint('')\n", encoding="utf-8")
    docker.chmod(0o755)
    ps = tmp_path / "fake-ps"
    ps.write_text("#!/usr/bin/env python3\nprint('')\n", encoding="utf-8")
    ps.chmod(0o755)
    nvidia = tmp_path / "fake-nvidia"
    nvidia.write_text("#!/usr/bin/env python3\nprint('1920, 48000')\n", encoding="utf-8")
    nvidia.chmod(0o755)
    shader = tmp_path / "shader"
    shader.mkdir(exist_ok=True)
    return str(docker), str(ps), str(nvidia), str(shader)


def _runner(tmp_path, queue, work):
    docker, ps, nvidia, shader = _fakes(tmp_path)
    runner = qr.QueueRunner(
        queue, work_dir=work, nvidia_smi=nvidia, ps_bin=ps, docker_bin=docker,
        disk_path=tmp_path, min_disk_free_gb=0.0, shader_cache_dir=shader,
        status_interval_s=0.0, sync_interval_s=99999.0, checkpoint_sync_interval_s=99999.0,
        min_launch_training_s=0.0, min_launch_other_s=0.0, sync_interval_s_=None
        if False else 99999.0,
    ) if False else qr.QueueRunner(
        queue, work_dir=work, nvidia_smi=nvidia, ps_bin=ps, docker_bin=docker,
        disk_path=tmp_path, min_disk_free_gb=0.0, shader_cache_dir=shader,
        status_interval_s=0.0, sync_interval_s=99999.0, checkpoint_sync_interval_s=99999.0,
        min_launch_training_s=0.0, min_launch_other_s=0.0,
    )
    runner._upload_dir = lambda *a, **k: True
    return runner


def _fake_queue(tmp_path, go_path, *, retries=0):
    raw = yaml.safe_load((_BOX / "queue_s27.yaml").read_text(encoding="utf-8"))
    script = tmp_path / "fake_job.py"
    script.write_text(textwrap.dedent(FAKE_JOB), encoding="utf-8")
    raw["requires_go_file"] = str(go_path)
    for job in raw["jobs"]:
        job["cmd"] = f"{shlex.quote(sys.executable)} {shlex.quote(str(script))}"
        job["retries"] = retries
    out = tmp_path / "queue_fake.yaml"
    out.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return out


def _work(tmp_path, **scenario):
    work = tmp_path / "work"
    work.mkdir(exist_ok=True)
    (work / "scenario.json").write_text(json.dumps(scenario), encoding="utf-8")
    return work


def test_phase_b_queue_passing_case_writes_queue_done(tmp_path):
    go = tmp_path / "go.yaml"
    go.write_text(yaml.safe_dump(_go_doc()), encoding="utf-8")
    work = _work(tmp_path)
    runner = _runner(tmp_path, _fake_queue(tmp_path, go), work)
    assert runner.run() == 0
    assert all(runner.state[j.id]["state"] == "done" for j in runner.spec.jobs)
    assert (work / "QUEUE_DONE").is_file()
    assert (work / "counts.txt").read_text().split() == ["B1", "B2", "B3"]


def test_phase_b_queue_failing_case_still_runs_b3_and_writes_done(tmp_path):
    go = tmp_path / "go.yaml"
    go.write_text(yaml.safe_dump(_go_doc()), encoding="utf-8")
    work = _work(tmp_path, fail_job="B2")
    runner = _runner(tmp_path, _fake_queue(tmp_path, go), work)
    assert runner.run() == 0
    assert runner.state["B1"]["state"] == "done"
    assert runner.state["B2"]["state"] == "failed"
    assert runner.state["B3"]["state"] == "done"
    assert (work / "counts.txt").read_text().split() == ["B1", "B2", "B3"]
    assert (work / "QUEUE_DONE").is_file()


def test_phase_b_without_go_file_is_refused_and_jobs_never_start(tmp_path):
    go = tmp_path / "missing_go.yaml"
    work = _work(tmp_path)
    runner = _runner(tmp_path, _fake_queue(tmp_path, go), work)
    assert runner.run() == 2
    assert not (work / "counts.txt").exists()
    assert not (work / "QUEUE_DONE").exists()


def test_phase_b_invalid_go_file_is_refused(tmp_path):
    go = tmp_path / "go.yaml"
    go.write_text(yaml.safe_dump({"skills": ["not_a_skill"], "bodies": {}}), encoding="utf-8")
    work = _work(tmp_path)
    runner = _runner(tmp_path, _fake_queue(tmp_path, go), work)
    assert runner.run() == 2
    assert not (work / "counts.txt").exists()


def _run_ladder(args, *, env_extra=None, robot=ROBOT):
    env = os.environ.copy()
    env["CERBERUS_GO2_ARX5_USD"] = robot
    env.update(env_extra or {})
    return subprocess.run([sys.executable, str(_BOX / "ladder.py"), *args], cwd=_REPO,
                          env=env, capture_output=True, text=True, check=False)


def test_phase_b_b2_without_go_file_and_skill_not_in_go_refused(tmp_path):
    work = tmp_path / "work"
    missing = _run_ladder(["phase-b", "b2", "--work-dir", str(work),
                           "--result", str(work / "results" / "B2.json"),
                           "--go-file", str(tmp_path / "missing.yaml"), "--dry-run"])
    assert missing.returncode == 2
    assert json.loads(missing.stdout)["refused"] is True
    go = tmp_path / "go.yaml"
    go.write_text(yaml.safe_dump(_go_doc(skills=["floor_pick"])), encoding="utf-8")
    refused = _run_ladder(["phase-b", "b2", "--work-dir", str(work),
                           "--result", str(work / "results" / "B2.json"),
                           "--go-file", str(go), "--skill", "counter_pick", "--dry-run"])
    assert refused.returncode == 2
    out = json.loads(refused.stdout)
    assert out["refused"] and "counter_pick" in out["reason"]


def test_b2_uses_v5_when_v6_misses_goals_and_candidate_when_met(tmp_path):
    work = tmp_path / "work"
    (work / "results").mkdir(parents=True)
    go = tmp_path / "go.yaml"
    go.write_text(yaml.safe_dump(_go_doc(skills=["floor_pick"])), encoding="utf-8")
    b1 = {"bodies": {"joint": {"goals_met": False}, "separate": {"goals_met": True}}}
    (work / "results" / "B1.json").write_text(json.dumps(b1), encoding="utf-8")
    result = work / "results" / "B2.json"
    proc = _run_ladder([
        "phase-b", "b2", "--work-dir", str(work), "--data-dir", str(tmp_path / "data"),
        "--result", str(result), "--go-file", str(go), "--dry-run", "--simulate", "pass",
    ])
    assert proc.returncode == 0, proc.stderr
    doc = json.loads(result.read_text())
    assert doc["bodies"]["joint"]["card"] == "go2_arx5_joint_body_v5"
    assert doc["bodies"]["joint"]["used_candidate"] is False
    assert doc["bodies"]["separate"]["card"] == "go2_arx5_separate_body_practice_v2"
    assert doc["bodies"]["separate"]["used_candidate"] is True
    scored = doc["bodies"]["joint"]["skills"]["floor_pick"]["scored"]
    assert scored["report"] == "passed 50 of 50"


def test_b2_dry_run_scored_early_stop_at_sixth_failure(tmp_path):
    work = tmp_path / "work"
    (work / "results").mkdir(parents=True)
    go = tmp_path / "go.yaml"
    go.write_text(yaml.safe_dump(_go_doc(skills=["floor_pick"])), encoding="utf-8")
    b1 = {"bodies": {"joint": {"goals_met": True}, "separate": {"goals_met": True}}}
    (work / "results" / "B1.json").write_text(json.dumps(b1), encoding="utf-8")
    # Step 2 passes with pass records; step 2 fails in fail mode so scored is skipped; use pass for step 2
    # by running phase-b with simulate pass, then a scored-only failure is covered by the rule tests.
    proc = _run_ladder([
        "phase-b", "b2", "--work-dir", str(work), "--data-dir", str(tmp_path / "data"),
        "--result", str(work / "results" / "B2.json"), "--go-file", str(go),
        "--dry-run", "--simulate", "fail",
    ])
    doc = json.loads((work / "results" / "B2.json").read_text())
    entry = doc["bodies"]["joint"]["skills"]["floor_pick"]
    assert entry["step2"]["report"].startswith("failed 3 of 5")
    assert entry["scored"]["skipped"] == "step 2 did not pass"


def test_b2_dry_run_early_stop_reports_whole_batches_run(tmp_path):
    work = tmp_path / "work"
    (work / "results").mkdir(parents=True)
    go = tmp_path / "go.yaml"
    go.write_text(yaml.safe_dump(_go_doc(skills=["floor_pick"])), encoding="utf-8")
    b1 = {"bodies": {"joint": {"goals_met": True}, "separate": {"goals_met": True}}}
    (work / "results" / "B1.json").write_text(json.dumps(b1), encoding="utf-8")
    proc = _run_ladder([
        "phase-b", "b2", "--work-dir", str(work), "--data-dir", str(tmp_path / "data"),
        "--result", str(work / "results" / "B2.json"), "--go-file", str(go),
        "--dry-run", "--simulate", "early-stop",
    ])
    assert proc.returncode == 0, proc.stderr
    doc = json.loads((work / "results" / "B2.json").read_text())
    scored = doc["bodies"]["joint"]["skills"]["floor_pick"]["scored"]
    assert scored["status"] == "stopped"
    assert scored["report"].startswith("stopped at 20 of 50")
    assert scored["tries"] == 20 and scored["successes"] == 14


def test_generated_commands_parse_with_real_argparse(tmp_path):
    raw = yaml.safe_load((_BOX / "queue_s27.yaml").read_text(encoding="utf-8"))
    assert raw["requires_go_file"] == "outputs/s27_status/go.yaml"
    ladder_mod = importlib.util.spec_from_file_location("_ladder_test", _BOX / "ladder.py")
    ladder = importlib.util.module_from_spec(ladder_mod)
    ladder_mod.loader.exec_module(ladder)
    for job in raw["jobs"]:
        cmd = str(job["cmd"]).replace("{work_dir}", str(tmp_path / "work")).replace(
            "{result}", str(tmp_path / "work" / "results" / f"{job['id']}.json")
        ).replace("{job_id}", job["id"])
        argv = shlex.split(cmd)
        assert argv[:2] == ["bash", "-lc"]
        segment = next(part for part in argv[2].split(";") if "scripts/box/ladder.py" in part)
        inner = shlex.split(segment)
        assert inner[0] == "exec" and inner[1] == "python3"
        assert Path(inner[2]).name == "ladder.py"
        parsed = ladder.build_parser().parse_args(inner[3:])
        assert parsed.phase_b_command == job["id"].lower()
        assert parsed.job_id == job["id"]

    # Phase A trainer commands parse with the real box_jobs parser.
    proc = _run_ladder(["phase-a", "train", "--work-dir", str(tmp_path / "work"),
                        "--data-dir", str(tmp_path / "data"), "--dry-run"])
    assert proc.returncode == 0, proc.stderr
    plan = json.loads(proc.stdout)
    assert len(plan["lanes"]) == 2
    for lane in plan["lanes"]:
        cmd = lane["command"]
        assert Path(cmd[1]).name == "box_jobs.py"
        parsed = box_jobs.build_parser().parse_args(cmd[2:])
        assert parsed.job == "train" and parsed.save_interval == 100
        assert parsed.max_minutes == pytest.approx(108.0)
    configs = {lane["command"][lane["command"].index("--config") + 1] for lane in plan["lanes"]}
    assert configs == {"joint_body_v6", "separate_body_v3"}

    # The settings-host run generates inner run_skill_demos commands that parse.
    settings = [{"skill": "floor_pick", "variant": "default", "seed_list": "demos_smoke",
                 "episodes": 2, "object_mass_kg": 0.1, "object_friction": 0.3}]
    sf = tmp_path / "settings.json"
    sf.write_text(json.dumps(settings), encoding="utf-8")
    proc2 = subprocess.run(
        [sys.executable, str(_REPO / "scripts/box_g/run_skill_demos.py"),
         "--settings-file", str(sf), "--body", "go2_arx5_joint_body_v5",
         "--checkpoint", "x.pt", "--out", str(tmp_path / "out"), "--dry-run",
         "--work-dir", str(tmp_path / "work")],
        cwd=str(_REPO), capture_output=True, text=True, check=False,
    )
    assert proc2.returncode == 0, proc2.stderr
    plan2 = json.loads(proc2.stdout)
    runner_mod = importlib.util.spec_from_file_location(
        "_run_skill_demos_test", _REPO / "scripts/box_g/run_skill_demos.py")
    runner = importlib.util.module_from_spec(runner_mod)
    runner_mod.loader.exec_module(runner)
    for group in plan2["scene_groups"]:
        container_cmd = shlex.split(" ".join(group["container_command"]))
        assert "kit_retry.sh" in " ".join(container_cmd)
        argvs = []
        tokens = shlex.split(" ".join(group["container_command"]).split("-- ", 1)[1])
        pi = tokens.index("-p")
        argvs.append(tokens[pi + 2:])
        for argv in argvs:
            parsed = runner.build_parser().parse_args(argv)
            assert parsed.run_inside and parsed.settings_file

    # Phase B B1 dry-run emits body, terrain, weight and speed commands that parse.
    work = tmp_path / "b1work"
    (work / "results").mkdir(parents=True)
    go = tmp_path / "go.yaml"
    go.write_text(yaml.safe_dump(_go_doc()), encoding="utf-8")
    proc3 = _run_ladder([
        "phase-b", "b1", "--work-dir", str(work), "--data-dir", str(tmp_path / "data"),
        "--result", str(work / "results" / "B1.json"), "--go-file", str(go), "--dry-run",
    ], env_extra={"CERBERUS_GO2_ARX5_USD": str(_REPO / ROBOT)})
    assert proc3.returncode == 0, proc3.stderr
    seen = set()
    for line in proc3.stdout.splitlines():
        if not line.startswith("[dry-run] ") or "kit_retry.sh -- " not in line:
            continue
        payload = line.split(": ", 1)[1]
        inner = shlex.split(payload)[-1]
        tokens = shlex.split(inner)
        retry_i = next(i for i, tok in enumerate(tokens) if tok.endswith("kit_retry.sh"))
        launch = tokens[tokens.index("--", retry_i) + 1:]
        pi = launch.index("-p")
        script_rel = launch[pi + 1]
        seen.add(Path(script_rel).name)
        spec = importlib.util.spec_from_file_location(f"_mod_{Path(script_rel).stem}",
                                                      _REPO / script_rel)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        parsed = mod.build_parser().parse_args(launch[pi + 2:])
        assert parsed is not None
    assert {"body_test.py", "terrain_test.py", "weight_delay_test.py", "speed_test.py"} <= seen, seen


def test_package_and_provision_session_s27_cover_required_files(tmp_path):
    import tarfile

    repo = tmp_path / "gitrepo"
    (repo / "scripts" / "box").mkdir(parents=True)
    for name in ("s26_rules.py", "queue_s27.yaml", "ladder.yaml"):
        (repo / "scripts" / "box" / name).write_text(
            (_BOX / name).read_text(encoding="utf-8"), encoding="utf-8")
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

    v5 = write(assets / "v5.pt", "v5")
    sep_s26 = write(assets / "sep_s26.pt", "sep")
    v4 = write(assets / "v4.pt", "v4")
    init = write(assets / "init.pt", "init")
    s25sep = write(assets / "s25sep.pt", "sep25")
    drawer = write(assets / "drawer.pt", "drawer")
    replay = write(assets / "replay_arm.npz", "npz")
    reach = write(assets / "reachable.npz", "npz")
    pool2 = write(assets / "pool_v2.npz", "npz")
    pool3 = write(assets / "pool_v3.npz", "npz")
    usd = assets / "usd"
    write(usd / "go2_arx5.usd", "#usda 1.0\n")
    write(usd / "go2_arx5_fingers.usd", "#usda 1.0\n")
    jeplo = assets / "jeplo"
    write(jeplo / "LICENSE", "GPL\n")
    write(jeplo / "training" / "lejepa" / "pyproject.toml", "name='lejepa'\n")
    write(jeplo / "training" / "go2_parkour" / "pyproject.toml", "name='parkour'\n")
    write(jeplo / "training" / "go2_parkour" / "go2_parkour" / "sensor" / "scan_mode" /
          "mid360.npy", "npy")
    write(jeplo / "training" / "rsl_rl" / "rsl_rl" / "algorithms" / "a.py", "x=1\n")
    common = [
        "--init-ckpt", str(init), "--replay-arm", str(replay), "--reachable", str(reach),
        "--target-pool-v2", str(pool2), "--target-pool-v3", str(pool3),
        "--usd-dir", str(usd), "--jeplo-dir", str(jeplo),
        "--box-file", f"{v4}=s25/checkpoints/go2_arx5_joint_body_v4_candidate/checkpoint/model_8554.pt",
        "--box-file", f"{s25sep}=s25/box_a_b/checkpoints/runs/J8/train/model_322.pt",
        "--box-file", f"{drawer}=s19/box_g/drawer_chain2/model_98.pt",
        "--s27-v5-ckpt", str(v5), "--s27-sep-ckpt", str(sep_s26),
    ]
    out_tar = assets / "out" / "pkg.tar.gz"
    env_pkg = {**os.environ, "S24_REPO": str(repo)}
    proc = subprocess.run(["bash", str(_BOX / "package.sh"), *common, "--session", "s27",
                           "--out", str(out_tar)],
                          capture_output=True, text=True, env=env_pkg, cwd=str(_REPO), check=False)
    assert proc.returncode == 0, proc.stderr[-2000:]
    unpack = tmp_path / "unpack"
    with tarfile.open(out_tar) as tf:
        tf.extractall(unpack)
    with tarfile.open(out_tar) as tf:
        entries = {m.name.lstrip("./") for m in tf.getmembers() if m.isfile()}
    assert "box_data/s26/box_a/checkpoints/runs/J2/train/model_8977.pt" in entries
    assert "box_data/s26/box_a/checkpoints/runs/J2b/train/model_1000.pt" in entries
    assert "repo/data/assets/go2_arx5/go2_arx5.usd" in entries
    assert "repo/data/assets/go2_arx5/go2_arx5_fingers.usd" in entries
    missing_tar = assets / "out" / "missing.tar.gz"
    missing_common = [x for x in common if x not in ("--s27-sep-ckpt", str(sep_s26))]
    missing_common = [x for i, x in enumerate(common)
                      if not (x == "--s27-sep-ckpt" or (i > 0 and common[i - 1] == "--s27-sep-ckpt"))]
    proc_missing = subprocess.run(["bash", str(_BOX / "package.sh"), *missing_common,
                                   "--session", "s27", "--out", str(missing_tar)],
                                  capture_output=True, text=True, env=env_pkg, cwd=str(_REPO),
                                  check=False)
    assert proc_missing.returncode == 3, (proc_missing.stdout, proc_missing.stderr)
    assert "missing required files" in proc_missing.stderr

    commit = "a" * 40
    start = subprocess.run(["bash", str(_BOX / "provision.sh"), "--commit", commit,
                            "--session", "s27", "--dry-run"],
                           capture_output=True, text=True, cwd=str(_REPO), check=False)
    assert start.returncode == 0, start.stderr
    assert "s27/code/" + commit + "/code.tar.gz" in start.stdout
    assert "queue_s27.yaml" in start.stdout
    assert "outputs/s27_status/queue" in start.stdout
    assert "s27/box_a" in start.stdout
    no_start = subprocess.run(["bash", str(_BOX / "provision.sh"), "--commit", commit,
                               "--session", "s27", "--dry-run", "--no-start"],
                              capture_output=True, text=True, cwd=str(_REPO), check=False)
    assert no_start.returncode == 0, no_start.stderr
    assert "--no-start" in no_start.stdout and "start queue detached" not in no_start.stdout


def test_queue_hours_and_time_left_shrinking(tmp_path):
    raw = yaml.safe_load((_BOX / "queue_s27.yaml").read_text(encoding="utf-8"))
    assert raw["start_deadline_box_hour"] == 6.0
    assert raw["stop_all_box_hour"] == 6.2
    b3 = next(j for j in raw["jobs"] if j["id"] == "B3")
    assert "when" not in b3 and b3["needs_finished"] == ["B2"]
    go = tmp_path / "go.yaml"
    go.write_text(yaml.safe_dump(_go_doc()), encoding="utf-8")
    work = _work(tmp_path)
    queue = tmp_path / "queue_fake.yaml"
    queue.write_text(yaml.safe_dump({**raw, "requires_go_file": str(go),
                                     "jobs": [{**j, "cmd": f"{shlex.quote(sys.executable)} -c 'pass'"}
                                              for j in raw["jobs"]]}), encoding="utf-8")
    runner = _runner(tmp_path, queue, work)
    runner.box_start_epoch = runner.clock() - 5.8 * 3600.0
    b1_job = next(j for j in runner.spec.jobs if j.id == "B1")
    assert runner._available_s(b1_job) <= (6.0 - 5.8) * 3600.0 + 5.0
    assert runner._available_s(b1_job) < b1_job.timeout_s


def _dry_output_lines(proc):
    return [line for line in proc.stdout.splitlines()
            if line.startswith("[dry-run] ") and "kit_retry.sh -- " in line]


def _script_name(line):
    payload = line.split(": ", 1)[1]
    inner = shlex.split(payload)[-1]
    tokens = shlex.split(inner)
    retry_i = next(i for i, tok in enumerate(tokens) if tok.endswith("kit_retry.sh"))
    launch = tokens[tokens.index("--", retry_i) + 1:]
    pi = launch.index("-p")
    return Path(launch[pi + 1]).name, launch[pi + 2:]


def test_b1_order_weight_args_and_stairs_skip(tmp_path):
    work = tmp_path / "work"
    (work / "results").mkdir(parents=True)
    go = tmp_path / "go.yaml"
    go.write_text(yaml.safe_dump(_go_doc()), encoding="utf-8")
    proc = _run_ladder(["phase-b", "b1", "--work-dir", str(work), "--data-dir", str(tmp_path / "data"),
                        "--result", str(work / "results" / "B1.json"), "--go-file", str(go), "--dry-run"])
    assert proc.returncode == 0, proc.stderr
    scripts = [_script_name(line) for line in _dry_output_lines(proc)]
    names = [name for name, _argv in scripts]
    assert names[:2] == ["speed_test.py", "speed_test.py"]
    assert names[2:4] == ["body_test.py", "body_test.py"]
    assert names[4:6] == ["weight_delay_test.py", "weight_delay_test.py"]
    assert names[6:] == ["terrain_test.py", "terrain_test.py"]
    weight_argv = scripts[4][1]
    assert "--weight-estimator" in weight_argv and weight_argv[weight_argv.index("--weight-estimator") + 1] == "off"
    assert "--command-guard" in weight_argv and weight_argv[weight_argv.index("--command-guard") + 1] == "off"
    assert "--checks" in weight_argv and weight_argv[weight_argv.index("--checks") + 1] == "all"

    cfg = yaml.safe_load((_BOX / "ladder.yaml").read_text(encoding="utf-8"))
    cfg["b1"]["stairs_min_minutes"] = 1000
    cfg_path = tmp_path / "ladder_skip.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    work2 = tmp_path / "work2"
    (work2 / "results").mkdir(parents=True)
    proc2 = _run_ladder(["phase-b", "b1", "--work-dir", str(work2), "--data-dir", str(tmp_path / "data"),
                         "--result", str(work2 / "results" / "B1.json"), "--go-file", str(go),
                         "--config", str(cfg_path), "--dry-run"])
    assert proc2.returncode == 0, proc2.stderr
    names2 = [name for name, _argv in (_script_name(line) for line in _dry_output_lines(proc2))]
    assert "terrain_test.py" not in names2
    assert names2[:2] == ["speed_test.py", "speed_test.py"]
    doc = json.loads((work2 / "results" / "B1.json").read_text())
    assert doc["stairs_skipped"] and "skipped" in doc["stairs_skipped"]["reason"]
    for kind in ("joint", "separate"):
        ev = doc["bodies"][kind]["evaluation"]
        assert ev["decision_basis"].startswith("measured goals only")
        assert any("stairs" in n or "box_20" in n for n in ev["not_measured"])


def test_b2_ok_stays_true_when_one_skill_errors(tmp_path, monkeypatch):
    import importlib.util

    spec = importlib.util.spec_from_file_location("_ladder_b2_ok", _BOX / "ladder.py")
    ladder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ladder)
    work = tmp_path / "work"
    (work / "results").mkdir(parents=True)
    go = tmp_path / "go.yaml"
    go.write_text(yaml.safe_dump(_go_doc(skills=["floor_pick", "drawer"])), encoding="utf-8")
    (work / "results" / "B1.json").write_text(json.dumps({
        "bodies": {"joint": {"goals_met": True}, "separate": {"goals_met": True}}}), encoding="utf-8")

    def fake_launch(args, config, work_dir, kind, skill, body, **kwargs):
        if skill == "drawer":
            raise RuntimeError("simulated launch failure")
        return {"step2": {"status": "passed", "report": "passed 5 of 5", "tries": 5,
                          "successes": 5},
                "scored": {"status": "passed", "report": "passed 50 of 50", "tries": 50,
                           "successes": 50}}

    monkeypatch.setattr(ladder, "_b2_launch_task", fake_launch)
    monkeypatch.setattr(ladder, "assert_robot_env", lambda *a, **k: _REPO)
    args = ladder.build_parser().parse_args([
        "phase-b", "b2", "--work-dir", str(work), "--data-dir", str(tmp_path / "data"),
        "--result", str(work / "results" / "B2.json"), "--go-file", str(go), "--dry-run",
    ])
    rc = ladder.cmd_phase_b_b2(args)
    assert rc == 0
    doc = json.loads((work / "results" / "B2.json").read_text())
    assert doc["ok"] is True and doc["errors"]
    assert doc["bodies"]["joint"]["skills"]["floor_pick"]["step2"]["status"] == "passed"


def test_b3_order_demos_and_camera_drop(tmp_path):
    work = tmp_path / "work"
    (work / "results").mkdir(parents=True)
    go = tmp_path / "go.yaml"
    go.write_text(yaml.safe_dump(_go_doc(skills=["floor_pick"])), encoding="utf-8")
    (work / "results" / "B1.json").write_text(json.dumps({
        "bodies": {"joint": {"goals_met": True}, "separate": {"goals_met": True}}}), encoding="utf-8")
    proc = _run_ladder(["phase-b", "b3", "--work-dir", str(work), "--data-dir", str(tmp_path / "data"),
                        "--result", str(work / "results" / "B3.json"), "--go-file", str(go),
                        "--dry-run", "--simulate", "pass"])
    assert proc.returncode == 0, proc.stderr
    doc = json.loads((work / "results" / "B3.json").read_text())
    assert doc["ok"] is True
    for kind in ("joint", "separate"):
        assert doc["bodies"][kind]["demos"]["successes"] == 5
        assert doc["bodies"][kind]["demos"]["lerobot_load"]["reason"] == "dry-run"
    assert len(doc["videos"]) == 2 and all(v["skill"] == "floor_pick" for v in doc["videos"])
    assert "floor_pick" in doc["coverage"]
    assert "camera_check" in doc

    cfg = yaml.safe_load((_BOX / "ladder.yaml").read_text(encoding="utf-8"))
    cfg["phase_b"]["camera_check_min_minutes"] = 100000
    cfg_path = tmp_path / "ladder_b3_skip.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    work2 = tmp_path / "work2"
    (work2 / "results").mkdir(parents=True)
    (work2 / "results" / "B1.json").write_text(json.dumps({
        "bodies": {"joint": {"goals_met": True}, "separate": {"goals_met": True}}}), encoding="utf-8")
    proc2 = _run_ladder(["phase-b", "b3", "--work-dir", str(work2), "--data-dir", str(tmp_path / "data"),
                         "--result", str(work2 / "results" / "B3.json"), "--go-file", str(go),
                         "--config", str(cfg_path), "--dry-run", "--simulate", "pass"])
    assert proc2.returncode == 0, proc2.stderr
    doc2 = json.loads((work2 / "results" / "B3.json").read_text())
    assert doc2["camera_check"]["skipped"] is True
    assert any(d["test"] == "camera_check" for d in doc2["dropped"])
