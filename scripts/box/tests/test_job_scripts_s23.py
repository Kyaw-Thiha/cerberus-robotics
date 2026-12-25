"""CPU tests for the S23 queue definition, job CLIs, go rule and package/provision paths."""

from __future__ import annotations

import importlib.util
import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[3]
_BOX = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from scripts.box import box_jobs
from scripts.box import queue_runner as qr


def _py() -> str:
    return sys.executable


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _parser_flags(path: Path) -> set[str]:
    text = path.read_text(encoding="utf-8")
    flags: set[str] = set()
    for match in re.finditer(r'add_argument\(\s*([^\)]*)\)', text, re.DOTALL):
        flags.update(re.findall(r'"(--[A-Za-z0-9_-]+)"', match.group(1)))
    return flags


def _assert_real_parser(script: str, argv: list[str]) -> None:
    path = _REPO / script
    assert path.is_file(), script
    used = {tok.split("=", 1)[0] for tok in argv if tok.startswith("--")}
    if script.endswith("train_whole_body.py"):
        mod = _load_module(path, "_twb_s23_parser_test")
        parsed, unknown = mod.build_parser().parse_known_args(
            [a for a in argv if a != "--headless"])
        assert not unknown, unknown
        return
    known = _parser_flags(path)
    assert used <= known, f"{script}: unknown flags {sorted(used - known)}"


def _dry_run_commands(tmp_path: Path, sub: str, extra: list[str],
                      results: dict[str, dict] | None = None) -> list[tuple[str, list[str]]]:
    work = tmp_path / "work"
    res = work / "results"
    res.mkdir(parents=True, exist_ok=True)
    data = tmp_path / "data"
    data.mkdir(parents=True, exist_ok=True)
    for name, doc in (results or {}).items():
        (res / f"{name}.json").write_text(json.dumps(doc), encoding="utf-8")
    env = {**os.environ, "QUEUE_RUN_ID": "dry-run"}
    proc = subprocess.run(
        [_py(), str(_BOX / "box_jobs.py"), sub, "--work-dir", str(work),
         "--data-dir", str(data), "--result", str(res / f"{sub}.json"), "--dry-run",
         *extra],
        capture_output=True, text=True, cwd=str(_REPO), env=env, check=False,
    )
    assert proc.returncode == 0, (sub, proc.stderr, proc.stdout)
    out: list[tuple[str, list[str]]] = []
    for line in proc.stdout.splitlines():
        if not line.startswith("[dry-run] ") or ": " not in line:
            continue
        payload = line[len("[dry-run] "):].split(": ", 1)[1]
        if not payload.startswith("bash "):
            continue
        parts = shlex.split(payload)
        inner = parts[2]
        if "isaaclab.sh -p " in inner:
            tail = inner.split("isaaclab.sh -p ", 1)[1]
            argv = shlex.split(tail)
            out.append((argv[0], argv[1:]))
    return out


def test_queue_s23_structure_limits_conditions_and_margins():
    spec = qr.load_queue(_BOX / "queue_s23.yaml")
    by_id = {j.id: j for j in spec.jobs}
    assert list(by_id) == ["J0", "J1", "J2", "J3", "J4", "J4B", "J5", "J6", "J7"]
    assert spec.sync["r2_prefix"] == "s23/box_a"
    assert spec.start_deadline_box_hour == pytest.approx(8.1)
    assert spec.stop_all_box_hour == pytest.approx(8.2)
    hours = {jid: j.timeout_s / 3600.0 for jid, j in by_id.items()}
    assert hours["J0"] == pytest.approx(1.0)
    assert hours["J1"] == pytest.approx(0.75)
    assert hours["J2"] == pytest.approx(1.1)
    assert hours["J3"] == pytest.approx(0.25)
    assert hours["J4"] == pytest.approx(3.15)
    assert hours["J4B"] == pytest.approx(3.15)
    assert hours["J5"] == pytest.approx(0.6)
    assert hours["J6"] == pytest.approx(0.8)
    assert hours["J7"] == pytest.approx(0.4)
    for jid in ("J4", "J4B"):
        assert by_id[jid].stop_by_box_hour == pytest.approx(6.5)
        assert by_id[jid].launch_margin_min == 12
        assert by_id[jid].min_minutes_left == 0
        assert by_id[jid].timeout_s / 60.0 - by_id[jid].launch_margin_min == pytest.approx(177.0)
    assert by_id["J2"].launch_margin_min == 9
    assert by_id["J2"].timeout_s / 60.0 - by_id["J2"].launch_margin_min == pytest.approx(57.0)
    for jid in ("J5", "J6", "J7"):
        assert by_id[jid].stop_by_box_hour is None
        assert by_id[jid].min_minutes_left == 0
    assert by_id["J7"].optional is True
    assert by_id["J0"].when is None
    assert by_id["J1"].needs_finished == ["J0"]
    assert by_id["J1"].when == "results/J0.json:queue_ok == true"
    assert by_id["J2"].needs_finished == ["J1"]
    assert by_id["J2"].when == "results/J1.json:s22_body_result == true"
    assert by_id["J3"].needs_finished == ["J2"]
    assert by_id["J3"].when == "results/J2.json:has_checkpoint == true"
    assert by_id["J4"].when == "results/J3.json:go == true"
    assert by_id["J4B"].when == "results/J3.json:go == false"
    assert by_id["J5"].needs_finished_any == ["J4", "J4B"]
    assert by_id["J6"].needs_finished == ["J5"]
    assert by_id["J7"].needs_finished == ["J6"]
    for job in spec.jobs:
        assert "scripts/box/box_jobs.py" in job.cmd
        assert job.max_parallel_group == "gpu"
    for jid in ("J2", "J4", "J4B"):
        normalized = " ".join(by_id[jid].cmd.split())
        assert "--stage long" in normalized, jid
        assert "--quick-test-minutes 60" in normalized, jid
    assert "from_jobs:J5,J4,J4B" in " ".join(by_id["J6"].cmd.split())
    assert "joint_body_v2_angle" in (_BOX / "go_rule_s23.yaml").read_text(encoding="utf-8")


def _metrics(no_fall: float = 0.99, angle: float = 30.0, pos: float = 0.04):
    return {
        name: {"no_fall_rate": no_fall, "angle_median_deg": angle,
               "position_median_m": pos}
        for name in ("standing_normal", "standing_low", "walking_reach")
    }


def test_go_rule_pure_function_variants_and_thresholds_from_yaml():
    rule = box_jobs.load_go_rule(_BOX / "go_rule_s23.yaml")
    baseline = _metrics()
    candidate = _metrics(no_fall=0.97, angle=20.0, pos=0.05)
    result = box_jobs.evaluate_go_rule(rule, baseline, candidate)
    assert result["go"] is True and result["variant"] is None
    assert result["config"] == "joint_body_v2"
    assert result["conditions"]["no_fall"]["standing_low"]["ok"] is True
    assert result["conditions"]["angle"]["ratio"] == pytest.approx(20.0 / 30.0)
    assert result["conditions"]["position"]["delta_m"] == pytest.approx(0.01)

    angle_fail = _metrics(no_fall=0.97, angle=25.0, pos=0.05)
    res = box_jobs.evaluate_go_rule(rule, baseline, angle_fail)
    assert res["go"] is False and res["variant"] == "joint_body_v2_angle"
    assert res["config"] == "joint_body_v2_angle"
    assert res["failed_conditions"] == ["angle:standing_normal"]

    fall_fail = _metrics(no_fall=0.97, angle=20.0, pos=0.05)
    fall_fail["standing_low"]["no_fall_rate"] = 0.94
    res = box_jobs.evaluate_go_rule(rule, baseline, fall_fail)
    assert res["go"] is False and res["variant"] == "joint_body_v2_steady"
    assert res["config"] == "joint_body_v2_steady"
    assert "no_fall:standing_low" in res["failed_conditions"]

    pos_fail = _metrics(no_fall=0.97, angle=20.0, pos=0.07)
    res = box_jobs.evaluate_go_rule(rule, baseline, pos_fail)
    assert res["go"] is False and res["variant"] == "joint_body_v2_steady"
    assert "position:standing_normal" in res["failed_conditions"]

    both = _metrics(no_fall=0.97, angle=25.0, pos=0.07)
    res = box_jobs.evaluate_go_rule(rule, baseline, both)
    assert res["variant"] == "joint_body_v2_steady"

    stricter = json.loads(json.dumps(rule))
    stricter["angle_min_reduction"] = 0.5
    res = box_jobs.evaluate_go_rule(stricter, baseline, candidate)
    assert res["go"] is False and res["variant"] == "joint_body_v2_angle"


def _body_doc(body: str, no_fall: float, angle: float, pos: float) -> dict:
    scenarios = {}
    for name in ("standing_normal", "standing_low", "walking_reach"):
        scenarios[name] = {
            "no_fall_rate": no_fall,
            "reached_rate": 0.9,
            "hand_position_error_m": {"median": pos},
            "hand_orientation_error_deg": {"median": angle},
        }
    return {"schema": 1, "script": "body_test", "status": "MEASURED",
            "bodies": {body: {"scenarios": scenarios}}}


def _go_fixture(tmp_path: Path, *, measured: bool = True) -> tuple[Path, Path, Path]:
    work = tmp_path / "work"
    data = tmp_path / "data"
    res = work / "results"
    res.mkdir(parents=True, exist_ok=True)
    data.mkdir(parents=True, exist_ok=True)
    ckpt = work / "runs" / "J2" / "train" / "model_10.pt"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    ckpt.write_text("ckpt", encoding="utf-8")
    (res / "J2.json").write_text(json.dumps({"last_checkpoint": str(ckpt)}), encoding="utf-8")
    baseline = work / "runs" / "body_test_full" / (
        f"body_test_{box_jobs.JOINT_BODY}.json")
    baseline.parent.mkdir(parents=True, exist_ok=True)
    baseline.write_text(json.dumps(_body_doc(box_jobs.JOINT_BODY, 0.99, 30.0, 0.04)),
                        encoding="utf-8")
    return work, data, res


@pytest.mark.parametrize("candidate, go, config", [
    ((0.97, 20.0, 0.05), True, "joint_body_v2"),
    ((0.97, 25.0, 0.05), False, "joint_body_v2_angle"),
    ((0.94, 20.0, 0.05), False, "joint_body_v2_steady"),
])
def test_go_no_go_command_writes_inputs_conditions_variant(tmp_path, monkeypatch,
                                                            candidate, go, config):
    work, data, res = _go_fixture(tmp_path)
    calls: list[str] = []
    no_fall, angle, pos = candidate

    def fake_run_inner(label, inner, log_path, **kwargs):
        calls.append(inner)
        pre = json.loads((res / "J3.json").read_text(encoding="utf-8"))
        assert pre["go"] is True and pre["measured"] is False
        assert pre["note"] == "J3 not measured" and pre["config"] == "joint_body_v2"
        out = work / "runs" / "J3" / "body_test"
        out.mkdir(parents=True, exist_ok=True)
        (out / f"body_test_{box_jobs.JOINT_BODY_V2}.json").write_text(
            json.dumps(_body_doc(box_jobs.JOINT_BODY_V2, no_fall, angle, pos)),
            encoding="utf-8")
        return 0, ""

    monkeypatch.setattr(box_jobs, "run_inner", fake_run_inner)
    rc = box_jobs.main(["go_no_go", "--work-dir", str(work), "--data-dir", str(data),
                        "--result", str(res / "J3.json")])
    assert rc == 0
    doc = json.loads((res / "J3.json").read_text(encoding="utf-8"))
    assert doc["job"] == "J3" and doc["status"] == "OK"
    assert doc["go"] is go and doc["config"] == config and doc["measured"] is True
    assert doc["inputs"]["baseline"]["standing_normal"]["angle_median_deg"] == 30.0
    assert doc["inputs"]["candidate"]["standing_normal"]["angle_median_deg"] == angle
    assert "no_fall" in doc["conditions"] and "angle" in doc["conditions"]
    assert "position" in doc["conditions"]
    inner = calls[0]
    assert f"--body {box_jobs.JOINT_BODY_V2}" in inner
    assert "--scenarios standing_normal,standing_low,walking_reach" in inner
    assert "--n-override 256" in inner
    ckpt = work / "runs" / "J2" / "train" / "model_10.pt"
    assert f"--checkpoint {box_jobs.JOINT_BODY_V2}={box_jobs.to_container(ckpt, data)}" in inner


def test_go_no_go_crash_writes_go_true_not_measured(tmp_path, monkeypatch):
    work, data, res = _go_fixture(tmp_path)

    def fake_run_inner(label, inner, log_path, **kwargs):
        pre = json.loads((res / "J3.json").read_text(encoding="utf-8"))
        assert pre["go"] is True and pre["measured"] is False
        assert pre["note"] == "J3 not measured" and pre["status"] == "FAILED"
        return 139, "Segmentation fault"

    monkeypatch.setattr(box_jobs, "run_inner", fake_run_inner)
    rc = box_jobs.main(["go_no_go", "--work-dir", str(work), "--data-dir", str(data),
                        "--result", str(res / "J3.json")])
    assert rc == 1
    doc = json.loads((res / "J3.json").read_text(encoding="utf-8"))
    assert doc["status"] == "FAILED"
    assert doc["go"] is True and doc["measured"] is False
    assert doc["note"] == "J3 not measured"
    assert doc["config"] == "joint_body_v2"


def test_j0_video_failure_does_not_block_training_proof(tmp_path, monkeypatch):
    work = tmp_path / "work"
    data = tmp_path / "data"
    res = work / "results"
    res.mkdir(parents=True)
    calls: list[str] = []

    def fake_run_inner(label, inner, log_path, **kwargs):
        calls.append(label)
        smoke = work / "runs" / "J0" / "smoke" / "smoke_result.json"
        if label == "J0_smoke":
            smoke.parent.mkdir(parents=True, exist_ok=True)
            smoke.write_text(json.dumps({"smoke_ok": True, "status": "OK"}),
                              encoding="utf-8")
        elif label == "J0_body_test":
            out = work / "runs" / "J0" / "body_test"
            out.mkdir(parents=True, exist_ok=True)
            (out / f"body_test_{box_jobs.JOINT_BODY}.json").write_text(
                json.dumps(_body_doc(box_jobs.JOINT_BODY, 0.99, 30.0, 0.04)),
                encoding="utf-8")
        elif label == "J0_video":
            return 1, "video clip failed"
        elif label == "J0_forced_crash":
            return 0, "retried-ok\nlaunch 2/4\nLAUNCH_FAIL\n"
        return 0, ""

    monkeypatch.setattr(box_jobs, "run_inner", fake_run_inner)
    rc = box_jobs.main(["setup_proof_s23", "--work-dir", str(work),
                        "--data-dir", str(data), "--result", str(res / "J0.json")])
    assert rc == 0
    doc = json.loads((res / "J0.json").read_text(encoding="utf-8"))
    assert doc["status"] == "OK"
    assert doc["video_ok"] is False
    assert doc["smoke_ok"] is True and doc["body_test_ok"] is True
    assert doc["forced_crash_retried"] is True
    assert doc["upload_check"] == "results/J0_probe.txt"
    assert (work / "results" / "J0_probe.txt").is_file()
    assert calls == ["J0_smoke", "J0_body_test", "J0_video", "J0_forced_crash"]


def _train_writer(work: Path, job_id: str, *, status: str = "OK", export_ok: bool = True):
    run_dir = work / "runs" / job_id / "train"

    def write(inner: str) -> None:
        ckpt = run_dir / "model_10.pt"
        ckpt.write_text("ckpt", encoding="utf-8")
        payload = {"status": status, "last_checkpoint": str(ckpt), "export_ok": export_ok,
                   "updates_per_hour": 600.0, "num_envs": 4096, "minutes": 10.0,
                   "updates_done": 100, "short_ok": True, "stopped_by_time": False,
                   "stage_log": [{"stage": "short"}]}
        (run_dir / "training_result.json").write_text(json.dumps(payload), encoding="utf-8")
    return write


def test_train_first_start_uses_seed_and_fresh_clock_and_export_failure_does_not_block(
        tmp_path, monkeypatch):
    work = tmp_path / "work"
    data = tmp_path / "data"
    res = work / "results"
    res.mkdir(parents=True)
    seed = data / "s22" / "checkpoints" / "s22_model_3494.pt"
    seed.parent.mkdir(parents=True)
    seed.write_text("seed", encoding="utf-8")
    calls: list[str] = []
    writer = _train_writer(work, "J2", export_ok=False)

    def fake_run_inner(label, inner, log_path, **kwargs):
        calls.append(inner)
        writer(inner)
        return 0, ""

    monkeypatch.setattr(box_jobs, "run_inner", fake_run_inner)
    rc = box_jobs.main(["train", "--work-dir", str(work), "--data-dir", str(data),
                        "--result", str(res / "J2.json"), "--job-id", "J2",
                        "--config", "joint_body_v2", "--stage", "long",
                        "--seed", "data:s22/checkpoints/s22_model_3494.pt",
                        "--quick-test-minutes", "60", "--max-minutes", "57"])
    assert rc == 0
    inner = calls[0]
    assert f"--resume {box_jobs.to_container(seed, data)}" in inner
    assert "--fresh-clock" in inner
    assert "--init" not in inner
    assert "--stage long" in inner and "--quick-test-minutes 60" in inner
    assert "--max-minutes 57" in inner
    doc = json.loads((res / "J2.json").read_text(encoding="utf-8"))
    assert doc["status"] == "OK" and doc["export_ok"] is False
    assert doc["fresh_clock"] is True and doc["has_checkpoint"] is True
    assert Path(doc["last_checkpoint"]).is_file()


@pytest.mark.parametrize("job_id, config", [
    ("J4", "joint_body_v2"),
    ("J4B", "joint_body_v2_angle"),
])
def test_j4_and_j4b_crash_retry_resumes_own_checkpoint_without_fresh_clock_on_real_command_line(
        tmp_path, monkeypatch, job_id, config):
    work = tmp_path / "work"
    data = tmp_path / "data"
    res = work / "results"
    res.mkdir(parents=True)
    other = tmp_path / "j2_model.pt"
    other.write_text("j2", encoding="utf-8")
    (res / "J2.json").write_text(json.dumps({"last_checkpoint": str(other)}), encoding="utf-8")
    (res / "J3.json").write_text(json.dumps({"go": False, "config": config}), encoding="utf-8")
    own_dir = work / "runs" / job_id / "train"
    own_dir.mkdir(parents=True)
    own = own_dir / "model_5.pt"
    own.write_text("own", encoding="utf-8")
    calls: list[str] = []
    writer = _train_writer(work, job_id)

    def fake_run_inner(label, inner, log_path, **kwargs):
        calls.append(inner)
        writer(inner)
        return 0, ""

    monkeypatch.setattr(box_jobs, "run_inner", fake_run_inner)
    extra = (["--config", config, "--from-job", "J2"] if job_id == "J4" else
             ["--config-from", "results/J3.json:config",
              "--seed", "data:s22/checkpoints/s22_model_3494.pt"])
    rc = box_jobs.main(["train", "--work-dir", str(work), "--data-dir", str(data),
                        "--result", str(res / f"{job_id}.json"), "--job-id", job_id,
                        "--stage", "long", "--quick-test-minutes", "60",
                        "--max-minutes", "120", *extra])
    assert rc == 0
    inner = calls[0]
    assert f"--config {config}" in inner
    assert f"--resume {box_jobs.to_container(own, data)}" in inner
    assert "--fresh-clock" not in inner
    assert str(other) not in inner
    assert "--max-minutes 120" in inner
    doc = json.loads((res / f"{job_id}.json").read_text(encoding="utf-8"))
    assert doc["fresh_clock"] is False
    assert str(doc["resumed_from"]).startswith("own:")


def test_train_first_start_from_job_uses_fresh_clock(tmp_path, monkeypatch):
    work = tmp_path / "work"
    data = tmp_path / "data"
    res = work / "results"
    res.mkdir(parents=True)
    seed = work / "runs" / "J2" / "train" / "model_100.pt"
    seed.parent.mkdir(parents=True)
    seed.write_text("j2", encoding="utf-8")
    (seed.parent / "model_150.pt.tmp").write_text("partial", encoding="utf-8")
    calls: list[str] = []
    writer = _train_writer(work, "J4")

    def fake_run_inner(label, inner, log_path, **kwargs):
        calls.append(inner)
        writer(inner)
        return 0, ""

    monkeypatch.setattr(box_jobs, "run_inner", fake_run_inner)
    rc = box_jobs.main(["train", "--work-dir", str(work), "--data-dir", str(data),
                        "--result", str(res / "J4.json"), "--job-id", "J4",
                        "--config", "joint_body_v2", "--stage", "long", "--from-job", "J2",
                        "--max-minutes", "177"])
    assert rc == 0
    inner = calls[0]
    assert f"--resume {box_jobs.to_container(seed, data)}" in inner
    assert "--fresh-clock" in inner
    assert "--max-minutes 177" in inner
    doc = json.loads((res / "J4.json").read_text(encoding="utf-8"))
    assert doc["checkpoint_note"] == "disk_fallback:runs/J2/train/model_100.pt"


@pytest.mark.parametrize("variant", ["joint_body_v2_angle", "joint_body_v2_steady"])
def test_train_config_from_j3_variant(tmp_path, variant):
    cmds = _dry_run_commands(
        tmp_path / variant, "train",
        ["--job-id", "J4B", "--config-from", "results/J3.json:config", "--stage", "long",
         "--seed", "data:s22/checkpoints/s22_model_3494.pt", "--quick-test-minutes", "60",
         "--max-minutes", "177"],
        results={"J3": {"go": False, "config": variant}},
    )
    assert len(cmds) == 1
    script, argv = cmds[0]
    assert script.endswith("train_whole_body.py")
    assert argv[argv.index("--config") + 1] == variant
    assert "--fresh-clock" in argv
    _assert_real_parser(script, argv)


def test_j6_uses_j4_checkpoint_when_j5_result_missing(tmp_path):
    ckpt = tmp_path / "j4.pt"
    ckpt.write_text("ckpt", encoding="utf-8")
    cmds = _dry_run_commands(
        tmp_path / "fallback", "body_videos",
        ["--job-id", "J6", "--out-subdir", "J6", "--body-json-subdir", "body_test_full",
         "--body", box_jobs.JOINT_BODY, box_jobs.JOINT_BODY_V2,
         "--checkpoint", f"{box_jobs.JOINT_BODY}=data:s22/checkpoints/s22_model_3494.pt",
         "--checkpoint", f"{box_jobs.JOINT_BODY_V2}=from_jobs:J5,J4,J4B"],
        results={"J4": {"last_checkpoint": str(ckpt)}},
    )
    assert len(cmds) == 1
    script, argv = cmds[0]
    _assert_real_parser(script, argv)
    assert f"{box_jobs.JOINT_BODY_V2}={ckpt}" in argv


def test_checkpoint_from_jobs_prefers_result_then_newest_disk_checkpoint(tmp_path):
    work = tmp_path / "work"
    res = work / "results"
    res.mkdir(parents=True)
    train = work / "runs" / "J4" / "train"
    train.mkdir(parents=True)
    older = train / "model_40.pt"
    newer = train / "model_100.pt"
    partial = train / "model_150.pt.tmp"
    for path in (older, newer, partial):
        path.write_text("ckpt", encoding="utf-8")
    (res / "J4.json").write_text(json.dumps({"last_checkpoint": str(partial)}),
                                 encoding="utf-8")
    assert box_jobs._checkpoint_from_jobs(work, ["J4"]) == newer
    path, note = box_jobs._checkpoint_from_job(work, "J4")
    assert path == newer
    assert note == "disk_fallback:runs/J4/train/model_100.pt"
    (res / "J4.json").write_text(json.dumps({"last_checkpoint": str(older)}),
                                 encoding="utf-8")
    assert box_jobs._checkpoint_from_jobs(work, ["J4"]) == older


def test_j4_killed_without_result_j5_tests_newest_disk_ckpt_and_j6_films_same(
        tmp_path, monkeypatch):
    work = tmp_path / "work"
    data = tmp_path / "data"
    res = work / "results"
    res.mkdir(parents=True)
    data.mkdir(parents=True)
    v1_ckpt = data / "s22" / "checkpoints" / "s22_model_3494.pt"
    v1_ckpt.parent.mkdir(parents=True)
    v1_ckpt.write_text("ckpt", encoding="utf-8")
    train = work / "runs" / "J4" / "train"
    train.mkdir(parents=True)
    old = train / "model_40.pt"
    newest = train / "model_100.pt"
    partial = train / "model_150.pt.tmp"
    for path in (old, newest, partial):
        path.write_text("ckpt", encoding="utf-8")
    calls: list[str] = []
    j5_prewritten: list[dict] = []

    def fake_run_inner(label, inner, log_path, **kwargs):
        calls.append(inner)
        if "eval/body_test.py" in inner:
            j5_prewritten.append(json.loads((res / "J5.json").read_text(encoding="utf-8")))
            return 1, "partial body test"
        if "eval/body_videos.py" in inner:
            return 1, "partial video"
        return 0, ""

    monkeypatch.setattr(box_jobs, "run_inner", fake_run_inner)
    rc5 = box_jobs.main([
        "body_test", "--work-dir", str(work), "--data-dir", str(data),
        "--result", str(res / "J5.json"), "--job-id", "J5",
        "--out-subdir", "body_test_full", "--body", box_jobs.JOINT_BODY_V2,
        "--checkpoint", f"{box_jobs.JOINT_BODY_V2}=from_jobs:J4,J4B",
    ])
    assert rc5 == 1
    doc5 = json.loads((res / "J5.json").read_text(encoding="utf-8"))
    assert doc5["status"] == "FAILED" and doc5["complete"] is False
    assert doc5["last_checkpoint"] == str(newest)
    assert doc5["checkpoints"][box_jobs.JOINT_BODY_V2] == str(newest)
    assert "disk_fallback:runs/J4/train/model_100.pt" in (
        doc5["checkpoint_notes"][box_jobs.JOINT_BODY_V2])
    assert j5_prewritten and j5_prewritten[0]["last_checkpoint"] == str(newest)
    assert f"--checkpoint {box_jobs.JOINT_BODY_V2}={box_jobs.to_container(newest, data)}" in calls[0]

    rc6 = box_jobs.main([
        "body_videos", "--work-dir", str(work), "--data-dir", str(data),
        "--result", str(res / "J6.json"), "--job-id", "J6", "--out-subdir", "J6",
        "--body-json-subdir", "body_test_full",
        "--body", box_jobs.JOINT_BODY, box_jobs.JOINT_BODY_V2,
        "--checkpoint", f"{box_jobs.JOINT_BODY}=data:s22/checkpoints/s22_model_3494.pt",
        "--checkpoint", f"{box_jobs.JOINT_BODY_V2}=from_jobs:J5,J4,J4B",
    ])
    assert rc6 == 1
    doc6 = json.loads((res / "J6.json").read_text(encoding="utf-8"))
    assert doc6["checkpoints"][box_jobs.JOINT_BODY_V2] == str(newest)
    assert doc6["checkpoint_notes"][box_jobs.JOINT_BODY_V2] == "from_jobs:J5:result"
    assert f"--checkpoint {box_jobs.JOINT_BODY_V2}={box_jobs.to_container(newest, data)}" in calls[1]


def test_every_s23_job_dry_run_uses_real_script_parser(tmp_path):
    cases: list[tuple[str, list[str], dict[str, dict]]] = [
        ("setup_proof_s23", [], {}),
        ("body_test", ["--job-id", "J1", "--out-subdir", "body_test_full",
                       "--body", box_jobs.JOINT_BODY, box_jobs.V21_BODY,
                       "--checkpoint", f"{box_jobs.JOINT_BODY}=data:s22/checkpoints/s22_model_3494.pt",
                       "--checkpoint", f"{box_jobs.V21_BODY}=data:s22/checkpoints/v21_model_20513.pt"],
         {}),
        ("body_test", ["--job-id", "J5", "--out-subdir", "body_test_full",
                       "--body", box_jobs.JOINT_BODY_V2,
                       "--checkpoint", f"{box_jobs.JOINT_BODY_V2}=from_jobs:J4,J4B"],
         {"J4": {"last_checkpoint": str(tmp_path / "j4.pt")}}),
        ("go_no_go", [], {"J2": {"last_checkpoint": str(tmp_path / "j2.pt")}}),
        ("train", ["--job-id", "J2", "--config", "joint_body_v2", "--stage", "short",
                   "--seed", "data:s22/checkpoints/s22_model_3494.pt", "--max-minutes", "57"],
         {}),
        ("train", ["--job-id", "J4", "--config", "joint_body_v2", "--stage", "long",
                   "--from-job", "J2", "--max-minutes", "177"],
         {"J2": {"last_checkpoint": str(tmp_path / "j2.pt")}}),
        ("body_videos", ["--job-id", "J6", "--out-subdir", "J6",
                         "--body-json-subdir", "body_test_full",
                         "--body", box_jobs.JOINT_BODY, box_jobs.JOINT_BODY_V2,
                         "--checkpoint", f"{box_jobs.JOINT_BODY}=data:s22/checkpoints/s22_model_3494.pt",
                         "--checkpoint", f"{box_jobs.JOINT_BODY_V2}=from_jobs:J5,J4,J4B"],
         {"J4": {"last_checkpoint": str(tmp_path / "j4.pt")}}),
        ("camera_stills", ["--job-id", "J7"], {}),
    ]
    for name in ("j2.pt", "j4.pt", "j5.pt"):
        (tmp_path / name).write_text("ckpt", encoding="utf-8")
    for i, (sub, extra, results) in enumerate(cases):
        cmds = _dry_run_commands(tmp_path / f"case{i}_{sub}", sub, extra, results=results)
        assert cmds, f"{sub}: no container command printed"
        for script, argv in cmds:
            _assert_real_parser(script, argv)
            if "--config" in argv:
                # The parser accepts any name; the trainer needs both config files to exist.
                config = argv[argv.index("--config") + 1]
                assert (_REPO / f"policy/locomotion/tasks/whole_body_v1/configs/{config}.yaml").is_file(), config
                assert (_REPO / f"policy/locomotion/plugins/jeplo_lab3/configs/whole_body_{config}.yaml").is_file(), config
            assert script in (
                "scripts/box/box_task_probe.py",
                "scripts/box/camera_stills.py",
                "policy/locomotion/plugins/jeplo_lab3/rl/train_whole_body.py",
                "policy/locomotion/eval/body_test.py",
                "policy/locomotion/eval/body_videos.py",
            )


def test_s24_provision_and_package_paths_are_s24(tmp_path):
    script = (_BOX / "provision.sh").read_text(encoding="utf-8")
    assert "s22_status" not in script and "s23_status" not in script
    assert "queue_s22.yaml" not in script and "queue_s23.yaml" not in script
    assert "queue_s25.yaml" in script
    env = {**os.environ, "R2_ACCOUNT_ID": "acct", "R2_ACCESS_KEY_ID": "key",
           "R2_SECRET_ACCESS_KEY": "SECRETVALUE1234567890", "R2_BUCKET": "bucket"}
    proc = subprocess.run(
        ["bash", str(_BOX / "provision.sh"), "--commit", "b" * 40, "--dry-run",
         "--repo-dir", str(tmp_path / "repo"), "--data-dir", str(tmp_path / "data"),
         "--work-dir", str(tmp_path / "workdir")],
        capture_output=True, text=True, env=env, cwd=str(_REPO), check=False)
    assert proc.returncode == 0, proc.stderr
    assert "SECRETVALUE1234567890" not in proc.stdout + proc.stderr
    assert str(tmp_path / "workdir") in proc.stdout
    assert "s25/box_a" in proc.stdout
    assert "s25/code/" in proc.stdout
    pkg = (_BOX / "package.sh").read_text(encoding="utf-8")
    assert "--v2-ckpt" in pkg and "--target-pool-v3" in pkg
    assert "model_5983.pt" in pkg and "target_pool.npz" in pkg
    assert "/home/" not in pkg
