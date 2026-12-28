"""CPU tests for the S22 queue definition, job CLIs, package and provision scripts."""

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

SCRATCH = Path(os.environ.get("S22_SCRATCH", "s22_scratch_not_set"))
PKG_SCRATCH = SCRATCH / "queue"
# Built from parts: the packager would otherwise refuse this very file.
_PEM_HEADER = "-" * 5 + "BEGIN RSA PRIVATE KEY" + "-" * 5
_SECRET_NAME = "R2_SECRET" + "_ACCESS_KEY"


def _py() -> str:
    return sys.executable


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_queue_s22_structure_limits_margins_and_one_gpu_job(tmp_path):
    spec = qr.load_queue(_BOX / "queue_s22.yaml")
    by_id = {j.id: j for j in spec.jobs}
    assert list(by_id) == ["J0", "J1", "J2", "J3", "J4", "J5", "J5D", "J6", "J7"]
    assert spec.sync["r2_prefix"] == "s22/box_a"
    assert all(j.max_parallel_group == "gpu" for j in spec.jobs)
    hours = {jid: j.timeout_s / 3600.0 for jid, j in by_id.items()}
    assert hours["J0"] == pytest.approx(1.3)
    assert hours["J1"] == pytest.approx(0.5)
    assert hours["J2"] == pytest.approx(1.5)
    assert hours["J3"] == pytest.approx(0.5)
    assert hours["J4"] == pytest.approx(1.1)
    assert hours["J5"] == pytest.approx(4.5)
    assert hours["J5D"] == pytest.approx(1.5)
    assert hours["J6"] == pytest.approx(0.8)
    assert hours["J7"] == pytest.approx(0.4)
    assert by_id["J5"].stop_by_box_hour == pytest.approx(9.3)
    assert by_id["J5"].min_minutes_left == 60
    assert by_id["J5"].launch_margin_min == 12
    assert by_id["J5D"].launch_margin_min == 12
    assert by_id["J4"].launch_margin_min == 9
    assert by_id["J1"].when == ["results/J0.json:queue_ok == true"] or \
        by_id["J1"].when == "results/J0.json:queue_ok == true"
    assert by_id["J1"].needs_finished == ["J0"]
    assert by_id["J2"].needs_finished == ["J1"] and by_id["J2"].when is None
    assert by_id["J3"].when == "results/J1.json:setup_ok == true"
    assert by_id["J4"].when == "results/J3.json:smoke_ok == true"
    assert by_id["J5"].needs_finished == ["J1", "J2", "J4"]
    assert len(by_id["J5"].when) == 3
    assert by_id["J5D"].needs_finished == ["J4"]
    assert by_id["J5D"].when == "results/J4.json:short_ok == false"
    assert by_id["J6"].needs_finished == ["J5"]
    assert by_id["J7"].needs_finished_any == ["J6", "J5D"]
    for job in spec.jobs:
        assert "scripts/box/box_jobs.py" in job.cmd
    for gone in ("T0.py", "T1.py", "T2.py", "T3.py", "T4.py", "T5.py", "T9.py",
                 "gate_eval_legs.py", "smoke_all.py", "queue.yaml", "build_bank.py"):
        assert not (_BOX / gone).exists(), gone


def test_queue_s22_runner_dry_run_table_prints_all_jobs(tmp_path):
    proc = subprocess.run(
        [_py(), str(_BOX / "queue_runner.py"), "--queue", str(_BOX / "queue_s22.yaml"),
         "--work-dir", str(tmp_path / "work"), "--dry-run"],
        capture_output=True, text=True, cwd=str(_REPO), check=False,
    )
    assert proc.returncode == 0, proc.stderr
    for jid in ("J0", "J1", "J2", "J3", "J4", "J5", "J5D", "J6", "J7"):
        assert jid in proc.stdout
    assert "group=gpu" in proc.stdout


def _dry_run_commands(tmp_path: Path, sub: str, extra: list[str] | None = None) -> list[tuple[str, list[str]]]:
    work = tmp_path / "work"
    results = work / "results"
    results.mkdir(parents=True, exist_ok=True)
    data = tmp_path / "data"
    ckpt = tmp_path / "j4.pt"
    ckpt.write_text("ckpt", encoding="utf-8")
    (results / "J1.json").write_text(json.dumps({"setup_ok": True}), encoding="utf-8")
    (results / "J3.json").write_text(json.dumps({"smoke_ok": True, "num_envs": 4096}),
                                     encoding="utf-8")
    (results / "J4.json").write_text(json.dumps({"short_ok": True,
                                                 "last_checkpoint": str(ckpt)}), encoding="utf-8")
    env = {**os.environ, "QUEUE_RUN_ID": "dry-run"}
    argv = [_py(), str(_BOX / "box_jobs.py"), sub, "--work-dir", str(work),
            "--data-dir", str(data), "--result", str(results / f"{sub}.json"), "--dry-run",
            *(extra or [])]
    proc = subprocess.run(argv, capture_output=True, text=True, cwd=str(_REPO), env=env,
                          check=False)
    assert proc.returncode == 0, (sub, proc.stderr, proc.stdout)
    out: list[tuple[str, list[str]]] = []
    for line in proc.stdout.splitlines():
        if not line.startswith("[dry-run] ") or ": " not in line:
            continue
        payload = line[len("[dry-run] "):].split(": ", 1)[1]
        if not payload.startswith("bash "):
            continue
        parts = shlex.split(payload)
        assert parts[:2] == ["bash", str(_REPO / "scripts/host/vm_container.sh")]
        inner = parts[2]
        if "isaaclab.sh -p " in inner:
            tail = inner.split("isaaclab.sh -p ", 1)[1]
            argv2 = shlex.split(tail)
            out.append((argv2[0], argv2[1:]))
    return out


def _flag_tokens(argv: list[str]) -> set[str]:
    flags: set[str] = set()
    for tok in argv:
        if tok.startswith("--"):
            flags.add(tok.split("=", 1)[0])
    return flags


def _parser_flags(path: Path) -> set[str]:
    text = path.read_text(encoding="utf-8")
    flags: set[str] = set()
    for match in re.finditer(r'add_argument\(\s*([^\)]*)\)', text, re.DOTALL):
        flags.update(re.findall(r'"(--[A-Za-z0-9_-]+)"', match.group(1)))
    return flags


def _assert_flags_known(script: str, argv: list[str]) -> None:
    path = _REPO / script
    assert path.is_file(), script
    used = _flag_tokens(argv)
    if script.endswith("train_whole_body.py"):
        mod = _load_module(path, "_twb_parser_test")
        parsed, unknown = mod.build_parser().parse_known_args(argv)
        assert not unknown, unknown
        assert parsed.stage in ("short", "long") or parsed.smoke or parsed.probe
    elif script.endswith("box_task_probe.py"):
        mod = _load_module(path, "_probe_parser_test")
        mod.build_parser().parse_args(argv)
    else:
        known = _parser_flags(path)
        assert used <= known, f"{script}: unknown flags {sorted(used - known)}"


def test_every_job_dry_run_calls_real_scripts_with_known_flags(tmp_path):
    cases = {
        "setup_proof": [],
        "setup_check": [],
        "fall_test": [],
        "smoke_probe": [],
        "short_run": ["--max-minutes", "57"],
        "debug_run": ["--max-minutes", "78"],
        "long_run": ["--max-minutes", "200"],
        "body_test": [],
        "body_videos": [],
    }
    for sub, extra in cases.items():
        cmds = _dry_run_commands(tmp_path / sub, sub, extra)
        assert cmds, f"{sub}: no container command printed"
        for script, argv in cmds:
            _assert_flags_known(script, argv)
            assert script in ("scripts/box/box_task_probe.py",
                              "policy/locomotion/plugins/jeplo_lab3/rl/train_whole_body.py",
                              "policy/locomotion/eval/body_setup_check.py",
                              "policy/locomotion/eval/body_fall_test.py",
                              "policy/locomotion/eval/body_test.py",
                              "policy/locomotion/eval/body_videos.py")


def test_job_commands_use_vm_container_kit_retry_and_started_marker(tmp_path):
    for sub, extra in (("short_run", ["--max-minutes", "57"]),
                       ("smoke_probe", []),
                       ("body_test", [])):
        cmds = _dry_run_commands(tmp_path / sub, sub, extra)
        scripts = [s for s, _ in cmds]
        if sub == "smoke_probe":
            assert scripts.count("policy/locomotion/plugins/jeplo_lab3/rl/train_whole_body.py") >= 4
        work = tmp_path / sub / "work"
        proc = subprocess.run(
            [_py(), str(_BOX / "box_jobs.py"), sub, "--work-dir", str(work),
             "--data-dir", str(tmp_path / sub / "data"), "--result", str(tmp_path / "x.json"),
             "--dry-run", *(extra or [])],
            capture_output=True, text=True, cwd=str(_REPO),
            env={**os.environ, "QUEUE_RUN_ID": "r"}, check=False)
        assert "scripts/host/vm_container.sh" in proc.stdout
        assert "scripts/host/kit_retry.sh" in proc.stdout
        assert "CERBERUS_STARTUP_WINDOW_S=1500" in proc.stdout
        assert "CERBERUS_MAX_LAUNCHES=4" in proc.stdout
        if sub in ("short_run", "smoke_probe"):
            assert "[train_whole_body] STARTED" in proc.stdout
            assert "--smoke" in proc.stdout or "--stage short" in proc.stdout


def test_failed_j5_with_last_checkpoint_still_feeds_j6(tmp_path):
    work = tmp_path / "work"
    results = work / "results"
    results.mkdir(parents=True, exist_ok=True)
    ckpt = tmp_path / "model_250.pt"
    ckpt.write_text("ckpt", encoding="utf-8")
    (results / "J5.json").write_text(json.dumps(
        {"job": "J5", "status": "FAILED", "last_checkpoint": str(ckpt)}), encoding="utf-8")
    calls: list[str] = []

    def fake_run_inner(label, inner, log_path, **kwargs):
        calls.append(inner)
        return 0, ""

    orig = box_jobs.run_inner
    box_jobs.run_inner = fake_run_inner
    try:
        rc = box_jobs.main(["body_test", "--work-dir", str(work), "--data-dir", str(tmp_path / "data"),
                            "--result", str(results / "J6.json")])
    finally:
        box_jobs.run_inner = orig
    assert rc == 1  # checked but no JSON written by fake run
    assert calls and "body_test.py" in calls[0]
    assert f"{box_jobs.JOINT_BODY}={box_jobs.to_container(ckpt, tmp_path / 'data')}" in calls[0]


def test_provision_dry_run_no_secret_and_clean_rclone_handling(tmp_path):
    script = (_BOX / "provision.sh").read_text(encoding="utf-8")
    assert "curl -fsSL https://rclone.org/install.sh | bash" not in script
    assert "check --one-way --size-only \"$TMP/code.tar.gz\"" not in script
    assert "cp -a \"$TMP/unpack/repo/outputs/.\"" in script
    assert "umask 077" in script and "chmod 600 \"$R2_CONFIG\"" in script
    secret = "SUPERSECRETVALUE1234567890"
    agent = "AGENTVALUE1234567890"
    env = {
        **os.environ,
        "R2_ACCOUNT_ID": "acct1234",
        "R2_ACCESS_KEY_ID": "keyid1234",
        "R2_SECRET_ACCESS_KEY": secret,
        "R2_BUCKET": "bucket",
        "AWS_SECRET_ACCESS_KEY": agent,
    }
    proc = subprocess.run(
        ["bash", str(_BOX / "provision.sh"), "--commit", "a" * 40, "--dry-run",
         "--repo-dir", str(tmp_path / "repo"), "--data-dir", str(tmp_path / "data")],
        capture_output=True, text=True, env=env, cwd=str(_REPO), check=False)
    assert proc.returncode == 0, proc.stderr
    blob = proc.stdout + proc.stderr
    assert secret not in blob and agent not in blob
    assert "outputs/s25_status/queue" in blob


def test_package_refusals_and_check_tree(tmp_path):
    good = tmp_path / "good"
    (good / "repo").mkdir(parents=True)
    (good / "repo" / "ok.py").write_text("print(1)\n", encoding="utf-8")
    (good / "repo" / ".env.example").write_text("R2_SECRET_ACCESS_KEY=\n", encoding="utf-8")
    proc = subprocess.run(["bash", str(_BOX / "package.sh"), "--check-tree", str(good)],
                          capture_output=True, text=True, cwd=str(_REPO), check=False)
    assert proc.returncode == 0, proc.stderr
    for name, content in (
        (".env", "A=1\n"),
        ("id_rsa", "x\n"),
        ("scenes/grscenes/a.usd", "usd\n"),
        ("repo/creds.txt", _PEM_HEADER + "\nabc\n"),
        ("repo/leak.yaml", _SECRET_NAME + "=abcdefghijklmnopqrstuvwxyz012345\n"),
    ):
        bad = tmp_path / ("bad_" + name.replace("/", "_"))
        (bad / Path(name).parent).mkdir(parents=True, exist_ok=True)
        (bad / name).write_text(content, encoding="utf-8")
        proc = subprocess.run(["bash", str(_BOX / "package.sh"), "--check-tree", str(bad)],
                              capture_output=True, text=True, cwd=str(_REPO), check=False)
        assert proc.returncode == 4, (name, proc.stdout, proc.stderr)
        assert "refusing" in proc.stderr
    big = tmp_path / "bad_big"
    big.mkdir()
    with (big / "big.bin").open("wb") as fh:
        fh.truncate(200 * 1024 * 1024 + 1)
    proc = subprocess.run(["bash", str(_BOX / "package.sh"), "--check-tree", str(big)],
                          capture_output=True, text=True, cwd=str(_REPO), check=False)
    assert proc.returncode == 4
    assert "200 MB" in proc.stderr


def test_package_build_manifest_contents_and_job_paths(tmp_path):
    assets = [
        SCRATCH / "r2" / "v21_model_20513.pt",
        SCRATCH / "r2" / "v2_model_18965.pt",
        SCRATCH / "r2" / "ckpt" / "checkpoint" / "model_3494.pt",
        _REPO / "outputs" / "arm_aware_v2" / "reachable_pose_set" / "reachable_pose_set.npz",
        _REPO / "outputs" / "whole_body_v2" / "target_pool.npz",
        SCRATCH / "tests" / "replay_arm.npz",
        _REPO / "data" / "assets" / "go2_arx5" / "go2_arx5.usd",
        _REPO / "third_party" / "jeplo" / "training" / "lejepa",
    ]
    if not all(p.exists() for p in assets):
        pytest.skip("package assets not present on this laptop")
    out = PKG_SCRATCH / f"test_pkg_{os.getpid()}.tar.gz"
    proc = subprocess.run(
        ["bash", str(_BOX / "package.sh"), "--scratch", str(SCRATCH), "--commit", "HEAD",
         "--out", str(out)],
        capture_output=True, text=True, cwd=str(_REPO), check=False)
    assert proc.returncode == 0, proc.stderr[-2000:]
    import tarfile
    with tarfile.open(out) as tf:
        members = {m.name.lstrip("./"): m for m in tf.getmembers() if m.isfile()}
        manifest = json.load(tf.extractfile(members["manifest.json"]))
    listed = {entry["path"] for entry in manifest["files"]}
    for path in (
        "box_data/s22/checkpoints/v21_model_20513.pt",
        "box_data/s22/checkpoints/v2_model_18965.pt",
        "box_data/s22/checkpoints/s22_model_3494.pt",
        "box_data/s22/body/replay_arm.npz",
        "repo/outputs/arm_aware_v2/reachable_pose_set/reachable_pose_set.npz",
        "repo/outputs/whole_body_v2/target_pool.npz",
        "repo/data/assets/go2_arx5/go2_arx5.usd",
        "repo/third_party/jeplo/training/lejepa/pyproject.toml",
        "repo/third_party/jeplo/training/go2_parkour/go2_parkour/sensor/scan_mode/mid360.npy",
        "repo/third_party/jeplo/training/go2_parkour/pyproject.toml",
        "repo/third_party/jeplo/training/rsl_rl/rsl_rl/algorithms/teacher_cts.py",
        "repo/third_party/jeplo/LICENSE",
    ):
        assert path in listed, path
    assert any(p.startswith("repo/data/assets/go2_arx5/urdf/") for p in listed)
    assert any(p.startswith("repo/third_party/jeplo/training/rsl_rl/") for p in listed)
    assert all(entry["size"] <= 200 * 1024 * 1024 for entry in manifest["files"])
    # Paths referenced by the job scripts map onto the package listing.
    assert box_jobs.V21_CKPT_REL == "s22/checkpoints/v21_model_20513.pt"
    assert "box_data/s22/" + box_jobs.V21_CKPT_REL.split("/", 1)[1] in listed
    assert "box_data/s22/" + box_jobs.V2_CKPT_REL.split("/", 1)[1] in listed
    assert "box_data/s22/" + box_jobs.S22_CKPT_REL.split("/", 1)[1] in listed
    assert "box_data/s22/" + box_jobs.REPLAY_ARM_REL.split("/", 1)[1] in listed
    out.unlink(missing_ok=True)


def test_package_script_has_no_absolute_defaults_and_one_refusal_copy():
    text = (_BOX / "package.sh").read_text(encoding="utf-8")
    assert "/home/" not in text
    assert text.count("FORBIDDEN_NAME = re.compile") == 1
    assert text.count("def refuse_check") <= 1 and text.count("refuse_check()") == 1


def test_probe_script_starts_app_and_env_contract_checks():
    text = (_BOX / "box_task_probe.py").read_text(encoding="utf-8")
    assert "AppLauncher(args)" in text
    assert "load_env_cfg(task_id)" in text
    assert "RslRlVecEnvWrapper" in text
    assert "[box_task_probe] STARTED" in text
    started_at = text.index('print("[box_task_probe] STARTED"')
    assert started_at > text.index("_make_env(args, torch)")
    assert "os._exit(3)" in text
    assert "begin_quick_test(4)" in text and "end_quick_test()" in text
    assert "reward_heads" in text and "torch.isfinite(policy)" in text
    assert "* 0.05" in text and "num_envs" in text
    assert 'args.out' in text


def _gate_case(tmp_path, sub, extra, writer):
    work = tmp_path / "work"
    results = work / "results"
    results.mkdir(parents=True, exist_ok=True)
    calls = []

    def fake_run_inner(label, inner, log_path, **kwargs):
        calls.append(inner)
        writer(work, inner)
        return 0, ""

    orig = box_jobs.run_inner
    box_jobs.run_inner = fake_run_inner
    try:
        rc = box_jobs.main([sub, "--work-dir", str(work), "--data-dir", str(tmp_path / "data"),
                            "--result", str(results / f"{sub}.json"), *extra])
    finally:
        box_jobs.run_inner = orig
    doc = json.loads((results / f"{sub}.json").read_text(encoding="utf-8"))
    return rc, doc, calls


def test_gate_missed_is_done_status_ok_exit_0_and_markers_and_resume(tmp_path):
    # J1 setup_check: setup_ok false is a gate, not a failure.
    def w1(work, inner):
        out = work / "runs" / "J1"
        out.mkdir(parents=True, exist_ok=True)
        (out / f"body_setup_check_{box_jobs.V21_BODY}.json").write_text(
            json.dumps({"setup_ok": False, "blocking": ["mass"], "warnings": []}), encoding="utf-8")
    rc, doc, calls = _gate_case(tmp_path / "J1", "setup_check", [], w1)
    assert rc == 0 and doc["status"] == "OK" and doc["setup_ok"] is False
    assert f"--checkpoint /workspace/cerberus-data/{box_jobs.V21_CKPT_REL}" in calls[0]
    assert "[body_setup_check] STARTED" in calls[0]

    def w2(work, inner):
        out = work / "runs" / "J2"
        out.mkdir(parents=True, exist_ok=True)
        (out / f"body_fall_test_{box_jobs.V21_BODY}.json").write_text(
            json.dumps({"harness": {"ok": False}, "cells": {}, "pairs": []}), encoding="utf-8")
    rc, doc, calls = _gate_case(tmp_path / "J2", "fall_test", [], w2)
    assert rc == 0 and doc["status"] == "OK" and doc["harness_ok"] is False
    assert "--resume" in calls[0] and "[body_fall_test] STARTED" in calls[0]

    pre6 = tmp_path / "J6" / "work"
    (pre6 / "results").mkdir(parents=True)
    pre_ckpt = tmp_path / "J6" / "j5_model.pt"
    pre_ckpt.write_text("ckpt", encoding="utf-8")
    (pre6 / "results" / "J5.json").write_text(
        json.dumps({"last_checkpoint": str(pre_ckpt)}), encoding="utf-8")

    def w6(work, inner):
        out = work / "runs" / "J6"
        out.mkdir(parents=True, exist_ok=True)
        (out / f"body_test_{box_jobs.JOINT_BODY}.json").write_text(
            json.dumps({"gates": {"gates_ok": False}}), encoding="utf-8")
        (out / f"body_test_{box_jobs.V21_BODY}.json").write_text(
            json.dumps({"gates": {"gates_ok": False}}), encoding="utf-8")
    rc, doc, calls = _gate_case(tmp_path / "J6", "body_test", [], w6)
    assert rc == 0 and doc["status"] == "OK" and doc["test_ok"] is False
    assert "--resume" in calls[0] and "[body_test] STARTED" in calls[0]
    # v2.1 comparison false never fails J6 when the joint gate is true.
    def w6b(work, inner):
        out = work / "runs" / "J6"
        out.mkdir(parents=True, exist_ok=True)
        (out / f"body_test_{box_jobs.JOINT_BODY}.json").write_text(
            json.dumps({"gates": {"gates_ok": True}}), encoding="utf-8")
        (out / f"body_test_{box_jobs.V21_BODY}.json").write_text(
            json.dumps({"gates": {"gates_ok": False}}), encoding="utf-8")
    # Needs J5 last checkpoint for the joint body.
    work6 = tmp_path / "J6b" / "work"
    (work6 / "results").mkdir(parents=True)
    ckpt = tmp_path / "J6b" / "model.pt"
    ckpt.write_text("ckpt", encoding="utf-8")
    (work6 / "results" / "J5.json").write_text(
        json.dumps({"last_checkpoint": str(ckpt)}), encoding="utf-8")
    calls2 = []
    def fake2(label, inner, log_path, **kwargs):
        calls2.append(inner); w6b(work6, inner); return 0, ""
    orig = box_jobs.run_inner; box_jobs.run_inner = fake2
    try:
        rc6 = box_jobs.main(["body_test", "--work-dir", str(work6),
                             "--data-dir", str(tmp_path / "J6b" / "data"),
                             "--result", str(work6 / "results" / "J6.json")])
    finally:
        box_jobs.run_inner = orig
    doc6 = json.loads((work6 / "results" / "J6.json").read_text(encoding="utf-8"))
    assert rc6 == 0 and doc6["status"] == "OK" and doc6["test_ok"] is True
    assert doc6["v2_1_comparison_ok"] is False

    def w7(work, inner):
        out = work / "runs" / "J7"
        out.mkdir(parents=True, exist_ok=True)
        (out / "body_videos.json").write_text(
            json.dumps({"clips": [{"status": "NOT RUN"}]}), encoding="utf-8")
    rc, doc, calls = _gate_case(tmp_path / "J7", "body_videos", [], w7)
    assert rc == 0 and doc["status"] == "OK" and doc["videos_ok"] is False
    assert box_jobs.JOINT_BODY_DEBUG in calls[0] and "--standing-only" in calls[0]


def test_failed_result_or_missing_doc_is_exit_1_status_failed(tmp_path):
    def w(work, inner):
        out = work / "runs" / "J2"
        out.mkdir(parents=True, exist_ok=True)
        (out / f"body_fall_test_{box_jobs.V21_BODY}.json").write_text(
            json.dumps({"harness": {"ok": True}}), encoding="utf-8")
    # fake_run_inner returns 0 but we want non-zero: use missing doc case with rc 0
    def wmissing(work, inner):
        return None
    rc, doc, _ = _gate_case(tmp_path / "J2miss", "fall_test", [], wmissing)
    assert rc == 1 and doc["status"] == "FAILED"
    rc, doc, _ = _gate_case(tmp_path / "J1miss", "setup_check", [], wmissing)
    assert rc == 1 and doc["status"] == "FAILED"


def test_j1_j3_j5_j2_j6_flags_follow_rework2(tmp_path):
    cmds = _dry_run_commands(tmp_path / "j1", "setup_check", [])
    script, argv = cmds[0]
    assert script.endswith("body_setup_check.py")
    assert "--random-init" not in argv and box_jobs.V21_BODY in argv
    assert "--checkpoint" in argv and any(a.endswith("v21_model_20513.pt") for a in argv)

    cmds = _dry_run_commands(tmp_path / "j3", "smoke_probe", [])
    for script, argv in cmds:
        if script.endswith("train_whole_body.py") and "--smoke" in argv:
            assert "--init" in argv and any(a.endswith("v21_model_20513.pt") for a in argv)
    assert any("--smoke" in a for _, a in cmds)
    assert sum("--probe" in a for _, a in cmds) == 3

    cmds = _dry_run_commands(tmp_path / "j5", "long_run", ["--max-minutes", "200"])
    _, argv = cmds[0]
    assert "--quick-test-minutes" in argv
    assert argv[argv.index("--quick-test-minutes") + 1] == "60"
    assert "--resume" in argv  # resumes J4's last checkpoint (seeded by the fixture)

    cmds = _dry_run_commands(tmp_path / "j2", "fall_test", [])
    assert "--resume" in cmds[0][1] and "--checkpoint" in cmds[0][1]
    cmds = _dry_run_commands(tmp_path / "j6", "body_test", [])
    assert "--resume" in cmds[0][1]


def test_resolve_checkpoint_maps_container_path_and_reports_fallback(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    ckpt = data / "runs" / "train" / "model_250.pt"
    ckpt.parent.mkdir(parents=True)
    ckpt.write_text("ckpt", encoding="utf-8")
    got, note = box_jobs._resolve_checkpoint("/workspace/cerberus-data/runs/train/model_250.pt",
                                            tmp_path / "unused", data)
    assert got == str(ckpt) and note.startswith("from_result:")
    missing, note2 = box_jobs._resolve_checkpoint("/workspace/cerberus-data/nope.pt",
                                                 ckpt.parent, data)
    assert missing == str(ckpt) and "fallback_newest_file" in note2
    none, note3 = box_jobs._resolve_checkpoint(None, tmp_path / "empty", data)
    assert none is None and note3.startswith("missing:")


def test_run_inner_streams_log_lines_before_exit_and_detects_crash(tmp_path, monkeypatch):
    import threading
    import time as _time

    monkeypatch.setattr(box_jobs, "host_command", lambda inner: ["bash", "-c", inner])
    log = tmp_path / "stream.log"
    result: list[tuple[int, str]] = []

    def run():
        result.append(box_jobs.run_inner("streamtest", "echo first-line; sleep 0.6; echo second-line",
                                         log, retries=1))

    th = threading.Thread(target=run)
    th.start()
    deadline = _time.time() + 0.5
    seen_early = False
    while _time.time() < deadline:
        if log.is_file() and "first-line" in log.read_text(encoding="utf-8"):
            seen_early = True
            break
        _time.sleep(0.02)
    assert seen_early, "log line was not written while the process was still running"
    assert "second-line" not in log.read_text(encoding="utf-8")
    th.join(timeout=3)
    rc, out = result[0]
    assert rc == 0 and "first-line" in out and "second-line" in out

    cleaned = []
    monkeypatch.setattr(box_jobs, "cleanup_containers", lambda prefix: cleaned.append(prefix))
    crash_log = tmp_path / "crash.log"
    rc2, out2 = box_jobs.run_inner("crashtest", "echo 'Segmentation fault'; exit 139",
                                   crash_log, retries=2)
    assert rc2 == 139 and "Segmentation fault" in out2 and len(cleaned) == 1


def test_j7_normal_branch_uses_both_bodies_v21_fall_json_and_checkpoints(tmp_path):
    work = tmp_path / "work"
    results = work / "results"
    (work / "runs" / "J6").mkdir(parents=True)
    (work / "runs" / "J2").mkdir(parents=True)
    results.mkdir()
    j5_ckpt = tmp_path / "j5_model.pt"
    v21_ckpt = tmp_path / "v21_model.pt"
    j5_ckpt.write_text("j5", encoding="utf-8")
    v21_ckpt.write_text("v21", encoding="utf-8")
    (results / "J6.json").write_text(json.dumps({"test_ok": True, "last_checkpoint": str(j5_ckpt)}),
                                     encoding="utf-8")
    (work / "runs" / "J6" / f"body_test_{box_jobs.JOINT_BODY}.json").write_text(
        json.dumps({"gates": {"gates_ok": True}}), encoding="utf-8")
    calls = []

    def fake(label, inner, log_path, **kwargs):
        calls.append(inner)
        out = work / "runs" / "J7"
        out.mkdir(parents=True, exist_ok=True)
        (out / "body_videos.json").write_text(
            json.dumps({"clips": [{"status": "RECORDED (UNTESTED IN SIMULATOR)"}]}), encoding="utf-8")
        return 0, ""

    orig = box_jobs.run_inner
    box_jobs.run_inner = fake
    try:
        rc = box_jobs.main(["body_videos", "--work-dir", str(work),
                            "--data-dir", str(tmp_path / "data"),
                            "--result", str(results / "J7.json")])
    finally:
        box_jobs.run_inner = orig
    assert rc == 0
    inner = calls[0]
    assert f"--body {box_jobs.JOINT_BODY} {box_jobs.V21_BODY}" in inner
    assert f"--checkpoint {box_jobs.JOINT_BODY}=" in inner
    assert f"--checkpoint {box_jobs.V21_BODY}=" in inner
    assert "--standing-only" not in inner and "--resume" in inner
    doc = json.loads((results / "J7.json").read_text(encoding="utf-8"))
    assert doc["status"] == "OK" and doc["videos_ok"] is True


def _script_parser(script: str):
    module = _load_module(_REPO / script, "_queue_cli_" + Path(script).stem)
    return module.build_parser()


@pytest.mark.parametrize("sub", ["setup_proof", "setup_check", "fall_test", "smoke_probe", "short_run",
                                 "debug_run", "long_run", "body_test", "body_videos"])
@pytest.mark.parametrize("after_j6", [False, True])
def test_every_queue_command_is_accepted_by_the_real_script_parser(tmp_path, monkeypatch, sub, after_j6):
    """One argument mismatch would waste the paid box, so parse each built command for real."""
    built = []

    def capture(script, argv, **kwargs):
        built.append((script, list(argv)))
        return "true"

    monkeypatch.setattr(box_jobs, "container_inner", capture)
    work = tmp_path / "work"
    (work / "results").mkdir(parents=True)
    if after_j6:
        (work / "results" / "J6.json").write_text("{}", encoding="utf-8")
        (work / "runs" / "J6").mkdir(parents=True)
        (work / "runs" / "J6" / f"body_test_{box_jobs.JOINT_BODY}.json").write_text("{}", encoding="utf-8")
    assert box_jobs.main([sub, "--work-dir", str(work), "--data-dir", str(tmp_path / "data"), "--dry-run"]) == 0
    assert built
    for script, argv in built:
        args = _script_parser(script).parse_args([a for a in argv if a != "--headless"])
        if script.endswith("body_test.py") or (script.endswith("body_videos.py") and after_j6):
            assert args.body == [box_jobs.JOINT_BODY, box_jobs.V21_BODY]
        elif script.endswith("body_videos.py"):
            assert args.body == [box_jobs.JOINT_BODY_DEBUG] and args.standing_only


def test_run_inner_passes_cache_suffix_in_launch_env_only(tmp_path, monkeypatch):
    monkeypatch.setattr(box_jobs, "host_command", lambda inner: ["bash", "-c", inner])
    monkeypatch.delenv("CERBERUS_CACHE_SUFFIX", raising=False)
    out = tmp_path / "suffix.txt"
    rc, _ = box_jobs.run_inner(
        "suffixtest", f"printf %s \"$CERBERUS_CACHE_SUFFIX\" > {shlex.quote(str(out))}",
        tmp_path / "suffix.log", retries=1, cache_suffix="-slot3",
    )
    assert rc == 0
    assert out.read_text(encoding="utf-8") == "-slot3"
    assert "CERBERUS_CACHE_SUFFIX" not in os.environ
