"""CPU tests for the Box K orchestrator dry-run plan, package builder and results CSV helper."""

from __future__ import annotations

import csv
import importlib.util
import re
import subprocess
import sys
from pathlib import Path

import pytest

_TESTS = Path(__file__).resolve().parent
_BOXK = _TESTS.parent
_REPO = _BOXK.parents[1]
RUN = _BOXK / "run_box_k.sh"
RESULTS = _BOXK / "results_csv.py"


def _load_results():
    spec = importlib.util.spec_from_file_location("_boxk_results_csv", RESULTS)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


results = _load_results()


def _run(args: list[str]) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(args, cwd=_REPO, capture_output=True, text=True, check=False, timeout=120)
    assert proc.returncode == 0, f"rc={proc.returncode}\nstdout={proc.stdout}\nstderr={proc.stderr}"
    return proc


def _dry(*extra: str) -> str:
    return _run(["bash", str(RUN), "--dry-run", *extra]).stdout


def _cmd_lines(text: str) -> list[str]:
    return [line for line in text.splitlines() if line.startswith("[cmd]")]


@pytest.mark.parametrize(
    "args, needles",
    [
        (["--phase", "K0"], ["drawer_pinned", "drawer_free_base", "eval_free_base.yaml",
                              "eval_pick_place_vision.py", "smoke_arm_aware.py", "Play-v2"]),
        (["--phase", "K1"], ["item K1.1", "item K1.2", "item K1.3", "item K1.4", "item K1.5",
                             "item K1.6", "d2_replay", "d1_overfit_pick_place.py",
                             "p3b_training_env_eval.py", "p4ik_replay_eval.py",
                             "record_teacher_rollouts.py", "convert_drawer_vision.py",
                             "carry_test.py", "attached_cube", "drawer_rl_teacher"]),
        (["--phase", "K3"], ["drawer_teacher_continue.sh", "--eval-envs 256", "--eval-steps 600"]),
        (["--phase", "K4"], ["r2_transfer.py upload", "--check", "s20/box_k/",
                             "teacher_continue", "lerobot", "s20/box_k/status"]),
        (["--phase", "all"], ["phase=all", "item K1.1", "item K1.6", "drawer_teacher_continue.sh",
                              "s20/box_k/status", "uploader-loop"]),
    ],
)
def test_dry_run_phases_print_plans_and_existing_scripts(args, needles):
    out = _dry(*args)
    for needle in needles:
        assert needle in out, needle
    cmds = _cmd_lines(out)
    assert cmds
    for line in cmds:
        for rel in re.findall(r"(?:scripts|policy)/[A-Za-z0-9_./-]+\.(?:py|sh)", line):
            assert (_REPO / rel).exists(), f"command references missing script {rel}: {line}"


@pytest.mark.parametrize("item", ["K1.1", "K1.2", "K1.3", "K1.4", "K1.5", "K1.6"])
def test_dry_run_item_filters_to_one_item(item):
    out = _dry("--phase", "K1", "--item", item)
    assert f"[dry-run] item {item}" in out
    for other in ("K1.1", "K1.2", "K1.3", "K1.4", "K1.5", "K1.6"):
        if other != item:
            assert f"[dry-run] item {other}" not in out
    assert "scripts/box_a/package_code.sh --commit" in out
    assert "s18/code/" in out
    assert "[result]" in out


def test_dry_run_has_guard_upload_and_missing_script_notes():
    out = _dry("--phase", "all")
    assert "memory used < 0.60" in out and "heavy apps < 3" in out
    assert "upload every 30m" in out or "every 30m" in out
    assert "s20/box_k/results/<item>.json" in out
    assert "pretrained_backbone_loaded" in out
    assert "drawer_student_free_50" in out
    assert "--base_mode free" in out and "--leg_models" in out
    assert "temporal-ensembling eval on J1/J2" in out
    assert "K1.6 J2 and J1 pick_place eval with base free" in out
    assert "temporal_ensemble_coeff" in out
    assert "K1.4 teacher checkpoint" not in out  # no failure path text in plan


def test_dry_run_does_not_create_files_or_call_gpu_tools(tmp_path):
    work = tmp_path / "work"
    out = _dry("--phase", "all", "--work-dir", str(work), "--data-dir", str(tmp_path / "data"))
    assert "[cmd]" in out
    assert not work.exists()
    assert not (tmp_path / "data").exists()


def test_plan_refers_to_package_code_and_r2_sha_path():
    sha = "a" * 40
    proc = _run(["bash", str(RUN), "--dry-run", "--phase", "K0", "--package-commit", sha])
    assert f"scripts/box_a/package_code.sh --commit {sha}" in proc.stdout
    assert f"s18/code/{sha}/code.tar.gz" in proc.stdout
    assert f"--commit {sha}" in proc.stdout
    bad = subprocess.run(["bash", str(RUN), "--dry-run", "--package-commit", "s20-pkg-1"],
                         cwd=_REPO, capture_output=True, text=True, check=False)
    assert bad.returncode == 2
    assert not (_BOXK / "build_package.sh").exists()


def test_results_csv_helper_schema_wilson_and_append(tmp_path):
    from policy.manipulation.eval.harness import wilson_interval

    csv_path = tmp_path / "results.csv"
    row = results.append_row(csv_path, {
        "cell_id": "k1_d2_replay", "skill": "pick_place", "algo": "replay",
        "obs_variant": "vision", "data_source": "scripted", "n_demos": 100, "steps": 0,
        "seed": 1000, "base_mode": "fixed", "interface": "ik", "leg_policy": "none",
        "n_eval": 20, "successes": 19, "expert_successes": 20,
        "env_id": "go2_arx5_kitchen_pick_and_place", "scene": "lightwheel:1:1",
        "dataset_id": "pick_place_scripted_vision", "predicate_version": "pick_place_strict_v1",
        "commit": "s20-pkg-1", "pretrained_backbone_loaded": "n/a", "deviations": "",
    })
    lo, hi = wilson_interval(19, 20)
    assert row["wilson_lo"] == f"{lo:.6f}" and row["wilson_hi"] == f"{hi:.6f}"
    assert list(row.keys()) == list(results.FIELDS)
    with csv_path.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 1 and rows[0]["cell_id"] == "k1_d2_replay"
    assert rows[0]["successes"] == "19" and rows[0]["n_eval"] == "20"
    assert rows[0]["commit"] == "s20-pkg-1"
    # second append keeps a single header and preserves columns
    results.append_row(csv_path, {"cell_id": "k0_smoke", "n_eval": 1, "successes": 1, "commit": "s20-pkg-1"})
    lines = csv_path.read_text(encoding="utf-8").splitlines()
    assert sum(1 for ln in lines if ln.startswith("cell_id,")) == 1
    assert len(lines) == 3
    with pytest.raises(ValueError, match="invalid counts"):
        results.append_row(csv_path, {"cell_id": "bad", "n_eval": 2, "successes": 3})
    with pytest.raises(ValueError, match="cell_id is required"):
        results.append_row(csv_path, {"n_eval": 1, "successes": 0})


def test_results_csv_cli_appends_row(tmp_path):
    csv_path = tmp_path / "out.csv"
    proc = _run([sys.executable, str(RESULTS), "--csv", str(csv_path), "--cell-id", "k1_d1_j2",
                 "--skill", "pick_place", "--algo", "act", "--obs-variant", "privileged",
                 "--data-source", "scripted", "--n-demos", "5", "--steps", "5000", "--seed", "1000",
                 "--base-mode", "fixed", "--interface", "ik", "--leg-policy", "none",
                 "--n-eval", "5", "--successes", "4", "--expert-successes", "5",
                 "--env-id", "go2_arx5_kitchen_pick_and_place", "--scene", "lightwheel:1:1",
                 "--dataset-id", "pick_place_scripted_privileged",
                 "--predicate-version", "pick_place_strict_v1", "--commit", "s20-pkg-1",
                 "--pretrained-backbone-loaded", "True", "--deviations", ""])
    assert "appended k1_d1_j2 (4/5)" in proc.stdout
    with csv_path.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 1
    assert rows[0]["wilson_lo"] != "" and rows[0]["wilson_hi"] != ""
    assert list(rows[0].keys()) == list(results.FIELDS)


def test_k0_fetch_dry_run_uses_box_rclone_remote_and_hdf5_only_when_needed():
    out = _dry("--phase", "K0")
    assert "cerberus_r2:<R2_BUCKET>" in out
    for var in ("R2_ACCOUNT_ID", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY",
                "R2_TOKEN_VALUE", "R2_BUCKET"):
        assert var in out
    for remote in (
        "s18/leg/box_b/final_ckpt/model_18965.pt",
        "s18/leg/box_b/final_ckpt/exported",
        "s19/box_g/drawer_chain2/model_98.pt",
        "s19/box_g/drawer_chain2/variants/L0_lab.yaml",
        "s19/box_g/il/drawer_act_vision/checkpoints/100000/pretrained_model",
        "s19/box_g/il/j1_act_vision/checkpoints/100000/pretrained_model",
        "s19/box_g/il/j2_act_privileged/checkpoints/100000/pretrained_model",
        "s19/box_g/lerobot",
        "s18/box_a2/reachable_pose_set.npz",
    ):
        assert remote in out, remote
    fetch_lines = [ln for ln in _cmd_lines(out) if "rclone lsf" in ln]
    assert len(fetch_lines) >= 9
    assert all("rclone copy" in ln and "rclone check" in ln for ln in fetch_lines)
    assert any("skip if exists" in ln or "skip if present" in ln for ln in fetch_lines)
    assert "reachable_pose_set/reachable_pose_set.npz" in out
    # K0 includes K0b (pick-place dataset regeneration), so the HDF5 fetch is part of fresh-box K0.
    hdf5_k0 = [ln for ln in _cmd_lines(out) if "background-hdf5" in ln]
    assert hdf5_k0
    assert any("s18/box_d/demos/pick_place_scripted/pick_place_scripted.hdf5" in ln for ln in hdf5_k0)
    assert any("s18/box_d/demos/pick_place_scripted/manifest.yaml" in ln for ln in hdf5_k0)
    assert all("rclone lsf" in ln and "rclone copyto" in ln and "rclone check" in ln for ln in hdf5_k0)

    out_all = _dry("--phase", "all")
    hdf5_lines = [ln for ln in _cmd_lines(out_all) if "background-hdf5" in ln]
    assert hdf5_lines
    assert any("s18/box_d/demos/pick_place_scripted/pick_place_scripted.hdf5" in ln for ln in hdf5_lines)
    assert any("s18/box_d/demos/pick_place_scripted/manifest.yaml" in ln for ln in hdf5_lines)
    assert all("rclone lsf" in ln and "rclone copyto" in ln and "rclone check" in ln for ln in hdf5_lines)

    out_k13 = _dry("--phase", "K1", "--item", "K1.3")
    assert "background-hdf5" in out_k13 and "wait-hdf5" in out_k13
    out_k11 = _dry("--phase", "K1", "--item", "K1.1")
    assert "background-hdf5" not in out_k11 and "wait-hdf5" not in out_k11


def test_k0b_regenerates_checks_and_uploads_pick_place_lerobot_datasets():
    out = _dry("--phase", "K0b")
    assert "[dry-run] item K0b" in out
    for needle in (
        "s18/box_d/demos/pick_place_scripted/pick_place_scripted.hdf5",
        "s18/box_d/demos/pick_place_scripted/manifest.yaml",
        "wait-hdf5[K0b]",
        "scripts/convert_pick_place_vision.py",
        "--out-dir /workspace/cerberus-data/box_k/lerobot",
        "--repo-id pick_place_scripted_vision",
        "--repo-id pick_place_scripted_privileged",
        "--obs-variant vision",
        "--obs-variant privileged",
        "--fps 20",
        r"--subset-counts 25\,50\,100\,200",
        "conversion_report_vision.json",
        "conversion_report_privileged.json",
        "scripts/dataset_check.py",
        "--lerobot /workspace/cerberus-data/box_k/lerobot/pick_place_scripted_vision",
        "--lerobot /workspace/cerberus-data/box_k/lerobot/pick_place_scripted_privileged",
        "contact_sheet_vision.png",
        "variation_vision.json",
        "contact_sheet_privileged.png",
        "variation_privileged.json",
        "upload-dir[pick-vision]",
        "upload-dir[pick-privileged]",
        "s20/box_k/lerobot/pick_place_scripted_vision",
        "s20/box_k/lerobot/pick_place_scripted_privileged",
    ):
        assert needle in out, needle
    upload_lines = [ln for ln in _cmd_lines(out) if "upload-dir[" in ln]
    assert len(upload_lines) == 2
    assert all("rclone copy" in ln and "rclone check --one-way --size-only" in ln for ln in upload_lines)


def test_k12_k13_depend_on_k0b_and_dataset_paths_use_converted_outputs():
    out_k12 = _dry("--phase", "K1", "--item", "K1.2")
    assert "[dep] K1.2 depends on K0b outputs" in out_k12
    assert "/workspace/cerberus-data/box_k/lerobot/pick_place_scripted_vision" in out_k12
    assert "/workspace/cerberus-data/box_k/lerobot/pick_place_scripted_privileged" in out_k12
    out_k13 = _dry("--phase", "K1", "--item", "K1.3")
    assert "[dep] K1.3 depends on K0b outputs" in out_k13
    out_k16 = _dry("--phase", "K1", "--item", "K1.6")
    assert "--dataset /workspace/cerberus-data/box_k/lerobot/pick_place_scripted_vision" in out_k16
