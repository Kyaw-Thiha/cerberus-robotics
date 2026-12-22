"""CPU tests for the Box K pick-place DART pipeline launcher and helpers."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest

from policy.manipulation.eval.harness import wilson_interval
from scripts.box_k import pick_place_dart_pipeline as pp
from scripts.box_k import results_csv as schema

_TESTS = Path(__file__).resolve().parent
_REPO = _TESTS.parents[2]
SH = _REPO / "scripts" / "box_k" / "pick_place_dart_pipeline.sh"
RECORDER = _REPO / "scripts" / "record_pick_place_dart.py"
DATA = "/workspace/cerberus-data"
HOST_DATA = "/home/ubuntu/cerberus-data"
EPISODES_200 = "[" + ",".join(str(i) for i in range(200)) + "]"


def _plan(tmp_path: Path, **overrides):
    kwargs = {
        "work_dir": str(tmp_path / "work"),
        "demos_dir": f"{DATA}/box_k/demos/pick_place_dart",
        "smoke_dir": f"{DATA}/box_k/demos/pick_place_dart_smoke",
        "noise_check_dir": f"{DATA}/box_k/demos/pick_place_dart_noise_check",
        "datasets_parent": f"{DATA}/box_k/lerobot",
        "train_dir": f"{DATA}/box_k/pp/train",
        "host_data": HOST_DATA,
        "repo_root": str(_REPO),
        "r2_prefix": "s20/box_k/pp",
        "noise_levels": [0.002, 0.005, 0.01],
        "noise_check_episodes": 30,
        "layout_jitter_cube_m": 0.03,
        "layout_jitter_plate_m": 0.03,
        "seed": 1,
        "n_demos": 200,
        "episodes": 50,
        "seed_base": 1000,
        "parallel_envs": 8,
        "max_episode_steps": 600,
        "commit": "abc123",
    }
    kwargs.update(overrides)
    return pp.build_plan(**kwargs)


def _write_check(root: Path, level: float, seed: int, successes: int, n: int, *,
                 status: str = "MEASURED", complete: bool = True) -> Path:
    path = root / "checks" / f"noise_{level:g}_seed_{seed}" / "check_result.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "schema": "cerberus.pick_place_dart.check/1",
        "status": status,
        "attempts_run": n,
        "complete": complete,
        "strict_successes": successes,
    }), encoding="utf-8")
    return path


def _summary_row(cell_id: str, *, successes: int, n_eval: int, obs_variant: str):
    lo, hi = wilson_interval(successes, n_eval)
    return {
        "cell_id": cell_id, "algo": "act", "obs_variant": obs_variant,
        "data_source": "scripted", "n_demos": 200, "steps": 100000, "seed": 1000,
        "n_eval": n_eval, "successes": successes,
        "wilson_lo": round(lo, 6), "wilson_hi": round(hi, 6),
        "expert_successes": "", "env_id": "go2_arx5_kitchen_pick_and_place",
        "scene": "lightwheel:1:1", "dataset_id": f"pick_place_dart_{obs_variant}",
        "predicate_version": "pick_place_strict_v1", "commit": "abc123",
        "pretrained_backbone_loaded": True, "deviations": "train_log_checked",
    }


def _write_summary(eval_root: Path, cell_id: str, obs_variant: str, successes: int = 12,
                   n_eval: int = 50) -> None:
    cell_dir = eval_root / cell_id
    cell_dir.mkdir(parents=True)
    (cell_dir / "summary.json").write_text(json.dumps({
        "cell_id": cell_id,
        "row": _summary_row(cell_id, successes=successes, n_eval=n_eval, obs_variant=obs_variant),
        "base_mode": "pinned",
    }), encoding="utf-8")


def test_convert_subset_counts_auto_for_available_demos(tmp_path):
    """Converter subsets must follow available demos (100 DART demos -> 25,50,100), never fixed 200."""
    plan = _plan(tmp_path, n_demos=100)
    converts = plan["stages"]["convert"]["commands"]
    assert [c["name"] for c in converts] == ["vision", "privileged"]
    for item in converts:
        cmd = item["command"]
        assert "--subset-counts auto" in cmd
        assert "25,50,100,200" not in cmd
    from scripts.convert_pick_place_vision import auto_subset_counts, parse_counts

    assert parse_counts("auto") == "auto"
    assert parse_counts(" AUTO ") == "auto"
    assert parse_counts("25,50") == [25, 50]
    assert parse_counts("") is None
    assert auto_subset_counts(100) == [25, 50, 100]
    assert auto_subset_counts(200) == [25, 50, 100, 200]
    assert auto_subset_counts(30) == [25, 30]
    assert auto_subset_counts(1) == [1]
    assert auto_subset_counts(150) == [25, 50, 100, 150]


def test_plan_stage_commands_flags_and_order(tmp_path):
    plan = _plan(tmp_path)
    assert plan["selected_stages"] == list(pp.STAGES)
    assert plan["stage_order"] == ["noise", "record", "convert", "train_j2", "eval_j2", "train_j1", "eval_j1"]
    assert plan["noise_levels"] == [0.002, 0.005, 0.01]
    assert plan["layout_jitter_cube_m"] == pytest.approx(0.03)
    assert plan["layout_jitter_plate_m"] == pytest.approx(0.03)
    assert "flock" in plan["kit_rule"]

    noise = plan["stages"]["noise"]
    assert len(noise["checks"]) == 3
    for check in noise["checks"]:
        cmd = check["command"]
        assert "scripts/record_pick_place_dart.py" in cmd
        assert "--mode check" in cmd and "--n_episodes 30" in cmd
        assert f"--noise_std {check['noise_std']:g}" in cmd
        assert "--layout_jitter_cube_m 0.03 --layout_jitter_plate_m 0.03" in cmd
        assert "--out-dir /workspace/cerberus-data/box_k/demos/pick_place_dart_noise_check" in cmd
        assert "HEADLESS=1" in cmd and "/workspace/cerberus-data/pydeps" in cmd
    assert "select-noise" in " ".join(noise["select_command"])

    record = plan["stages"]["record"]
    assert "scripts/record_pick_place_dart.py" in record["command"]
    assert "--mode record --n_demos 200 --noise_std" in record["command"]
    assert "--layout_jitter_cube_m 0.03 --layout_jitter_plate_m 0.03" in record["command"]
    assert "--out-dir /workspace/cerberus-data/box_k/demos/pick_place_dart" in record["command"]

    smoke = plan["stages"]["smoke"]
    assert "--mode record --n_demos 2 --noise_std 0" in smoke["command"]
    assert smoke["command"].endswith("--smoke")
    assert "--out-dir /workspace/cerberus-data/box_k/demos/pick_place_dart_smoke" in smoke["command"]

    converts = plan["stages"]["convert"]["commands"]
    assert [c["name"] for c in converts] == ["vision", "privileged"]
    for item, variant in zip(converts, ("vision", "privileged"), strict=True):
        cmd = item["command"]
        assert "scripts/convert_pick_place_vision.py" in cmd
        assert f"--repo-id pick_place_dart_{variant}" in cmd
        assert f"--obs-variant {variant}" in cmd
        assert "--video-codec libx264" in cmd
        assert "--out-dir /workspace/cerberus-data/box_k/lerobot" in cmd
        assert "--hdf5 /workspace/cerberus-data/box_k/demos/pick_place_dart/pick_place_dart.hdf5" in cmd

    for stage, dataset, out_name in (
        ("train_j2", "privileged", "j2_act_privileged"),
        ("train_j1", "vision", "j1_act_vision"),
    ):
        cmd = plan["stages"][stage]["command"]
        assert "lerobot.scripts.lerobot_train" in cmd
        assert f"--dataset.root=/workspace/cerberus-data/box_k/lerobot/pick_place_dart_{dataset}" in cmd
        assert f"--output_dir=/workspace/cerberus-data/box_k/pp/train/{out_name}" in cmd
        assert "--dataset.repo_id=local/go2_arx5" in cmd
        assert "--policy.type=act" in cmd
        assert "--batch_size=8" in cmd
        assert "--policy.chunk_size=40" in cmd
        assert "--policy.n_action_steps=40" in cmd
        assert "--steps=100000" in cmd
        assert "--save_freq=10000" in cmd
        assert "--policy.device=cuda" in cmd
        assert "--policy.push_to_hub=false" in cmd
        assert "--trackio.enable=false" in cmd
        assert "--dataset.video_backend=pyav" in cmd
        assert f"--dataset.episodes={EPISODES_200}" in cmd
        assert "HEADLESS=1" in cmd and "/workspace/cerberus-data/pydeps" in cmd
        assert "lerobot.scripts.lerobot_train" in cmd and "/workspace/isaaclab/isaaclab.sh -p -m" in cmd

    for stage, variant, cell, ckpt in (
        ("eval_j2", "privileged", "j2_act_privileged_dart", "j2_act_privileged"),
        ("eval_j1", "vision", "j1_act_vision_dart", "j1_act_vision"),
    ):
        st = plan["stages"][stage]
        cmd = st["command"]
        assert "scripts/eval_pick_place_vision.py" in cmd
        assert "bash scripts/host/kit_retry.sh --" in cmd
        assert f"--dataset /workspace/cerberus-data/box_k/lerobot/pick_place_dart_{variant}" in cmd
        assert "--policy learned" in cmd
        assert f"--obs-variant {variant}" in cmd
        assert "--episodes 50" in cmd and "--seed-base 1000" in cmd
        assert "--parallel-envs 8" in cmd and "--max-episode-steps 600" in cmd
        assert f"--cell-id {cell}" in cmd
        assert "--n-demos 200" in cmd and "--steps 100000" in cmd
        assert f"--checkpoint /workspace/cerberus-data/box_k/pp/train/{ckpt}/checkpoints/100000/pretrained_model" in cmd
        assert f"--train-log {plan['paths']['work_dir_container']}/logs/train_{ckpt}.log" in cmd
        assert "--leg_models" not in cmd and "best" not in cmd
        assert st["cell_id"] == cell
        assert st["summary_host"].endswith(f"/eval/{cell}/summary.json")

    uploads = plan["uploads"]
    assert uploads["noise"][0]["remote"] == "s20/box_k/pp/noise_checks"
    assert uploads["record"][0]["remote"] == "s20/box_k/pp/demos/pick_place_dart"
    assert [u["remote"] for u in uploads["convert"]] == [
        "s20/box_k/pp/datasets/pick_place_dart_vision",
        "s20/box_k/pp/datasets/pick_place_dart_privileged",
    ]
    assert uploads["train_j2"][0]["remote"] == "s20/box_k/pp/checkpoints/j2_act_privileged"
    assert uploads["train_j1"][0]["remote"] == "s20/box_k/pp/checkpoints/j1_act_vision"
    assert all("--check" in u["command"] for items in uploads.values() for u in items)


def test_plan_uses_selected_noise_and_validates_limits(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    (work / "noise_selection.json").write_text(json.dumps({
        "chosen_noise_std": 0.005, "fallback_noise_zero": False,
    }), encoding="utf-8")
    plan = _plan(tmp_path)
    assert plan["chosen_noise_std"] == pytest.approx(0.005)
    assert "--noise_std 0.005" in plan["stages"]["record"]["command"]
    with pytest.raises(ValueError, match="layout jitter"):
        _plan(tmp_path, layout_jitter_cube_m=0.02)
    with pytest.raises(ValueError, match="layout jitter"):
        _plan(tmp_path, layout_jitter_plate_m=0.02)
    with pytest.raises(ValueError, match="unknown stage"):
        _plan(tmp_path, stages=["bogus"])
    filtered = _plan(tmp_path, stages=["convert"])
    assert filtered["selected_stages"] == ["convert"]


def test_select_noise_chooses_largest_passing_with_wilson_bounds(tmp_path):
    root = tmp_path / "checks"
    _write_check(root, 0.002, 1, 30, 30)
    _write_check(root, 0.005, 1, 29, 30)
    _write_check(root, 0.01, 1, 26, 30)
    out = tmp_path / "noise_selection.json"
    result = pp.select_noise(
        check_root_host=root, levels=[0.002, 0.005, 0.01], n_episodes=30, seed=1,
        threshold=0.9, out_path=out,
    )
    assert result["chosen_noise_std"] == pytest.approx(0.005)
    assert result["fallback_noise_zero"] is False
    levels = {r["noise_std"]: r for r in result["levels"]}
    assert levels[0.002]["meets_threshold"] is True
    assert levels[0.005]["meets_threshold"] is True
    assert levels[0.01]["meets_threshold"] is False
    lo, hi = wilson_interval(29, 30)
    assert levels[0.005]["wilson_lo"] == pytest.approx(lo)
    assert levels[0.005]["wilson_hi"] == pytest.approx(hi)
    assert levels[0.005]["wilson95_strict"] == pytest.approx([lo, hi])
    assert out.is_file() and json.loads(out.read_text(encoding="utf-8"))["chosen_noise_std"] == pytest.approx(0.005)


def test_select_noise_falls_back_to_zero_and_errors(tmp_path):
    root = tmp_path / "checks"
    _write_check(root, 0.002, 1, 20, 30)
    _write_check(root, 0.005, 1, 25, 30)
    _write_check(root, 0.01, 1, 26, 30)
    result = pp.select_noise(
        check_root_host=root, levels=[0.002, 0.005, 0.01], n_episodes=30, seed=1,
    )
    assert result["chosen_noise_std"] == 0.0
    assert result["fallback_noise_zero"] is True
    assert "using noise 0.0" in result["reason"]

    missing_root = tmp_path / "missing"
    with pytest.raises(FileNotFoundError):
        pp.select_noise(check_root_host=missing_root, levels=[0.002], n_episodes=30, seed=1)

    incomplete_root = tmp_path / "incomplete"
    _write_check(incomplete_root, 0.002, 1, 30, 30, complete=False)
    with pytest.raises(ValueError, match="incomplete"):
        pp.select_noise(check_root_host=incomplete_root, levels=[0.002], n_episodes=30, seed=1)


def test_append_eval_row_maps_to_box_k_schema(tmp_path):
    eval_root = tmp_path / "eval"
    csv_path = tmp_path / "results.csv"
    cell = "j2_act_privileged_dart"
    _write_summary(eval_root, cell, "privileged", successes=12, n_eval=50)
    row = pp.append_eval_row(
        eval_root_host=eval_root, cell_id=cell, results_csv=csv_path,
        noise_std="0.005", layout_jitter_cube_m=0.03, layout_jitter_plate_m=0.03,
    )
    assert list(row.keys()) == list(schema.FIELDS)
    assert row["skill"] == "pick_place"
    assert row["obs_variant"] == "privileged" and row["algo"] == "act"
    assert row["data_source"] == "scripted" and row["n_demos"] == 200
    assert row["steps"] == 100000 and row["seed"] == 1000
    assert row["base_mode"] == "pinned" and row["interface"] == "joint"
    assert row["leg_policy"] == "none"
    assert row["n_eval"] == 50 and row["successes"] == 12
    assert row["wilson_lo"] != "" and row["wilson_hi"] != ""
    assert "train_log_checked" in row["deviations"]
    assert "dart_noise_std=0.005" in row["deviations"]
    assert "layout_jitter_cube_m=0.03" in row["deviations"]
    with csv_path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        assert reader.fieldnames == list(schema.FIELDS)
        assert len(list(reader)) == 1
    with pytest.raises(FileNotFoundError):
        pp.append_eval_row(
            eval_root_host=eval_root, cell_id="missing", results_csv=csv_path,
            noise_std=0.005, layout_jitter_cube_m=0.03, layout_jitter_plate_m=0.03,
        )


def test_shell_dry_run_stages_and_no_writes(tmp_path):
    work = tmp_path / "dry_work"
    proc = subprocess.run(
        ["bash", str(SH), "--dry-run", "--work-dir", str(work), "--data-dir", HOST_DATA,
         "--commit", "abc123"],
        cwd=_REPO, capture_output=True, text=True, check=False, timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    out = proc.stdout
    assert "noise_check_0.002" in out and "noise_check_0.005" in out and "noise_check_0.01" in out
    assert "record_pick_place_dart.py --mode record --n_demos 200" in out
    assert "scripts/convert_pick_place_vision.py" in out and "--video-codec libx264" in out
    assert "lerobot.scripts.lerobot_train" in out
    assert "eval_pick_place_vision.py" in out and "j2_act_privileged_dart" in out
    assert "j1_act_vision_dart" in out
    assert "s20/box_k/pp/checkpoints/j2_act_privileged" in out
    assert not work.exists()

    conv = subprocess.run(
        ["bash", str(SH), "--dry-run", "--stage", "convert", "--work-dir", str(work)],
        cwd=_REPO, capture_output=True, text=True, check=False, timeout=60,
    )
    assert conv.returncode == 0, conv.stderr
    assert "convert:vision" in conv.stdout and "convert:privileged" in conv.stdout
    assert "kit[noise_check" not in conv.stdout
    assert "[cmd] container[train_j2]" not in conv.stdout
    assert not work.exists()

    smoke = subprocess.run(
        ["bash", str(SH), "--dry-run", "--stage", "smoke", "--work-dir", str(work)],
        cwd=_REPO, capture_output=True, text=True, check=False, timeout=60,
    )
    assert smoke.returncode == 0, smoke.stderr
    assert "--smoke" in smoke.stdout and "s20/box_k/pp/smoke" in smoke.stdout
    assert "kit[noise_check" not in smoke.stdout
    assert not work.exists()


def test_shell_rejects_bad_args(tmp_path):
    for extra in (
        ["--layout-jitter-cube", "0.02"],
        ["--layout-jitter-plate", "0.02"],
        ["--stage", "bogus"],
        ["--noise-levels", "-0.1"],
        ["--n-demos", "0"],
    ):
        proc = subprocess.run(
            ["bash", str(SH), "--dry-run", "--work-dir", str(tmp_path / "w"), *extra],
            cwd=_REPO, capture_output=True, text=True, check=False, timeout=60,
        )
        assert proc.returncode == 2, (extra, proc.returncode, proc.stderr)


def test_recorder_smoke_dry_run(tmp_path):
    out = tmp_path / "smoke"
    proc = subprocess.run(
        [sys.executable, str(RECORDER), "--smoke", "--dry-run", "--out-dir", str(out),
         "--layout_jitter_cube_m", "0.03", "--layout_jitter_plate_m", "0.03"],
        cwd=_REPO, capture_output=True, text=True, check=False, timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    plan = json.loads(proc.stdout)
    assert plan["n_demos"] == 2 and plan["smoke"] is True
    assert plan["mode"] == "record" and plan["out_dir"] == str(out)
    assert plan["layout_ranges"]["PICK_X_RANGE"] == pytest.approx([0.29, 0.39])
    assert not out.exists()
    bad = subprocess.run(
        [sys.executable, str(RECORDER), "--smoke", "--mode", "check", "--dry-run"],
        cwd=_REPO, capture_output=True, text=True, check=False, timeout=60,
    )
    assert bad.returncode != 0 and "--smoke requires --mode record" in bad.stderr
