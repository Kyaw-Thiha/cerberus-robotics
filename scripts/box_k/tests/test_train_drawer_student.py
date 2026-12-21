"""CPU tests for the Box K drawer student retrain/eval launcher and result rows."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest

from policy.manipulation.eval import drawer_rollout
from scripts.box_k import drawer_student as ds
from scripts.box_k import results_csv as schema

_TESTS = Path(__file__).resolve().parent
_REPO = _TESTS.parents[2]
SH = _REPO / "scripts" / "box_k" / "train_drawer_student.sh"
DATA = "/workspace/cerberus-data"
DS_ROOT = f"{DATA}/box_k/lerobot/drawer_rl_teacher"
LEG = f"{DATA}/box_k/leg_v2/onnx"
REPO_LOCAL = str(_REPO)
HOST_DATA = "/home/ubuntu/cerberus-data"


def _plan(tmp_path: Path, **overrides):
    work = tmp_path / "work"
    kwargs = {
        "variant": "act", "rollouts": 200, "dataset": DS_ROOT,
        "output_dir": f"{DATA}/box_k/il/drawer_act_t300", "work_dir": str(work),
        "leg_models": LEG, "host_data": HOST_DATA, "repo_root": REPO_LOCAL,
        "episodes": 50, "seed_base": 1000, "parallel_envs": 8, "max_episode_steps": 600,
        "device": "cuda:0", "commit": "abc123", "r2_prefix": "s20/box_k/il",
    }
    kwargs.update(overrides)
    return ds.build_plan(**kwargs)


def test_act_recipe_matches_s19_il_phase_flags_exactly():
    args = ds.build_train_command(variant="act", rollouts=200, dataset=DS_ROOT,
                                  output_dir=f"{DATA}/box_k/il/drawer_act_t300")
    assert args[:4] == [
        f"--dataset.root={DS_ROOT}",
        f"--output_dir={DATA}/box_k/il/drawer_act_t300",
        "--dataset.repo_id=local/go2_arx5",
        "--policy.type=act",
    ]
    episodes = "[" + ",".join(str(i) for i in range(200)) + "]"
    assert args[4:] == [
        "--batch_size=8",
        f"--dataset.episodes={episodes}",
        "--dataset.video_backend=pyav",
        "--log_freq=200",
        "--num_workers=4",
        "--policy.chunk_size=40",
        "--policy.device=cuda",
        "--policy.n_action_steps=40",
        "--policy.push_to_hub=false",
        "--save_checkpoint=true",
        "--save_freq=10000",
        "--steps=100000",
        "--trackio.enable=false",
    ]
    joined = " ".join(args)
    assert "--policy.optimizer_lr" not in joined and "--policy.vision_backbone" not in joined


def test_dp_rollouts50_uses_diffusion_defaults_and_first_50_episodes():
    args = ds.build_train_command(variant="dp", rollouts=50, dataset=DS_ROOT,
                                  output_dir=f"{DATA}/box_k/il/drawer_dp_t300_r50")
    assert args[2] == "--dataset.repo_id=local/go2_arx5"
    assert args[3] == "--policy.type=diffusion"
    assert args[4:] == [
        "--batch_size=8",
        "--dataset.episodes=[" + ",".join(str(i) for i in range(50)) + "]",
        "--dataset.video_backend=pyav",
        "--log_freq=200",
        "--num_workers=4",
        "--policy.device=cuda",
        "--policy.n_action_steps=40",
        "--policy.push_to_hub=false",
        "--save_checkpoint=true",
        "--save_freq=10000",
        "--steps=100000",
        "--trackio.enable=false",
    ]
    joined = " ".join(args)
    for forbidden in ("--policy.horizon", "--policy.n_obs_steps", "--policy.num_inference_steps",
                      "--policy.chunk_size", "--policy.optimizer_lr"):
        assert forbidden not in joined
    plan = _plan(Path("/tmp/unused"), variant="dp", rollouts=50,
                 output_dir=f"{DATA}/box_k/il/drawer_dp_t300_r50")
    assert plan["run_name"] == "drawer_dp_t300_r50"
    assert plan["checkpoint_container"].endswith("/checkpoints/100000/pretrained_model")
    assert plan["cell_ids"]["pinned"] == "drawer_dp_t300_r50_pinned_ep50"
    assert plan["cell_ids"]["free"] == "drawer_dp_t300_r50_free_ep50"
    assert "--algo diffusion_policy" in plan["eval_commands_container"]["pinned"]


def test_plan_eval_modes_seeds_and_sequential_order(tmp_path):
    plan = _plan(tmp_path)
    pinned = plan["eval_commands_container"]["pinned"]
    free = plan["eval_commands_container"]["free"]
    for cmd, mode in ((pinned, "pinned"), (free, "free")):
        assert "scripts/eval_drawer_il.py" in cmd
        assert "--policy learned" in cmd
        assert "--episodes 50" in cmd and "--seed-base 1000" in cmd
        assert "--parallel-envs 8" in cmd and "--max-episode-steps 600" in cmd
        assert "--n-demos 200" in cmd and "--steps 100000" in cmd
        assert f"--base_mode {mode}" in cmd
        assert "--headless" in cmd and "--enable_cameras" in cmd
        assert "--device cuda:0" in cmd
        assert "--algo act" in cmd
        assert "--checkpoint " + plan["checkpoint_container"] in cmd
        assert "--train-log " + plan["work_dir_container"] + "/logs/train.log" in cmd
        assert "best" not in cmd
    assert "--leg_models" not in pinned
    assert f"--leg_models {LEG}" in free
    assert plan["events"][0]["step"] == "train"
    steps = [event["step"] for event in plan["events"]]
    assert steps == ["train", "upload_checkpoints", "eval_pinned", "append_pinned_row",
                     "eval_free", "append_free_row", "upload_results"]
    assert "never concurrent" in plan["kit_rule"]
    remotes = [item["remote"] for item in plan["uploads"]]
    assert remotes == ["s20/box_k/il/drawer_act_t300/checkpoints",
                       "s20/box_k/il/drawer_act_t300/results"]
    assert all(item["command"][1] == "scripts/box_a/r2_transfer.py" and "--check" in item["command"]
               for item in plan["uploads"])


def test_plan_maps_host_paths_to_container(tmp_path):
    work = tmp_path / "host_repo"
    plan = ds.build_plan(
        variant="act", rollouts=200, dataset=f"{DATA}/box_k/lerobot/drawer_rl_teacher",
        output_dir=f"{DATA}/box_k/il/drawer_act_t300", work_dir=str(work / "work"),
        leg_models=LEG, host_data=HOST_DATA, repo_root=str(work),
        episodes=50, seed_base=1000, parallel_envs=8, max_episode_steps=600,
        device="cuda:0", commit="abc", r2_prefix="s20/box_k/il",
    )
    assert plan["output_host"] == f"{HOST_DATA}/box_k/il/drawer_act_t300"
    assert plan["dataset_host"] == f"{HOST_DATA}/box_k/lerobot/drawer_rl_teacher"
    assert plan["work_dir_host"] == str(work / "work")
    assert plan["work_dir_container"] == "/workspace/cerberus/work"


def test_shell_dry_run_prints_plan_without_creating_files(tmp_path):
    work = tmp_path / "dry_work"
    proc = subprocess.run(
        ["bash", str(SH), "--dry-run", "--work-dir", str(work), "--data-dir", HOST_DATA,
         "--commit", "abc123"],
        cwd=_REPO, capture_output=True, text=True, check=False, timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    out = proc.stdout
    assert "drawer_act_t300" in out and "drawer_act_t300_pinned_ep50" in out
    assert "drawer_act_t300_free_ep50" in out
    assert "--policy.type=act" in out and "--policy.chunk_size=40" in out
    assert "--steps=100000" in out and "--base_mode pinned" in out and "--base_mode free" in out
    assert "--leg_models /workspace/cerberus-data/box_k/leg_v2/onnx" in out
    assert "scripts/box_a/r2_transfer.py upload" in out
    assert "s20/box_k/il/drawer_act_t300/checkpoints" in out
    assert "s20/box_k/il/drawer_act_t300/results" in out
    assert not work.exists()
    # --detach is ignored under --dry-run and never spawns.
    proc2 = subprocess.run(
        ["bash", str(SH), "--dry-run", "--detach", "--variant", "dp", "--rollouts", "50",
         "--work-dir", str(work), "--data-dir", HOST_DATA],
        cwd=_REPO, capture_output=True, text=True, check=False, timeout=60,
    )
    assert proc2.returncode == 0, proc2.stderr
    assert "drawer_dp_t300_r50" in proc2.stdout and "--policy.type=diffusion" in proc2.stdout
    assert not work.exists()


def test_shell_rejects_bad_arguments(tmp_path):
    for extra in (["--variant", "bad"], ["--rollouts", "0"], ["--episodes", "0"]):
        proc = subprocess.run(
            ["bash", str(SH), "--dry-run", "--work-dir", str(tmp_path / "w"), *extra],
            cwd=_REPO, capture_output=True, text=True, check=False, timeout=60,
        )
        assert proc.returncode == 2, (extra, proc.returncode, proc.stderr)


def _summary_row(cell_id: str, *, successes: int, n_eval: int, algo: str, n_demos: int):
    return drawer_rollout.drawer_results_row(
        cell_id=cell_id, algo=algo, obs_variant="vision", data_source="rl_teacher",
        n_demos=n_demos, steps=100000, seed=1000, n_eval=n_eval, successes=successes,
        successes_75=6, expert_successes="", env_id="Cerberus-Go2Arx5-ArticulatedOpen-v0",
        scene="lab_cabinet_drawer", dataset_id="drawer_rl_teacher",
        predicate_version="articulated_open_strict_v1",
        predicate="articulated_open_strict_v1:open_fraction>=0.33_held_1.0s;secondary>=0.75",
        open_threshold=0.33, hold_time_s=1.0, secondary_open_threshold=0.75,
        commit="abc123", pretrained_backbone_loaded=True,
        deviations="base_mode=free; leg_policy=v2_onnx",
    )


def _write_summary(eval_root: Path, cell_id: str, base_mode: str, row: dict) -> None:
    cell_dir = eval_root / cell_id
    cell_dir.mkdir(parents=True)
    (cell_dir / "summary.json").write_text(json.dumps({
        "cell_id": cell_id, "row": row, "base_mode": base_mode,
        "leg_models": LEG if base_mode == "free" else None,
    }) + "\n", encoding="utf-8")


def test_append_eval_rows_use_box_k_schema_for_pinned_and_free(tmp_path):
    eval_root = tmp_path / "eval"
    csv_path = tmp_path / "results.csv"
    pinned_id = "drawer_act_t300_pinned_ep50"
    free_id = "drawer_act_t300_free_ep50"
    _write_summary(eval_root, pinned_id, "pinned",
                   _summary_row(pinned_id, successes=25, n_eval=50, algo="act", n_demos=200))
    _write_summary(eval_root, free_id, "free",
                   _summary_row(free_id, successes=20, n_eval=50, algo="act", n_demos=200))
    row_p = ds.append_eval_row(
        eval_root_host=eval_root, cell_id=pinned_id, results_csv=csv_path, variant="act",
        rollouts=200, steps=100000, base_mode="pinned", commit="ignored",
    )
    row_f = ds.append_eval_row(
        eval_root_host=eval_root, cell_id=free_id, results_csv=csv_path, variant="act",
        rollouts=200, steps=100000, base_mode="free", commit="ignored",
    )
    assert list(row_p.keys()) == list(schema.FIELDS)
    assert row_p["skill"] == "articulated_open" and row_p["algo"] == "act"
    assert row_p["base_mode"] == "pinned" and row_p["leg_policy"] == "none"
    assert row_p["interface"] == "joint" and row_p["n_demos"] == 200
    assert row_p["commit"] == "abc123" and row_p["pretrained_backbone_loaded"] is True
    assert row_f["base_mode"] == "free" and row_f["leg_policy"] == "v2_onnx"
    assert row_f["successes"] == 20 and row_f["n_eval"] == 50
    with csv_path.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 2
    assert list(rows[0].keys()) == list(schema.FIELDS)
    assert rows[0]["cell_id"] == pinned_id and rows[1]["cell_id"] == free_id
    assert rows[0]["wilson_lo"] != "" and rows[0]["wilson_hi"] != ""


def test_append_eval_row_dp_algorithm_and_missing_summary(tmp_path):
    eval_root = tmp_path / "eval"
    csv_path = tmp_path / "results.csv"
    cell_id = "drawer_dp_t300_r50_free_ep50"
    _write_summary(eval_root, cell_id, "free",
                   _summary_row(cell_id, successes=10, n_eval=50, algo="diffusion_policy", n_demos=50))
    row = ds.append_eval_row(
        eval_root_host=eval_root, cell_id=cell_id, results_csv=csv_path, variant="dp",
        rollouts=50, steps=100000, base_mode="free", commit="abc123",
    )
    assert row["algo"] == "diffusion_policy" and row["n_demos"] == 50
    with pytest.raises(FileNotFoundError):
        ds.append_eval_row(
            eval_root_host=eval_root, cell_id="missing", results_csv=csv_path, variant="dp",
            rollouts=50, steps=100000, base_mode="free", commit="abc123",
        )


def test_append_row_cli_path(tmp_path):
    eval_root = tmp_path / "eval"
    cell_id = "drawer_act_t300_pinned_ep50"
    _write_summary(eval_root, cell_id, "pinned",
                   _summary_row(cell_id, successes=1, n_eval=10, algo="act", n_demos=200))
    csv_path = tmp_path / "results.csv"
    proc = subprocess.run(
        [sys.executable, str(_REPO / "scripts" / "box_k" / "drawer_student.py"), "append-row",
         "--eval-root-host", str(eval_root), "--cell-id", cell_id,
         "--results-csv", str(csv_path), "--variant", "act", "--rollouts", "200",
         "--steps", "100000", "--base-mode", "pinned", "--commit", "abc123"],
        cwd=_REPO, capture_output=True, text=True, check=False, timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    row = json.loads(proc.stdout)
    assert row["cell_id"] == cell_id and row["successes"] == 1
    assert set(row) == set(schema.FIELDS)
    with csv_path.open(newline="", encoding="utf-8") as fh:
        assert list(csv.DictReader(fh).fieldnames) == list(schema.FIELDS)
