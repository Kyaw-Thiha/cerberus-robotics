"""CPU tests for scripts/run_il_grid.py (pure planner/drop order/subset plan) and sim_runner."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import run_il_grid as rig

from policy.manipulation.eval import sim_runner as sr

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs" / "pick_place_il_grid.yaml"


def cfg():
    return rig.load_grid_config(CONFIG)


def write_manifest(path: Path, n_episodes: int = 200) -> None:
    from policy.manipulation.datasets.schema import DatasetManifest

    manifest = DatasetManifest.from_dict(
        {
            "data_source": "scripted",
            "skill": "pick_place",
            "task": "Cerberus-Go2Arx5-Stack-Cube-IK-Rel-v0",
            "n_episodes": n_episodes,
            "camera_keys": ["wrist_cam_rgb", "wrist_cam_depth", "global_cam_rgb"],
            "image_shape": [224, 224, 3],
            "fps": 20,
            "action_dim": 7,
            "obs_dim": 70,
            "success_only": True,
            "predicate_version": "pick_place_strict_v1",
            "created_with": "test",
        }
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    from policy.manipulation.datasets.schema import save_manifest

    save_manifest(path, manifest)


# --- config & pure planner -------------------------------------------------------------------------------------
def test_shipped_grid_config_defaults():
    c = cfg()
    assert c["algorithms"] == ["bc", "act", "diffusion_policy"]
    assert c["demos"] == [25, 50, 100, 200]
    assert c["eval"]["episodes"] >= c["eval"]["min_episodes"] >= 20
    assert c["eval"]["parallel_envs"] >= 8
    assert c["checkpoints"]["act"] == "checkpoints/last/pretrained_model"
    assert c["checkpoints"]["diffusion_policy"] == "checkpoints/last/pretrained_model"
    assert c["checkpoints"]["bc"] == "**/model_epoch_200.pth"
    assert c["train_overrides"] == {
        "act": {"flags": {"steps": 20000}},
        "diffusion_policy": {"flags": {"steps": 20000}},
    }
    assert rig.parse_drop_order(c["drop_order"]) == [
        {"kind": "demo_count", "value": 200},
        {"kind": "algorithm", "value": "bc"},
        {"kind": "eval_episodes", "value": "reduce"},
    ]


def test_config_validation_rejects_low_eval_and_bad_order():
    c = cfg()
    c["eval"]["min_episodes"] = 10
    with pytest.raises(ValueError, match="min_episodes"):
        rig.validate_grid_config(c)
    c = cfg()
    c["eval"]["parallel_envs"] = 4
    with pytest.raises(ValueError, match="parallel_envs"):
        rig.validate_grid_config(c)
    c = cfg()
    c["drop_order"] = ["bogus:1"]
    with pytest.raises(ValueError, match="unknown drop_order"):
        rig.validate_grid_config(c)


def test_plan_without_budget_is_full_grid():
    plan = rig.plan_cells(
        ["bc", "act", "diffusion_policy"], [25, 50, 100, 200], 30, cfg=cfg()
    )
    assert plan["planned_cells"] == 12
    assert plan["dropped"] == [] and plan["within_budget"]
    assert {c["n_demos"] for c in plan["cells"]} == {25, 50, 100, 200}
    assert {c["algorithm"] for c in plan["cells"]} == {"bc", "act", "diffusion_policy"}
    assert all(c["n_eval_episodes"] == 30 for c in plan["cells"])
    assert plan["planned_hours"] == pytest.approx(sum(c["estimated_hours"] for c in plan["cells"]))


def fake_cost(algorithm, n_demos, n_eval):
    return {"bc": 1.0, "act": 2.0, "diffusion_policy": 3.0}[algorithm] + n_demos / 100.0 + n_eval / 100.0


def test_planner_drops_200_column_first_only_when_needed():
    full = rig.plan_cells(
        ["bc", "act", "diffusion_policy"], [25, 50, 100, 200], 30, cfg=cfg(), cost_fn=fake_cost
    )
    # budget that full grid exceeds but dropping the 200 column fits
    budget = full["planned_hours"] - 1.0
    plan = rig.plan_cells(
        ["bc", "act", "diffusion_policy"],
        [25, 50, 100, 200],
        30,
        cfg=cfg(),
        cost_fn=fake_cost,
        budget_hours=budget,
    )
    assert plan["within_budget"]
    assert all(c["n_demos"] != 200 for c in plan["cells"])
    assert {c["n_demos"] for c in plan["cells"]} == {25, 50, 100}
    assert {c["algorithm"] for c in plan["cells"]} == {"bc", "act", "diffusion_policy"}
    assert all(c["n_eval_episodes"] == 30 for c in plan["cells"])
    assert len(plan["dropped"]) == 3
    assert all(d["reason"] == "drop_order:demo_count=200" for d in plan["dropped"])
    assert plan["adjustments"] == []


def test_planner_drops_bc_before_reducing_eval_episodes():
    full = rig.plan_cells(
        ["bc", "act", "diffusion_policy"], [25, 50, 100, 200], 30, cfg=cfg(), cost_fn=fake_cost
    )
    # drop 200 (3 cells), then bc remaining, still fits at eval 30
    after_200 = sum(
        fake_cost(c["algorithm"], c["n_demos"], 30)
        for c in full["cells"]
        if c["n_demos"] != 200
    )
    after_200_bc = sum(
        fake_cost(c["algorithm"], c["n_demos"], 30)
        for c in full["cells"]
        if c["n_demos"] != 200 and c["algorithm"] != "bc"
    )
    budget = (after_200 + after_200_bc) / 2.0
    plan = rig.plan_cells(
        ["bc", "act", "diffusion_policy"],
        [25, 50, 100, 200],
        30,
        cfg=cfg(),
        cost_fn=fake_cost,
        budget_hours=budget,
    )
    assert plan["within_budget"]
    assert {c["algorithm"] for c in plan["cells"]} == {"act", "diffusion_policy"}
    assert {c["n_demos"] for c in plan["cells"]} == {25, 50, 100}
    assert all(c["n_eval_episodes"] == 30 for c in plan["cells"])
    assert plan["adjustments"] == []
    reasons = {d["reason"] for d in plan["dropped"]}
    assert "drop_order:demo_count=200" in reasons
    assert "drop_order:algorithm=bc" in reasons


def test_planner_reduces_eval_episodes_in_steps_down_to_floor_20():
    # Force after dropping 200 and bc, eval must reduce 30 -> 20
    only_act_dp = [
        c
        for c in rig.plan_cells(
            ["bc", "act", "diffusion_policy"], [25, 50, 100, 200], 30, cfg=cfg(), cost_fn=fake_cost
        )["cells"]
        if c["n_demos"] != 200 and c["algorithm"] != "bc"
    ]
    cost_30 = sum(fake_cost(c["algorithm"], c["n_demos"], 30) for c in only_act_dp)
    cost_20 = sum(fake_cost(c["algorithm"], c["n_demos"], 20) for c in only_act_dp)
    budget = cost_20 + 0.001
    plan = rig.plan_cells(
        ["bc", "act", "diffusion_policy"],
        [25, 50, 100, 200],
        30,
        cfg=cfg(),
        cost_fn=fake_cost,
        budget_hours=budget,
    )
    assert plan["within_budget"]
    assert plan["adjustments"]
    assert plan["eval_episodes"] == 20
    assert all(c["n_eval_episodes"] >= 20 for c in plan["cells"])
    assert {c["n_eval_episodes"] for c in plan["cells"]} == {20}
    # reduction happens only after drop rules were applied
    assert all(d["reason"].startswith("drop_order:") for d in plan["dropped"])


def test_planner_never_goes_below_20_and_marks_budget_exhausted():
    plan = rig.plan_cells(
        ["bc", "act", "diffusion_policy"],
        [25, 50, 100, 200],
        30,
        cfg=cfg(),
        cost_fn=fake_cost,
        budget_hours=0.05,
    )
    assert all(c["n_eval_episodes"] >= 20 for c in plan["cells"])
    assert plan["eval_episodes"] == 20
    assert plan["budget_hours"] == pytest.approx(0.05)
    assert any(d["reason"] == "budget_exhausted" for d in plan["dropped"])
    assert plan["within_budget"]


def test_planner_custom_drop_order_and_determinism():
    plan_a = rig.plan_cells(
        ["diffusion_policy", "bc", "act"],
        [100, 25, 200, 50],
        30,
        cfg=cfg(),
        cost_fn=fake_cost,
        budget_hours=5.0,
        drop_order="algorithm:bc,demo_count:200",
    )
    plan_b = rig.plan_cells(
        ["act", "bc", "diffusion_policy"],
        [25, 50, 100, 200],
        30,
        cfg=cfg(),
        cost_fn=fake_cost,
        budget_hours=5.0,
        drop_order="algorithm:bc,demo_count:200",
    )
    assert plan_a == plan_b
    assert plan_a["drop_order"] == [
        {"kind": "algorithm", "value": "bc"},
        {"kind": "demo_count", "value": 200},
    ]


def test_planner_rejects_bad_inputs():
    with pytest.raises(ValueError, match="eval_episodes"):
        rig.plan_cells(["bc"], [25], 19, cfg=cfg(), min_eval_episodes=20)
    with pytest.raises(ValueError, match="min_eval_episodes"):
        rig.plan_cells(["bc"], [25], 25, cfg=cfg(), min_eval_episodes=10)
    with pytest.raises(ValueError, match="budget_hours"):
        rig.plan_cells(["bc"], [25], 30, cfg=cfg(), budget_hours=0)
    with pytest.raises(ValueError, match="invalid drop_order"):
        rig.parse_drop_order("demo_count")


# --- subset plan -----------------------------------------------------------------------------------------------
def test_subset_plan_first_n_demos():
    info = {"total_episodes": 4, "total_frames": 100, "splits": {"train": "0:4"}}
    rows = [
        {"episode_index": 0, "length": 10},
        {"episode_index": 1, "length": 20},
        {"episode_index": 2, "length": 30},
        {"episode_index": 3, "length": 40},
    ]
    plan = rig.subset_plan(info, rows, 2)
    assert plan["episode_indices"] == [0, 1]
    assert plan["total_frames"] == 30
    assert plan["info"]["total_episodes"] == 2
    assert plan["info"]["total_frames"] == 30
    assert plan["info"]["splits"] == {"train": "0:2"}
    assert [r["episode_index"] for r in plan["episodes"]] == [0, 1]
    with pytest.raises(ValueError, match="cannot take first 5"):
        rig.subset_plan(info, rows, 5)
    with pytest.raises(ValueError, match="positive int"):
        rig.subset_plan(info, rows, 0)
    with pytest.raises(ValueError, match="first 2 episode indices"):
        rig.subset_plan(info, [{"episode_index": 0, "length": 10}, {"episode_index": 2, "length": 5}], 2)


def test_write_subset_without_pyarrow_reports_runtime_error(tmp_path):
    try:
        import pyarrow  # noqa: F401
    except ImportError:
        with pytest.raises(RuntimeError, match="pyarrow"):
            rig.write_lerobot_subset(tmp_path / "src", 2, tmp_path / "dest")
    else:  # pragma: no cover - pyarrow present env
        pytest.skip("pyarrow present; subset writer is exercised on GPU box")


# --- cell runner / harness integration (fake command runner + fake eval) --------------------------------------
def test_grid_runner_builds_algorithm_command_and_writes_harness_json(tmp_path):
    c = cfg()
    c["manifest_path"] = str(tmp_path / "manifest.yaml")
    write_manifest(Path(c["manifest_path"]), 25)
    converted = tmp_path / "converted"
    work = tmp_path / "work"
    results = tmp_path / "results"
    commands = []
    subset_calls = []
    eval_calls = []

    def fake_subset(src, n, dest):
        subset_calls.append((src, n, dest))
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "meta").mkdir(exist_ok=True)
        (dest / "meta" / "info.json").write_text(json.dumps({"total_episodes": n}))

    def fake_cmd(argv):
        commands.append(argv)
        # simulate trainer creating the configured checkpoint
        algo = "bc" if "robomimic" in " ".join(argv) else "act"
        ckpt_dir = work / "train" / algo / "n25"
        if algo == "bc":
            run_models = ckpt_dir / "Cerberus-Go2Arx5-Stack-Cube-IK-Rel-Mimic-v0" / "bc" / "models"
            run_models.mkdir(parents=True, exist_ok=True)
            (run_models / "model_epoch_200.pth").write_text("ckpt")
        else:
            (ckpt_dir / "checkpoints" / "last" / "pretrained_model").mkdir(parents=True, exist_ok=True)

    def fake_eval(cell):
        eval_calls.append(cell)
        return {"successes": 7, "n_eval_episodes": cell["n_eval_episodes"], "label": "MEASURED"}

    runner = rig.make_grid_runner(
        c,
        work_dir=work,
        converted_dataset_dir=converted,
        run_command=fake_cmd,
        eval_runner=fake_eval,
        subset_writer=fake_subset,
    )
    plan = rig.plan_cells(["bc", "act"], [25], 30, cfg=c)
    assert len(plan["cells"]) == 2
    doc = rig.execute_plan(
        c,
        plan,
        work_dir=work,
        results_dir=results,
        converted_dataset_dir=converted,
        runner=runner,
    )
    assert len(doc["rows"]) == 2
    assert len(commands) == 2 and len(eval_calls) == 2
    assert subset_calls[0][1] == 25
    assert all(Path(path).is_file() for path in results.glob("*.json"))
    bc_row = next(r for r in doc["rows"] if r["algorithm"] == "bc")
    act_row = next(r for r in doc["rows"] if r["algorithm"] == "act")
    assert bc_row["successes"] == 7 and bc_row["n_eval_episodes"] == 30
    assert bc_row["success_rate"] == pytest.approx(7 / 30)
    assert bc_row["label"] == "MEASURED"
    assert bc_row["data_source"] == "scripted"
    assert bc_row["config_hash"]
    assert act_row["algorithm"] == "act"
    assert "robomimic" in " ".join(commands[0]) or "robomimic" in " ".join(commands[1])
    assert any("lerobot.scripts.lerobot_train" in " ".join(cmd) for cmd in commands)
    plan_doc = json.loads((results / "plan.json").read_text())
    assert plan_doc["upload"].startswith("none")
    # sleep-free resume check: second execute with a runner that raises must reuse JSONs
    def fail_runner(cell):
        raise AssertionError("runner called for an existing result")

    again = rig.execute_plan(
        c,
        plan,
        work_dir=work,
        results_dir=results,
        converted_dataset_dir=converted,
        runner=fail_runner,
    )
    assert len(again["rows"]) == 2
    assert [r["successes"] for r in again["rows"]] == [r["successes"] for r in doc["rows"]]


def test_grid_runner_trains_only_once_when_checkpoint_exists(tmp_path):
    c = cfg()
    c["manifest_path"] = str(tmp_path / "manifest.yaml")
    write_manifest(Path(c["manifest_path"]), 25)
    commands = []

    def fake_subset(src, n, dest):
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "meta").mkdir(exist_ok=True)
        (dest / "meta" / "info.json").write_text(json.dumps({"total_episodes": n}))

    ckpt = tmp_path / "work" / "train" / "bc" / "n25" / "cerberus_task" / "bc" / "models" / "model_epoch_200.pth"
    ckpt.parent.mkdir(parents=True)
    ckpt.write_text("pretrained")

    runner = rig.make_grid_runner(
        c,
        work_dir=tmp_path / "work",
        converted_dataset_dir=tmp_path / "converted",
        run_command=lambda argv: commands.append(argv),
        eval_runner=lambda cell: {"successes": 1, "n_eval_episodes": cell["n_eval_episodes"], "label": "MEASURED"},
        subset_writer=fake_subset,
    )
    cell = {"algorithm": "bc", "n_demos": 25, "n_eval_episodes": 30}
    result = runner(cell)
    assert result["successes"] == 1
    assert commands == []  # existing checkpoint -> no retrain


def test_resolve_checkpoint_path_supports_glob_and_latest(tmp_path):
    assert rig.resolve_checkpoint_path(tmp_path, "checkpoints/last/pretrained_model") == (
        tmp_path / "checkpoints" / "last" / "pretrained_model"
    )
    old = tmp_path / "run_a" / "models" / "model_epoch_200.pth"
    new = tmp_path / "run_b" / "models" / "model_epoch_200.pth"
    old.parent.mkdir(parents=True)
    new.parent.mkdir(parents=True)
    old.write_text("old")
    new.write_text("new")
    import os

    os.utime(old, ns=(1, 1))
    os.utime(new, ns=(2, 2))
    assert rig.resolve_checkpoint_path(tmp_path, "**/model_epoch_200.pth") == new


def test_grid_runner_errors_when_trainer_writes_no_checkpoint(tmp_path):
    c = cfg()
    c["manifest_path"] = str(tmp_path / "manifest.yaml")
    write_manifest(Path(c["manifest_path"]), 25)
    runner = rig.make_grid_runner(
        c,
        work_dir=tmp_path / "work",
        converted_dataset_dir=tmp_path / "converted",
        run_command=lambda argv: None,
        eval_runner=lambda cell: {"successes": 1, "n_eval_episodes": cell["n_eval_episodes"]},
        subset_writer=lambda src, n, dest: (
            dest.mkdir(parents=True, exist_ok=True),
            (dest / "meta").mkdir(exist_ok=True),
            (dest / "meta" / "info.json").write_text(json.dumps({"total_episodes": n})),
        ),
    )
    with pytest.raises(FileNotFoundError, match="checkpoint"):
        runner({"algorithm": "act", "n_demos": 25, "n_eval_episodes": 30})


def test_bc_command_does_not_enable_action_normalization():
    from policy.manipulation.algorithms.base import get_algorithm

    manifest = {
        "data_source": "scripted",
        "skill": "pick_place",
        "task": "go2_arx5_stack",
        "n_episodes": 1,
        "camera_keys": [],
        "image_shape": [],
        "fps": 20,
        "action_dim": 7,
        "obs_dim": 8,
        "success_only": True,
        "predicate_version": "pick_place_strict_v1",
        "created_with": "test",
    }
    cmd = get_algorithm("bc").build_train_command(Path("/tmp/ds"), Path("/tmp/out"), {"manifest": manifest})
    assert "--normalize_training_actions" not in cmd


# --- sim_runner ------------------------------------------------------------------------------------------------
def test_sim_runner_uses_injected_hooks_and_validates_counts():
    calls = []

    def policy_loader(cell):
        calls.append(("load", cell["checkpoint_path"]))
        return lambda obs: obs

    def episode_runner(cell, policy, config):
        calls.append(("run", cell["algorithm"], config.get("parallel_envs")))
        return {"successes": 8, "n_eval_episodes": 20}

    cell = {"algorithm": "act", "n_demos": 25, "n_eval_episodes": 20, "checkpoint_path": "ckpt"}
    result = sr.sim_runner(
        cell,
        config={"eval": {"parallel_envs": 8, "episodes": 30}},
        policy_loader=policy_loader,
        episode_runner=episode_runner,
    )
    assert result == {
        "successes": 8,
        "n_eval_episodes": 20,
        "label": "MEASURED",
        "config_hash": None,
    }
    assert calls == [("load", "ckpt"), ("run", "act", 8)]

    with pytest.raises(ValueError, match="out of range"):
        sr.sim_runner(
            cell,
            policy_loader=policy_loader,
            episode_runner=lambda c, p, cfg: {"successes": 25, "n_eval_episodes": 20},
        )
    with pytest.raises(ValueError, match="successes must be an int"):
        sr.sim_runner(
            cell,
            policy_loader=policy_loader,
            episode_runner=lambda c, p, cfg: {"successes": True, "n_eval_episodes": 20},
        )


def test_sim_runner_simulator_unavailable_becomes_not_run():
    def policy_loader(cell):
        raise sr.SimulatorUnavailable("no sim here")

    result = sr.sim_runner({"algorithm": "bc", "n_demos": 25, "checkpoint_path": "x"}, policy_loader=policy_loader)
    assert result == {"label": "NOT RUN", "error": "SimulatorUnavailable: no sim here"}


def test_sim_runner_defaults_point_at_lightwheel_kitchen_env():
    assert sr._DEFAULT_EVAL_CONFIG["eval_task"] == "go2_arx5_kitchen_pick_and_place"
    assert sr._DEFAULT_EVAL_CONFIG["parallel_envs"] == 8
    assert sr._DEFAULT_EVAL_CONFIG["max_episode_steps"] == 600
    assert sr._STATE_KEYS == ("joint_pos", "joint_vel", "eef_pos", "eef_quat", "gripper_pos")


def test_pad_cube_contacts_sums_normal_forces_per_view():
    class FakeQ3:
        @staticmethod
        def _to_list(v):
            return v

        @staticmethod
        def _normal_force_value(force, normal):
            return sum(abs(a * b) for a, b in zip(force, normal))

    class FakeView:
        def __init__(self, forces):
            self.forces = forces

        def get_contact_data(self, dt):
            # two contact pairs: pair 0 has one contact, pair 1 has none
            return self.forces, None, [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]], None, [[1, 0]], [[0, 1]]

    probe = sr._PadCubeContacts.__new__(sr._PadCubeContacts)
    probe.q3 = FakeQ3
    probe.dt = 0.05
    probe.views = [FakeView([[2.0, 0.0, 0.0], [0.0, 0.0, 0.0]])]
    assert probe.contact(0) is True
    probe.views = [FakeView([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])]
    assert probe.contact(0) is False


def test_offline_floorplan_fallback_returns_cached_scene(tmp_path, monkeypatch):
    import types

    cache = tmp_path / ".cache" / "lightwheel_sdk" / "floorplan" / "robocasa-robocasakitchen-1-1"
    cache.mkdir(parents=True)
    (cache / "scene.usd").write_text("cached")
    monkeypatch.setenv("HOME", str(tmp_path))
    calls = []

    def original(*args, **kwargs):
        calls.append((args, kwargs))
        return ("remote", {})

    loader = types.ModuleType("floorplan_loader")
    loader.get_usd = original
    pkg = types.ModuleType("lightwheel_sdk")
    loader_pkg = types.ModuleType("lightwheel_sdk.loader")
    loader_pkg.floorplan_loader = loader
    monkeypatch.setitem(__import__("sys").modules, "lightwheel_sdk", pkg)
    monkeypatch.setitem(__import__("sys").modules, "lightwheel_sdk.loader", loader_pkg)
    sr._install_offline_floorplan_fallback()
    path, info = loader.get_usd(scene="robocasakitchen", layout_id=1, style_id=1, backend="robocasa")
    assert str(path).endswith("scene.usd") and info["layout_id"] == 1
    assert calls == []
    path2, _ = loader.get_usd(scene="robocasakitchen", layout_id=2, style_id=1, backend="robocasa")
    assert path2 == "remote" and len(calls) == 1


def test_grid_train_overrides_feed_reduced_schedule_into_command(tmp_path):
    c = cfg()
    c["manifest_path"] = str(tmp_path / "manifest.yaml")
    write_manifest(Path(c["manifest_path"]), 25)
    commands = []

    def fake_cmd(argv):
        commands.append(argv)
        (tmp_path / "work" / "train" / "act" / "n25" / "checkpoints" / "last" / "pretrained_model").mkdir(
            parents=True, exist_ok=True
        )

    runner = rig.make_grid_runner(
        c,
        work_dir=tmp_path / "work",
        converted_dataset_dir=tmp_path / "converted",
        run_command=fake_cmd,
        eval_runner=lambda cell: {"successes": 1, "n_eval_episodes": cell["n_eval_episodes"]},
        subset_writer=lambda src, n, dest: (
            dest.mkdir(parents=True, exist_ok=True),
            (dest / "meta").mkdir(exist_ok=True),
            (dest / "meta" / "info.json").write_text(json.dumps({"total_episodes": n})),
        ),
    )
    runner({"algorithm": "act", "n_demos": 25, "n_eval_episodes": 20})
    assert "--steps=20000" in commands[0]
    assert commands[0][:3] == ["python", "-m", "lerobot.scripts.lerobot_train"]


def test_sim_runner_default_policy_loader_uses_algorithm_adapter(monkeypatch):
    seen = []

    class FakeAlgo:
        def build_eval_policy(self, checkpoint):
            seen.append(checkpoint)
            return lambda obs: obs

    monkeypatch.setattr(sr, "get_algorithm", lambda name: FakeAlgo())
    policy = sr.load_policy_for_cell({"algorithm": "act", "checkpoint_path": "/ckpt/x"})
    assert callable(policy) and seen == ["/ckpt/x"]
    with pytest.raises(ValueError, match="checkpoint_path"):
        sr.load_policy_for_cell({"algorithm": "act"})


def test_sim_runner_module_import_is_heavy_free():
    code = (
        "import sys\n"
        f"sys.path.insert(0, {str(ROOT)!r})\n"
        "import policy.manipulation.eval.sim_runner as sr\n"
        "bad = [m for m in sys.modules if m.split('.')[0] in "
        "('torch', 'lerobot', 'isaaclab', 'isaaclab_arena', 'isaacsim', 'omni', 'gymnasium', 'h5py', 'pyarrow')]\n"
        "assert not bad, bad\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True, cwd=ROOT)



def test_apply_cli_overrides_merges_manifest_and_eval_config(tmp_path):
    import argparse

    eval_cfg = tmp_path / "eval.yaml"
    eval_cfg.write_text(
        "eval:\n  plate_center: [0.34, -0.10, 0.42]\n  plate_half_extents: [0.05, 0.05]\n  parallel_envs: 8\n"
    )
    args = argparse.Namespace(
        manifest_path=str(tmp_path / "manifest.yaml"),
        eval_config=str(eval_cfg),
        plate_center=None,
        plate_half_extents=None,
        parallel_envs=12,
    )
    merged = rig.apply_cli_overrides(cfg(), args)
    assert merged["manifest_path"] == str(tmp_path / "manifest.yaml")
    assert merged["eval"]["plate_center"] == [0.34, -0.10, 0.42]
    assert merged["eval"]["plate_half_extents"] == [0.05, 0.05]
    assert merged["eval"]["parallel_envs"] == 12
    # original unchanged
    assert cfg()["eval"]["parallel_envs"] == 8

    args2 = argparse.Namespace(
        manifest_path=None,
        eval_config=None,
        plate_center=[0.30, 0.0, 0.40],
        plate_half_extents=[0.05, 0.05],
        parallel_envs=4,
    )
    with pytest.raises(ValueError, match="parallel_envs"):
        rig.apply_cli_overrides(cfg(), args2)

def test_run_il_grid_cli_dry_run(tmp_path):
    out = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "run_il_grid.py"),
            "--algorithms",
            "bc",
            "act",
            "diffusion_policy",
            "--demo-counts",
            "25",
            "50",
            "100",
            "200",
            "--budget-hours",
            "10",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        cwd=ROOT,
        check=True,
    )
    plan = json.loads(out.stdout)
    assert plan["budget_hours"] == 10.0
    assert plan["planned_cells"] >= 1
    assert all(c["n_eval_episodes"] >= 20 for c in plan["cells"])


@pytest.mark.parametrize(
    "needle",
    [
        "trackio.enable",
        "lerobot.scripts.lerobot_train",
        "train_overrides",
        "RigidContactView",
        "HTTP 504",
        "455 s",
        "one Kit eval process at a time",
        "observation.environment_state",
    ],
)
def test_runbook_documents_measured_gotchas(needle):
    text = (ROOT / "docs" / "pick_place_il_runbook.md").read_text()
    assert needle in text
    assert "/home/kevin/" not in text.split("## 8.")[0]


def test_grid_runner_does_not_precreate_trainer_output_dir(tmp_path):
    c = cfg()
    c["manifest_path"] = str(tmp_path / "manifest.yaml")
    write_manifest(Path(c["manifest_path"]), 25)
    seen_exists = []

    def fake_cmd(argv):
        train_out = tmp_path / "work" / "train" / "act" / "n25"
        seen_exists.append(train_out.exists())
        # lerobot-train creates its output dir itself
        target = train_out / "checkpoints" / "last" / "pretrained_model"
        target.mkdir(parents=True, exist_ok=True)

    runner = rig.make_grid_runner(
        c,
        work_dir=tmp_path / "work",
        converted_dataset_dir=tmp_path / "converted",
        run_command=fake_cmd,
        eval_runner=lambda cell: {"successes": 1, "n_eval_episodes": cell["n_eval_episodes"]},
        subset_writer=lambda src, n, dest: (
            dest.mkdir(parents=True, exist_ok=True),
            (dest / "meta").mkdir(exist_ok=True),
            (dest / "meta" / "info.json").write_text(json.dumps({"total_episodes": n})),
        ),
    )
    runner({"algorithm": "act", "n_demos": 25, "n_eval_episodes": 30})
    assert seen_exists == [False]
