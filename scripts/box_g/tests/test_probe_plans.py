"""CPU dry-run/plan tests for probes P2/P3/P4 and the G4 drawer chain driver."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

_REPO = Path(__file__).resolve().parents[3]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from scripts.box_g import boxg_common as c
from scripts.box_g import probe_p2_v1_arm_motion as p2
from scripts.box_g import probe_p3_bridge_isolation as p3
from scripts.box_g import probe_p4_v2_demo_trajectory as p4
from scripts.box_g import run_drawer_chain as chain


def test_p2_dry_run_plan(capsys, tmp_path):
    rc = p2.main([
        "--dry-run", "--checkpoint", "ckpt.pt", "--baseline-json", "baseline.json",
        "--out-dir", str(tmp_path),
    ])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["probe"] == "P2" and out["status"] == "DRY_RUN"
    assert out["runner_mode"]["episodes"] == 1024
    assert out["runner_mode"]["extend_to"] == 4096
    assert out["runner_mode"]["policy_mode"] == "v1"
    assert "Play-v2" in out["runner_mode"]["task"]
    assert out["s18_eval_script"] == c.S18_EVAL_SCRIPT
    assert "0.9790" in out["s18_eval_script_evidence"]
    assert "--policy-mode v1" in " ".join(out["command"])
    assert "--no-gate" in out["command"]
    assert out["measurement_only"] is True and out["verdict"] == "NOT COMPUTED (probe)"
    # baseline is optional in measurement-only mode
    assert p2.main(["--dry-run", "--checkpoint", "ckpt.pt", "--out-dir", str(tmp_path / "nobase")]) == 0
    plan_no_base = json.loads(capsys.readouterr().out)
    assert plan_no_base["baseline_json"] is None
    assert "--no-gate" in plan_no_base["command"]
    assert not any("--baseline-json" in arg for arg in plan_no_base["command"])


def test_p3_plan_and_pure_helpers(tmp_path):
    rc = p3.main(["--dry-run", "--leg_models", str(tmp_path / "onnx"), "--out_dir", str(tmp_path)])
    assert rc == 0
    plan = json.loads((tmp_path / "p3_plan.json").read_text()) if (tmp_path / "p3_plan.json").exists() else None
    # dry-run prints plan to stdout and returns 0 without touching the filesystem
    assert plan is None
    table = p3.build_condition_table()
    assert len(table) == 6 and table[0]["condition"] == "A_legacy"
    assert table[0]["arm_action"] == "random" and table[1]["arm_action"] == "zero"
    assert all(table[1]["effective_flags"].values()) is False
    assert all(table[2]["effective_flags"].values()) is False
    assert table[2]["effective_flags"]["leg_rate_50hz"] is True
    assert all(table[5]["effective_flags"].values()) is True
    actions = p3.sample_untrained_arm_policy(42, 8, 20, std=1.0)
    assert actions.shape == (20, 8, 10)
    assert np.all(actions[..., 7:] == 0.0)
    assert set(np.unique(actions[..., 6]).tolist()) <= {-1.0, 1.0}
    assert float(actions[..., :6].std()) > 0.5
    assert np.array_equal(actions, p3.sample_untrained_arm_policy(42, 8, 20, std=1.0))
    variant = p3.write_base_free_teacher_config(tmp_path)
    import yaml

    cfg = yaml.safe_load(variant.read_text(encoding="utf-8"))
    assert cfg["recipe"]["pin_base"] is False
    assert all(v is False for v in cfg["recipe"]["switches"].values())


def test_p4_plan_and_trajectory_helpers(tmp_path, capsys):
    rc = p4.main(["--dry-run", "--checkpoint", "ckpt.pt", "--hdf5", "demos.hdf5",
                  "--out_dir", str(tmp_path)])
    assert rc == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["probe"] == "P4" and plan["arm_interface"] == "joint_target"
    assert set(plan["conditions"]) == {"cond1_no_force", "cond2_20n_2s", "cond3_gaussian_arm"}
    assert plan["conditions"]["cond2_20n_2s"]["force_n"] == 20.0
    assert plan["conditions"]["cond2_20n_2s"]["start_s"] == [5.0, 15.0]
    cond3 = plan["conditions"]["cond3_gaussian_arm"]
    assert cond3["force_n"] == 0.0 and cond3["arm_action"] == "gaussian"
    assert cond3["arm_action_std"] == 1.0 and cond3["label"] == "training env, no bridge"
    rc3 = plan["resolved_conditions"]["cond3_gaussian_arm"]
    assert rc3["num_episodes"] == 128 and rc3["steps"] == 600
    assert rc3["gaussian_arm"] is True and rc3["force_n"] == 0.0
    assert plan["resolved_conditions"]["cond1_no_force"]["num_episodes"] == 256
    # cond3 target builder is pure and uses the exact P3 Gaussian arm draw.
    gauss = p4.build_condition_targets(rc3, None)
    assert gauss.shape == (600, 128, 6) and gauss.dtype == np.float32
    p3_actions = p3.sample_untrained_arm_policy(42, 128, 600, std=1.0)
    assert np.array_equal(gauss, p3_actions[..., :6])
    assert np.array_equal(gauss, p4.build_condition_targets(rc3, None))
    assert np.isclose(float(gauss.std()), 1.0, atol=0.03)
    # --conditions selects only the requested condition in the plan.
    assert p4.main(["--dry-run", "--checkpoint", "ckpt.pt", "--hdf5", "demos.hdf5",
                    "--out_dir", str(tmp_path), "--conditions", "cond3_gaussian_arm"]) == 0
    sel = json.loads(capsys.readouterr().out)
    assert list(sel["resolved_conditions"]) == ["cond3_gaussian_arm"]
    # Explicit CLI overrides apply to Gaussian condition; defaults stay otherwise.
    assert p4.main(["--dry-run", "--checkpoint", "ckpt.pt", "--hdf5", "demos.hdf5",
                    "--out_dir", str(tmp_path), "--conditions", "cond3_gaussian_arm",
                    "--num-episodes", "7", "--steps", "11", "--arm-action-std", "0.5"]) == 0
    ov = json.loads(capsys.readouterr().out)["resolved_conditions"]["cond3_gaussian_arm"]
    assert (ov["num_episodes"], ov["steps"], ov["arm_action_std"]) == (7, 11, 0.5)
    raw = np.arange(20 * 30, dtype=np.float64).reshape(30, 20)
    traj = p4.extract_arm_joint_trajectory(raw)
    assert traj.shape == (30, 6)
    assert traj[0].tolist() == [float(raw[0, i]) for i in p4.ARM_JOINT_INDICES]
    with pytest.raises(ValueError):
        p4.extract_arm_joint_trajectory(np.zeros((5, 10)))
    tiled = p4.tile_trajectories([traj, traj[:5]], num_envs=3, steps=35)
    assert tiled.shape == (35, 3, 6)
    # env 0 cycles demo 0 and holds its last row; env 1 uses the 5-row demo and holds row 4
    assert np.allclose(tiled[29, 0], traj[-1])
    assert np.allclose(tiled[34, 0], traj[-1])
    assert np.allclose(tiled[34, 1], traj[4])


def test_drawer_dry_run_plan(tmp_path, capsys):
    rc = chain.main(["--dry-run", "--out_dir", str(tmp_path)])
    assert rc == 0
    plan = json.loads(capsys.readouterr().out)
    variants = plan["variants"]
    # L3 is opt-in and skipped by default.
    assert [v["variant"] for v in variants] == list(c.DRAWER_VARIANT_ORDER[:3])
    assert "L3 skipped" in plan["l3_status"]
    assert all(v["switches_train"]["success_termination"] is False for v in variants)
    assert all(v["switches_train"]["stage_gating"] is False for v in variants)
    assert all(not v["switches_train"]["staged_reset_buffer"] for v in variants[:1])
    assert variants[1]["switches_train"]["staged_reset_buffer"] is True
    assert variants[2]["switches_train"]["start_open_curriculum"] is True
    assert variants[2]["switches_eval"]["start_open_curriculum"] is False
    assert all(v["eval_every_iterations"] == 50 for v in variants)
    assert all(v["usable_threshold"] == 0.5 for v in variants)
    assert "500" in " ".join(variants[0]["rollout_command"])

    # Opt-in flag plus evidence saying the gripper cannot hold enables L3 (hook + zero friction).
    evidence = tmp_path / "p1_audit.json"
    evidence.write_text(json.dumps({"gripper_cannot_hold_handle": True}))
    assert chain.main(["--dry-run", "--out_dir", str(tmp_path / "e1"),
                       "--enable_l3", "--l3_evidence", str(evidence)]) == 0
    plan_l3 = json.loads(capsys.readouterr().out)
    assert [v["variant"] for v in plan_l3["variants"]] == list(c.DRAWER_VARIANT_ORDER)
    l3 = plan_l3["variants"][3]
    assert l3["switches_train"]["push_or_hook"] is True
    assert l3["switches_train"]["staged_reset_buffer"] is True
    assert l3["switches_train"]["start_open_curriculum"] is True
    assert l3["switches_eval"]["start_open_curriculum"] is False
    assert l3["zero_handle_friction"] is True
    # Without positive evidence L3 stays skipped even with the flag.
    evidence.write_text(json.dumps({"gripper_cannot_hold_handle": False}))
    assert chain.main(["--dry-run", "--out_dir", str(tmp_path / "e2"),
                       "--enable_l3", "--l3_evidence", str(evidence)]) == 0
    plan_no = json.loads(capsys.readouterr().out)
    assert [v["variant"] for v in plan_no["variants"]] == list(c.DRAWER_VARIANT_ORDER[:3])
    assert "L3 skipped" in plan_no["l3_status"]


def test_probe_runner_parsers_have_no_device_conflict_and_cameras_false(monkeypatch):
    import types

    class FakeAppLauncher:
        @staticmethod
        def add_app_launcher_args(parser):
            parser.add_argument("--device", type=str, default=None)
            parser.add_argument("--enable_cameras", action="store_true", default=True)
            parser.add_argument("--headless", action="store_true", default=False)

    isaaclab_mod = types.ModuleType("isaaclab")
    app_mod = types.ModuleType("isaaclab.app")
    app_mod.AppLauncher = FakeAppLauncher
    isaaclab_mod.app = app_mod

    saved = {k: sys.modules.get(k) for k in ("isaaclab", "isaaclab.app")}
    monkeypatch.setitem(sys.modules, "isaaclab", isaaclab_mod)
    monkeypatch.setitem(sys.modules, "isaaclab.app", app_mod)
    try:
        # P2 path: the arm-motion stability runner builds its own parser.
        runner = p2._load_runner()
        runner_parser = runner._build_parser()
        ns = runner_parser.parse_args(
            [
                "--checkpoint", "c.pt",
                "--baseline-json", "b.json",
                "--output", "o.json",
                "--device", "cpu",
            ]
        )
        assert ns.device == "cpu"
        assert ns.enable_cameras is False

        p3_parser = p3.build_parser(add_launcher=True)
        p3_args = p3_parser.parse_args(
            [
                "--leg_models", "/x",
                "--out_dir", "/tmp/p3",
                "--device", "cpu",
            ]
        )
        assert p3_args.device == "cpu"
        assert p3_args.enable_cameras is False

        p4_parser = p4.build_parser(add_launcher=True)
        p4_args = p4_parser.parse_args(
            [
                "--checkpoint", "c.pt",
                "--hdf5", "d.hdf5",
                "--out_dir", "/tmp/p4",
                "--device", "cpu",
            ]
        )
        assert p4_args.device == "cpu"
        assert p4_args.enable_cameras is False
    finally:
        for key, value in saved.items():
            if value is None:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = value
        sys.modules.pop("_boxg_p2_arm_eval", None)


def test_drawer_chain_propagates_variant_failure(tmp_path, monkeypatch):
    def fake_run_variant(args, variant):
        return {"variant": variant, "failed": True, "usable": False, "train_returncode": 0}

    monkeypatch.setattr(chain, "run_variant", fake_run_variant)
    rc = chain.main(["--out_dir", str(tmp_path), "--variants", "L0_lab"])
    assert rc == 1
    saved = json.loads((tmp_path / "variant_result_L0_lab.json").read_text())
    assert saved["failed"] is True


def test_p4_registers_plugin_tasks_and_uses_joint_targets_and_world_force():
    src = (Path(__file__).resolve().parents[1] / "probe_p4_v2_demo_trajectory.py").read_text()
    assert "from policy.locomotion.plugins.jeplo_lab3.env import register" in src
    assert "jeplo_env_register.register_all()" in src
    assert 'env_cfg.arm_interface = "joint_targets"' in src
    assert "is_global=True" in src
    assert 'PLAY_TASK = "Isaac-Go2-Arx5-JeploLab3-ArmAware-Play-v2"' in src


def test_p4_cond3_gaussian_arm_pure_helpers():
    from types import SimpleNamespace

    res = p4.resolve_p4_condition("cond3_gaussian_arm")
    assert res["num_episodes"] == 128 and res["steps"] == 600
    assert res["force_n"] == 0.0 and res["duration_s"] == 0.0
    assert res["arm_action"] == "gaussian" and res["arm_action_std"] == 1.0
    assert res["gaussian_arm"] is True and res["label"] == "training env, no bridge"
    # No force window for cond3; force windows still work for cond2.
    starts, ends, angles = p4._episode_force_steps(
        SimpleNamespace(num_episodes=128, seed=42), 0.02, "cond3_gaussian_arm"
    )
    assert starts.shape == ends.shape == angles.shape == (128,)
    assert np.all(starts == 0) and np.all(ends == 0) and np.all(angles == 0.0)
    starts2, ends2, angles2 = p4._episode_force_steps(
        SimpleNamespace(num_episodes=4, seed=42), 0.02, "cond2_20n_2s"
    )
    assert starts2.shape == (4,) and np.all(ends2 > starts2) and angles2.shape == (4,)
    # Gaussian targets match P3's arm draw exactly for the same seed/env/step count.
    p3_arm = p3.sample_untrained_arm_policy(42, 16, 32, std=1.0)[..., :6]
    gauss = p4.build_condition_targets(
        p4.resolve_p4_condition("cond3_gaussian_arm", num_episodes=16, steps=32), None
    )
    assert np.array_equal(gauss, p3_arm)
    with pytest.raises(ValueError):
        p4.resolve_p4_condition("cond9_nope")
    with pytest.raises(ValueError):
        p4.build_condition_targets(p4.resolve_p4_condition("cond1_no_force", num_episodes=4, steps=2), None)
