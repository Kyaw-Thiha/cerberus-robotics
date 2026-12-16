"""Pure-CPU tests for the JEPLO CTS YAML config, train-entry helpers and warm-start planning."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import pytest

RL_DIR = Path(__file__).resolve().parents[1]


def _load(filename: str, name: str):
    path = RL_DIR / filename
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


cfg_mod = _load("config.py", "_jeplo_rl_config_under_test")
cio = _load("checkpoint_io.py", "_jeplo_rl_checkpoint_io_under_test")
train = _load("train_jeplo_lab3.py", "_jeplo_rl_train_under_test")


def _v1_policy_shapes():
    return cio.expected_jeplo_policy_shapes(
        actor_input_dim=237,
        critic_input_dim=845,
        proprio_hist_dim=450,
        height_scan_dim=300,
        priv_dim=50,
        jepa_feature_dim=512,
        num_actions=12,
    )


def _v2_policy_shapes():
    return cio.expected_jeplo_policy_shapes(
        actor_input_dim=254,
        critic_input_dim=1051,
        proprio_hist_dim=620,
        height_scan_dim=300,
        priv_dim=69,
        jepa_feature_dim=512,
        num_actions=12,
    )


def _est_shapes(hist_dim):
    return cio.expected_jeplo_estimator_shapes(
        prop_hist_dim=hist_dim, num_depth_channels=2, action_hist_dim=60
    )


def test_yaml_matches_adapted_v1_by_original_command_and_jepo_values():
    cfg = cfg_mod.load_config()
    t = cfg["training"]
    assert t["num_envs"] == 4096
    assert t["num_steps_per_env"] == 24
    assert t["max_total_iterations"] == 17000
    assert t["seed"] == 42
    assert t["save_interval"] == 250
    assert t["empirical_normalization"] is False
    assert t["logger"] == "tensorboard"
    assert t["export_onnx_on_save"] is True
    a = cfg["algorithm"]
    assert a["student_env_ratio"] == 0.25
    assert a["warmup_iters"] == [0, 0]
    assert a["learning_rate"] == pytest.approx(3.0e-4)
    assert a["student_encoder_learning_rate"] == pytest.approx(2.0e-4)
    assert a["student_encoder_loss_coef"] == 1.0
    assert a["num_learning_epochs"] == 10
    assert a["num_mini_batches"] == 4
    assert a["clip_param"] == 0.2
    assert a["gamma"] == 0.99
    assert a["lam"] == 0.95
    assert a["entropy_coef"] == 0.01
    assert a["value_loss_coef"] == 1.0
    assert a["schedule"] == "adaptive"
    assert a["desired_kl"] == 0.01
    assert a["max_grad_norm"] == 1.0
    p = cfg["policy"]
    assert p["actor_hidden_dims"] == [512, 256, 128]
    assert p["critic_hidden_dims"] == [512, 256, 128]
    assert p["activation"] == "elu"
    assert p["init_noise_std"] == 1.0
    assert p["jepa_feature_dim"] == 512
    e = cfg["estimator"]
    assert e["update_interval"] == 5
    assert e["num_depth_channels"] == 2
    assert e["learning_rate"] == pytest.approx(5.0e-4)
    assert e["num_mini_batches"] == 2
    assert e["num_learning_epochs"] == 5
    assert e["max_grad_norm"] == 10.0
    assert e["sigreg_num_slices"] == 512
    assert e["sigreg_coef"] == 0.1
    assert e["sigreg_knots"] == 17
    payload = cfg["env"]["arm_payload"]
    assert payload["enabled"] is False  # fused GO2_ARX5 already carries the arm (reviewer S3)
    assert payload["range_kg"] == [1.0, 2.5]
    assert payload["mount_xyz_m"] == [0.0, 0.0, 0.07]
    assert payload["base_mass_kg"] == pytest.approx(7.277)
    assert payload["extend_authors_range"] is True
    assert cfg["observation"] == {"arm_aware": True, "history_length": 10, "height_scan_dim": 300}
    assert cfg["run"]["measure_throughput_minutes"] == 5
    assert cfg["run"]["max_minutes"] is None


def test_config_layout_and_runner_mapping():
    cfg = cfg_mod.load_config()
    layout = cfg_mod.observation_layout_from_config(cfg)
    assert layout.total_obs_dim == 1051
    assert layout.frame_dim == 62
    runner_cfg = cfg_mod.runner_config(cfg)
    assert runner_cfg["num_steps_per_env"] == 24
    assert runner_cfg["save_interval"] == 250
    assert runner_cfg["empirical_normalization"] is False
    assert runner_cfg["logger"] == "tensorboard"
    assert runner_cfg["algorithm"]["learning_rate"] == pytest.approx(3.0e-4)
    assert runner_cfg["policy"]["actor_hidden_dims"] == [512, 256, 128]
    assert runner_cfg["estimator"]["update_interval"] == 5
    # deep copy: mutating returned cfg does not mutate original
    runner_cfg["algorithm"]["learning_rate"] = 1.0
    assert cfg["algorithm"]["learning_rate"] == pytest.approx(3.0e-4)


def test_config_validation_rejects_bad_values():
    base = cfg_mod.load_config()
    bad = cfg_mod.apply_cli_overrides(base)
    bad["algorithm"]["warmup_iters"] = [10, 5]
    with pytest.raises(ValueError, match="warmup_iters"):
        cfg_mod.validate_config(bad)
    bad = cfg_mod.apply_cli_overrides(base)
    bad["training"]["logger"] = "print"
    with pytest.raises(ValueError, match="logger"):
        cfg_mod.validate_config(bad)
    bad = cfg_mod.apply_cli_overrides(base)
    bad["algorithm"]["learning_rate"] = 0.0
    with pytest.raises(ValueError, match="learning_rate"):
        cfg_mod.validate_config(bad)
    bad = cfg_mod.apply_cli_overrides(base)
    bad["env"]["arm_payload"]["range_kg"] = [2.0, 1.0]
    with pytest.raises(ValueError, match="range_kg"):
        cfg_mod.validate_config(bad)
    bad = cfg_mod.apply_cli_overrides(base)
    bad["policy"]["jepa_feature_dim"] = 256
    with pytest.raises(ValueError, match="jepa_feature_dim"):
        cfg_mod.validate_config(bad)


def test_cli_overrides_and_reproduction_mode():
    cfg = cfg_mod.load_config()
    over = cfg_mod.apply_cli_overrides(
        cfg,
        num_envs=16,
        max_iterations=3,
        seed=7,
        run_name="smoke",
        max_minutes=12.5,
        throughput_json="outputs/x/t.json",
        resume_checkpoint="some/model.pt",
    )
    assert over["training"]["num_envs"] == 16
    assert over["training"]["max_total_iterations"] == 3
    assert over["training"]["seed"] == 7
    assert over["training"]["run_name"] == "smoke"
    assert over["run"]["max_minutes"] == 12.5
    assert over["run"]["throughput_json"] == "outputs/x/t.json"
    assert over["run"]["resume_checkpoint"] == "some/model.pt"
    assert over["observation"]["arm_aware"] is True
    assert cfg["training"]["num_envs"] == 4096  # original untouched

    repro = cfg_mod.apply_cli_overrides(cfg, reproduction_mode=True)
    assert repro["run"]["reproduction_mode"] is True
    assert repro["observation"]["arm_aware"] is False
    assert repro["env"]["arm_payload"]["enabled"] is False
    assert cfg_mod.observation_layout_from_config(repro).total_obs_dim == 845
    args = argparse.Namespace(task=None, reproduction_mode=True)
    assert train.resolve_task_id(repro, args) == repro["tasks"]["reproduction"]
    assert train.resolve_task_id(over, argparse.Namespace(task=None, reproduction_mode=False)) == over["tasks"]["arm_aware"]
    assert train.resolve_task_id(over, argparse.Namespace(task="Custom-Task", reproduction_mode=False)) == "Custom-Task"


def test_parser_flags_and_remaining_iterations():
    parser = train.build_parser()
    args = parser.parse_args(
        [
            "--task",
            "T",
            "--resume-checkpoint",
            "ckpt.pt",
            "--max-minutes",
            "30",
            "--throughput-json",
            "out.json",
            "--reproduction-mode",
            "--num-envs",
            "8",
            "--max-iterations",
            "5",
        ]
    )
    assert args.task == "T"
    assert args.resume_checkpoint == "ckpt.pt"
    assert args.max_minutes == 30.0
    assert args.throughput_json == Path("out.json")
    assert args.reproduction_mode is True
    assert args.num_envs == 8
    assert args.max_iterations == 5
    assert train.compute_remaining_iterations(17000, 16199) == 801
    assert train.compute_remaining_iterations(17000, 17000) == 0
    assert train.compute_remaining_iterations(17000, 18000) == 0
    with pytest.raises(ValueError):
        train.compute_remaining_iterations(-1, 0)


def test_apply_args_to_config_and_log_dir_name(tmp_path):
    cfg = cfg_mod.load_config()
    args = argparse.Namespace(
        task=None,
        num_envs=16,
        max_iterations=3,
        seed=None,
        run_name="smoke",
        logger="tensorboard",
        max_minutes=None,
        throughput_json=None,
        reproduction_mode=True,
        resume_checkpoint=None,
    )
    out = train.apply_args_to_config(cfg, args)
    assert out["training"]["num_envs"] == 16
    assert out["observation"]["arm_aware"] is False
    out["run"]["output_root"] = str(tmp_path)
    log_dir = Path(train.make_log_dir(out))
    assert log_dir.parent == tmp_path / "jeplo_lab3"
    assert log_dir.name.endswith("_smoke")
    assert log_dir.is_dir()


def test_plan_layout_warm_start_expand_and_same_layout():
    old_policy = _v1_policy_shapes()
    new_policy = _v2_policy_shapes()
    old_est = _est_shapes(450)
    new_est = _est_shapes(620)

    # v1 checkpoint -> arm-aware v2: expand the 5 policy first layers + estimator prop_hist_encoder.0
    plan = cio.plan_layout_warm_start(
        dict(old_policy),
        dict(old_est),
        old_policy_shapes=old_policy,
        new_policy_shapes=new_policy,
        old_estimator_shapes=old_est,
        new_estimator_shapes=new_est,
    )
    assert plan["mode"] == "expand"
    assert plan["policy_mode"] == "expand"
    assert plan["estimator_mode"] == "expand"
    assert set(plan["expanded_keys"]) == {
        "actor.0.weight",
        "critic.0.weight",
        "proprio_hist_encoder.0.weight",
        "priv_encoder.0.weight",
        "student_encoder.proprio_encoder.0.weight",
    }
    assert plan["expanded_estimator_keys"] == ["prop_hist_encoder.0.weight"]
    assert "actor.0.bias" in plan["unchanged_keys"]
    assert "prop_hist_encoder.0.weight" not in plan["unchanged_estimator_keys"]

    # already-v2 shapes -> same-layout full resume
    plan_same = cio.plan_layout_warm_start(
        dict(new_policy),
        dict(new_est),
        old_policy_shapes=old_policy,
        new_policy_shapes=new_policy,
        old_estimator_shapes=old_est,
        new_estimator_shapes=new_est,
    )
    assert plan_same["mode"] == "same_layout"
    assert plan_same["expanded_keys"] == []
    assert plan_same["expanded_estimator_keys"] == []

    # reproduction mode v1 layout: old == new -> same_layout
    plan_v1 = cio.plan_layout_warm_start(
        dict(old_policy),
        dict(old_est),
        old_policy_shapes=old_policy,
        new_policy_shapes=old_policy,
        old_estimator_shapes=old_est,
        new_estimator_shapes=old_est,
    )
    assert plan_v1["mode"] == "same_layout"


def test_plan_layout_warm_start_rejects_bad_shapes():
    old_policy = _v1_policy_shapes()
    new_policy = _v2_policy_shapes()
    old_est = _est_shapes(450)
    new_est = _est_shapes(620)
    bad = dict(old_policy)
    bad["actor.6.weight"] = (99, 128)  # not an expandable first layer and wrong even for old
    with pytest.raises(cio.CheckpointShapeError):
        cio.plan_layout_warm_start(
            bad,
            None,
            old_policy_shapes=old_policy,
            new_policy_shapes=new_policy,
            old_estimator_shapes=old_est,
            new_estimator_shapes=new_est,
        )
    # missing estimator state is allowed (estimator remains random)
    plan = cio.plan_layout_warm_start(
        dict(old_policy),
        None,
        old_policy_shapes=old_policy,
        new_policy_shapes=new_policy,
        old_estimator_shapes=old_est,
        new_estimator_shapes=new_est,
    )
    assert plan["estimator_mode"] == "absent"
    assert plan["mode"] == "expand"
    assert plan["expanded_estimator_keys"] == []


class _StubTrainRunner:
    def __init__(self):
        self.learn_calls = []
        self.export_calls = []

    def learn(self, iterations):
        self.learn_calls.append(int(iterations))
        return {"last_loss_dict": {"surrogate": 0.1}, "stopped_by_time": False}

    def export_policy_onnx(self, export_dir):
        self.export_calls.append(str(export_dir))


def test_final_step_exports_onnx_by_default_via_stub_runner(tmp_path):
    cfg = cfg_mod.load_config()
    assert cfg["training"]["export_onnx_on_save"] is True
    assert cfg_mod.runner_config(cfg)["export_onnx_on_save"] is True

    stub = _StubTrainRunner()
    result = train.run_training_and_final_export(stub, 5, str(tmp_path), cfg)
    assert stub.learn_calls == [5]
    expected_dir = str(tmp_path / "exported")
    assert stub.export_calls == [expected_dir]
    assert result["exported_onnx_dir"] == expected_dir
    assert result["last_loss_dict"] == {"surrogate": 0.1}

    # even with 0 remaining iterations the final deploy pair is exported
    stub_zero = _StubTrainRunner()
    result_zero = train.run_training_and_final_export(stub_zero, 0, str(tmp_path), cfg)
    assert stub_zero.learn_calls == []
    assert stub_zero.export_calls == [expected_dir]
    assert result_zero["exported_onnx_dir"] == expected_dir

    # disabled explicitly -> no export call
    cfg_off = cfg_mod.apply_cli_overrides(cfg)
    cfg_off["training"]["export_onnx_on_save"] = False
    stub_off = _StubTrainRunner()
    result_off = train.run_training_and_final_export(stub_off, 2, str(tmp_path), cfg_off)
    assert stub_off.learn_calls == [2]
    assert stub_off.export_calls == []
    assert result_off["exported_onnx_dir"] is None


class _StubSimulationApp:
    def __init__(self, *, fail_close: bool = False):
        self.close_calls = 0
        self.fail_close = fail_close

    def close(self):
        self.close_calls += 1
        if self.fail_close:
            raise RuntimeError("close failed")


class _FlushSpy:
    def __init__(self):
        self.parts = []
        self.flushes = 0

    def write(self, text):
        self.parts.append(text)
        return len(text)

    def flush(self):
        self.flushes += 1

    @property
    def text(self):
        return "".join(self.parts)


def test_run_with_simulation_app_success_returns_and_closes():
    app = _StubSimulationApp(fail_close=True)
    exits = []
    result = train.run_with_simulation_app(app, lambda: 7, crash_path=None, exit_fn=exits.append)
    assert result == 7
    assert app.close_calls == 1
    assert exits == []


def test_run_with_simulation_app_crash_prints_writes_json_flushes_and_exits_3(tmp_path, monkeypatch):
    out_spy, err_spy = _FlushSpy(), _FlushSpy()
    monkeypatch.setattr(sys, "stdout", out_spy)
    monkeypatch.setattr(sys, "stderr", err_spy)
    app = _StubSimulationApp()
    exits = []
    crash_path = tmp_path / "run" / "crash.json"

    def boom():
        raise ValueError("boom-42")

    with pytest.raises(ValueError, match="boom-42"):
        train.run_with_simulation_app(
            app, boom, crash_path=crash_path, exit_fn=exits.append, context="unit-train"
        )
    assert exits == [3]
    assert app.close_calls == 1
    assert out_spy.flushes >= 1 and err_spy.flushes >= 1
    assert "Traceback (most recent call last)" in err_spy.text
    assert "ValueError: boom-42" in err_spy.text
    payload = json.loads(crash_path.read_text(encoding="utf-8"))
    assert payload["schema"] == "cerberus.crash/1"
    assert payload["context"] == "unit-train"
    assert payload["status"] == "crashed"
    assert payload["exit_code"] == 3
    assert payload["error_type"] == "ValueError"
    assert payload["error"] == "boom-42"
    assert "ValueError: boom-42" in payload["traceback"]


def test_run_with_simulation_app_crash_without_crash_path_still_exits_3(capsys):
    app = _StubSimulationApp()
    exits = []

    def boom():
        raise RuntimeError("no-output-path")

    with pytest.raises(RuntimeError, match="no-output-path"):
        train.run_with_simulation_app(app, boom, crash_path=None, exit_fn=exits.append)
    assert exits == [3]
    assert app.close_calls == 1
    assert "RuntimeError: no-output-path" in capsys.readouterr().err
    assert train.write_crash_json(None, RuntimeError("x")) is None


def test_run_with_simulation_app_crash_write_failure_keeps_traceback_and_exit(tmp_path, capsys):
    blocker = tmp_path / "not-a-dir"
    blocker.write_text("x", encoding="utf-8")
    bad_path = blocker / "crash.json"
    app = _StubSimulationApp()
    exits = []

    def boom():
        raise KeyError("bad-write-path")

    with pytest.raises(KeyError, match="bad-write-path"):
        train.run_with_simulation_app(app, boom, crash_path=bad_path, exit_fn=exits.append)
    assert exits == [3]
    assert app.close_calls == 1
    captured = capsys.readouterr()
    assert "could not write crash.json" in captured.out
    assert "KeyError: 'bad-write-path'" in captured.err


def test_payload_failures_reraise_unless_disabled_or_reproduction():
    cfg = cfg_mod.load_config()
    assert cfg["env"]["arm_payload"]["enabled"] is False  # default off for fused env
    # explicitly enabled payload must raise on failure (not swallow)
    cfg["env"]["arm_payload"]["enabled"] = True
    env_cfg = object()
    calls = []

    def ok_apply(cfg_obj, **kwargs):
        calls.append((cfg_obj, kwargs))
        return {"applied": True, "stub": True}

    report = train.apply_arm_payload(env_cfg, cfg, apply_fn=ok_apply)
    assert report == {"applied": True, "stub": True}
    assert calls == [
        (
            env_cfg,
            {
                "mass_range_kg": [1.0, 2.5],
                "base_mass_kg": 7.277,
                "mount_xyz_m": (0.0, 0.0, 0.07),
                "jitter_m": 0.03,
                "extend_authors_range": True,
            },
        )
    ]

    def failing_apply(cfg_obj, **kwargs):
        raise ValueError("missing event randomize_rigid_body_mass_base")

    with pytest.raises(ValueError, match="missing event"):
        train.apply_arm_payload(env_cfg, cfg, apply_fn=failing_apply)
    # generic Exception subclasses are not swallowed either
    with pytest.raises(RuntimeError, match="payload boom"):
        train.apply_arm_payload(
            env_cfg, cfg, apply_fn=lambda *a, **k: (_ for _ in ()).throw(RuntimeError("payload boom"))
        )

    # disabled -> skipped, apply_fn not called
    cfg_disabled = cfg_mod.apply_cli_overrides(cfg)
    cfg_disabled["env"]["arm_payload"]["enabled"] = False
    called = []

    def must_not_call(*args, **kwargs):
        called.append(True)
        raise AssertionError("apply_fn must not be called")

    skipped = train.apply_arm_payload(env_cfg, cfg_disabled, apply_fn=must_not_call)
    assert skipped["applied"] is False and "disabled" in skipped["reason"]
    assert called == []
    # reproduction_mode argument -> skipped even if the config still has enabled true
    skipped_repro = train.apply_arm_payload(
        env_cfg, cfg, reproduction_mode=True, apply_fn=must_not_call
    )
    assert skipped_repro["applied"] is False and "reproduction" in skipped_repro["reason"]
    assert called == []
    # cfg run reproduction_mode true -> skipped too
    cfg_repro = cfg_mod.load_config()
    cfg_repro["run"]["reproduction_mode"] = True
    skipped_cfg_repro = train.apply_arm_payload(env_cfg, cfg_repro, apply_fn=must_not_call)
    assert skipped_cfg_repro["applied"] is False and "reproduction" in skipped_cfg_repro["reason"]
    assert called == []


def test_iterations_semantics_new_vs_absolute_and_warm_start_reset_flag(capsys):
    cfg = cfg_mod.load_config()
    assert cfg["training"]["iterations"] is None
    assert cfg["training"]["max_total_iterations"] == 17000
    assert cfg["run"]["reset_iteration_counters_on_warm_start"] is True

    # real v1 checkpoint fact: completed_iterations=16200 -> default absolute target leaves 800
    remaining, semantics = train.resolve_remaining_iterations(cfg, 16200)
    assert remaining == 800 and semantics == "absolute_total"
    train.print_iteration_plan(
        current_learning_iteration=16200,
        remaining=remaining,
        semantics=semantics,
        cfg=cfg,
        resume_report={"mode": "warm_start_zero_columns", "reset_iteration_counters_on_warm_start": True},
    )
    out = capsys.readouterr().out
    assert "ITERATION PLAN" in out
    assert "ABSOLUTE total target = 17000" in out and "remaining = 800" in out
    assert "reset_iteration_counters_on_warm_start=True" in out

    # --iterations N = NEW iterations after warm start (no subtraction of completed iterations)
    new_cfg = cfg_mod.apply_cli_overrides(cfg, iterations=1500)
    assert new_cfg["training"]["iterations"] == 1500
    assert train.resolve_remaining_iterations(new_cfg, 16200) == (1500, "new_iterations")
    assert train.resolve_remaining_iterations(new_cfg, 0) == (1500, "new_iterations")
    train.print_iteration_plan(
        current_learning_iteration=16200,
        remaining=1500,
        semantics="new_iterations",
        cfg=new_cfg,
        resume_report=None,
    )
    out_new = capsys.readouterr().out
    assert "NEW iterations this run = 1500" in out_new and "ignores completed counter" in out_new

    # explicit absolute option still wins when passed alone; clears training.iterations
    abs_cfg = cfg_mod.apply_cli_overrides(new_cfg, max_iterations=18000)
    assert abs_cfg["training"]["max_total_iterations"] == 18000
    assert abs_cfg["training"]["iterations"] is None
    assert train.resolve_remaining_iterations(abs_cfg, 16200) == (1800, "absolute_total")

    # both together refused
    with pytest.raises(ValueError, match="mutually exclusive"):
        cfg_mod.apply_cli_overrides(cfg, iterations=10, max_iterations=17000)

    # reset flag override
    off = cfg_mod.apply_cli_overrides(cfg, reset_iteration_counters_on_warm_start=False)
    assert off["run"]["reset_iteration_counters_on_warm_start"] is False
    on = cfg_mod.apply_cli_overrides(off, reset_iteration_counters_on_warm_start=True)
    assert on["run"]["reset_iteration_counters_on_warm_start"] is True

    # config validation
    bad = cfg_mod.apply_cli_overrides(cfg)
    bad["training"]["iterations"] = -1
    with pytest.raises(ValueError, match="training.iterations"):
        cfg_mod.validate_config(bad)
    bad = cfg_mod.apply_cli_overrides(cfg)
    bad["run"]["reset_iteration_counters_on_warm_start"] = "yes"
    with pytest.raises(ValueError, match="reset_iteration_counters_on_warm_start"):
        cfg_mod.validate_config(bad)


def test_parser_iterations_and_absolute_flags():
    parser = train.build_parser()
    a = parser.parse_args(["--iterations", "123", "--no-reset-iteration-counters-on-warm-start"])
    assert a.iterations == 123
    assert a.max_iterations is None
    assert a.reset_iteration_counters_on_warm_start is False
    b = parser.parse_args(["--max-total-iterations", "19000"])
    assert b.max_iterations == 19000 and b.iterations is None
    c = parser.parse_args(["--max_iterations", "18000", "--reset-iteration-counters-on-warm-start"])
    assert c.max_iterations == 18000 and c.reset_iteration_counters_on_warm_start is True
    # train entry maps both into the config; passing both raises via apply_cli_overrides
    cfg = cfg_mod.load_config()
    out = train.apply_args_to_config(cfg, a)
    assert out["training"]["iterations"] == 123
    both = parser.parse_args(["--iterations", "10", "--max-iterations", "100"])
    with pytest.raises(ValueError, match="mutually exclusive"):
        train.apply_args_to_config(cfg, both)


def test_empirical_normalization_must_be_false():
    cfg = cfg_mod.load_config()
    assert cfg["training"]["empirical_normalization"] is False
    assert cfg_mod.runner_config(cfg)["empirical_normalization"] is False
    bad = cfg_mod.apply_cli_overrides(cfg)
    bad["training"]["empirical_normalization"] = True
    with pytest.raises(ValueError, match="empirical_normalization=True is not supported"):
        cfg_mod.validate_config(bad)
    bad = cfg_mod.apply_cli_overrides(cfg)
    bad["training"]["empirical_normalization"] = "no"
    with pytest.raises(ValueError, match="empirical_normalization must be a bool"):
        cfg_mod.validate_config(bad)
    # runner_config run explicitly refuses a manually constructed enabled config too
    raw = cfg_mod.load_config()
    raw["training"]["empirical_normalization"] = True
    with pytest.raises(ValueError, match="empirical_normalization"):
        cfg_mod.runner_config(raw)
