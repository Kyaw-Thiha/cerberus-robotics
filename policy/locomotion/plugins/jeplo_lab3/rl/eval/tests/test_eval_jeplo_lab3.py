"""CPU tests for the pure parts of eval_jeplo_lab3 (no torch / gymnasium / isaaclab)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

_TESTS = Path(__file__).resolve().parent
_EVAL_DIR = _TESTS.parent
_REPO = _EVAL_DIR.parents[5]
_EVAL_SCRIPT = _EVAL_DIR / "eval_jeplo_lab3.py"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


ev = _load("_jeplo_eval_for_test", _EVAL_SCRIPT)
CAP = _REPO / "configs" / "capabilities" / "jeplo_adapted.yaml"


def _baseline(**overrides):
    base = {
        "eval_protocol": ev.DEFAULT_EVAL_PROTOCOL,
        "velocity_tracking_error": 0.2,
        "push_recovery_curve": {"0N@levelflat": 0.9, "40N@levelflat": 0.8},
        "arm_stowed_v1": {"no_fall_rate": 0.94, "velocity_tracking_error": 0.2, "env_episodes": 4096},
    }
    base.update(overrides)
    return base


def _args(**overrides):
    base = {
        "checkpoint": "ckpt.pt",
        "task": None,
        "arm_stowed": False,
        "arm_interface": "ee_ik",
        "baseline_json": None,
        "eval_protocol": ev.DEFAULT_EVAL_PROTOCOL,
        "capability_config": str(CAP),
        "num_episodes": None,
        "seed": 42,
        "push_recovery_csv": None,
        "arm_stowed_json": None,
        "joint_target_json": None,
        "output": "out.json",
        "device": None,
    }
    base.update(overrides)
    return SimpleNamespace(**base)


def _write_baseline(tmp_path: Path, payload=None) -> Path:
    path = tmp_path / "baseline.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_baseline() if payload is None else payload), encoding="utf-8")
    return path


def _metrics(rate=0.96, err=0.24, episodes=4096, fell=0, unfinished=0):
    return {
        "no_fall_rate": rate,
        "velocity_tracking_error": err,
        "env_episodes": episodes,
        "fell_episodes": fell,
        "unfinished_episodes": unfinished,
    }


def test_task_ids_match_env_register_and_selection():
    register_src = (
        _REPO / "policy/locomotion/plugins/jeplo_lab3/env/register.py"
    ).read_text(encoding="utf-8")
    assert ev.PLAY_TASK_ID_V1 in register_src
    assert ev.PLAY_TASK_ID_ARM_AWARE_V2 in register_src

    assert ev.default_task_id(False, "ee_ik") == ev.PLAY_TASK_ID_ARM_AWARE_V2
    assert ev.default_task_id(True, "ee_ik") == ev.PLAY_TASK_ID_V1
    assert ev.default_task_id(False, "joint_targets") == (
        ev.PLAY_TASK_ID_ARM_AWARE_V2 + "-JointTargets"
    )
    assert ev.default_task_id(True, "joint_targets") == ev.PLAY_TASK_ID_V1 + "-JointTargets"
    assert ev.default_task_id(False, "ee_ik", explicit="Custom-Task") == "Custom-Task"
    with pytest.raises(ValueError, match="unknown arm_interface"):
        ev.default_task_id(False, "bogus")
    assert ev.layout_mode(True) == "v1" and ev.layout_mode(False) == "v2"


def test_episode_requirements_and_refusals():
    assert ev.min_env_episodes("ee_ik") == 4096
    assert ev.min_env_episodes("joint_targets") == 256
    assert ev.resolve_num_episodes(None, "ee_ik") == (4096, 4096)
    assert ev.resolve_num_episodes(None, "joint_targets") == (256, 256)
    assert ev.resolve_num_episodes(8192, "ee_ik") == (8192, 4096)
    with pytest.raises(ev.RefusalError, match="4096"):
        ev.resolve_num_episodes(4095, "ee_ik")
    with pytest.raises(ev.RefusalError, match="256"):
        ev.resolve_num_episodes(255, "joint_targets")
    with pytest.raises(ev.RefusalError):
        ev.resolve_num_episodes(256, "ee_ik")
    with pytest.raises(ValueError):
        ev.min_env_episodes("bogus")


def test_preflight_refuses_without_baseline_and_validates(tmp_path):
    with pytest.raises(ev.RefusalError, match="baseline-json is REQUIRED"):
        ev.evaluate_preflight(_args(baseline_json=None))

    missing = _args(baseline_json=str(tmp_path / "does_not_exist.json"))
    with pytest.raises(ev._GATE.BaselineRequiredError):
        ev.evaluate_preflight(missing)

    wrong = _write_baseline(tmp_path / "wrong", _baseline(eval_protocol="other_protocol"))
    with pytest.raises(ev._GATE.BaselineRequiredError, match="same eval"):
        ev.evaluate_preflight(_args(baseline_json=str(wrong)))

    incomplete = _write_baseline(tmp_path / "incomplete", {"eval_protocol": ev.DEFAULT_EVAL_PROTOCOL})
    with pytest.raises(ev._GATE.BaselineRequiredError):
        ev.evaluate_preflight(_args(baseline_json=str(incomplete)))

    good = _write_baseline(tmp_path / "good")
    # too few episodes refused before any simulator import
    with pytest.raises(ev.RefusalError, match="required 4096"):
        ev.evaluate_preflight(_args(baseline_json=str(good), num_episodes=4095))
    with pytest.raises(ev.RefusalError, match="required 256"):
        ev.evaluate_preflight(
            _args(baseline_json=str(good), arm_interface="joint_targets", num_episodes=255)
        )
    # missing checkpoint/output refused
    with pytest.raises(ev.RefusalError, match="checkpoint"):
        ev.evaluate_preflight(_args(baseline_json=str(good), checkpoint=None))
    with pytest.raises(ev.RefusalError, match="output"):
        ev.evaluate_preflight(_args(baseline_json=str(good), output=None))

    pre = ev.evaluate_preflight(_args(baseline_json=str(good), num_episodes=None))
    assert pre["num_episodes"] == 4096
    assert pre["min_env_episodes"] == 4096
    assert pre["task_id"] == ev.PLAY_TASK_ID_ARM_AWARE_V2
    assert pre["layout_mode"] == "v2"
    assert pre["arm_interface"] == "ee_ik"
    assert pre["capability"]["min_nonzero_speed"] == 0.5
    assert pre["baseline"]["eval_protocol"] == ev.DEFAULT_EVAL_PROTOCOL

    pre_jt = ev.evaluate_preflight(
        _args(baseline_json=str(good), arm_interface="joint_targets", num_episodes=256)
    )
    assert pre_jt["num_episodes"] == 256
    assert pre_jt["min_env_episodes"] == 256
    assert pre_jt["task_id"] == ev.PLAY_TASK_ID_ARM_AWARE_V2 + "-JointTargets"
    pre_v1 = ev.evaluate_preflight(
        _args(baseline_json=str(good), arm_stowed=True, num_episodes=4096)
    )
    assert pre_v1["task_id"] == ev.PLAY_TASK_ID_V1
    assert pre_v1["layout_mode"] == "v1"


def test_parser_refuses_omitting_baseline_json_via_preflight():
    parser = ev.build_parser(add_sim_args=False)
    parsed = parser.parse_args(["--checkpoint", "c.pt", "--output", "o.json"])
    assert parsed.baseline_json is None
    with pytest.raises(ev.RefusalError, match="baseline-json is REQUIRED"):
        ev.evaluate_preflight(parsed)
    # valid parse of the flags requested by the card
    parsed_ok = parser.parse_args(
        [
            "--checkpoint",
            "c.pt",
            "--arm-stowed",
            "--arm-interface",
            "joint_targets",
            "--baseline-json",
            "b.json",
            "--output",
            "o.json",
        ]
    )
    assert parsed_ok.arm_stowed is True
    assert parsed_ok.arm_interface == "joint_targets"
    assert parsed_ok.baseline_json == "b.json"


def test_episode_tracker_accounting_no_fall_and_tracking_error():
    tracker = ev.EpisodeTracker(4)
    # env 1 fell (done, not timeout); env 2 timed out (done + timeouts); env 0/3 still active
    tracker.update(
        dones=[False, True, True, False],
        time_outs=[False, False, True, False],
        error_xy=[0.1, 0.2, 0.3, 0.4],
    )
    assert tracker.finished.tolist() == [False, True, True, False]
    assert tracker.fell.tolist() == [False, True, False, False]
    assert not tracker.all_finished
    # env 0 times out; env 3 falls; errors for finished envs are ignored
    tracker.update(
        dones=[True, True, True, True],
        time_outs=[True, False, False, False],
        error_xy=[0.5, 99.0, 99.0, 0.2],
    )
    assert tracker.all_finished
    out = tracker.finalize()
    assert out["env_episodes"] == 4
    assert out["fell_episodes"] == 2
    assert out["unfinished_episodes"] == 0
    assert out["no_fall_rate"] == pytest.approx(0.5)
    # per-env mean errors: env0 (0.1+0.5)/2=0.3, env1 0.2, env2 0.3, env3 (0.4+0.2)/2=0.3 -> 0.275
    assert out["velocity_tracking_error"] == pytest.approx(0.275)
    with pytest.raises(FloatingPointError):
        ev.EpisodeTracker(2).update([False, False], None, [0.1, float("nan")])
    with pytest.raises(ValueError):
        ev.EpisodeTracker(0)


def test_episode_tracker_accepts_torch_like_tensors():
    class _T:
        def __init__(self, values):
            self._v = np.asarray(values, dtype=float)

        def detach(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return self._v

    tracker = ev.EpisodeTracker(2)
    tracker.update(_T([True, False]), _T([False, False]), _T([0.2, 0.4]))
    assert tracker.fell.tolist() == [True, False]
    assert tracker.finalize()["velocity_tracking_error"] == pytest.approx(0.3)


def test_push_recovery_hook_reuses_existing_script(tmp_path):
    hook = ev.push_recovery_hook("model.pt", task_id="Task-X", output_path=tmp_path / "eval.json")
    cmd = hook["command"]
    assert cmd[:3] == ["python", "policy/locomotion/eval/push_recovery_eval.py", "--task"]
    assert "Task-X" in cmd and "--checkpoint" in cmd and "model.pt" in cmd
    assert "--magnitudes" in cmd and "0,40,80,120,160,200" in cmd
    assert str(tmp_path / "eval_push_recovery.csv") in cmd
    assert "--terrain_levels" in cmd and "0,4,8" in cmd  # 6 magnitudes x 3 levels baseline schema
    assert hook["csv_path"] == str(tmp_path / "eval_push_recovery.csv")
    assert hook["csv_provided"] is False
    assert hook["reuses"] == "policy/locomotion/eval/push_recovery_eval.py"


def test_assemble_eval_output_feeds_verdict_and_passes_full_gate(tmp_path):
    baseline = _baseline()
    arm_stowed = {"no_fall_rate": 0.94, "velocity_tracking_error": 0.2, "env_episodes": 4096}
    joint = {
        "env_episodes": 256,
        "arm_joint_targets_commanded_directly": True,
        "no_fall_rate": 0.95,
        "velocity_tracking_error": 0.25,
    }
    curve = {"0N@levelflat": 0.91, "40N@levelflat": 0.82}
    out = ev.assemble_eval_output(
        eval_protocol=ev.DEFAULT_EVAL_PROTOCOL,
        policy_mode="v2",
        arm_interface="ee_ik",
        checkpoint="v2.pt",
        task_id=ev.PLAY_TASK_ID_ARM_AWARE_V2,
        seed=42,
        capability_config=str(CAP),
        metrics=_metrics(rate=0.96, err=0.24, episodes=4096),
        baseline=baseline,
        steps_run=500,
        arm_stowed_run=False,
        arm_interface_joint_targets=False,
        arm_stowed_metrics=arm_stowed,
        joint_target_metrics=joint,
        push_recovery_curve=curve,
        output_path=tmp_path / "v2.json",
    )
    assert out["schema"] == ev.OUTPUT_SCHEMA
    assert out["label"] == "MEASURED"
    assert out["no_fall"] == {
        "rate": 0.96,
        "env_episodes": 4096,
        "random_arm_motion": True,
        "commands_in_capability_range": True,
    }
    assert out["velocity_tracking_error"] == pytest.approx(0.24)
    assert out["push_recovery_curve"] == curve
    assert out["push_recovery_hook"]["csv_provided"] is True
    assert out["measured"]["eval_protocol"] == ev.DEFAULT_EVAL_PROTOCOL
    verdict = out["verdict"]
    assert verdict["pass"] is True
    assert verdict["adversarial_gate"] == "NOT RUN"
    assert verdict["criteria"]["a_no_fall"]["pass"] is True
    assert verdict["criteria"]["b_velocity_tracking"]["pass"] is True  # 0.24 <= 1.25 * 0.2
    assert verdict["criteria"]["c_push_recovery_curve"]["pass"] is True
    assert verdict["criteria"]["d_arm_stowed_v1_under_random_arm_motion"]["pass"] is True
    assert verdict["criteria"]["e_joint_target_interface"]["pass"] is True
    # JSON serialisable and written
    written = ev.write_output_json(out, tmp_path / "written.json")
    loaded = json.loads(written.read_text(encoding="utf-8"))
    assert loaded["verdict"]["pass"] is True


def test_assemble_eval_output_failing_gate_and_missing_pieces(tmp_path):
    out = ev.assemble_eval_output(
        eval_protocol=ev.DEFAULT_EVAL_PROTOCOL,
        policy_mode="v2",
        arm_interface="ee_ik",
        checkpoint="v2.pt",
        task_id=ev.PLAY_TASK_ID_ARM_AWARE_V2,
        seed=1,
        capability_config=str(CAP),
        metrics=_metrics(rate=0.90, err=0.30, episodes=4096),
        baseline=_baseline(),
        steps_run=10,
        arm_stowed_run=False,
        arm_interface_joint_targets=False,
        arm_stowed_metrics=None,
        joint_target_metrics=None,
        push_recovery_curve=None,
        output_path=tmp_path / "bad.json",
    )
    verdict = out["verdict"]
    assert verdict["pass"] is False
    assert verdict["criteria"]["a_no_fall"]["pass"] is False  # 0.90 < 0.95
    assert verdict["criteria"]["b_velocity_tracking"]["pass"] is False  # 0.30 > 0.25
    assert verdict["criteria"]["c_push_recovery_curve"]["pass"] is False
    assert verdict["criteria"]["d_arm_stowed_v1_under_random_arm_motion"]["pass"] is False
    assert verdict["criteria"]["e_joint_target_interface"]["pass"] is False
    assert out["push_recovery_hook"]["csv_provided"] is False

    # fewer than 4096 episodes fails criterion (a) even with a good rate
    out_small = ev.assemble_eval_output(
        eval_protocol=ev.DEFAULT_EVAL_PROTOCOL,
        policy_mode="v2",
        arm_interface="ee_ik",
        checkpoint="v2.pt",
        task_id=ev.PLAY_TASK_ID_ARM_AWARE_V2,
        seed=1,
        capability_config=str(CAP),
        metrics=_metrics(rate=0.99, err=0.1, episodes=1000),
        baseline=_baseline(),
        steps_run=10,
        arm_stowed_run=False,
        arm_interface_joint_targets=False,
        arm_stowed_metrics={"no_fall_rate": 0.9, "velocity_tracking_error": 0.2, "env_episodes": 1000},
        joint_target_metrics={"env_episodes": 256, "arm_joint_targets_commanded_directly": True},
        push_recovery_curve={"0N@levelflat": 0.9},
        output_path=tmp_path / "small.json",
    )
    assert out_small["verdict"]["criteria"]["a_no_fall"]["pass"] is False

    # wrong protocol baseline raises (anti-gate-moving rule)
    with pytest.raises(ev._GATE.BaselineRequiredError, match="same eval"):
        ev.assemble_eval_output(
            eval_protocol=ev.DEFAULT_EVAL_PROTOCOL,
            policy_mode="v2",
            arm_interface="ee_ik",
            checkpoint="v2.pt",
            task_id=ev.PLAY_TASK_ID_ARM_AWARE_V2,
            seed=1,
            capability_config=str(CAP),
            metrics=_metrics(),
            baseline=_baseline(eval_protocol="other"),
            steps_run=10,
            arm_stowed_run=False,
            arm_interface_joint_targets=False,
            arm_stowed_metrics={"no_fall_rate": 0.9, "velocity_tracking_error": 0.2, "env_episodes": 4096},
            joint_target_metrics={"env_episodes": 256, "arm_joint_targets_commanded_directly": True},
            push_recovery_curve={"0N@levelflat": 0.9},
            output_path=tmp_path / "proto.json",
        )


def test_arm_stowed_and_joint_target_runs_report_own_metrics(tmp_path):
    # own joint-target run: self-reports under joint_target_interface with direct flag
    out_jt = ev.assemble_eval_output(
        eval_protocol=ev.DEFAULT_EVAL_PROTOCOL,
        policy_mode="v2",
        arm_interface="joint_targets",
        checkpoint="v2.pt",
        task_id=ev.PLAY_TASK_ID_ARM_AWARE_V2 + "-JointTargets",
        seed=1,
        capability_config=str(CAP),
        metrics=_metrics(rate=0.95, err=0.25, episodes=256),
        baseline=_baseline(),
        steps_run=100,
        arm_stowed_run=False,
        arm_interface_joint_targets=True,
        arm_stowed_metrics=None,
        joint_target_metrics=None,
        push_recovery_curve={"0N@levelflat": 0.9},
        output_path=tmp_path / "jt.json",
    )
    jt = out_jt["joint_target_interface"]
    assert jt["env_episodes"] == 256
    assert jt["arm_joint_targets_commanded_directly"] is True
    assert jt["no_fall_rate"] == pytest.approx(0.95)
    assert out_jt["verdict"]["criteria"]["e_joint_target_interface"]["pass"] is True

    # own arm-stowed navigation case: no random arm motion, self-reports under arm_stowed_v1
    out_v1 = ev.assemble_eval_output(
        eval_protocol=ev.DEFAULT_EVAL_PROTOCOL,
        policy_mode="v1",
        arm_interface="ee_ik",
        checkpoint="v1.pt",
        task_id=ev.PLAY_TASK_ID_V1,
        seed=1,
        capability_config=str(CAP),
        metrics=_metrics(rate=0.97, err=0.21, episodes=4096),
        baseline=_baseline(),
        steps_run=300,
        arm_stowed_run=True,
        arm_interface_joint_targets=False,
        arm_stowed_metrics={
            "no_fall_rate": 0.97,
            "velocity_tracking_error": 0.21,
            "env_episodes": 4096,
        },
        joint_target_metrics={"env_episodes": 256, "arm_joint_targets_commanded_directly": True},
        push_recovery_curve={"0N@levelflat": 0.9},
        output_path=tmp_path / "v1.json",
    )
    assert out_v1["no_fall"]["random_arm_motion"] is False
    assert out_v1["measured"]["arm_stowed_v1"]["no_fall_rate"] == pytest.approx(0.97)
    # criterion (a) requires random arm motion, so an arm-stowed-only run cannot pass the gate
    assert out_v1["verdict"]["criteria"]["a_no_fall"]["pass"] is False
    assert out_v1["verdict"]["criteria"]["d_arm_stowed_v1_under_random_arm_motion"]["pass"] is True


def test_resolve_cross_run_json_inputs(tmp_path):
    arm_path = tmp_path / "v1_eval.json"
    arm_path.write_text(
        json.dumps({"no_fall": {"rate": 0.93, "env_episodes": 4096}, "velocity_tracking_error": 0.19}),
        encoding="utf-8",
    )
    resolved = ev.resolve_arm_stowed_v1(
        arm_stowed_run=False, own_metrics=None, arm_stowed_json=arm_path
    )
    assert resolved == {"no_fall_rate": 0.93, "velocity_tracking_error": 0.19, "env_episodes": 4096}

    nested = tmp_path / "nested.json"
    nested.write_text(
        json.dumps({"arm_stowed_v1": {"no_fall_rate": 0.9, "velocity_tracking_error": 0.2, "env_episodes": 4}}),
        encoding="utf-8",
    )
    assert ev.resolve_arm_stowed_v1(arm_stowed_run=False, own_metrics=None, arm_stowed_json=nested)[
        "no_fall_rate"
    ] == 0.9
    assert ev.resolve_arm_stowed_v1(arm_stowed_run=True, own_metrics=_metrics(), arm_stowed_json=None)[
        "env_episodes"
    ] == 4096
    assert ev.resolve_arm_stowed_v1(arm_stowed_run=False, own_metrics=None, arm_stowed_json=None) is None

    jt_path = tmp_path / "jt.json"
    jt_path.write_text(
        json.dumps(
            {
                "joint_target_interface": {
                    "env_episodes": 256,
                    "arm_joint_targets_commanded_directly": True,
                    "no_fall_rate": 0.96,
                    "velocity_tracking_error": 0.24,
                }
            }
        ),
        encoding="utf-8",
    )
    jt = ev.resolve_joint_target_interface(
        arm_interface="ee_ik", own_metrics=None, joint_target_json=jt_path
    )
    assert jt["env_episodes"] == 256 and jt["arm_joint_targets_commanded_directly"] is True
    own = ev.resolve_joint_target_interface(
        arm_interface="joint_targets", own_metrics=_metrics(episodes=256), joint_target_json=None
    )
    assert own["env_episodes"] == 256 and own["arm_joint_targets_commanded_directly"] is True
    assert (
        ev.resolve_joint_target_interface(
            arm_interface="ee_ik", own_metrics=None, joint_target_json=None
        )
        is None
    )


def test_default_capability_file_matches_jepo_command_rules():
    capability = yaml.safe_load(CAP.read_text(encoding="utf-8"))
    assert capability["min_nonzero_speed"] == pytest.approx(0.5)
    assert capability["max_speed"]["vx"] >= 0.5
    cmds = ev._CORE.sample_capability_commands(4096, capability, seed=0)
    assert cmds.shape == (4096, 3)
    nonzero_vx = np.abs(cmds[:, 0])[cmds[:, 0] != 0.0]
    assert np.all(nonzero_vx >= 0.5 - 1e-12)
    assert np.any(np.all(cmds == 0.0, axis=1))  # hard-zero stop commands exist


def test_box_patch_parser_conflict_resolve_and_cameras_default(monkeypatch):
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
    monkeypatch.setitem(sys.modules, "isaaclab", isaaclab_mod)
    monkeypatch.setitem(sys.modules, "isaaclab.app", app_mod)

    parser = ev.build_parser(add_sim_args=True)
    parsed = parser.parse_args(["--checkpoint", "c.pt", "--output", "o.json", "--device", "cpu"])
    assert parsed.device == "cpu"
    assert parsed.enable_cameras is False


def test_box_patch_obs_and_depth_handles_self_none():
    policy_obs = object()
    depth = object()
    # unbound call with self=None: patched code returns without touching .to / self.device
    out_obs, out_depth = ev._JepoInferencePolicy._obs_and_depth(
        None, {"policy": policy_obs, "depth": depth}, None
    )
    assert out_obs is policy_obs and out_depth is depth


def test_box_patch_patch_obs_commands_uses_base_proprio_slice():
    torch = pytest.importorskip("torch")
    layout = SimpleNamespace(frame_dim=45, history_length=3)
    obs = torch.zeros(2, 3 * 45)
    commands = torch.tensor([[1.0, -0.5, 0.4], [0.0, 0.2, -0.8]])
    patched = ev._patch_obs_commands(obs, commands, layout, "cpu")
    expected = torch.stack(
        [commands[:, 0] * 2.0, commands[:, 1] * 2.0, commands[:, 2] * 0.25], dim=-1
    )
    for frame in range(3):
        start = frame * 45 + 6
        assert torch.allclose(patched[:, start : start + 3], expected)


def test_arm_stowed_v2_task_layout_and_preflight(tmp_path):
    assert ev.default_task_id(False, "ee_ik", arm_stowed_v2=True) == ev.PLAY_TASK_ID_ARM_AWARE_V2
    assert ev.layout_mode(False, arm_stowed_v2=True) == "v2"
    assert ev.layout_mode(True) == "v1"
    with pytest.raises(ValueError, match="mutually exclusive"):
        ev.default_task_id(True, "ee_ik", arm_stowed_v2=True)

    good = _write_baseline(tmp_path / "good")
    pre = ev.evaluate_preflight(_args(baseline_json=str(good), arm_stowed_v2=True))
    assert pre["task_id"] == ev.PLAY_TASK_ID_ARM_AWARE_V2
    assert pre["layout_mode"] == "v2"
    assert pre["arm_stowed_v2"] is True
    with pytest.raises(ev.RefusalError, match="mutually exclusive"):
        ev.evaluate_preflight(_args(baseline_json=str(good), arm_stowed=True, arm_stowed_v2=True))

    parser = ev.build_parser(add_sim_args=False)
    parsed = parser.parse_args(
        ["--checkpoint", "c.pt", "--arm-stowed-v2", "--baseline-json", "b.json", "--output", "o.json"]
    )
    assert parsed.arm_stowed_v2 is True and parsed.arm_stowed is False


def test_arm_stowed_v2_run_reports_own_block_not_arm_stowed_v1(tmp_path):
    out = ev.assemble_eval_output(
        eval_protocol=ev.DEFAULT_EVAL_PROTOCOL,
        policy_mode="v2",
        arm_interface="ee_ik",
        checkpoint="v2.pt",
        task_id=ev.PLAY_TASK_ID_ARM_AWARE_V2,
        seed=42,
        capability_config=str(CAP),
        metrics=_metrics(rate=0.98, err=0.33, episodes=4096),
        baseline=_baseline(),
        steps_run=100,
        arm_stowed_run=True,
        arm_interface_joint_targets=False,
        arm_stowed_metrics=None,
        joint_target_metrics={"env_episodes": 256, "arm_joint_targets_commanded_directly": True},
        push_recovery_curve={"0N@levelflat": 0.9},
        output_path=tmp_path / "v2_stowed.json",
        arm_stowed_v2=True,
    )
    assert out["arm_stowed_navigation_case"] is True
    assert out["arm_stowed_v2_navigation_case"] is True
    assert out["no_fall"]["random_arm_motion"] is False
    assert out["arm_stowed_v2"]["velocity_tracking_error"] == pytest.approx(0.33)
    assert out["measured"]["arm_stowed_v1"] == {}  # v2 run never self-reports as v1
    assert out["verdict"]["criteria"]["d_arm_stowed_v1_under_random_arm_motion"]["pass"] is False


def test_same_eval_v1_json_in_preflight_and_verdict(tmp_path):
    good = _write_baseline(tmp_path / "good", _baseline(velocity_tracking_error=0.122))
    v1_path = tmp_path / "eval_v1_arm_stowed.json"
    v1_path.write_text(
        json.dumps(
            {
                "eval_protocol": ev.DEFAULT_EVAL_PROTOCOL,
                "label": "MEASURED",
                "velocity_tracking_error": 0.3185579449442576,
                "measured": {"arm_stowed_v1": {"velocity_tracking_error": 0.3185579449442576}},
            }
        ),
        encoding="utf-8",
    )
    pre = ev.evaluate_preflight(
        _args(baseline_json=str(good), same_eval_v1_json=str(v1_path), num_episodes=4096)
    )
    assert pre["same_eval_v1_baseline"]["velocity_tracking_error"] == pytest.approx(0.3185579449442576)

    wrong_path = tmp_path / "wrong_v1.json"
    wrong_path.write_text(
        json.dumps({"eval_protocol": "other_protocol", "velocity_tracking_error": 0.3}), encoding="utf-8"
    )
    with pytest.raises(ev._GATE.BaselineRequiredError, match="same eval"):
        ev.evaluate_preflight(_args(baseline_json=str(good), same_eval_v1_json=str(wrong_path)))

    out = ev.assemble_eval_output(
        eval_protocol=ev.DEFAULT_EVAL_PROTOCOL,
        policy_mode="v2",
        arm_interface="ee_ik",
        checkpoint="v2.pt",
        task_id=ev.PLAY_TASK_ID_ARM_AWARE_V2,
        seed=42,
        capability_config=str(CAP),
        metrics=_metrics(rate=0.97900390625, err=0.32489992678949087, episodes=4096),
        baseline=_baseline(velocity_tracking_error=0.122),
        steps_run=1249,
        arm_stowed_run=False,
        arm_interface_joint_targets=False,
        arm_stowed_metrics={"no_fall_rate": 0.99, "velocity_tracking_error": 0.31, "env_episodes": 4096},
        joint_target_metrics={"env_episodes": 256, "arm_joint_targets_commanded_directly": True},
        push_recovery_curve={"0N@levelflat": 0.9},
        output_path=tmp_path / "v2.json",
        same_eval_v1_baseline=pre["same_eval_v1_baseline"],
    )
    b = out["verdict"]["criteria"]["b_velocity_tracking"]
    assert b["pass"] is True  # 0.3249 <= 1.25 * 0.3186 (same-eval v1)
    assert b["comparisons"]["same_eval_v1"]["pass"] is True
    assert b["comparisons"]["phase0_recorded"]["pass"] is False  # 2.66x recorded Phase 0
    assert b["comparisons"]["phase0_recorded"]["baseline_error"] == pytest.approx(0.122)
    assert b["baseline_provenance"] == "same-eval v1 (measured after v2, post-hoc)"


def test_box_patch_layout_name_label_handles_layout_without_name():
    assert ev.layout_name(SimpleNamespace(arm_aware=True)) == "v2"
    assert ev.layout_name(SimpleNamespace(arm_aware=False)) == "v1"
