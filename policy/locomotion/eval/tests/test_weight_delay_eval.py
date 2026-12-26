"""CPU tests for the weight/delay eval: metrics on synthetic traces and dry runs for both bodies."""

from __future__ import annotations

import importlib.util
import json
import copy
import math
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

_EVAL = Path(__file__).resolve().parents[1]
_REPO = _EVAL.parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


wd = _load("_weight_delay_test_for_tests", _EVAL / "weight_delay_test.py")


def _install_backend_stubs():
    """rsl_rl and lejepa are absent in the CPU torch venv (they live on the GPU box)."""
    torch = pytest.importorskip("torch")
    from torch import nn

    if "rsl_rl" not in sys.modules and importlib.util.find_spec("rsl_rl") is None:
        rsl = types.ModuleType("rsl_rl")
        utils = types.ModuleType("rsl_rl.utils")
        utils.resolve_nn_activation = lambda name: {"elu": nn.ELU, "relu": nn.ReLU, "silu": nn.SiLU}.get(
            str(name).lower(), nn.ELU
        )()
        rsl.utils = utils
        sys.modules.update({"rsl_rl": rsl, "rsl_rl.utils": utils})
    if "lejepa" not in sys.modules and importlib.util.find_spec("lejepa") is None:
        lej = types.ModuleType("lejepa")
        univ = types.ModuleType("lejepa.univariate")
        mult = types.ModuleType("lejepa.multivariate")

        class EppsPulley(nn.Module):
            def __init__(self, *args, **kwargs):
                super().__init__()
                self.register_buffer("t", torch.zeros(17))
                self.register_buffer("phi", torch.zeros(17))
                self.register_buffer("weights", torch.zeros(17))

        class SlicingUnivariateTest(nn.Module):
            def __init__(self, univariate_test=None, num_slices=512, **kwargs):
                super().__init__()
                self.univariate_test = univariate_test
                self.num_slices = num_slices
                self.register_buffer("global_step", torch.tensor(0.0))

            def forward(self, x):
                return torch.zeros((), device=x.device)

        univ.EppsPulley = EppsPulley
        mult.SlicingUnivariateTest = SlicingUnivariateTest
        lej.univariate = univ
        lej.multivariate = mult
        sys.modules.update({"lejepa": lej, "lejepa.univariate": univ, "lejepa.multivariate": mult})


JOINT_BODY = "go2_arx5_joint_body_v4"
SEPARATE_BODY = "go2_arx5_separate_body_practice"


def _step_traces(dt: float, steps: int, jump_step: int, n: int, delay_s: float, tau_s: float):
    p0 = np.array([0.5, 0.0, 0.0])
    p1 = np.array([0.52, 0.0, 0.0])
    asked = np.tile(p0, (steps, n, 1))
    asked[jump_step:] = p1
    actual = np.empty((steps, n, 3))
    for t in range(steps):
        elapsed = (t - jump_step + 1) * dt
        if elapsed <= delay_s:
            frac = 0.0
        else:
            frac = 1.0 - math.exp(-(elapsed - delay_s) / tau_s)
        actual[t] = p0 + frac * (p1 - p0)
    # A tiny fixed sag so the metric cannot rely on exact zeros.
    actual += np.array([0.0, 0.0, -0.001])[None, None, :]
    return asked, actual


def test_step_response_metric_recovers_known_delay_and_rate():
    dt = 0.02
    delay_s, tau_s = 0.04, 0.10
    asked, actual = _step_traces(dt, steps=200, jump_step=50, n=4, delay_s=delay_s, tau_s=tau_s)
    out = wd.step_response_metrics(actual, asked, 50, dt, thresholds=(0.63, 0.90))
    assert out["time_to_fraction_s"]["63pct"]["median"] == pytest.approx(delay_s + tau_s, abs=0.01)
    assert out["time_to_fraction_s"]["90pct"]["median"] == pytest.approx(delay_s + tau_s * math.log(10), abs=0.012)
    assert out["reached_fraction"]["63pct"]["rate"] == 1.0
    assert out["overshoot_frac"]["median"] == pytest.approx(0.0, abs=1e-6)
    assert out["final_error_m"]["median"] == pytest.approx(math.hypot(0.0, 0.001), abs=1e-4)
    assert out["n_valid"] == 4


def test_step_response_metric_overshoot_final_error_and_fall_mask():
    dt = 0.02
    steps, jump_step, n = 120, 20, 3
    p0 = np.array([0.5, 0.0, 0.0])
    p1 = np.array([0.60, 0.0, 0.0])
    asked = np.tile(p0, (steps, n, 1))
    asked[jump_step:] = p1
    actual = np.tile(p0, (steps, n, 1))
    for t in range(jump_step, steps):
        elapsed = (t - jump_step + 1) * dt
        if elapsed < 0.1:
            frac = min(1.25, elapsed / 0.08)
        else:
            frac = 1.25 - 0.25 * min(1.0, (elapsed - 0.1) / 0.2)
        actual[t] = p0 + frac * (p1 - p0)
    actual[-1] += np.array([0.01, 0.0, 0.0])  # final error of 1 cm
    out = wd.step_response_metrics(actual, asked, jump_step, dt, fall_step=np.array([-1, 30, -1]))
    assert out["n_valid"] == 2
    assert out["overshoot_frac"]["median"] == pytest.approx(0.25, abs=0.01)
    assert out["overshoot_m"]["median"] == pytest.approx(0.025, abs=0.001)
    assert out["final_error_m"]["median"] == pytest.approx(0.01, abs=1e-4)


def test_demo_alignment_recovers_known_delay():
    dt = 0.02
    steps, n = 240, 3
    t = np.arange(steps) * dt
    asked = np.zeros((steps, n, 3))
    asked[:, :, 0] = 0.5 + 0.08 * np.sin(2.0 * np.pi * 1.5 * t)[:, None]
    asked[:, :, 1] = 0.02 * np.cos(2.0 * np.pi * 0.8 * t)[:, None]
    asked[:, :, 2] = -0.05 + 0.03 * np.sin(2.0 * np.pi * 1.0 * t)[:, None]
    delay_steps = 5  # 0.10 s
    actual = np.empty_like(asked)
    actual[:delay_steps] = asked[0]
    actual[delay_steps:] = asked[:-delay_steps]
    out = wd.demo_path_alignment_metrics(asked, actual, dt, max_shift_s=0.4)
    assert out["best_shift_s"]["median"] == pytest.approx(delay_steps * dt, abs=dt / 2)
    assert out["residual_error_m"]["median"] == pytest.approx(0.0, abs=1e-9)
    assert out["unshifted_error_m"]["median"] > 0.01
    # Fallen episodes are excluded.
    fallen = wd.demo_path_alignment_metrics(asked, actual, dt, max_shift_s=0.4, fall_step=np.array([0, -1, -1]))
    assert fallen["n_valid"] == 2
    assert fallen["best_shift_s"]["median"] == pytest.approx(delay_steps * dt, abs=dt / 2)


def test_weight_metrics_drop_recovery_and_release_jump():
    dt = 0.02
    steps, n = 500, 2
    t = np.arange(steps) * dt
    actual = np.zeros((steps, n, 3))
    actual[:, :, 0] = 0.5
    actual[:, :, 2] = 0.0
    load_step, release_step = 100, 300
    # Env 0: persistent 2 cm drop, then 3 cm upward jump at release.
    actual[load_step + 1:release_step + 1, 0, 2] = -0.02
    actual[release_step + 1:, 0, 2] = +0.01
    # Env 1: 3 cm drop that recovers (tau 0.2 s) to within tolerance, then 1 cm jump up.
    for step in range(load_step + 1, release_step + 1):
        elapsed = (step - load_step) * dt
        actual[step, 1, 2] = -0.03 * math.exp(-elapsed / 0.2)
    actual[release_step + 1:, 1, 2] = 0.01
    target = np.array([[0.5, 0.0, 0.0], [0.5, 0.0, 0.0]])
    out = wd.weight_response_metrics(
        actual,
        target,
        dt,
        load_step=load_step,
        release_step=release_step,
        drop_check_s=2.0,
        pre_window_s=0.2,
        recovery_tol_m=0.01,
        recovery_hold_s=0.5,
    )
    # Env 0 is still 2 cm down after 2 s; env 1 is back within 1 cm (fraction base = 0.02, 0.0).
    assert out["drop_after_2s_m"]["median"] == pytest.approx(0.01, abs=1e-3)
    assert out["drop_after_2s_m"]["p90"] == pytest.approx(0.018, abs=1e-3)
    assert out["recovered"]["count"] == 1 and out["recovered"]["n"] == 2
    # Env 1 recovers when exp(-t/0.2) = 1/3 -> 0.22 s, held half a second -> about 0.72 s.
    assert out["recovery_time_s"]["median"] == pytest.approx(0.72, abs=0.05)
    assert out["release_jump_up_m"]["median"] == pytest.approx((0.03 + 0.01055) / 2, abs=2e-3)
    assert out["release_displacement_max_m"]["median"] == pytest.approx((0.03 + 0.01055) / 2, abs=2e-3)


@pytest.mark.parametrize("body", [JOINT_BODY, SEPARATE_BODY])
@pytest.mark.parametrize("checks", ["weight", "delay"])
def test_dry_run_plans_both_tests_for_joint_and_separate_bodies(body, checks, capsys):
    rc = wd.main(["--dry-run", "--body", body, "--checks", checks, "--seed", "7"])
    assert rc == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["status"] == "DRY_RUN" and plan["label"] == "NOT RUN"
    assert plan["simulator_status"] == "UNTESTED IN SIMULATOR"
    assert body in plan["bodies"]
    assert plan["bodies"][body]["task_config"]
    if checks == "weight":
        cells = plan["weight_cells"]
        assert len(cells) == 3 * 4 * 2  # families x weights x estimator off/on
        assert {c["estimator"] for c in cells} == {"off", "on"}
        assert {c["family"] for c in cells} == {"normal", "low", "floor"}
        assert {c["weight_kg"] for c in cells} == {0.0, 0.1, 0.3, 0.6}
        assert all(c["n"] == 128 for c in cells)
        assert not plan["delay_jump_cells"] and not plan["delay_demo_cells"]
    else:
        jumps = plan["delay_jump_cells"]
        assert [c["jump_m"] for c in jumps] == [0.01, 0.02, 0.05, 0.10]
        assert all(c["n"] == 128 for c in jumps)
        demos = plan["delay_demo_cells"]
        assert [c["label"] for c in demos] == ["1x", "2.5x"]
        assert all(c["n"] == 128 for c in demos)
        assert not plan["weight_cells"]


def test_dry_run_all_checks_includes_guarded_old_official(capsys):
    rc = wd.main(["--dry-run", "--body", JOINT_BODY, "--checks", "all"])
    assert rc == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["old_official"]["guard"] is True
    assert plan["old_official"]["scenario"][0]["name"] == "old_official"
    assert plan["old_official"]["scenario"][0]["target_sampler"] == "legacy"
    assert "weight" in plan["checks"] and "delay" in plan["checks"] and "old_official" in plan["checks"]


def test_metric_input_validation():
    with pytest.raises(ValueError, match="jump_step"):
        wd.step_response_metrics(np.zeros((10, 2, 3)), np.zeros((10, 2, 3)), 0, 0.02)
    with pytest.raises(ValueError, match="traces"):
        wd.step_response_metrics(np.zeros((10, 2, 3)), np.zeros((10, 2, 2)), 5, 0.02)
    with pytest.raises(ValueError, match="max_shift_s"):
        wd.demo_path_alignment_metrics(np.zeros((10, 2, 3)), np.zeros((10, 2, 3)), 0.02, max_shift_s=10.0)
    with pytest.raises(ValueError, match="checks"):
        wd.parse_checks("nope")


class _FakeBody:
    def __init__(self, n: int):
        self.n = n

    def reset(self, env_ids=None):
        return None

    def act(self, obs, command):
        import torch

        return torch.zeros(self.n, 18)


class _FakeEnv:
    """Minimal torch-CPU stand-in for the play env, enough for run_eval_loop and the guard/estimator hooks."""

    def __init__(self, n: int):
        import torch

        self.num_envs = n
        self.device = "cpu"
        self._torch = torch
        _, layout = wd.common.whole_body_layout()
        self.obs_dim = int(layout.total_obs_dim)
        self._weight_estimator = None
        self.weight_estimates: list = []
        self._root_pos_w = torch.zeros(n, 3)
        self._root_pos_w[:, 2] = 0.38
        self._root_quat_w = torch.tensor([0.0, 0.0, 0.0, 1.0]).expand(n, 4).clone()
        names = [f"leg{i}" for i in range(12)] + [f"joint{i}" for i in range(1, 9)]
        self._robot = SimpleNamespace(
            joint_names=tuple(names),
            device="cpu",
            data=SimpleNamespace(
                joint_pos=torch.zeros(n, 20),
                joint_vel=torch.zeros(n, 20),
                applied_torque=torch.zeros(n, 20),
                root_quat_w=self._root_quat_w.clone(),
            ),
        )
        self._robot.set_joint_position_target_index = self._set_finger_targets
        self._finger_target = torch.zeros(n, 2)
        p0, q0 = wd.common.stowed_hand_pose(np.zeros(6))
        self.hand_pos = torch.as_tensor(p0, dtype=torch.float32).expand(n, 3).clone()
        self.hand_quat = torch.as_tensor(q0, dtype=torch.float32).expand(n, 4).clone()
        self.target_pos = self.hand_pos.clone()
        self.target_quat = self.hand_quat.clone()
        self.payload = torch.zeros(n)
        self._stiff = torch.zeros(n, 12)
        self._damp = torch.zeros(n, 12)
        self.payload_events = []

    def _set_finger_targets(self, *, target, joint_ids=None):
        self._finger_target = target.to(dtype=self._torch.float32)
        self._robot.data.joint_pos[:, 18:20] = self._finger_target

    def set_leg_gains(self, stiffness, damping, relative_range, env_ids=None):
        self._stiff[:] = float(stiffness)
        self._damp[:] = float(damping)

    def leg_gains(self):
        return self._stiff.clone(), self._damp.clone()

    def seed(self, seed):
        return None

    def set_payload_mass(self, mass_kg, env_ids=None):
        value = self._torch.as_tensor(mass_kg, dtype=self._torch.float32).reshape(-1)
        if value.numel() == 1:
            self.payload[:] = float(value[0])
            self.payload_events.append(float(value[0]))
        else:
            self.payload[: value.numel()] = value
            self.payload_events.extend(float(v) for v in value)

    def set_command(self, hand_pos, hand_quat, base_lin_vel, base_yaw_rate, env_ids=None):
        self.target_pos = self._torch.as_tensor(hand_pos, dtype=self._torch.float32).clone()
        self.target_quat = self._torch.as_tensor(hand_quat, dtype=self._torch.float32).clone()

    def set_arm_joint_targets(self, q, env_ids=None):
        return None

    def clear_arm_joint_targets(self, env_ids=None):
        return None

    def set_body_command(self, cmd, env_ids=None):
        self.body_command = cmd

    def release_command(self):
        return None

    def hand_state(self):
        return self.hand_pos, self.hand_quat

    def reset(self):
        p0, q0 = wd.common.stowed_hand_pose(np.zeros(6))
        self.hand_pos[:] = self._torch.as_tensor(p0, dtype=self._torch.float32)
        self.hand_quat[:] = self._torch.as_tensor(q0, dtype=self._torch.float32)
        self._robot.data.joint_pos[:, 18:20] = self._finger_target
        return self._torch.zeros(self.num_envs, self.obs_dim)

    def _run_estimator(self) -> None:
        if self._weight_estimator is not None:
            self.weight_estimates.append(self._weight_estimator.update(self._robot, list(range(12, 18)), 0.02))

    def step(self, actions):
        # Half-step first-order hand lag toward the target, like a slow arm.
        self.hand_pos = self.hand_pos + 0.5 * (self.target_pos - self.hand_pos)
        self.hand_quat = self.hand_quat + 0.5 * (self.target_quat - self.hand_quat)
        self.hand_quat = self.hand_quat / self._torch.linalg.norm(self.hand_quat, dim=-1, keepdim=True).clamp_min(1e-9)
        self._robot.data.joint_pos[:, 18:20] = self._finger_target
        self._run_estimator()
        n = self.num_envs
        return self._torch.zeros(n, self.obs_dim), self._torch.zeros(n), self._torch.zeros(n, dtype=self._torch.bool), {}

    def fall_mask(self):
        return self._torch.zeros(self.num_envs, dtype=self._torch.bool)

    def body_state(self):
        n = self.num_envs
        zeros = self._torch.zeros(n, 3)
        return {
            "root_pos_w": self._root_pos_w.clone(),
            "root_quat_w": self._root_quat_w.clone(),
            "root_lin_vel_b": zeros.clone(),
            "root_ang_vel_b": zeros.clone(),
            "joint_pos": self._robot.data.joint_pos.clone(),
            "hand_pos_heading": self.hand_pos.clone(),
            "hand_quat_heading": self.hand_quat.clone(),
            "hand_pos_base": self.hand_pos.clone(),
            "hand_quat_base": self.hand_quat.clone(),
            "target_pos_heading": self.target_pos.clone(),
            "target_quat_heading": self.target_quat.clone(),
        }

    def close(self):
        return None


class _FakeWrapper:
    def __init__(self, raw):
        self.unwrapped = raw

    @property
    def num_envs(self):
        return self.unwrapped.num_envs

    @property
    def device(self):
        return self.unwrapped.device

    def reset(self):
        return self.unwrapped.reset()

    def step(self, actions):
        return self.unwrapped.step(actions)

    def get_observations(self):
        return self.unwrapped._torch.zeros(self.num_envs, self.unwrapped.obs_dim)

    def seed(self, seed):
        return self.unwrapped.seed(seed)


def test_runners_work_on_fake_env_with_guard_and_estimator_on():
    pytest.importorskip("torch")
    _install_backend_stubs()
    cfg = wd.common.load_eval_config("weight_delay_test.yaml")
    card = wd.common.load_card(JOINT_BODY)
    n = 4
    raw = _FakeEnv(n)
    env = _FakeWrapper(raw)
    body = wd.common.load_body_backend(JOINT_BODY, checkpoint=None, device="cpu", random_init=True)
    weight_cell = {
        "name": "weight_normal_0.3kg_est_on",
        "family": "normal",
        "weight_kg": 0.3,
        "estimator": "on",
        "guard": "on",
        "n": n,
        "seed": 400,
        "steps": 50,
        "settle_s": 0.2,
        "drop_check_s": 0.2,
        "release_s": 0.6,
        "duration_s": 1.0,
    }
    out = wd.run_weight_cell(
        env, body, card, weight_cell, cfg, body_name=JOINT_BODY, estimator_on=True, guard_on=True
    )
    assert out["n"] == n and out["steps"] == 50
    assert raw.payload_events[0] == 0.0 and raw.payload_events[-1] == 0.0
    assert any(abs(v - 0.3) < 1e-6 for v in raw.payload_events)
    assert out["estimator_called"] is True and len(raw.weight_estimates) > 0
    assert out["drop_after_2s_m"]["n"] == n
    assert out["release_jump_up_m"]["n"] == n
    assert out["guard_changed_row_share"] >= 0.0
    jump_cell = {
        "name": "jump_2cm",
        "jump_m": 0.02,
        "n": n,
        "seed": 500,
        "steps": 60,
        "settle_s": 0.2,
        "duration_s": 1.2,
        "guard": "on",
    }
    raw._weight_estimator = None
    jump = wd.run_delay_jump(
        env, body, card, jump_cell, cfg, body_name=JOINT_BODY, estimator_on=True, guard_on=True
    )
    assert jump["time_to_fraction_s"]["63pct"]["median"] is not None
    assert jump["final_error_m"]["n"] == n and jump["jump_step"] == 10
    demo_cell = {
        "name": "demo_path_1x",
        "label": "1x",
        "replay_speed": 0.4,
        "n": n,
        "seed": 510,
        "steps": 60,
        "duration_s": 1.2,
        "max_shift_s": 0.4,
        "guard": "on",
    }
    replay = wd.body_test._synthetic_replay()
    demo = wd.run_demo_path(
        env, body, card, demo_cell, cfg, replay, body_name=JOINT_BODY, estimator_on=True, guard_on=True
    )
    assert demo["best_shift_s"]["n"] == n and demo["residual_error_m"]["median"] is not None


@pytest.mark.parametrize("body_name", [JOINT_BODY, SEPARATE_BODY])
def test_fake_env_guard_and_estimator_on_all_checks(body_name, monkeypatch):
    pytest.importorskip("torch")
    if not (wd.common.CARDS_DIR / f"{body_name}.yaml").is_file():
        pytest.skip(f"{body_name} card is not in this checkout")
    _install_backend_stubs()
    cfg = wd.common.load_eval_config("weight_delay_test.yaml")
    card = wd.common.load_card(body_name)
    n = 3
    raw = _FakeEnv(n)
    env = _FakeWrapper(raw)
    body = wd.common.load_body_backend(body_name, checkpoint=None, device="cpu", random_init=True)
    weight_cell = {
        "name": "weight_low_0.1kg_est_on",
        "family": "low",
        "weight_kg": 0.1,
        "estimator": "on",
        "guard": "on",
        "n": n,
        "seed": 402,
        "steps": 40,
        "settle_s": 0.2,
        "drop_check_s": 0.2,
        "release_s": 0.5,
        "duration_s": 0.8,
    }
    weight = wd.run_weight_cell(
        env, body, card, weight_cell, cfg, body_name=body_name, estimator_on=True, guard_on=True
    )
    assert weight["estimator_called"] is True
    jump_cell = {
        "name": "jump_2cm",
        "jump_m": 0.02,
        "n": n,
        "seed": 500,
        "steps": 50,
        "settle_s": 0.2,
        "duration_s": 1.0,
        "guard": "on",
    }
    jump = wd.run_delay_jump(
        env, body, card, jump_cell, cfg, body_name=body_name, estimator_on=True, guard_on=True
    )
    assert jump["final_error_m"]["n"] == n
    demo_cell = {
        "name": "demo_path_1x",
        "label": "1x",
        "replay_speed": 0.4,
        "n": n,
        "seed": 510,
        "steps": 50,
        "duration_s": 1.0,
        "max_shift_s": 0.4,
        "guard": "on",
    }
    demo = wd.run_demo_path(
        env, body, card, demo_cell, cfg, wd.body_test._synthetic_replay(),
        body_name=body_name, estimator_on=True, guard_on=True,
    )
    assert demo["best_shift_s"]["n"] == n
    # old_official with the guard on: shrink the scenario to a few steps for the CPU fake env.
    original_load = wd.common.load_eval_config

    def small_body_test_cfg(filename, *args, **kwargs):
        out = original_load(filename, *args, **kwargs)
        if filename == "body_test.yaml":
            out = copy.deepcopy(out)
            out["duration_s"] = 0.2
            for scenario in out["scenarios"]:
                if scenario["name"] == "old_official":
                    scenario["n"] = n
        return out

    monkeypatch.setattr(wd.common, "load_eval_config", small_body_test_cfg)
    official = wd.run_old_official(
        env, body, card, cfg, body_name=body_name, estimator_on=True, guard_on=True,
        scenario_name="old_official",
    )
    assert official["n"] == n
    assert official["guard"] == "on"
    assert "no_fall_rate" in official and "reached_rate" in official
    assert official["guard_changed_row_share"] >= 0.0


def test_guard_wrapper_pulls_unreachable_targets_and_counts_rows():
    pytest.importorskip("torch")
    raw = _FakeEnv(2)
    guard = wd.guard_mod.CommandGuard()
    with wd.guarded_commands(raw, guard, 0.02) as (last, stats):
        raw.set_command(
            np.array([[5.0, 0.0, 0.2], [0.36, -0.10, -0.045]]),
            np.tile([0.0, 0.0, 0.0, 1.0], (2, 1)),
            np.zeros((2, 2)),
            np.zeros((2, 1)),
            env_ids=None,
        )
        sent = raw.target_pos.detach().numpy().copy()
    assert np.linalg.norm(sent[0] - np.array([5.0, 0.0, 0.2])) > 0.5
    assert np.allclose(sent[1], [0.36, -0.10, -0.045], atol=1e-3)
    assert stats["total_rows"] == 2 and stats["changed_rows"] == 1
    assert last["pos"] is not None


def test_guard_body_reset_seeds_from_measured_pose_and_empty_ids_clear_none():
    pytest.importorskip("torch")
    raw = _FakeEnv(2)
    guard = wd.guard_mod.CommandGuard()
    body = _FakeBody(2)
    wrapped = wd._GuardBody(body, guard, raw)
    # run_eval_loop order before any command: body.reset(range(n)) must not raise and seeds the pose.
    wrapped.reset([0, 1])
    raw_target = np.array([[0.5, 0.0, 0.9], [0.5, 0.0, 0.9]])
    first, _ = guard.apply(raw_target, np.tile([0.0, 0.0, 0.0, 1.0], (2, 1)), 0.02)
    moved = np.linalg.norm(first - raw.hand_pos.detach().numpy(), axis=1)
    assert np.all(moved <= 0.8 * 0.02 + 1e-6)
    # Empty id list clears none: the guard stays limited from its state.
    wrapped.reset([])
    second, _ = guard.apply(raw_target, np.tile([0.0, 0.0, 0.0, 1.0], (2, 1)), 0.02)
    assert np.allclose(np.linalg.norm(second - first, axis=1), 0.8 * 0.02, atol=1e-4)
    # Resetting all rows re-seeds from the measured hand pose.
    raw.hand_pos[:] = raw._torch.tensor([0.4, 0.0, 0.1])
    wrapped.reset(None)
    third, _ = guard.apply(raw_target, np.tile([0.0, 0.0, 0.0, 1.0], (2, 1)), 0.02)
    assert np.all(np.linalg.norm(third - raw.hand_pos.detach().numpy(), axis=1) <= 0.8 * 0.02 + 1e-6)


def test_masked_payload_body_zeros_only_the_payload_column():
    torch = pytest.importorskip("torch")
    _, layout = wd.common.whole_body_layout()
    col = int(layout.obs_priv_range[0]) + int(layout.priv_slices["payload_mass"].start)
    dim = int(layout.total_obs_dim)

    class CaptureBody:
        def reset(self, env_ids=None):
            return None

        def act(self, obs, command):
            self.last = obs
            return torch.zeros(obs["policy"].shape[0], 18)

    body = CaptureBody()
    masked_body = wd._MaskedPayloadBody(body)
    obs = torch.zeros(3, dim)
    obs[:, col] = 0.6
    obs = {"policy": obs, "depth": torch.zeros(3, 1)}
    masked_body.act(obs, torch.zeros(3, 10))
    assert torch.all(body.last["policy"][:, col] == 0.0)
    assert torch.all(obs["policy"][:, col] == 0.6)  # input tensor not mutated
    assert torch.equal(body.last["policy"][:, :col], obs["policy"][:, :col])


def test_batch_weight_and_delay_cells_side_by_side():
    pytest.importorskip("torch")
    cfg = wd.common.load_eval_config("weight_delay_test.yaml")
    card = wd.common.load_card(JOINT_BODY)
    n = 2
    raw = _FakeEnv(4)
    env = _FakeWrapper(raw)
    body = _FakeBody(4)
    cells = [
        {"name": f"w_{i}", "family": "normal", "weight_kg": float(i) / 10.0, "estimator": "off",
         "guard": "on", "n": n, "seed": 400, "steps": 30, "settle_s": 0.1, "drop_check_s": 0.1,
         "release_s": 0.4, "duration_s": 0.6}
        for i in (0, 3)
    ]
    rows = wd.run_weight_batch(
        env, body, card, cells, cfg, body_name=JOINT_BODY, estimator_on=False, guard_on=True
    )
    assert [row["name"] for row in rows] == ["w_0", "w_3"]
    assert all(row["n"] == n for row in rows)
    assert any(abs(v - 0.3) < 1e-6 for v in raw.payload_events)
    jump_cell = {"name": "jump_2cm", "jump_m": 0.02, "n": n, "seed": 500, "steps": 30,
                 "settle_s": 0.1, "duration_s": 0.6, "guard": "on"}
    demo_cell = {"name": "demo_path_1x", "label": "1x", "replay_speed": 0.4, "n": n, "seed": 510,
                 "steps": 30, "duration_s": 0.6, "max_shift_s": 0.3, "guard": "on"}
    jumps, demos = wd.run_delay_batch(
        env, body, card, [jump_cell], [demo_cell], cfg, wd.body_test._synthetic_replay(),
        body_name=JOINT_BODY, estimator_on=False, guard_on=True,
    )
    assert [row["name"] for row in jumps] == ["jump_2cm"]
    assert [row["name"] for row in demos] == ["demo_path_1x"]
    assert jumps[0]["n"] == n and demos[0]["n"] == n


def test_plan_groups_batches(capsys):
    rc = wd.main(["--dry-run", "--body", JOINT_BODY, "--checks", "all"])
    assert rc == 0
    plan = json.loads(capsys.readouterr().out)
    assert len(plan["weight_batches"]) == 6
    assert all(len(group) == 4 for group in plan["weight_batches"])
    assert sorted(c["name"] for c in plan["weight_cells"]) == sorted(n for g in plan["weight_batches"] for n in g)
    assert len(plan["delay_batch"]) == 6


def test_jump_video_dry_run_for_joint_and_separate_bodies(capsys):
    jv = _load("_jump_video_for_tests", _EVAL / "jump_video.py")
    for body in (JOINT_BODY, SEPARATE_BODY):
        rc = jv.main(["--dry-run", "--body", body, "--out-dir", "/tmp/jump_video_test"])
        assert rc == 0
        plan = json.loads(capsys.readouterr().out)
        assert plan["status"] == "DRY_RUN" and plan["label"] == "NOT RUN"
        assert plan["jump_m"] == pytest.approx(0.02)
        assert plan["steps"] == 150 and plan["jump_step"] == 50
        assert plan["outputs"][body].endswith(f"jump_2cm_{body}.mp4")
    rc = jv.main(["--dry-run", "--body", JOINT_BODY, SEPARATE_BODY, "--side-by-side"])
    assert rc == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["outputs"]["side_by_side"].endswith("jump_2cm_side_by_side.mp4")


def test_smoke_plan_one_cell_per_check_small_n_short_timeline_labelled_smoke(capsys):
    rc = wd.main(["--dry-run", "--smoke", "--body", JOINT_BODY])
    assert rc == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["status"] == "DRY_RUN" and plan["label"] == "SMOKE" and plan["smoke"] is True
    assert plan["checks"] == ["weight", "delay", "old_official"]
    cells = plan["weight_cells"]
    assert len(cells) == 1
    cell = cells[0]
    assert cell["name"].startswith("smoke_weight_")
    assert cell["estimator"] == "on" and cell["weight_kg"] == 0.6 and cell["family"] == "normal"
    assert cell["n"] == 8
    dt = plan["step_dt_s"]
    load_step = round(cell["settle_s"] / dt)
    release_step = round(cell["release_s"] / dt)
    steps = cell["steps"]
    assert 0 < load_step < release_step < steps - 1
    assert load_step + round(cell["drop_check_s"] / dt) < release_step
    assert len(plan["delay_jump_cells"]) == 1 and plan["delay_jump_cells"][0]["jump_m"] == 0.02
    assert plan["delay_jump_cells"][0]["n"] == 8
    assert len(plan["delay_demo_cells"]) == 1 and plan["delay_demo_cells"][0]["n"] == 8
    official = plan["old_official"]["scenario"][0]
    assert official["name"] == "old_official" and official["n"] == 8
    assert plan["old_official"]["guard"] is True
    # Smoke weights are not parseable as measured cells by the queue rules.
    from scripts.box import s26_rules as s26
    smoke_doc = {"status": "SMOKE", "body": JOINT_BODY, "weight_cells": {cell["name"]: {}}}
    metrics = s26.weight_metrics(smoke_doc)
    assert metrics["complete"] is False
    assert metrics["modes"]["off"]["families"] == {} and metrics["modes"]["on"]["families"] == {}
    assert metrics["modes"]["on"]["max_drop_m"] is None
