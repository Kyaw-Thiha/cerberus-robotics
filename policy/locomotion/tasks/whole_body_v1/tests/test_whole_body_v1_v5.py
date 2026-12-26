"""joint_body_v5: gravity switch + training ramp config, torque headroom, v4 checkpoint parity (CPU)."""

from __future__ import annotations

import copy
import importlib.util
import os
import sys
import types
from contextlib import contextmanager
from pathlib import Path
import yaml

import pytest

torch = pytest.importorskip("torch")

from common.cerberus_description import go2_arx5_spec as spec
from policy.locomotion.tasks.whole_body_v1 import config, gravity

_ROOT = Path(__file__).resolve().parents[1]
_REPO = Path(__file__).resolve().parents[5]

_V1_HASH = "244a509f9bd6"
_V2_HASH = "0d821a9a4372"
_V3_HASH = "427aad8a0457"
_V4_HASH = "c01bb8a6f4d9"
STEPS_PER_UPDATE = 24


def test_v1_to_v4_hashes_unchanged_and_v5_differs_only_by_switch_and_ramp():
    for name, expected in (
        ("joint_body_v1", _V1_HASH),
        ("joint_body_v2", _V2_HASH),
        ("joint_body_v3", _V3_HASH),
        ("joint_body_v4", _V4_HASH),
    ):
        cfg = config.load_config(name)
        assert config.config_hash(cfg) == expected, name
        assert "arm_gravity_compensation" not in cfg["switches"]
        assert "arm_gravity" not in cfg
    v4 = config.load_config("joint_body_v4")
    v5 = config.load_config("joint_body_v5")
    assert v5["switches"]["arm_gravity_compensation"] is True
    assert v5["arm_gravity"] == {"ramp_updates": 100}
    reduced = config.deep_merge(v5, {})
    reduced["name"] = v4["name"]
    reduced["switches"].pop("arm_gravity_compensation")
    reduced.pop("arm_gravity")
    assert reduced == v4
    bad = copy.deepcopy(v5)
    bad["switches"]["arm_gravity_compensation"] = 1
    with pytest.raises(ValueError, match="boolean"):
        config.validate_config(bad)
    bad = copy.deepcopy(v5)
    bad["arm_gravity"]["ramp_updates"] = -1
    with pytest.raises(ValueError, match="non-negative integer"):
        config.validate_config(bad)
    bad = copy.deepcopy(v5)
    bad["arm_gravity"]["ramp_updates"] = True
    with pytest.raises(ValueError, match="non-negative integer"):
        config.validate_config(bad)
    bad = copy.deepcopy(v5)
    bad["arm_gravity"]["extra"] = 1
    with pytest.raises(ValueError, match="unknown config key"):
        config.validate_config(bad)


def test_v5_training_config_and_body_card_point_to_joint_body_v5():
    train = yaml.safe_load(
        (_REPO / "policy/locomotion/plugins/jeplo_lab3/configs/whole_body_joint_body_v5.yaml").read_text(
            encoding="utf-8"
        )
    )
    assert train["extends"] == "joint_body_v4"
    assert train["meta"]["name"] == "whole_body_joint_body_v5"
    assert train["task_config"] == "joint_body_v5"
    train_mod = _load_train_module()
    merged = train_mod.load_training_config("joint_body_v5")
    assert merged["meta"]["name"] == "whole_body_joint_body_v5"
    assert merged["task_config"] == "joint_body_v5"
    assert merged["training"]["num_steps_per_env"] == STEPS_PER_UPDATE
    card = yaml.safe_load(
        (_REPO / "policy/locomotion/bodies/cards/go2_arx5_joint_body_v5.yaml").read_text(encoding="utf-8")
    )
    assert card["name"] == "go2_arx5_joint_body_v5"
    assert card["task_config"] == "joint_body_v5"
    assert card["backend"] == "policy.locomotion.bodies.joint_body:JointBodyV1"
    assert card["checkpoint_path"].startswith("s25/checkpoints/go2_arx5_joint_body_v4_candidate/")


def test_ramp_values_updates_0_50_100_101_and_after_resume():
    steps = STEPS_PER_UPDATE
    for updates, expected in ((0, 0.0), (50, 0.5), (100, 1.0), (101, 1.0)):
        got = gravity.gravity_ramp_scale_from_steps(updates * steps, steps, 100)
        assert got == pytest.approx(expected), (updates, got)
    # Outside training (play/test/demo) there is no step clock: full help.
    assert gravity.gravity_ramp_scale_from_steps(0, 0, 100) == 1.0
    assert gravity.gravity_ramp_scale_from_steps(0, 0, 0) == 1.0
    # Resume from an earlier v5 checkpoint keeps its ramp progress.
    saved = {"arm_gravity_train_steps": 50 * steps}
    restored = gravity.gravity_ramp_steps_from_state(saved)
    assert gravity.gravity_ramp_scale_from_steps(restored, steps, 100) == pytest.approx(0.5)
    assert gravity.gravity_ramp_scale_from_steps(restored + steps, steps, 100) == pytest.approx(0.51)
    # A v4 or pre-ramp checkpoint has no key and starts the ramp at 0.
    assert gravity.gravity_ramp_steps_from_state({"common_step_counter": 5000}) == 0
    assert gravity.gravity_ramp_scale_from_steps(0, steps, 100) == 0.0


def _load_train_module():
    name = "_wbv5_train_whole_body"
    if name in sys.modules:
        return sys.modules[name]
    path = _REPO / "policy/locomotion/plugins/jeplo_lab3/rl/train_whole_body.py"
    mod_spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(mod_spec)
    sys.modules[name] = module
    mod_spec.loader.exec_module(module)
    return module


def test_trainer_passes_update_steps_to_env():
    train_mod = _load_train_module()
    calls = []

    class _Env:
        unwrapped = types.SimpleNamespace(configure_arm_gravity_training=lambda steps: calls.append(steps))

    train_mod.configure_arm_gravity_ramp(_Env(), {"training": {"num_steps_per_env": STEPS_PER_UPDATE}})
    assert calls == [STEPS_PER_UPDATE]


def test_arm_torque_with_gravity_help_and_0_6_kg_stays_under_80_percent(capsys):
    poses = {
        "normal": [0.2, 1.3, 1.0, 0.1, -0.1, 0.3],
        "low": [0.0, 1.8, 1.4, 0.0, 0.0, 0.0],
        "floor": [0.0, 2.5, 1.8, 0.0, 0.0, 0.0],
    }
    limits = torch.tensor(
        [spec.ARX5_ACTUATOR_GAINS[j].effort_limit for j in spec.ARX5_ARM_JOINTS],
        dtype=torch.float64,
    )
    share = spec.ARM_GRAVITY_COMPENSATION.torque_share_max
    print("\narm torque at gravity help + 0.6 kg (MEASURED, CPU model, N*m and share of limit)")
    print(f"{'pose':7} {'joint':7} {'tau':>8} {'limit':>7} {'share':>7}")
    worst = 0.0
    failures = []
    for pose_name, arm_q in poses.items():
        q = torch.tensor([arm_q], dtype=torch.float64)
        fingers = torch.zeros((1, 2), dtype=torch.float64)
        quat = torch.tensor([[0.0, 0.0, 0.0, 1.0]], dtype=torch.float64)
        tau = gravity.arm_point_load_torques(q, fingers, quat, 0.6)[0]
        frac = (tau.abs() / limits).tolist()
        for joint, value, limit, part in zip(spec.ARX5_ARM_JOINTS, tau.tolist(), limits.tolist(), frac):
            print(f"{pose_name:7} {joint:7} {value:8.3f} {limit:7.3f} {part:7.3f}")
            worst = max(worst, part)
            if part >= share:
                failures.append((pose_name, joint, part))
        helped = gravity.arm_gravity_torques(q, fingers, quat, payload_kg=0.6)[0]
        assert bool((helped.abs() <= limits * share + 1e-6).all())
    print(f"worst share {worst:.3f} (limit {share:.2f})")
    assert not failures, f"over {share:.0%}: {failures}"


def _install_rl_stubs():
    if "rsl_rl" not in sys.modules and importlib.util.find_spec("rsl_rl") is None:
        rsl = types.ModuleType("rsl_rl")
        utils = types.ModuleType("rsl_rl.utils")
        nn = torch.nn
        utils.resolve_nn_activation = lambda name: {"elu": nn.ELU, "relu": nn.ReLU, "silu": nn.SiLU}.get(
            str(name).lower(), nn.ELU
        )()
        rsl.utils = utils
        sys.modules.update({"rsl_rl": rsl, "rsl_rl.utils": utils})
    if "lejepa" not in sys.modules and importlib.util.find_spec("lejepa") is None:
        lej = types.ModuleType("lejepa")
        univ = types.ModuleType("lejepa.univariate")
        mult = types.ModuleType("lejepa.multivariate")

        class EppsPulley(torch.nn.Module):
            def __init__(self, *args, **kwargs):
                super().__init__()
                self.register_buffer("t", torch.zeros(17))
                self.register_buffer("phi", torch.zeros(17))
                self.register_buffer("weights", torch.zeros(17))

        class SlicingUnivariateTest(torch.nn.Module):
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


@contextmanager
def _v5_env_harness():
    env_tests = (
        _REPO / "policy/locomotion/plugins/jeplo_lab3/env/tests/test_jenv_whole_body_env_cpu.py"
    )
    mod_spec = importlib.util.spec_from_file_location("_wbv5_env_harness", env_tests)
    mod = importlib.util.module_from_spec(mod_spec)
    sys.modules["_wbv5_env_harness"] = mod
    mod_spec.loader.exec_module(mod)
    gen = mod.env_ctx.__wrapped__()
    before_modules = set(sys.modules)
    ctx = next(gen)
    original = ctx.wb_config.load_config

    def patched(name="joint_body_v1"):
        cfg = original(name)
        if name == "joint_body_v5":
            cfg = copy.deepcopy(cfg)
            cfg["targets"]["pool_npz"] = str(ctx.pool_npz)
            cfg["targets"]["look_pose_file"] = str(ctx.look_yaml)
        return cfg

    ctx.wb_config.load_config = patched
    try:
        yield mod, ctx
    finally:
        ctx.wb_config.load_config = original
        gen.close()
        for name in set(sys.modules) - before_modules:
            if name.startswith(("isaaclab", "gymnasium", "_jenv_wb_test_pkg")):
                sys.modules.pop(name, None)


def test_env_reads_v5_switch_and_ramp_persists_across_resume():
    with _v5_env_harness() as (mod, ctx):
        env4 = mod._make_env(ctx, n=2, config_name="joint_body_v4")
        env5 = mod._make_env(ctx, n=2, config_name="joint_body_v5")
        assert env4._arm_gravity_active is False
        assert env4._arm_gravity_ramp_updates == 0
        assert env5._arm_gravity_active is True
        assert env5._arm_gravity_ramp_updates == 100
        # Outside training the help is always at full strength.
        assert env5.arm_gravity_scale() == 1.0
        env5.configure_arm_gravity_training(STEPS_PER_UPDATE)
        assert env5.arm_gravity_scale() == 0.0
        zero = torch.zeros((2, 18))
        for _ in range(50 * STEPS_PER_UPDATE):
            env5._pre_physics_step(zero)
        assert env5.arm_gravity_scale() == pytest.approx(0.5)
        # Resume from the saved state at update 50 continues the ramp (not 0 or 100%).
        state = env5.get_curriculum_state()
        assert state["arm_gravity_train_steps"] == 50 * STEPS_PER_UPDATE
        resumed = mod._make_env(ctx, n=2, config_name="joint_body_v5")
        resumed.configure_arm_gravity_training(STEPS_PER_UPDATE)
        resumed.load_curriculum_state(state)
        assert resumed.arm_gravity_scale() == pytest.approx(0.5)
        for _ in range(50 * STEPS_PER_UPDATE):
            resumed._pre_physics_step(zero)
        assert resumed.arm_gravity_scale() == pytest.approx(1.0)
        resumed._pre_physics_step(zero)
        assert resumed.arm_gravity_scale() == pytest.approx(1.0)
        # A v4-style curriculum state has no ramp key and starts the ramp at 0.
        resumed.load_curriculum_state({"arm_gravity_train_steps": 0})
        assert resumed.arm_gravity_scale() == 0.0


def test_weight_estimator_updates_once_per_control_step():
    with _v5_env_harness() as (mod, ctx):
        env = mod._make_env(ctx, n=2, config_name="joint_body_v5")
        updates = []

        class _Estimator:
            def update(self, robot, arm_joint_ids, dt):
                updates.append(dt)
                return torch.tensor([0.1, 0.2]), torch.tensor([0.9, 0.95])

            def reset(self, env_ids):
                return None

        env.configure_arm_gravity_training(STEPS_PER_UPDATE)
        env._weight_estimator = _Estimator()
        actions = torch.zeros((2, 18))
        env._pre_physics_step(actions)
        for _ in range(4):
            env._apply_action()
        assert updates == [pytest.approx(float(env.step_dt))]
        assert env._weight_payload_kg.tolist() == pytest.approx([0.1, 0.2])
        assert env._weight_scale.tolist() == pytest.approx([0.9, 0.95])


def test_v4_checkpoint_gives_same_actions_under_v4_and_v5_cards():
    checkpoint = os.environ.get("CERBERUS_V4_CHECKPOINT")
    if not checkpoint or not Path(checkpoint).is_file():
        pytest.skip("CERBERUS_V4_CHECKPOINT is not set to a local v4 checkpoint file")
    _install_rl_stubs()
    from policy.locomotion.bodies.joint_body import JointBodyV1
    from policy.locomotion.jeplo_layout.whole_body_layout import joint_body_layout

    cards = _REPO / "policy/locomotion/bodies/cards"
    v4_body = JointBodyV1(
        card_path=str(cards / "go2_arx5_joint_body_v4.yaml"), checkpoint=checkpoint, device="cpu"
    )
    v5_body = JointBodyV1(
        card_path=str(cards / "go2_arx5_joint_body_v5.yaml"), checkpoint=checkpoint, device="cpu"
    )
    layout = joint_body_layout(history_length=10)
    gen = torch.Generator().manual_seed(7)
    obs = {
        "policy": torch.randn((2, layout.total_obs_dim), generator=gen, dtype=torch.float32),
        "depth": torch.zeros((2, 2, 25, 60), dtype=torch.float32),
    }
    command = torch.zeros((2, 10), dtype=torch.float32)
    v4_body._ensure_loaded()
    v5_body._ensure_loaded()
    assert v4_body.arm_gravity_compensation is False
    assert v5_body.arm_gravity_compensation is True
    v4_body.reset()
    v5_body.reset()
    with torch.no_grad():
        targets_v4 = v4_body.act(obs, command)
        targets_v5 = v5_body.act(obs, command)
    assert targets_v4.shape == targets_v5.shape == (2, 18)
    assert torch.equal(targets_v4, targets_v5)
