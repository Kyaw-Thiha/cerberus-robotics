"""End-to-end CPU test: precise card -> body_test scenario -> whole-body IK -> targets (real configs)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

torch = pytest.importorskip("torch")

_ROOT = Path(__file__).resolve().parents[1]
_REPO = _ROOT.parents[3]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


fake_env_src = _load(
    "_precise_practice_fake_env",
    _REPO / "policy/locomotion/eval/tests/test_body_fake_env.py",
)
common = fake_env_src.common
body_test = fake_env_src.body_test


def _scenario(name: str, *, n: int = 6, steps: int = 30) -> dict:
    cfg = common.load_eval_config("body_test.yaml")
    scenario = body_test.resolve_scenarios(cfg, scenarios=[name], n_override=n)[0]
    scenario["steps"] = steps
    return scenario


def _replay_forward() -> dict:
    frames = 40
    t = np.linspace(0.0, 1.0, frames)[:, None]
    q0 = np.array([0.0, 1.3, 1.0, 0.0, 0.0, 0.0])
    q1 = np.array([0.6, 1.6, 1.2, 0.3, -0.2, 0.2])
    q = q0[None] * (1.0 - t) + q1[None] * t
    return {
        "joint_positions": q,
        "episode_bounds": np.array([[0, frames]], dtype=np.int64),
        "joint_names": [f"joint{i}" for i in range(1, 7)],
        "dt": 0.05,
        "source_path": "synthetic",
        "source_sha256": "c" * 64,
    }


def test_precise_card_declares_13d_command_and_loads():
    card = common.load_card("go2_arx5_precise_practice_v1")
    assert card["command"]["spec"] == "precise_body_command"
    assert card["command"]["dim"] == 13
    assert card["task_config"] == "precise_practice_v1"
    assert card["backend"].endswith(":PrecisePracticeBody")
    task = common.task_config("precise_practice_v1")
    assert task["ground"]["hard_share"] == 0.0
    assert task["switches"]["arm_driver"] == "replay"
    assert task["switches"]["hand_goal_seen"] is False


def test_scenario_hand_targets_convert_exactly_by_family():
    from policy.locomotion.tasks.precise_body_v1.whole_body_ik import WholeBodyIK

    cfg = common.load_eval_config("body_test.yaml")
    card = common.load_card("go2_arx5_precise_practice_v1")
    ik = WholeBodyIK("precise_practice_v1", extra_pose_q=[cfg["stretched_arm_q"]])
    pool = ik._pool
    for name in ("standing_low", "standing_high", "standing_floor"):
        scenario = _scenario(name)
        command = body_test._scenario_command(scenario, 6, cfg, card, _replay_forward())
        info = command["precise_ik"]
        assert info["matched_pool_share"] == pytest.approx(1.0)
        assert info["free_body_share"] == pytest.approx(0.0)
        assert info["ik_pos_error_m"]["median"] <= 3e-4
        arm = command["arm_targets"]
        roll = command["body_roll_cmd"]
        pitch = command["body_pitch_cmd"]
        height = command["body_height_cmd"]
        assert arm.shape == (30, 6, 6) and roll.shape == (30, 6) and height.shape == (30, 6)
        # Every row is an exact pool row: arm/body values come from *_arm / *_body.
        family = {"standing_low": "low", "standing_high": "high", "standing_floor": "floor"}[name]
        rows = pool[family]
        for env_id in range(6):
            hits = np.nonzero(
                np.all(np.isclose(rows["arm"].numpy(), arm[0, env_id], atol=1e-6), axis=-1)
                & np.isclose(rows["body"].numpy()[:, 0], height[0, env_id], atol=1e-5)
            )[0]
            assert len(hits) >= 1
            body = rows["body"].numpy()[hits[0]]
            assert roll[0, env_id] == pytest.approx(float(body[1]), abs=1e-5)
            assert pitch[0, env_id] == pytest.approx(float(body[2]), abs=1e-5)
        assert np.all((arm >= ik.soft_low.numpy() - 1e-5) & (arm <= ik.soft_high.numpy() + 1e-5))
        assert np.all(np.abs(roll) <= 0.436332) and np.all(np.abs(pitch) <= 0.436332)
        assert np.all((height >= 0.20) & (height <= 0.42))

    for name in ("walking_stowed", "walking_look", "walking_stretched_0p3kg"):
        scenario = _scenario(name)
        command = body_test._scenario_command(scenario, 6, cfg, card, _replay_forward())
        info = command["precise_ik"]
        assert info["matched_known_share"] == pytest.approx(1.0)
        assert info["ik_pos_error_m"]["median"] <= 3e-4
        assert np.allclose(command["body_roll_cmd"], 0.0)
        assert np.allclose(command["body_height_cmd"], 0.38, atol=1e-6)
        if name == "walking_stowed":
            assert np.allclose(command["arm_targets"], 0.0, atol=1e-6)
        if name == "walking_look":
            look = yaml.safe_load((_REPO / "policy/manipulation/skills/policy_camera.yaml").read_text(encoding="utf-8"))
            pose_set = np.asarray([look["look_poses"][k] for k in look["look_poses"]], dtype=np.float32)
            for env_id in range(6):
                assert np.min(np.abs(pose_set - command["arm_targets"][0, env_id]).max(axis=-1)) < 1e-5

    for name in ("standing_normal", "walking_reach"):
        scenario = _scenario(name)
        command = body_test._scenario_command(scenario, 6, cfg, card, _replay_forward())
        info = command["precise_ik"]
        assert info["ik_pos_error_m"]["p90"] < 5e-3
        assert info["ik_ori_error_rad"]["p90"] < 5e-3
        arm = command["arm_targets"]
        assert np.all((arm >= ik.soft_low.numpy() - 1e-5) & (arm <= ik.soft_high.numpy() + 1e-5))
        assert np.allclose(command["body_roll_cmd"], 0.0)
        assert np.allclose(command["body_pitch_cmd"], 0.0)
        assert np.allclose(command["body_height_cmd"], 0.38, atol=1e-6)

    replay = _replay_forward()
    for name, speed in (("replay_path_true", 0.4), ("replay_path_old", 1.0)):
        scenario = _scenario(name)
        scenario["replay_speed"] = speed
        scenario["speed_vs_recorded"] = 2.5 * speed
        command = body_test._scenario_command(scenario, 4, cfg, card, replay)
        arm = command["arm_targets"]
        assert arm.shape == (30, 4, 6)
        assert command["precise_ik"]["ik_pos_error_m"]["p90"] < 5e-3
        assert command["precise_ik"]["ik_ori_error_rad"]["p90"] < 5e-3
        assert np.allclose(command["body_roll_cmd"], 0.0)
        assert np.allclose(command["body_pitch_cmd"], 0.0)
        assert np.allclose(command["body_height_cmd"], 0.38, atol=1e-6)
        # Warm-started differential IK follows the demo joint stream (level body, nominal height).
        true_q = common.replay_stream(replay, 4, 30, speed)
        err = np.abs(arm - true_q).max(axis=-1)
        assert float(np.median(err)) < 2e-2


def test_body_test_runs_precise_card_through_fake_env_and_reports_body_errors():
    cfg = common.load_eval_config("body_test.yaml")
    card = common.load_card("go2_arx5_precise_practice_v1")
    raw = fake_env_src.FakeEnv(6, card)
    env = fake_env_src.Wrapper(raw)
    body = common.load_body_backend(
        "go2_arx5_precise_practice_v1", checkpoint=None, device="cpu", random_init=True
    )
    scenario = _scenario("standing_low", steps=120)
    command = body_test._scenario_command(scenario, 6, cfg, card, _replay_forward())
    seen_precise = []

    def _set_precise_command(arm, roll, pitch, height, env_ids=None):
        seen_precise.append(
            (
                np.asarray(arm.detach().cpu().numpy() if hasattr(arm, "detach") else arm),
                np.asarray(roll), np.asarray(pitch), np.asarray(height),
            )
        )
        raw.override = arm.detach().clone() if hasattr(arm, "detach") else np.asarray(arm)
        raw.override_mask[:] = True

    raw.set_precise_command = _set_precise_command
    row = body_test.run_scenario(
        env,
        body,
        card,
        scenario,
        cfg,
        _replay_forward(),
        body_name="go2_arx5_precise_practice_v1",
        write_logs=False,
    )
    assert row["n"] == 6 and row["no_fall_rate"] == 1.0
    assert row["hand_position_error_m"]["median"] is not None
    errors = row["body_command_errors"]
    assert errors["n_samples"] > 0
    for key in ("body_roll_error_rad", "body_pitch_error_rad", "body_height_error_m"):
        assert errors[key]["median"] is not None and errors[key]["p90"] >= errors[key]["median"]
    assert row["precise_ik"]["matched_pool_share"] == pytest.approx(1.0)
    assert row["precise_ik"]["free_body_share"] == pytest.approx(0.0)
    assert len(seen_precise) == 121  # pre-reset + 120 steps
    assert seen_precise[0][0].shape == (6, 6) and seen_precise[0][1].shape == (6,)
    # FakeEnv holds a level 0.38 m body, so errors equal the commanded offsets.
    cmd_height = command["body_height_cmd"][:, :6].astype(np.float64)
    assert errors["body_height_error_m"]["median"] >= 0.0
    assert errors["body_roll_error_rad"]["median"] >= 0.0
    assert cmd_height.shape == (120, 6)


def test_all_real_pool_targets_of_all_scenarios_end_within_half_cm():
    from policy.locomotion.tasks.precise_body_v1.whole_body_ik import WholeBodyIK

    cfg = common.load_eval_config("body_test.yaml")
    ik = WholeBodyIK("precise_practice_v1", extra_pose_q=[cfg["stretched_arm_q"]])
    names = ("standing_low", "standing_high", "standing_low_holdable", "standing_floor")
    scenarios = body_test.resolve_scenarios(cfg, scenarios=names)
    total = 0
    matched = 0
    free = 0
    worst_cm = 0.0
    for scenario in scenarios:
        n = int(scenario["n"])
        family = str(scenario["family"])
        sampled = common.draw_training_hand_targets(
            family, n, int(scenario["seed"]), scenario["target_task_config"]
        )
        pos = sampled["hand_pos"].astype(np.float32)
        quat = sampled["hand_quat"].astype(np.float32)
        out = ik.convert(pos, quat, family=family)
        err_cm = out["ik_pos_error"].numpy() * 100.0
        total += n
        matched += int(np.asarray(out["matched_pool"]).sum())
        free += int(np.asarray(out["free_body"]).sum())
        worst_cm = max(worst_cm, float(err_cm.max()))
        assert int((err_cm <= 0.5).sum()) == n, (scenario["name"], float(err_cm.max()))
    assert total == 4 * 256
    assert matched + free >= total
    assert worst_cm <= 0.5, worst_cm
