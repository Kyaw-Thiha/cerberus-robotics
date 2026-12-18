"""CPU tests for stage-conditioned reward math, weights, gating and reachability."""

from __future__ import annotations

import numpy as np
import pytest

from policy.manipulation.skills.articulated_open import env_cfg
from policy.manipulation.skills.articulated_open import rewards as rw


def _inputs(term_name: str, open_threshold: float = 0.33) -> dict:
    base = {
        "distance": np.array([0.05, 0.05]),  # within approach (0.2) but not grasp (0.03)
        "threshold": 0.2,
        "ee_x": np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
        "ee_z": np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]),
        "handle_x": np.array([[0.0, 0.0, -1.0], [0.0, 0.0, -1.0]]),
        "handle_y": np.array([[0.0, -1.0, 0.0], [0.0, -1.0, 0.0]]),
        "handle_z": np.array([1.0, 1.0]),
        "left_z": np.array([1.1, 1.1]),
        "right_z": np.array([0.9, 0.9]),
        "gripper_joint_pos": np.array([[0.02, 0.01], [0.02, 0.01]]),
        "open_joint_pos": 0.044,
        "joint_fraction": np.array([0.4, 0.4]),
        "open_threshold": open_threshold,
        "joint_vel": np.array([[0.1, -0.2], [0.1, -0.2]]),
        "action": np.array([[1.0, 0.5], [1.0, 0.5]]),
        "prev_action": np.array([[0.5, 0.0], [0.5, 0.0]]),
        "predicate_satisfied": np.array([True, True]),
        "turn_fraction": np.array([0.5, 0.5]),
        "grasp_acquired": np.array([True, True]),
    }
    if term_name == "approach_ee_handle":
        return {k: base[k] for k in ("distance", "threshold")}
    if term_name == "align_ee_handle":
        return {k: base[k] for k in ("ee_x", "ee_z", "handle_x", "handle_y")}
    if term_name == "align_grasp_around_handle":
        return {k: base[k] for k in ("handle_z", "left_z", "right_z")}
    if term_name == "grasp_handle":
        return {
            k: base[k]
            for k in ("distance", "threshold", "gripper_joint_pos", "open_joint_pos")
        } | {"threshold": 0.03, "distance": np.array([0.01, 0.01])}
    if term_name == "stage_progress":
        return {"joint_fraction": np.array([0.165, 0.165]), "open_threshold": open_threshold}
    if term_name == "joint_vel_l2":
        return {"joint_vel": base["joint_vel"]}
    if term_name == "hold_bonus":
        return {"joint_fraction": base["joint_fraction"], "open_threshold": open_threshold}
    if term_name == "success_hold":
        return {"predicate_satisfied": base["predicate_satisfied"]}
    if term_name == "unlatch_turn":
        return {"turn_fraction": base["turn_fraction"]}
    if term_name == "handle_contact_bonus":
        return {"grasp_acquired": base["grasp_acquired"]}
    raise AssertionError(term_name)


def test_pure_reward_math_matches_lab_cabinet_formulas():
    # approach: (1/(1+d^2))^2 doubled within threshold (2x when d <= threshold)
    assert rw.approach_ee_handle(0.1, 0.2) == pytest.approx(2.0 * (1.0 / 1.01) ** 2)
    assert rw.approach_ee_handle(0.5, 0.2) == pytest.approx((1.0 / 1.25) ** 2)
    # align: ee_z aligned with -handle_x, ee_x aligned with -handle_y
    out = rw.align_ee_handle([1, 0, 0], [0, 0, 1], [0, 0, -1], [0, -1, 0])
    assert out == pytest.approx(0.5)
    assert rw.align_grasp_around_handle(1.0, 1.1, 0.9) == 1.0
    assert rw.align_grasp_around_handle(1.0, 0.9, 1.1) == 0.0
    # grasp: close * sum(open - q) over 2 fingers
    assert rw.grasp_handle(0.01, 0.03, [0.02, 0.01], 0.044) == pytest.approx(0.058)
    assert rw.grasp_handle(0.1, 0.03, [0.02, 0.01], 0.044) == 0.0
    assert rw.stage_progress(0.165, 0.33) == pytest.approx(0.5)
    assert rw.stage_progress(0.5, 0.33) == pytest.approx(1.0)
    assert rw.joint_vel_l2([[1.0, -2.0]]) == pytest.approx(5.0)
    assert rw.action_rate_l2([[1.0, 0.5]], [[0.5, 0.0]]) == pytest.approx(0.5)
    assert rw.hold_bonus(0.4, 0.33) == 1.0 and rw.hold_bonus(0.2, 0.33) == 0.0
    assert rw.success_hold([True, False]).tolist() == [1.0, 0.0]


def test_stage_gating_only_pays_in_its_stage():
    raw = np.array([2.0, 2.0, 2.0])
    gated = rw.gated_value(raw, np.array([0, 1, 2]), 1)
    assert gated.tolist() == [0.0, 2.0, 0.0]
    assert rw.stage_gate([0, 1, 2], 1).tolist() == [False, True, False]


def test_teacher_yaml_weights_nonzero_and_every_stage_term_reachable():
    cfg = env_cfg.load_teacher_config()
    total_abs = 0.0
    for task in ("drawer", "door"):
        weights = env_cfg.stage_reward_weights(cfg, task)
        assert weights, task
        for stage_index, stage_name, term_name, weight in weights:
            assert term_name in rw.STAGE_TERM_NAMES, (task, stage_name, term_name)
            assert np.isfinite(weight) and weight != 0.0, (task, stage_name, term_name, weight)
            total_abs += abs(weight)
            inputs = _inputs(term_name, open_threshold=0.33)
            raw = np.asarray(rw.term_from_inputs(term_name, inputs), dtype=np.float64)
            assert np.all(np.isfinite(raw))
            assert np.any(np.abs(raw) > 0.0), f"{term_name} not reachable in synthetic inputs"
            if term_name == "handle_contact_bonus":
                continue  # boolean contact bonus is fine (raw 1.0)
            assert np.all(raw > 0.0), (term_name, raw)
            gated = rw.gated_value(raw, np.array([stage_index, stage_index + 1]), stage_index)
            assert gated[0] != 0.0 and gated[1] == 0.0, (term_name, stage_index, gated)
    assert total_abs > 0.0
    penalties = env_cfg.penalty_weights(cfg)
    assert penalties.get("action_rate_l2", 0.0) != 0.0


def test_stage_reward_weights_refuse_placeholder_and_penalty_validation():
    bad = {
        "tasks": {
            "drawer": {
                "skill": "articulated_open",
                "variant": "drawer",
                "stages": [
                    {
                        "name": "a",
                        "description": "d",
                        "entry_condition": "always",
                        "reward_weights": {"approach_ee_handle": "TODO_TUNE"},
                    }
                ],
            }
        }
    }
    with pytest.raises(ValueError, match="placeholder"):
        env_cfg.stage_reward_weights(bad, "drawer")
    with pytest.raises(ValueError, match="finite number"):
        env_cfg.penalty_weights({"penalties": {"action_rate_l2": "TODO_TUNE"}})


def test_torch_mirror_matches_numpy():
    torch = pytest.importorskip("torch")
    for term_name in rw.STAGE_TERM_NAMES:
        inputs = _inputs(term_name, open_threshold=0.33)
        np_value = np.asarray(rw.term_from_inputs(term_name, inputs), dtype=np.float64)
        torch_inputs = {}
        for key, value in inputs.items():
            if isinstance(value, np.ndarray):
                torch_inputs[key] = torch.as_tensor(value, dtype=torch.float32)
            elif isinstance(value, (int, float, bool)) or hasattr(value, "__len__"):
                torch_inputs[key] = value
        t_value = rw.torch_term_value(term_name, torch_inputs).detach().cpu().numpy()
        np.testing.assert_allclose(t_value, np_value, atol=1e-6, rtol=1e-5, err_msg=term_name)
