"""CPU tests for the articulated_open teacher pure helpers, metrics tracker and staged-reset hook."""

from __future__ import annotations

import sys

import numpy as np
import pytest

from policy.manipulation.skills.articulated_open import env_cfg, teacher_env
from policy.manipulation.skills.articulated_open.staged_reset_buffer import (
    StagedResetBuffer,
)
from policy.manipulation.skills.articulated_open.stages import load_stage_machine
from policy.manipulation.skills.articulated_open.teacher_metrics import (
    TeacherMetricsTracker,
    build_metrics_payload,
)


def _tracker(task="drawer", n=3):
    params = teacher_env.success_parameters_for_tracker()
    return TeacherMetricsTracker(
        load_stage_machine(task),
        n,
        open_threshold=params["open_threshold"],
        hold_time_s=params["hold_time_s"],
        control_dt=0.05,
        secondary_threshold=params["secondary_threshold"],
    )


def test_cpu_import_does_not_pull_torch_or_isaaclab():
    import subprocess

    code = (
        "import sys; import policy.manipulation.skills.articulated_open.env_cfg; "
        "import policy.manipulation.skills.articulated_open.teacher_env; "
        "print('torch' in sys.modules, 'isaaclab' in sys.modules)"
    )
    out = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    assert out.stdout.strip() == "False False"
    assert env_cfg._HAS_ISAACLAB is False
    with pytest.raises(RuntimeError, match="requires Isaac Lab"):
        teacher_env.ArticulatedOpenTeacherEnv(None)


def test_split_action_and_base_velocity_rules():
    arr = np.zeros((4, 10))
    arr[:, 6] = -1.0
    arr[:, 7:] = [[5.0, -5.0, 0.0], [0.1, 0.6, -3.0], [0.0, 0.0, 0.0], [-0.9, 0.2, 0.4]]
    arm, vel = teacher_env.split_teacher_action(arr)
    assert arm.shape == (4, 7) and vel.shape == (4, 3)
    assert np.all(arm[:, 6] == -1.0)

    cleaned = teacher_env.sanitize_base_velocity(vel)
    cfg = env_cfg.load_base_velocity_commands()
    assert cleaned.shape == (4, 3)
    for col, key in enumerate(("lin_vel_x", "lin_vel_y", "ang_vel_z")):
        low, high = (float(v) for v in cfg[key])
        assert np.all(cleaned[:, col] <= high + 1e-9)
        assert np.all(cleaned[:, col] >= low - 1e-9)
    # JEPLO stop rule: linear components below min_nonzero_per_axis_speed_mps are zeroed.
    assert cleaned[0, 0] == 1.0 and cleaned[0, 1] == -1.0
    assert cleaned[1, 0] == 0.0 and cleaned[1, 1] == 0.6
    assert cleaned[3, 0] == -0.9 and cleaned[3, 1] == 0.0
    with pytest.raises(ValueError, match="last dim 10"):
        teacher_env.split_teacher_action(np.zeros((4, 7)))
    with pytest.raises(ValueError, match="non-finite"):
        teacher_env.sanitize_base_velocity(np.array([[np.nan, 0.0, 0.0]]))


def test_tracker_success_33_75_stage_rates_and_start_condition():
    tracker = _tracker(n=3)
    need = tracker.hold_steps_needed
    assert need == 21
    # env0: starts 0, approaches, grasps, opens to 0.40 and holds; env1: starts already open;
    # env2: grasp and peaks at 0.80 briefly, never held 1 s.
    for step in range(need + 3):
        frac = np.zeros(3)
        frac[1] = 0.40  # starts already open: predicate start_ok must reject this episode
        if step >= 2:
            frac[0] = 0.40
        frac[2] = 0.80 if 2 <= step < 6 else 0.0
        flags = {
            "ee_at_handle": np.array([True, True, True]),
            "grasp_acquired": np.array([True, True, True]),
        }
        tracker.update(frac, **flags)
    tracker.end_episodes([0, 1, 2])
    snap = tracker.snapshot()
    assert snap["episodes_completed"] == 3
    assert snap["successes_33"] == 1  # env1 started already open -> predicate start_ok false
    assert snap["success_rate_33"] == pytest.approx(1 / 3)
    assert snap["reached_75_episodes"] == 1
    assert snap["success_rate_75"] == pytest.approx(1 / 3)
    # Stage entry is monotonic by condition, not by the held-time success predicate: every env
    # reached pull_to_33pct (grasped) and hold_1s (fraction >= 33%) at some sample.
    assert snap["per_stage_reach_rate"]["pull_to_33pct"] == pytest.approx(1.0)
    assert snap["per_stage_reach_rate"]["hold_1s"] == pytest.approx(1.0)
    assert snap["stage_transition_counts"]["grasp_handle->pull_to_33pct"] == 3
    assert snap["open_threshold"] == 0.33 and snap["hold_time_s"] == 1.0

    # Episode counters reset; a second episode is tracked independently.
    tracker.update(np.array([0.0, 0.0, 0.0]), ee_at_handle=True, grasp_acquired=False)
    tracker.end_episodes([0])
    snap2 = tracker.snapshot()
    assert snap2["episodes_completed"] == 4
    assert snap2["successes_33"] == 1
    assert tracker.episode_steps[0] == 0 and tracker.stage_idx[0] == 0


def test_tracker_short_hold_and_subset_updates():
    tracker = _tracker(task="drawer", n=2)
    need = tracker.hold_steps_needed
    # env0 starts below threshold then holds only need-1 samples; env1 not updated (subset).
    tracker.update(np.array([0.0, 0.0]), ee_at_handle=True, grasp_acquired=True, env_ids=[0])
    for _step in range(need - 1):
        tracker.update(np.array([0.35, 0.0]), ee_at_handle=True, grasp_acquired=True, env_ids=[0])
    assert tracker.max_fraction[1] == 0.0
    tracker.end_episodes([0, 1])
    snap = tracker.snapshot()
    assert snap["episodes_completed"] == 1
    assert snap["successes_33"] == 0
    assert snap["max_held_s"] == pytest.approx((need - 1 - 1) * 0.05)

    # door machine requires unlatch before swing
    door = _tracker(task="door", n=1)
    for _ in range(3):
        door.update(np.array([0.9]), ee_at_handle=True, grasp_acquired=True, unlatched=False)
    assert door.stage_idx[0] == 2
    door.update(np.array([0.9]), ee_at_handle=True, grasp_acquired=True, unlatched=True)
    assert door.stage_idx[0] == 4


def test_staged_reset_hook_samples_and_defaults():
    machine = load_stage_machine("drawer")
    buf = StagedResetBuffer.from_teacher_yaml(task="drawer")
    hook = teacher_env.StagedResetHook(machine, buf, seed=3, snapshot_every=2)
    assert buf.capacity_per_stage == 100
    assert hook.decide_reset([0])[0][2] is None
    assert hook.resets_total == 1 and hook.default_reset_count == 1
    assert hook.default_reset_fraction == 1.0

    prev = np.array([0, 0], dtype=np.int64)
    cur = np.array([1, 0], dtype=np.int64)
    snaps = {
        i: teacher_env.snapshot_from_arrays(
            robot_root_state=[float(i)] * 13,
            robot_joint_pos=[0.0] * 18,
            robot_joint_vel=[0.0] * 18,
            cabinet_joint_pos=[0.1 * i] * 4,
            cabinet_joint_vel=[0.0] * 4,
        )
        for i in range(2)
    }
    added = hook.on_step(prev, cur, snaps, step_counter=0)
    assert added >= 1
    counts = hook.stage_counts()
    assert counts["grasp_handle"] >= 1
    assert counts["approach_handle"] >= 1  # periodic stage-0 snapshot
    # With snapshots present the decisions should use them, not default reset.
    decisions = hook.decide_reset([0, 1])
    assert len(decisions) == 2
    snapped = sum(1 for d in decisions if isinstance(d[2], dict))
    assert snapped >= 1
    assert hook.default_reset_count == 1 + (2 - snapped)
    assert hook.resets_total == 3

    # Builder produces a JSON-serialisable schema with the required keys.
    payload = build_metrics_payload(
        status="DRY_RUN",
        task="drawer",
        iteration=2,
        total_iterations=4,
        wall_clock_s=1.5,
        iterations_per_sec=1.0,
        tracker_snapshot=_tracker(n=1).snapshot(),
        buffer_stage_counts=counts,
        default_reset_count=1,
        resets_total=3,
        reward_weights_ready=False,
        leg_models=None,
        checkpoint_dir=None,
    )
    assert payload["schema"] == "cerberus.articulated_open_teacher.metrics/1"
    assert payload["stage_resets"]["default_reset_fraction"] == pytest.approx(1 / 3)
    assert "success_rate_33" in payload and "success_rate_75" in payload
    assert "per_stage_reach_rate" in payload


def test_reward_weight_sum_detects_zero_reward_env():
    class _Cfg:
        def __init__(self, weight):
            self.weight = weight

    class _Mgr:
        def __init__(self, weights):
            self._term_cfgs = [_Cfg(w) for w in weights]

    assert teacher_env.reward_weight_sum(_Mgr([0.0, 0.0])) == 0.0
    assert teacher_env.reward_weight_sum(_Mgr([0.0, -0.5, 1.5])) == pytest.approx(2.0)
    assert teacher_env.reward_weight_sum(object()) == 0.0


def test_reward_weights_placeholders_detection():
    # committed teacher.yaml now carries numeric first-pass INFERRED weights
    assert teacher_env.reward_weights_placeholders() == []
    placeholder_cfg = {
        "tasks": {
            "drawer": {
                "skill": "articulated_open",
                "variant": "drawer",
                "stages": [
                    {
                        "name": "a",
                        "description": "d",
                        "entry_condition": "always",
                        "reward_weights": {"x": "TODO_TUNE"},
                    }
                ],
            }
        }
    }
    assert teacher_env.reward_weights_placeholders(placeholder_cfg) == ["drawer.a.x"]
    numeric = {
        "tasks": {
            "drawer": {
                "skill": "articulated_open",
                "variant": "drawer",
                "stages": [
                    {
                        "name": "approach",
                        "description": "d",
                        "entry_condition": "always",
                        "reward_weights": {"x": 1.0},
                    }
                ],
            }
        }
    }
    assert teacher_env.reward_weights_placeholders(numeric) == []


def test_static_bug_class_checks():
    """Guard the two Box A failure classes: no action_space.shape[0], Lab-compatible cfg names."""
    from pathlib import Path

    root = Path(env_cfg.__file__).resolve().parents[4]
    for rel in (
        "policy/manipulation/skills/articulated_open/env_cfg.py",
        "policy/manipulation/skills/articulated_open/teacher_env.py",
        "scripts/train_articulated_open_teacher.py",
    ):
        text = (root / rel).read_text(encoding="utf-8")
        assert "action_space.shape[0]" not in text, rel
    # success term now mirrors the predicate start condition
    text = Path(env_cfg.__file__).read_text(encoding="utf-8")
    assert "_seen_start" in text and "_start_ok" in text
