"""Torch-dependent smoke test for the ported policy/estimator keys.

Skipped on the CPU-only laptop (no torch / rsl-rl-lib / isaaclab_tasks installed). On the GPU
box it verifies the ported modules' state_dict key names match the JEPLO-derived plan.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("rsl_rl")
pytest.importorskip("isaaclab_tasks")  # importing policy.locomotion registers Isaac Lab tasks


def test_ported_modules_state_dict_keys():
    from policy.locomotion.jeplo_layout.layout_spec import (
        arm_aware_layout,
        jeplo_v1_layout,
    )
    from policy.locomotion.plugins.jeplo_lab3.rl import checkpoint_io
    from policy.locomotion.plugins.jeplo_lab3.rl.actor_critic_teacher_cts import (
        ActorCriticTeacherCTS,
    )

    layout = jeplo_v1_layout()
    policy = ActorCriticTeacherCTS(num_actions=12, layout=layout, jepa_feature_dim=512)
    expected = checkpoint_io.expected_jeplo_policy_shapes(
        actor_input_dim=layout.teacher_actor_input_dim,
        critic_input_dim=layout.critic_input_dim,
        proprio_hist_dim=layout.proprio_hist_dim,
        height_scan_dim=layout.height_scan_dim,
        priv_dim=layout.priv_dim,
        jepa_feature_dim=layout.jepa_feature_dim,
        num_actions=12,
    )
    report = checkpoint_io.validate_state_dict(policy.state_dict(), expected)
    assert report["ok"], report

    expanded = arm_aware_layout()
    policy_v2 = ActorCriticTeacherCTS(num_actions=12, layout=expanded, jepa_feature_dim=512)
    expected_v2 = checkpoint_io.expected_jeplo_policy_shapes(
        actor_input_dim=expanded.teacher_actor_input_dim,
        critic_input_dim=expanded.critic_input_dim,
        proprio_hist_dim=expanded.proprio_hist_dim,
        height_scan_dim=expanded.height_scan_dim,
        priv_dim=expanded.priv_dim,
        jepa_feature_dim=expanded.jepa_feature_dim,
        num_actions=12,
    )
    report_v2 = checkpoint_io.validate_state_dict(policy_v2.state_dict(), expected_v2)
    assert report_v2["ok"], report_v2
