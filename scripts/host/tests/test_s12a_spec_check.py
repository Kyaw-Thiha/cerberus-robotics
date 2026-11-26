"""Tests for the name-based observation/action contract check (session 12, track A)."""

from __future__ import annotations

import copy

from scripts.host.s12a_spec_check import AGREES, DIFFERS, UNVERIFIED, check

SPEC = {
    "obs_groups": {"policy": {"dim": 30, "terms": [
        {"name": "base_lin_vel", "dim": 3},
        {"name": "base_ang_vel", "dim": 3},
        {"name": "projected_gravity", "dim": 3},
        {"name": "velocity_commands", "dim": 3},
        {"name": "joint_pos", "dim": 12},
        {"name": "height_scan", "dim": 6},
    ]}},
    "action_dim": 12,
    "action_terms": {"joint_pos": {"scale": 0.25, "use_default_offset": True}},
    "joint_names_policy_order": ["FL_hip_joint", "FR_hip_joint"],
    "control": {"sim_dt_s": 0.005, "decimation": 4},
}

CONTRACT = {
    "observation": {"total_dim": 30, "terms": [
        {"name": "base_lin_vel", "dim": 3},
        {"name": "base_ang_vel", "dim": 3},
        {"name": "projected_gravity", "dim": 3},
        {"name": "velocity_commands", "dim": 3},
        {"name": "joint_pos", "dim": 12},
        {"name": "height_scan", "dim": 6},
    ]},
    "height_scan": {"grid": {"rows": 2, "cols": 3}, "convention_status": "unverified"},
    "action": {"dim": 12, "scale": 0.25, "use_default_offset": True},
    "joints": {"order": ["FL_hip_joint", "FR_hip_joint"]},
    "control": {"policy_rate_hz": 50},
}


def statuses(rows) -> dict[str, str]:
    return {row["check"]: row["status"] for row in rows}


def test_matching_spec_agrees_except_the_unverified_convention():
    rows = check(SPEC, CONTRACT)
    by_check = statuses(rows)
    assert by_check["observation total dimension"] == AGREES
    assert by_check["joint names in policy order"] == AGREES
    assert by_check["height-scan cell count"] == AGREES
    assert by_check["height-scan convention (sign/offset/row order)"] == UNVERIFIED
    assert all(v != DIFFERS for v in by_check.values()), by_check


def test_a_swapped_term_order_is_a_difference_not_a_shape_test():
    spec = copy.deepcopy(SPEC)
    terms = spec["obs_groups"]["policy"]["terms"]
    terms[0], terms[1] = terms[1], terms[0]
    by_check = statuses(check(spec, CONTRACT))
    assert by_check["observation term names in order"] == DIFFERS
    # the total dimension is identical: a shape-only check would have passed this
    assert by_check["observation total dimension"] == AGREES


def test_a_different_action_scale_is_reported():
    contract = copy.deepcopy(CONTRACT)
    contract["action"]["scale"] = 0.5
    assert statuses(check(SPEC, contract))["action scale"] == DIFFERS


def test_joint_order_by_name_not_position():
    contract = copy.deepcopy(CONTRACT)
    contract["joints"]["order"] = ["FR_hip_joint", "FL_hip_joint"]
    assert statuses(check(SPEC, contract))["joint names in policy order"] == DIFFERS
