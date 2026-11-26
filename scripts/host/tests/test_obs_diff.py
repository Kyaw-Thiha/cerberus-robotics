"""The observation diff that item 2 needs: same state, two dumps, one table.

The failure it exists for: a checkpoint walks in its training env and crawls in the pipeline. The usual causes show
up in a fixed order -- total dimension, term presence, term size, joint order, action scale -- so the tests pin each.
"""

from __future__ import annotations

import json

import obs_diff

JOINTS = ["FL_hip_joint", "FL_thigh_joint", "FL_calf_joint", "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
          "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint", "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint"]


def dump(terms: dict, *, source: str, obs_dim: int | None = None, names=None, scale=None, action_dim: int = 12):
    return {
        "source": source,
        "obs_dim": obs_dim if obs_dim is not None else sum(len(v) for v in terms.values()),
        "joint_names": names if names is not None else JOINTS,
        "action": {"dim": action_dim, "scale": scale if scale is not None else [0.25] * action_dim},
        "terms": [{"name": name, "size": len(values), "values": values} for name, values in terms.items()],
    }


def test_identical_dumps_pass():
    terms = {"base_lin_vel": [0.1, 0.0, 0.0], "joint_pos": [0.0] * 12, "height_scan": [0.4] * 25}
    report = obs_diff.diff(dump(terms, source="training"), dump(terms, source="pipeline"))
    assert report["passed"], report["problems"]
    assert report["terms_differing"] == []
    assert report["joint_order"]["match"]


def test_a_swapped_joint_order_is_named_with_its_first_index():
    swapped = list(JOINTS)
    swapped[0], swapped[3] = swapped[3], swapped[0]
    terms = {"joint_pos": [0.0] * 12}
    report = obs_diff.diff(dump(terms, source="training"), dump(terms, source="pipeline", names=swapped))
    assert not report["passed"]
    assert report["joint_order"]["match"] is False
    assert report["joint_order"]["first_mismatch"] == 0


def test_a_different_action_scale_is_a_problem():
    terms = {"joint_pos": [0.0] * 12}
    report = obs_diff.diff(dump(terms, source="training"),
                           dump(terms, source="pipeline", scale=[0.5] * 12))
    assert not report["passed"]
    assert any("action scale" in problem for problem in report["problems"])


def test_a_term_only_one_side_has_is_reported_not_ignored():
    a = dump({"joint_pos": [0.0] * 12, "height_scan": [0.4] * 25}, source="training")
    b = dump({"joint_pos": [0.0] * 12}, source="pipeline")
    report = obs_diff.diff(a, b)
    assert not report["passed"]
    assert any("height_scan" in problem for problem in report["problems"])
    assert report["obs_dim"] == [37, 12]


def test_a_value_difference_is_located():
    a = dump({"joint_pos": [0.0, 0.0, 0.0]}, source="training")
    b = dump({"joint_pos": [0.0, 0.5, 0.0]}, source="pipeline")
    report = obs_diff.diff(a, b)
    assert not report["passed"]
    row = report["terms"][0]
    assert row["first_diff_index"] == 1 and row["max_abs_diff"] == 0.5
    assert "values differ" == row["status"]


def test_cli_exit_codes(tmp_path):
    terms = {"joint_pos": [0.0] * 12}
    a = tmp_path / "a.json"
    b = tmp_path / "b.json"
    a.write_text(json.dumps(dump(terms, source="training")), encoding="utf-8")
    b.write_text(json.dumps(dump(terms, source="pipeline")), encoding="utf-8")
    assert obs_diff.main(["--a", str(a), "--b", str(b)]) == 0
    b.write_text(json.dumps(dump(terms, source="pipeline", names=list(reversed(JOINTS)))), encoding="utf-8")
    assert obs_diff.main(["--a", str(a), "--b", str(b)]) == 1
