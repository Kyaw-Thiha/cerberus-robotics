"""The embodiment contract: every run's identity block must be the canonical Go2 + ARX5.

Session 7 rendered a robot whose arm was missing and whose legs floated away, and no test noticed.
These tests pin the canonical robot (bodies, joints, order, limits, gains, mass, mount transform) and
prove that a single perturbed field is refused.  The runtime half of the contract
(``test_data/go2_arx5_identity.json``) is recorded by ``scripts/host/identity_probe.py`` on a GPU host;
when it is absent the runtime-order checks are skipped, but the asset contract still runs.
"""

from __future__ import annotations

import copy
import json

import pytest

from common.cerberus_description import go2_arx5_spec as spec
from common.cerberus_description import identity as ident


def canonical_identity() -> dict:
    """A runtime identity that reproduces the committed contract exactly (what a canonical run logs)."""
    contract = ident.canonical_runtime_contract()
    runtime = ident.load_canonical_runtime() or {}
    bodies = list(runtime.get("bodies", {}).get("names") or ident.ASSET_BODY_ORDER)
    joints = list(runtime.get("joints", {}).get("names") or spec.GO2_ARX5_EMBODIMENT.joint_names)
    gains = dict(runtime.get("gains") or {
        name: {"stiffness": g.stiffness, "damping": g.damping, "effort_limit": g.effort_limit}
        for name, g in spec.ARX5_ACTUATOR_GAINS.items()
    })
    limits = runtime.get("joints", {}).get("pos_limits")
    if not limits:
        limits = [[-10.0, 10.0] for _ in joints]
        for name, (lo, hi) in spec.ARX5_JOINT_LIMITS_RAD.items():
            limits[joints.index(name)] = [lo, hi]
        for name, finger in spec.ARX5_FINGER_SPECS.items():
            limits[joints.index(name)] = [finger.lower_m, finger.upper_m]
    mount = contract["mount"]
    return ident.build_identity(
        body_names=bodies,
        joint_names=joints,
        joint_pos_limits=limits,
        total_mass_kg=contract["total_mass_kg"],
        spawn_xyz=runtime.get("spawn_xyz") or [0.0, 0.0, 0.4],
        mount_local_xyz=runtime.get("mount", {}).get("local_xyz") or mount["xyz_m"],
        mount_local_quat_wxyz=runtime.get("mount", {}).get("local_quat_wxyz") or [1.0, 0.0, 0.0, 0.0],
        gains=gains,
        usd_sha256=contract["usd_sha256"],
    )


def test_canonical_asset_contract():
    contract = ident.canonical_contract()
    assert contract["embodiment"] == "go2_arx5"
    assert len(contract["bodies"]["asset_order"]) == 27
    assert len(set(contract["bodies"]["asset_order"])) == 27
    # The 19-body runtime list the session 7 replay wrote transforms for was a symptom of the bug; the
    # canonical asset has 27 rigid bodies and the required subset (23) covers every leg and arm link.
    assert len(contract["bodies"]["required_runtime"]) == 23
    assert contract["bodies"]["arm_links"][0] == "base_link"
    assert contract["bodies"]["arm_links"][-1] == "eef_link"
    assert len(contract["joints"]["names"]) == 20
    assert contract["joints"]["names"][:12] == list(spec.GO2_LEG_JOINTS)
    assert contract["mount"]["xyz_m"] == [0.0, 0.0, 0.07]
    assert contract["mount"]["rpy_deg"] == [0.0, 0.0, 0.0]
    assert contract["asset_mass_kg"] == pytest.approx(18.472277661669068, abs=1e-9)
    assert contract["total_mass_kg"] == pytest.approx(20.096014512586407, abs=1e-9)
    assert contract["joints"]["stowed"] == dict(spec.ARX5_STOWED_JOINT_POS)


def test_canonical_identity_has_no_problems():
    problems = ident.identity_problems(canonical_identity())
    assert problems == [], problems


def test_missing_identity_is_refused():
    assert ident.identity_problems(None) == ["identity block missing from the run json"]
    assert ident.identity_problems({}) == ["identity block missing from the run json"]


@pytest.mark.parametrize(
    ("mutate", "needle"),
    [
        (lambda a: a["bodies"]["names"].remove("link3"), "missing bodies"),
        (lambda a: a["bodies"]["names"].append("impostor_link"), "not in the canonical asset"),
        (lambda a: a["bodies"].__setitem__("count", 3), "body count"),
        (lambda a: a["joints"]["names"].remove("joint6"), "joint set differs"),
        (lambda a: a["joints"]["pos_limits"].__setitem__(a["joints"]["names"].index("joint1"), [0.0, 0.1]),
         "joint1 limits"),
        (lambda a: a.__setitem__("total_mass_kg", 17.0), "total mass"),
        (lambda a: a["mount"].__setitem__("local_xyz", [0.0, 0.0, 0.2]), "arm mount xyz"),
        (lambda a: a.__setitem__("usd_sha256", "0" * 64), "USD hash"),
        (lambda a: a["gains"]["joint2"].__setitem__("stiffness", 999.0), "joint2 stiffness"),
    ],
)
def test_one_perturbed_field_is_refused(mutate, needle):
    block = copy.deepcopy(canonical_identity())
    mutate(block)
    problems = ident.identity_problems(block)
    assert any(needle in problem for problem in problems), problems


def test_arm_mount_rotation_is_checked_when_recorded():
    """The fused ARX5 base link is rolled by design; the recorded quaternion pins that roll."""
    block = canonical_identity()
    canonical = ident.canonical_runtime_contract()
    canonical["mount"] = {**canonical["mount"], "canonical_local_quat_wxyz": [0.7071068, 0.7071068, 0.0, 0.0]}
    block["mount"]["local_quat_wxyz"] = [0.7071068, 0.7071068, 0.0, 0.0]
    assert ident.identity_problems(block, canonical) == []
    block["mount"]["local_quat_wxyz"] = [1.0, 0.0, 0.0, 0.0]
    problems = ident.identity_problems(block, canonical)
    assert any("arm mount rotation" in problem for problem in problems), problems


def test_committed_runtime_identity_is_consistent_when_present():
    runtime = ident.load_canonical_runtime()
    if runtime is None:
        pytest.skip("no runtime identity recorded yet (scripts/host/identity_probe.py --write-canonical)")
    block = copy.deepcopy(runtime)
    block["checks"] = {"joint_order_ok": True}
    problems = ident.identity_problems(block, ident.canonical_runtime_contract())
    assert problems == [], problems


def test_caption_names_the_embodiment_config():
    text = ident.caption({"config_git_hash": "abc1234"})
    assert text == "Go2 + ARX5 (embodiment config abc1234)"


def test_identity_block_is_json_serialisable(tmp_path):
    block = canonical_identity()
    ident.write_identity(tmp_path / "identity.json", block)
    loaded = json.loads((tmp_path / "identity.json").read_text())
    assert loaded["schema"] == ident.IDENTITY_SCHEMA
    assert loaded["bodies"]["count"] == len(loaded["bodies"]["names"])
