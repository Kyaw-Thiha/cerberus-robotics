"""Guard against WXYZ identity literals written into Lab 3.0 XYZW root poses (task jdeploy4 item 11)."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

BAD_IDENTITY = "1.0, 0.0, 0.0, 0.0"
GOOD_IDENTITY = "0.0, 0.0, 0.0, 1.0"


def _text(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def test_scene_root_pose_writes_use_lab_xyzw_identity():
    for rel in ("scripts/scene_arm_grasp.py", "scripts/scene_pick_place.py"):
        text = _text(rel)
        assert BAD_IDENTITY not in text, f"{rel}: WXYZ identity literal found in an XYZW root-pose write"
        assert GOOD_IDENTITY in text, f"{rel}: expected XYZW identity (0,0,0,1) pose write"


def test_pick_place_has_both_identity_pose_writes_fixed():
    text = _text("scripts/scene_pick_place.py")
    assert text.count(GOOD_IDENTITY) >= 2
    assert "surface.top_z + 0.03, 0.0, 0.0, 0.0, 1.0" in text
    assert "tcp[2] - 0.02, 0.0, 0.0, 0.0, 1.0" in text


def test_arena_mimic_cube_z_override_uses_xyzw_identity():
    text = _text("scripts/arena_mimic_go2_arx5.py")
    assert BAD_IDENTITY not in text
    assert "args.cube_z_override, 0.0, 0.0, 0.0, 1.0" in text


def test_drop_test_fallback_sets_qw_not_qx():
    text = _text("common/cerberus_worlds/physics/drop_test.py")
    assert "pose[0, 3] = 1.0" not in text
    assert "pose[0, 6] = 1.0" in text
