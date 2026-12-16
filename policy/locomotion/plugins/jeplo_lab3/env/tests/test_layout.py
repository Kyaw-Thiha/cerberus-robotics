"""CPU tests for the pure-python ObservationLayout (env/layout.py)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

_ENV = Path(__file__).resolve().parent.parent


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


layout_mod = _load("_jenv_layout_for_test", _ENV / "layout.py")
jn_mod = _load("_jenv_joint_names_for_test", _ENV / "joint_names.py")


def test_arm_aware_layout_dimensions_and_slices():
    layout = layout_mod.ARM_AWARE_V2_LAYOUT
    assert layout.frame_dim == 62
    assert layout.history_length == 10
    assert layout.proprio_history_dim == 620
    assert layout.height_scan_dim == 300
    assert layout.privileged.dim == 67
    assert layout.critic_proprio.dim == 62
    assert layout.observation_space == 1049
    for term in (
        *layout.frame.terms,
        *layout.privileged.terms,
        *layout.critic_proprio.terms,
        *layout.top_level_terms(),
    ):
        assert term.stop > term.start
    # top-level blocks contiguous 0..1049
    assert layout.proprio_history_slice == slice(0, 620)
    assert layout.height_scan_slice == slice(620, 920)
    assert layout.privileged_slice == slice(920, 987)
    assert layout.critic_proprio_slice == slice(987, 1049)
    # frame terms contiguous and arm blocks at expected offsets
    assert [t.name for t in layout.frame.terms] == [
        "base_ang_vel",
        "projected_gravity",
        "velocity_commands",
        "leg_joint_pos",
        "leg_joint_vel",
        "previous_actions",
        "arm_joint_pos",
        "arm_joint_vel",
        "dcpc",
    ]
    assert layout.frame.term_slice("arm_joint_pos") == slice(45, 51)
    assert layout.frame.term_slice("arm_joint_vel") == slice(51, 57)
    assert layout.frame.term_slice("dcpc") == slice(57, 62)


def test_flat_v1_layout_matches_jeplo_845():
    layout = layout_mod.FLAT_V1_LAYOUT
    assert layout.frame_dim == 45
    assert layout.proprio_history_dim == 450
    assert layout.privileged.dim == 50
    assert layout.critic_proprio.dim == 45
    assert layout.observation_space == 845
    assert layout.height_scan_slice == slice(450, 750)
    assert layout.privileged_slice == slice(750, 800)
    assert layout.critic_proprio_slice == slice(800, 845)
    assert not [t for t in layout.frame.terms if t.name.startswith("arm")]


def test_arm_columns_identified_by_name():
    frame = layout_mod.ARM_AWARE_V2_LAYOUT.frame
    # joints by name in canonical order
    assert frame.column_names_of("arm_joint_pos") == tuple(f"arm_joint_pos.{n}" for n in layout_mod.ARM_JOINT_NAMES)
    for i, joint in enumerate(layout_mod.ARM_JOINT_NAMES):
        assert frame.column_slice(f"arm_joint_pos.{joint}") == slice(45 + i, 46 + i)
        assert frame.column_slice(f"arm_joint_vel.{joint}") == slice(51 + i, 52 + i)
    for i, col in enumerate(layout_mod.DCPC_COLUMN_NAMES):
        assert frame.column_slice(col) == slice(57 + i, 58 + i)
    assert frame.column_slice("arm_joint_pos.joint3") == slice(47, 48)
    assert frame.column_slice("dcpc.yoshikawa_manipulability") == slice(61, 62)
    with pytest.raises(KeyError):
        frame.column_slice("arm_joint_pos.joint7")
    # every column slice partitions 0..62 exactly
    sl = [frame.column_slice(name) for name in frame.column_names]
    assert len(sl) == 62
    assert [s.start for s in sl] == list(range(62))
    assert all(s.stop == s.start + 1 for s in sl)


def test_leg_and_body_names_match_joint_names_module():
    assert layout_mod.POLICY_JOINT_NAMES == jn_mod.POLICY_JOINT_NAMES
    assert layout_mod.ARM_JOINT_NAMES == jn_mod.ARM_JOINT_NAMES
    assert layout_mod.CONTACT_BODY_NAMES == jn_mod.JEPLO_CONTACT_BODY_NAMES


def test_privileged_and_critic_arm_additions():
    layout = layout_mod.ARM_AWARE_V2_LAYOUT
    priv = layout.privileged
    assert priv.dim == 67
    assert priv.term_slice("contact_forces") == slice(13, 32)  # 3+4+4+2 = 13 start, 19 wide
    assert priv.term_slice("arm_joint_pos") == slice(50, 56)
    assert priv.term_slice("arm_joint_vel") == slice(56, 62)
    assert priv.term_slice("dcpc") == slice(62, 67)
    # critic proprio is exactly the 62-D frame layout
    assert layout.critic_proprio == layout.frame
    assert layout.critic_proprio.term_slice("arm_joint_pos") == slice(45, 51)


def test_legacy_ranges_dict():
    same = layout_mod.ARM_AWARE_V2_LAYOUT.legacy_ranges()
    assert same["obs_proprio_hist_range"] == (0, 620)
    assert same["obs_height_scan_range"] == (620, 920)
    assert same["obs_priv_range"] == (920, 987)
    assert same["obs_critic_proprio_range"] == (987, 1049)


def test_contiguity_validation_rejects_bad_layouts():
    FrameTerm = layout_mod.FrameTerm
    FrameLayout = layout_mod.FrameLayout
    ObservationLayout = layout_mod.ObservationLayout
    with pytest.raises(ValueError):
        FrameLayout((FrameTerm("a", 0, 2), FrameTerm("b", 3, 5)), ("x", "y", "z", "q", "r"))
    with pytest.raises(ValueError):
        FrameLayout((FrameTerm("a", 0, 0),), ())
    with pytest.raises(ValueError):
        FrameLayout((FrameTerm("a", 0, 2),), ("x", "x"))
    with pytest.raises(ValueError):
        FrameTerm("a", 2, 2)
    frame = FrameLayout((FrameTerm("a", 0, 2),), ("x", "y"))
    with pytest.raises(ValueError):
        ObservationLayout("bad", False, frame, 0, 1, frame, frame)


def test_layout_for_selector():
    assert layout_mod.layout_for(False) is layout_mod.FLAT_V1_LAYOUT
    assert layout_mod.layout_for(True) is layout_mod.ARM_AWARE_V2_LAYOUT
    assert layout_mod.FRAME_DIM == 62 and layout_mod.HISTORY_LENGTH == 10
    assert layout_mod.ARM_POS_SLICE == slice(45, 51)
    assert layout_mod.ARM_VEL_SLICE == slice(51, 57)
    assert layout_mod.DCPC_SLICE == slice(57, 62)
