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
    assert layout.privileged.dim == 69
    assert layout.critic_proprio.dim == 62
    assert layout.observation_space == 1051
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
    assert layout.privileged_slice == slice(920, 989)
    assert layout.critic_proprio_slice == slice(989, 1051)
    # frame terms contiguous and arm blocks at expected offsets
    assert [t.name for t in layout.frame.terms] == [
        "base_ang_vel",
        "projected_gravity",
        "cmd_lin_vel",
        "cmd_ang_vel",
        "leg_joint_pos",
        "leg_joint_vel",
        "prev_actions",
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
    assert priv.dim == 69
    assert priv.term_slice("contact_forces") == slice(13, 32)  # 3+4+4+2 = 13 start, 19 wide
    assert priv.term_slice("arm_joint_pos") == slice(50, 56)
    assert priv.term_slice("arm_joint_vel") == slice(56, 62)
    assert priv.term_slice("dcpc") == slice(62, 67)
    assert priv.term_slice("arm_contact_forces") == slice(67, 69)
    # critic proprio is exactly the 62-D frame layout
    assert layout.critic_proprio == layout.frame
    assert layout.critic_proprio.term_slice("arm_joint_pos") == slice(45, 51)


def test_legacy_ranges_dict():
    same = layout_mod.ARM_AWARE_V2_LAYOUT.legacy_ranges()
    assert same["obs_proprio_hist_range"] == (0, 620)
    assert same["obs_height_scan_range"] == (620, 920)
    assert same["obs_priv_range"] == (920, 989)
    assert same["obs_critic_proprio_range"] == (989, 1051)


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


def test_env_layout_is_adapter_over_layout_spec():
    """Single source: every dim/offset/term width/name equals jeplo_layout.layout_spec."""
    import ast

    spec_path = _ENV.parents[2] / "jeplo_layout" / "layout_spec.py"
    src = (_ENV / "layout.py").read_text(encoding="utf-8")
    assert "from policy.locomotion.jeplo_layout import layout_spec" in src
    tree = ast.parse(src)
    imported = [n for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))]
    assert imported, "env/layout.py must import layout_spec"
    spec = _load("_jenv_layout_spec_single_source", spec_path)
    layout_mod = _load("_jenv_layout_adapter_under_test", _ENV / "layout.py")

    for arm_aware, adapter, spec_layout in (
        (False, layout_mod.FLAT_V1_LAYOUT, spec.jeplo_v1_layout()),
        (True, layout_mod.ARM_AWARE_V2_LAYOUT, spec.arm_aware_layout()),
    ):
        assert type(adapter.spec).__name__ == "ObservationLayout"
        assert adapter.spec.to_dict() == spec_layout.to_dict()
        assert adapter.arm_aware is arm_aware is spec_layout.arm_aware
        assert adapter.history_length == spec_layout.history_length
        assert adapter.height_scan_dim == spec_layout.height_scan_dim
        # dims
        assert adapter.frame_dim == spec_layout.frame_dim == spec_layout.obs_proprio_dim
        assert adapter.proprio_history_dim == spec_layout.proprio_hist_dim == spec_layout.obs_proprio_hist_dim
        assert adapter.privileged.dim == spec_layout.priv_dim == spec_layout.obs_priv_dim
        assert adapter.critic_proprio.dim == spec_layout.critic_proprio_dim == spec_layout.obs_critic_proprio_dim
        assert adapter.observation_space == spec_layout.observation_space == spec_layout.total_obs_dim
        # ranges
        assert adapter.legacy_ranges() == {
            "obs_proprio_hist_range": spec_layout.obs_proprio_hist_range,
            "obs_height_scan_range": spec_layout.obs_height_scan_range,
            "obs_priv_range": spec_layout.obs_priv_range,
            "obs_critic_proprio_range": spec_layout.obs_critic_proprio_range,
        }
        assert (
            adapter.proprio_history_slice.start,
            adapter.proprio_history_slice.stop,
        ) == spec_layout.obs_proprio_hist_range
        assert (
            adapter.height_scan_slice.start,
            adapter.height_scan_slice.stop,
        ) == spec_layout.obs_height_scan_range
        assert (adapter.privileged_slice.start, adapter.privileged_slice.stop) == spec_layout.obs_priv_range
        assert (
            adapter.critic_proprio_slice.start,
            adapter.critic_proprio_slice.stop,
        ) == spec_layout.obs_critic_proprio_range
        # top-level terms names/offsets/widths
        blocks = [(t.name, t.start, t.stop, t.dim) for t in adapter.top_level_terms()]
        assert blocks == [
            ("proprio_history", 0, spec_layout.obs_proprio_hist_range[1], spec_layout.proprio_hist_dim),
            ("height_scan", *spec_layout.obs_height_scan_range, adapter.height_scan_dim),
            ("privileged", *spec_layout.obs_priv_range, spec_layout.priv_dim),
            ("critic_proprio", *spec_layout.obs_critic_proprio_range, spec_layout.critic_proprio_dim),
        ]
        # frame term names/widths in order equal spec terms
        expected_frame = spec.BASE_PROPRIO_TERMS + (spec.ARM_EXTRA_TERMS if arm_aware else ())
        assert [(t.name, t.dim) for t in adapter.frame.terms] == [(n, d) for n, d in expected_frame]
        expected_priv = spec.PRIV_TERMS + ((spec.ARM_EXTRA_TERMS + spec.ARM_PRIV_EXTRA_TERMS) if arm_aware else ())
        assert [(t.name, t.dim) for t in adapter.privileged.terms] == [(n, d) for n, d in expected_priv]
        assert [(t.name, t.dim) for t in adapter.critic_proprio.terms] == [
            (n, d) for n, d in expected_frame
        ]
        # column names one-per-dim, grouped by term width, and spec column tags have same widths
        for frame_layout, spec_cols in (
            (adapter.frame, spec_layout.current_proprio_columns()),
            (adapter.privileged, spec_layout.privileged_columns()),
            (adapter.critic_proprio, spec_layout.critic_proprio_columns()),
        ):
            assert frame_layout.dim == len(frame_layout.column_names) == spec_cols.dim
            assert [t.dim for t in frame_layout.terms] == [
                len(frame_layout.column_names_of(t.name)) for t in frame_layout.terms
            ]
            # every spec tag index appears exactly once per term
            by_term: dict[str, list[int]] = {}
            for tag in spec_cols.columns:
                term = tag[-2]
                idx = tag[-1]
                by_term.setdefault(term, []).append(idx)
            for term in frame_layout.terms:
                assert sorted(by_term[term.name]) == list(range(term.dim))
    # no JEPLO-derived import dependency in layout_spec (one-way: plugin -> core helper)
    spec_src = spec_path.read_text(encoding="utf-8")
    assert "plugins" not in spec_src.split("The target env port")[0] or "not" in spec_src
    assert "from policy.locomotion.plugins" not in spec_src
    assert "import policy.locomotion.plugins" not in spec_src


def test_layout_identical_in_both_arm_interfaces():
    a = layout_mod.layout_for_task(True, "ik")
    b = layout_mod.layout_for_task(True, "joint_targets")
    assert a is b is layout_mod.ARM_AWARE_V2_LAYOUT
    assert a.legacy_ranges() == b.legacy_ranges()
    assert [t.name for t in a.frame.terms] == [t.name for t in b.frame.terms]
    assert a.observation_space == b.observation_space == 1051
    flat_a = layout_mod.layout_for_task(False, "ik")
    flat_b = layout_mod.layout_for_task(False, "joint_targets")
    assert flat_a is flat_b is layout_mod.FLAT_V1_LAYOUT
    assert flat_a.observation_space == 845
    import pytest

    with pytest.raises(ValueError, match="arm_interface"):
        layout_mod.layout_for_task(True, "torque")


def test_privileged_cat_widths_match_layout_terms():
    """Static width check for the env `priv` cat: every component width = layout term dim (B1)."""
    env_src = (_ENV / "tasks/go2_loco_env.py").read_text(encoding="utf-8")
    # B1 regression guard: leg torque must be sliced by named leg joint ids (20-DoF fused robot)
    assert "applied_torque = _to_torch(robot.data.applied_torque)[:, self._leg_joint_ids_t]" in env_src
    assert "applied_torque.shape[1] != len(POLICY_JOINT_NAMES)" in env_src
    for arm_aware in (False, True):
        layout = layout_mod.FLAT_V1_LAYOUT if not arm_aware else layout_mod.ARM_AWARE_V2_LAYOUT
        priv = layout.block("privileged")
        # The 50-D JEPLO base privileged block in exact order.
        base_names = (
            "base_lin_vel",
            "foot_clearance",
            "feet_contact",
            "terrain_flat_one_hot",
            "contact_forces",
            "applied_torque",
            "stiffness",
            "damping",
            "physics_parameters",
            "delta_masses",
        )
        widths = [priv.term_slice(name).stop - priv.term_slice(name).start for name in base_names]
        assert widths == [3, 4, 4, 2, 19, 12, 1, 1, 3, 1]
        expected = list(widths)
        if arm_aware:
            arm_widths = [priv.term_slice(n).stop - priv.term_slice(n).start for n in ("arm_joint_pos", "arm_joint_vel", "dcpc")]
            assert arm_widths == [6, 6, 5]
            expected += arm_widths
            # S2 arm-body contact forces appended in the arm block of the privileged vector
            ac = priv.term_slice("arm_contact_forces")
            assert ac.stop - ac.start == 2
            expected += [2]
        assert sum(expected) == priv.dim == layout.spec.priv_dim
        # env priv cat comments list the same widths (static)
        assert "contact_forces * 0.01,  # 19" in env_src
        assert "applied_torque * 0.01,  # 12" in env_src


def test_leg_gains_write_actuator_tensors_only():
    """Static guard for B2: no articulation/sim stiffness writers; actuator tensor assignments only."""
    env_src = (_ENV / "tasks/go2_loco_env.py").read_text(encoding="utf-8")
    assert "def _write_leg_gains" in env_src
    # The sim writers must not be called anywhere in the env module.
    assert "write_joint_stiffness_to_sim_index" not in env_src
    assert "write_joint_damping_to_sim_index" not in env_src
    # Explicit actuator tensors are updated for the leg group.
    assert 'actuator = robot.actuators["base_legs"]' in env_src
    assert "actuator.stiffness[env_ids, :] = kp" in env_src
    assert "actuator.damping[env_ids, :] = kd" in env_src
    # Extras read the actuator model gains (not just sim data, which stays 0 for explicit groups).
    assert 'leg_actuator = self._robot.actuators["base_legs"]' in env_src
