"""Pure-python/numpy tests for the whole-body 77-D frame observation layout."""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import numpy as np

PKG_DIR = Path(__file__).resolve().parents[1]


def _load_pkg():
    name = "_wb_layout_pkg"
    if name not in sys.modules:
        pkg = types.ModuleType(name)
        pkg.__path__ = [str(PKG_DIR)]
        sys.modules[name] = pkg
        for sub in ("layout_spec", "whole_body_layout"):
            spec = importlib.util.spec_from_file_location(f"{name}.{sub}", PKG_DIR / f"{sub}.py")
            mod = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = mod
            spec.loader.exec_module(mod)
    return sys.modules[f"{name}.layout_spec"], sys.modules[f"{name}.whole_body_layout"]


ls, wl = _load_pkg()


def test_dimensions_and_ranges():
    layout = wl.joint_body_layout()
    assert layout.frame_dim == 77
    assert layout.proprio_hist_dim == 770
    assert layout.priv_dim == 89
    assert layout.critic_proprio_dim == 77
    assert layout.total_obs_dim == 1236
    assert layout.observation_space == 1236
    assert layout.obs_proprio_hist_range == (0, 770)
    assert layout.obs_height_scan_range == (770, 1070)
    assert layout.obs_priv_range == (1070, 1159)
    assert layout.obs_critic_proprio_range == (1159, 1236)
    assert layout.obs_curr_proprio_range == (0, 77)
    assert layout.teacher_actor_input_dim == 269
    assert layout.estimator_prop_hist_dim == 620
    layout.check_consistency()


def test_frame_and_priv_slices():
    layout = wl.joint_body_layout()
    fs = layout.frame_slices
    assert fs["base_proprio"] == slice(0, 45)
    assert fs["arm_extra"] == slice(45, 62)
    assert fs["hand_pos_err"] == slice(62, 65)
    assert fs["hand_rot_err"] == slice(65, 71)
    assert fs["arm_prev_actions"] == slice(71, 77)
    assert fs["hand"] == slice(62, 77)
    ps = layout.priv_slices
    assert ps["base_priv"] == slice(0, 50)
    assert ps["arm_extra"] == slice(50, 67)
    assert ps["arm_contact_forces"] == slice(67, 69)
    assert ps["hand"] == slice(69, 84)
    assert ps["payload_mass"] == slice(84, 85)
    assert ps["hand_force"] == slice(85, 88)
    assert ps["mode"] == slice(88, 89)


def test_first_62_columns_keep_v21_tags():
    old = ls.arm_aware_layout()
    new = wl.joint_body_layout()
    old_frames = old.proprio_history_columns().columns
    new_frames = new.proprio_history_columns().columns
    for frame in range(10):
        assert new_frames[frame * 77 : frame * 77 + 62] == old_frames[frame * 62 : (frame + 1) * 62]
    assert new.privileged_columns().columns[:69] == old.privileged_columns().columns
    assert new.critic_proprio_columns().columns[:62] == old.critic_proprio_columns().columns
    assert new.estimator_prop_hist_columns().columns == old.estimator_prop_hist_columns().columns
    assert new.proprio_history_columns().dim == 770
    assert new.privileged_columns().dim == 89
    assert new.critic_input_columns().dim == 1236
    assert new.actor_input_columns().dim == 269


def test_build_hand_block_concatenates_numpy():
    pos = np.zeros((4, 3))
    rot = np.zeros((4, 6))
    act = np.ones((4, 6))
    block = wl.build_hand_block(pos, rot, act)
    assert block.shape == (4, 15)
    assert np.all(block[:, 9:] == 1.0)
