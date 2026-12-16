"""CPU static tests for the arm-aware extension (no torch/isaaclab/gymnasium on the laptop)."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
import yaml

_ENV = Path(__file__).resolve().parent.parent
_REPO = Path(__file__).resolve().parents[6]
_YAML = _REPO / "policy/locomotion/tasks/arm_aware_v2/configs/arm_aware_v2.yaml"


def test_arm_aware_module_compiles_and_is_labelled_untested():
    path = _ENV / "tasks/go2_loco_arm_aware.py"
    src = path.read_text(encoding="utf-8")
    compile(src, str(path), "exec")
    assert "UNTESTED IN SIMULATOR" in src


def test_arm_aware_uses_lab_relative_dls_ik_action_cfg():
    src = (_ENV / "tasks/go2_loco_arm_aware.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    found = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            name = ast.unparse(node.func)
            if "DifferentialInverseKinematicsActionCfg" in name:
                found = True
                kws = {k.arg: ast.unparse(k.value) for k in node.keywords}
                assert "asset_name" in kws and "joint_names" in kws and "body_name" in kws
                assert "controller" in kws and "scale" in kws and "body_offset" in kws
                assert "use_relative_mode=True" in kws["controller"]
                assert 'ik_method="dls"' in kws["controller"] or "ik_method='dls'" in kws["controller"]
    assert found, "DifferentialInverseKinematicsActionCfg call not found"
    assert "ARM_AWARE_V2_LAYOUT" in src
    assert "resample_arm_goal" in src
    assert "arm_pose_goal_reset" in src and "arm_pose_goal_interval" in src
    assert "relative_pose_action" in src
    assert "geometric_jacobian" in src and "dcpc_message" in src
    assert "graded_manipulability_penalty" in src
    assert "manipulability_penalty_weight" in src
    assert "base_tilt_tolerance" in src or "tilt_cfg" in src


def test_arm_aware_reuses_v2_modules_and_yaml_key_names():
    src = (_ENV / "tasks/go2_loco_arm_aware.py").read_text(encoding="utf-8")
    for needle in (
        "policy.locomotion.tasks.arm_aware_v2",
        "torch_ops",
        "arm_joint_pos_scale",
        "arm_joint_vel_scale",
        "dcpc_scale",
        "reference_manipulability",
        "rho_critical",
        "rho_soft",
        "kappa",
        "lambda",
        "resample_interval_s",
        "npz_path",
    ):
        assert needle in src, needle
    cfg = yaml.safe_load(_YAML.read_text(encoding="utf-8"))
    assert {"arm_ik_scale", "arm_max_command_step_m", "arm_max_command_rot_rad"} <= set(cfg["action"])
    assert {"arm_joint_pos_scale", "arm_joint_vel_scale", "dcpc_scale", "arm_joint_names"} <= set(
        cfg["observation"]
    )
    assert {"manipulability_penalty_weight", "base_tilt_penalty_weight"} <= set(cfg["rewards"])
    assert {"rho_critical", "rho_soft", "kappa", "lambda"} <= set(cfg["hit"])
    assert {"npz_path", "resample_interval_s"} <= set(cfg["reachable_pose_set"])


def test_yaml_arm_joint_names_match_layout_order():
    import importlib.util
    import sys

    spec = importlib.util.spec_from_file_location("_jenv_layout_aw", _ENV / "layout.py")
    layout_mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = layout_mod
    spec.loader.exec_module(layout_mod)
    cfg = yaml.safe_load(_YAML.read_text(encoding="utf-8"))
    assert tuple(cfg["observation"]["arm_joint_names"]) == tuple(layout_mod.ARM_JOINT_NAMES)
    dcpc_expected = tuple(cfg["observation"]["dcpc_terms"])
    dcpc_layout = tuple(c.rsplit(".", 1)[-1] for c in layout_mod.DCPC_COLUMN_NAMES)
    assert dcpc_layout == dcpc_expected


def test_base_env_cfg_and_env_use_layout_as_single_source():
    cfg_src = (_ENV / "tasks/go2_loco_env_cfg.py").read_text(encoding="utf-8")
    env_src = (_ENV / "tasks/go2_loco_env.py").read_text(encoding="utf-8")
    assert "from ..layout import layout_for_task" in cfg_src
    assert "layout = layout_for_task(bool(self.arm_aware), str(self.arm_interface))" in cfg_src
    assert "layout.frame_dim" in cfg_src and "layout.observation_space" in cfg_src
    assert "layout_for(bool(getattr(self.cfg, \"arm_aware\", False)))" in env_src
    # layout.py itself must stay pure python (no torch/isaaclab/numpy)
    layout_src = (_ENV / "layout.py").read_text(encoding="utf-8")
    tree = ast.parse(layout_src)
    top_imports = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            top_imports += [a.name.split(".")[0] for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            top_imports.append(node.module.split(".")[0])
    # pure stdlib + the non-GPL layout_spec import only (no torch/isaaclab/numpy top imports)
    assert set(top_imports) <= {
        "__future__",
        "collections",
        "dataclasses",
        "importlib",
        "pathlib",
        "policy",
    }
    assert not (set(top_imports) & {"torch", "isaaclab", "numpy"})


def test_arm_aware_hooks_dimensions():
    import importlib.util
    import sys

    spec = importlib.util.spec_from_file_location("_jenv_layout_aw2", _ENV / "layout.py")
    layout_mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = layout_mod
    spec.loader.exec_module(layout_mod)
    arm_layout = layout_mod.ARM_AWARE_V2_LAYOUT
    flat = layout_mod.FLAT_V1_LAYOUT
    assert arm_layout.frame_dim - flat.frame_dim == 17  # arm pos 6 + vel 6 + dcpc 5
    assert arm_layout.privileged.dim - flat.privileged.dim == 19  # 17 arm obs + 2 arm contact
    assert arm_layout.critic_proprio.dim - flat.critic_proprio.dim == 17
    assert arm_layout.observation_space == 1051
    src = (_ENV / "tasks/go2_loco_arm_aware.py").read_text(encoding="utf-8")
    assert "_arm_extra_dim = ARM_AWARE_V2_LAYOUT.frame_dim - layout_for(False).frame_dim" in src
    # all three hooks are overridden
    for hook in ("def _proprio_extra", "def _proprio_noise_extra", "def _privileged_extra"):
        assert hook in src
    assert "contact = (self._arm_contact_forces() * 0.01)" in src
    assert "assert self.observation_space == layout.observation_space" in src


def test_arm_aware_reward_weight_signs_and_disabled_tilt_default():
    cfg = yaml.safe_load(_YAML.read_text(encoding="utf-8"))
    assert cfg["base_tilt_tolerance"]["enabled"] is False
    assert cfg["rewards"]["manipulability_penalty_weight"] >= 0
    assert cfg["rewards"]["manipulability_penalty_target_fraction"] == pytest.approx(0.05)
    expected_weight = (
        cfg["rewards"]["manipulability_penalty_target_fraction"]
        * (2.0 + 1.0)
        / (cfg["hit"]["kappa"] * cfg["hit"]["lambda"])
    )
    assert cfg["rewards"]["manipulability_penalty_weight"] == pytest.approx(expected_weight, rel=1e-12)
    src = (_ENV / "tasks/go2_loco_arm_aware.py").read_text(encoding="utf-8")
    assert '"manipulability_penalty": -float(rew["manipulability_penalty_weight"])' in src
    assert 'tilt_cfg.get("enabled", False)' in src


def test_s5_all_non_leg_joints_reset_in_reset_idx():
    env_src = (_ENV / "tasks/go2_loco_env.py").read_text(encoding="utf-8")
    arm_src = (_ENV / "tasks/go2_loco_arm_aware.py").read_text(encoding="utf-8")
    assert "def _reset_non_leg_joints(self, env_ids" in env_src
    assert "self._non_leg_joint_ids_t" in env_src
    assert "write_joint_position_to_sim_index(" in env_src
    assert "write_joint_velocity_to_sim_index(" in env_src
    reset_block = env_src.split("def _reset_idx", 1)[1]
    assert "super()._reset_idx(env_ids)\n        self._reset_non_leg_joints(env_ids)" in reset_block
    # arm-aware reset only resets action state; base resets state for all non-leg joints (arm+gripper)
    arm_reset_block = arm_src.split("def _arm_reset", 1)[1].split("def ", 1)[0]
    assert "self._arm_action.reset(env_ids)" in arm_reset_block
    assert "write_joint_position_to_sim_index" not in arm_reset_block
    assert "_reset_non_leg_joints" in arm_reset_block


def test_s6_feet_pinned_by_name_with_preserve_order():
    env_src = (_ENV / "tasks/go2_loco_env.py").read_text(encoding="utf-8")
    jn_src = (_ENV / "joint_names.py").read_text(encoding="utf-8")
    assert 'FEET_NAMES: tuple[str, ...] = ("FL_foot", "FR_foot", "RL_foot", "RR_foot")' in jn_src
    assert "find_sensors(\n            list(FEET_NAMES), preserve_order=True" in env_src
    assert "find_bodies(\n            list(FEET_NAMES), preserve_order=True" in env_src
    assert "contact sensor feet order mismatch" in env_src
    assert "robot feet body order mismatch" in env_src
