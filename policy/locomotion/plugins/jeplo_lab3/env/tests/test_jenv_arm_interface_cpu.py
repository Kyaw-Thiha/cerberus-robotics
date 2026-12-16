"""CPU tests for the arm_interface variant (joint_targets): model-free checks + torch FK/DCPC."""

from __future__ import annotations

import ast
import importlib.util
import sys
from pathlib import Path

import pytest

_ENV = Path(__file__).resolve().parent.parent
_REPO = Path(__file__).resolve().parents[6]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_cfg_has_arm_interface_default_ik_and_static_action_terms():
    cfg_src = (_ENV / "tasks/go2_loco_env_cfg.py").read_text(encoding="utf-8")
    arm_src = (_ENV / "tasks/go2_loco_arm_aware.py").read_text(encoding="utf-8")
    tree = ast.parse(cfg_src)
    default = None
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "Go2LocoEnvCfg":
            for item in node.body:
                if isinstance(item, ast.AnnAssign) and getattr(item.target, "id", None) == "arm_interface":
                    default = ast.literal_eval(item.value)
    assert default == "ik"
    assert "layout_for_task" in cfg_src
    assert "JointPositionActionCfg(" in arm_src
    assert "joint_names=list(ARX5_ARM_JOINTS)" in arm_src
    assert "preserve_order=True" in arm_src
    assert "use_default_offset=False" in arm_src
    # joint target branch processes sampled arm_goal_q and uses FK for DCPC
    assert "targets = self.arm_goal_q.to(device=self.device, dtype=torch.float32)" in arm_src
    assert "self._arm_action.process_actions(targets)" in arm_src
    assert 'if self._arm_interface == "joint_targets":' in arm_src
    assert "goal_pos, _ = self._torch_ops.forward_kinematics(" in arm_src
    assert "INFERRED rule" in arm_src
    assert "class ArmAwareJointTargetsEnvCfg(ArmAwareEnvCfg):" in arm_src
    assert 'arm_interface: str = "joint_targets"' in arm_src


def test_dcpc_from_fk_equals_goal_minus_current_synthetic_pose():
    torch = pytest.importorskip("torch")
    # load arm_aware_v2 torch_ops by file path (no policy.locomotion package import needed)
    ops_path = _REPO / "policy/locomotion/tasks/arm_aware_v2/torch_ops.py"
    spec = importlib.util.spec_from_file_location("_jenv_v2_torch_ops", ops_path)
    ops = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = ops
    spec.loader.exec_module(ops)
    q_goal = torch.tensor([0.2, -0.1, 0.3, 0.1, -0.2, 0.4], dtype=torch.float64)
    q_cur = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float64)
    goal_pos, _ = ops.forward_kinematics(q_goal)
    cur_pos, _ = ops.forward_kinematics(q_cur)
    jac = ops.geometric_jacobian(q_cur)
    msg = ops.dcpc_message(goal_pos, cur_pos, jac)
    assert tuple(msg.shape) == (5,)
    delta = goal_pos - cur_pos
    assert torch.allclose(msg[:3], delta, atol=1e-12)
    assert torch.allclose(msg[3], torch.linalg.norm(delta), atol=1e-12)
    assert torch.allclose(msg[4], ops.yoshikawa_manipulability(jac), atol=1e-12)
    # explicitly: DCPC built from FK(commanded joints) vs FK(current joints) == goal - current
    assert torch.allclose(msg[:3], goal_pos - cur_pos)
    # batch version preserves leading env dim
    g_b = torch.stack([goal_pos, ops.forward_kinematics(q_goal * 0.5)[0]])
    c_b = torch.stack([cur_pos, cur_pos])
    j_b = jac.unsqueeze(0).repeat(2, 1, 1)
    m_b = ops.dcpc_message(g_b, c_b, j_b)
    assert tuple(m_b.shape) == (2, 5)
    assert torch.allclose(m_b[:, :3], g_b - c_b, atol=1e-12)
