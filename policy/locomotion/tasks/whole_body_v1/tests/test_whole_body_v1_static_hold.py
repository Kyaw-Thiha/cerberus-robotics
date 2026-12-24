"""Static-hold checks: balance, symmetry, arm torque finite difference, v3 pool hold rule."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

_TASK_DIR = Path(__file__).resolve().parents[1]
_REPO_ROOT = Path(__file__).resolve().parents[5]
_DT = torch.float64


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


sh = _load("_wbv1_static_hold_under_test", _TASK_DIR / "static_hold.py")


def _pool_sample(family: str, n: int, seed: int):
    path = _REPO_ROOT / "outputs/whole_body_v3/target_pool.npz"
    assert path.is_file(), f"v3 target pool missing: {path}"
    with np.load(path) as data:
        pos = torch.as_tensor(data[f"{family}_pos"], dtype=_DT)
        quat = torch.as_tensor(data[f"{family}_quat"], dtype=_DT)
        body = torch.as_tensor(data[f"{family}_body"], dtype=_DT)
        arm = torch.as_tensor(data[f"{family}_arm"], dtype=_DT)
    gen = torch.Generator().manual_seed(seed)
    idx = torch.randperm(pos.shape[0], generator=gen)[:n]
    return pos[idx], quat[idx], body[idx], arm[idx]


def test_weight_balances_for_feasible_stances():
    gen = torch.Generator().manual_seed(3)
    n = 64
    h = 0.30 + 0.10 * torch.rand((n,), generator=gen, dtype=_DT)
    roll = 0.3 * (2.0 * torch.rand((n,), generator=gen, dtype=_DT) - 1.0)
    pitch = 0.3 * (2.0 * torch.rand((n,), generator=gen, dtype=_DT) - 1.0)
    arm = 0.8 * (2.0 * torch.rand((n, 6), generator=gen, dtype=_DT) - 1.0)
    payload = torch.full((n,), 0.3, dtype=_DT)
    out = sh.static_hold(h, roll, pitch, arm, payload)
    assert bool(out["contact_feasible"].all())
    assert float(out["com_margin_m"].min()) > 0.02
    assert torch.allclose(out["contact_forces_n"].sum(dim=-1), out["weight_n"], rtol=1e-9, atol=1e-9)
    assert torch.allclose(out["contact_forces_n"].sum(dim=-1), out["total_mass_kg"] * 9.81, rtol=1e-9)
    assert bool((out["contact_forces_n"] >= -1e-9).all())
    assert float(out["contact_residual_n"].max()) < 1e-7
    # A payload far beyond the front feet puts the COM outside the support polygon.
    out_far = sh.static_hold(torch.tensor([0.38]), torch.tensor([0.0]), torch.tensor([0.0]), torch.zeros(1, 6), 80.0)
    assert float(out_far["com_margin_m"]) < 0.0
    assert not bool(out_far["contact_feasible"].any())


def test_level_stance_is_left_right_symmetric():
    out = sh.static_hold(torch.tensor([0.38]), torch.tensor([0.0]), torch.tensor([0.0]), torch.zeros(1, 6), 0.0)
    torques = out["leg_torque_nm"][0]  # FL, FR, RL, RR
    forces = out["contact_forces_n"][0]
    assert abs(float(out["com_m"][0, 1])) < 1e-4
    assert abs(float(torques[0, 0]) + float(torques[1, 0])) < 2e-2
    assert abs(float(torques[2, 0]) + float(torques[3, 0])) < 2e-2
    for joint in (1, 2):
        assert abs(float(torques[0, joint] - torques[1, joint])) < 2e-2
        assert abs(float(torques[2, joint] - torques[3, joint])) < 2e-2
    assert abs(float(forces[0] - forces[1])) < 0.05
    assert abs(float(forces[2] - forces[3])) < 0.05
    assert float(out["com_margin_m"][0]) > 0.1


def test_arm_torques_match_potential_energy_finite_difference():
    h = torch.tensor([0.31], dtype=_DT)
    roll = torch.tensor([0.18], dtype=_DT)
    pitch = torch.tensor([-0.22], dtype=_DT)
    arm = torch.tensor([[0.3, 1.2, 0.8, 0.2, -0.4, 0.5]], dtype=_DT)
    payload = 0.3
    analytic = sh.static_hold(h, roll, pitch, arm, payload)["arm_torque_nm"]
    eps = 1e-6
    fd = []
    for j in range(6):
        plus = arm.clone()
        minus = arm.clone()
        plus[0, j] += eps
        minus[0, j] -= eps
        du = sh.potential_energy(h, roll, pitch, plus, payload) - sh.potential_energy(h, roll, pitch, minus, payload)
        fd.append(du / (2.0 * eps))
    fd = torch.stack(fd, dim=-1)
    assert torch.allclose(analytic, fd, atol=1e-4, rtol=1e-5)


def test_low_pool_targets_pass_hold_rule():
    pos, quat, body, arm = _pool_sample("low", 500, seed=11)
    assert pos.shape == (500, 3) and arm.shape == (500, 6)
    assert bool(torch.isfinite(pos).all() and torch.isfinite(quat).all())
    out = sh.hold_pass_payloads(body[:, 0], body[:, 1], body[:, 2], arm, base_xy=body[:, 3:5])
    assert bool(out["pass"].all()), f"{int((~out['pass']).sum())} of 500 low targets fail the hold rule"


def test_floor_pool_targets_pass_hold_rule_and_keep_gripper_off_floor():
    pos, quat, body, arm = _pool_sample("floor", 500, seed=13)
    assert pos.shape == (500, 3) and arm.shape == (500, 6)
    out = sh.hold_pass_payloads(body[:, 0], body[:, 1], body[:, 2], arm, base_xy=body[:, 3:5])
    assert bool(out["pass"].all()), f"{int((~out['pass']).sum())} of 500 floor targets fail the hold rule"
    for entry in out["per_payload"]:
        clearance = entry["result"]["ground_clearance_m"]
        assert bool((clearance > 1e-4).all()), f"gripper touches floor at payload {entry['payload_kg']} kg"
    # Floor targets lie in the gripper-pitch and hand-height windows.
    nominal = 0.38
    height = pos[:, 2] + nominal
    assert float(height.min()) >= 0.015 - 1e-4 and float(height.max()) <= 0.16 + 1e-4
    # Build hand pitch directly from the stored xyzw quaternion.
    x, y, z, w = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
    r20 = 2.0 * (x * z - w * y)
    pitch_deg = torch.rad2deg(torch.asin((-r20).clamp(-1.0, 1.0)))
    assert float(pitch_deg.min()) >= 45.0 - 0.1 and float(pitch_deg.max()) <= 90.0 + 0.1
