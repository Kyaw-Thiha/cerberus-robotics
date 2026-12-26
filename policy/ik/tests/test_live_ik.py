"""CPU tests of the live whole-body IK alone on a perfect body."""

from __future__ import annotations

import importlib.util
import math
import sys
import time
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

_REPO = Path(__file__).resolve().parents[3]
_IK_PATH = _REPO / "policy/ik/live_ik.py"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_common_path = _REPO / "policy/locomotion/eval/body_common.py"
common = _load("_live_ik_test_common", _common_path)
ik_mod = _load("_live_ik_test_module", _IK_PATH)


def _quat_xyzw_from_matrix(m: torch.Tensor) -> torch.Tensor:
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    w = math.sqrt(max(1.0 + float(tr), 1e-12)) * 0.5
    x = float(m[2, 1] - m[1, 2]) / (4.0 * w)
    y = float(m[0, 2] - m[2, 0]) / (4.0 * w)
    z = float(m[1, 0] - m[0, 1]) / (4.0 * w)
    return torch.tensor([x, y, z, w], dtype=torch.float32)


def _targets(family: str, count: int, seed: int, task: str) -> tuple[torch.Tensor, torch.Tensor]:
    data = common.draw_training_hand_targets(family, count, seed, task)
    return (
        torch.tensor(data["hand_pos"], dtype=torch.float32),
        torch.tensor(data["hand_quat"], dtype=torch.float32),
    )


def test_shapes_quaternion_order_and_per_env_reset():
    ik = ik_mod.LiveBodyIK(task_config="joint_body_v4")
    assert ik.arm_names == ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]
    # xyzw: 180 deg about x maps +z to -z and +y to -y.
    rot = ik_mod._quat_matrix(torch.tensor([[1.0, 0.0, 0.0, 0.0]]))
    torch.testing.assert_close(rot[0] @ torch.tensor([0.0, 0.0, 1.0]), torch.tensor([0.0, 0.0, -1.0]))
    pos, quat = _targets("reachable", 3, 301, "joint_body_v2")
    mr, mp, mh = torch.zeros(3), torch.zeros(3), torch.full((3,), ik.nominal_height)
    out = ik.solve(pos, quat, mr, mp, mh)
    for key in ("arm_joint_pos", "body_roll", "body_pitch", "body_height", "ik_pos_error", "ik_ori_error", "solved"):
        assert key in out
    assert out["arm_joint_pos"].shape == (3, 6)
    for key in ("body_roll", "body_pitch", "body_height", "ik_pos_error", "ik_ori_error"):
        assert out[key].shape == (3,)
    assert bool(torch.isfinite(out["arm_joint_pos"]).all())
    assert bool((out["arm_joint_pos"] >= ik.soft_low - 1e-6).all())
    assert bool((out["arm_joint_pos"] <= ik.soft_high + 1e-6).all())
    # Reset only env 1: env 0/2 keep their last solution, env 1 restarts at the default arm pose.
    kee0, kee2 = ik._arm[0].clone(), ik._arm[2].clone()
    ik.reset([1])
    torch.testing.assert_close(ik._arm[0], kee0)
    torch.testing.assert_close(ik._arm[2], kee2)
    torch.testing.assert_close(ik._arm[1], ik.default_q)
    assert bool(ik._fresh[1]) and not bool(ik._fresh[0])


def test_arm_mode_lock_keeps_stowed_pose_and_rate_limits_have_no_jumps():
    ik = ik_mod.LiveBodyIK(task_config="joint_body_v4")
    pos, quat = _targets("reachable", 1, 301, "joint_body_v2")
    out = ik.solve(pos, quat, 0.0, 0.0, ik.nominal_height, arm_mode="lock")
    torch.testing.assert_close(out["arm_joint_pos"][0], ik.stowed_q)
    torch.testing.assert_close(out["body_roll"], torch.zeros(1))
    torch.testing.assert_close(out["body_height"], torch.full((1,), ik.nominal_height))
    # A large target jump moves each joint by at most the configured speed step.
    ik.reset()
    p_far, q_far = _targets("low", 1, 309, "joint_body_v3")
    first = ik.solve(p_far, q_far, 0.0, 0.0, ik.nominal_height)
    step = (first["arm_joint_pos"] - ik.default_q).abs().max().item()
    assert step <= ik.arm_step + 1e-5
    assert abs(float(first["body_height"] - ik.nominal_height)) <= ik.height_step + 1e-6
    # Moving path of 80 steps: no joint step above the limit.
    t = torch.linspace(0.0, 1.0, 80).unsqueeze(-1)
    path_pos = pos * (1.0 - t) + p_far * t
    path_quat = quat * (1.0 - t) + q_far * t
    path_quat = path_quat / path_quat.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    ik.reset()
    prev = ik.default_q.unsqueeze(0).clone()
    largest = 0.0
    for i in range(path_pos.shape[0]):
        out = ik.solve(path_pos[i], path_quat[i], 0.0, 0.0, ik.nominal_height)
        largest = max(largest, float((out["arm_joint_pos"] - prev).abs().max()))
        prev = out["arm_joint_pos"].clone()
    assert largest <= ik.arm_step + 1e-5


def test_perfect_body_solves_s24_normal_low_and_floor_targets():
    ik = ik_mod.LiveBodyIK(task_config="joint_body_v4")
    cells = [
        ("normal", "reachable", 1024, 301, "joint_body_v2"),
        ("low", "low", 256, 309, "joint_body_v3"),
        ("floor", "floor", 256, 310, "joint_body_v3"),
    ]
    for label, family, count, seed, task in cells:
        pos, quat = _targets(family, count, seed, task)
        ik.reset()
        mr, mp, mh = torch.zeros(count), torch.zeros(count), torch.full((count,), ik.nominal_height)
        for _ in range(30):
            out = ik.solve(pos, quat, mr, mp, mh)
            mr, mp, mh = out["body_roll"], out["body_pitch"], out["body_height"]
        pe, ae = out["ik_pos_error"], out["ik_ori_error"]
        solved = (pe <= float(ik.ik_cfg["solved_pos_m"])) & (ae <= float(ik.ik_cfg["solved_ori_rad"]))
        assert bool(solved.all()), f"{label}: {int((~solved).sum())}/{count} missed"


def test_hand_error_stays_small_when_body_is_low_or_leaning():
    ik = ik_mod.LiveBodyIK(task_config="joint_body_v4")
    pos, quat = _targets("reachable", 128, 301, "joint_body_v2")
    n = pos.shape[0]
    cases = [
        ("low 7 cm", torch.zeros(n), torch.zeros(n), torch.full((n,), ik.nominal_height - 0.07)),
        ("roll 5 deg", torch.full((n,), math.radians(5.0)), torch.zeros(n), torch.full((n,), ik.nominal_height)),
        ("pitch 5 deg", torch.zeros(n), torch.full((n,), math.radians(5.0)), torch.full((n,), ik.nominal_height)),
    ]
    for label, mr, mp, mh in cases:
        ik.reset()
        for _ in range(30):
            out = ik.solve(pos, quat, mr, mp, mh)
        pe, ae = out["ik_pos_error"], out["ik_ori_error"]
        assert float(pe.median()) <= 0.002, label
        assert float(pe.quantile(0.9)) <= 0.02, label
        assert float(ae.quantile(0.9)) <= math.radians(1.5), label


def test_solve_time_at_1_64_and_512_robots():
    ik = ik_mod.LiveBodyIK(task_config="joint_body_v4")
    pos_all, quat_all = _targets("reachable", 512, 301, "joint_body_v2")
    timings = {}
    for n, reps in ((1, 30), (64, 30), (512, 10)):
        ik.reset()
        mr = torch.zeros(n)
        mp = torch.zeros(n)
        mh = torch.full((n,), ik.nominal_height)
        for _ in range(5):
            out = ik.solve(pos_all[:n], quat_all[:n], mr, mp, mh)
            mr, mp, mh = out["body_roll"], out["body_pitch"], out["body_height"]
        t0 = time.perf_counter()
        for _ in range(reps):
            out = ik.solve(pos_all[:n], quat_all[:n], mr, mp, mh)
            mr, mp, mh = out["body_roll"], out["body_pitch"], out["body_height"]
        ms = (time.perf_counter() - t0) / reps * 1000.0
        timings[n] = ms
        assert out["arm_joint_pos"].shape == (n, 6) and bool(torch.isfinite(out["arm_joint_pos"]).all())
    print("IK solve ms per call:", {k: round(v, 2) for k, v in timings.items()}, flush=True)
    assert timings[512] < 2000.0
    if torch.cuda.is_available():
        gpu_ik = ik_mod.LiveBodyIK(task_config="joint_body_v4", device="cuda")
        gpu_timings = {}
        for n, reps in ((1, 30), (64, 30), (512, 20), (4096, 5)):
            gpu_ik.reset()
            pos_g = pos_all[:1].expand(n, -1).to("cuda") if n > pos_all.shape[0] else pos_all[:n].to("cuda")
            quat_g = quat_all[:1].expand(n, -1).to("cuda") if n > quat_all.shape[0] else quat_all[:n].to("cuda")
            mr = torch.zeros(n, device="cuda")
            mp = torch.zeros(n, device="cuda")
            mh = torch.full((n,), gpu_ik.nominal_height, device="cuda")
            for _ in range(5):
                out = gpu_ik.solve(pos_g, quat_g, mr, mp, mh)
                mr, mp, mh = out["body_roll"], out["body_pitch"], out["body_height"]
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(reps):
                out = gpu_ik.solve(pos_g, quat_g, mr, mp, mh)
                mr, mp, mh = out["body_roll"], out["body_pitch"], out["body_height"]
            torch.cuda.synchronize()
            gpu_timings[n] = (time.perf_counter() - t0) / reps * 1000.0
        print("IK GPU solve ms per call:", {k: round(v, 2) for k, v in gpu_timings.items()}, flush=True)
