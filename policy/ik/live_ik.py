"""Batched live whole-body IK at the control rate for the separate body.

Inputs are the heading-frame hand target, the MEASURED body roll, pitch and height, and the stored
last solution. Outputs are arm joint targets plus preferred body roll, pitch and height commands.
Quaternions are xyzw. The arm is solved against the measured body so it compensates for legs that
stand too low or lean; the body pose prefers level at nominal height and only crouches or leans
when the arm alone cannot reach comfortably.
"""

from __future__ import annotations

import importlib.util
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
import yaml

from policy.interfaces.body_command import PRECISE_BODY_COMMAND

REPO_ROOT = Path(__file__).resolve().parents[2]
IK_CONFIG_DIR = Path(__file__).with_name("configs")


def _load_path(name: str, path: Path):
    module = sys.modules.get(name)
    if module is None:
        spec = importlib.util.spec_from_file_location(name, path)
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot load {path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return module


torch_ops = _load_path(
    "_live_ik_torch_ops", REPO_ROOT / "policy/locomotion/tasks/arm_aware_v2/torch_ops.py"
)
whole_body_config = _load_path(
    "_live_ik_whole_body_config", REPO_ROOT / "policy/locomotion/tasks/whole_body_v1/config.py"
)


def load_ik_config(name_or_path: str = "live_ik") -> dict[str, Any]:
    path = Path(name_or_path)
    if not path.suffix:
        path = IK_CONFIG_DIR / f"{name_or_path}.yaml"
    with open(path, encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    if not isinstance(cfg, Mapping) or int(cfg.get("schema", 0)) != 1:
        raise ValueError(f"{path}: expected a schema 1 IK config")
    return dict(cfg)


def _quat_matrix(quat: torch.Tensor) -> torch.Tensor:
    """xyzw quaternion(s) -> rotation matrix; accepts (..., 4)."""
    q = quat / torch.linalg.norm(quat, dim=-1, keepdim=True).clamp_min(1e-12)
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    row0 = torch.stack([1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)], dim=-1)
    row1 = torch.stack([2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)], dim=-1)
    row2 = torch.stack([2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)


def _rpy_matrix(roll: torch.Tensor, pitch: torch.Tensor) -> torch.Tensor:
    """Ry(pitch) @ Rx(roll) (yaw 0), matching the heading-frame body pose convention."""
    cr, sr = torch.cos(roll), torch.sin(roll)
    cp, sp = torch.cos(pitch), torch.sin(pitch)
    z, o = torch.zeros_like(roll), torch.ones_like(roll)
    rx = torch.stack(
        [torch.stack([o, z, z], -1), torch.stack([z, cr, -sr], -1), torch.stack([z, sr, cr], -1)], -2
    )
    ry = torch.stack(
        [torch.stack([cp, z, sp], -1), torch.stack([z, o, z], -1), torch.stack([-sp, z, cp], -1)], -2
    )
    return ry @ rx


def _rot_error(target_rot: torch.Tensor, current_rot: torch.Tensor) -> torch.Tensor:
    """Small target-minus-current rotation vector in the task frame."""
    rel = target_rot @ current_rot.transpose(-1, -2)
    return torch.stack(
        [rel[..., 2, 1] - rel[..., 1, 2], rel[..., 0, 2] - rel[..., 2, 0], rel[..., 1, 0] - rel[..., 0, 1]],
        dim=-1,
    ) * 0.5


def _rotation_angle(rot_a: torch.Tensor, rot_b: torch.Tensor) -> torch.Tensor:
    rel = rot_a @ rot_b.transpose(-1, -2)
    trace = rel[..., 0, 0] + rel[..., 1, 1] + rel[..., 2, 2]
    return torch.acos(torch.clamp((trace - 1.0) * 0.5, -1.0, 1.0))


def _step_limit(delta: torch.Tensor, limit_rad: float) -> torch.Tensor:
    if delta.ndim < 2:
        return delta.clamp(-limit_rad, limit_rad)
    norm = delta.norm(dim=-1, keepdim=True)
    return delta * torch.clamp(limit_rad / (norm + 1e-12), max=1.0)


class LiveBodyIK:
    """Batched live IK: ``solve`` returns arm joints and body pose commands for N robots."""

    def __init__(
        self,
        *,
        task_config: str = "joint_body_v4",
        ik_config: str | Mapping[str, Any] = "live_ik",
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        self.device = torch.device(device)
        self.dtype = dtype
        self.ik_cfg = dict(ik_config) if isinstance(ik_config, Mapping) else load_ik_config(ik_config)
        self.task_cfg = whole_body_config.load_config(task_config)
        self.task_name = str(task_config)

        robot = self.task_cfg["robot"]
        self.arm_names = list(robot["arm_joint_names"])
        n_arm = len(self.arm_names)
        if n_arm != 6:
            raise ValueError(f"IK expects a 6-joint arm, robot config has {n_arm}")
        self.soft_low = self._vec([float(robot["arm_soft_limits"][name][0]) for name in self.arm_names])
        self.soft_high = self._vec([float(robot["arm_soft_limits"][name][1]) for name in self.arm_names])
        self.default_q = self._vec([float(robot["arm_offset"].get(name, 0.0)) for name in self.arm_names]).clamp(
            min=self.soft_low, max=self.soft_high
        )
        self.nominal_height = float(self.task_cfg["observation"]["nominal_base_height_m"])

        fields = {field.name: field for field in PRECISE_BODY_COMMAND.fields}
        self.tilt_min = min(float(fields["body_roll"].low), float(fields["body_pitch"].low))
        self.tilt_max = max(float(fields["body_roll"].high), float(fields["body_pitch"].high))
        self.height_min = float(fields["body_height"].low)
        self.height_max = float(fields["body_height"].high)

        # Nominal stowed pose comes from the robot description, keyed by arm joint name.
        from common.cerberus_description import go2_arx5_spec

        stowed = getattr(go2_arx5_spec, "ARX5_STOWED_JOINT_POS", {})
        self.stowed_q = self._vec([float(stowed.get(name, 0.0)) for name in self.arm_names]).clamp(
            min=self.soft_low, max=self.soft_high
        )

        rate = float(self.ik_cfg["control_rate_hz"])
        self.dt = 1.0 / rate
        self.arm_step = float(self.ik_cfg["max_joint_speed_rad_s"]) * self.dt
        self.tilt_step = float(self.ik_cfg["max_roll_pitch_speed_rad_s"]) * self.dt
        self.height_step = float(self.ik_cfg["max_height_speed_m_per_s"]) * self.dt
        self.margin = float(self.ik_cfg["arm_limit_margin_rad"])
        self.ik_low = self.soft_low + self.margin
        self.ik_high = self.soft_high - self.margin
        if bool((self.ik_low >= self.ik_high).any()):
            raise ValueError("arm_limit_margin_rad leaves no room inside the soft limits")

        self._default_seeds = self._load_seed_poses()

        self._n = 0
        self._arm: torch.Tensor | None = None
        self._roll: torch.Tensor | None = None
        self._pitch: torch.Tensor | None = None
        self._height: torch.Tensor | None = None
        self._fresh: torch.Tensor | None = None
        self._seen: torch.Tensor | None = None
        self._last_pos: torch.Tensor | None = None
        self._last_quat: torch.Tensor | None = None
        self._desired_arm: torch.Tensor | None = None
        self._desired_roll: torch.Tensor | None = None
        self._desired_pitch: torch.Tensor | None = None
        self._desired_height: torch.Tensor | None = None
        self._pending_all = False
        self._pending_ids: set[int] = set()

    def _vec(self, values: list[float]) -> torch.Tensor:
        return torch.tensor(values, dtype=self.dtype, device=self.device)

    def _scalar(self, value: Any) -> torch.Tensor:
        if isinstance(value, torch.Tensor):
            return value.to(device=self.device, dtype=self.dtype)
        return torch.tensor(value, dtype=self.dtype, device=self.device)

    def _load_seed_poses(self) -> list[torch.Tensor]:
        seeds = [self.default_q]
        if "fallback" not in self.ik_cfg or bool(self.ik_cfg.get("fallback", True)):
            look_file = (self.task_cfg.get("targets") or {}).get("look_pose_file")
            if look_file:
                path = Path(look_file)
                if not path.is_absolute():
                    path = Path(__file__).resolve().parents[2] / path
                if path.is_file():
                    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
                    poses = data.get("look_poses") or {}
                    if isinstance(poses, Mapping):
                        for values in poses.values():
                            if len(values) == len(self.arm_names):
                                seeds.append(self._vec([float(v) for v in values]).clamp(min=self.soft_low, max=self.soft_high))
                            break
        seeds.append(self.stowed_q)
        return seeds

    # ---- state -------------------------------------------------------------------------------
    def _ensure_state(self, n: int) -> None:
        if self._arm is not None and self._n == n:
            return
        self._n = int(n)
        self._arm = self.default_q.unsqueeze(0).expand(n, -1).clone()
        self._roll = torch.zeros(n, dtype=self.dtype, device=self.device)
        self._pitch = torch.zeros(n, dtype=self.dtype, device=self.device)
        self._height = torch.full((n,), self.nominal_height, dtype=self.dtype, device=self.device)
        self._fresh = torch.ones(n, dtype=torch.bool, device=self.device)
        self._seen = torch.zeros(n, dtype=torch.bool, device=self.device)
        self._last_pos = torch.zeros(n, 3, dtype=self.dtype, device=self.device)
        self._last_quat = torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=self.dtype, device=self.device).expand(n, 4).clone()
        self._desired_arm = self.default_q.unsqueeze(0).expand(n, -1).clone()
        self._desired_roll = torch.zeros(n, dtype=self.dtype, device=self.device)
        self._desired_pitch = torch.zeros(n, dtype=self.dtype, device=self.device)
        self._desired_height = torch.full((n,), self.nominal_height, dtype=self.dtype, device=self.device)

    def reset(self, env_ids: Any = None) -> None:
        """Forget the last solution for all robots (None) or the given env ids."""
        if env_ids is None:
            self._pending_all = True
            self._pending_ids.clear()
        else:
            ids = env_ids.tolist() if hasattr(env_ids, "tolist") else list(env_ids)
            self._pending_ids.update(int(i) for i in ids)
        if self._arm is not None:
            self._apply_pending()

    def _apply_pending(self) -> None:
        assert self._arm is not None and self._roll is not None and self._pitch is not None
        assert self._height is not None and self._fresh is not None
        assert self._seen is not None and self._last_pos is not None and self._last_quat is not None
        assert self._desired_arm is not None and self._desired_roll is not None
        assert self._desired_pitch is not None and self._desired_height is not None
        if self._pending_all:
            ids = torch.arange(self._n, device=self.device)
            self._pending_all = False
        elif self._pending_ids:
            ids = torch.tensor(sorted(i for i in self._pending_ids if 0 <= i < self._n), dtype=torch.long, device=self.device)
        else:
            return
        self._pending_ids.clear()
        if ids.numel():
            self._arm[ids] = self.default_q
            self._roll[ids] = 0.0
            self._pitch[ids] = 0.0
            self._height[ids] = self.nominal_height
            self._fresh[ids] = True
            self._seen[ids] = False
            self._last_pos[ids] = 0.0
            self._last_quat[ids] = torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=self.dtype, device=self.device)
            self._desired_arm[ids] = self.default_q
            self._desired_roll[ids] = 0.0
            self._desired_pitch[ids] = 0.0
            self._desired_height[ids] = self.nominal_height

    # ---- solvers -----------------------------------------------------------------------------
    def _weighted(self, err: torch.Tensor, jac: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        w = [1.0, 1.0, 1.0] + [float(self.ik_cfg["rot_weight"])] * 3
        scale = torch.tensor(w, dtype=self.dtype, device=self.device).sqrt()
        return err * scale, jac * scale.unsqueeze(-1)

    def _clamp_update(self, q: torch.Tensor, dq: torch.Tensor) -> torch.Tensor:
        dq = _step_limit(dq, float(self.ik_cfg["step_norm_rad"]))
        low_hit = (q <= self.soft_low + 1e-9) & (dq < 0.0)
        high_hit = (q >= self.soft_high - 1e-9) & (dq > 0.0)
        dq = torch.where(low_hit | high_hit, torch.zeros_like(dq), dq)
        return (q + dq).clamp(min=self.soft_low, max=self.soft_high)

    def _solve_arm(
        self,
        target_pos: torch.Tensor,
        target_rot: torch.Tensor,
        q_init: torch.Tensor,
        iterations: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Arm-only damped least squares in the base frame."""
        lam = float(self.ik_cfg["damping"])
        eye = torch.eye(6, dtype=self.dtype, device=self.device)
        q = q_init.clamp(min=self.soft_low, max=self.soft_high).clone()
        for _ in range(int(iterations or self.ik_cfg["iterations"])):
            pos, rot = torch_ops.forward_kinematics(q)
            err = torch.cat([target_pos - pos, _rot_error(target_rot, rot)], dim=-1)
            jac = torch_ops.geometric_jacobian(q)
            ew, jw = self._weighted(err, jac)
            grad = torch.einsum("nji,nj->ni", jw, ew)
            active = ((q <= self.soft_low + 1e-9) & (grad < 0.0)) | (
                (q >= self.soft_high - 1e-9) & (grad > 0.0)
            )
            jw = jw.masked_fill(active.unsqueeze(1), 0.0)
            grad = torch.where(active, torch.zeros_like(grad), grad)
            gram = jw @ jw.transpose(-1, -2) + (lam * lam) * eye.unsqueeze(0)
            y = torch.linalg.solve(gram, ew.unsqueeze(-1)).squeeze(-1)
            dq = torch.einsum("nji,nj->ni", jw, y)
            dq = torch.where(active, torch.zeros_like(dq), dq)
            q = self._clamp_update(q, dq)
        pos, rot = torch_ops.forward_kinematics(q)
        pos_err = (target_pos - pos).norm(dim=-1)
        ori_err = _rotation_angle(target_rot, rot)
        return q, pos_err, ori_err

    def _solve_whole_body(
        self,
        target_pos: torch.Tensor,
        target_rot: torch.Tensor,
        q_init: torch.Tensor,
        roll_init: torch.Tensor,
        pitch_init: torch.Tensor,
        height_init: torch.Tensor,
        iterations: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Damped least squares over arm joints and body roll, pitch, height in the heading frame."""
        lam = float(self.ik_cfg["damping"])
        eye = torch.eye(9, dtype=self.dtype, device=self.device)
        wq = float(self.ik_cfg["arm_posture_weight"])
        wb_rp = float(self.ik_cfg["body_prior_roll_pitch"])
        wb_h = float(self.ik_cfg["body_prior_height"])
        prior_diag = torch.tensor([wq] * 6 + [wb_rp, wb_rp, wb_h], dtype=self.dtype, device=self.device)
        prior_sq = prior_diag.square()
        q = q_init.clamp(min=self.ik_low, max=self.ik_high).clone()
        roll = roll_init.clamp(self.tilt_min, self.tilt_max).clone()
        pitch = pitch_init.clamp(self.tilt_min, self.tilt_max).clone()
        height = height_init.clamp(self.height_min, self.height_max).clone()
        for _ in range(int(iterations or self.ik_cfg["iterations"])):
            pos_arm, rot_arm = torch_ops.forward_kinematics(q)
            jac = torch_ops.geometric_jacobian(q)
            rot_b = _rpy_matrix(roll, pitch)
            rel = torch.einsum("nij,nj->ni", rot_b, pos_arm)
            origin = torch.stack(
                [torch.zeros_like(height), torch.zeros_like(height), height - self.nominal_height], dim=-1
            )
            pos_e = origin + rel
            rot_e = rot_b @ rot_arm
            err = torch.cat([target_pos - pos_e, _rot_error(target_rot, rot_e)], dim=-1)

            jac_lin = rot_b @ jac[:, :3, :]
            jac_ang = rot_b @ jac[:, 3:, :]
            cos_p, sin_p = torch.cos(pitch), torch.sin(pitch)
            omega_roll = torch.stack([cos_p, torch.zeros_like(cos_p), -sin_p], dim=-1)
            omega_pitch = torch.tensor([0.0, 1.0, 0.0], dtype=self.dtype, device=self.device).expand_as(omega_roll)
            z_axis = torch.tensor([0.0, 0.0, 1.0], dtype=self.dtype, device=self.device).expand_as(omega_roll)
            pos_roll = torch.cross(omega_roll, rel, dim=-1)
            pos_pitch = torch.cross(omega_pitch, rel, dim=-1)
            body_lin = torch.stack([pos_roll, pos_pitch, z_axis], dim=-1)
            body_ang = torch.stack(
                [omega_roll, omega_pitch, torch.zeros_like(omega_roll)], dim=-1
            )
            jac_task = torch.cat([torch.cat([jac_lin, body_lin], dim=-1), torch.cat([jac_ang, body_ang], dim=-1)], dim=-2)
            ew, jw = self._weighted(err, jac_task)

            prior_err = torch.cat(
                [
                    wq * (q - self.default_q),
                    (wb_rp * roll).unsqueeze(-1),
                    (wb_rp * pitch).unsqueeze(-1),
                    (wb_h * (height - self.nominal_height)).unsqueeze(-1),
                ],
                dim=-1,
            )
            rhs = torch.einsum("nji,nj->ni", jw, ew) - prior_diag.unsqueeze(0) * prior_err
            tied = self._vec([self.tilt_min, self.tilt_min, self.height_min])
            high_tied = self._vec([self.tilt_max, self.tilt_max, self.height_max])
            low_lim = torch.cat([self.ik_low, tied])
            high_lim = torch.cat([self.ik_high, high_tied])
            var = torch.cat([q, roll.unsqueeze(-1), pitch.unsqueeze(-1), height.unsqueeze(-1)], dim=-1)
            active = ((var <= low_lim + 1e-9) & (rhs < 0.0)) | ((var >= high_lim - 1e-9) & (rhs > 0.0))
            jw = jw.masked_fill(active.unsqueeze(1), 0.0)
            rhs = torch.where(active, torch.zeros_like(rhs), rhs)
            gram = jw.transpose(-1, -2) @ jw + (lam * lam) * eye.unsqueeze(0) + torch.diag(prior_sq)
            dx = torch.linalg.solve(gram, rhs.unsqueeze(-1)).squeeze(-1)
            dx = torch.where(active, torch.zeros_like(dx), dx)
            dq = _step_limit(dx[:, :6], float(self.ik_cfg["step_norm_rad"]))
            low_hit = (q <= self.ik_low + 1e-9) & (dq < 0.0)
            high_hit = (q >= self.ik_high - 1e-9) & (dq > 0.0)
            dq = torch.where(low_hit | high_hit, torch.zeros_like(dq), dq)
            q = (q + dq).clamp(min=self.ik_low, max=self.ik_high)
            roll = (roll + dx[:, 6]).clamp(self.tilt_min, self.tilt_max)
            pitch = (pitch + dx[:, 7]).clamp(self.tilt_min, self.tilt_max)
            height = (height + dx[:, 8]).clamp(self.height_min, self.height_max)
        pos_arm, rot_arm = torch_ops.forward_kinematics(q)
        rot_b = _rpy_matrix(roll, pitch)
        pos_e = torch.einsum("nij,nj->ni", rot_b, pos_arm) + torch.stack(
            [torch.zeros_like(height), torch.zeros_like(height), height - self.nominal_height], dim=-1
        )
        pos_err = (target_pos - pos_e).norm(dim=-1)
        ori_err = _rotation_angle(target_rot, rot_b @ rot_arm)
        return q, roll, pitch, height, pos_err, ori_err

    def _heading_pose_error(
        self,
        q: torch.Tensor,
        roll: torch.Tensor,
        pitch: torch.Tensor,
        height: torch.Tensor,
        target_pos: torch.Tensor,
        target_rot: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pos_arm, rot_arm = torch_ops.forward_kinematics(q)
        rot_b = _rpy_matrix(roll, pitch)
        pos_e = torch.einsum("nij,nj->ni", rot_b, pos_arm) + torch.stack(
            [torch.zeros_like(height), torch.zeros_like(height), height - self.nominal_height], dim=-1
        )
        pos_err = (target_pos - pos_e).norm(dim=-1)
        ori_err = _rotation_angle(target_rot, rot_b @ rot_arm)
        return pos_err, ori_err

    def _near_limits(self, q: torch.Tensor) -> torch.Tensor:
        return ((q < self.soft_low + self.margin) | (q > self.soft_high - self.margin)).any(dim=-1)

    # ---- public solve ------------------------------------------------------------------------
    def solve(
        self,
        hand_pos: Any,
        hand_quat: Any,
        measured_roll: Any,
        measured_pitch: Any,
        measured_height: Any,
        *,
        arm_mode: str = "reach",
        measured_arm: Any = None,
    ) -> dict[str, torch.Tensor]:
        """One 50 Hz IK step for N robots; returns arm joints and body pose commands."""
        pos = self._scalar(hand_pos).clone()
        quat = self._scalar(hand_quat).clone()
        if pos.ndim == 1:
            pos = pos.reshape(1, 3)
        if quat.ndim == 1:
            quat = quat.reshape(1, 4)
        if pos.ndim != 2 or pos.shape[1] != 3 or quat.shape != (pos.shape[0], 4):
            raise ValueError(f"hand target must be (N,3)/(N,4), got {tuple(pos.shape)}/{tuple(quat.shape)}")
        n = pos.shape[0]
        if n == 0:
            raise ValueError("empty batch")
        self._ensure_state(n)
        self._apply_pending()

        m_roll = self._broadcast(measured_roll, n)
        m_pitch = self._broadcast(measured_pitch, n)
        m_height = self._broadcast(measured_height, n)
        target_rot = _quat_matrix(quat)

        lock = torch.zeros(n, dtype=torch.bool, device=self.device)
        reach = torch.ones(n, dtype=torch.bool, device=self.device)
        if isinstance(arm_mode, str):
            if arm_mode == "lock":
                lock[:] = True
                reach[:] = False
            elif arm_mode != "reach":
                raise ValueError(f"arm_mode must be reach or lock, got {arm_mode!r}")
        else:
            mode_tensor = self._scalar(arm_mode).reshape(-1)
            if mode_tensor.numel() == 1:
                mode_tensor = mode_tensor.expand(n)
            if mode_tensor.shape[0] != n:
                raise ValueError(f"arm_mode batch {mode_tensor.shape[0]} != {n}")
            lock = mode_tensor.to(torch.long) != 0
            reach = ~lock

        assert self._arm is not None and self._roll is not None and self._pitch is not None
        assert self._height is not None and self._fresh is not None
        last_arm = self._arm
        last_roll = self._roll
        last_pitch = self._pitch
        last_height = self._height
        fresh = self._fresh

        # Fresh rows start from the measured arm joints (e.g. the look pose the skill runner set),
        # so the first IK target does not jerk away from the real arm before returning.
        if measured_arm is not None:
            m_arm = self._scalar(measured_arm)
            if m_arm.ndim == 1:
                m_arm = m_arm.reshape(1, -1)
            if m_arm.shape[0] == 1 and n > 1:
                m_arm = m_arm.expand(n, -1)
            if m_arm.shape != (n, len(self.arm_names)):
                raise ValueError(f"measured_arm must be (N,{len(self.arm_names)}), got {tuple(m_arm.shape)}")
            m_arm = m_arm.clamp(min=self.soft_low, max=self.soft_high)
            use_measured = fresh & ~lock
            if bool(use_measured.any()):
                last_arm = last_arm.clone()
                last_arm[use_measured] = m_arm[use_measured]

        # Fresh lock rows start at the stowed pose; transitioning into lock is rate-limited below.
        init_lock = lock & fresh
        if bool(init_lock.any()):
            last_arm = last_arm.clone()
            last_roll = last_roll.clone()
            last_pitch = last_pitch.clone()
            last_height = last_height.clone()
            last_arm[init_lock] = self.stowed_q
            last_roll[init_lock] = 0.0
            last_pitch[init_lock] = 0.0
            last_height[init_lock] = self.nominal_height

        desired_arm = last_arm
        desired_roll = torch.zeros(n, dtype=self.dtype, device=self.device)
        desired_pitch = torch.zeros(n, dtype=self.dtype, device=self.device)
        desired_height = torch.full((n,), self.nominal_height, dtype=self.dtype, device=self.device)

        recompute_arm = torch.zeros(n, dtype=torch.bool, device=self.device)
        if bool(reach.any()):
            ids = torch.nonzero(reach, as_tuple=False).squeeze(-1)
            pos_r = pos[ids]
            rot_r = target_rot[ids]
            warm_iters = int(self.ik_cfg["iterations_warm"])
            cold_iters = int(self.ik_cfg["iterations_cold"])
            fresh_r = fresh[ids]
            pos_delta = (pos_r - self._last_pos[ids]).norm(dim=-1)
            dot = (quat[ids] * self._last_quat[ids]).sum(dim=-1).abs().clamp(0.0, 1.0)
            ang_delta = 2.0 * torch.acos(dot)
            changed = (~self._seen[ids]) | (pos_delta > 0.002) | (ang_delta > 0.02)
            big_change = (~self._seen[ids]) | (pos_delta > 0.02) | (ang_delta > 0.1)
            recompute = fresh_r | changed
            recompute_arm[ids] = recompute
            solved_tol_pos = float(self.ik_cfg["solved_pos_m"])
            solved_tol_ori = float(self.ik_cfg["solved_ori_rad"])
            conv_pos = float(self.ik_cfg["converged_pos_m"])
            conv_ori = float(self.ik_cfg["converged_ori_rad"])

            if bool(recompute.any()):
                rc_local = torch.nonzero(recompute, as_tuple=False).squeeze(-1)
                rc_ids = ids[rc_local]
                pos_rc = pos[rc_ids]
                rot_rc = target_rot[rc_ids]
                cold = bool(fresh_r[rc_local].any())
                stage_iters = cold_iters if cold else warm_iters
                # Prefer a level body at nominal height: use the arm alone whenever it fits comfortably.
                q_arm, pe_a, ae_a = self._solve_arm(pos_rc, rot_rc, self._desired_arm[rc_ids], iterations=stage_iters)
                arm_ok = (
                    (pe_a <= conv_pos)
                    & (ae_a <= conv_ori)
                    & ((q_arm >= self.ik_low - 1e-6) & (q_arm <= self.ik_high + 1e-6)).all(dim=-1)
                )
                q_sol = q_arm
                r_sol = torch.zeros(rc_ids.numel(), dtype=self.dtype, device=self.device)
                p_sol = torch.zeros(rc_ids.numel(), dtype=self.dtype, device=self.device)
                h_sol = torch.full((rc_ids.numel(),), self.nominal_height, dtype=self.dtype, device=self.device)
                pe_b = pe_a
                ae_b = ae_a
                need_body = ~arm_ok
                if bool(need_body.any()):
                    body_local = torch.nonzero(need_body, as_tuple=False).squeeze(-1)
                    body_ids = rc_ids[body_local]
                    q_b, r_b, p_b, h_b, pe_b, ae_b = self._solve_whole_body(
                        pos[body_ids], target_rot[body_ids], q_arm[body_local],
                        last_roll[body_ids], last_pitch[body_ids], last_height[body_ids],
                        iterations=stage_iters,
                    )
                    dead_rp = float(self.ik_cfg["body_deadband_rad"])
                    dead_h = float(self.ik_cfg["body_deadband_m"])
                    r_b = torch.where(r_b.abs() < dead_rp, torch.zeros_like(r_b), r_b)
                    p_b = torch.where(p_b.abs() < dead_rp, torch.zeros_like(p_b), p_b)
                    h_b = torch.where(
                        (h_b - self.nominal_height).abs() < dead_h,
                        torch.full_like(h_b, self.nominal_height),
                        h_b,
                    )
                    bad = (pe_b > solved_tol_pos) | (ae_b > solved_tol_ori)
                    if bool(bad.any()):
                        bad_local = torch.nonzero(bad, as_tuple=False).squeeze(-1)
                        retry_local = bad_local[big_change[rc_ids[body_local[bad_local]]] | fresh_r[rc_ids[body_local[bad_local]]]]
                        refine_local = bad_local[~torch.isin(bad_local, retry_local)]
                        if refine_local.numel():
                            q2, r2, p2, h2, pe2, ae2 = self._solve_whole_body(
                                pos[body_ids[refine_local]], target_rot[body_ids[refine_local]],
                                q_b[refine_local], r_b[refine_local], p_b[refine_local], h_b[refine_local],
                                iterations=warm_iters,
                            )
                            q_b = q_b.clone(); r_b = r_b.clone(); p_b = p_b.clone(); h_b = h_b.clone()
                            q_b[refine_local] = q2
                            r_b[refine_local] = r2
                            p_b[refine_local] = p2
                            h_b[refine_local] = h2
                        if retry_local.numel():
                            retry_ids = body_ids[retry_local]
                            best_q = q_b[retry_local].clone()
                            best_r = r_b[retry_local].clone()
                            best_p = p_b[retry_local].clone()
                            best_h = h_b[retry_local].clone()
                            best_cost = pe_b[retry_local] + float(self.ik_cfg["rot_weight"]) * ae_b[retry_local]
                            nominal = torch.full_like(best_h, self.nominal_height)
                            for seed in self._default_seeds:
                                seed_q = seed.unsqueeze(0).expand(retry_ids.numel(), -1)
                                q_try, r_try, p_try, h_try, pe_try, ae_try = self._solve_whole_body(
                                    pos[retry_ids], target_rot[retry_ids], seed_q,
                                    torch.zeros_like(best_r), torch.zeros_like(best_p), nominal,
                                    iterations=cold_iters,
                                )
                                cost = pe_try + float(self.ik_cfg["rot_weight"]) * ae_try
                                better = cost < best_cost
                                best_q = torch.where(better.unsqueeze(-1), q_try, best_q)
                                best_r = torch.where(better, r_try, best_r)
                                best_p = torch.where(better, p_try, best_p)
                                best_h = torch.where(better, h_try, best_h)
                                best_cost = torch.where(better, cost, best_cost)
                            q_b = q_b.clone(); r_b = r_b.clone(); p_b = p_b.clone(); h_b = h_b.clone()
                            q_b[retry_local] = best_q
                            r_b[retry_local] = best_r
                            p_b[retry_local] = best_p
                            h_b[retry_local] = best_h
                    q_sol = q_sol.clone(); r_sol = r_sol.clone(); p_sol = p_sol.clone(); h_sol = h_sol.clone()
                    q_sol[body_local] = q_b
                    r_sol[body_local] = r_b
                    p_sol[body_local] = p_b
                    h_sol[body_local] = h_b
                self._desired_arm[rc_ids] = q_sol
                self._desired_roll[rc_ids] = r_sol
                self._desired_pitch[rc_ids] = p_sol
                self._desired_height[rc_ids] = h_sol

            desired_arm = self._desired_arm.clone()
            desired_roll[ids] = self._desired_roll[ids]
            desired_pitch[ids] = self._desired_pitch[ids]
            desired_height[ids] = self._desired_height[ids]

        # Rate-limit body pose commands and arm targets from the last solution (no jumps).
        body_roll = last_roll + (desired_roll - last_roll).clamp(-self.tilt_step, self.tilt_step)
        body_pitch = last_pitch + (desired_pitch - last_pitch).clamp(-self.tilt_step, self.tilt_step)
        body_height = last_height + (desired_height - last_height).clamp(-self.height_step, self.height_step)
        body_roll = body_roll.clamp(self.tilt_min, self.tilt_max)
        body_pitch = body_pitch.clamp(self.tilt_min, self.tilt_max)
        body_height = body_height.clamp(self.height_min, self.height_max)
        if bool(lock.any()):
            body_roll = torch.where(lock, torch.zeros_like(body_roll), body_roll)
            body_pitch = torch.where(lock, torch.zeros_like(body_pitch), body_pitch)
            body_height = torch.where(lock, torch.full_like(body_height, self.nominal_height), body_height)

        # Final arm solve against the MEASURED body pose so the arm corrects for a low or leaning body.
        arm_step_out = torch.zeros_like(desired_arm)
        measured_pos_err = torch.zeros(n, dtype=self.dtype, device=self.device)
        measured_ori_err = torch.zeros(n, dtype=self.dtype, device=self.device)
        if bool(reach.any()):
            ids = torch.nonzero(reach, as_tuple=False).squeeze(-1)
            rot_m = _rpy_matrix(m_roll[ids], m_pitch[ids])
            offset_m = torch.stack(
                [torch.zeros_like(m_height[ids]), torch.zeros_like(m_height[ids]), m_height[ids] - self.nominal_height],
                dim=-1,
            )
            pos_base = torch.einsum("nji,nj->ni", rot_m, pos[ids] - offset_m)
            rot_base = rot_m.transpose(-1, -2) @ target_rot[ids]
            q_start = torch.where(
                (fresh[ids] | recompute_arm[ids]).unsqueeze(-1), desired_arm[ids], last_arm[ids]
            )
            arm_iters = int(self.ik_cfg["iterations_arm"]) if not bool(recompute_arm[ids].any()) else int(self.ik_cfg["iterations_arm_cold"])
            q_meas, pe_m, ae_m = self._solve_arm(pos_base, rot_base, q_start, iterations=arm_iters)
            arm_step_out[ids] = q_meas
            measured_pos_err[ids] = pe_m
            measured_ori_err[ids] = ae_m
        if bool(lock.any()):
            ids = torch.nonzero(lock, as_tuple=False).squeeze(-1)
            arm_step_out[ids] = self.stowed_q

        arm_cmd = last_arm + (arm_step_out - last_arm).clamp(-self.arm_step, self.arm_step)
        arm_cmd = arm_cmd.clamp(min=self.soft_low, max=self.soft_high)
        # Lock rows already at stowed stay exactly there.
        if bool(lock.any()):
            at_stowed = (last_arm - self.stowed_q).abs().max(dim=-1).values < 1e-9
            arm_cmd = torch.where((lock & at_stowed).unsqueeze(-1), self.stowed_q.expand_as(arm_cmd), arm_cmd)

        self._arm = arm_cmd
        self._roll = body_roll
        self._pitch = body_pitch
        self._height = body_height
        self._fresh = torch.zeros(n, dtype=torch.bool, device=self.device)
        self._seen = torch.ones(n, dtype=torch.bool, device=self.device)
        self._last_pos = pos.detach().clone()
        self._last_quat = (quat / torch.linalg.norm(quat, dim=-1, keepdim=True).clamp_min(1e-12)).detach().clone()

        # Achieved hand error against the measured body for the emitted arm command.
        achieved = torch.zeros(n, dtype=torch.bool, device=self.device)
        if bool(reach.any()):
            ids = torch.nonzero(reach, as_tuple=False).squeeze(-1)
            pe_out, ae_out = self._heading_pose_error(
                arm_cmd[ids], m_roll[ids], m_pitch[ids], m_height[ids], pos[ids], target_rot[ids]
            )
            measured_pos_err[ids] = pe_out
            measured_ori_err[ids] = ae_out
            solved = (pe_out <= float(self.ik_cfg["solved_pos_m"])) & (
                ae_out <= float(self.ik_cfg["solved_ori_rad"])
            )
            achieved[ids] = solved

        return {
            "arm_joint_pos": arm_cmd,
            "body_roll": body_roll,
            "body_pitch": body_pitch,
            "body_height": body_height,
            "ik_pos_error": measured_pos_err,
            "ik_ori_error": measured_ori_err,
            "solved": achieved,
        }

    def _broadcast(self, value: Any, n: int) -> torch.Tensor:
        t = self._scalar(value)
        if t.ndim == 0:
            return t.expand(n)
        t = t.reshape(-1)
        if t.numel() == 1:
            return t.expand(n)
        if t.numel() != n:
            raise ValueError(f"measured body value has {t.numel()} rows for batch {n}")
        return t


__all__ = ["LiveBodyIK", "load_ik_config"]
