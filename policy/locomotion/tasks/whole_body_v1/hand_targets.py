"""Batched hand-target sampler with reachable, low, high and stowed families."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

_FAMILIES: tuple[str, ...] = ("reachable", "low", "high", "stowed", "floor", "look")
_FAMILY_INDEX = {name: i for i, name in enumerate(_FAMILIES)}
_REPO_ROOT = Path(__file__).resolve().parents[4]


def _normalize(quat: torch.Tensor) -> torch.Tensor:
    return quat / torch.linalg.norm(quat, dim=-1, keepdim=True).clamp_min(1e-12)


def quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Hamilton product of xyzw quaternions."""
    ax, ay, az, aw = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bx, by, bz, bw = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    x = aw * bx + ax * bw + ay * bz - az * by
    y = aw * by - ax * bz + ay * bw + az * bx
    z = aw * bz + ax * by - ay * bx + az * bw
    w = aw * bw - ax * bx - ay * by - az * bz
    return torch.stack([x, y, z, w], dim=-1)


def quat_to_matrix(quat: torch.Tensor) -> torch.Tensor:
    """xyzw quaternion(s) to rotation matrix(ces) of shape (..., 3, 3)."""
    q = _normalize(quat)
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    row0 = torch.stack([1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)], dim=-1)
    row1 = torch.stack([2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)], dim=-1)
    row2 = torch.stack([2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)


def quat_rotate(quat: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
    """Rotate vectors (..., 3) by xyzw quaternion(s)."""
    return (quat_to_matrix(quat) @ vector.unsqueeze(-1)).squeeze(-1)


def quat_from_axis_angle(axis: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """Axis-angle to xyzw quaternion; ``axis`` (..., 3), ``angle`` (...)."""
    axis = axis / torch.linalg.norm(axis, dim=-1, keepdim=True).clamp_min(1e-12)
    half = 0.5 * angle
    sin_half = torch.sin(half).unsqueeze(-1)
    return torch.cat([axis * sin_half, torch.cos(half).unsqueeze(-1)], dim=-1)


def quat_from_euler_xyz(roll: torch.Tensor, pitch: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    """Roll, pitch, yaw (Rz @ Ry @ Rx) to xyzw quaternion."""
    zeros = torch.zeros_like(roll)
    ones = torch.ones_like(roll)
    qx = torch.stack([torch.sin(0.5 * roll), zeros, zeros, torch.cos(0.5 * roll)], dim=-1)
    qy = torch.stack([zeros, torch.sin(0.5 * pitch), zeros, torch.cos(0.5 * pitch)], dim=-1)
    qz = torch.stack([zeros, zeros, torch.sin(0.5 * yaw), torch.cos(0.5 * yaw)], dim=-1)
    return quat_mul(quat_mul(qz, qy), qx)


def quat_slerp(q0: torch.Tensor, q1: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Shortest-arc slerp between xyzw quaternions; ``t`` shape (...)."""
    t_col = t.unsqueeze(-1) if t.ndim == q0.ndim - 1 else t
    dot = (q0 * q1).sum(dim=-1, keepdim=True)
    q1 = torch.where(dot < 0.0, -q1, q1)
    dot = (q0 * q1).sum(dim=-1, keepdim=True).clamp(-1.0, 1.0)
    theta0 = torch.acos(dot)
    sin_theta0 = torch.sin(theta0)
    s0 = torch.sin((1.0 - t_col) * theta0) / sin_theta0.clamp_min(1e-7)
    s1 = torch.sin(t_col * theta0) / sin_theta0.clamp_min(1e-7)
    slerped = _normalize(s0 * q0 + s1 * q1)
    linear = _normalize((1.0 - t_col) * q0 + t_col * q1)
    return torch.where(sin_theta0 > 1e-6, slerped, linear)


def _ids(env_ids: torch.Tensor | Sequence[int] | None, num_envs: int, device: torch.device) -> torch.Tensor:
    if env_ids is None:
        return torch.arange(num_envs, device=device, dtype=torch.long)
    if isinstance(env_ids, torch.Tensor):
        return env_ids.to(device=device, dtype=torch.long)
    return torch.as_tensor(list(env_ids), device=device, dtype=torch.long)


class HandTargetSampler:
    """Samples hand targets in the heading frame and smooths them over ``move_duration_s``."""

    def __init__(
        self,
        cfg: Mapping[str, Any],
        poses_q: torch.Tensor,
        fk_fn: Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]],
        num_envs: int,
        device: torch.device | str,
        generator: torch.Generator | None = None,
        *,
        default_arm_q: torch.Tensor,
    ) -> None:
        if poses_q.ndim != 2:
            raise ValueError(f"poses_q must be (M, n_arm), got shape {tuple(poses_q.shape)}")
        self._cfg = cfg
        self._targets = cfg["targets"]
        self._poses_q = poses_q.to(device=device)
        self._fk = fk_fn
        self._n_arm = int(poses_q.shape[1])
        self._num_envs = int(num_envs)
        self._device = torch.device(device)
        self._dtype = torch.float32
        self._generator = generator

        n = self._num_envs
        self._nominal_height = float(cfg["observation"]["nominal_base_height_m"])
        self._move_duration = float(self._targets["move_duration_s"])
        self._resample_lo, self._resample_hi = (float(v) for v in self._targets["resample_interval_s"])
        self._pos_radius = float(self._targets["reachable"]["position_radius_m"])
        self._rot_radius = math.radians(float(self._targets["reachable"]["rotation_radius_deg"]))
        self._r_lo, self._r_hi = (float(v) for v in self._targets["radius_m"])
        self._psi_max = math.radians(float(self._targets["psi_deg"][1]))
        self._psi_lo, self._psi_hi = (math.radians(float(v)) for v in self._targets["psi_deg"])
        self._orient_max = math.radians(float(self._targets["orientation_deg"][1]))
        self._x_min = float(self._targets["x_min_m"])
        margin = float(self._targets["body_box_margin_m"])
        self._box_lo = torch.tensor(self._targets["body_box_min_m"], device=self._device) - margin
        self._box_hi = torch.tensor(self._targets["body_box_max_m"], device=self._device) + margin
        self._max_tries = int(self._targets["max_tries"])
        self._low_h = tuple(float(v) for v in self._targets["low"]["height_m"])
        self._high_h = tuple(float(v) for v in self._targets["high"]["height_m"])
        if default_arm_q.shape != (self._n_arm,):
            raise ValueError(f"default_arm_q must be ({self._n_arm},), got {tuple(default_arm_q.shape)}")
        self._default_q = default_arm_q.to(device=self._device, dtype=self._dtype)

        self._reachable_x_filter = "joint1_limit_deg" in self._targets["reachable"]
        self._filter_reachable_poses(cfg)
        self._pool = self._load_pool()
        # Load the look poses with the sampler so a missing/broken file stops the run at start.
        self._look_q = self._load_look_poses()
        if self._look_q is None and self._look_family_enabled(cfg):
            raise ValueError("look target family has positive weight but targets.look_pose_file is not set")

        self._initialized = torch.zeros(n, dtype=torch.bool, device=self._device)
        self._family_probs = torch.zeros((n, len(_FAMILIES)), dtype=self._dtype, device=self._device)
        self._family_probs[:, _FAMILY_INDEX["reachable"]] = 1.0
        self._current_family = torch.zeros(n, dtype=torch.long, device=self._device)
        self._current_pos = torch.zeros((n, 3), dtype=self._dtype, device=self._device)
        self._current_quat = torch.tensor([0.0, 0.0, 0.0, 1.0], device=self._device).expand(n, 4).clone()
        self._start_pos = self._current_pos.clone()
        self._start_quat = self._current_quat.clone()
        self._goal_pos = self._current_pos.clone()
        self._goal_quat = self._current_quat.clone()
        self._move_elapsed = torch.zeros(n, dtype=self._dtype, device=self._device)
        self._timer = torch.zeros(n, dtype=self._dtype, device=self._device)
        self._wait = torch.full((n,), self._resample_lo, dtype=self._dtype, device=self._device)

    def _filter_reachable_poses(self, cfg: Mapping[str, Any]) -> None:
        reachable = self._targets["reachable"]
        if "joint1_limit_deg" not in reachable:
            return
        limit = math.radians(float(reachable["joint1_limit_deg"]))
        keep = self._poses_q[:, 0].abs() <= limit
        poses = self._poses_q[keep]
        if poses.shape[0] == 0:
            raise ValueError("reachable pose set is empty after the joint1 limit filter")
        pos, _ = self._fk(poses)
        keep = pos[:, 0] - self._pos_radius > self._x_min
        poses = poses[keep]
        if poses.shape[0] == 0:
            raise ValueError("reachable pose set is empty after the x_min_m filter")
        self._poses_q = poses

    def _load_pool(self) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        value = self._targets.get("pool_npz")
        if value is None:
            return {}
        path = Path(value)
        # Relative pool paths resolve from the repo root.
        if not path.is_absolute():
            path = _REPO_ROOT / path
        if not path.is_file():
            raise FileNotFoundError(f"target pool npz not found: {path}")
        import numpy as np

        pool: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        with np.load(path) as data:
            for family in ("low", "high", "floor"):
                pos_key, quat_key = f"{family}_pos", f"{family}_quat"
                if pos_key not in data or quat_key not in data:
                    if family == "floor":
                        continue
                    raise ValueError(f"{path}: missing {pos_key!r} or {quat_key!r}")
                pos = torch.as_tensor(data[pos_key], device=self._device, dtype=self._dtype)
                quat = torch.as_tensor(data[quat_key], device=self._device, dtype=self._dtype)
                if pos.ndim != 2 or pos.shape[1] != 3 or pos.shape[0] == 0:
                    raise ValueError(f"{path}: {pos_key} must be (M,3), got {tuple(pos.shape)}")
                if quat.shape != (pos.shape[0], 4):
                    raise ValueError(f"{path}: {quat_key} must be ({pos.shape[0]},4), got {tuple(quat.shape)}")
                if not bool(torch.isfinite(pos).all() and torch.isfinite(quat).all()):
                    raise ValueError(f"{path}: {family} pool has non-finite values")
                pool[family] = (pos, _normalize(quat))
        return pool

    @staticmethod
    def _look_family_enabled(cfg: Mapping[str, Any]) -> bool:
        stages = cfg.get("stages")
        if not isinstance(stages, Mapping):
            return False
        for stage in stages.values():
            if not isinstance(stage, Mapping):
                continue
            for key in ("standing_families", "moving_families"):
                families = stage.get(key)
                if isinstance(families, Mapping) and float(families.get("look", 0.0)) > 0.0:
                    return True
        return False

    def _load_look_poses(self) -> torch.Tensor | None:
        value = self._targets.get("look_pose_file")
        if value is None:
            return None
        import yaml

        path = Path(value)
        if not path.is_absolute():
            path = _REPO_ROOT / path
        if not path.is_file():
            raise FileNotFoundError(f"look pose file not found: {path}")
        with open(path, encoding="utf-8") as handle:
            data = yaml.safe_load(handle)
        poses = data.get("look_poses") if isinstance(data, Mapping) else None
        if not isinstance(poses, Mapping) or not poses:
            raise ValueError(f"{path}: look_poses must be a non-empty mapping")
        rows = []
        for name, joint_values in poses.items():
            values = torch.as_tensor(joint_values, device=self._device, dtype=self._dtype)
            if values.shape != (self._n_arm,):
                raise ValueError(
                    f"{path}: look pose {name!r} must have {self._n_arm} joint values, got {tuple(values.shape)}"
                )
            if not bool(torch.isfinite(values).all()):
                raise ValueError(f"{path}: look pose {name!r} has non-finite values")
            rows.append(values)
        return torch.stack(rows, dim=0)

    def _rand(self, shape: tuple[int, ...]) -> torch.Tensor:
        return torch.rand(shape, device=self._device, generator=self._generator, dtype=self._dtype)

    def _unit_sphere(self, count: int) -> torch.Tensor:
        vec = torch.randn((count, 3), device=self._device, generator=self._generator, dtype=self._dtype)
        norm = torch.linalg.norm(vec, dim=-1, keepdim=True)
        fallback = torch.zeros_like(vec)
        fallback[:, 0] = 1.0
        return torch.where(norm > 1e-8, vec / norm.clamp_min(1e-8), fallback)

    def _draw_reachable_once(self, count: int) -> tuple[torch.Tensor, torch.Tensor]:
        index = torch.randint(
            0, self._poses_q.shape[0], (count,), device=self._device, generator=self._generator
        )
        q = self._poses_q[index]
        pos, quat = self._fk(q)
        quat = _normalize(quat)
        direction = self._unit_sphere(count)
        radius = self._pos_radius * self._rand((count,)).pow(1.0 / 3.0)
        offset = quat_rotate(quat, direction * radius.unsqueeze(-1))
        delta_rot = quat_from_axis_angle(
            self._unit_sphere(count), self._rot_radius * self._rand((count,)).pow(1.0 / 3.0)
        )
        return pos + offset, _normalize(quat_mul(quat, delta_rot))

    def _draw_reachable(self, count: int) -> tuple[torch.Tensor, torch.Tensor]:
        if not self._reachable_x_filter:
            return self._draw_reachable_once(count)
        out_pos = torch.zeros((count, 3), dtype=self._dtype, device=self._device)
        out_quat = torch.tensor([0.0, 0.0, 0.0, 1.0], device=self._device).expand(count, 4).clone()
        # Retry until every perturbed target stays right of x_min_m.
        unresolved = torch.arange(count, device=self._device, dtype=torch.long)
        for _ in range(self._max_tries):
            if unresolved.numel() == 0:
                break
            pos, quat = self._draw_reachable_once(unresolved.numel())
            valid = pos[:, 0] > self._x_min
            out_pos[unresolved[valid]] = pos[valid]
            out_quat[unresolved[valid]] = quat[valid]
            unresolved = unresolved[~valid]
        if unresolved.numel() > 0:
            raise RuntimeError("could not draw a reachable target with x > x_min_m")
        return out_pos, out_quat

    def _draw_bounded(self, count: int, height_range: tuple[float, float]) -> tuple[torch.Tensor, torch.Tensor]:
        h_lo, h_hi = height_range
        out_pos = torch.zeros((count, 3), dtype=self._dtype, device=self._device)
        out_quat = torch.tensor([0.0, 0.0, 0.0, 1.0], device=self._device).expand(count, 4).clone()
        unresolved = torch.arange(count, device=self._device, dtype=torch.long)
        for _ in range(self._max_tries):
            if unresolved.numel() == 0:
                break
            m = unresolved.numel()
            h = h_lo + (h_hi - h_lo) * self._rand((m,))
            r = self._r_lo + (self._r_hi - self._r_lo) * self._rand((m,))
            # Keep |psi| strictly inside the angle bounds (contract: |psi| < 60 deg).
            psi = self._psi_lo + (self._psi_hi - self._psi_lo) * (
                1e-6 + (1.0 - 2e-6) * self._rand((m,))
            )
            dz = h - self._nominal_height
            horizontal_sq = (r * r - dz * dz).clamp_min(0.0)
            horizontal = torch.sqrt(horizontal_sq)
            x = horizontal * torch.cos(psi)
            y = horizontal * torch.sin(psi)
            pos = torch.stack([x, y, dz], dim=-1)
            inside_box = ((pos >= self._box_lo) & (pos <= self._box_hi)).all(dim=-1)
            valid = (x > self._x_min) & (~inside_box)
            if bool(valid.any()):
                roll = (2.0 * self._rand((int(valid.sum()),)) - 1.0) * self._orient_max
                pitch = (2.0 * self._rand((int(valid.sum()),)) - 1.0) * self._orient_max
                yaw = (2.0 * self._rand((int(valid.sum()),)) - 1.0) * self._orient_max
                quat = quat_from_euler_xyz(roll, pitch, yaw)
                target_ids = unresolved[valid]
                out_pos[target_ids] = pos[valid]
                out_quat[target_ids] = quat
                unresolved = unresolved[~valid]
        if unresolved.numel() > 0:
            fallback_pos, fallback_quat = self._draw_reachable(unresolved.numel())
            out_pos[unresolved] = fallback_pos
            out_quat[unresolved] = fallback_quat
        return out_pos, out_quat

    def _draw_stowed(self, count: int) -> tuple[torch.Tensor, torch.Tensor]:
        q = self._default_q.unsqueeze(0).expand(count, -1)
        pos, quat = self._fk(q)
        return pos, _normalize(quat)

    def _draw_family(self, family_index: int, count: int) -> tuple[torch.Tensor, torch.Tensor]:
        name = _FAMILIES[family_index]
        if name == "reachable":
            return self._draw_reachable(count)
        # An explicit npz pool replaces the synthetic low/high sampler and supplies floor targets.
        if name in self._pool:
            pos, quat = self._pool[name]
            index = torch.randint(0, pos.shape[0], (count,), device=self._device, generator=self._generator)
            return pos[index], quat[index]
        if name == "low":
            return self._draw_bounded(count, self._low_h)
        if name == "high":
            return self._draw_bounded(count, self._high_h)
        if name == "floor":
            raise ValueError("floor target family needs floor_pos/floor_quat in targets.pool_npz")
        if name == "look":
            if self._look_q is None:
                raise ValueError("look target family needs targets.look_pose_file")
            index = torch.randint(
                0, self._look_q.shape[0], (count,), device=self._device, generator=self._generator
            )
            pos, quat = self._fk(self._look_q[index])
            return pos, _normalize(quat)
        return self._draw_stowed(count)

    def _draw_for_ids(self, ids: torch.Tensor, family_index: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        n = ids.numel()
        out_pos = torch.zeros((n, 3), dtype=self._dtype, device=self._device)
        out_quat = torch.tensor([0.0, 0.0, 0.0, 1.0], device=self._device).expand(n, 4).clone()
        for family in range(len(_FAMILIES)):
            mask = family_index == family
            if not bool(mask.any()):
                continue
            pos, quat = self._draw_family(family, int(mask.sum()))
            out_pos[mask] = pos
            out_quat[mask] = quat
        return out_pos, out_quat

    def _family_matrix(self, ids: torch.Tensor, family: Any) -> torch.Tensor:
        n = ids.numel()
        if isinstance(family, str):
            if family not in _FAMILY_INDEX:
                raise ValueError(f"unknown target family {family!r}")
            probs = torch.zeros((n, len(_FAMILIES)), dtype=self._dtype, device=self._device)
            probs[:, _FAMILY_INDEX[family]] = 1.0
            return probs
        if isinstance(family, Mapping):
            weights = torch.zeros(len(_FAMILIES), dtype=self._dtype, device=self._device)
            for name, value in family.items():
                if name not in _FAMILY_INDEX:
                    raise ValueError(f"unknown target family {name!r}")
                weights[_FAMILY_INDEX[name]] = float(value)
            if float(weights.sum()) <= 0.0:
                raise ValueError("target family weights must sum to a positive value")
            weights = weights / weights.sum()
            return weights.unsqueeze(0).expand(n, -1).clone()
        names = list(family)
        if len(names) != n:
            raise ValueError(f"family sequence has {len(names)} entries for {n} envs")
        probs = torch.zeros((n, len(_FAMILIES)), dtype=self._dtype, device=self._device)
        for row, name in enumerate(names):
            if name not in _FAMILY_INDEX:
                raise ValueError(f"unknown target family {name!r}")
            probs[row, _FAMILY_INDEX[name]] = 1.0
        return probs

    def sample(
        self,
        env_ids: torch.Tensor | Sequence[int] | None,
        family: str | Sequence[str] | Mapping[str, float],
    ) -> None:
        """Draw a new target for ``env_ids`` immediately (episode/reset use)."""
        ids = _ids(env_ids, self._num_envs, self._device)
        n = ids.numel()
        if n == 0:
            return
        probs = self._family_matrix(ids, family)
        self._family_probs[ids] = probs
        family_index = torch.multinomial(probs, 1, generator=self._generator).squeeze(-1)
        self._current_family[ids] = family_index
        pos, quat = self._draw_for_ids(ids, family_index)
        self._goal_pos[ids] = pos
        self._goal_quat[ids] = quat
        self._start_pos[ids] = pos
        self._start_quat[ids] = quat
        self._current_pos[ids] = pos
        self._current_quat[ids] = quat
        self._move_elapsed[ids] = self._move_duration
        self._timer[ids] = 0.0
        self._wait[ids] = self._resample_lo + (self._resample_hi - self._resample_lo) * self._rand((n,))
        self._initialized[ids] = True

    def set_target(
        self,
        env_ids: torch.Tensor | Sequence[int] | None,
        pos: torch.Tensor,
        quat: torch.Tensor,
        *,
        family: str | Sequence[str] | Mapping[str, float] | None = None,
    ) -> None:
        """Seed start=current=goal to a given pose (episode reset), optionally setting the future family mix."""
        ids = _ids(env_ids, self._num_envs, self._device)
        n = ids.numel()
        if n == 0:
            return
        pos = torch.as_tensor(pos, device=self._device, dtype=self._dtype)
        quat = torch.as_tensor(quat, device=self._device, dtype=self._dtype)
        if pos.shape[0] == self._num_envs and n != self._num_envs:
            pos, quat = pos[ids], quat[ids]
        if pos.shape != (n, 3) or quat.shape != (n, 4):
            raise ValueError(f"set_target expects pos ({n},3) and quat ({n},4), got {tuple(pos.shape)} and {tuple(quat.shape)}")
        quat = _normalize(quat)
        self._start_pos[ids] = pos
        self._goal_pos[ids] = pos
        self._current_pos[ids] = pos
        self._start_quat[ids] = quat
        self._goal_quat[ids] = quat
        self._current_quat[ids] = quat
        self._move_elapsed[ids] = self._move_duration
        self._timer[ids] = 0.0
        self._wait[ids] = self._resample_lo + (self._resample_hi - self._resample_lo) * self._rand((n,))
        self._initialized[ids] = True
        if family is not None:
            probs = self._family_matrix(ids, family)
            self._family_probs[ids] = probs
            self._current_family[ids] = torch.multinomial(
                probs, 1, generator=self._generator
            ).squeeze(-1)

    def step(self, dt: float) -> tuple[torch.Tensor, torch.Tensor]:
        """Advance timers; returns current position (N,3) and quaternion xyzw (N,4)."""
        if dt < 0.0:
            raise ValueError("dt must be non-negative")
        dt_f = float(dt)
        if dt_f == 0.0:
            return self._current_pos, self._current_quat

        active = self._initialized
        self._move_elapsed[active] = self._move_elapsed[active] + dt_f
        alpha = (self._move_elapsed / self._move_duration).clamp(0.0, 1.0)
        alpha_col = alpha.unsqueeze(-1)
        moving_pos = self._start_pos + alpha_col * (self._goal_pos - self._start_pos)
        moving_quat = quat_slerp(self._start_quat, self._goal_quat, alpha)
        done = self._move_elapsed >= self._move_duration
        moving_pos = torch.where(done.unsqueeze(-1), self._goal_pos, moving_pos)
        moving_quat = torch.where(done.unsqueeze(-1), self._goal_quat, moving_quat)
        self._current_pos = torch.where(active.unsqueeze(-1), moving_pos, self._current_pos)
        self._current_quat = torch.where(active.unsqueeze(-1), moving_quat, self._current_quat)

        self._timer[active] = self._timer[active] + dt_f
        due = active & (self._timer >= self._wait)
        for _ in range(64):
            if not bool(due.any()):
                break
            due_ids = torch.nonzero(due, as_tuple=False).squeeze(-1)
            probs = self._family_probs[due_ids]
            family_index = torch.multinomial(probs, 1, generator=self._generator).squeeze(-1)
            self._current_family[due_ids] = family_index
            pos, quat = self._draw_for_ids(due_ids, family_index)
            self._start_pos[due_ids] = self._current_pos[due_ids]
            self._start_quat[due_ids] = self._current_quat[due_ids]
            self._goal_pos[due_ids] = pos
            self._goal_quat[due_ids] = quat
            self._move_elapsed[due_ids] = 0.0
            self._timer[due_ids] = self._timer[due_ids] - self._wait[due_ids]
            self._wait[due_ids] = self._resample_lo + (self._resample_hi - self._resample_lo) * self._rand(
                (due_ids.numel(),)
            )
            due = active & (self._timer >= self._wait)
        return self._current_pos, self._current_quat

    def freeze(self, env_ids: torch.Tensor | Sequence[int] | None) -> None:
        """Keep the current target for ``env_ids``; later resamples are skipped."""
        ids = _ids(env_ids, self._num_envs, self._device)
        if ids.numel() > 0:
            self._wait[ids] = float("inf")

    def current(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Current smoothed position (N,3) and quaternion xyzw (N,4) in the heading frame."""
        return self._current_pos, self._current_quat

    def current_family(self) -> torch.Tensor:
        """Family index (N,) of each env's current goal; see FAMILIES for the order."""
        return self._current_family


__all__ = [
    "FAMILIES",
    "HandTargetSampler",
    "quat_from_axis_angle",
    "quat_from_euler_xyz",
    "quat_mul",
    "quat_rotate",
    "quat_slerp",
    "quat_to_matrix",
]

FAMILIES = _FAMILIES
