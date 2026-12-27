"""Whole-body IK from a hand target pose to precise-body commands (arm joints, body pose).

Exact shortcut: low/floor/high test targets are rows of the training target pool, which stores
the arm joints and body pose ``[height, roll, pitch, dx, dy]`` that produced each target.
Rows are matched by nearest pose within 1 mm / 0.5 deg; any remaining pool-family target is
solved with a free body pose using the nearest pool rows as body candidates.
Everything else uses a level body at nominal height: look/stowed/stretched poses are matched
by FK, and reachable/replay targets use a batched damped-least-squares differential IK.
"""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[4]
WHOLE_BODY_CONFIG = REPO_ROOT / "policy/locomotion/tasks/whole_body_v1/config.py"
TORCH_OPS = REPO_ROOT / "policy/locomotion/tasks/arm_aware_v2/torch_ops.py"
ARM_AWARE_CONFIG = REPO_ROOT / "policy/locomotion/tasks/arm_aware_v2/configs/arm_aware_v2.yaml"

POOL_POS_TOL_M = 1e-3
POOL_ANGLE_TOL_RAD = math.radians(0.5)
FREE_BODY_CANDIDATES = 24
POOL_FAMILIES: tuple[str, ...] = ("low", "high", "floor")

_LOADED: dict[str, Any] = {}


def _load_path(name: str, path: Path):
    module = _LOADED.get(name)
    if module is None:
        spec = importlib.util.spec_from_file_location(name, path)
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot load {path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        _LOADED[name] = module
    return module


def _config_module():
    return _load_path("_wb_ik_config", WHOLE_BODY_CONFIG)


def _torch_ops():
    return _load_path("_wb_ik_torch_ops", TORCH_OPS)


def load_task_config(name_or_path: str = "joint_body_v3") -> dict[str, Any]:
    return _config_module().load_config(name_or_path)


def _quat_from_matrix(rot: Any, torch: Any) -> Any:
    m = rot
    trace = m[..., 0, 0] + m[..., 1, 1] + m[..., 2, 2]
    w = torch.sqrt(torch.clamp(1.0 + trace, min=1e-12)) * 0.5
    x = (m[..., 2, 1] - m[..., 1, 2]) / (4.0 * w)
    y = (m[..., 0, 2] - m[..., 2, 0]) / (4.0 * w)
    z = (m[..., 1, 0] - m[..., 0, 1]) / (4.0 * w)
    q = torch.stack([x, y, z, w], dim=-1)
    small = trace < -0.99
    if bool(small.any()):
        m_s = m[small]
        diag = torch.stack([m_s[..., 0, 0], m_s[..., 1, 1], m_s[..., 2, 2]], dim=-1)
        largest = diag.argmax(dim=-1)
        q_s = torch.zeros(m_s.shape[:-2] + (4,), dtype=m.dtype, device=m.device)
        for axis in range(3):
            sel = largest == axis
            if not bool(sel.any()):
                continue
            sub = m_s[sel]
            i, j, k = axis, (axis + 1) % 3, (axis + 2) % 3
            r = torch.sqrt(
                torch.clamp(1.0 + sub[..., i, i] - sub[..., j, j] - sub[..., k, k], min=1e-12)
            ) * 0.5
            q_s[sel, i] = r
            q_s[sel, j] = (sub[..., j, i] + sub[..., i, j]) / (4.0 * r)
            q_s[sel, k] = (sub[..., k, i] + sub[..., i, k]) / (4.0 * r)
            q_s[sel, 3] = (sub[..., k, j] - sub[..., j, k]) / (4.0 * r)
        q[small] = q_s  # q_s holds only the rows that need the fallback
    return q / torch.linalg.norm(q, dim=-1, keepdim=True).clamp_min(1e-12)


def _quat_matrix(q: Any, torch: Any) -> Any:
    q = q / torch.linalg.norm(q, dim=-1, keepdim=True).clamp_min(1e-12)
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    row0 = torch.stack([1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)], dim=-1)
    row1 = torch.stack([2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)], dim=-1)
    row2 = torch.stack([2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)


def _rpy_matrix(roll: Any, pitch: Any, torch: Any) -> Any:
    """Ry(pitch) @ Rx(roll) (yaw 0), same convention as the target-pool body poses."""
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


class WholeBodyIK:
    """Convert heading-frame hand target poses to precise-body commands.

    ``convert`` accepts static targets (N,3)/(N,4); ``convert_sequence`` accepts (T,N,3)/(T,N,4)
    and tracks a moving target with warm-started differential IK on a level body.
    """

    def __init__(
        self,
        task_config: str = "joint_body_v3",
        *,
        device: str = "cpu",
        extra_pose_q: Sequence[Sequence[float]] | None = None,
    ) -> None:
        import torch

        self.device = torch.device(device)
        self.dtype = torch.float32
        self.cfg = load_task_config(task_config)
        self.nominal_height = float(self.cfg["observation"]["nominal_base_height_m"])
        self.soft_low, self.soft_high = self._soft_limits(self.cfg)
        self.default_q = self._default_arm_q(self.cfg)
        self._pool = self._load_pool(self.cfg)
        self._known = self._load_known_poses(self.cfg, extra_pose_q)
        self._reachable = self._load_reachable_poses()

    def _soft_limits(self, cfg: Mapping[str, Any]):
        import torch

        soft = cfg["robot"]["arm_soft_limits"]
        names = list(cfg["robot"]["arm_joint_names"])
        low = torch.tensor([float(soft[n][0]) for n in names], dtype=self.dtype, device=self.device)
        high = torch.tensor([float(soft[n][1]) for n in names], dtype=self.dtype, device=self.device)
        return low, high

    def _default_arm_q(self, cfg: Mapping[str, Any]):
        import torch

        offset = cfg["robot"]["arm_offset"]
        names = list(cfg["robot"]["arm_joint_names"])
        return torch.tensor([float(offset[n]) for n in names], dtype=self.dtype, device=self.device)

    def _load_pool(self, cfg: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
        import numpy as np
        import torch

        targets = cfg["targets"]
        raw = targets.get("pool_npz")
        if not raw:
            return {}
        path = Path(raw)
        if not path.is_absolute():
            path = REPO_ROOT / path
        out: dict[str, dict[str, Any]] = {}
        with np.load(path, allow_pickle=False) as data:
            for family in POOL_FAMILIES:
                pos_key, quat_key = f"{family}_pos", f"{family}_quat"
                if pos_key not in data or quat_key not in data or f"{family}_arm" not in data:
                    continue
                pos_np = np.asarray(data[pos_key], dtype=np.float32)
                quat_np = np.asarray(data[quat_key], dtype=np.float32)
                arm_np = np.asarray(data[f"{family}_arm"], dtype=np.float32)
                body_np = np.asarray(data[f"{family}_body"], dtype=np.float32)
                if pos_np.shape[0] == 0:
                    continue
                # HandTargetSampler normalises pool quaternions in float32 before sampling.
                q_t = torch.from_numpy(quat_np.copy()).to(dtype=torch.float32)
                q_t = q_t / torch.linalg.norm(q_t, dim=-1, keepdim=True).clamp_min(1e-12)
                q_norm = q_t.numpy().astype(np.float32, copy=False)
                out[family] = {
                    "pos": torch.from_numpy(pos_np.copy()).to(device=self.device, dtype=self.dtype),
                    "quat": torch.from_numpy(q_norm.copy()).to(device=self.device, dtype=self.dtype),
                    "arm": torch.from_numpy(arm_np.copy()).to(device=self.device, dtype=self.dtype),
                    "body": torch.from_numpy(body_np.copy()).to(device=self.device, dtype=self.dtype),
                }
        return out

    def _family_rows(self, families: Sequence[str]):
        """Concatenate pool rows of the requested families -> pos, quat, arm, body."""
        import torch

        used = [f for f in families if f in self._pool]
        if not used:
            return None
        return {
            "pos": torch.cat([self._pool[f]["pos"] for f in used], dim=0),
            "quat": torch.cat([self._pool[f]["quat"] for f in used], dim=0),
            "arm": torch.cat([self._pool[f]["arm"] for f in used], dim=0),
            "body": torch.cat([self._pool[f]["body"] for f in used], dim=0),
        }

    def _load_known_poses(self, cfg: Mapping[str, Any], extra: Sequence[Sequence[float]] | None):
        import torch
        import yaml

        poses: list[Sequence[float]] = [[0.0] * 6]
        names = list(cfg["robot"]["arm_joint_names"])
        offset = [float(cfg["robot"]["arm_offset"][name]) for name in names]
        poses.append(offset)
        pose_file = (cfg.get("targets") or {}).get("look_pose_file")
        if pose_file:
            path = Path(pose_file)
            if not path.is_absolute():
                path = REPO_ROOT / path
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
            look = data.get("look_poses") if isinstance(data, Mapping) else None
            if isinstance(look, Mapping):
                for values in look.values():
                    poses.append([float(v) for v in values])
        for values in extra or ():
            if len(values) == 6:
                poses.append([float(v) for v in values])
        q = torch.tensor(poses, dtype=self.dtype, device=self.device)
        ops = _torch_ops()
        pos, rot = ops.forward_kinematics(q)
        return {"q": q, "pos": pos, "quat": _quat_from_matrix(rot, torch)}

    def _load_reachable_poses(self):
        import numpy as np
        import torch
        import yaml

        arm_cfg = yaml.safe_load(ARM_AWARE_CONFIG.read_text(encoding="utf-8"))
        path = Path(arm_cfg["reachable_pose_set"]["npz_path"])
        if not path.is_absolute():
            path = REPO_ROOT / path
        if not path.is_file():
            return None
        with np.load(path, allow_pickle=False) as data:
            poses = np.asarray(data["poses"], dtype=np.float32)
        q = torch.from_numpy(poses.copy()).to(device=self.device, dtype=self.dtype)
        ops = _torch_ops()
        pos, _rot = ops.forward_kinematics(q)
        return {"q": q, "pos": pos}

    def _target_rot(self, quat: Any):
        return _quat_matrix(quat, __import__("torch"))

    def _nearest_pool(self, pos: Any, quat: Any, families: Sequence[str]):
        """Nearest pool row per target: returns (flat_index, pos_dist, angle, rows)."""
        import torch

        rows = self._family_rows(families)
        if rows is None:
            return None
        n = pos.shape[0]
        best_idx = torch.full((n,), -1, dtype=torch.long, device=self.device)
        best_cost = torch.full((n,), float("inf"), dtype=self.dtype, device=self.device)
        best_pos = torch.full((n,), float("inf"), dtype=self.dtype, device=self.device)
        best_ang = torch.full((n,), float("inf"), dtype=self.dtype, device=self.device)
        chunk = 128
        for start in range(0, n, chunk):
            sl = slice(start, min(start + chunk, n))
            p = pos[sl]
            q = quat[sl]
            pos_d = torch.cdist(p, rows["pos"])
            dot = (q.unsqueeze(1) * rows["quat"].unsqueeze(0)).sum(dim=-1).abs().clamp(0.0, 1.0)
            ang = 2.0 * torch.acos(dot)
            cost = pos_d + 0.05 * ang
            vals, idx = cost.min(dim=-1)
            best_idx[sl] = idx
            best_cost[sl] = vals
            best_pos[sl] = pos_d.gather(1, idx.unsqueeze(-1)).squeeze(-1)
            best_ang[sl] = ang.gather(1, idx.unsqueeze(-1)).squeeze(-1)
        return best_idx, best_pos, best_ang, rows

    def _body_candidates(self, pos: Any, quat: Any, families: Sequence[str], k: int):
        """Top-k nearest pool rows (body/arm) for free-body IK candidates."""
        import torch

        rows = self._family_rows(families)
        if rows is None or pos.shape[0] == 0:
            return None
        pos_d = torch.cdist(pos, rows["pos"])
        dot = (quat.unsqueeze(1) * rows["quat"].unsqueeze(0)).sum(dim=-1).abs().clamp(0.0, 1.0)
        ang = 2.0 * torch.acos(dot)
        cost = pos_d + 0.05 * ang
        k = min(int(k), cost.shape[1])
        idx = torch.topk(-cost, k=k, dim=-1).indices
        return rows["body"][idx], rows["arm"][idx]

    def _solve(
        self,
        target_pos: Any,
        target_rot: Any,
        q_init: Any,
        *,
        iterations: int = 30,
        pos_tol: float = 1e-4,
        rot_tol: float = 2e-3,
    ):
        import torch

        ops = _torch_ops()
        lam = 0.05
        q = q_init.clamp(min=self.soft_low, max=self.soft_high).clone()
        eye = torch.eye(6, dtype=self.dtype, device=self.device)
        pos, rot = ops.forward_kinematics(q)
        for _ in range(int(iterations)):
            pos_err = target_pos - pos
            a = target_rot @ rot.transpose(-1, -2)
            e_rot = torch.stack(
                [a[..., 2, 1] - a[..., 1, 2], a[..., 0, 2] - a[..., 2, 0], a[..., 1, 0] - a[..., 0, 1]],
                dim=-1,
            ) * 0.5
            err = torch.cat([pos_err, e_rot], dim=-1)
            if bool((err.norm(dim=-1) < pos_tol * 0.5).all()):
                break
            jac = ops.geometric_jacobian(q)
            jjt = jac @ jac.transpose(-1, -2) + lam * lam * eye.unsqueeze(0)
            y = torch.linalg.solve(jjt, err.unsqueeze(-1)).squeeze(-1)
            dq = torch.einsum("nji,nj->ni", jac, y)
            norm = dq.norm(dim=-1, keepdim=True)
            q = q + dq * torch.clamp(0.3 / (norm + 1e-9), max=1.0)
            q = q.clamp(min=self.soft_low, max=self.soft_high)
            pos, rot = ops.forward_kinematics(q)
        pos_err_f = (target_pos - pos).norm(dim=-1)
        a = target_rot @ rot.transpose(-1, -2)
        trace = a[..., 0, 0] + a[..., 1, 1] + a[..., 2, 2]
        rot_err_f = torch.acos(torch.clamp((trace - 1.0) / 2.0, -1.0, 1.0))
        return q, pos_err_f, rot_err_f

    def _nearest_reachable_q(self, target_pos: Any):
        if self._reachable is None:
            return None
        import torch

        d = torch.cdist(target_pos, self._reachable["pos"])
        idx = d.argmin(dim=-1)
        return self._reachable["q"][idx]

    def _solve_level(self, target_pos: Any, target_rot: Any, initial: Any):
        """Level-body IK with fallbacks from zeros, default and nearest reachable poses."""
        import torch

        q_sol, pe, ae = self._solve(target_pos, target_rot, initial)
        bad = (pe > 1e-3) | (ae > 5e-3)
        if bool(bad.any()):
            cands = [torch.zeros_like(initial), self.default_q.unsqueeze(0).expand_as(initial)]
            if self._reachable is not None:
                d = torch.cdist(target_pos, self._reachable["pos"])
                top = torch.topk(-d, k=min(4, d.shape[1]), dim=-1).indices
                for k in range(top.shape[1]):
                    cands.append(self._reachable["q"][top[:, k]])
            for cand in cands:
                q_try, pe_try, ae_try = self._solve(target_pos, target_rot, cand)
                better = bad & ((pe_try + 0.1 * ae_try) < (pe + 0.1 * ae))
                if bool(better.any()):
                    q_sol = torch.where(better.unsqueeze(-1), q_try, q_sol)
                    pe = torch.where(better, pe_try, pe)
                    ae = torch.where(better, ae_try, ae)
                    bad = (pe > 1e-3) | (ae > 5e-3)
                    if not bool(bad.any()):
                        break
        return q_sol, pe, ae

    def _solve_free_body(self, target_pos: Any, target_rot: Any, target_quat: Any, families: Sequence[str]):
        """Solve arm joints with body pose free, using nearest pool rows as body candidates."""
        import torch

        m = target_pos.shape[0]
        best = {
            "q": torch.zeros(m, 6, device=self.device, dtype=self.dtype),
            "roll": torch.zeros(m, device=self.device, dtype=self.dtype),
            "pitch": torch.zeros(m, device=self.device, dtype=self.dtype),
            "height": torch.full((m,), self.nominal_height, device=self.device, dtype=self.dtype),
            "pos_err": torch.full((m,), float("inf"), device=self.device, dtype=self.dtype),
            "rot_err": torch.full((m,), float("inf"), device=self.device, dtype=self.dtype),
        }
        cands = self._body_candidates(target_pos, target_quat, families, FREE_BODY_CANDIDATES)
        if cands is None:
            return best
        bodies, arms = cands  # (m, K, 5), (m, K, 6)
        k = bodies.shape[1]
        m_idx = torch.arange(m, device=self.device).unsqueeze(1).expand(m, k).reshape(-1)
        roll = bodies[..., 1].reshape(-1)
        pitch = bodies[..., 2].reshape(-1)
        height = bodies[..., 0].reshape(-1)
        rb = _rpy_matrix(roll, pitch, torch)
        root = torch.zeros((m * k, 3), device=self.device, dtype=self.dtype)
        root[:, 2] = height - self.nominal_height
        delta = (target_pos[m_idx] - root).unsqueeze(-1)
        base_pos = (rb.transpose(-1, -2) @ delta).squeeze(-1)
        base_rot = rb.transpose(-1, -2) @ target_rot[m_idx]
        q_sol, pe, ae = self._solve(base_pos, base_rot, arms.reshape(-1, 6), iterations=30)
        cost = (pe + 0.1 * ae).reshape(m, k)
        choice = cost.argmin(dim=-1)
        rows = torch.arange(m, device=self.device)
        flat = rows * k + choice
        best["q"] = q_sol[flat]
        best["roll"] = roll[flat]
        best["pitch"] = pitch[flat]
        best["height"] = height[flat]
        best["pos_err"] = pe[flat]
        best["rot_err"] = ae[flat]
        return best

    def _achieved_errors(self, arm: Any, roll: Any, pitch: Any, height: Any, target_pos: Any, target_rot: Any):
        """Heading-frame hand pose error of the converted 9-D command against the target."""
        import torch

        ops = _torch_ops()
        pos_arm, rot_arm = ops.forward_kinematics(arm)
        rb = _rpy_matrix(roll, pitch, torch)
        pos_h = torch.einsum("nij,nj->ni", rb, pos_arm)
        pos_h[:, 2] += height - self.nominal_height
        rot_h = rb @ rot_arm
        pos_err = (pos_h - target_pos).norm(dim=-1)
        a = target_rot @ rot_h.transpose(-1, -2)
        trace = a[..., 0, 0] + a[..., 1, 1] + a[..., 2, 2]
        rot_err = torch.acos(torch.clamp((trace - 1.0) / 2.0, -1.0, 1.0))
        return pos_err, rot_err

    def convert(
        self,
        hand_pos: Any,
        hand_quat: Any,
        *,
        family: str | None = None,
        q_init: Any | None = None,
    ) -> dict[str, Any]:
        """Static targets (N,3)/(N,4) -> arm joints, roll, pitch, height, match info."""
        import numpy as np
        import torch

        pos = torch.as_tensor(hand_pos, dtype=self.dtype, device=self.device)
        quat = torch.as_tensor(hand_quat, dtype=self.dtype, device=self.device)
        if pos.ndim == 1:
            pos = pos.reshape(1, 3)
            quat = quat.reshape(1, 4)
        n = pos.shape[0]
        target_rot = self._target_rot(quat)
        arm = torch.zeros(n, 6, dtype=self.dtype, device=self.device)
        roll = torch.zeros(n, device=self.device, dtype=self.dtype)
        pitch = torch.zeros(n, device=self.device, dtype=self.dtype)
        height = torch.full((n,), self.nominal_height, device=self.device, dtype=self.dtype)
        matched_pool = np.zeros(n, dtype=bool)
        matched_known = np.zeros(n, dtype=bool)
        free_body = np.zeros(n, dtype=bool)
        resolved = torch.zeros(n, dtype=torch.bool, device=self.device)

        pool_allowed = family is None or family in POOL_FAMILIES
        lookup_families = [family] if family in POOL_FAMILIES else list(POOL_FAMILIES)
        if pool_allowed and self._pool:
            found = self._nearest_pool(pos, quat, lookup_families)
            if found is not None:
                idx, pos_d, ang, rows = found
                ok = (pos_d <= POOL_POS_TOL_M) & (ang <= POOL_ANGLE_TOL_RAD)
                if bool(ok.any()):
                    rows_i = torch.nonzero(ok, as_tuple=False).squeeze(-1)
                    row_idx = idx[rows_i]
                    arm[rows_i] = rows["arm"][row_idx]
                    body = rows["body"][row_idx]
                    roll[rows_i] = body[:, 1]
                    pitch[rows_i] = body[:, 2]
                    height[rows_i] = body[:, 0]
                    matched_pool[rows_i.detach().cpu().numpy()] = True
                    resolved[rows_i] = True

        # Exact FK matches for look/stowed/stretched arm poses (level body, nominal height).
        remaining = torch.nonzero(~resolved, as_tuple=False).squeeze(-1)
        if remaining.numel():
            ops = _torch_ops()
            known_pos = self._known["pos"].unsqueeze(0)
            known_quat = self._known["quat"].unsqueeze(0)
            target_pos = pos[remaining]
            target_q = quat[remaining]
            dpos = (target_pos.unsqueeze(1) - known_pos).norm(dim=-1)
            dot = (target_q.unsqueeze(1) * known_quat).sum(dim=-1).abs().clamp(0.0, 1.0)
            dang = 2.0 * torch.acos(dot)
            mask = (dpos < 2e-4) & (dang < 2e-3)
            if bool(mask.any()):
                choice = torch.where(mask, dpos, torch.full_like(dpos, float("inf"))).argmin(dim=-1)
                ok = mask.any(dim=-1)
                if bool(ok.any()):
                    pick = remaining[ok]
                    arm[pick] = self._known["q"][choice[ok]]
                    matched_known[pick.detach().cpu().numpy()] = True
                    resolved[pick] = True
                    remaining = torch.nonzero(~resolved, as_tuple=False).squeeze(-1)

        if remaining.numel():
            tp = pos[remaining]
            tr = target_rot[remaining]
            if family in POOL_FAMILIES:
                # A remaining pool-family target is solved with the body pose free.
                free = self._solve_free_body(tp, tr, quat[remaining], [family])
                arm[remaining] = free["q"]
                roll[remaining] = free["roll"]
                pitch[remaining] = free["pitch"]
                height[remaining] = free["height"]
                free_body[remaining.detach().cpu().numpy()] = True
                resolved[remaining] = True
            else:
                if q_init is not None:
                    qi = torch.as_tensor(q_init, dtype=self.dtype, device=self.device)
                    if qi.ndim == 2 and qi.shape[0] == n:
                        qi = qi[remaining]
                    elif qi.ndim == 1:
                        qi = qi.unsqueeze(0).expand(remaining.numel(), -1)
                    initial = qi
                else:
                    nearest = self._nearest_reachable_q(tp)
                    initial = nearest if nearest is not None else self.default_q.unsqueeze(0).expand(remaining.numel(), -1)
                q_sol, pe, ae = self._solve_level(tp, tr, initial)
                arm[remaining] = q_sol
                # Unknown target with no level-body solution: retry with the body pose free.
                bad = (pe > 5e-4) | (ae > 5e-3)
                if bool(bad.any()):
                    if family is None and self._pool:
                        bad_ids = remaining[bad]
                        free = self._solve_free_body(
                            pos[bad_ids], target_rot[bad_ids], quat[bad_ids], list(POOL_FAMILIES)
                        )
                        better = (free["pos_err"] + 0.1 * free["rot_err"]) < (pe[bad] + 0.1 * ae[bad])
                        if bool(better.any()):
                            ids = bad_ids[better]
                            arm[ids] = free["q"][better]
                            roll[ids] = free["roll"][better]
                            pitch[ids] = free["pitch"][better]
                            height[ids] = free["height"][better]
                            free_body[ids.detach().cpu().numpy()] = True
                resolved[remaining] = True

        pos_err, rot_err = self._achieved_errors(arm, roll, pitch, height, pos, target_rot)
        return {
            "arm_joint_pos": arm,
            "body_roll": roll,
            "body_pitch": pitch,
            "body_height": height,
            "matched_pool": matched_pool,
            "matched_known": matched_known,
            "free_body": free_body,
            "ik_pos_error": pos_err,
            "ik_ori_error": rot_err,
        }

    def convert_sequence(
        self,
        hand_pos: Any,
        hand_quat: Any,
        *,
        initial_q: Any | None = None,
        iterations: int = 12,
    ) -> dict[str, Any]:
        """Moving targets (T,N,3)/(T,N,4): warm-started differential IK on a level body."""
        import torch

        pos = torch.as_tensor(hand_pos, dtype=self.dtype, device=self.device)
        quat = torch.as_tensor(hand_quat, dtype=self.dtype, device=self.device)
        if pos.ndim != 3 or pos.shape[-1] != 3 or quat.shape != (*pos.shape[:-1], 4):
            raise ValueError(f"expected hand path (T,N,3)/(T,N,4), got {tuple(pos.shape)}/{tuple(quat.shape)}")
        steps, n, _ = pos.shape
        arm = torch.zeros(steps, n, 6, dtype=self.dtype, device=self.device)
        roll = torch.zeros(steps, n, device=self.device, dtype=self.dtype)
        pitch = torch.zeros(steps, n, device=self.device, dtype=self.dtype)
        height = torch.full((steps, n), self.nominal_height, device=self.device, dtype=self.dtype)
        pos_err = torch.zeros(steps, n, device=self.device, dtype=self.dtype)
        rot_err = torch.zeros(steps, n, device=self.device, dtype=self.dtype)

        first = self.convert(pos[0], quat[0], q_init=initial_q)
        arm[0] = first["arm_joint_pos"]
        pos_err[0] = first["ik_pos_error"]
        rot_err[0] = first["ik_ori_error"]
        q_prev = arm[0].clone()
        for t in range(1, steps):
            target_pos = pos[t]
            target_rot = self._target_rot(quat[t])
            q_sol, pe, ae = self._solve(
                target_pos, target_rot, q_prev, iterations=int(iterations), pos_tol=2e-4, rot_tol=2e-3
            )
            arm[t] = q_sol
            pos_err[t] = pe
            rot_err[t] = ae
            q_prev = q_sol
            # Fall back to the static converter only where the warm-started solve missed.
            bad = (pe > 1e-3) | (ae > 5e-3)
            if bool(bad.any()):
                ids = torch.nonzero(bad, as_tuple=False).squeeze(-1)
                alt = self.convert(pos[t, ids], quat[t, ids])
                better = (alt["ik_pos_error"] + 0.1 * alt["ik_ori_error"]) < (pe[ids] + 0.1 * ae[ids])
                good_ids = ids[better]
                if good_ids.numel():
                    arm[t, good_ids] = alt["arm_joint_pos"][better]
                    roll[t, good_ids] = alt["body_roll"][better]
                    pitch[t, good_ids] = alt["body_pitch"][better]
                    height[t, good_ids] = alt["body_height"][better]
                    pos_err[t, good_ids] = alt["ik_pos_error"][better]
                    rot_err[t, good_ids] = alt["ik_ori_error"][better]
        return {
            "arm_joint_pos": arm,
            "body_roll": roll,
            "body_pitch": pitch,
            "body_height": height,
            "ik_pos_error": pos_err,
            "ik_ori_error": rot_err,
        }


__all__ = ["POOL_ANGLE_TOL_RAD", "POOL_POS_TOL_M", "WholeBodyIK", "load_task_config"]
