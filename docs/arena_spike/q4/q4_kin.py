"""ARX5 6-joint arm kinematics for the Q4 rigid-arm mode (PLAN C2): URDF FK, geometric Jacobian, DLS IK.

Pure NumPy + ``xml.etree``; no torch, no ``isaaclab``, no ``pxr`` at module scope, so every function is unit-testable
on the laptop. The default chain is read from the merged URDF at ``data/assets/go2_arx5/go2_arx5.urdf`` — the same
file ``scripts/convert_go2_arx5_urdf_to_usd.py`` converts into ``data/assets/go2_arx5/go2_arx5.usd``
(``DEFAULT_URDF = data/assets/go2_arx5/urdf/go2_arx5.urdf`` in that script is the *generated* merged file; the
checked-in copy is the one this module reads, and the runner verifies it against the live sim before using it).

Frames: everything is in the Go2 ``base`` body frame ("base frame", TRACE_SCHEMA.md). The chain starts at
``arm_mount_joint`` (fixed, ``(0, 0, 0.07)``) so the FK position is 0.07 m higher than a chain rooted at ``base_link``.

Inverse kinematics reproduce Lab's DLS step exactly (``isaaclab/controllers/differential_ik.py:254-257``)::

    delta_q = J^T (J J^T + lambda^2 I)^-1 * [pos_error, axis_angle_error]
    q_des   = q + delta_q

with ``lambda = ik_params["lambda_val"] = 0.01`` for ``ik_method="dls"``
(``isaaclab/controllers/differential_ik_cfg.py:98-105``, default; the embodiment cfg passes no ``ik_params`` —
``policy/manipulation/go2_arx5_stack/env_cfg.py:400-406``). The rotation error is
``axis_angle(q_des * q_cur^-1)`` (``isaaclab/utils/math.py:922-931``, ``:472-492``), xyzw quaternions throughout.

MEASURED validation of this FK against the sim on the laptop: at the stowed pose ``q = 0`` the E4 trace's first row
reports ``eef_z = 0.5615`` from a robot base at z 0.335 (``layout.py:36``) with gravity disabled and untouched arm
targets (``physics_dump.json`` of ``~/cerberus-results/q3_e/E4``), and :func:`forward_kinematics` at ``q = 0`` returns
``z = 0.2265`` — 0.335 + 0.2265 = 0.5615. The runner re-checks FK against the live pose on the box (2 mm gate).
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_URDF = REPO_ROOT / "data" / "assets" / "go2_arx5" / "go2_arx5.urdf"
if not DEFAULT_URDF.exists():  # clean checkout: the builder writes the generated file under urdf/ (review M2)
    DEFAULT_URDF = REPO_ROOT / "data" / "assets" / "go2_arx5" / "urdf" / "go2_arx5.urdf"
ARM_JOINT_NAMES: tuple[str, ...] = tuple(f"joint{i}" for i in range(1, 7))
TCP_LINK = "eef_link"
BASE_LINK = "base"
# Lab's DLS damping (differential_ik_cfg.py:98-105, "dls": {"lambda_val": 0.01}); the embodiment passes no override.
DEFAULT_LAMBDA = 0.01
FK_CHECK_TOL_M = 0.002  # PLAN/brief: refuse to proceed if FK and the live sim pose disagree by more than 2 mm


# ---------------------------------------------------------------------------------------------------------
# small linear algebra / quaternions (xyzw)
# ---------------------------------------------------------------------------------------------------------
def rpy_to_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """URDF ``rpy`` is a fixed-axis roll-pitch-yaw rotation: R = Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    return rz @ ry @ rx


def matrix_from_quat(quat) -> np.ndarray:
    x, y, z, w = (float(v) for v in quat)
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n == 0.0:
        raise ValueError("zero quaternion")
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def quat_from_matrix(matrix: np.ndarray) -> tuple[float, float, float, float]:
    m = np.asarray(matrix, dtype=float)
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    q = (x, y, z, w)
    n = math.sqrt(sum(v * v for v in q))
    return tuple(v / n for v in q)


def quat_mul(a, b) -> tuple[float, float, float, float]:
    ax, ay, az, aw = (float(v) for v in a)
    bx, by, bz, bw = (float(v) for v in b)
    return (
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    )


def quat_conjugate(a) -> tuple[float, float, float, float]:
    return (-float(a[0]), -float(a[1]), -float(a[2]), float(a[3]))


def quat_inv(a) -> tuple[float, float, float, float]:
    n = sum(float(v) * float(v) for v in a)
    if n == 0.0:
        raise ValueError("zero quaternion")
    c = quat_conjugate(a)
    return (c[0] / n, c[1] / n, c[2] / n, c[3] / n)


def quat_from_angle_axis(angle: float, axis) -> tuple[float, float, float, float]:
    ax = np.asarray(axis, dtype=float)
    n = float(np.linalg.norm(ax))
    if n == 0.0:
        raise ValueError("zero axis")
    ax = ax / n
    half = 0.5 * float(angle)
    s = math.sin(half)
    return (float(ax[0] * s), float(ax[1] * s), float(ax[2] * s), math.cos(half))


def axis_angle_from_quat(quat, eps: float = 1e-6) -> np.ndarray:
    """Lab's ``axis_angle_from_quat`` (``isaaclab/utils/math.py:472-492``): shortest arc, w >= 0."""
    q = np.asarray([float(v) for v in quat], dtype=float)
    q = q * (1.0 - 2.0 * (q[3] < 0.0))
    x, y, z, w = q
    sin_half = math.sqrt(x * x + y * y + z * z)
    if sin_half < eps:
        return 2.0 * np.array([x, y, z])  # Taylor: angle/sin(angle/2) -> 2
    angle = 2.0 * math.atan2(sin_half, w)
    return np.array([x, y, z]) * (angle / sin_half)


def yaw_from_quat(quat) -> float:
    """World yaw (third Euler angle) via the formula the recorder uses (``isaaclab/utils/math.py:461-464``)."""
    x, y, z, w = (float(v) for v in quat)
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def orientation_error(quat_des, quat_cur) -> np.ndarray:
    """Axis-angle of ``q_des * q_cur^-1`` — the same error the recorder feeds the state machine
    (``scripts/arena_mimic_go2_arx5.py:1246``)."""
    return axis_angle_from_quat(quat_mul(quat_des, quat_inv(quat_cur)))


# ---------------------------------------------------------------------------------------------------------
# the chain
# ---------------------------------------------------------------------------------------------------------
@dataclass
class Joint:
    name: str
    kind: str  # "revolute" | "prismatic" | "fixed"
    parent: str
    child: str
    origin_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0)
    origin_rpy: tuple[float, float, float] = (0.0, 0.0, 0.0)
    axis: tuple[float, float, float] = (0.0, 0.0, 1.0)
    lower: float | None = None
    upper: float | None = None

    @property
    def movable(self) -> bool:
        return self.kind in ("revolute", "prismatic")

    def matrix(self) -> np.ndarray:
        m = np.eye(4)
        m[:3, :3] = rpy_to_matrix(*self.origin_rpy)
        m[:3, 3] = self.origin_xyz
        return m


@dataclass
class ArmChain:
    joints: list[Joint] = field(default_factory=list)

    @property
    def dof_names(self) -> tuple[str, ...]:
        return tuple(j.name for j in self.joints if j.movable)

    @property
    def n(self) -> int:
        return sum(1 for j in self.joints if j.movable)

    def limits(self) -> tuple[np.ndarray, np.ndarray]:
        lower, upper = [], []
        for j in self.joints:
            if not j.movable:
                continue
            lower.append(-math.pi if j.lower is None else j.lower)
            upper.append(math.pi if j.upper is None else j.upper)
        return np.array(lower), np.array(upper)

    def fk_full(self, q) -> tuple[np.ndarray, list[tuple[np.ndarray, np.ndarray]]]:
        """Return ``(T_tcp, [(p_joint_i, z_axis_i), ...])`` in the base frame after applying ``q``.

        ``p_joint_i`` is the joint frame origin after the origin transform (before the joint's own rotation) and
        ``z_axis_i`` the joint axis in base coordinates — exactly what the geometric Jacobian needs.
        """
        q = np.asarray([float(v) for v in q], dtype=float)
        if q.size != self.n:
            raise ValueError(f"expected {self.n} joint values, got {q.size}")
        t = np.eye(4)
        frames: list[tuple[np.ndarray, np.ndarray]] = []
        k = 0
        for j in self.joints:
            t = t @ j.matrix()
            if j.movable:
                axis = np.asarray(j.axis, dtype=float)
                axis = axis / max(np.linalg.norm(axis), 1e-12)
                z = t[:3, :3] @ axis
                frames.append((t[:3, 3].copy(), z.copy()))
                if j.kind == "revolute":
                    r = np.eye(4)
                    r[:3, :3] = quat_to_matrix_local(quat_from_angle_axis(q[k], axis))
                    t = t @ r
                else:  # prismatic
                    tr = np.eye(4)
                    tr[:3, 3] = axis * q[k]
                    t = t @ tr
                k += 1
        return t, frames

    def fk(self, q) -> tuple[np.ndarray, tuple[float, float, float, float]]:
        t, _ = self.fk_full(q)
        return t[:3, 3].copy(), quat_from_matrix(t[:3, :3])

    def jacobian(self, q) -> np.ndarray:
        """Geometric Jacobian of the TCP frame origin in base coordinates, shape (6, n) — linear rows first."""
        t, frames = self.fk_full(q)
        p_eef = t[:3, 3]
        jac = np.zeros((6, self.n))
        q = np.asarray([float(v) for v in q], dtype=float)
        for i, (p_joint, z) in enumerate(frames):
            if self.joints_movable()[i].kind == "revolute":
                jac[0:3, i] = np.cross(z, p_eef - p_joint)
                jac[3:6, i] = z
            else:
                jac[0:3, i] = z
        return jac

    def joints_movable(self) -> list[Joint]:
        return [j for j in self.joints if j.movable]


def quat_to_matrix_local(quat) -> np.ndarray:
    return matrix_from_quat(quat)


def load_chain(urdf_path: str | Path | None = None, base_link: str = BASE_LINK,
               tcp_link: str = TCP_LINK) -> ArmChain:
    """Parse the URDF and return the fixed+movable joint list from ``base_link`` to ``tcp_link``."""
    path = Path(urdf_path) if urdf_path is not None else DEFAULT_URDF
    if not path.is_file():
        raise FileNotFoundError(f"URDF not found: {path}")
    root = ET.parse(path).getroot()
    by_child: dict[str, ET.Element] = {}
    for joint in root.findall("joint"):
        child = joint.find("child")
        if child is not None:
            by_child[child.get("link")] = joint
    chain_elems: list[ET.Element] = []
    link = tcp_link
    seen = set()
    while link != base_link:
        joint = by_child.get(link)
        if joint is None:
            raise ValueError(f"no joint has child link {link!r} (URDF {path})")
        name = joint.get("name")
        if name in seen:
            raise ValueError(f"cycle at joint {name!r}")
        seen.add(name)
        chain_elems.append(joint)
        link = joint.find("parent").get("link")
    chain_elems.reverse()

    joints: list[Joint] = []
    for elem in chain_elems:
        origin = elem.find("origin")
        xyz = tuple(float(v) for v in (origin.get("xyz", "0 0 0").split() if origin is not None else ["0", "0", "0"]))
        rpy = tuple(float(v) for v in (origin.get("rpy", "0 0 0").split() if origin is not None else ["0", "0", "0"]))
        axis_elem = elem.find("axis")
        axis = tuple(float(v) for v in (axis_elem.get("xyz").split() if axis_elem is not None else (0.0, 0.0, 1.0)))
        limit = elem.find("limit")
        lower = float(limit.get("lower")) if limit is not None and limit.get("lower") is not None else None
        upper = float(limit.get("upper")) if limit is not None and limit.get("upper") is not None else None
        joints.append(Joint(name=elem.get("name"), kind=elem.get("type"), parent=elem.find("parent").get("link"),
                            child=elem.find("child").get("link"), origin_xyz=xyz, origin_rpy=rpy, axis=axis,
                            lower=lower, upper=upper))
    chain = ArmChain(joints=joints)
    if chain.dof_names != ARM_JOINT_NAMES:
        raise ValueError(f"unexpected arm DOF order {chain.dof_names}; expected {ARM_JOINT_NAMES}")
    return chain


# ---------------------------------------------------------------------------------------------------------
# DLS IK
# ---------------------------------------------------------------------------------------------------------
def dls_delta(q, jac: np.ndarray, error: np.ndarray, lam: float = DEFAULT_LAMBDA) -> np.ndarray:
    """Lab's DLS step: ``J^T (J J^T + lambda^2 I)^-1 e`` (differential_ik.py:254-257). No k_val for dls."""
    if lam < 0.0:
        raise ValueError("lambda must be >= 0")
    jt = jac.T
    a = jac @ jt + (lam ** 2) * np.eye(jac.shape[0])
    try:
        return jt @ np.linalg.solve(a, error)
    except np.linalg.LinAlgError:
        return jt @ (np.linalg.pinv(a) @ error)


def clamp_joints(q, lower, upper) -> np.ndarray:
    return np.minimum(np.maximum(np.asarray(q, dtype=float), lower), upper)


def pose_error(chain: ArmChain, q, pos_des, quat_des):
    pos, quat = chain.fk(q)
    return np.concatenate([np.asarray(pos_des, dtype=float) - pos, orientation_error(quat_des, quat)])


def solve_ik(
    chain: ArmChain,
    pos_des,
    quat_des=None,
    q0=None,
    *,
    lam: float = DEFAULT_LAMBDA,
    iterations: int = 200,
    tol_pos_m: float = 2e-4,
    tol_rot_rad: float = 2e-3,
    max_step_rad: float = 0.25,
    gain: float = 1.0,
):
    """Damped-least-squares IK from ``q0``. Returns ``(q, info)``; ``info`` always says whether it converged.

    Each iteration is one Lab-DLS step (``dls_delta``) with the joint limits clamped afterwards, and the step is
    scaled down to ``max_step_rad`` so a far target cannot jump the arm through a singularity in one iteration.
    """
    lower, upper = chain.limits()
    q = clamp_joints(np.zeros(chain.n) if q0 is None else q0, lower, upper)
    best = None
    for i in range(int(iterations)):
        pos, quat = chain.fk(q)
        pos_err = np.asarray(pos_des, dtype=float) - pos
        rot_err = np.zeros(3) if quat_des is None else orientation_error(quat_des, quat)
        err = np.concatenate([pos_err, rot_err])
        score = float(np.linalg.norm(pos_err))
        if best is None or score < best[0]:
            best = (score, q.copy(), float(np.linalg.norm(rot_err)))
        if score <= tol_pos_m and float(np.linalg.norm(rot_err)) <= tol_rot_rad:
            return q, {"converged": True, "iterations": i, "pos_err_m": score,
                       "rot_err_rad": float(np.linalg.norm(rot_err)), "q": [float(v) for v in q]}
        dq = gain * dls_delta(q, chain.jacobian(q), err, lam)
        step = float(np.linalg.norm(dq))
        if step > max_step_rad:
            dq *= max_step_rad / step
        q = clamp_joints(q + dq, lower, upper)
    score, q_best, rot_best = best
    return q_best, {"converged": False, "iterations": int(iterations), "pos_err_m": score,
                    "rot_err_rad": rot_best, "q": [float(v) for v in q_best]}


def lift_trajectory(
    chain: ArmChain,
    q_grasp,
    height_m: float = 0.10,
    *,
    steps: int = 20,
    quat_des=None,
    lam: float = DEFAULT_LAMBDA,
) -> list[list[float]]:
    """Solve a vertical ``height_m`` lift once, in ``steps`` increments, from the grasp configuration.

    Returns the joint trajectory (``steps + 1`` rows, the first is ``q_grasp``). The z of every row is
    non-decreasing by construction: each increment solves from the previous row toward ``z + height/steps``.
    """
    if steps < 1:
        raise ValueError("steps must be >= 1")
    q = np.asarray(q_grasp, dtype=float)
    pos, quat = chain.fk(q)
    if quat_des is None:
        quat_des = quat
    traj = [[float(v) for v in q]]
    z0 = float(pos[2])
    for k in range(1, steps + 1):
        z = z0 + height_m * k / steps
        q, _info = solve_ik(chain, (float(pos[0]), float(pos[1]), z), quat_des, q0=q, lam=lam)
        traj.append([float(v) for v in q])
    return traj


def check_against_live(
    chain: ArmChain,
    q,
    pos_obs,
    quat_obs=None,
    *,
    tol_m: float = FK_CHECK_TOL_M,
    tol_rad: float = 0.05,
) -> dict:
    """Compare this FK with the live sim pose. ``ok=False`` means: do not use this model for the run."""
    pos, quat = chain.fk(q)
    dpos = np.asarray(pos_obs, dtype=float) - pos
    out = {
        "fk_pos": [round(float(v), 6) for v in pos],
        "obs_pos": [round(float(v), 6) for v in np.asarray(pos_obs, dtype=float)],
        "delta_m": [round(float(v), 6) for v in dpos],
        "delta_norm_m": round(float(np.linalg.norm(dpos)), 6),
        "tol_m": tol_m,
    }
    ok = float(np.linalg.norm(dpos)) <= tol_m
    if quat_obs is not None:
        rot = orientation_error(tuple(float(v) for v in quat_obs), quat)
        out["rot_err_rad"] = round(float(np.linalg.norm(rot)), 6)
        out["tol_rad"] = tol_rad
        ok = ok and float(np.linalg.norm(rot)) <= tol_rad
    out["ok"] = bool(ok)
    return out
