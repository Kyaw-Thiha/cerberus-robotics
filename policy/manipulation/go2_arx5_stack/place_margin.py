"""Pure-numpy ARX5 FK, damped-least-squares IK and scripted-waypoint simulation for joint6 margin analysis.

No torch, no scipy, no isaaclab. The URDF is the fused Go2 + ARX5 chain in ``data/assets/go2_arx5``;
it is parsed at call time (no kinematic numbers are copied into this file). Joint limits come from
``common.cerberus_description.go2_arx5_spec.ARX5_JOINT_LIMITS_RAD``.

The controller model mirrors the pinned Isaac Lab 3.0 relative-pose DLS action used by the q5 stack
recorder (``DifferentialInverseKinematicsActionCfg(command_type="pose", use_relative_mode=True,
ik_method="dls")``, ``scale=layout.IK_ACTION_SCALE``, default ``lambda_val=0.01``):

* ``ee_pos_des = ee_pos_cur + scale * action_pos`` and
  ``ee_quat_des = quat_from_angle_axis(scale * action_rot) * ee_quat_cur`` (``apply_delta_pose``);
* ``delta_q = J^T (J J^T + lambda^2 I)^-1 [pos_err, axis_angle(q_des * q_cur^-1)]``;
* ``q_target = q_cur + delta_q``.

The plant is an **INFERRED** kinematic approximation: one control step integrates ``q +=
tracking * delta_q`` and clamps to the hard joint limits, with no PD actuator lag, gravity, contact or
collision. This reproduces the IK configuration and negative joint6 margin of the failed q5 run
(MEASURED: q6 soft-limit margin -0.10..-0.157 rad) to within a few hundredths of a radian, but not the
exact step timing of the simulated arm.
"""

from __future__ import annotations

import math
import os
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from common.cerberus_description.go2_arx5_spec import (
    ARX5_ARM_JOINTS,
    ARX5_JOINT_LIMITS_RAD,
)

from . import layout
from .waypoints import Phase, PickPlaceConfig, ScriptedPickPlace

# Isaac Lab stock UNITREE_GO2_CFG soft_joint_pos_limit_factor (see
# third_party/IsaacLab-Arena/submodules/IsaacLab/source/isaaclab_assets/isaaclab_assets/robots/unitree.py:170;
# kept by common/cerberus_description/go2_arx5_cfg.py:85).
DEFAULT_SOFT_LIMIT_FACTOR = 0.9
DEFAULT_LAMBDA = 0.01
BASE_LINK = "base"
TCP_LINK = "eef_link"
JOINT6_INDEX = 5
PLATE_APPROACH_PHASES: tuple[Phase, ...] = (
    Phase.ABOVE_PLACE,
    Phase.DESCEND_PLACE,
    Phase.OPEN,
    Phase.RETREAT,
)
PLATE_APPROACH_PHASE_NAMES = tuple(p.value for p in PLATE_APPROACH_PHASES)


# ---------------------------------------------------------------------------------------------------------
# URDF path / chain
# ---------------------------------------------------------------------------------------------------------
def urdf_candidates() -> list[Path]:
    """URDF locations checked in order (env override, repo data, sibling checkout data)."""
    repo_root = Path(__file__).resolve().parents[3]
    out: list[Path] = []
    override = os.environ.get("CERBERUS_GO2_ARX5_URDF")
    if override:
        out.append(Path(override))
    out.extend(
        [
            repo_root / "data" / "assets" / "go2_arx5" / "urdf" / "go2_arx5.urdf",
            repo_root / "data" / "assets" / "go2_arx5" / "go2_arx5.urdf",
        ]
    )
    # Worktrees do not carry the gitignored data/ directory; look at sibling checkouts on the laptop.
    parent = repo_root.parent
    if parent.is_dir():
        for rel in (
            "*/data/assets/go2_arx5/urdf/go2_arx5.urdf",
            "*/data/assets/go2_arx5/go2_arx5.urdf",
        ):
            out.extend(sorted(parent.glob(rel)))
    return out


def resolve_urdf_path(path: str | Path | None = None) -> Path:
    """First existing URDF path; raises ``FileNotFoundError`` listing what was checked."""
    if path is not None:
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"URDF not found: {p}")
        return p
    candidates = urdf_candidates()
    for p in candidates:
        if p.is_file():
            return p
    raise FileNotFoundError(f"ARX5 URDF not found; checked: {[str(p) for p in candidates]}")


def rpy_to_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """URDF fixed-axis roll-pitch-yaw: R = Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    return rz @ ry @ rx


def matrix_from_quat(quat: Sequence[float]) -> np.ndarray:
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
    return tuple(v / n for v in q)  # type: ignore[return-value]


def quat_mul(a: Sequence[float], b: Sequence[float]) -> tuple[float, float, float, float]:
    ax, ay, az, aw = (float(v) for v in a)
    bx, by, bz, bw = (float(v) for v in b)
    return (
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    )


def quat_conjugate(a: Sequence[float]) -> tuple[float, float, float, float]:
    return (-float(a[0]), -float(a[1]), -float(a[2]), float(a[3]))


def quat_inv(a: Sequence[float]) -> tuple[float, float, float, float]:
    n = sum(float(v) * float(v) for v in a)
    if n == 0.0:
        raise ValueError("zero quaternion")
    c = quat_conjugate(a)
    return (c[0] / n, c[1] / n, c[2] / n, c[3] / n)


def quat_from_angle_axis(angle: float, axis: Sequence[float]) -> tuple[float, float, float, float]:
    ax0, ax1, ax2 = (float(axis[0]), float(axis[1]), float(axis[2]))
    n = math.sqrt(ax0 * ax0 + ax1 * ax1 + ax2 * ax2)
    if n == 0.0:
        raise ValueError("zero axis")
    ax0, ax1, ax2 = ax0 / n, ax1 / n, ax2 / n
    half = 0.5 * float(angle)
    s = math.sin(half)
    return (ax0 * s, ax1 * s, ax2 * s, math.cos(half))


def axis_angle_from_quat(quat: Sequence[float], eps: float = 1e-6) -> np.ndarray:
    """Shortest-arc axis-angle, matching Lab's ``axis_angle_from_quat`` (w >= 0)."""
    q = np.asarray([float(v) for v in quat], dtype=float)
    q = q * (1.0 - 2.0 * (q[3] < 0.0))
    x, y, z, w = q
    sin_half = math.sqrt(x * x + y * y + z * z)
    if sin_half < eps:
        return 2.0 * np.array([x, y, z])
    angle = 2.0 * math.atan2(sin_half, w)
    return np.array([x, y, z]) * (angle / sin_half)


def orientation_error(quat_des: Sequence[float], quat_cur: Sequence[float]) -> np.ndarray:
    """Axis-angle of ``q_des * q_cur^-1`` (the error Lab's pose IK uses)."""
    return axis_angle_from_quat(quat_mul(quat_des, quat_inv(quat_cur)))


def rotation_matrix(axis: Sequence[float], angle: float) -> np.ndarray:
    """Rodrigues rotation about a unit axis."""
    ax0, ax1, ax2 = (float(axis[0]), float(axis[1]), float(axis[2]))
    n = math.sqrt(ax0 * ax0 + ax1 * ax1 + ax2 * ax2)
    if n == 0.0:
        raise ValueError("zero axis")
    ax0, ax1, ax2 = ax0 / n, ax1 / n, ax2 / n
    k = np.array([[0.0, -ax2, ax1], [ax2, 0.0, -ax0], [-ax1, ax0, 0.0]])
    return np.eye(3) + math.sin(angle) * k + (1.0 - math.cos(angle)) * (k @ k)


@dataclass(frozen=True)
class JointSpec:
    name: str
    kind: str
    parent: str
    child: str
    origin_xyz: tuple[float, float, float]
    origin_rotation: np.ndarray
    axis: tuple[float, float, float]
    lower: float | None
    upper: float | None

    @property
    def movable(self) -> bool:
        return self.kind in ("revolute", "prismatic")


@dataclass
class ArmKinematics:
    """The fixed + movable joints from the Go2 ``base`` link to ``eef_link``."""

    joints: list[JointSpec]
    urdf_path: Path
    hard_lower: np.ndarray
    hard_upper: np.ndarray

    @property
    def dof_names(self) -> tuple[str, ...]:
        return tuple(j.name for j in self.joints if j.movable)

    @property
    def n(self) -> int:
        return len(self.dof_names)

    def fk_full(self, q: Sequence[float]) -> tuple[np.ndarray, list[tuple[np.ndarray, np.ndarray]]]:
        """Return ``(T_tcp, [(p_joint_i, z_axis_i), ...])`` in the base frame."""
        q = np.asarray([float(v) for v in q], dtype=float)
        if q.size != self.n:
            raise ValueError(f"expected {self.n} joint values, got {q.size}")
        t = np.eye(4)
        frames: list[tuple[np.ndarray, np.ndarray]] = []
        k = 0
        for joint in self.joints:
            rot = t[:3, :3].copy()
            t[:3, 3] = t[:3, 3] + rot @ np.asarray(joint.origin_xyz, dtype=float)
            t[:3, :3] = rot @ joint.origin_rotation
            if joint.movable:
                axis = np.asarray(joint.axis, dtype=float)
                norm = math.sqrt(float(axis[0]) ** 2 + float(axis[1]) ** 2 + float(axis[2]) ** 2)
                axis = axis / max(norm, 1e-12)
                z_axis = t[:3, :3] @ axis
                frames.append((t[:3, 3].copy(), z_axis.copy()))
                if joint.kind == "revolute":
                    rot = rotation_matrix(axis, float(q[k]))
                    t[:3, :3] = t[:3, :3] @ rot
                else:  # prismatic
                    t[:3, 3] = t[:3, 3] + z_axis * float(q[k])
                k += 1
        return t, frames

    def fk(self, q: Sequence[float]) -> tuple[np.ndarray, tuple[float, float, float, float]]:
        t, _ = self.fk_full(q)
        return t[:3, 3].copy(), quat_from_matrix(t[:3, :3])

    def jacobian(self, q: Sequence[float]) -> np.ndarray:
        """Geometric Jacobian (6, n) of the TCP origin in base coordinates; linear rows first."""
        t, frames = self.fk_full(q)
        return self._jacobian_from_frames(t[:3, 3], frames)

    def fk_jacobian(
        self, q: Sequence[float]
    ) -> tuple[np.ndarray, tuple[float, float, float, float], np.ndarray]:
        """FK pose and Jacobian from one chain walk (faster than ``fk`` + ``jacobian``)."""
        t, frames = self.fk_full(q)
        pos = t[:3, 3].copy()
        quat = quat_from_matrix(t[:3, :3])
        jac = self._jacobian_from_frames(pos, frames)
        return pos, quat, jac

    def _jacobian_from_frames(
        self,
        pos: np.ndarray,
        frames: list[tuple[np.ndarray, np.ndarray]],
    ) -> np.ndarray:
        jac = np.zeros((6, self.n))
        movable = [j for j in self.joints if j.movable]
        for i, (p_joint, z_axis) in enumerate(frames):
            if movable[i].kind == "revolute":
                vx = float(pos[0] - p_joint[0])
                vy = float(pos[1] - p_joint[1])
                vz = float(pos[2] - p_joint[2])
                zx, zy, zz = float(z_axis[0]), float(z_axis[1]), float(z_axis[2])
                jac[0, i] = zy * vz - zz * vy
                jac[1, i] = zz * vx - zx * vz
                jac[2, i] = zx * vy - zy * vx
                jac[3:6, i] = z_axis
            else:
                jac[0:3, i] = z_axis
        return jac


def load_chain(urdf_path: str | Path | None = None) -> ArmKinematics:
    """Parse the fused URDF chain from ``base`` to ``eef_link`` and attach spec joint limits."""
    path = resolve_urdf_path(urdf_path)
    root = ET.parse(path).getroot()
    by_child: dict[str, ET.Element] = {}
    for joint in root.findall("joint"):
        child = joint.find("child")
        if child is not None:
            by_child[child.get("link")] = joint
    chain_elems: list[ET.Element] = []
    link = TCP_LINK
    seen: set[str] = set()
    while link != BASE_LINK:
        elem = by_child.get(link)
        if elem is None:
            raise ValueError(f"no joint has child link {link!r} in {path}")
        name = elem.get("name")
        if name in seen:
            raise ValueError(f"cycle at joint {name!r}")
        seen.add(name)
        chain_elems.append(elem)
        link = elem.find("parent").get("link")
    chain_elems.reverse()

    joints: list[JointSpec] = []
    for elem in chain_elems:
        origin = elem.find("origin")
        xyz = tuple(
            float(v)
            for v in (
                (origin.get("xyz", "0 0 0") if origin is not None else "0 0 0").split()
            )
        )
        rpy = tuple(
            float(v)
            for v in (
                (origin.get("rpy", "0 0 0") if origin is not None else "0 0 0").split()
            )
        )
        axis_elem = elem.find("axis")
        axis = tuple(
            float(v)
            for v in (
                axis_elem.get("xyz").split()
                if axis_elem is not None
                else ("0", "0", "1")
            )
        )
        limit = elem.find("limit")
        lower = (
            float(limit.get("lower"))
            if limit is not None and limit.get("lower") is not None
            else None
        )
        upper = (
            float(limit.get("upper"))
            if limit is not None and limit.get("upper") is not None
            else None
        )
        joints.append(
            JointSpec(
                name=elem.get("name"),
                kind=elem.get("type"),
                parent=elem.find("parent").get("link"),
                child=elem.find("child").get("link"),
                origin_xyz=xyz,  # type: ignore[arg-type]
                origin_rotation=rpy_to_matrix(*rpy),
                axis=axis,  # type: ignore[arg-type]
                lower=lower,
                upper=upper,
            )
        )
    dof_names = tuple(j.name for j in joints if j.movable)
    if dof_names != ARX5_ARM_JOINTS:
        raise ValueError(
            f"unexpected arm DOF order {dof_names}; expected {ARX5_ARM_JOINTS}"
        )
    lower = np.array([ARX5_JOINT_LIMITS_RAD[n][0] for n in dof_names], dtype=float)
    upper = np.array([ARX5_JOINT_LIMITS_RAD[n][1] for n in dof_names], dtype=float)
    return ArmKinematics(joints=joints, urdf_path=path, hard_lower=lower, hard_upper=upper)


# ---------------------------------------------------------------------------------------------------------
# DLS IK and soft-limit margins
# ---------------------------------------------------------------------------------------------------------
def dls_delta(jacobian: np.ndarray, error: np.ndarray, lam: float = DEFAULT_LAMBDA) -> np.ndarray:
    """Lab's DLS step: ``J^T (J J^T + lambda^2 I)^-1 error``."""
    if lam < 0.0:
        raise ValueError("lambda must be >= 0")
    jt = jacobian.T
    a = jacobian @ jt + (lam**2) * np.eye(jacobian.shape[0])
    try:
        return jt @ np.linalg.solve(a, error)
    except np.linalg.LinAlgError:
        return jt @ (np.linalg.pinv(a) @ error)


def clamp_joints(q: Sequence[float], lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    return np.minimum(np.maximum(np.asarray(q, dtype=float), lower), upper)


def solve_ik(
    kin: ArmKinematics,
    pos_des: Sequence[float],
    quat_des: Sequence[float] | None = None,
    q0: Sequence[float] | None = None,
    *,
    lam: float = DEFAULT_LAMBDA,
    iterations: int = 200,
    tol_pos_m: float = 2e-4,
    tol_rot_rad: float = 2e-3,
    max_step_rad: float = 0.25,
    gain: float = 1.0,
) -> tuple[np.ndarray, dict]:
    """Iterative Lab-DLS IK used only for static reach/margin checks and tests."""
    q = clamp_joints(
        np.zeros(kin.n) if q0 is None else q0, kin.hard_lower, kin.hard_upper
    )
    target_pos = np.asarray(pos_des, dtype=float)
    best: tuple[float, np.ndarray, float] | None = None
    for i in range(int(iterations)):
        pos, quat, jac = kin.fk_jacobian(q)
        pos_err = target_pos - pos
        rot_err = (
            np.zeros(3)
            if quat_des is None
            else orientation_error(quat_des, quat)
        )
        score = float(np.linalg.norm(pos_err))
        rot_norm = float(np.linalg.norm(rot_err))
        if best is None or score < best[0]:
            best = (score, q.copy(), rot_norm)
        if score <= tol_pos_m and rot_norm <= tol_rot_rad:
            return q, {
                "converged": True,
                "iterations": i,
                "pos_err_m": score,
                "rot_err_rad": rot_norm,
                "q": [float(v) for v in q],
            }
        dq = gain * dls_delta(jac, np.concatenate([pos_err, rot_err]), lam)
        step = float(np.linalg.norm(dq))
        if step > max_step_rad:
            dq *= max_step_rad / step
        q = clamp_joints(q + dq, kin.hard_lower, kin.hard_upper)
    assert best is not None
    score, q_best, rot_best = best
    return q_best, {
        "converged": False,
        "iterations": int(iterations),
        "pos_err_m": score,
        "rot_err_rad": rot_best,
        "q": [float(v) for v in q_best],
    }


def soft_limits(
    kin: ArmKinematics, factor: float = DEFAULT_SOFT_LIMIT_FACTOR
) -> tuple[np.ndarray, np.ndarray]:
    """Lab soft limits: ``mid -/+ factor * (upper - lower)/2``."""
    if factor <= 0.0:
        raise ValueError("soft-limit factor must be > 0")
    mid = 0.5 * (kin.hard_lower + kin.hard_upper)
    half = 0.5 * float(factor) * (kin.hard_upper - kin.hard_lower)
    return mid - half, mid + half


def joint_margins(
    q: Sequence[float], lower: Sequence[float], upper: Sequence[float]
) -> np.ndarray:
    """Per-joint distance to the nearest limit (negative = outside)."""
    q_arr = np.asarray(q, dtype=float)
    lo = np.asarray(lower, dtype=float)
    hi = np.asarray(upper, dtype=float)
    if not (q_arr.shape == lo.shape == hi.shape):
        raise ValueError(f"shape mismatch: q={q_arr.shape}, lower={lo.shape}, upper={hi.shape}")
    return np.minimum(q_arr - lo, hi - q_arr)


def joint_margin(
    q: Sequence[float],
    lower: Sequence[float],
    upper: Sequence[float],
    joint_index: int = JOINT6_INDEX,
) -> float:
    return float(joint_margins(q, lower, upper)[int(joint_index)])


def joint6_margin(
    q: Sequence[float], lower: Sequence[float], upper: Sequence[float]
) -> float:
    return joint_margin(q, lower, upper, JOINT6_INDEX)


def min_margin_over(
    trajectory: Iterable[Sequence[float]],
    lower: Sequence[float],
    upper: Sequence[float],
    joint_index: int = JOINT6_INDEX,
) -> float | None:
    """Minimum joint margin along a sequence of configurations (``None`` if empty)."""
    values = [
        joint_margin(q, lower, upper, joint_index) for q in trajectory
    ]
    return min(values) if values else None


def min_joint6_margin_over(
    trajectory: Iterable[Sequence[float]],
    lower: Sequence[float],
    upper: Sequence[float],
) -> float | None:
    return min_margin_over(trajectory, lower, upper, JOINT6_INDEX)


# ---------------------------------------------------------------------------------------------------------
# Grasp orientation and waypoint simulation
# ---------------------------------------------------------------------------------------------------------
def grasp_orientation_quat(
    object_yaw_rad: float,
    grasp_yaw_offset_deg: float,
    pitch_rad: float | None = None,
    initial_quat: Sequence[float] | None = None,
) -> tuple[float, float, float, float]:
    """The recorder's ``q_des = q_yaw(object_yaw + offset) * q_pitch * q_initial`` (world Z then Y)."""
    if pitch_rad is None:
        pitch_rad = layout.GRASP_PITCH_RAD
    yaw = float(object_yaw_rad) + math.radians(float(grasp_yaw_offset_deg))
    q_yaw = quat_from_angle_axis(yaw, (0.0, 0.0, 1.0))
    q_pitch = quat_from_angle_axis(float(pitch_rad), (0.0, 1.0, 0.0))
    q_initial = (
        (0.0, 0.0, 0.0, 1.0)
        if initial_quat is None
        else tuple(float(v) for v in initial_quat)
    )
    return quat_mul(quat_mul(q_yaw, q_pitch), q_initial)


def default_pick_place_config() -> PickPlaceConfig:
    """PickPlaceConfig with the stack recorder's shared layout constants."""
    return PickPlaceConfig(
        cube_size=layout.CUBE_SIZE,
        hover_height=layout.HOVER_HEIGHT,
        ik_scale=layout.IK_ACTION_SCALE,
    )


@dataclass
class SimulationResult:
    joint6_trajectory: list[float]
    phases: list[str]
    joint6_margins: list[float]
    min_all_joint_margins: list[float]
    min_joint6_margin_plate_rad: float | None
    min_joint6_margin_all_rad: float | None
    min_all_joint_margin_plate_rad: float | None
    plate_approach_reached: bool
    completed: bool
    final_phase: str
    failure_reason: str | None
    steps: int
    final_q: list[float]


def simulate_waypoints(
    kin: ArmKinematics,
    pick_pos: Sequence[float],
    place_pos: Sequence[float],
    q_des_quat: Sequence[float],
    *,
    cfg: PickPlaceConfig | None = None,
    q0: Sequence[float] | None = None,
    lam: float = DEFAULT_LAMBDA,
    soft_limit_factor: float = DEFAULT_SOFT_LIMIT_FACTOR,
    max_steps: int | None = None,
    tracking: float = 1.0,
    clamp_hard: bool = True,
) -> SimulationResult:
    """Run the real ``ScriptedPickPlace`` plan against the kinematic relative-DLS plant.

    The position passed to the state machine and the rotation error are computed from FK at each
    control step. The returned ``joint6_margins`` are against the Lab soft limits (factor 0.9 by
    default); the plate-approach minimum uses phases ``above_place, descend_place, open, retreat``.
    """
    machine_cfg = cfg if cfg is not None else default_pick_place_config()
    machine = ScriptedPickPlace(machine_cfg)
    machine.reset(tuple(float(v) for v in pick_pos), tuple(float(v) for v in place_pos))
    q = clamp_joints(
        np.zeros(kin.n) if q0 is None else q0, kin.hard_lower, kin.hard_upper
    )
    soft_lo, soft_hi = soft_limits(kin, soft_limit_factor)
    limit_steps = (
        int(max_steps)
        if max_steps is not None
        else max(1, len(machine.plan) * int(machine_cfg.max_phase_steps))
    )
    q_out = tuple(float(v) for v in q_des_quat)
    trajectory: list[float] = []
    phases: list[str] = []
    j6_margins: list[float] = []
    all_margins: list[float] = []
    for _ in range(limit_steps):
        pos, quat, jac = kin.fk_jacobian(q)
        rot_err = orientation_error(q_out, quat)
        act = machine.step(
            (float(pos[0]), float(pos[1]), float(pos[2])),
            (float(rot_err[0]), float(rot_err[1]), float(rot_err[2])),
        )
        phase = act.phase.value if isinstance(act.phase, Phase) else str(act.phase)
        err = np.concatenate(
            [
                np.asarray(act.pos, dtype=float) * machine_cfg.ik_scale,
                np.asarray(act.rot, dtype=float) * machine_cfg.ik_scale,
            ]
        )
        if np.any(err != 0.0):
            dq = dls_delta(jac, err, lam)
            q = q + float(tracking) * dq
            if clamp_hard:
                q = clamp_joints(q, kin.hard_lower, kin.hard_upper)
        margins = joint_margins(q, soft_lo, soft_hi)
        trajectory.append(float(q[JOINT6_INDEX]))
        phases.append(phase)
        j6_margins.append(float(margins[JOINT6_INDEX]))
        all_margins.append(float(float(np.min(margins))))
        if machine.finished:
            break
    plate_idx = [
        i for i, name in enumerate(phases) if name in PLATE_APPROACH_PHASE_NAMES
    ]
    plate_j6 = [j6_margins[i] for i in plate_idx]
    plate_all = [all_margins[i] for i in plate_idx]
    return SimulationResult(
        joint6_trajectory=trajectory,
        phases=phases,
        joint6_margins=j6_margins,
        min_all_joint_margins=all_margins,
        min_joint6_margin_plate_rad=min(plate_j6) if plate_j6 else None,
        min_joint6_margin_all_rad=min(j6_margins) if j6_margins else None,
        min_all_joint_margin_plate_rad=min(plate_all) if plate_all else None,
        plate_approach_reached=bool(plate_idx),
        completed=bool(machine.phase is Phase.DONE),
        final_phase=machine.phase.value,
        failure_reason=machine.failure_reason,
        steps=len(trajectory),
        final_q=[float(v) for v in q],
    )
