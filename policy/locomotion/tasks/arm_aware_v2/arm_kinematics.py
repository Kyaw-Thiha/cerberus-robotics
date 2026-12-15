"""Pure-numpy ARX5 (X5A) arm forward kinematics and geometric Jacobian.

Source of truth for the chain:
- joint names, joint limits, mount and TCP offset: ``common/cerberus_description/go2_arx5_spec.py``
  (``ARX5_ARM_JOINTS``, ``ARX5_JOINT_LIMITS_RAD``, ``GO2_ARX5_MOUNT_XYZ``, ``GO2_ARX5_TCP_OFFSET_XYZ``);
- link-to-link origins / axes / rpy copied verbatim from the fused URDF
  ``data/assets/go2_arx5/urdf/go2_arx5.urdf`` (which merges the fetched X5A URDF and adds
  ``arm_mount_joint`` at ``GO2_ARX5_MOUNT_XYZ`` and ``tcp_fixed_joint`` at ``GO2_ARX5_TCP_OFFSET_XYZ``).

No position indexing of joint state anywhere: every joint value is resolved by joint name
(``joint1..joint6``).  A joint vector is accepted only as an explicit sequence in the canonical
``ARX5_ARM_JOINTS`` order, and a mapping is preferred.

Frames: default is the Go2 ``base`` body frame (includes the 0.07 m arm mount); pass
``frame="arm_base"`` for a chain rooted at the arm ``base_link``.  The TCP is ``eef_link``.
Angles are radians, positions metres.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from common.cerberus_description.go2_arx5_spec import (
    ARX5_ARM_JOINTS,
    ARX5_JOINT_LIMITS_RAD,
    GO2_ARX5_MOUNT_XYZ,
    GO2_ARX5_TCP_OFFSET_XYZ,
)

#: Canonical joint order (also the order of the joint limits table).
JOINT_NAMES: tuple[str, ...] = tuple(ARX5_ARM_JOINTS)
N_DOF = len(JOINT_NAMES)
assert N_DOF == 6, f"expected 6 ARX5 arm joints, got {JOINT_NAMES}"

#: Joint limits in canonical order, taken from the spec (not from the X5A placeholder +-10 rad).
JOINT_LOWER: np.ndarray = np.array([ARX5_JOINT_LIMITS_RAD[j][0] for j in JOINT_NAMES], dtype=float)
JOINT_UPPER: np.ndarray = np.array([ARX5_JOINT_LIMITS_RAD[j][1] for j in JOINT_NAMES], dtype=float)

MOUNT_XYZ: tuple[float, float, float] = tuple(float(v) for v in GO2_ARX5_MOUNT_XYZ)
TCP_OFFSET_XYZ: tuple[float, float, float] = tuple(float(v) for v in GO2_ARX5_TCP_OFFSET_XYZ)

FRAME_BASE = "base"
FRAME_ARM_BASE = "arm_base"


@dataclass(frozen=True)
class JointSpec:
    """One URDF joint in the arm chain (fixed or revolute), keyed by name."""

    name: str
    kind: str  # "fixed" | "revolute"
    parent: str
    child: str
    origin_xyz: tuple[float, float, float]
    origin_rpy: tuple[float, float, float]
    axis: tuple[float, float, float]


# Chain copied from data/assets/go2_arx5/urdf/go2_arx5.urdf (URDF joint origins/axes; mount and TCP offsets
# come from the spec above so there is one source for them).  These are the X5A link frames, no position
# indexing of state is derived from list order: lookup is by JointSpec.name.
def _build_chain() -> tuple[JointSpec, ...]:
    return (
        JointSpec("arm_mount_joint", "fixed", "base", "base_link", MOUNT_XYZ, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
        JointSpec("joint1", "revolute", "base_link", "link1", (0.0, 0.0, 0.0605), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
        JointSpec("joint2", "revolute", "link1", "link2", (0.02, 0.0, 0.04), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
        JointSpec("joint3", "revolute", "link2", "link3", (-0.264, 0.0, 0.0), (3.1416, 0.0, 0.0), (0.0, 1.0, 0.0)),
        JointSpec("joint4", "revolute", "link3", "link4", (0.245, 0.0, -0.056), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
        JointSpec("joint5", "revolute", "link4", "link5", (0.06775, 0.0005, -0.0865), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
        JointSpec("joint6", "revolute", "link5", "link6", (0.02895, 0.0, 0.0865), (-3.1416, 0.0, 0.0), (1.0, 0.0, 0.0)),
        JointSpec("tcp_fixed_joint", "fixed", "link6", "eef_link", TCP_OFFSET_XYZ, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    )


CHAIN: tuple[JointSpec, ...] = _build_chain()
CHAIN_BY_NAME: dict[str, JointSpec] = {j.name: j for j in CHAIN}


def rpy_to_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """URDF fixed-axis RPY: R = Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    return rz @ ry @ rx


def axis_angle_matrix(axis: np.ndarray, angle: float) -> np.ndarray:
    """Rotation about a unit axis by ``angle`` (Rodrigues)."""
    a = np.asarray(axis, dtype=float)
    norm = float(np.linalg.norm(a))
    if norm < 1e-12:
        raise ValueError("zero rotation axis")
    x, y, z = a / norm
    c, s = float(np.cos(angle)), float(np.sin(angle))
    c1 = 1.0 - c
    return np.array(
        [
            [x * x * c1 + c, x * y * c1 - z * s, x * z * c1 + y * s],
            [y * x * c1 + z * s, y * y * c1 + c, y * z * c1 - x * s],
            [z * x * c1 - y * s, z * y * c1 + x * s, z * z * c1 + c],
        ]
    )


def _origin_matrix(joint: JointSpec) -> np.ndarray:
    t = np.eye(4)
    t[:3, :3] = rpy_to_matrix(*joint.origin_rpy)
    t[:3, 3] = joint.origin_xyz
    return t


def q_from_names(values: Mapping[str, float] | Sequence[float] | np.ndarray) -> np.ndarray:
    """Resolve joint values to the canonical 6-vector.

    A mapping must contain exactly the six arm joint names (unknown or missing names raise).
    Any sequence/np.ndarray must have length 6 and is interpreted in ``ARX5_ARM_JOINTS`` order.
    Never indexes joint state by runtime joint index.
    """
    if isinstance(values, Mapping):
        missing = [n for n in JOINT_NAMES if n not in values]
        unknown = [n for n in values if n not in JOINT_NAMES]
        if missing or unknown:
            raise ValueError(f"arm joint values must be keyed by name: missing={missing}, unknown={unknown}")
        return np.array([float(values[n]) for n in JOINT_NAMES], dtype=float)
    arr = np.asarray(values, dtype=float)
    if arr.shape[-1:] != (N_DOF,):
        raise ValueError(f"expected joint values with last dim {N_DOF}, got shape {arr.shape}")
    return arr



def forward_kinematics(
    q: Mapping[str, float] | Sequence[float] | np.ndarray,
    *,
    frame: str = FRAME_BASE,
) -> tuple[np.ndarray, np.ndarray]:
    """TCP (``eef_link``) pose in the requested frame.

    Returns ``(pos, rot)``: ``pos`` shape ``(..., 3)`` and ``rot`` shape ``(..., 3, 3)``.
    ``q`` may be a name-keyed mapping (single pose) or an array with shape ``(..., 6)``.
    Supports batch input of shape ``(N, 6)`` -> ``pos (N, 3)``, ``rot (N, 3, 3)``.
    """
    if frame not in (FRAME_BASE, FRAME_ARM_BASE):
        raise ValueError(f"unknown frame {frame!r}; expected {FRAME_BASE!r} or {FRAME_ARM_BASE!r}")
    q_arr = np.asarray(q_from_names(q), dtype=float)
    single = q_arr.ndim == 1
    batch = q_arr.reshape(-1, N_DOF)
    n = batch.shape[0]
    pos = np.empty((n, 3), dtype=float)
    rot = np.empty((n, 3, 3), dtype=float)
    chain = CHAIN if frame == FRAME_BASE else CHAIN[1:]
    for i in range(n):
        t = np.eye(4)
        q_map = {name: batch[i, k] for k, name in enumerate(JOINT_NAMES)}
        for joint in chain:
            t = t @ _origin_matrix(joint)
            if joint.kind == "revolute":
                angle = q_map[joint.name]
                r = np.eye(4)
                r[:3, :3] = axis_angle_matrix(np.asarray(joint.axis, dtype=float), angle)
                t = t @ r
        pos[i] = t[:3, 3]
        rot[i] = t[:3, :3]
    if single:
        return pos[0], rot[0]
    return pos.reshape(q_arr.shape[:-1] + (3,)), rot.reshape(q_arr.shape[:-1] + (3, 3))


def geometric_jacobian(
    q: Mapping[str, float] | Sequence[float] | np.ndarray,
    *,
    frame: str = FRAME_BASE,
) -> np.ndarray:
    """Geometric Jacobian of the TCP origin, shape ``(..., 6, 6)``, linear rows first.

    ``q`` accepts the same forms as :func:`forward_kinematics`; a batch ``(N, 6)`` returns
    ``(N, 6, 6)``.  Columns follow ``ARX5_ARM_JOINTS`` (``joint1..joint6``).
    """
    if frame not in (FRAME_BASE, FRAME_ARM_BASE):
        raise ValueError(f"unknown frame {frame!r}; expected {FRAME_BASE!r} or {FRAME_ARM_BASE!r}")
    q_arr = np.asarray(q_from_names(q), dtype=float)
    single = q_arr.ndim == 1
    batch = q_arr.reshape(-1, N_DOF)
    n = batch.shape[0]
    jac = np.zeros((n, 6, N_DOF), dtype=float)
    movable = [j for j in CHAIN if j.kind == "revolute"]
    movable_names = [j.name for j in movable]
    col_of = {name: idx for idx, name in enumerate(movable_names)}
    chain = CHAIN if frame == FRAME_BASE else CHAIN[1:]
    for i in range(n):
        q_map = {name: batch[i, k] for k, name in enumerate(JOINT_NAMES)}
        t = np.eye(4)
        frames: list[tuple[str, np.ndarray, np.ndarray]] = []
        for joint in chain:
            t = t @ _origin_matrix(joint)
            if joint.kind == "revolute":
                axis_local = np.asarray(joint.axis, dtype=float)
                axis_local = axis_local / np.linalg.norm(axis_local)
                axis_base = t[:3, :3] @ axis_local
                origin_base = t[:3, 3].copy()
                frames.append((joint.name, origin_base, axis_base))
                r = np.eye(4)
                r[:3, :3] = axis_angle_matrix(axis_local, q_map[joint.name])
                t = t @ r
        p_eef = t[:3, 3]
        for name, p_joint, z_axis in frames:
            col = col_of[name]
            jac[i, 0:3, col] = np.cross(z_axis, p_eef - p_joint)
            jac[i, 3:6, col] = z_axis
    if single:
        return jac[0]
    return jac.reshape(q_arr.shape[:-1] + (6, N_DOF))


def yoshikawa_manipulability(jacobian: np.ndarray) -> np.ndarray | float:
    """Yoshikawa manipulability ``sqrt(det(J @ J.T))`` (0 at/clamped past singularity).

    Accepts one Jacobian ``(m, n)`` or a batch ``(..., m, n)``; returns a float for one
    Jacobian and an ndarray for a batch.  ``det`` is computed on ``J @ J.T`` as requested;
    for ``m > n`` the system is over-determined by rows and ``J @ J.T`` is singular, so the
    usual ``n <= m`` rectangular case is what this is for (our arm is 6x6).
    """
    j = np.asarray(jacobian, dtype=float)
    if j.ndim < 2:
        raise ValueError(f"Jacobian must have shape (m, n) or (..., m, n), got {j.shape}")
    gram = j @ np.swapaxes(j, -1, -2)
    det = np.linalg.det(gram)
    val = np.sqrt(np.maximum(det, 0.0))
    if j.ndim == 2:
        return float(val)
    return val


def workspace_limits() -> tuple[np.ndarray, np.ndarray]:
    """Joint limits in canonical name order (helper for samplers/tests)."""
    return JOINT_LOWER.copy(), JOINT_UPPER.copy()


def validate_within_limits(q: Mapping[str, float] | Sequence[float] | np.ndarray, *, tol: float = 0.0) -> bool:
    """True iff every named joint value is inside its spec limit (with optional tolerance)."""
    arr = np.asarray(q_from_names(q), dtype=float)
    return bool(np.all(arr >= JOINT_LOWER - tol) and np.all(arr <= JOINT_UPPER + tol))


def default_chain_urdf_path() -> Path:
    """Best-effort repo-relative path to the fused URDF (may not exist in a clean worktree)."""
    repo = Path(__file__).resolve().parents[4]
    return repo / "data" / "assets" / "go2_arx5" / "urdf" / "go2_arx5.urdf"


def load_chain_from_urdf(path: str | Path) -> tuple[JointSpec, ...]:
    """Parse the arm chain from a URDF (optional reverse-check against the embedded table).

    Kept as a small parser rather than a dependency: it is only used by tests to prove the embedded
    constants match the URDF when the data asset is present on the machine.
    """
    import xml.etree.ElementTree as ET

    root = ET.parse(str(path)).getroot()
    by_child = {}
    for joint in root.findall("joint"):
        child = joint.find("child")
        if child is not None:
            by_child[child.get("link")] = joint
    elems = []
    link = "eef_link"
    seen = set()
    while link != "base":
        joint = by_child.get(link)
        if joint is None:
            raise ValueError(f"no joint with child link {link!r} in {path}")
        name = joint.get("name")
        if name in seen:
            raise ValueError(f"cycle at {name!r}")
        seen.add(name)
        elems.append(joint)
        link = joint.find("parent").get("link")
    elems.reverse()
    chain = []
    for elem in elems:
        origin = elem.find("origin")
        xyz = tuple(float(v) for v in (origin.get("xyz", "0 0 0") if origin is not None else "0 0 0").split())
        rpy = tuple(float(v) for v in (origin.get("rpy", "0 0 0") if origin is not None else "0 0 0").split())
        axis_elem = elem.find("axis")
        axis = tuple(float(v) for v in (axis_elem.get("xyz") if axis_elem is not None else "0 0 1").split())
        chain.append(
            JointSpec(
                name=elem.get("name"),
                kind=elem.get("type"),
                parent=elem.find("parent").get("link"),
                child=elem.find("child").get("link"),
                origin_xyz=xyz,
                origin_rpy=rpy,
                axis=axis,
            )
        )
    return tuple(chain)


def sampled_q_for_tests(seed: int = 0) -> np.ndarray:
    """Deterministic mid-range joint vector (pure helper for tests/demos)."""
    rng = np.random.default_rng(seed)
    # Keep away from the limit edges and away from exact zero (singular for joints 3/4 at q=0).
    lo = np.maximum(JOINT_LOWER, -1.2 * np.ones(N_DOF))
    hi = np.minimum(JOINT_UPPER, 1.2 * np.ones(N_DOF))
    lo = np.where(lo > hi, JOINT_LOWER, lo)
    hi = np.where(lo > hi, JOINT_UPPER, hi)
    return lo + (hi - lo) * rng.uniform(0.2, 0.8, size=N_DOF)


# Explicit alias used by some callers' docs (joint limits dict by name, read-only view).
JOINT_LIMITS = ARX5_JOINT_LIMITS_RAD

__all__ = [
    "CHAIN",
    "CHAIN_BY_NAME",
    "FRAME_ARM_BASE",
    "FRAME_BASE",
    "JOINT_LIMITS",
    "JOINT_LOWER",
    "JOINT_NAMES",
    "JOINT_UPPER",
    "N_DOF",
    "JointSpec",
    "default_chain_urdf_path",
    "forward_kinematics",
    "geometric_jacobian",
    "load_chain_from_urdf",
    "q_from_names",
    "sampled_q_for_tests",
    "validate_within_limits",
    "workspace_limits",
    "yoshikawa_manipulability",
]
