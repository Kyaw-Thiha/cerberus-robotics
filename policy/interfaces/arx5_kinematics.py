"""Pure-numpy forward kinematics for the ARX5 (X5A) serial arm.

The chain is loaded from ``configs/interfaces/arx5_chain.yaml`` (numbers extracted from the fused
URDF) or parsed directly from a URDF with ``xml.etree.ElementTree`` when a path is available. No
scipy, torch or isaaclab imports.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from common.cerberus_description.go2_arx5_spec import (
    ARX5_ARM_JOINTS,
    GO2_ARX5_TCP_OFFSET_XYZ,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CHAIN_PATH = REPO_ROOT / "configs" / "interfaces" / "arx5_chain.yaml"
DEFAULT_URDF_PATH = REPO_ROOT / "data" / "assets" / "go2_arx5" / "urdf" / "go2_arx5.urdf"


@dataclass(frozen=True)
class JointTransform:
    name: str
    kind: str  # "revolute", "continuous", "prismatic" or "fixed"
    parent: str
    child: str
    origin_xyz: tuple[float, float, float]
    origin_rpy: tuple[float, float, float]
    axis: tuple[float, float, float] | None


@dataclass(frozen=True)
class KinematicChain:
    frame: str
    tcp_link: str
    joints: tuple[JointTransform, ...]

    @property
    def joint_names(self) -> tuple[str, ...]:
        return tuple(
            j.name for j in self.joints if j.kind in ("revolute", "continuous", "prismatic")
        )


def _vec3(value: Any, what: str) -> tuple[float, float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(f"{what} must be a 3-list, got {value!r}")
    try:
        out = tuple(float(v) for v in value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{what} must be numeric, got {value!r}") from exc
    if not all(math.isfinite(v) for v in out):
        raise ValueError(f"{what} must be finite, got {value!r}")
    return out  # type: ignore[return-value]


def load_chain_yaml(path: str | Path | None = None) -> KinematicChain:
    p = Path(path) if path is not None else DEFAULT_CHAIN_PATH
    if not p.is_file():
        raise FileNotFoundError(f"ARX5 chain config not found at {p}")
    try:
        doc = yaml.safe_load(p.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"{p}: malformed YAML: {exc}") from exc
    if not isinstance(doc, Mapping) or not isinstance(doc.get("joints"), list):
        raise ValueError(f"{p}: expected a mapping with a 'joints' list")
    joints: list[JointTransform] = []
    for idx, raw in enumerate(doc["joints"]):
        if not isinstance(raw, Mapping):
            raise ValueError(f"{p}: joint entry {idx} must be a mapping")
        try:
            name = str(raw["name"])
            kind = str(raw["type"])
            parent = str(raw["parent"])
            child = str(raw["child"])
            xyz = _vec3(raw.get("origin_xyz", [0.0, 0.0, 0.0]), f"{p}: {name} origin_xyz")
            rpy = _vec3(raw.get("origin_rpy", [0.0, 0.0, 0.0]), f"{p}: {name} origin_rpy")
        except KeyError as exc:
            raise ValueError(f"{p}: joint entry {idx} missing key {exc}") from exc
        axis_raw = raw.get("axis")
        axis = _vec3(axis_raw, f"{p}: {name} axis") if axis_raw is not None else None
        if kind in ("revolute", "continuous", "prismatic") and axis is None:
            raise ValueError(f"{p}: joint {name!r} of type {kind!r} needs an axis")
        joints.append(JointTransform(name, kind, parent, child, xyz, rpy, axis))
    chain = KinematicChain(
        frame=str(doc.get("frame", "base_link")),
        tcp_link=str(doc.get("tcp_link", "eef_link")),
        joints=tuple(joints),
    )
    _check_arm_chain(chain, str(p))
    return chain


def _parser_vec(element: ET.Element | None, attr: str, default: str) -> tuple[float, float, float]:
    text = element.get(attr, default) if element is not None else default
    parts = text.split()
    if len(parts) != 3:
        raise ValueError(f"URDF origin {attr} must have 3 values, got {text!r}")
    return _vec3([float(v) for v in parts], f"URDF {attr}")


def load_chain_from_urdf(path: str | Path) -> KinematicChain:
    """Parse the base_link -> eef_link serial chain out of a fused or X5A URDF."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"URDF not found at {p}")
    root = ET.parse(p).getroot()
    by_child: dict[str, JointTransform] = {}
    for joint in root.findall("joint"):
        name = joint.get("name")
        kind = joint.get("type")
        parent_el = joint.find("parent")
        child_el = joint.find("child")
        if name is None or kind is None or parent_el is None or child_el is None:
            raise ValueError(f"{p}: malformed joint element {ET.tostring(joint, encoding='unicode')[:80]}")
        origin = joint.find("origin")
        xyz = _parser_vec(origin, "xyz", "0 0 0")
        rpy = _parser_vec(origin, "rpy", "0 0 0")
        axis_el = joint.find("axis")
        axis = _parser_vec(axis_el, "xyz", "0 0 0") if kind != "fixed" else None
        if kind != "fixed" and axis is not None and all(abs(a) < 1e-12 for a in axis):
            raise ValueError(f"{p}: joint {name!r} has a zero axis")
        by_child[child_el.get("link", "")] = JointTransform(
            name, kind, parent_el.get("link", ""), child_el.get("link", ""), xyz, rpy, axis
        )

    tcp = "eef_link"
    extra: list[JointTransform] = []
    if tcp not in by_child:
        tcp = "link6"
        extra.append(
            JointTransform(
                "tcp_fixed_joint",
                "fixed",
                "link6",
                "eef_link",
                tuple(float(v) for v in GO2_ARX5_TCP_OFFSET_XYZ),  # type: ignore[arg-type]
                (0.0, 0.0, 0.0),
                None,
            )
        )
    chain_rev: list[JointTransform] = []
    cursor = tcp
    seen: set[str] = set()
    while cursor != "base_link":
        if cursor in seen or cursor not in by_child:
            raise ValueError(f"{p}: could not trace a serial chain from base_link to {tcp} (stuck at {cursor!r})")
        seen.add(cursor)
        jt = by_child[cursor]
        chain_rev.append(jt)
        cursor = jt.parent
        if len(chain_rev) > 64:
            raise ValueError(f"{p}: kinematic chain is too long / cyclic")
    joints = tuple(reversed(chain_rev)) + tuple(extra)
    chain = KinematicChain(frame="base_link", tcp_link="eef_link", joints=joints)
    _check_arm_chain(chain, str(p))
    return chain


def _check_arm_chain(chain: KinematicChain, source: str) -> None:
    names = chain.joint_names
    if tuple(names) != ARX5_ARM_JOINTS:
        raise ValueError(
            f"{source}: expected arm joints {list(ARX5_ARM_JOINTS)}, got {list(names)}"
        )


def load_arx5_chain(
    chain_path: str | Path | None = None, urdf_path: str | Path | None = None
) -> KinematicChain:
    """Load from an explicit path, else parse the repo URDF if present, else the YAML chain."""
    if urdf_path is not None:
        return load_chain_from_urdf(urdf_path)
    if chain_path is not None:
        return load_chain_yaml(chain_path)
    if DEFAULT_URDF_PATH.is_file():
        return load_chain_from_urdf(DEFAULT_URDF_PATH)
    return load_chain_yaml(DEFAULT_CHAIN_PATH)


def _rotation_rpy(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    return rz @ ry @ rx


def _rotation_axis_angle(axis: Sequence[float], angle: float) -> np.ndarray:
    a = np.asarray(axis, dtype=float)
    norm = float(np.linalg.norm(a))
    if norm <= 1e-12:
        raise ValueError("rotation axis must be non-zero")
    a = a / norm
    c, s = math.cos(angle), math.sin(angle)
    k = np.array(
        [[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]], dtype=float
    )
    return np.eye(3) + s * k + (1.0 - c) * (k @ k)


def _joint_matrix(jt: JointTransform, q: float) -> np.ndarray:
    m = np.eye(4)
    m[:3, :3] = _rotation_rpy(*jt.origin_rpy)
    m[:3, 3] = np.asarray(jt.origin_xyz, dtype=float)
    if jt.kind in ("revolute", "continuous") and jt.axis is not None:
        rot = np.eye(4)
        rot[:3, :3] = _rotation_axis_angle(jt.axis, q)
        m = m @ rot
    elif jt.kind == "prismatic" and jt.axis is not None:
        a = np.asarray(jt.axis, dtype=float)
        a = a / float(np.linalg.norm(a))
        trans = np.eye(4)
        trans[:3, 3] = a * q
        m = m @ trans
    elif jt.kind != "fixed":
        raise ValueError(f"unsupported joint type {jt.kind!r} on {jt.name!r}")
    return m


def forward_kinematics(chain: KinematicChain, q_by_name: Mapping[str, float]) -> np.ndarray:
    """4x4 pose of ``chain.tcp_link`` in ``chain.frame`` for the named actuated joint values."""
    t = np.eye(4)
    for jt in chain.joints:
        q = 0.0
        if jt.kind != "fixed":
            if jt.name not in q_by_name:
                raise ValueError(f"missing joint value for {jt.name!r}")
            q = float(q_by_name[jt.name])
            if not math.isfinite(q):
                raise ValueError(f"joint {jt.name!r} value must be finite, got {q!r}")
        t = t @ _joint_matrix(jt, q)
    return t


def fk_position(chain: KinematicChain, q_by_name: Mapping[str, float]) -> np.ndarray:
    """3-D TCP position (metres) in ``chain.frame``."""
    return forward_kinematics(chain, q_by_name)[:3, 3].copy()
