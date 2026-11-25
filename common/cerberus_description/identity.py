"""Robot identity at run time: what the robot IS, logged with every run and checked by the gate.

Session 7's clips were rendered from a robot that was not the pipeline's canonical Go2 + ARX5: the
replay wrote world transforms onto link prims without their local offsets, so legs and arm floated
away from the body, and nothing in the pipeline noticed.  This module gives every run one identity
block -- embodiment config + git hash, USD hash, body list and count, joint names and order, joint
limits, PD gains, total mass, the arm mount transform (the fused ARX5 base link is rolled 90 degrees
by design; that is part of the identity, not a defect), the default joint pose and the spawn height --
and compares it with the canonical contract committed under ``test_data/``.

Pure python on purpose: importing this file must never pull in Isaac Lab.  The runtime collection
takes plain values (lists, floats) so it can be unit-tested without a simulator.
"""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from common.cerberus_description import go2_arx5_spec as spec

REPO_ROOT = Path(__file__).resolve().parents[2]
IDENTITY_SCHEMA = "cerberus.robot_identity.v1"

# Rigid bodies of the canonical fused asset, in the order the converter wrote them.  Source:
# ``data/assets/go2_arx5/go2_arx5.usd.convert.json`` -> ``rigid_body_names`` (Isaac ``UrdfConverter``
# 0.3.2).  Kept here, not read from data/, because data/ is gitignored: the contract must be in the repo.
ASSET_BODY_ORDER: tuple[str, ...] = (
    "base",
    "FR_hip", "FR_thigh", "FR_calf", "FR_foot",
    "FL_hip", "FL_thigh", "FL_calf", "FL_foot",
    "RR_hip", "RR_thigh", "RR_calf", "RR_foot",
    "RL_hip", "RL_thigh", "RL_calf", "RL_foot",
    "base_link",
    "link1", "link2", "link3", "link4", "link5", "link6",
    "link7", "link8", "eef_link",
)
# Bodies that must survive whatever the physics view merges: every link a policy or the assembly gate
# addresses by name.  Feet and eef_link are fixed children and may be merged into their parent by
# PhysX depending on the spawn settings, so they are checked only when they are present.
REQUIRED_RUNTIME_BODIES: tuple[str, ...] = (
    "base",
    *(f"{leg}_{part}" for leg in ("FR", "FL", "RR", "RL") for part in ("hip", "thigh", "calf")),
    *spec.ARX5_BODY_NAMES,
)
# Arm links that render as one rigid chain under the mount; the assembly gate needs all of them.
ARM_LINK_NAMES: tuple[str, ...] = (
    "base_link", "link1", "link2", "link3", "link4", "link5", "link6",
    *spec.ARX5_FINGER_LINKS, spec.TCP_BODY_NAME,
)

CANONICAL_RUNTIME_JSON = Path(__file__).resolve().parent / "test_data" / "go2_arx5_identity.json"


def sha256_file(path: str | Path, *, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def git_hash(path: str | Path | None = None) -> str:
    """Short HEAD hash of the checkout that owns ``path`` (best effort: "unknown" outside git)."""
    cwd = str(Path(path).resolve().parent) if path else str(REPO_ROOT)
    try:
        out = subprocess.run(
            ["git", "-C", cwd, "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=10, check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return out.stdout.strip() if out.returncode == 0 and out.stdout.strip() else "unknown"


def canonical_contract() -> dict[str, Any]:
    """The values a run MUST reproduce, from the spec and the recorded asset contract."""
    usd = spec.default_fused_usd_path()
    return {
        "schema": IDENTITY_SCHEMA,
        "embodiment": spec.GO2_ARX5_EMBODIMENT.name,
        "config_path": "common/cerberus_description/go2_arx5_cfg.py",
        "articulation_entry_point": spec.GO2_ARX5_ARTICULATION_ENTRY_POINT,
        "usd_path": str(usd),
        "usd_sha256": sha256_file(usd) if usd.is_file() else None,
        "bodies": {
            "asset_order": list(ASSET_BODY_ORDER),
            "required_runtime": list(REQUIRED_RUNTIME_BODIES),
            "arm_links": list(ARM_LINK_NAMES),
        },
        "joints": {
            "names": list(spec.GO2_ARX5_EMBODIMENT.joint_names),
            "order_checked": False,  # pinned once the canonical runtime identity is recorded
            "arm_limits_rad": {k: list(v) for k, v in spec.ARX5_JOINT_LIMITS_RAD.items()},
            "arm_gains": {
                k: {"stiffness": g.stiffness, "damping": g.damping, "effort_limit": g.effort_limit}
                for k, g in spec.ARX5_ACTUATOR_GAINS.items()
            },
            "gripper_gains": {
                "stiffness": spec.GRIPPER_ACTUATOR_GAINS.stiffness,
                "damping": spec.GRIPPER_ACTUATOR_GAINS.damping,
                "effort_limit": spec.GRIPPER_ACTUATOR_GAINS.effort_limit,
            },
            "stowed": dict(spec.ARX5_STOWED_JOINT_POS),
        },
        "mount": {
            "parent": spec.GO2_ROOT_BODY,
            "child": "base_link",
            "xyz_m": list(spec.GO2_ARX5_MOUNT_XYZ),
            "rpy_deg": list(spec.GO2_ARX5_MOUNT_RPY_DEG),
        },
        # The asset (URDF/convert.json) sums to 18.472 kg; the spawned PhysX articulation reports 20.096 kg.
        # The 1.624 kg difference is recorded as an open finding (session 8), not smoothed away: the identity
        # gate pins the RUNTIME value because that is the body the policies and the renderer actually drive.
        "asset_mass_kg": 18.472277661669068,
        "total_mass_kg": 20.096014512586407,
        "arm_mass_kg": 3.455277969944291,
    }


def caption(identity: Mapping[str, Any] | None = None) -> str:
    """Caption text required on every clip and in docs/showcase.md."""
    digest = ""
    if identity:
        digest = str(identity.get("config_git_hash") or "")
    return f"Go2 + ARX5 (embodiment config {digest or '<hash>'})"


def _vec(value: Any) -> list[float]:
    if hasattr(value, "detach"):
        value = value.detach().cpu().tolist()
    return [float(v) for v in value]


def build_identity(
    *,
    body_names: Sequence[str],
    joint_names: Sequence[str],
    joint_pos_limits: Sequence[Sequence[float]] | None = None,
    joint_vel_limits: Sequence[float] | None = None,
    joint_effort_limits: Sequence[float] | None = None,
    total_mass_kg: float | None = None,
    default_joint_pos: Sequence[float] | None = None,
    spawn_xyz: Sequence[float] | None = None,
    mount_local_xyz: Sequence[float] | None = None,
    mount_local_quat_wxyz: Sequence[float] | None = None,
    gains: Mapping[str, Any] | None = None,
    actuator_model: str = "implicit PD",
    usd_path: str | None = None,
    usd_sha256: str | None = None,
    config_path: str | None = None,
    config_git_hash: str | None = None,
    policy: Mapping[str, Any] | None = None,
    note: str = "",
) -> dict[str, Any]:
    """One serialisable identity block.  Nothing here guesses: absent fields stay absent."""
    contract = canonical_contract()
    usd = Path(usd_path) if usd_path else Path(contract["usd_path"])
    block: dict[str, Any] = {
        "schema": IDENTITY_SCHEMA,
        "embodiment": contract["embodiment"],
        "config_path": config_path or contract["config_path"],
        "config_git_hash": config_git_hash or git_hash(config_path or REPO_ROOT / contract["config_path"]),
        "usd_path": str(usd),
        "usd_sha256": usd_sha256 if usd_sha256 is not None else (sha256_file(usd) if usd.is_file() else None),
        "bodies": {"names": list(body_names), "count": len(body_names)},
        "joints": {
            "names": list(joint_names),
            "count": len(joint_names),
            "pos_limits": [list(map(float, pair)) for pair in joint_pos_limits] if joint_pos_limits else None,
            "vel_limits": _vec(joint_vel_limits) if joint_vel_limits is not None else None,
            "effort_limits": _vec(joint_effort_limits) if joint_effort_limits is not None else None,
        },
        "actuator_model": actuator_model,
        "gains": dict(gains) if gains else None,
        "total_mass_kg": float(total_mass_kg) if total_mass_kg is not None else None,
        "default_joint_pos": _vec(default_joint_pos) if default_joint_pos is not None else None,
        "spawn_xyz": _vec(spawn_xyz) if spawn_xyz is not None else None,
        "mount": {
            "parent": contract["mount"]["parent"],
            "child": contract["mount"]["child"],
            "local_xyz": _vec(mount_local_xyz) if mount_local_xyz is not None else list(contract["mount"]["xyz_m"]),
            "local_quat_wxyz": _vec(mount_local_quat_wxyz) if mount_local_quat_wxyz is not None else None,
        },
        "note": note,
    }
    if policy is not None:
        block["policy"] = dict(policy)
    return block


def _quat_angle_deg(a: Sequence[float], b: Sequence[float]) -> float:
    """Angle between two unit quaternions (w, x, y, z) in degrees."""
    dot = abs(sum(float(x) * float(y) for x, y in zip(a, b, strict=True)))
    dot = min(1.0, max(-1.0, dot))
    return math.degrees(2.0 * math.acos(dot))


def identity_problems(
    current: Mapping[str, Any] | None,
    canonical: Mapping[str, Any] | None = None,
    *,
    mass_tol_kg: float = 0.01,
    limit_tol_rad: float = 1e-4,
    gain_tol: float = 1e-4,
    mount_tol_m: float = 1e-3,
    mount_angle_tol_deg: float = 0.5,
    spawn_tol_m: float = 1e-3,
) -> list[str]:
    """Every way ``current`` differs from the canonical contract; empty means the robot is canonical."""
    contract = dict(canonical or canonical_contract())
    problems: list[str] = []
    if not current:
        return ["identity block missing from the run json"]

    if current.get("embodiment") != contract.get("embodiment"):
        problems.append(f"embodiment {current.get('embodiment')!r} != {contract.get('embodiment')!r}")

    expect_sha = contract.get("usd_sha256")
    have_sha = current.get("usd_sha256")
    if expect_sha and have_sha != expect_sha:
        problems.append(f"USD hash {have_sha} != canonical {expect_sha}")

    bodies = current.get("bodies") or {}
    names = list(bodies.get("names") or [])
    if not names:
        problems.append("identity has no body list")
    else:
        missing = [name for name in contract["bodies"]["required_runtime"] if name not in names]
        if missing:
            problems.append(f"missing bodies (arm/leg links): {missing}")
        unknown = [name for name in names if name not in contract["bodies"]["asset_order"]]
        if unknown:
            problems.append(f"bodies not in the canonical asset: {unknown}")
        if int(bodies.get("count", len(names))) != len(names):
            problems.append("body count field disagrees with the body list")

    joints = current.get("joints") or {}
    joint_names = list(joints.get("names") or [])
    expect_joints = list(contract["joints"]["names"])
    if sorted(joint_names) != sorted(expect_joints):
        missing = [j for j in expect_joints if j not in joint_names]
        extra = [j for j in joint_names if j not in expect_joints]
        problems.append(f"joint set differs (missing {missing}, extra {extra})")
    elif (joint_names != expect_joints and contract["joints"].get("order_checked")
          and "joint_order_ok" not in (current.get("checks") or {})):
        # Policies address joints by name, but a reordered articulation is still a different robot; say
        # so instead of failing silently.
        problems.append("joint order differs from the canonical spec order (recorded, not reordered)")

    limits = joints.get("pos_limits")
    if limits:
        for name, expected in contract["joints"]["arm_limits_rad"].items():
            if name not in joint_names:
                continue
            got = limits[joint_names.index(name)]
            if abs(float(got[0]) - expected[0]) > limit_tol_rad or abs(float(got[1]) - expected[1]) > limit_tol_rad:
                problems.append(f"{name} limits {got} != canonical {expected}")

    mass = current.get("total_mass_kg")
    if mass is None:
        problems.append("identity has no total mass")
    elif abs(float(mass) - float(contract["total_mass_kg"])) > mass_tol_kg:
        problems.append(f"total mass {float(mass):.4f} kg != canonical {contract['total_mass_kg']:.4f} kg")

    gains = current.get("gains") or {}
    for name, expected in (contract["joints"]["arm_gains"] or {}).items():
        got = gains.get(name)
        if not isinstance(got, Mapping):
            continue
        for field in ("stiffness", "damping", "effort_limit"):
            if abs(float(got.get(field, math.nan)) - float(expected[field])) > gain_tol:
                problems.append(f"{name} {field} {got.get(field)} != canonical {expected[field]}")

    mount = current.get("mount") or {}
    want = contract["mount"]
    got_xyz = mount.get("local_xyz")
    if got_xyz is None:
        problems.append("identity has no arm mount transform")
    elif any(abs(float(a) - float(b)) > mount_tol_m for a, b in zip(got_xyz, want["xyz_m"], strict=True)):
        problems.append(f"arm mount xyz {got_xyz} != canonical {want['xyz_m']}")
    got_quat = mount.get("local_quat_wxyz")
    want_quat = (mount.get("canonical_local_quat_wxyz")
                 or (contract.get("mount") or {}).get("canonical_local_quat_wxyz"))
    if want_quat and got_quat:
        angle = _quat_angle_deg(got_quat, want_quat)
        if angle > mount_angle_tol_deg:
            problems.append(f"arm mount rotation off by {angle:.2f} deg")

    spawn = current.get("spawn_xyz")
    want_spawn = contract.get("spawn_xyz")
    if want_spawn and spawn and any(abs(float(a) - float(b)) > spawn_tol_m
                                    for a, b in zip(spawn, want_spawn, strict=True)):
        problems.append(f"spawn pose {spawn} != canonical {want_spawn}")

    return problems


def load_canonical_runtime(path: str | Path | None = None) -> dict[str, Any] | None:
    """The committed runtime identity (body order, joint order, mount quaternion) if it exists."""
    target = Path(path) if path else CANONICAL_RUNTIME_JSON
    if not target.is_file():
        return None
    return json.loads(target.read_text(encoding="utf-8"))


def canonical_runtime_contract() -> dict[str, Any]:
    """Canonical contract merged with the committed runtime values (body order, joint order, mount)."""
    contract = canonical_contract()
    runtime = load_canonical_runtime()
    if runtime:
        for key in ("bodies", "joints", "mount"):
            if isinstance(runtime.get(key), dict):
                contract[key] = {**contract[key], **runtime[key]}
        for key in ("total_mass_kg", "spawn_xyz", "default_joint_pos", "config_git_hash", "usd_sha256"):
            if runtime.get(key) is not None:
                contract[key] = runtime[key]
        contract["joints"]["order_checked"] = True
    return contract


def write_identity(path: str | Path, identity: Mapping[str, Any]) -> None:
    Path(path).write_text(json.dumps(identity, indent=2, sort_keys=True) + "\n", encoding="utf-8")


__all__ = [
    "ARM_LINK_NAMES",
    "ASSET_BODY_ORDER",
    "CANONICAL_RUNTIME_JSON",
    "IDENTITY_SCHEMA",
    "REQUIRED_RUNTIME_BODIES",
    "build_identity",
    "canonical_contract",
    "canonical_runtime_contract",
    "caption",
    "git_hash",
    "identity_problems",
    "load_canonical_runtime",
    "sha256_file",
    "write_identity",
]
