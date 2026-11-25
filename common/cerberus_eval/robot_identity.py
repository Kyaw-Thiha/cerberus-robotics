"""Collect the runtime robot identity from a built Isaac env (single implementation for every entry point).

``scripts/host/identity_probe.py``, ``scripts/house_tour.py`` and ``scripts/scene_clip.py`` all must log the
SAME identity block; duplicating the attribute reads would let them drift.  This module reads the articulation and,
when a USD stage is available, the arm mount transform from the prim hierarchy.  It imports nothing from Isaac at
module import time.
"""

from __future__ import annotations

from typing import Any

from common.cerberus_description import go2_arx5_spec as spec
from common.cerberus_description import identity as ident


def _plain(value):
    """Torch tensors, numpy arrays and Isaac's array wrappers -> nested python lists."""
    if hasattr(value, "detach"):
        value = value.detach().cpu()
    if hasattr(value, "tolist"):
        return value.tolist()
    try:
        import numpy as np

        return np.asarray(value, dtype=float).tolist()
    except Exception:  # noqa: BLE001 - last resort: a flat sequence of numbers
        return [float(v) for v in value]


def joint_limits(robot, name: str):
    for holder in (getattr(robot, "data", None), robot):
        value = getattr(holder, name, None) if holder is not None else None
        if value is None:
            continue
        try:
            first = value[0]
        except (IndexError, TypeError):
            first = value
        return _plain(first)
    return None


def total_mass_kg(robot) -> float | None:
    view = getattr(robot, "root_physx_view", None)
    getter = getattr(view, "get_masses", None) if view is not None else None
    if getter is None:
        return None
    masses = getter()
    if hasattr(masses, "detach"):
        masses = masses.detach().cpu()
    # (num_envs, num_bodies) in Lab 3.0; older stacks return (num_bodies,)
    try:
        ndim = int(getattr(masses, "ndim", 0) or 0)
    except (TypeError, ValueError):
        ndim = 0
    if ndim > 1:
        masses = masses[0]
    values = _plain(masses)
    flat: list[float] = []
    for value in values if isinstance(values, (list, tuple)) else [values]:
        if isinstance(value, (list, tuple)):
            flat.extend(float(v) for v in value)
        else:
            flat.append(float(value))
    return float(sum(flat))


def joint_gain_table(env_cfg, joint_names: list[str]) -> dict[str, dict[str, Any]]:
    """Resolve each actuator group's joint pattern onto the joint list (names only, no wildcard engine)."""
    import fnmatch

    robot_cfg = env_cfg.scene.robot
    table: dict[str, dict[str, Any]] = {}
    for group, actuator in dict(robot_cfg.actuators).items():
        patterns = list(getattr(actuator, "joint_names_expr", []) or [])
        entry = {field: getattr(actuator, field, None) for field in
                 ("stiffness", "damping", "effort_limit", "effort_limit_sim", "joint_effort_limit")}
        entry = {k: float(v) for k, v in entry.items() if v is not None}
        for name in joint_names:
            if any(fnmatch.fnmatchcase(name, pattern) for pattern in patterns):
                table.setdefault(name, {"group": str(group), **entry})
    return table


def mount_from_stage(robot_prim_path: str):
    """Local transform of the arm ``base_link`` under the Go2 ``base`` (the 90 degree roll is preserved)."""
    try:
        import omni.usd
        from pxr import UsdGeom

        stage = omni.usd.get_context().get_stage()
        base = stage.GetPrimAtPath(f"{robot_prim_path}/Geometry/base")
        arm = stage.GetPrimAtPath(f"{robot_prim_path}/Geometry/base/base_link")
        if not (base and base.IsValid() and arm and arm.IsValid()):
            return None, None
        world_base = UsdGeom.Xformable(base).ComputeLocalToWorldTransform(0.0)
        world_arm = UsdGeom.Xformable(arm).ComputeLocalToWorldTransform(0.0)
        local = world_arm * world_base.GetInverse()
        t = local.ExtractTranslation()
        q = local.ExtractRotationQuat()
        real = float(q.GetReal())
        imag = q.GetImaginary()
        return [float(t[i]) for i in range(3)], [real, float(imag[0]), float(imag[1]), float(imag[2])]
    except Exception as exc:  # noqa: BLE001 - report absence; never invent a transform
        print(f"[identity] mount read failed: {type(exc).__name__}: {exc}", flush=True)
        return None, None


def collect_identity(*, robot, env_cfg, robot_prim_path: str = "/World/envs/env_0/Robot",
                     usd_path: str | None = None, policy: dict | None = None,
                     actuator_model: str = "implicit PD") -> dict[str, Any]:
    """The identity block for one run, ready to embed in the run json."""
    import torch  # noqa: F401 - only used to recognise tensors through the helpers

    body_names = list(robot.body_names)
    joint_names = list(robot.joint_names)
    spawn = getattr(env_cfg.scene.robot.init_state, "pos", None)
    mount_xyz, mount_quat = mount_from_stage(robot_prim_path)
    block = ident.build_identity(
        body_names=body_names,
        joint_names=joint_names,
        joint_pos_limits=joint_limits(robot, "joint_pos_limits"),
        joint_vel_limits=joint_limits(robot, "joint_vel_limits"),
        joint_effort_limits=joint_limits(robot, "joint_effort_limits"),
        total_mass_kg=total_mass_kg(robot),
        default_joint_pos=joint_limits(robot, "default_joint_pos"),
        spawn_xyz=list(spawn) if spawn is not None else None,
        mount_local_xyz=mount_xyz,
        mount_local_quat_wxyz=mount_quat,
        gains=joint_gain_table(env_cfg, joint_names),
        actuator_model=actuator_model,
        usd_path=usd_path or str(spec.fused_usd_path()),
        policy=policy,
    )
    block["checks"] = {"expected_bodies": len(ident.REQUIRED_RUNTIME_BODIES),
                       "expected_joints": len(spec.GO2_ARX5_EMBODIMENT.joint_names)}
    return block


def require_canonical(block: dict[str, Any]) -> list[str]:
    """Problems against the committed canonical identity; empty means this is the pipeline's robot."""
    return ident.identity_problems(block, ident.canonical_runtime_contract())
