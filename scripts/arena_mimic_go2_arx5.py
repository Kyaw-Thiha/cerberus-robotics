"""W2b pod script: fixed-base Go2 + ARX5 pick-and-place Mimic flow in a Lightwheel RoboCasa kitchen, composed by Arena.

Subcommands (all take --num_envs --report --headless --watchdog_s --dry-run, plus the kitchen environment flags):

  smoke     build the env (Lightwheel kitchen + go2_arx5 embodiment + pick-and-place task), reset, step zero actions,
            report observation/action structure, fixed-base check, arm hold drift and the Mimic API calls.
  record    scripted demos (pure-python waypoint state machine, policy/manipulation/go2_arx5_stack/waypoints.py) recorded
            through Isaac Lab's ActionStateRecorderManagerCfg to HDF5, the same approach as
            scripts/record_scripted_demos_go2_arx5.py but on the Arena-composed (mimic) env.
  annotate  add datagen_info + subtask_term_signals (auto mode, needs the `grasp_1` observation of the embodiment).
  generate  Isaac Lab Mimic data generation from the annotated file.

Which entry points are correct (read from third_party/IsaacLab-Arena at 311d0f0fc / Lab bb0c8e1b9, see
common/cerberus_worlds/arena_assets/go2_arx5_embodiment.py for the full list):
  * Arena has NO annotate/generate script of its own. Its docs run Isaac Lab's
    submodules/IsaacLab/scripts/imitation_learning/isaaclab_mimic/{annotate_demos,generate_dataset}.py with
    `--task <arena env name> --mimic --external_callback
    isaaclab_arena.environments.isaaclab_interop.environment_registration_callback` (+ `--external_environment_class_path
    module:Class` for an out-of-tree environment). `generate` uses exactly that, as a subprocess, so that a hang in
    SimulationApp.close() (docs/archive.md) cannot swallow the report.
  * `annotate` runs an in-process port of annotate_demos.py auto mode by default (`--engine inprocess`): the Lab
    script reads `args_cli.headless`, which the pinned AppLauncher does not register any more (AttributeError before it
    does anything; fixing it would mean patching Lab). `--engine lab` runs the Lab script anyway, for a Lab commit where
    it works.
  * Recording: Arena's docs use Lab's record_demos.py (teleop devices only). On a headless pod we record in-process.

The kitchen environment (riser block, plate, Lightwheel-SDK pick object) is Go2Arx5KitchenPickAndPlaceEnvironment in
common/cerberus_worlds/arena_assets/go2_arx5_embodiment.py; ALL stages build it from the same options, so pass the same
kitchen flags to record, annotate and generate. Scenes and the embodiment come from registry.get_backend('arena').

Pod usage (repo root on PYTHONPATH, Arena installed, Lightwheel SDK reachable):

    python scripts/arena_mimic_go2_arx5.py smoke --headless
    python scripts/arena_mimic_go2_arx5.py record --num_demos 10 --headless
    python scripts/arena_mimic_go2_arx5.py annotate --headless
    python scripts/arena_mimic_go2_arx5.py generate --generation_num_trials 20 --num_envs 4

Every subcommand writes its JSON report FIRST, then flushes and hard-exits with the real code (no
SimulationApp.close(), see docs/archive.md), with a faulthandler watchdog. `--dry-run` prints the resolved plan and
touches no Isaac. Exit codes: 0 pass, 1 fail, 2 bad args.

Verified on a pod (Sim 6.2 / Lab v3.0.0 GA, 2026-10-25): `smoke` passed in a Lightwheel kitchen
(data/reports/ga_upgrade/mimic_smoke.json). NOT verified on GA: `annotate` / `generate` -- Lab Mimic's own
`env.reset()` hits the upstream Arena `slice(None)` bug (docs/arena_integration_log.md, "Lab 3.0 GA upgrade", item 5).
The in-process annotate/record calls mirror Lab's annotate_demos.py / record_demos.py at the pinned commit; the
module docstring of go2_arx5_embodiment.py lists the remaining assumptions.
"""

from __future__ import annotations

import argparse
import faulthandler
import json
import math
import os
import random
import shlex
import subprocess
import sys
import time
import traceback
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SCRIPTS_DIR = Path(__file__).resolve().parent
for _p in (str(_REPO_ROOT), str(_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from record_scripted_demos_go2_arx5 import summarize_hdf5

from common.cerberus_compat.reset import reset_all
from common.cerberus_description.go2_arx5_spec import (
    ARX5_ARM_JOINTS,
    GO2_ARX5_EMBODIMENT,
)
from common.cerberus_description.sensors import camera_proof
from common.cerberus_description.sensors.arm_camera_config import (
    CameraRigSpec,
    look_at_quat_xyzw,
)
from common.cerberus_worlds import registry
from common.cerberus_worlds.arena_assets import go2_arx5_embodiment as emb
from policy.manipulation.go2_arx5_stack import layout
from policy.manipulation.go2_arx5_stack.waypoints import (
    PickPlaceConfig,
    ScriptedPickPlace,
)

COMMANDS = ("smoke", "record", "annotate", "generate")
BACKEND = "arena"
INTEROP_CALLBACK = "isaaclab_arena.environments.isaaclab_interop.environment_registration_callback"
LAB_MIMIC_SCRIPTS_REL = "submodules/IsaacLab/scripts/imitation_learning/isaaclab_mimic"
DEFAULT_ARENA_ROOT = "third_party/IsaacLab-Arena"
DEFAULT_RECORDED = "data/demos/arena_go2_arx5_kitchen_scripted.hdf5"
DEFAULT_ANNOTATED = "data/demos/arena_go2_arx5_kitchen_annotated.hdf5"
DEFAULT_GENERATED = "data/demos/arena_go2_arx5_kitchen_generated.hdf5"
DEFAULT_TRAINING_OUTPUT_DIR = _REPO_ROOT / "data" / "demos"
DIAGNOSTIC_EXPORT_ALL_NOTE = (
    "DIAGNOSTIC --export_all: exports FAILED episodes for recorder inspection; the HDF5 is NOT training data"
)
DEFAULT_REPORTS = {c: f"data/reports/arena_mimic_go2_arx5_{c}.json" for c in COMMANDS}
DEFAULT_NUM_ENVS = {"smoke": 1, "record": 1, "annotate": 1, "generate": 4}
SMOKE_BASE_Z_TOL_M = 0.01  # fixed base: the root must not move
SMOKE_ARM_DRIFT_TOL_RAD = 0.05  # zero relative-IK command must hold the stowed arm
SMOKE_OBJECT_Z_BAND_M = (-0.02, 0.15)  # pick/plate z relative to the support top after settling
# Q4: per-run trace metadata written into every trace row (TRACE_SCHEMA.md §C). The Q4 runner sets it before calling
# `main`; defaults keep a plain recorder run labelled correctly.
TRACE_META: dict = {"procedure": "pick_pipeline", "variant": "", "hold_mode": "as_run"}


def _env_flag(name: str) -> bool:
    """Boolean environment switch used as a CLI default (q4_run forwards fixed flags only)."""
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def strict_place_hold_samples(rest_s: float, control_dt: float) -> int:
    """Samples needed so the post-retreat DONE window spans at least ``rest_s`` seconds.

    The T2 predicate counts ``(n - 1) * dt`` across n consecutive resting samples; match that convention.
    """
    dt = float(control_dt)
    if not dt > 0.0:
        raise ValueError(f"control_dt must be > 0, got {control_dt!r}")
    if float(rest_s) < 0.0:
        raise ValueError(f"rest_s must be >= 0, got {rest_s!r}")
    return int(math.ceil(float(rest_s) / dt - 1e-9)) + 1


def strict_place_success_allowed(
    strict_flow: bool,
    machine_done: bool,
    hold_samples: int,
    rest_s: float,
    control_dt: float,
) -> bool:
    """Whether env success may end/label the episode after the strict release/retreat/rest flow."""
    if not strict_flow:
        return True
    return bool(machine_done) and int(hold_samples) >= strict_place_hold_samples(rest_s, control_dt)


def camera_sensors_enabled(args: argparse.Namespace) -> bool:
    """One switch for camera sensors/observations across record, annotate and _launch_app."""
    return bool(getattr(args, "enable_cameras", False))


# --- Q5 instrumentation helpers (pure python; unit-tested without Isaac) -------------------------------------
PLACE_PHASES = ("above_place", "descend_place", "open", "retreat")
DEBUG_CLOSEUP_CAMERA_NAME = "debug_closeup_cam"
DEBUG_CLOSEUP_DEFAULT_RESOLUTION = 512
DEBUG_CLOSEUP_PRIM_PATH = (
    "{ENV_REGEX_NS}/Robot/Geometry/base/base_link/link1/link2/link3/link4/link5/link6/debug_closeup_cam"
)
# Pad midpoint / TCP in link6 is +X 0.1502 m (go2_arx5_spec.GO2_ARX5_TCP_OFFSET_XYZ); look from just above the
# link6 housing down-forward at the two finger pads.
DEBUG_CLOSEUP_EYE_IN_LINK6_XYZ = (0.03, 0.0, 0.11)
DEBUG_CLOSEUP_TARGET_IN_LINK6_XYZ = (0.1502, 0.0, 0.0)


def find_contact_sensor_key(scene_keys, pick_name: str | None = None) -> str | None:
    """Real Arena contact sensor key: ``contact_sensor_<pick_name>`` (else any ``contact_sensor_*``)."""
    keys = [str(k) for k in (scene_keys or [])]
    if pick_name and f"contact_sensor_{pick_name}" in keys:
        return f"contact_sensor_{pick_name}"
    for key in keys:
        if key.startswith("contact_sensor_"):
            return key
    return None


def _to_plain(value):
    """tensor / ProxyArray / warp / numpy / list -> nested python list or scalar (never throws on None)."""
    if value is None:
        return None
    try:
        from common.cerberus_compat.isaac_data import as_tensor

        value = as_tensor(value)
    except Exception:  # noqa: BLE001
        pass
    if isinstance(value, (list, tuple)):
        return [_to_plain(v) for v in value]
    try:
        if hasattr(value, "detach"):
            value = value.detach()
        if hasattr(value, "cpu"):
            value = value.cpu()
        if hasattr(value, "tolist"):
            return value.tolist()
        if hasattr(value, "numpy"):
            return value.numpy().tolist()
    except Exception:  # noqa: BLE001
        pass
    try:
        import warp as wp

        return wp.to_torch(value).detach().cpu().tolist()
    except Exception:  # noqa: BLE001
        pass
    try:
        return float(value)
    except Exception:  # noqa: BLE001
        return value


def _uniform_list_depth(value) -> int:
    if not isinstance(value, (list, tuple)) or not value:
        return 0
    return 1 + _uniform_list_depth(value[0])


def _unwrap_env0(value, depth: int):
    """Drop ``depth`` leading batch axes (for shape (N, ...))."""
    out = value
    for _ in range(max(0, int(depth))):
        if isinstance(out, (list, tuple)) and out:
            out = out[0]
    return out


def _norm3(vec) -> float:
    return math.sqrt(sum(float(v) ** 2 for v in vec[:3]))


def _first_env_vec(value, n: int = 3):
    """First env's vector of length ``n`` as plain floats (unwraps leading batch axes); None if malformed."""
    data = _to_plain(value)
    while isinstance(data, (list, tuple)) and data and isinstance(data[0], (list, tuple)):
        data = data[0]
    if isinstance(data, (list, tuple)) and len(data) >= n:
        try:
            return [float(data[i]) for i in range(n)]
        except Exception:  # noqa: BLE001
            return None
    return None


def _read_contact_sensor_fields(env, sensor_key: str | None) -> dict:
    """Read the real arena contact sensor (``contact_sensor_dex_cube``) with as_tensor conversion."""
    if not sensor_key:
        raise KeyError("no contact_sensor_* entity in scene keys")
    sensor = env.scene[sensor_key]
    data = sensor.data
    out: dict = {"contact_sensor_key": sensor_key}
    net = getattr(data, "net_forces_w", None)
    if net is None:
        raise ValueError(f"{sensor_key}.data.net_forces_w is None")
    net_values = _to_plain(net)
    env0 = _unwrap_env0(net_values, _uniform_list_depth(net_values) - 2)
    if env0 and isinstance(env0[0], (list, tuple)):
        out["pad_cube_net_force_n"] = [round(_norm3(row), 3) for row in env0]
        out["cube_net_force_w"] = [
            round(sum(float(row[i]) for row in env0), 4) for i in range(len(env0[0]))
        ][:3]
    else:
        out["pad_cube_net_force_n"] = [round(_norm3(env0), 3)]
        out["cube_net_force_w"] = [round(float(v), 4) for v in list(env0)[:3]]
    fm = getattr(data, "force_matrix_w", None)
    if fm is not None:
        fm_values = _to_plain(fm)
        fm_env0 = _unwrap_env0(fm_values, _uniform_list_depth(fm_values) - 3)
        if fm_env0 and isinstance(fm_env0[0], (list, tuple)):
            if fm_env0[0] and isinstance(fm_env0[0][0], (list, tuple)):
                out["pad_cube_force_matrix_n"] = [
                    [round(_norm3(v), 3) for v in row] for row in fm_env0
                ]
            else:
                out["pad_cube_force_matrix_n"] = [round(_norm3(v), 3) for v in fm_env0]
        else:
            out["pad_cube_force_matrix_n"] = [round(_norm3(fm_env0), 3)]
    return out


def contact_from_probe_sample(sample) -> tuple[list[float] | None, float | None, str]:
    """Per-pad normal forces (N) from the Q3 PadCubeContacts sample merged into STATE by the probe."""
    if not isinstance(sample, dict):
        return None, None, "unavailable: no pad contact probe sample"
    contacts = sample.get("pad_cube_contacts")
    if not isinstance(contacts, dict):
        return None, None, "unavailable: no pad contact probe sample"
    if not contacts.get("available"):
        return None, None, str(contacts.get("error") or "unavailable: contact probe error")
    per_pad = []
    for pair in contacts.get("pairs") or []:
        value = pair.get("normal_force_sum_n")
        if value is None:
            value = sum(abs(float(v)) for v in (pair.get("force_n") or []))
        per_pad.append(round(float(value), 4))
    if not per_pad:
        return None, None, "unavailable: no pads in contact view"
    return per_pad, round(sum(per_pad), 4), "ok"


def read_q5_step_context(env, opts, pol, obs, phase: str) -> dict:
    """Best-effort cube/eef context for one Q5 trace row; records an error string instead of raising."""
    out = {
        "pick_key": None,
        "cube": None,
        "cube_edge_m": None,
        "cube_pos_w": None,
        "eef_pos_w": None,
        "eef_quat_w": None,
        "phase": phase,
        "error": None,
    }
    try:
        out["pick_key"] = emb.pick_entity_name(opts)
        edge = getattr(env, "_probe_cube_edge_m", None)
        if edge is None:
            edge = getattr(opts, "object_height_m", 0.0)
        out["cube_edge_m"] = float(edge)
        cube = env.scene[out["pick_key"]]
        out["cube"] = cube
        out["cube_pos_w"] = _first_env_vec(cube.data.root_pos_w, 3)
        post_policy = obs.get("policy", {}) if isinstance(obs, dict) else {}
        out["eef_pos_w"] = _first_env_vec(post_policy.get("eef_pos", pol["eef_pos"]), 3)
        out["eef_quat_w"] = _first_env_vec(post_policy.get("eef_quat", pol["eef_quat"]), 4)
    except BaseException as exc:  # noqa: BLE001 - per-step diagnostics must never abort an attempt
        out["error"] = f"{type(exc).__name__}: {exc}"
    return out


def offset_targets_forward(
    pick_pos,
    place_pos,
    base_xy=(0.0, 0.0),
    grasp_forward_offset_m: float = 0.0,
    place_forward_offset_m: float = 0.0,
):
    """Shift pick/place targets back along the base->object xy unit vector.

    ``grasp_forward_offset_m`` shifts BOTH targets (existing behaviour); ``place_forward_offset_m`` shifts
    ONLY the place target. The unit vector is computed from the original pick position (base->object).
    """
    pick = [float(v) for v in pick_pos]
    place = [float(v) for v in place_pos]
    grasp = float(grasp_forward_offset_m or 0.0)
    place_off = float(place_forward_offset_m or 0.0)
    if grasp == 0.0 and place_off == 0.0:
        return pick, place
    dx = pick[0] - float(base_xy[0])
    dy = pick[1] - float(base_xy[1])
    norm = math.hypot(dx, dy)
    if norm <= 1e-12:
        return pick, place
    ux, uy = dx / norm, dy / norm
    if grasp:
        pick = [pick[0] - grasp * ux, pick[1] - grasp * uy, pick[2]]
        place = [place[0] - grasp * ux, place[1] - grasp * uy, place[2]]
    if place_off:
        place = [place[0] - place_off * ux, place[1] - place_off * uy, place[2]]
    return pick, place


def place_xy_error_m(phase: str, cube_pos, target_pos) -> float | None:
    """Horizontal cube-to-target error in place phases (None in pick phases / missing data)."""
    if phase not in PLACE_PHASES or cube_pos is None or target_pos is None:
        return None
    try:
        return round(
            math.hypot(float(cube_pos[0]) - float(target_pos[0]), float(cube_pos[1]) - float(target_pos[1])),
            5,
        )
    except Exception:  # noqa: BLE001
        return None


def joint_limit_margin_rad(joint_positions, soft_limits, joint_names) -> tuple[float | None, list[str] | None]:
    """Smallest distance of any arm joint to its soft limit, and the joint name(s) at that margin."""
    try:
        margins = []
        for i, name in enumerate(joint_names):
            pos = float(joint_positions[i])
            limits = soft_limits[i]
            lo, hi = float(limits[0]), float(limits[1])
            if not (math.isfinite(lo) and math.isfinite(hi) and math.isfinite(pos)):
                continue
            margins.append((min(pos - lo, hi - pos), str(name)))
        if not margins:
            return None, None
        margin = min(value for value, _ in margins)
        names = [name for value, name in margins if abs(value - margin) <= 1e-9]
        return round(margin, 6), names
    except Exception:  # noqa: BLE001
        return None, None


def debug_closeup_camera_spec(resolution: int = DEBUG_CLOSEUP_DEFAULT_RESOLUTION) -> dict:
    """Pure descriptor for the extra pad-closeup camera (RGB only, 512x512 default)."""
    res = int(resolution)
    rot = look_at_quat_xyzw(DEBUG_CLOSEUP_EYE_IN_LINK6_XYZ, DEBUG_CLOSEUP_TARGET_IN_LINK6_XYZ)
    return {
        "name": DEBUG_CLOSEUP_CAMERA_NAME,
        "prim_path": DEBUG_CLOSEUP_PRIM_PATH,
        "parent_link": "link6",
        "data_types": ["rgb"],
        "resolution": res,
        "height": res,
        "width": res,
        "update_period": 0.0,
        "pos_xyz": list(DEBUG_CLOSEUP_EYE_IN_LINK6_XYZ),
        "rot_xyzw": list(rot),
        "convention": "ros",
        "target_in_link6_xyz": list(DEBUG_CLOSEUP_TARGET_IN_LINK6_XYZ),
        "spawn": {
            "focal_length": 2.8,
            "focus_distance": 0.18,
            "horizontal_aperture": 5.376,
            "clipping_range": [0.01, 10.0],
        },
    }


def _debug_closeup_camera_cfg(resolution: int):
    """Build the Isaac Lab CameraCfg behind --debug_closeup_camera (lazy imports; record only)."""
    import isaaclab.sim as sim_utils
    from isaaclab.sensors import CameraCfg

    spec = debug_closeup_camera_spec(resolution)
    spawn = sim_utils.PinholeCameraCfg(
        focal_length=spec["spawn"]["focal_length"],
        focus_distance=spec["spawn"]["focus_distance"],
        horizontal_aperture=spec["spawn"]["horizontal_aperture"],
        clipping_range=tuple(spec["spawn"]["clipping_range"]),
    )
    return CameraCfg(
        prim_path=spec["prim_path"],
        update_period=float(spec["update_period"]),
        height=int(spec["height"]),
        width=int(spec["width"]),
        data_types=list(spec["data_types"]),
        spawn=spawn,
        offset=CameraCfg.OffsetCfg(
            pos=tuple(spec["pos_xyz"]),
            rot=tuple(spec["rot_xyzw"]),
            convention="ros",
        ),
    )


def _add_debug_closeup_camera(env_cfg, resolution: int) -> str:
    """Attach the extra camera to the composed scene cfg without touching the target camera config."""
    cfg = _debug_closeup_camera_cfg(resolution)
    setattr(env_cfg.scene, DEBUG_CLOSEUP_CAMERA_NAME, cfg)
    return DEBUG_CLOSEUP_CAMERA_NAME


def mark_debug_closeup_presence(metrics: dict, present: bool) -> dict:
    """Record whether the debug closeup camera survived scene construction; keep any earlier error."""
    entry = metrics.setdefault("debug_closeup_camera", {})
    entry["present_in_scene"] = bool(present)
    if not present:
        entry.setdefault("error", f"{DEBUG_CLOSEUP_CAMERA_NAME} missing from scene keys after make")
    return entry


def build_overlay_lines(phase, cube_z, contact_force_n, step) -> list[str]:
    """Per-step overlay lines: phase, cube z, contact N (per pad), step."""
    return camera_proof.overlay_lines(phase, cube_z, contact_force_n, step)


def _material_dict_from_prim(stage, prim) -> dict | None:
    """Physics material bound to a collider prim (USD static/dynamic friction + combine mode)."""
    try:
        from pxr import UsdPhysics

        rel = prim.GetRelationship("material:binding:physics")
        mat_prim = None
        if rel and rel.GetTargets():
            mat_prim = stage.GetPrimAtPath(rel.GetTargets()[0])
        if not mat_prim or not mat_prim.IsValid():
            return None
        api = UsdPhysics.MaterialAPI(mat_prim)
        combine = None
        for attr_name in ("physxMaterial:frictionCombineMode", "physics:frictionCombineMode"):
            attr = mat_prim.GetAttribute(attr_name)
            if attr and attr.Get() is not None:
                combine = attr.Get()
                break
        return {
            "material_path": str(mat_prim.GetPath()),
            "static_friction": float(api.GetStaticFrictionAttr().Get())
            if api.GetStaticFrictionAttr() and api.GetStaticFrictionAttr().Get() is not None else None,
            "dynamic_friction": float(api.GetDynamicFrictionAttr().Get())
            if api.GetDynamicFrictionAttr() and api.GetDynamicFrictionAttr().Get() is not None else None,
            "friction_combine_mode": combine,
        }
    except Exception as exc:  # noqa: BLE001
        return {"error": f"{type(exc).__name__}: {exc}"}


def _colliders_materials_under(stage, root_prim) -> list[dict]:
    from pxr import Usd, UsdPhysics

    out = []
    if root_prim is None or not root_prim.IsValid():
        return out
    for prim in Usd.PrimRange(root_prim, Usd.TraverseInstanceProxies()):
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        out.append({"path": str(prim.GetPath()), "material": _material_dict_from_prim(stage, prim)})
    return out


def _physx_material_properties(asset) -> dict:
    try:
        view = getattr(asset, "root_view", None)
        if view is None:
            view = getattr(asset, "root_physx_view", None)
        if view is None:
            return {"error": "no root_view/root_physx_view"}
        getter = getattr(view, "get_material_properties", None)
        if getter is None:
            return {"error": "no get_material_properties on PhysX view"}
        return {"values": _to_plain(getter())}
    except Exception as exc:  # noqa: BLE001
        return {"error": f"{type(exc).__name__}: {exc}"}


def _physics_readback_report(env, opts) -> dict:
    """Once-per-run cube/pad physics read-back from PhysX/USD (errors recorded, never raised)."""
    out: dict = {
        "object_height_m": float(opts.object_height_m),
        "probe_cube_edge_m": getattr(env, "_probe_cube_edge_m", None),
        "cube": {},
        "pads": {},
        "errors": [],
    }
    pick_name = emb.pick_entity_name(opts)
    try:
        cube = env.scene[pick_name]
    except Exception as exc:  # noqa: BLE001
        out["errors"].append(f"cube entity: {type(exc).__name__}: {exc}")
        cube = None
    if cube is not None:
        out["cube"]["scene_key"] = pick_name
        try:
            view = getattr(cube, "root_view", None)
            if view is None:
                view = getattr(cube, "root_physx_view", None)
            if view is None:
                raise AttributeError("no root_view/root_physx_view on cube")
            masses = _to_plain(view.get_masses())
            if isinstance(masses, list):
                masses = masses[0] if masses else None
            out["cube"]["mass_kg_physx"] = float(masses) if masses is not None else None
        except Exception as exc:  # noqa: BLE001
            out["cube"]["mass_kg_physx"] = f"unavailable: {type(exc).__name__}: {exc}"
        out["cube"]["physx_material_properties"] = _physx_material_properties(cube)
    stage = None
    try:
        import omni.usd

        stage = omni.usd.get_context().get_stage()
    except Exception as exc:  # noqa: BLE001
        out["errors"].append(f"stage: {type(exc).__name__}: {exc}")
    if stage is not None:
        try:
            from pxr import Usd, UsdGeom

            cube_prim = None
            if cube is not None:
                prim_path = str(
                    getattr(getattr(cube, "cfg", None), "prim_path", "") or getattr(cube, "prim_path", "")
                )
                prim_path = prim_path.replace("{ENV_REGEX_NS}", "/World/envs/env_0")
                if prim_path:
                    cube_prim = stage.GetPrimAtPath(prim_path)
            if cube_prim is None or not cube_prim.IsValid():
                for prim in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
                    if prim.GetName() in (pick_name, "dex_cube", "pick_box") and prim.IsActive():
                        cube_prim = prim
                        break
            if cube_prim is not None and cube_prim.IsValid():
                out["cube"]["usd_prim_path"] = str(cube_prim.GetPath())
                mass_attr = cube_prim.GetAttribute("physics:mass")
                out["cube"]["mass_kg_usd"] = (
                    float(mass_attr.Get()) if mass_attr and mass_attr.Get() is not None else None
                )
                try:
                    cache = UsdGeom.BBoxCache(
                        Usd.TimeCode.Default(),
                        [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy],
                    )
                    rng = cache.ComputeWorldBound(cube_prim).ComputeAlignedRange()
                    if not rng.IsEmpty():
                        lo, hi = rng.GetMin(), rng.GetMax()
                        extents = [float(hi[i] - lo[i]) for i in range(3)]
                        out["cube"]["usd_extents_m"] = extents
                        out["cube"]["usd_edge_m"] = extents[2]
                except Exception as exc:  # noqa: BLE001
                    out["cube"]["usd_edge_error"] = f"{type(exc).__name__}: {exc}"
                colliders = _colliders_materials_under(stage, cube_prim)
                out["cube"]["colliders"] = colliders
                first_mat = next((c.get("material") for c in colliders if c.get("material")), None)
                if first_mat:
                    out["cube"].update({
                        "static_friction": first_mat.get("static_friction"),
                        "dynamic_friction": first_mat.get("dynamic_friction"),
                        "friction_combine_mode": first_mat.get("friction_combine_mode"),
                        "material_path": first_mat.get("material_path"),
                    })
                else:
                    out["cube"]["material_error"] = "no physics material found on cube colliders"
            else:
                out["cube"]["usd_error"] = "cube prim not found on stage"

            robot = None
            try:
                robot = env.scene[emb.ROBOT_SCENE_KEY]
            except Exception:  # noqa: BLE001
                pass
            robot_path = str(
                getattr(getattr(robot, "cfg", None), "prim_path", "") or getattr(robot, "prim_path", "")
            )
            robot_path = robot_path.replace("{ENV_REGEX_NS}", "/World/envs/env_0")
            robot_prim = stage.GetPrimAtPath(robot_path) if robot_path else None
            if robot_prim is None or not robot_prim.IsValid():
                for prim in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
                    if prim.GetName() in ("Robot", "go2_arx5") and prim.IsActive():
                        robot_prim = prim
                        break
            if robot_prim is not None and robot_prim.IsValid():
                for link in ("link7", "link8"):
                    link_prim = None
                    for prim in Usd.PrimRange(robot_prim, Usd.TraverseInstanceProxies()):
                        if prim.GetName() == link and prim.IsActive():
                            link_prim = prim
                            break
                    entry: dict = {}
                    if link_prim is None:
                        entry["error"] = f"{link} prim not found under robot"
                    else:
                        colliders = _colliders_materials_under(stage, link_prim)
                        entry["colliders"] = colliders
                        mats = [c.get("material") for c in colliders if c.get("material")]
                        if mats:
                            entry.update({
                                "static_friction": mats[0].get("static_friction"),
                                "dynamic_friction": mats[0].get("dynamic_friction"),
                                "friction_combine_mode": mats[0].get("friction_combine_mode"),
                                "material_path": mats[0].get("material_path"),
                            })
                        else:
                            entry["material_error"] = "no physics material found on pad colliders"
                    out["pads"][link] = entry
                if robot is not None:
                    out["pads"]["robot_physx_material_properties"] = _physx_material_properties(robot)
            else:
                out["pads"]["error"] = "robot prim not found on stage"
        except Exception as exc:  # noqa: BLE001
            out["errors"].append(f"usd: {type(exc).__name__}: {exc}")
    out["cube_edge_in_use"] = {
        "object_height_m": float(opts.object_height_m),
        "usd_edge_m": out["cube"].get("usd_edge_m"),
        "probe_cube_edge_m": getattr(env, "_probe_cube_edge_m", None),
        "geometry_edge_m": float(getattr(env, "_probe_cube_edge_m", opts.object_height_m)),
    }
    if out["cube"].get("usd_edge_m") is not None:
        out["cube_edge_comparison"] = dict(out["cube_edge_in_use"])
    return out


# ---------------------------------------------------------------------------------------------------------
# Parsing and planning (pure python)
# ---------------------------------------------------------------------------------------------------------
def _add_common(p: argparse.ArgumentParser, command: str) -> None:
    p.add_argument("--num_envs", type=int, default=DEFAULT_NUM_ENVS[command])
    p.add_argument("--report", type=str, default=DEFAULT_REPORTS[command])
    p.add_argument("--headless", action="store_true", default=False, help="no Kit viewport (pods have no display)")
    p.add_argument(
        "--watchdog_s", type=float, default=900.0, help="dump all thread stacks every N s if hung (0 disables)"
    )
    p.add_argument(
        "--dry-run",
        "--dry_run",
        dest="dry_run",
        action="store_true",
        help="print the resolved plan and exit; imports no Isaac (exit 0 if the plan has no problems)",
    )
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--device", type=str, default="cuda:0")
    emb.add_environment_cli_args(p)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("smoke", help="build, reset, step, report")
    _add_common(p, "smoke")
    p.add_argument("--steps", type=int, default=30, help="zero-action steps after the reset")
    p.add_argument(
        "--env_kind",
        choices=("mimic", "rl"),
        default="mimic",
        help="mimic: ArenaEnvBuilderCfg(mimic=True) (ManagerBasedRLMimicEnv, what Mimic uses); rl: the plain Arena env",
    )

    p = sub.add_parser("record", help="scripted demos -> HDF5 (in-process, mimic env)")
    _add_common(p, "record")
    p.add_argument("--num_demos", type=int, default=10, help="successful demos to record")
    p.add_argument("--output", type=str, default=DEFAULT_RECORDED)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--num_success_steps", type=int, default=10, help="consecutive success steps that conclude a demo")
    p.add_argument("--max_attempts", type=int, default=0, help="stop after this many episodes (0: 3 x num_demos + 5)")
    p.add_argument("--max_episode_steps", type=int, default=600)
    p.add_argument("--pre_settle_steps", type=int, default=10, help="zero-action steps after reset before planning")
    p.add_argument("--settle_steps", type=int, default=30, help="extra steps to wait for success after the script ends")
    p.add_argument("--grasp_pitch_deg", type=float, default=math.degrees(layout.GRASP_PITCH_RAD))
    p.add_argument("--grasp_yaw_deg", type=float, default=90.0, help="offset from object yaw for the world-Z grasp orientation")
    p.add_argument("--hover_height", type=float, default=layout.HOVER_HEIGHT)
    p.add_argument("--grasp_z_offset", type=float, default=0.0, help="TCP height above the object root at grasp (m)")
    p.add_argument("--pick_center_dz", type=float, default=0.0, help="object root -> grasp centre z offset (m); tune")
    p.add_argument(
        "--cube_z_override",
        type=float,
        default=None,
        help="place the pick object at this world z after each reset. Raises the object instead of raising the riser, "
             "so one build tests several reach conditions (job-q3 (2))",
    )
    p.add_argument(
        "--grasp_forward_offset_m",
        type=float,
        default=0.0,
        help=(
            "shift every target back along the robot->object direction by this many metres. The pads sit 0.0636 m "
            "beyond the eef_link prim (measured, usd_checks.grasp_geometry), so a TCP-at-object grasp closes past the "
            "object; 0.0636 puts the pads on it without touching the frames."
        ),
    )
    p.add_argument(
        "--place_rot_tol",
        type=float,
        default=None,
        help="rotation tolerance (rad) for the ABOVE_PLACE / DESCEND_PLACE arrival test only; default = the pick rot_tol "
             "(0.08). Q5 run 1: joint6 is pinned at its limit at the plate pose, rot_err stays 0.07-0.28 rad",
    )
    p.add_argument(
        "--place_forward_offset_m",
        type=float,
        default=0.0,
        help="shift ONLY the place target back toward the base along the robot->object unit vector (m); "
             "the pick target is unchanged (use --grasp_forward_offset_m for both)",
    )
    p.add_argument(
        "--debug_closeup_camera",
        action="store_true",
        default=False,
        help="Run-1 debug: add one extra RGB camera aimed at the two finger pads and write closeup.mp4 "
             "into the camera proof dir (off by default; does not alter wrist/global cameras)",
    )
    p.add_argument(
        "--debug_closeup_resolution",
        type=int,
        default=DEBUG_CLOSEUP_DEFAULT_RESOLUTION,
        help="square resolution of --debug_closeup_camera (default 512)",
    )
    p.add_argument("--close_pause_steps", type=int, default=PickPlaceConfig.close_pause_steps)
    p.add_argument(
        "--probe_object",
        action="store_true",
        help="after the env is built, dump the spawned pick object's prim path, world scale, collision AABB, "
             "approximation/offsets, mass and material, plus the support top z (job-q3 (1)); no attempts are recorded",
    )
    p.add_argument("--open_pause_steps", type=int, default=PickPlaceConfig.open_pause_steps)
    p.add_argument("--max_phase_steps", type=int, default=PickPlaceConfig.max_phase_steps)
    # Q4 hold modes (PLAN C1, CONTRACT 3.1). Defaults reproduce the pre-Q4 behaviour exactly.
    p.add_argument(
        "--hold_mode",
        choices=("as_run", "zero_delta", "closed_loop"),
        default="as_run",
        help="servo during close/lift: as_run (pre-Q4), zero_delta (literal zero pose command), "
             "closed_loop (command the full clipped error every step)",
    )
    p.add_argument("--lift_speed_m_s", type=float, default=PickPlaceConfig.lift_speed_m_s,
                   help="closed_loop: commanded z rate of the grasp target during lift (m/s)")
    p.add_argument("--lift_speed_scale", type=float, default=1.0, help="0.5 = half-speed lift")
    p.add_argument("--place_hold_steps", type=int, default=0,
                   help="diagnosis: hold still with the gripper closed this many steps after above_place arrival")
    p.add_argument("--descend_place_speed_scale", type=float, default=1.0,
                   help="diagnosis: scale the per-step command clip during descend_place only")
    p.add_argument(
        "--strict_place_flow",
        action="store_true",
        default=_env_flag("CERBERUS_STRICT_PLACE_FLOW"),
        help="STRICT PLACE: ignore env success until open->retreat->rest hold completes; accept DESCEND_PLACE "
             "with pre-registered plate footprint/rest-z tolerances and RETREAT by vertical clearance only "
             "(default off keeps pre-S18 behavior; env CERBERUS_STRICT_PLACE_FLOW=1 enables it through q4_run)",
    )
    p.add_argument(
        "--strict_place_rest_s",
        type=float,
        default=1.0,
        help="STRICT PLACE: hold after retreat for at least this many seconds before ending (default 1.0 = T2)",
    )
    p.add_argument(
        "--strict_place_half_extent_m",
        type=float,
        default=0.05,
        help="STRICT PLACE: DESCEND_PLACE acceptance half extent around plate centre (default 0.05 = T2)",
    )
    p.add_argument(
        "--strict_place_z_tol_m",
        type=float,
        default=0.015,
        help="STRICT PLACE: DESCEND_PLACE acceptance z tolerance around rest height (default 0.015 = T2)",
    )
    p.add_argument("--settle_delay_s", type=float, default=0.0,
                   help="zero-speed wait between the end of close and the start of lift (s)")
    # Video evidence (the W2 brief requires clips of at least five attempts). Off by default: it needs
    # AppLauncher(enable_cameras=True), which costs VRAM and slows the loop.
    p.add_argument("--capture-dir", type=str, default="", help="write one MP4 per attempt here (empty: no capture)")
    p.add_argument("--capture-attempts", type=int, default=5, help="first N attempts to film")
    p.add_argument("--capture-every", type=int, default=3, help="capture one frame every N control steps")
    p.add_argument("--capture-fps", type=int, default=10, help="playback fps of the MP4")
    # Camera proof: stills/mp4 from the REAL configured sensors (wrist + global), not the capture rig above.
    p.add_argument(
        "--camera-proof-dir",
        type=str,
        default="",
        help="save wrist RGB/depth + global RGB PNGs at phase boundaries, per-image stats and one side-by-side mp4 "
             "per attempt here (only with --enable_cameras)",
    )
    p.add_argument(
        "--camera-proof-ring",
        type=int,
        default=camera_proof.MAX_MP4_FRAMES,
        help="per-step frames kept in memory per attempt for the proof mp4",
    )
    p.add_argument(
        "--no-stills",
        action="store_true",
        help="camera-proof fallback: cameras stay composed, but no PNG/npy/mp4 is written",
    )
    p.add_argument(
        "--export_all",
        action="store_true",
        help="DIAGNOSTIC: export failed episodes too (default exports succeeded only), to check what the recorder "
             "writes (e.g. camera_obs) when no episode succeeds. Never use for training data.",
    )
    p.add_argument(
        "--trace",
        type=str,
        default="",
        help="write a per-step JSONL (phase, fingers, pick-object z, eef z, success) for the first --trace-attempts",
    )
    p.add_argument("--trace-attempts", type=int, default=2)

    p = sub.add_parser("annotate", help="add datagen_info and subtask signals to recorded demos")
    _add_common(p, "annotate")
    p.add_argument("--input_file", type=str, default=DEFAULT_RECORDED)
    p.add_argument("--output_file", type=str, default=DEFAULT_ANNOTATED)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--engine", choices=("inprocess", "lab"), default="inprocess")
    _add_lab_args(p)

    p = sub.add_parser("generate", help="Isaac Lab Mimic data generation (Lab generate_dataset.py via Arena interop)")
    _add_common(p, "generate")
    p.add_argument("--input_file", type=str, default=DEFAULT_ANNOTATED)
    p.add_argument("--output_file", type=str, default=DEFAULT_GENERATED)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--generation_num_trials", type=int, default=10)
    p.add_argument("--min_generated", type=int, default=1, help="demos the output must contain to pass")
    p.add_argument(
        "--accept_timeout",
        action="store_true",
        help="pass when the Lab process had to be killed after --timeout_s but the output has >= --min_generated demos",
    )
    _add_lab_args(p)
    return parser


def _add_lab_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--arena_root", type=str, default=DEFAULT_ARENA_ROOT, help="Arena checkout with its Lab submodule")
    p.add_argument("--lab_python", type=str, default=sys.executable, help="interpreter for the Lab scripts")
    p.add_argument("--timeout_s", type=float, default=3600.0, help="kill the Lab subprocess after this long")


def _resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else _REPO_ROOT / p


def _is_default_training_output(path: str | Path) -> bool:
    """True when ``path`` is inside the default training-dataset directory (data/demos)."""
    resolved = _resolve(path).resolve()
    training_dir = DEFAULT_TRAINING_OUTPUT_DIR.resolve()
    return resolved == training_dir or training_dir in resolved.parents


def validate_args(args: argparse.Namespace) -> list[str]:
    """Hard argument problems (exit 2)."""
    problems = []
    if args.num_envs < 1:
        problems.append("--num_envs must be >= 1")
    cmd = args.command
    if cmd in ("record", "annotate") and args.num_envs != 1:
        problems.append(f"{cmd} runs a single env (--num_envs 1); got {args.num_envs}")
    if cmd == "smoke" and args.steps < 1:
        problems.append("--steps must be >= 1")
    if cmd == "record":
        if args.num_demos < 1:
            problems.append("--num_demos must be >= 1")
        if args.num_success_steps < 1 or args.max_attempts < 0 or args.pre_settle_steps < 0 or args.settle_steps < 0:
            problems.append("--num_success_steps >= 1, --max_attempts/--pre_settle_steps/--settle_steps >= 0")
        if not math.isfinite(args.grasp_yaw_deg):
            problems.append("--grasp_yaw_deg must be finite")
        if args.max_episode_steps < 1 or args.hover_height <= 0:
            problems.append("--max_episode_steps >= 1 and --hover_height > 0")
        if min(args.close_pause_steps, args.open_pause_steps, args.max_phase_steps) < 1:
            problems.append("--close_pause_steps/--open_pause_steps/--max_phase_steps must be >= 1")
        if not (math.isfinite(args.strict_place_rest_s) and args.strict_place_rest_s >= 0.0):
            problems.append("--strict_place_rest_s must be finite and >= 0")
        if not (math.isfinite(args.strict_place_half_extent_m) and args.strict_place_half_extent_m > 0.0):
            problems.append("--strict_place_half_extent_m must be finite and > 0")
        if not (math.isfinite(args.strict_place_z_tol_m) and args.strict_place_z_tol_m > 0.0):
            problems.append("--strict_place_z_tol_m must be finite and > 0")
        if getattr(args, "export_all", False) and _is_default_training_output(args.output):
            problems.append(
                "--export_all is a diagnostic that exports FAILED episodes and refuses the default "
                "training output directory (data/demos); pass an explicit diagnostic --output path"
            )
        if getattr(args, "debug_closeup_camera", False):
            res = int(getattr(args, "debug_closeup_resolution", DEBUG_CLOSEUP_DEFAULT_RESOLUTION))
            if not 16 <= res <= 8192:
                problems.append("--debug_closeup_resolution must be in [16, 8192]")
    for attr in ("output", "input_file", "output_file"):
        value = getattr(args, attr, None)
        if value is not None and not str(value).endswith((".hdf5", ".h5")):
            problems.append(f"--{attr} must end in .hdf5")
    if cmd == "generate":
        if args.generation_num_trials < 1 or args.min_generated < 1:
            problems.append("--generation_num_trials and --min_generated must be >= 1")
        if str(args.seed) == str(args.generation_num_trials):
            # Lab's unrecognised-argument check intersects the *tokens* both parsers left over (list_intersection),
            # so equal values of two flags that only one parser knows are reported as unrecognised arguments.
            problems.append("--seed and --generation_num_trials must differ (Lab token-set argument check)")
    if getattr(args, "timeout_s", 1.0) <= 0:
        problems.append("--timeout_s must be > 0")
    return problems


def attempt_budget(args: argparse.Namespace) -> int:
    return args.max_attempts if args.max_attempts > 0 else 3 * args.num_demos + 5


def pick_place_config(args: argparse.Namespace, control_dt: float | None = None) -> PickPlaceConfig:
    opts = emb.options_from_namespace(args)
    return PickPlaceConfig(
        cube_size=opts.object_height_m,
        hover_height=args.hover_height,
        grasp_z_offset=args.grasp_z_offset,
        ik_scale=layout.IK_ACTION_SCALE,
        close_pause_steps=args.close_pause_steps,
        open_pause_steps=args.open_pause_steps,
        max_phase_steps=args.max_phase_steps,
        hold_mode=getattr(args, "hold_mode", "as_run"),
        lift_speed_m_s=getattr(args, "lift_speed_m_s", PickPlaceConfig.lift_speed_m_s),
        lift_speed_scale=getattr(args, "lift_speed_scale", 1.0),
        settle_delay_s=getattr(args, "settle_delay_s", 0.0),
        place_hold_steps=getattr(args, "place_hold_steps", 0),
        place_rot_tol=getattr(args, "place_rot_tol", None),
        descend_place_speed_scale=getattr(args, "descend_place_speed_scale", 1.0),
        strict_place_flow=bool(getattr(args, "strict_place_flow", False)),
        strict_place_half_extents_m=(
            float(getattr(args, "strict_place_half_extent_m", 0.05)),
            float(getattr(args, "strict_place_half_extent_m", 0.05)),
        ),
        strict_place_z_tol_m=float(getattr(args, "strict_place_z_tol_m", 0.015)),
        control_dt=(PickPlaceConfig.control_dt if control_dt is None else float(control_dt)),
    )


def env_cli_args(
    opts: emb.KitchenOptions, args: argparse.Namespace | None = None
) -> list[str]:
    """The kitchen + camera flags as an argv fragment (consumed by Arena's interop callback)."""
    cli = [
        "--kitchen_scene",
        opts.kitchen_scene,
        "--pick_object",
        opts.pick_object,
        "--pick_kind",
        opts.pick_kind,
        "--pick_box_size_m",
        repr(float(opts.pick_box_size_m)),
        "--robot_xy",
        *[repr(float(v)) for v in opts.robot_xy],
        "--riser_height_m",
        repr(float(opts.riser_height_m)),
        "--object_height_m",
        repr(float(opts.object_height_m)),
        "--plate_size_m",
        *[repr(float(v)) for v in opts.plate_size_m],
        "--plate_thickness_m",
        repr(float(opts.plate_thickness_m)),
        "--episode_length_s",
        repr(float(opts.episode_length_s)),
    ]
    if args is not None:
        if camera_sensors_enabled(args):
            cli.append("--enable_cameras")
        for name in ("camera_mode", "camera_resolution", "camera_randomization"):
            value = getattr(args, name, None)
            if value is not None:
                cli += [f"--{name}", str(value)]
    return cli


def lab_script_path(arena_root: str | Path, name: str) -> Path:
    return _resolve(arena_root) / LAB_MIMIC_SCRIPTS_REL / name


def lab_command(args: argparse.Namespace, stage: str) -> list[str]:
    """Isaac Lab Mimic script command line through Arena's interop callback (`stage`: annotate or generate)."""
    opts = emb.options_from_namespace(args)
    script = {"annotate": "annotate_demos.py", "generate": "generate_dataset.py"}[stage]
    cmd = [
        args.lab_python,
        str(lab_script_path(args.arena_root, script)),
        "--task",
        emb.ENV_NAME,
        "--mimic",
        "--external_callback",
        INTEROP_CALLBACK,
        "--external_environment_class_path",
        emb.ENV_FACTORY_PATH,
        "--device",
        args.device,
        "--seed",
        str(args.seed),
        "--num_envs",
        str(args.num_envs),
        "--no_solve_relations",  # the interop callback would otherwise solve relations (default True); we place by pose
        "--input_file",
        str(_resolve(args.input_file)),
        "--output_file",
        str(_resolve(args.output_file)),
    ]
    if stage == "annotate":
        cmd.append("--auto")
    else:
        cmd += ["--generation_num_trials", str(args.generation_num_trials)]
    return cmd + env_cli_args(opts, args)


def lab_env(headless: bool = True) -> dict[str, str]:
    """Environment for the Lab subprocess: repo root importable (our env factory) and Kit headless."""
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(p for p in (str(_REPO_ROOT), env.get("PYTHONPATH", "")) if p)
    if headless:
        env["HEADLESS"] = "1"
    return env


def resolve_plan(args: argparse.Namespace) -> dict:
    """Resolve scene, embodiment, geometry and commands. Pure python, never imports Isaac. Raises ValueError (exit 2)."""
    backend = registry.get_backend(BACKEND)
    opts = emb.options_from_namespace(args)
    scene_id = backend.normalize_scene_ref(opts.kitchen_scene)  # ValueError on a bad ref
    info = backend.describe_scene(scene_id)
    problems = list(emb.validate_options(opts))
    warnings = list(emb.option_warnings(opts))
    if getattr(args, "camera_proof_dir", "") and not camera_sensors_enabled(args):
        warnings.append("--camera-proof-dir needs --enable_cameras; no camera proof will be written")
    if getattr(args, "debug_closeup_camera", False):
        if not getattr(args, "camera_proof_dir", ""):
            warnings.append("--debug_closeup_camera has no --camera-proof-dir; closeup.mp4 will not be written")
        if getattr(args, "no_stills", False):
            warnings.append("--debug_closeup_camera is set with --no-stills; no closeup.mp4 will be written")
    if getattr(args, "export_all", False):
        warnings.append(f"{DIAGNOSTIC_EXPORT_ALL_NOTE} (output {args.output})")
    if info.get("kind") != "lightwheel":
        problems.append(f"the kitchen environment needs a Lightwheel kitchen, got {info.get('kind')!r} ({scene_id})")
    plan: dict = {
        "command": args.command,
        "backend": BACKEND,
        "backend_class": type(backend).__name__,
        "scene_id": scene_id,
        "scene": info,
        "embodiment": {
            "name": GO2_ARX5_EMBODIMENT.name,
            "arena_asset": emb.GO2_ARX5_ARENA_NAME,
            "joint_groups": {k: list(v) for k, v in GO2_ARX5_EMBODIMENT.joint_groups.items()},
            "fixed_base": True,
            "action_dim": emb.ACTION_DIM,
            "arm_action": emb.ARM_ACTION_SPEC,
            "gripper_action": emb.GRIPPER_ACTION_SPEC,
            "leg_action_term": None,
            "observation_terms": list(emb.OBSERVATION_TERMS),
            "subtask_terms": list(emb.SUBTASK_TERM_NAMES),
            "ee_frame": {"name": emb.EE_FRAME_NAME, "source": emb.ROBOT_BASE_PRIM_PATH, "target": emb.EE_TARGET_PRIM_PATH},
            "control": {"sim_dt": emb.SIM_DT, "decimation": emb.DECIMATION},
        },
        "environment": {
            "name": emb.ENV_NAME,
            "factory": emb.ENV_FACTORY_PATH,
            "options": opts.to_dict(),
            "geometry": emb.kitchen_geometry(opts),
        },
        "cameras": {
            **CameraRigSpec.from_args(args).to_dict(),
            "enabled": camera_sensors_enabled(args),
        },
        "debug_closeup_camera": {
            "enabled": bool(getattr(args, "debug_closeup_camera", False)),
            **debug_closeup_camera_spec(
                int(getattr(args, "debug_closeup_resolution", DEBUG_CLOSEUP_DEFAULT_RESOLUTION))
            ),
            **({"output": "closeup.mp4"} if getattr(args, "debug_closeup_camera", False) else {}),
        },
        "camera_proof": {
            "dir": getattr(args, "camera_proof_dir", ""),
            "ring": getattr(args, "camera_proof_ring", camera_proof.MAX_MP4_FRAMES),
            "no_stills": bool(getattr(args, "no_stills", False)),
        },
        "num_envs": args.num_envs,
        "seed": args.seed,
        "device": args.device,
        "headless": args.headless,
        "report": args.report,
        "watchdog_s": args.watchdog_s,
        "problems": problems,
        "warnings": warnings,
    }
    if args.command == "smoke":
        plan["steps"] = args.steps
        plan["env_kind"] = args.env_kind
    elif args.command == "record":
        plan["output"] = args.output
        plan["diagnostic_export_all"] = bool(getattr(args, "export_all", False))
        plan["attempt_budget"] = attempt_budget(args)
        plan["num_demos"] = args.num_demos
        plan["waypoints"] = asdict(pick_place_config(args))
        plan["grasp_pitch_deg"] = args.grasp_pitch_deg
        plan["grasp_yaw_offset_deg"] = args.grasp_yaw_deg
        plan["grasp_yaw_mode"] = "object_yaw_plus_offset"
        if _resolve(args.output).exists() and not args.overwrite:
            problems.append(f"{args.output} exists; pass --overwrite to replace it")
    elif args.command in ("annotate", "generate"):
        plan["input_file"] = args.input_file
        plan["output_file"] = args.output_file
        plan["engine"] = getattr(args, "engine", "lab")
        if not _resolve(args.input_file).exists():
            warnings.append(f"input file {args.input_file} does not exist yet (record/annotate first)")
        if _resolve(args.output_file).exists() and not args.overwrite:
            problems.append(f"{args.output_file} exists; pass --overwrite to replace it")
        if plan["engine"] == "lab" or args.command == "generate":
            script = "annotate_demos.py" if args.command == "annotate" else "generate_dataset.py"
            path = lab_script_path(args.arena_root, script)
            plan["lab_command"] = lab_command(args, args.command)
            plan["lab_command_line"] = shlex.join(plan["lab_command"])
            if not path.is_file():
                warnings.append(f"Lab script not found at {path} (set --arena_root)")
            if args.command == "annotate":
                warnings.append(
                    "Lab annotate_demos.py reads args_cli.headless, which the pinned AppLauncher no longer registers; "
                    "expect AttributeError unless the Lab commit differs (default --engine inprocess avoids it)"
                )
    return plan


def _yaw_from_quaternion(math_utils, quaternion):
    """Extract world yaw through Lab's XYZW-aware Euler conversion API."""
    from common.cerberus_compat.isaac_data import as_tensor

    return math_utils.euler_xyz_from_quat(as_tensor(quaternion))[2]


def _compose_grasp_orientation(math_utils, q_yaw, q_pitch, eef_quat):
    """Apply world-Z yaw after world-Y pitch and before the observed end-effector orientation."""
    return math_utils.quat_mul(math_utils.quat_mul(q_yaw, q_pitch), eef_quat)


# ---------------------------------------------------------------------------------------------------------
# Pass/fail evaluation (pure python)
# ---------------------------------------------------------------------------------------------------------
def evaluate_smoke(m: dict) -> list[str]:
    """Failure reasons of a smoke run from its measured metrics (empty list = pass)."""
    reasons = []
    if m.get("action_dim") != emb.ACTION_DIM:
        reasons.append(f"action dim {m.get('action_dim')} != {emb.ACTION_DIM}")
    if list(m.get("action_terms", [])) != [emb.ARM_ACTION_NAME, emb.GRIPPER_ACTION_NAME]:
        reasons.append(f"action terms {m.get('action_terms')} != arm_action, gripper_action (no leg term)")
    missing = [k for k in emb.OBSERVATION_TERMS if k not in m.get("policy_obs_keys", [])]
    if missing:
        reasons.append(f"policy observation lacks {missing}")
    missing = [k for k in emb.SUBTASK_TERM_NAMES if k not in m.get("subtask_obs_keys", [])]
    if missing:
        reasons.append(f"subtask_terms observation lacks {missing}")
    for key in ("robot", emb.EE_FRAME_NAME, m.get("pick_name"), emb.PLATE_NAME):
        if key not in m.get("scene_keys", []):
            reasons.append(f"scene has no entity {key!r}")
    if m.get("is_fixed_base") is not True:
        reasons.append(f"robot is_fixed_base is {m.get('is_fixed_base')}, expected True")
    if not m.get("finite", False):
        reasons.append("non-finite values in observations/state")
    if m.get("base_z_drift", math.inf) > SMOKE_BASE_Z_TOL_M:
        reasons.append(f"base z drifted {m.get('base_z_drift')} m on a fixed base")
    if m.get("arm_drift_rad", math.inf) > SMOKE_ARM_DRIFT_TOL_RAD:
        reasons.append(f"arm joints drifted {m.get('arm_drift_rad')} rad under a zero command")
    lo, hi = SMOKE_OBJECT_Z_BAND_M
    for name in ("pick", "plate"):
        dz = m.get(f"{name}_dz_to_support")
        if dz is None or not lo <= dz <= hi:
            reasons.append(f"{name} z relative to the support top is {dz}, expected within [{lo}, {hi}] m")
    if m.get("env_kind") == "mimic":
        if m.get("mimic_eef_pose_shape") != [m.get("num_envs"), 4, 4]:
            reasons.append(f"get_robot_eef_pose shape {m.get('mimic_eef_pose_shape')}")
        if emb.PLATE_NAME not in m.get("mimic_object_pose_keys", []) or m.get("pick_name") not in m.get(
            "mimic_object_pose_keys", []
        ):
            reasons.append(f"get_object_poses keys {m.get('mimic_object_pose_keys')} lack the pick object / plate")
        if not m.get("mimic_signal_keys"):
            reasons.append("get_subtask_term_signals returned nothing")
    return reasons


def evaluate_record(requested: int, recorded: int, hdf5: dict | None, error: str | None) -> list[str]:
    reasons = []
    if error:
        reasons.append(f"exception: {error}")
    if recorded < requested:
        reasons.append(f"recorded {recorded} of {requested} requested successful demos")
    if recorded > 0:
        if not hdf5 or hdf5.get("error"):
            reasons.append(f"could not read the output file back: {(hdf5 or {}).get('error', 'missing summary')}")
        elif hdf5.get("num_demos") != recorded:
            reasons.append(f"output file has {hdf5.get('num_demos')} demos but {recorded} were exported")
        elif not all(hdf5.get("success", [])):
            reasons.append("output file contains demos not flagged successful")
    return reasons


def evaluate_annotate(processed: int, exported: int, hdf5: dict | None) -> list[str]:
    reasons = []
    if processed == 0:
        reasons.append("the input file has no episodes")
    elif exported < processed:
        reasons.append(f"annotated {exported} of {processed} episodes (the rest failed replay or lack a subtask signal)")
    if exported > 0 and (not hdf5 or hdf5.get("error") or hdf5.get("num_demos") != exported):
        reasons.append(f"output file read-back disagrees with the {exported} exported episodes: {hdf5}")
    return reasons


def evaluate_generate(
    returncode: int | None, timed_out: bool, hdf5: dict | None, min_generated: int, accept_timeout: bool
) -> list[str]:
    reasons = []
    if timed_out and not accept_timeout:
        reasons.append("Lab process exceeded --timeout_s and was killed")
    elif not timed_out and returncode != 0:
        reasons.append(f"Lab process exited with code {returncode}")
    if not hdf5 or hdf5.get("error"):
        reasons.append(f"no readable output file: {(hdf5 or {}).get('error', 'missing')}")
    else:
        if hdf5.get("num_demos", 0) < min_generated:
            reasons.append(f"output has {hdf5.get('num_demos')} demos, wanted >= {min_generated}")
        if not all(hdf5.get("success", [])):
            reasons.append("output contains demos not flagged successful")
    return reasons


# ---------------------------------------------------------------------------------------------------------
# Process plumbing
# ---------------------------------------------------------------------------------------------------------
def _versions() -> dict:
    from importlib import metadata

    out = {"python": sys.version.split()[0]}
    for pkg in ("isaaclab", "isaaclab_mimic", "isaaclab_tasks", "isaacsim", "isaaclab_arena", "lightwheel-sdk", "torch", "h5py"):
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            out[pkg] = None
    meta = _REPO_ROOT / "third_party" / "IsaacLab-Arena" / ".cerberus_fetch.json"
    if meta.is_file():
        try:
            out["arena_fetch"] = json.loads(meta.read_text())
        except json.JSONDecodeError:
            pass
    return out


def _write_report(path: Path, report: dict) -> bool:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2, default=str))
        return True
    except Exception:  # noqa: BLE001 - best effort, caller decides
        traceback.print_exc()
        return False


def _report_path(args: argparse.Namespace) -> Path:
    return _resolve(args.report)


def _finish(exit_code: int) -> None:
    """Hard-exit; never calls simulation_app.close() (it exits 0 on failure and hangs >10 min, docs/archive.md)."""
    try:
        sys.stdout.flush()
        sys.stderr.flush()
    except Exception:  # noqa: BLE001 - nothing sensible to do if flushing fails while exiting
        pass
    os._exit(exit_code)


def _new_report(args: argparse.Namespace, plan: dict) -> dict:
    return {
        "gate": f"W2b arena kitchen go2_arx5: {args.command}",
        "command": args.command,
        "passed": False,
        "failure_reasons": ["incomplete (still running or killed)"],
        "plan": plan,
        "versions": {},
        "progress": {"stage": "start"},
        "metrics": {},
    }


def main(argv: list[str] | None = None) -> int:
    print(f"[INFO] quaternion convention: {QUAT_CONVENTION} (Isaac Lab 3.0 storage; all quaternion fields are "
          f"labelled xyzw)", file=sys.stderr, flush=True)
    parser = build_parser()
    args = parser.parse_args(argv)  # exits 2 on bad args
    problems = validate_args(args)
    if problems:
        print("[ERROR] " + "; ".join(problems), file=sys.stderr)
        return 2
    try:
        plan = resolve_plan(args)
    except ValueError as e:
        print(f"[ERROR] {e}", file=sys.stderr)
        return 2
    if args.dry_run:
        print(json.dumps(plan, indent=2, default=str))
        for problem in plan["problems"]:
            print(f"[PROBLEM] {problem}", file=sys.stderr)
        for warning in plan["warnings"]:
            print(f"[WARNING] {warning}", file=sys.stderr)
        return 1 if plan["problems"] else 0
    if plan["problems"]:
        print("[ERROR] " + "; ".join(plan["problems"]), file=sys.stderr)
        return 2
    for warning in plan["warnings"]:
        print(f"[WARNING] {warning}", file=sys.stderr, flush=True)

    report = _new_report(args, plan)
    report_path = _report_path(args)
    simulation_app = None
    exit_code = 1
    try:
        report["versions"] = _versions()
        _write_report(report_path, report)  # skeleton first: a crash while Kit starts still leaves a report
        if args.watchdog_s > 0:
            faulthandler.enable()
            faulthandler.dump_traceback_later(args.watchdog_s, repeat=True, exit=False)
        if args.command != "generate":
            registry.get_backend(BACKEND).prepare_scene_env(plan["scene_id"])  # before Kit starts (no-op for kitchens)
            simulation_app = _launch_app(args)
            _purge_leaked_isaaclab_assets()
        try:
            RUNNERS[args.command](args, plan, report, report_path)
        except BaseException as e:  # noqa: BLE001 - includes SystemExit/KeyboardInterrupt
            traceback.print_exc()
            report["passed"] = False
            report["failure_reasons"] = [
                *report.get("failure_reasons", []),
                f"exception at stage {report['progress'].get('stage')!r}: {e!r}",
            ]
            report["error"] = traceback.format_exc()
        if not report["passed"] and report["failure_reasons"] == ["incomplete (still running or killed)"]:
            report["failure_reasons"] = ["runner returned without a verdict"]
        wrote = _write_report(report_path, report)  # report FIRST, before any teardown
        if not wrote:
            report["passed"] = False
        print(f"[INFO] report: {report_path}", flush=True)
        print(f"[INFO] {'PASS' if report['passed'] else 'FAIL'}: {report['failure_reasons']}", flush=True)
        exit_code = 0 if report["passed"] else 1
    except BaseException as e:  # noqa: BLE001
        traceback.print_exc()
        report["passed"] = False
        report["failure_reasons"] = [f"exception outside the runner: {e!r}"]
        report["error"] = traceback.format_exc()
        _write_report(report_path, report)
        exit_code = 1
    finally:
        faulthandler.cancel_dump_traceback_later()
        del simulation_app  # never closed
        _finish(exit_code)
    return exit_code  # only reached if _finish returns (tests)


def _launch_app(args: argparse.Namespace):
    """Start Kit through AppLauncher with launcher defaults from a throwaway parser (works on Lab 2.3 and 3.0 lines)."""
    from isaaclab.app import AppLauncher

    launcher_parser = argparse.ArgumentParser()
    AppLauncher.add_app_launcher_args(launcher_parser)
    app_args = launcher_parser.parse_args([])
    app_args.headless = bool(args.headless)
    if hasattr(app_args, "device"):
        app_args.device = args.device
    # Rendering is off unless asked for; CameraRig.capture() returns empty frames without it.
    # --enable_cameras is the same switch that composes the sensors, so renderer and observations
    # can no longer disagree; --capture-dir still turns the renderer on for stills/video alone.
    app_args.enable_cameras = (
        camera_sensors_enabled(args)
        or bool(getattr(args, "capture_dir", ""))
        or bool(getattr(args, "debug_closeup_camera", False))
        or bool(getattr(app_args, "enable_cameras", False))
    )
    return AppLauncher(app_args).app


def _purge_leaked_isaaclab_assets() -> None:
    """Same workaround as Arena's isaaclab_interop._purge_leaked_isaaclab_assets_presets (Lab issue #6514).

    Kit auto-loads the isaaclab_assets extension while the app starts and leaves preset modules bound to a duplicate
    ``ArticulationCfg`` class in ``sys.modules``; the Go2 preset we build the robot from would then be rejected by
    ``InteractiveScene`` ("Unknown asset config type for robot"). Not a patch of Lab: it only drops our own cached imports.
    """
    for name in [n for n in sys.modules if n == "isaaclab_assets" or n.startswith("isaaclab_assets.")]:
        del sys.modules[name]


# ---------------------------------------------------------------------------------------------------------
# Isaac-side helpers (lazy imports; only after the app launched)
# ---------------------------------------------------------------------------------------------------------
def _probe_pick_object(env, opts) -> dict:
    """What the kitchen env actually spawned for the pick object, and how its bbox sits on the support."""
    from pxr import Usd, UsdGeom, UsdPhysics

    from common.cerberus_compat.isaac_data import as_tensor

    out: dict = {}
    stage = env.sim.stage
    key = emb.pick_entity_name(opts)
    try:
        obj = env.scene[key]
    except Exception as exc:  # noqa: BLE001
        return {"error": f"no scene entity {key!r}: {type(exc).__name__}: {exc}"}
    prim_path = str(getattr(getattr(obj, "cfg", None), "prim_path", "") or getattr(obj, "prim_path", ""))
    # scene prim paths are regexes ({ENV_REGEX_NS}); resolve the first env for the bbox read
    prim_path = prim_path.replace("{ENV_REGEX_NS}", "/World/envs/env_0").replace("env_[^/]+", "env_0")
    out["prim_path"] = prim_path
    out["pose_w"] = [round(float(v), 5) for v in as_tensor(obj.data.root_pos_w)[0].tolist()]
    try:
        out["mass_kg"] = float(obj.root_physx_view.get_masses()[0].item())
    except Exception as exc:  # noqa: BLE001 - not citable in the source tree: record it, keep going
        out["mass_kg"] = f"unavailable: {type(exc).__name__}"
    try:
        out["root_velocity_w"] = [round(float(v), 5) for v in as_tensor(obj.data.root_vel_w)[0].tolist()]
        out["root_angular_velocity_w"] = [round(float(v), 5) for v in as_tensor(obj.data.root_ang_vel_w)[0].tolist()]
    except Exception:  # noqa: BLE001
        pass
    try:
        out["is_kinematic"] = bool(obj.root_physx_view.is_kinematic()[0].item())
    except Exception:  # noqa: BLE001
        pass
    try:
        out["rigid_body_enabled"] = bool(obj.root_physx_view.get_rigid_body_enabled()[0].item())
    except Exception:  # noqa: BLE001
        pass
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    prim = None
    for pr in stage.Traverse():
        sp = str(pr.GetPath())
        if prim_path and (sp == prim_path or sp.startswith(prim_path.rstrip("/") + "/")) and pr.HasAPI("UsdPhysics.RigidBodyAPI"):
            prim = pr
            break
    if prim is not None:
        m = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        out["world_axis_scales"] = [round(float(m.ExtractRotationMatrix().GetRow(i).GetLength()), 6) for i in range(3)]
        for name, purpose in (("bbox_default", UsdGeom.Tokens.default_), ("bbox_render", UsdGeom.Tokens.render)):
            try:
                r = cache.ComputeWorldBound(prim).ComputeAlignedRange()
                out[name] = {"min": [round(float(v), 5) for v in r.GetMin()],
                             "max": [round(float(v), 5) for v in r.GetMax()]}
            except Exception as exc:  # noqa: BLE001
                out[name] = f"{type(exc).__name__}: {exc}"
        approx, mats = [], []
        for pr in Usd.PrimRange(prim):
            if pr.HasAPI(UsdPhysics.MeshCollisionAPI):
                approx.append({"path": str(pr.GetPath()),
                               "approximation": UsdPhysics.MeshCollisionAPI(pr).GetApproximationAttr().Get()})
            for rel in ("physics:contactOffset", "physics:restOffset"):
                a = pr.GetAttribute(rel)
                if a:
                    approx.append({"path": str(pr.GetPath()), rel: a.Get()})
            if pr.HasAPI(UsdPhysics.MaterialAPI):
                api = UsdPhysics.MaterialAPI(pr)
                mats.append({"path": str(pr.GetPath()),
                             "static_friction": float(api.GetStaticFrictionAttr().Get()),
                             "dynamic_friction": float(api.GetDynamicFrictionAttr().Get())})
        out["collision"] = approx[:12]
        out["materials"] = mats
    support: dict = {}
    for pr in stage.Traverse():
        if "top_geometry_right" in str(pr.GetPath()):
            try:
                r = cache.ComputeWorldBound(pr).ComputeAlignedRange()
                support = {"path": str(pr.GetPath()), "max_z": round(float(r.GetMax()[2]), 5)}
            except Exception as exc:  # noqa: BLE001
                support = {"path": str(pr.GetPath()), "error": f"{type(exc).__name__}: {exc}"}
            break
    out["support"] = support
    if isinstance(out.get("bbox_render"), dict) and "max_z" in support:
        out["cube_bottom_minus_support_top_mm"] = round(
            (out["bbox_render"]["min"][2] - support["max_z"]) * 1000.0, 2
        )
    return out


def _compose_env(args: argparse.Namespace, mimic: bool):
    """Build the Arena environment through Arena's builder and register it with gym.

    Returns ``(gym_name, parsed_env_cfg, env_kwargs)``. ArenaBackend.build_env is not used: it has no ``mimic`` switch
    (and fixes ``solve_relations=False``, which is what we want anyway). Scene, embodiment and registration still go
    through ``registry.get_backend('arena')`` inside the environment factory.
    """
    from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder
    from isaaclab_arena.environments.arena_env_builder_cfg import ArenaEnvBuilderCfg

    factory = emb.get_arena_classes()[emb.ENV_FACTORY_CLASS]()
    arena_env = factory.get_env(args)
    builder = ArenaEnvBuilder(
        arena_env,
        ArenaEnvBuilderCfg(
            num_envs=args.num_envs, seed=args.seed, solve_relations=False, mimic=mimic, device=args.device
        ),
    )
    return builder.build_registered()


def _never_terminate(env):
    """Inert replacement for the success termination (as record_demos.py): success is evaluated by hand."""
    import torch

    return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)


def _env_positions(env, key: str) -> list[float]:
    """Env-local position of scene entity `key` in env 0."""
    from common.cerberus_compat.isaac_data import as_tensor

    pos = as_tensor(env.scene[key].data.root_pos_w) - env.scene.env_origins
    return [float(v) for v in pos[0].tolist()]


def _env_pose(env, key: str) -> dict[str, list[float]]:
    """Env-local object root pose, including the simulator's reported world quaternion."""
    from common.cerberus_compat.isaac_data import as_tensor

    data = env.scene[key].data
    pos = as_tensor(data.root_pos_w) - env.scene.env_origins
    quat = as_tensor(data.root_quat_w)
    return {
        "position_m": [float(v) for v in pos[0].tolist()],
        "root_quaternion_xyzw": quat_xyzw(quat[0].tolist()),
    }


def _env0_value(value):
    """JSON-friendly value for a single-env observation or tensor."""
    if hasattr(value, "detach"):
        value = value.detach().cpu()
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, (tuple, list)) and value:
        value = value[0]
    if hasattr(value, "tolist"):
        value = value.tolist()
    return value


def _failure_diagnostics(obs, target_pos, rot_error, pick_pose, phase: str, joint_state=None) -> dict:
    """Build additive terminal evidence without changing the existing attempt/report schema."""
    policy = obs.get("policy", {})
    eef_pos = _env0_value(policy.get("eef_pos"))
    fingers = _env0_value(policy.get("gripper_pos"))
    target = None if target_pos is None else [float(v) for v in target_pos]
    actual = None if eef_pos is None else [float(v) for v in eef_pos]
    error_vec = None if target is None or actual is None else [t - a for t, a in zip(target, actual)]
    pos_error = None if error_vec is None else math.sqrt(sum(v * v for v in error_vec))
    subtask = obs.get("subtask_terms", {})
    grasp = _env0_value(subtask.get("grasp_1")) if isinstance(subtask, dict) else None
    if isinstance(grasp, list) and len(grasp) == 1:
        grasp = grasp[0]
    if hasattr(grasp, "item"):
        grasp = grasp.item()
    if isinstance(grasp, (bool, int, float, str)) or grasp is None:
        grasp_signal = grasp
    else:
        grasp_signal = str(grasp)
    return {
        "phase": phase,
        "eef_position_m": actual,
        "target_eef_position_m": target,
        "position_error_vector_m": error_vec,
        "position_error_m": pos_error,
        "rotation_error_vector_rad": None if rot_error is None else [float(v) for v in rot_error],
        "finger_positions_m": None if fingers is None else [float(v) for v in fingers],
        "pick_object_root_pose": pick_pose,
        "grasp_1_signal": grasp_signal,
        "arm_joint_state": joint_state,
    }


def _arm_joint_state(env) -> list[dict] | None:
    """Best-effort arm joint positions and soft limits for diagnosing IK saturation."""
    from common.cerberus_compat.isaac_data import as_tensor
    from common.cerberus_description.go2_arx5_spec import ARX5_ARM_JOINTS

    try:
        robot = env.scene["robot"]
        ids, _ = robot.find_joints(list(ARX5_ARM_JOINTS), preserve_order=True)
        positions = as_tensor(robot.data.joint_pos)[0, ids].tolist()
        limits_data = getattr(robot.data, "soft_joint_pos_limits", None)
        limits = as_tensor(limits_data)[0, ids].tolist() if limits_data is not None else None
    except Exception:  # noqa: BLE001 - diagnostics must never turn a task failure into a recorder exception
        return None
    return [
        {
            "name": name,
            "position_rad": float(position),
            "soft_limits_rad": None if limits is None else [float(v) for v in limits[i]],
        }
        for i, (name, position) in enumerate(zip(ARX5_ARM_JOINTS, positions))
    ]


def _tensors(obj, path="obs"):
    import torch

    if isinstance(obj, torch.Tensor):
        yield path, obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield from _tensors(v, f"{path}/{k}")


# ---------------------------------------------------------------------------------------------------------
# smoke
# ---------------------------------------------------------------------------------------------------------
def _run_smoke(args: argparse.Namespace, plan: dict, report: dict, report_path: Path) -> None:
    import gymnasium as gym
    import torch

    from common.cerberus_compat.isaac_data import as_tensor
    from common.cerberus_description.go2_arx5_spec import ARX5_ARM_JOINTS

    progress, metrics = report["progress"], report["metrics"]
    t_start = time.perf_counter()

    def stage(name: str) -> None:
        progress["stage"] = name
        progress[f"t_{name}"] = round(time.perf_counter() - t_start, 2)
        _write_report(report_path, report)
        print(f"[INFO] stage: {name}", flush=True)

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    opts = emb.options_from_namespace(args)
    mimic = args.env_kind == "mimic"
    stage("register_embodiment")
    registry.get_backend(BACKEND).register_embodiment(GO2_ARX5_EMBODIMENT)
    stage("compose_env")
    name, cfg, env_kwargs = _compose_env(args, mimic=mimic)
    stage("make_env")
    env = (gym.make(name, cfg=cfg) if mimic else gym.make(name, cfg=cfg, **env_kwargs)).unwrapped
    metrics.update(env_kind=args.env_kind, num_envs=env.num_envs, env_class=type(env).__name__, pick_name=emb.pick_entity_name(opts))

    stage("reset")
    obs, _ = reset_all(env)
    robot = env.scene["robot"]
    metrics["scene_keys"] = sorted(env.scene.keys())
    metrics["is_fixed_base"] = bool(getattr(robot, "is_fixed_base", None))
    metrics["action_dim"] = int(env.action_manager.total_action_dim)
    metrics["action_terms"] = list(env.action_manager.active_terms)
    metrics["obs_groups"] = sorted(obs.keys())
    metrics["policy_obs_keys"] = sorted(obs["policy"].keys())
    metrics["policy_obs_shapes"] = {k: list(v.shape) for k, v in obs["policy"].items()}
    metrics["subtask_obs_keys"] = sorted(obs.get("subtask_terms", {}).keys())
    metrics["joint_names"] = list(robot.joint_names)
    arm_ids, _ = robot.find_joints(list(ARX5_ARM_JOINTS), preserve_order=True)
    arm0 = as_tensor(robot.data.joint_pos)[:, arm_ids].clone()
    base_z0 = as_tensor(robot.data.root_pos_w)[:, 2].clone()

    stage("step")
    action = torch.zeros(env.num_envs, emb.ACTION_DIM, device=env.device)  # zero pose delta, gripper >= 0 = open
    step_times = []
    finite = True
    with torch.inference_mode():
        for _ in range(args.steps):
            t0 = time.perf_counter()
            obs, _, terminated, truncated, _ = env.step(action)
            step_times.append(time.perf_counter() - t0)
            for _, tensor in _tensors(obs):
                if tensor.is_floating_point() and not bool(torch.isfinite(tensor).all()):
                    finite = False
        arm1 = as_tensor(robot.data.joint_pos)[:, arm_ids]
        metrics["arm_drift_rad"] = float((arm1 - arm0).abs().max())
        metrics["base_z_drift"] = float((as_tensor(robot.data.root_pos_w)[:, 2] - base_z0).abs().max())
    metrics["finite"] = finite
    metrics["step_s_mean"] = round(sum(step_times) / len(step_times), 4)
    metrics["eef_pos"] = [float(v) for v in obs["policy"]["eef_pos"][0].tolist()]
    metrics["gripper_pos"] = [float(v) for v in obs["policy"]["gripper_pos"][0].tolist()]
    geometry = plan["environment"]["geometry"]
    top = float(geometry["support_top_z"])
    pick_pos = _env_positions(env, emb.pick_entity_name(opts))
    plate_pos = _env_positions(env, emb.PLATE_NAME)
    metrics["pick_pos"], metrics["plate_pos"] = pick_pos, plate_pos
    metrics["pick_dz_to_support"] = pick_pos[2] - top
    metrics["plate_dz_to_support"] = plate_pos[2] - top
    if mimic:
        with torch.inference_mode():
            metrics["mimic_eef_pose_shape"] = list(env.get_robot_eef_pose(next(iter(env.cfg.subtask_configs))).shape)
            metrics["mimic_object_pose_keys"] = sorted(env.get_object_poses().keys())
            metrics["mimic_signal_keys"] = sorted(env.get_subtask_term_signals().keys())
            metrics["mimic_eef_names"] = list(env.cfg.subtask_configs.keys())
    reasons = evaluate_smoke(metrics)
    report["passed"] = not reasons
    report["failure_reasons"] = reasons
    stage("done")


# ---------------------------------------------------------------------------------------------------------
# record
# ---------------------------------------------------------------------------------------------------------
def _scene_keys(env) -> set[str]:
    """Scene membership as a set.

    ``InteractiveScene`` implements ``keys()`` and ``__getitem__`` but NOT ``__contains__`` or
    ``__iter__``, so ``"name" in env.scene`` falls back to the sequence protocol, calls
    ``env.scene[0]`` and raises ``KeyError: "Scene entity with key '0' not found"`` (the Q3 box
    logs record exactly that on the old contact-sensor check).
    """
    return set(env.scene.keys())


def _make_capture_rig(env, opts) -> tuple[object | None, str | None]:
    """A fixed close-up camera on the workspace, or (None, reason).

    Uses the repo's proven CameraRig (house_tour / jeplo_nav / scene_pick_place all capture with it on this
    image). A capture failure must never fail an attempt, so every caller treats (None, reason) as "no video".
    """
    try:
        import numpy as np

        import common.cerberus_eval.camera_rig as cr
        from common.cerberus_compat.isaac_data import as_tensor

        robot = env.scene["robot"]
        base = as_tensor(robot.data.root_pos_w)[0].detach().cpu().numpy()
        obj = as_tensor(env.scene[emb.pick_entity_name(opts)].data.root_pos_w)[0].detach().cpu().numpy()
        fwd = obj - base
        fwd[2] = 0.0
        norm = float(np.linalg.norm(fwd))
        if norm < 1e-6:
            return None, "robot and object coincide"
        fwd = fwd / norm
        side = np.array([-fwd[1], fwd[0], 0.0])
        eye = base + 0.55 * fwd + 0.60 * side + np.array([0.0, 0.0, 0.80])
        yaw = float(np.arctan2(obj[1] - eye[1], obj[0] - eye[0]))
        spec = cr.CameraSpec("work", "overview", (1280, 720), hfov_deg=60.0,
                             world_pose=(float(eye[0]), float(eye[1]), float(eye[2]), yaw, 26.0))
        rig = cr.CameraRig(robot_prim_path="/World/envs/env_0/Robot", specs=[spec])
        return rig, None
    except BaseException as exc:  # noqa: BLE001 - video is evidence, never a gate
        return None, f"{type(exc).__name__}: {exc}"


class _AttemptVideo:
    """Streams captured frames of one attempt to an MP4; close() is the only thing that must not be skipped."""

    def __init__(self, path: Path, fps: int):
        self.path = path
        self.fps = fps
        self.frames = 0
        self.error: str | None = None
        self._writer = None

    def add(self, frame) -> None:
        try:
            import imageio.v2 as imageio

            if getattr(frame, "ndim", 0) != 3 or getattr(frame, "size", 0) == 0:
                return
            if self._writer is None:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self._writer = imageio.get_writer(str(self.path), fps=self.fps, macro_block_size=1,
                                                  quality=6, ffmpeg_log_level="error")
            self._writer.append_data(frame)
            self.frames += 1
        except BaseException as exc:  # noqa: BLE001
            self.error = f"{type(exc).__name__}: {exc}"

    def close(self) -> None:
        if self._writer is not None:
            try:
                self._writer.close()
            except BaseException as exc:  # noqa: BLE001
                self.error = self.error or f"close: {type(exc).__name__}: {exc}"


class _CameraProof:
    """Proof frames from the REAL configured sensors (``wrist_cam`` + optional ``global_cam``).

    One instance per attempt. Every call is the caller's try/except: a rendering/writer problem is
    recorded and never fails the attempt (same rule as the capture rig). Frames are copied to CPU
    uint8 numpy immediately; no GPU tensor is kept.
    """

    def __init__(
        self,
        out_dir: Path,
        camera_names: Sequence[str],
        resolution: int,
        control_dt: float,
        ring: int = camera_proof.MAX_MP4_FRAMES,
        max_steps: int = 600,
        closeup_camera: str | None = None,
    ):
        self.out_dir = Path(out_dir)
        self.camera_names = [n for n in camera_names]
        self.closeup_camera = closeup_camera
        self.resolution = int(resolution)
        self.control_dt = float(control_dt)
        self.ring_enabled = int(ring) > 0
        # Even stride over the whole episode budget, not a tail-only deque: an attempt longer than
        # `ring` steps still gets a video that starts at the beginning.
        self.stride, self.fps = camera_proof.capture_schedule(max_steps, ring, control_dt)
        self._frames_max = max(1, int(ring))
        self._frames: list[np.ndarray] = []
        self._frame_steps: list[int | None] = []
        self._sparse: list[np.ndarray] = []
        self._sparse_steps: list[int | None] = []
        self._closeup_frames: list[np.ndarray] = []
        self._closeup_steps: list[int | None] = []
        self._seen_steps = 0
        self.captures: dict[str, dict] = {}
        self.errors: list[str] = []
        self.error: str | None = None
        self.timeline = camera_proof.ProofTimeline()

    # -- reading -------------------------------------------------------------------------------------------
    @staticmethod
    def _to_numpy(value) -> np.ndarray:
        if hasattr(value, "detach"):
            value = value.detach()
        if hasattr(value, "cpu"):
            value = value.cpu()
        if hasattr(value, "numpy"):
            value = value.numpy()
        return np.asarray(value)

    def _grab(self, env) -> dict:
        """CPU numpy frames from the scene sensors: rgb per camera, wrist depth and optional closeup."""
        if (self.camera_names or self.closeup_camera) and hasattr(env, "sim"):
            try:
                env.sim.render()  # the sensor already updated in env.step; this only guarantees fresh pixels
            except BaseException as exc:  # noqa: BLE001 - rendering is evidence, never a gate
                self.error = self.error or f"render: {type(exc).__name__}: {exc}"
        frames: dict = {"rgb": {}, "depth": None, "closeup": None}
        for name in self.camera_names:
            sensor = env.scene[name]
            frames["rgb"][name] = camera_proof.rgb_to_uint8(
                self._to_numpy(sensor.data.output["rgb"])
            )
        if "wrist_cam" in self.camera_names:
            frames["depth"] = camera_proof.first_env_frame(
                self._to_numpy(env.scene["wrist_cam"].data.output["depth"])
            )
        if self.closeup_camera:
            try:
                frames["closeup"] = camera_proof.rgb_to_uint8(
                    self._to_numpy(env.scene[self.closeup_camera].data.output["rgb"])
                )
            except BaseException as exc:  # noqa: BLE001 - closeup is evidence, never a gate
                err = f"closeup grab: {type(exc).__name__}: {exc}"
                if err not in self.errors:
                    self.errors.append(err)
        return frames

    # -- saving --------------------------------------------------------------------------------------------
    def _save_boundary(self, label: str, frames: dict) -> None:
        import imageio.v2 as imageio

        self.out_dir.mkdir(parents=True, exist_ok=True)
        record: dict = {}
        for name, rgb in frames["rgb"].items():
            stem = "wrist" if name == "wrist_cam" else name
            path = self.out_dir / f"{label}_{stem}_rgb.png"
            imageio.imwrite(path, rgb)
            record[f"{stem}_rgb"] = {**camera_proof.frame_stats(rgb), "path": str(path)}
        if frames["depth"] is not None:
            # Raw metric depth, in metres, exactly as the sensor reported it (0 = invalid).
            depth_raw = np.asarray(frames["depth"], dtype=np.float32).squeeze(-1)
            npy = self.out_dir / f"{label}_wrist_depth.npy"
            np.save(npy, np.ascontiguousarray(depth_raw))
            # Separate display preview: percentile-normalised, 0 stays the background.
            depth_u8, stats = camera_proof.depth_to_uint8(depth_raw)
            png = self.out_dir / f"{label}_wrist_depth_norm.png"
            imageio.imwrite(png, depth_u8)
            record["wrist_depth"] = {**stats, "path": str(npy), "preview_path": str(png)}
        record["label"] = label
        self.captures[label] = record

    def note_phase(self, step: int, phase: str | None) -> None:
        if phase is not None:
            self.timeline.note_phase(int(step), phase)

    def add_overlay(self, step: int, lines: Sequence[str]) -> None:
        """Store per-step overlay text (drawn onto frames when finish() writes the mp4s)."""
        self.timeline.add_overlay(int(step), lines)

    def observe(self, env, label: str | None, step: int | None = None, phase: str | None = None) -> None:
        """Grab one frame set; save PNGs for a boundary label and/or append the side-by-side ring frame."""
        frames = self._grab(env)
        if label is not None:
            self._save_boundary(label, frames)
        self._seen_steps += 1
        if phase is not None and step is not None:
            self.timeline.note_phase(int(step), phase)
        frame_step = int(step) if step is not None else None
        capture = False
        if self.ring_enabled:
            captured = len(self._frames) if self.camera_names else len(self._closeup_frames)
            capture = (self._seen_steps - 1) % self.stride == 0 and captured < self._frames_max
        elif label is not None:
            capture = True
        if capture:
            if self.camera_names:
                side = camera_proof.side_by_side(
                    frames["rgb"].get("wrist_cam"), frames["rgb"].get("global_cam")
                )
                if self.ring_enabled:
                    self._frames.append(side)
                    self._frame_steps.append(frame_step)
                else:
                    self._sparse.append(side)
                    self._sparse_steps.append(frame_step)
            if frames.get("closeup") is not None:
                self._closeup_frames.append(frames["closeup"])
                self._closeup_steps.append(frame_step)
            if frame_step is not None:
                self.timeline.note_frame(frame_step)

    # -- mp4 -----------------------------------------------------------------------------------------------
    def _draw_overlay(self, frame: np.ndarray, step: int | None) -> np.ndarray:
        if step is None:
            return frame
        try:
            return self.timeline.draw(frame, int(step))
        except BaseException as exc:  # noqa: BLE001 - overlay is cosmetic
            err = f"overlay: {type(exc).__name__}: {exc}"
            if err not in self.errors:
                self.errors.append(err)
            return frame

    def _write_mp4(self, path: Path, frames, steps, fps: int) -> dict:
        info: dict = {"path": None, "frames": 0, "fps": None, "error": None}
        if not frames:
            return info
        try:
            import imageio.v2 as imageio

            self.out_dir.mkdir(parents=True, exist_ok=True)
            writer = imageio.get_writer(
                str(path), fps=fps, macro_block_size=1, quality=6, ffmpeg_log_level="error"
            )
            try:
                for frame, step in zip(frames, steps):
                    writer.append_data(self._draw_overlay(frame, step))
            finally:
                writer.close()
            info.update({"path": str(path), "frames": len(frames), "fps": fps})
        except BaseException as exc:  # noqa: BLE001 - mp4 is evidence, never a gate
            info["error"] = f"{type(exc).__name__}: {exc}"
        return info

    def finish(self) -> dict:
        sequence = list(self._frames) if self.ring_enabled else list(self._sparse)
        steps = list(self._frame_steps) if self.ring_enabled else list(self._sparse_steps)
        video: dict = {"path": None, "frames": 0, "fps": None, "error": None}
        fps = self.fps if self.ring_enabled else min(
            camera_proof.MAX_MP4_FPS, max(1, round(1.0 / max(self.control_dt, 1e-6)))
        )
        if sequence:
            video = self._write_mp4(self.out_dir / "side_by_side.mp4", sequence, steps, fps)
        closeup_video: dict = {"path": None, "frames": 0, "fps": None, "error": None}
        if self._closeup_frames:
            closeup_video = self._write_mp4(
                self.out_dir / "closeup.mp4", self._closeup_frames, self._closeup_steps, fps
            )
        return {
            "captures": self.captures,
            "labels": list(self.captures),
            "video": video,
            "closeup_video": closeup_video,
            "timeline": self.timeline.summary(),
            "ring_frames": len(self._frames) if self.ring_enabled else len(self._sparse),
            "ring_stride": self.stride if self.ring_enabled else None,
            "errors": list(self.errors),
            "error": self.error,
        }


QUAT_CONVENTION = "xyzw"
"""Isaac Lab 3.0 stores quaternions as (x, y, z, w). Every quaternion this script WRITES must use this order and be
labelled xyzw; Lab maths (`isaaclab.utils.math`) consumes the same order on this line. The boundary is here: values
come from Lab tensors, so they are already xyzw — the helper validates shape and makes the order explicit."""


def quat_xyzw(value) -> list[float]:
    """Return a Lab quaternion as a plain (x, y, z, w) list, validating that it has four finite components."""
    try:
        values = [float(v) for v in value]
    except TypeError as exc:
        raise ValueError(f"quaternion is not iterable: {value!r}") from exc
    if len(values) != 4:
        raise ValueError(f"quaternion must have 4 components, got {len(values)}: {values!r}")
    if not all(math.isfinite(v) for v in values):
        raise ValueError(f"quaternion has a non-finite component: {values!r}")
    return values


def _trace_row(
    *,
    step: int,
    phase: str,
    finger_m,
    eef_z: float,
    pick_z: float,
    pick_xy,
    success: bool,
    pad_w,
    pad_q,
    eef_quat,
    extra: dict | None = None,
) -> dict:
    """Build one trace row. Extracted so a fake-env test can execute the writer path without a simulator."""
    row = {
        "step": step,
        "phase": phase,
        "finger_m": [round(float(v), 5) for v in finger_m],
        "eef_z": round(float(eef_z), 4),
        "pick_z": round(float(pick_z), 4),
        "pick_xy": [round(float(v), 4) for v in pick_xy],
        "success": bool(success),
        "pad_w": [[round(float(v), 4) for v in pad] for pad in pad_w],
        "pad_q_xyzw": [[round(v, 5) for v in quat_xyzw(q)] for q in pad_q],
        "eef_quat_xyzw": [round(v, 5) for v in quat_xyzw(eef_quat)],
    }
    row.update(extra or {})
    return row



def _camera_recorder_cfg_cls():
    """Arena camera recorder term from the pinned image Arena (single import path).

    The Docker image ``kevinkyawthiha/cerberus-remote-v6:v6-ga`` pins IsaacLab-Arena
    ``276d9731356e77e974173f6c47cf53d719a764a9``; that tree has the term at
    ``isaaclab_arena.terms.recorders``. See ``docs/arena_spike/q5/ARENA_PIN.md``.
    """
    from isaaclab_arena.terms.recorders import PreStepFlatCameraObservationsRecorderCfg

    return PreStepFlatCameraObservationsRecorderCfg

def _run_record(args: argparse.Namespace, plan: dict, report: dict, report_path: Path) -> None:
    import gymnasium as gym
    import torch
    from isaaclab.envs.mdp.recorders.recorders_cfg import ActionStateRecorderManagerCfg
    from isaaclab.managers import DatasetExportMode
    from isaaclab.utils import math as math_utils
    from isaaclab.utils.configclass import configclass

    report.setdefault("variant", TRACE_META.get("variant", ""))
    progress = report["progress"]
    attempts: list[dict] = []
    progress["attempts"] = attempts
    progress["recorded"] = 0
    output = _resolve(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if getattr(args, "export_all", False):
        report["metrics"]["diagnostic_export_all"] = True
    opts = emb.options_from_namespace(args)
    random.seed(args.seed)  # the pose reset events sample with python's `random`
    torch.manual_seed(args.seed)

    progress["stage"] = "compose_env"
    registry.get_backend(BACKEND).register_embodiment(GO2_ARX5_EMBODIMENT)
    # Recording on the mimic env: Arena excludes metrics/recorders from it, so replacing `recorders` is safe, and it is
    # the env class annotate/generate replay on.  UNVERIFIED: dynamics are the same as the plain RL env.
    name, env_cfg, _ = _compose_env(args, mimic=True)
    if getattr(args, "debug_closeup_camera", False):
        try:
            _added = _add_debug_closeup_camera(env_cfg, int(args.debug_closeup_resolution))
            report["metrics"]["debug_closeup_camera"] = {
                "enabled": True, "scene_key": _added, "added_before_make": True,
                "resolution": int(args.debug_closeup_resolution),
            }
        except BaseException as exc:  # noqa: BLE001 - debug camera must never break the run
            report["metrics"]["debug_closeup_camera"] = {
                "enabled": True, "error": f"{type(exc).__name__}: {exc}",
            }
    success_term = getattr(env_cfg.terminations, "success", None)
    if success_term is None:
        raise RuntimeError(f"env {name} has no terminations.success; cannot label demos as successful")
    env_cfg.terminations.success = success_term.replace(func=_never_terminate, params={})
    if getattr(env_cfg.terminations, "time_out", None) is not None:
        env_cfg.terminations.time_out = None
    env_cfg.observations.policy.concatenate_terms = False
    # With cameras on, the env's `camera_obs` group exists (Arena appends it) but the plain
    # ActionStateRecorderManagerCfg ignores it; add Arena's camera term so demos carry images.
    # With cameras off this stays the exact same class as before (byte-identical HDF5 layout).
    recorder_cls = ActionStateRecorderManagerCfg
    if camera_sensors_enabled(args):
        PreStepFlatCameraObservationsRecorderCfg = _camera_recorder_cfg_cls()

        @configclass
        class CameraActionStateRecorderManagerCfg(ActionStateRecorderManagerCfg):
            record_pre_step_flat_camera_observations = (
                PreStepFlatCameraObservationsRecorderCfg()
            )

        recorder_cls = CameraActionStateRecorderManagerCfg
    env_cfg.recorders = recorder_cls()
    env_cfg.recorders.dataset_export_dir_path = str(output.parent)
    env_cfg.recorders.dataset_filename = output.stem
    env_cfg.recorders.dataset_export_mode = (
        DatasetExportMode.EXPORT_ALL if getattr(args, "export_all", False) else DatasetExportMode.EXPORT_SUCCEEDED_ONLY
    )
    env_cfg.env_name = name

    progress["stage"] = "make_env"
    # Actuator execution path (job-q3): Newton-native actuators are the GA default; CERBERUS_NEWTON_ACTUATORS=off
    # restores the W2a path. Set on the parsed cfg, which is what SimulationContext reads.
    if os.environ.get("CERBERUS_NEWTON_ACTUATORS", "").lower() in ("off", "0", "false"):
        try:
            env_cfg.sim.use_newton_actuators = False
            report["metrics"]["use_newton_actuators"] = False
        except Exception as exc:  # noqa: BLE001
            report["metrics"]["use_newton_actuators"] = f"failed: {type(exc).__name__}: {exc}"
    env = gym.make(name, cfg=env_cfg).unwrapped
    scene_keys = _scene_keys(env)
    _pick_name = emb.pick_entity_name(opts)
    contact_sensor_key = find_contact_sensor_key(scene_keys, _pick_name)
    report["metrics"]["contact_sensor_key"] = contact_sensor_key or "absent"
    try:  # real Arena contact sensor key (contact_sensor_<pick_object>), never a hard-coded contact_pads
        if contact_sensor_key is not None:
            _sensor = env.scene[contact_sensor_key]
            _bodies = list(getattr(_sensor, "body_names", []) or [])
            _pads_present = [n for n in ("link7", "link8") if n in _bodies]
            report["metrics"]["contact_sensor_bodies"] = _bodies
            report["metrics"]["contact_sensor_has_pads"] = _pads_present
            _filter = getattr(getattr(_sensor, "cfg", None), "filter_prim_paths_expr", None)
            report["metrics"]["contact_sensor_filter"] = list(_filter) if _filter else None
            print(f"[INFO] contact sensor {contact_sensor_key} bodies: {_bodies} pads={_pads_present}",
                  flush=True)
        else:
            report["metrics"]["contact_sensor_bodies"] = "absent"
            print("[INFO] contact sensor: absent from the scene", flush=True)
    except Exception as exc:  # noqa: BLE001
        report["metrics"]["contact_sensor_bodies"] = f"error: {type(exc).__name__}: {exc}"
    try:  # once-per-run cube/pad physics read-back from PhysX/USD
        report["metrics"]["physics_readback"] = _physics_readback_report(env, opts)
        print(f"[INFO] physics read-back: "
              f"{json.dumps(report['metrics']['physics_readback'], default=str)[:900]}", flush=True)
    except BaseException as exc:  # noqa: BLE001
        report["metrics"]["physics_readback"] = {"error": f"{type(exc).__name__}: {exc}",
                                                 "object_height_m": float(opts.object_height_m)}
    debug_closeup_enabled = bool(getattr(args, "debug_closeup_camera", False))
    closeup_present = debug_closeup_enabled and DEBUG_CLOSEUP_CAMERA_NAME in scene_keys
    if debug_closeup_enabled:
        mark_debug_closeup_presence(report["metrics"], closeup_present)
    if args.probe_object:
        report["object_probe"] = _probe_pick_object(env, opts)
        print(f"[INFO] object probe: {json.dumps(report['object_probe'])[:900]}", flush=True)
        report["status"] = "done"
        return
    captures: dict[int, dict] = {}
    rig, rig_error = (None, None)
    if args.capture_dir:
        rig, rig_error = _make_capture_rig(env, opts)
        report["metrics"]["capture_rig_error"] = rig_error
        # The note is printed verbatim: "not used (stills-only ...)" must not read as a failure (Q4 review N6).
        print(f"[INFO] capture rig: {'ok' if rig is not None else str(rig_error or 'not available')}", flush=True)
    videos: dict[int, _AttemptVideo] = {}
    # The LIFT ramp and the settle delay are step based: use the env's own control period, not a default.
    _control_dt = float(env.cfg.sim.dt) * int(env.cfg.decimation)
    # Camera proof reads the sensors the embodiment composed, so it needs both switches. --no-stills is the
    # fallback the box session uses when proof output is the suspected OOM cost: cameras stay on, nothing saved.
    camera_names = [n for n in ("wrist_cam", "global_cam") if n in scene_keys]
    proof_enabled = bool(args.camera_proof_dir) and camera_sensors_enabled(args) and not args.no_stills
    if proof_enabled and not camera_names:
        proof_enabled = False
        report["metrics"]["camera_proof_error"] = "no configured camera sensor in the scene"
    closeup_proof_enabled = (
        bool(args.camera_proof_dir) and closeup_present and not args.no_stills
    )
    if args.camera_proof_dir and camera_sensors_enabled(args) and args.no_stills:
        print("[INFO] camera proof: skipped (--no-stills)", flush=True)
    if proof_enabled:
        print(f"[INFO] camera proof: {camera_names} -> {args.camera_proof_dir}", flush=True)
    if closeup_proof_enabled:
        print(f"[INFO] debug closeup camera: {DEBUG_CLOSEUP_CAMERA_NAME} -> "
              f"{Path(args.camera_proof_dir) / 'attempt_XX' / 'closeup.mp4'}", flush=True)
    proof_summaries: dict[int, dict] = {}
    machine = ScriptedPickPlace(pick_place_config(args, control_dt=_control_dt))
    pitch = torch.tensor([math.radians(args.grasp_pitch_deg)], dtype=torch.float32, device=env.device)
    pitch_axis = torch.tensor([[0.0, 1.0, 0.0]], device=env.device)
    yaw_axis = torch.tensor([[0.0, 0.0, 1.0]], device=env.device)
    q_pitch = math_utils.quat_from_angle_axis(pitch, pitch_axis)  # rotation about world Y
    # UNVERIFIED: local X5A finger axis and fetched SweetPotato003 bbox motivated a 90° offset; bbox and random-yaw projection remain empirical until the pod run.
    hold = torch.zeros(1, emb.ACTION_DIM, device=env.device)
    hold[:, -1] = 1.0  # gripper open

    def reset_env():
        env.sim.reset()  # as record_demos.py handle_reset with --reset_sim_buffer_each_episode
        env.recorder_manager.reset()
        obs, _ = reset_all(env)
        return obs

    def run_attempt(index: int) -> dict:
        obs = reset_env()
        for _ in range(args.pre_settle_steps):  # let the object settle on the riser before planning
            obs, *_ = env.step(hold)
        if args.cube_z_override is not None:
            import torch as _torch

            from common.cerberus_compat.isaac_data import as_tensor as _t

            _obj = env.scene[emb.pick_entity_name(opts)]
            _pos = _t(_obj.data.root_pos_w)[0]
            _obj.write_root_pose_to_sim(
                _torch.tensor([[_pos[0], _pos[1], args.cube_z_override, 0.0, 0.0, 0.0, 1.0]], device=env.device)  # Lab 3.0 XYZW identity
            )
            _obj.write_root_velocity_to_sim(_torch.zeros((1, 6), device=env.device))
            for _ in range(15):  # let it settle at the new height before planning
                obs, *_ = env.step(hold)
        pick = _env_positions(env, emb.pick_entity_name(opts))
        pick_yaw = _yaw_from_quaternion(math_utils, env.scene[emb.pick_entity_name(opts)].data.root_quat_w)
        grasp_yaw = pick_yaw + math.radians(args.grasp_yaw_deg)
        q_yaw = math_utils.quat_from_angle_axis(grasp_yaw, yaw_axis)  # world-Z yaw = object yaw + offset
        plate = _env_positions(env, emb.PLATE_NAME)
        pick_pos = [pick[0], pick[1], pick[2] + args.pick_center_dz]
        place_pos = list(emb.place_reference_pos(plate, opts.plate_thickness_m, opts.object_height_m))
        # base->object xy unit vector: --grasp_forward_offset_m shifts BOTH targets (existing),
        # --place_forward_offset_m shifts ONLY the place target toward the base.
        base_xy = (emb.DEFAULT_ROBOT_XY[0], emb.DEFAULT_ROBOT_XY[1])
        pick_pos, place_pos = offset_targets_forward(
            pick_pos, place_pos, base_xy,
            grasp_forward_offset_m=getattr(args, "grasp_forward_offset_m", 0.0),
            place_forward_offset_m=getattr(args, "place_forward_offset_m", 0.0),
        )
        pick_pos = tuple(pick_pos)
        machine.reset(pick_pos=pick_pos, place_pos=tuple(place_pos))
        q_des = _compose_grasp_orientation(math_utils, q_yaw, q_pitch, obs["policy"]["eef_quat"])
        pick_yaw_deg = math.degrees(float(pick_yaw[0].item()))
        record = {
            "index": index,
            "pick": pick,
            "plate": plate,
            "object_yaw_deg": pick_yaw_deg,
            "grasp_yaw_offset_deg": args.grasp_yaw_deg,
            "grasp_yaw_deg": pick_yaw_deg + args.grasp_yaw_deg,
            "grasp_forward_offset_m": float(getattr(args, "grasp_forward_offset_m", 0.0)),
            "place_forward_offset_m": float(getattr(args, "place_forward_offset_m", 0.0)),
            "place_target_m": [float(v) for v in place_pos],
            "strict_place_flow": bool(getattr(args, "strict_place_flow", False)),
            "strict_place_rest_s": float(getattr(args, "strict_place_rest_s", 1.0)),
            "status": "max_episode_steps",
        }
        strict_place_flow = bool(getattr(args, "strict_place_flow", False))
        strict_place_rest_s = float(getattr(args, "strict_place_rest_s", 1.0))
        strict_place_hold_steps = 0
        success_steps = settle = step = 0
        terminal_target = terminal_phase = terminal_rot_error = None
        trace_rows: list[dict] = []
        # Camera proof for THIS attempt: labels are deduplicated, so one PNG per boundary.
        proof = None
        if proof_enabled or closeup_proof_enabled:
            try:
                proof = _CameraProof(
                    Path(args.camera_proof_dir) / f"attempt_{index:02d}",
                    camera_names if proof_enabled else [],
                    args.camera_resolution,
                    _control_dt,
                    ring=args.camera_proof_ring,
                    max_steps=args.max_episode_steps,
                    closeup_camera=DEBUG_CLOSEUP_CAMERA_NAME if closeup_proof_enabled else None,
                )
            except BaseException as exc:  # noqa: BLE001 - proof is evidence, never a gate
                record["camera_proof_error"] = f"{type(exc).__name__}: {exc}"
        grasp_z = float(pick_pos[2]) + float(args.grasp_z_offset)
        previous_phase: str | None = None
        for step in range(1, args.max_episode_steps + 1):
            pol = obs["policy"]
            eef = tuple(pol["eef_pos"][0].tolist())
            rot_err = math_utils.axis_angle_from_quat(math_utils.quat_mul(q_des, math_utils.quat_inv(pol["eef_quat"])))
            active_target = machine.target
            if active_target is not None:
                terminal_target = active_target
                terminal_phase = machine.phase.value
            terminal_rot_error = tuple(rot_err[0].tolist())
            cube_for_arrival = None
            if strict_place_flow:
                try:
                    cube_for_arrival = tuple(_env_positions(env, emb.pick_entity_name(opts)))
                except BaseException:  # noqa: BLE001 - strict arrival falls back to the old test if unreadable
                    cube_for_arrival = None
            act = machine.step(eef, terminal_rot_error, cube_pos=cube_for_arrival)
            if machine.failed:
                record["status"], record["failure_reason"] = "script_failed", machine.failure_reason
                break
            action = torch.tensor([act.as_list()], dtype=torch.float32, device=env.device)
            obs, _, terminated, truncated, _ = env.step(action)
            if proof is not None:
                try:
                    _eef_z = float(obs["policy"]["eef_pos"][0][2])
                    label = camera_proof.boundary_label(
                        step,
                        previous_phase,
                        act.phase.value,
                        eef_z=_eef_z,
                        grasp_z=grasp_z,
                        hover_height=args.hover_height,
                    )
                    if label is not None and label in proof.captures:
                        label = None
                    proof.note_phase(step, act.phase.value)
                    if label is not None or proof.ring_enabled:
                        proof.observe(env, label, step=step, phase=act.phase.value)
                except BaseException as exc:  # noqa: BLE001 - a camera problem never fails the attempt
                    proof.error = proof.error or f"{type(exc).__name__}: {exc}"
                    proof.errors.append(proof.error)
                    record["camera_proof_error"] = record.get("camera_proof_error") or proof.error
                previous_phase = act.phase.value
            if rig is not None and index < args.capture_attempts and step % max(1, args.capture_every) == 0:
                video = videos.get(index)
                if video is None:
                    video = videos[index] = _AttemptVideo(
                        Path(args.capture_dir) / f"attempt_{index:02d}.mp4", args.capture_fps
                    )
                try:
                    env.sim.render()
                    video.add(rig.capture("work"))
                except BaseException as exc:  # noqa: BLE001 - never turn a rendering problem into a failed attempt
                    video.error = video.error or f"capture: {type(exc).__name__}: {exc}"
            if bool(terminated[0]) or bool(truncated[0]):  # e.g. the object fell off the riser
                record["status"] = "env_terminated"
                break
            succeeded = bool(success_term.func(env, **success_term.params)[0])
            if args.trace and index < args.trace_attempts:
                # evidence for "why no grasp": finger travel, the object's height, and the TCP height per step
                from common.cerberus_compat.isaac_data import as_tensor as _t

                _robot = env.scene[emb.ROBOT_SCENE_KEY]
                _gids, _ = _robot.find_joints(list(emb.GRIPPER_JOINT_NAMES), preserve_order=True)
                _f = _t(_robot.data.joint_pos)[0, _gids].tolist()
                # pad-face measurement (job-q3 (B)): the finger BODIES, not the TCP prim, so the vector is the
                # correction itself: pad midpoint minus cube centre, in the eef frame
                _names = list(_robot.data.body_names)
                _pads = [_names.index(n) for n in ("link7", "link8") if n in _names]
                _pad_w = [_t(_robot.data.body_pos_w)[0, i] for i in _pads]
                # Quaternions too: the finger hulls' lowest world point (and so contact with the counter) comes
                # from the body pose plus the STL bbox, not from the body origin. job-q3 (B).
                _pad_q = [_t(_robot.data.body_quat_w)[0, i] for i in _pads]
                _eef_q = _t(env.obs_buf["policy"]["eef_quat"][0])
                # close-frame evidence (job-q3 (3)): finger velocity, the effort the drive applies against the
                # effort limit, and each body's net contact force, so a close to exactly 0.0000 can be read as
                # "nothing was between the fingers" instead of inferred.
                _close_extra: dict = {}
                try:
                    _fq = _t(_robot.data.joint_vel)[0, _gids].tolist()
                    _close_extra["finger_vel_m_s"] = [round(float(v), 5) for v in _fq]
                except Exception:  # noqa: BLE001 - diagnostics must never fail the attempt
                    pass
                try:
                    _eff = _t(_robot.data.applied_torque)[0, _gids].tolist()
                    _close_extra["finger_applied_effort_nm"] = [round(float(v), 4) for v in _eff]
                    _close_extra["finger_effort_limit_nm"] = [
                        round(float(v), 4) for v in _t(_robot.data.joint_effort_limits)[0, _gids].tolist()
                    ]
                except Exception:  # noqa: BLE001
                    pass
                _phase_now = machine.phase.value
                _step_ctx = read_q5_step_context(env, opts, pol, obs, _phase_now)
                _cube = _step_ctx["cube"]
                _cube_edge = float(_step_ctx["cube_edge_m"] if _step_ctx["cube_edge_m"] is not None
                                   else opts.object_height_m)
                _cube_pos = _step_ctx["cube_pos_w"]
                _eef_pos = _step_ctx["eef_pos_w"]
                _eef_quat_w = _step_ctx["eef_quat_w"]
                if _step_ctx["error"]:
                    _close_extra["q5_diagnostics_error"] = _step_ctx["error"]
                # Convert the pad tensors once: geometry and the trace row share the plain values.
                _pad_w_plain = _pad_w
                _pad_q_plain = _pad_q
                try:
                    _pad_w_plain = [_to_plain(p) for p in _pad_w]
                    _pad_q_plain = [_to_plain(q) for q in _pad_q]
                except Exception:  # noqa: BLE001 - diagnostics only
                    pass
                # Pad-versus-cube geometry from body poses only (works on both stacks; see
                # common/cerberus_compat/contact_geometry.py); inputs are converted to floats inside.
                try:
                    from common.cerberus_compat.contact_geometry import (
                        pad_cube_geometry,
                    )

                    _close_extra["pad_cube_geometry"] = pad_cube_geometry(
                        _pad_w_plain,
                        _pad_q_plain,
                        _eef_quat_w if _eef_quat_w else _first_env_vec(pol["eef_quat"], 4),
                        _cube_pos,
                        _cube_edge,
                    )
                except BaseException as exc:  # noqa: BLE001 - geometry is arithmetic over proven fields
                    _close_extra["pad_cube_geometry"] = f"unavailable: {type(exc).__name__}: {exc}"
                _close_extra["contact_normal_force_n"] = None
                _close_extra["contact_status"] = "unavailable: no pad contact probe sample"
                try:  # real Arena sensor key (contact_sensor_<pick>), converted from ProxyArray/wp first
                    _close_extra.update(_read_contact_sensor_fields(env, contact_sensor_key))
                    _close_extra["contact"] = "ok"
                except BaseException as exc:  # noqa: BLE001 - contact is evidence, never a gate
                    _close_extra["contact"] = f"unavailable: {type(exc).__name__}: {exc}"
                try:  # per-pad normal force from the Q3 PadCubeContacts probe sample (if installed)
                    _q3_mod = sys.modules.get("q3_arena_run")
                    _sample = ((getattr(_q3_mod, "STATE", None) or {}).get("sample")
                               if _q3_mod is not None else None)
                    _pp, _ptot, _cstatus = contact_from_probe_sample(_sample)
                    if _pp is not None:
                        _close_extra["contact_normal_force_n"] = _pp
                        _close_extra["contact_normal_force_total_n"] = _ptot
                        _close_extra["contact_status"] = _cstatus
                    elif _sample is not None:
                        _close_extra["contact_status"] = _cstatus
                except BaseException as exc:  # noqa: BLE001 - evidence must never abort an attempt
                    _close_extra["contact_status"] = f"unavailable: {type(exc).__name__}: {exc}"
                # --- Q5 per-step diagnostics ----------------------------------------------------------------
                _close_extra.update({
                    "eef_pos_w": None,
                    "pos_err_m": None,
                    "rot_err_rad": None,
                    "cube_pos_w": None,
                    "cube_lin_vel_w": None,
                    "cube_to_tcp_m": None,
                    "cube_in_eef_m": None,
                    "place_xy_err_m": None,
                })
                try:
                    _close_extra["eef_pos_w"] = [round(v, 5) for v in _eef_pos] if _eef_pos else None
                    _target_now = machine.target
                    if _target_now is not None and _eef_pos is not None:
                        _close_extra["pos_err_m"] = round(
                            math.sqrt(sum((float(_target_now[i]) - float(_eef_pos[i])) ** 2
                                          for i in range(3))), 6
                        )
                    try:
                        _rr = math_utils.axis_angle_from_quat(
                            math_utils.quat_mul(q_des, math_utils.quat_inv(obs["policy"]["eef_quat"]))
                        )
                        _rr_vec = _first_env_vec(_rr, 3)
                        _close_extra["rot_err_rad"] = (
                            round(math.sqrt(sum(v * v for v in _rr_vec)), 6) if _rr_vec else None
                        )
                    except Exception:  # noqa: BLE001
                        _close_extra["rot_err_rad"] = (
                            round(math.sqrt(sum(float(v) ** 2 for v in terminal_rot_error)), 6)
                            if terminal_rot_error else None
                        )
                    _close_extra["cube_pos_w"] = [round(v, 5) for v in _cube_pos] if _cube_pos else None
                    try:
                        _lin = getattr(_cube.data, "root_lin_vel_w", None)
                        if _lin is None:
                            _lin = getattr(_cube.data, "root_vel_w", None)
                        _lin_vec = _first_env_vec(_lin, 3) if _lin is not None else None
                        _close_extra["cube_lin_vel_w"] = [round(v, 5) for v in _lin_vec] if _lin_vec else None
                    except Exception:  # noqa: BLE001
                        _close_extra["cube_lin_vel_w"] = None
                    if _cube_pos is not None and _eef_pos is not None:
                        _delta = [_cube_pos[i] - _eef_pos[i] for i in range(3)]
                        _close_extra["cube_to_tcp_m"] = round(math.sqrt(sum(v * v for v in _delta)), 6)
                        _q_for_frame = _eef_quat_w or _first_env_vec(pol["eef_quat"], 4)
                        if _q_for_frame:
                            try:
                                from common.cerberus_compat.contact_geometry import (
                                    vector_in_frame,
                                )

                                _close_extra["cube_in_eef_m"] = [
                                    round(v, 6) for v in vector_in_frame(_q_for_frame, _delta)
                                ]
                            except Exception:  # noqa: BLE001
                                _close_extra["cube_in_eef_m"] = None
                        else:
                            _close_extra["cube_in_eef_m"] = None
                    else:
                        _close_extra["cube_to_tcp_m"] = None
                        _close_extra["cube_in_eef_m"] = None
                    _close_extra["place_xy_err_m"] = place_xy_error_m(_phase_now, _cube_pos, _target_now)
                except BaseException as exc:  # noqa: BLE001 - diagnostics must never abort an attempt
                    _close_extra["q5_diagnostics_error"] = f"{type(exc).__name__}: {exc}"
                try:
                    _arm_ids, _ = _robot.find_joints(list(ARX5_ARM_JOINTS), preserve_order=True)
                    _jp_all = _to_plain(_t(_robot.data.joint_pos))
                    _lim_raw = getattr(_robot.data, "soft_joint_pos_limits", None)
                    _lim_all = _to_plain(_t(_lim_raw)) if _lim_raw is not None else None
                    if _jp_all is None or _lim_all is None:
                        raise ValueError("joint_pos/soft_joint_pos_limits unavailable")
                    _jp0 = _unwrap_env0(_jp_all, _uniform_list_depth(_jp_all) - 1)
                    _lim0 = _unwrap_env0(_lim_all, _uniform_list_depth(_lim_all) - 2)
                    _pos_arm = [float(_jp0[int(i)]) for i in _arm_ids]
                    _lim_arm = [[float(_lim0[int(i)][0]), float(_lim0[int(i)][1])] for i in _arm_ids]
                    _margin, _mnames = joint_limit_margin_rad(_pos_arm, _lim_arm, list(ARX5_ARM_JOINTS))
                    _close_extra["joint_limit_margin_rad"] = _margin
                    _close_extra["arm_joint_names_at_margin"] = _mnames
                except BaseException as exc:  # noqa: BLE001
                    _close_extra["joint_limit_margin_rad"] = None
                    _close_extra["arm_joint_names_at_margin"] = None
                    _close_extra.setdefault(
                        "q5_diagnostics_error", f"{type(exc).__name__}: {exc}"
                    )
                # --- Q4 trace additions (TRACE_SCHEMA.md §C): what the servo was commanded this step ------------
                _close_extra["procedure"] = TRACE_META.get("procedure", "pick_pipeline")
                _close_extra["variant"] = TRACE_META.get("variant", "")
                _close_extra["hold_mode"] = getattr(args, "hold_mode", "as_run")
                _close_extra["arm_action_pos"] = [round(float(v), 5) for v in act.pos]
                _close_extra["arm_action_rot"] = [round(float(v), 5) for v in act.rot]
                _close_extra["arm_action_norm_pos"] = round(math.sqrt(sum(float(v) ** 2 for v in act.pos)), 6)
                _close_extra["arm_action_norm_rot"] = round(math.sqrt(sum(float(v) ** 2 for v in act.rot)), 6)
                _close_extra["command_delta"] = [round(float(v) * machine.cfg.ik_scale, 5) for v in act.pos]
                _close_extra["gripper_action"] = float(act.gripper)
                _command_target = machine.command_target
                _close_extra["target_pose"] = (
                    [round(float(v), 5) for v in _command_target] if _command_target else None
                )
                _close_extra["phase_elapsed_s"] = round(machine.phase_elapsed_s, 3)
                try:
                    _close_extra["finger_target_m"] = [
                        round(float(v), 5) for v in _t(_robot.data.joint_pos_target)[0, _gids].tolist()
                    ]
                except Exception:  # noqa: BLE001 - a target buffer read is diagnostics only
                    pass
                try:
                    _pick_z_for_row = (
                        float(_cube_pos[2])
                        if _cube_pos and len(_cube_pos) >= 3
                        else float(_t(env.scene[emb.pick_entity_name(opts)].data.root_pos_w)[0][2])
                    )
                    _pick_xy_for_row = (
                        _cube_pos[:2]
                        if _cube_pos and len(_cube_pos) >= 2
                        else _t(env.scene[emb.pick_entity_name(opts)].data.root_pos_w)[0][:2]
                    )
                except BaseException as exc:  # noqa: BLE001 - diagnostics must never abort an attempt
                    _close_extra["q5_diagnostics_error"] = f"{type(exc).__name__}: {exc}"
                    _pick_z_for_row = 0.0
                    _pick_xy_for_row = [0.0, 0.0]
                try:
                    _row = _trace_row(
                        step=step,
                        phase=_phase_now,
                        finger_m=_f,
                        eef_z=float(pol["eef_pos"][0][2]),
                        pick_z=_pick_z_for_row,
                        pick_xy=_pick_xy_for_row,
                        success=succeeded,
                        pad_w=_pad_w_plain,
                        pad_q=_pad_q_plain,
                        eef_quat=_to_plain(_eef_q),
                        extra=_close_extra,
                    )
                except BaseException as exc:  # noqa: BLE001 - a bad row must not abort the attempt
                    _err = f"trace_row: {type(exc).__name__}: {exc}"
                    _row = {
                        "step": step,
                        "phase": _phase_now,
                        "success": bool(succeeded),
                        "row_error": _err,
                    }
                trace_rows.append(_row)
                if proof is not None:
                    try:
                        _ov_contact = _row.get("contact_normal_force_n")
                        _ov_lines = build_overlay_lines(
                            _row.get("phase"), _row.get("pick_z"), _ov_contact, step
                        )
                        proof.add_overlay(step, _ov_lines)
                    except BaseException as exc:  # noqa: BLE001 - overlay is cosmetic
                        _err = f"overlay: {type(exc).__name__}: {exc}"
                        if _err not in proof.errors:
                            proof.errors.append(_err)
            elif proof is not None:
                try:
                    _ov_cube = _first_env_vec(env.scene[_pick_name].data.root_pos_w, 3)
                    proof.add_overlay(
                        step,
                        build_overlay_lines(
                            act.phase.value, _ov_cube[2] if _ov_cube else None, None, step
                        ),
                    )
                except BaseException:  # noqa: BLE001 - overlay is cosmetic
                    pass
            if strict_place_flow:
                strict_place_hold_steps = strict_place_hold_steps + 1 if machine.done else 0
            success_allowed = strict_place_success_allowed(
                strict_place_flow,
                machine.done,
                strict_place_hold_steps,
                strict_place_rest_s,
                _control_dt,
            )
            success_steps = success_steps + 1 if (succeeded and success_allowed) else 0
            required_success_steps = 1 if strict_place_flow else args.num_success_steps
            if success_steps >= required_success_steps:
                env.recorder_manager.record_pre_reset([0], force_export_or_skip=False)
                env.recorder_manager.set_success_to_episodes(
                    [0], torch.tensor([[True]], dtype=torch.bool, device=env.device)
                )
                env.recorder_manager.export_episodes([0])
                record["status"] = "success"
                break
            if machine.done:
                settle += 1
                if settle > args.settle_steps:
                    record["status"] = "done_without_success"
                    break
        if proof is not None:
            try:
                proof_summaries[index] = proof.finish()
            except BaseException as exc:  # noqa: BLE001
                record["camera_proof_error"] = record.get("camera_proof_error") or f"{type(exc).__name__}: {exc}"
            else:
                record["camera_proof"] = {
                    "dir": str(Path(args.camera_proof_dir) / f"attempt_{index:02d}"),
                    "labels": proof_summaries[index]["labels"],
                    "video": proof_summaries[index]["video"],
                    "closeup_video": proof_summaries[index].get("closeup_video"),
                    "timeline": proof_summaries[index].get("timeline"),
                }
        if index in videos:
            videos[index].close()
            captures[index] = {"path": str(videos[index].path), "frames": videos[index].frames,
                               "fps": args.capture_fps, "error": videos[index].error}
        if trace_rows:
            tp = Path(args.trace)
            tp.parent.mkdir(parents=True, exist_ok=True)
            with tp.open("a", encoding="utf-8") as fh:
                for row in trace_rows:
                    fh.write(json.dumps({"attempt": index, **row}) + "\n")
        record["steps"], record["phase"] = step, machine.phase.value
        # max_episode_steps carries the same evidence: a descent that never converges is exactly the case where the
        # commanded-vs-achieved gap and the joint-limit numbers matter (job-q3 (1)).
        if record["status"] in ("script_failed", "done_without_success", "max_episode_steps"):
            record["diagnostics"] = _failure_diagnostics(
                obs=obs,
                target_pos=terminal_target,
                rot_error=terminal_rot_error,
                pick_pose=_env_pose(env, emb.pick_entity_name(opts)),
                phase=terminal_phase or machine.phase.value,
                joint_state=_arm_joint_state(env),
            )
        if getattr(args, "export_all", False) and record["status"] != "success":
            # DIAGNOSTIC (--export_all): write the failed episode too, to inspect what the recorder stores.
            try:
                env.recorder_manager.record_pre_reset([0], force_export_or_skip=False)
                env.recorder_manager.set_success_to_episodes(
                    [0], torch.tensor([[False]], dtype=torch.bool, device=env.device)
                )
                env.recorder_manager.export_episodes([0])
                record["exported_failed_episode"] = True
            except BaseException as exc:  # noqa: BLE001
                record["exported_failed_episode"] = f"{type(exc).__name__}: {exc}"
        return record

    budget = attempt_budget(args)
    error = None
    try:
        with torch.inference_mode():
            while progress["recorded"] < args.num_demos and len(attempts) < budget:
                progress["stage"] = f"attempt_{len(attempts)}"
                record = run_attempt(len(attempts))
                attempts.append(record)
                progress["recorded"] = int(env.recorder_manager.exported_successful_episode_count)
                print(
                    f"[INFO] attempt {record['index']}: {record['status']} in {record['steps']} steps "
                    f"(phase {record['phase']}); recorded {progress['recorded']}/{args.num_demos}",
                    flush=True,
                )
                _write_report(report_path, report)
    except BaseException as e:  # noqa: BLE001 - the partial file is still summarised below
        error = f"{e!r}\n{traceback.format_exc()}"
        traceback.print_exc()
    try:  # flush/close the HDF5 stream (not the env / app) so the file is complete on disk
        env.recorder_manager.close()
    except Exception:  # noqa: BLE001 - the read-back below says whether the file is usable
        traceback.print_exc()
    hdf5 = (
        summarize_hdf5(output)
        if output.exists() and (progress["recorded"] > 0 or getattr(args, "export_all", False))
        else None
    )
    statuses: dict[str, int] = {}
    for a in attempts:
        statuses[a["status"]] = statuses.get(a["status"], 0) + 1
    report["metrics"].update(attempt_status_counts=statuses, hdf5=hdf5, output=str(output))
    if args.capture_dir:
        report["metrics"]["captures"] = captures
        report["metrics"]["captures_used"] = len(captures)
    if proof_enabled:
        try:
            doc = camera_proof.proof_document(
                camera_names,
                args.camera_resolution,
                {str(k): v for k, v in sorted(proof_summaries.items())},
                camera_mode=getattr(args, "camera_mode", None),
            )
            proof_json = Path(args.camera_proof_dir) / "camera_proof.json"
            proof_json.parent.mkdir(parents=True, exist_ok=True)
            proof_json.write_text(json.dumps(doc, indent=2, default=str))
            report["metrics"]["camera_proof"] = {
                "dir": str(args.camera_proof_dir),
                "document": str(proof_json),
                "attempts": len(proof_summaries),
                "camera_names": camera_names,
                "resolution": int(args.camera_resolution),
            }
        except BaseException as exc:  # noqa: BLE001 - proof is evidence, never a gate
            report["metrics"]["camera_proof_error"] = f"{type(exc).__name__}: {exc}"
    reasons = evaluate_record(args.num_demos, progress["recorded"], hdf5, error)
    report["passed"] = not reasons
    report["failure_reasons"] = reasons
    if error:
        report["error"] = error


# ---------------------------------------------------------------------------------------------------------
# annotate (in-process port of Isaac Lab's annotate_demos.py auto mode)
# ---------------------------------------------------------------------------------------------------------
def _run_annotate(args: argparse.Namespace, plan: dict, report: dict, report_path: Path) -> None:
    if args.engine == "lab":
        _run_lab_subprocess(args, plan, report, report_path, "annotate")
        return
    import gymnasium as gym
    import torch
    from isaaclab.envs import ManagerBasedRLMimicEnv
    from isaaclab.envs.mdp.recorders.recorders_cfg import ActionStateRecorderManagerCfg
    from isaaclab.managers import RecorderTerm, RecorderTermCfg
    from isaaclab.utils.configclass import configclass
    from isaaclab.utils.datasets import HDF5DatasetFileHandler

    progress, metrics = report["progress"], report["metrics"]
    input_file, output_file = _resolve(args.input_file), _resolve(args.output_file)
    if not input_file.exists():
        raise FileNotFoundError(f"input dataset {input_file} does not exist")
    output_file.parent.mkdir(parents=True, exist_ok=True)

    # --- recorder terms, as in annotate_demos.py (they are defined inside that script, not importable) ---------------
    class PreStepDatagenInfoRecorder(RecorderTerm):
        def record_pre_step(self):
            eef_pose_dict = {n: self._env.get_robot_eef_pose(eef_name=n) for n in self._env.cfg.subtask_configs}
            datagen_info = {
                "object_pose": self._env.get_object_poses(),
                "eef_pose": eef_pose_dict,
                "target_eef_pose": self._env.action_to_target_eef_pose(self._env.action_manager.action),
            }
            return "obs/datagen_info", datagen_info

    @configclass
    class PreStepDatagenInfoRecorderCfg(RecorderTermCfg):
        class_type: type[RecorderTerm] = PreStepDatagenInfoRecorder

    class PreStepSubtaskTermsObservationsRecorder(RecorderTerm):
        def record_pre_step(self):
            return "obs/datagen_info/subtask_term_signals", self._env.get_subtask_term_signals()

    @configclass
    class PreStepSubtaskTermsObservationsRecorderCfg(RecorderTermCfg):
        class_type: type[RecorderTerm] = PreStepSubtaskTermsObservationsRecorder

    @configclass
    class MimicRecorderManagerCfg(ActionStateRecorderManagerCfg):
        record_pre_step_datagen_info = PreStepDatagenInfoRecorderCfg()
        record_pre_step_subtask_term_signals = PreStepSubtaskTermsObservationsRecorderCfg()

    # Same camera term as `record`: annotated episodes keep the images they replay with.
    # Cameras off -> MimicRecorderManagerCfg, exactly as before.
    recorder_cls = MimicRecorderManagerCfg
    if camera_sensors_enabled(args):
        PreStepFlatCameraObservationsRecorderCfg = _camera_recorder_cfg_cls()

        @configclass
        class MimicCameraRecorderManagerCfg(MimicRecorderManagerCfg):
            record_pre_step_flat_camera_observations = (
                PreStepFlatCameraObservationsRecorderCfg()
            )

        recorder_cls = MimicCameraRecorderManagerCfg

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    progress["stage"] = "compose_env"
    registry.get_backend(BACKEND).register_embodiment(GO2_ARX5_EMBODIMENT)
    name, env_cfg, _ = _compose_env(args, mimic=True)
    env_cfg.env_name = name
    success_term = getattr(env_cfg.terminations, "success", None)
    if success_term is None:
        raise RuntimeError("no success termination term found in the environment")
    env_cfg.terminations.success = None
    env_cfg.terminations = None  # as annotate_demos.py: all termination terms off, success checked by hand
    env_cfg.observations.policy.concatenate_terms = False
    env_cfg.recorders = recorder_cls()
    env_cfg.recorders.dataset_export_dir_path = str(output_file.parent)
    env_cfg.recorders.dataset_filename = output_file.stem

    progress["stage"] = "make_env"
    env = gym.make(name, cfg=env_cfg).unwrapped
    if not isinstance(env, ManagerBasedRLMimicEnv):
        raise ValueError("the environment must derive from ManagerBasedRLMimicEnv")
    if env.get_subtask_term_signals.__func__ is ManagerBasedRLMimicEnv.get_subtask_term_signals:
        raise NotImplementedError("the mimic env does not implement get_subtask_term_signals (needed for --auto)")
    reset_all(env)

    handler = HDF5DatasetFileHandler()
    handler.open(str(input_file))
    names = list(handler.get_episode_names())
    processed = exported = 0
    episodes: list[dict] = []
    progress["episodes"] = episodes
    try:
        with torch.inference_mode():
            for episode_index, episode_name in enumerate(names):
                processed += 1
                progress["stage"] = f"episode_{episode_index}"
                episode = handler.load_episode(episode_name, env.device)
                info = {"index": episode_index, "name": episode_name, "replay_success": False, "signals": {}}
                # replay_episode() of annotate_demos.py
                env.sim.reset()
                env.recorder_manager.reset()
                env.reset_to(episode.data["initial_state"], None, is_relative=True)
                for action in episode.data["actions"]:
                    env.step(torch.as_tensor(action, dtype=torch.float32, device=env.device).reshape(1, -1))
                info["replay_success"] = bool(success_term.func(env, **success_term.params)[0])
                ok = info["replay_success"]
                if ok:
                    annotated = env.recorder_manager.get_episode(0)
                    signals = annotated.data["obs"]["datagen_info"]["subtask_term_signals"]
                    for signal_name, flags in signals.items():
                        fired = bool(torch.any(torch.as_tensor(flags, device=env.device)))
                        info["signals"][signal_name] = fired
                        ok = ok and fired
                if ok:
                    env.recorder_manager.set_success_to_episodes(
                        None, torch.tensor([[True]], dtype=torch.bool, device=env.device)
                    )
                    env.recorder_manager.export_episodes()
                    exported += 1
                info["exported"] = ok
                episodes.append(info)
                print(f"[INFO] episode {episode_index} ({episode_name}): {info}", flush=True)
                _write_report(report_path, report)
    finally:
        try:
            env.recorder_manager.close()  # flush the HDF5 stream; not env.close()/app close
        except Exception:  # noqa: BLE001
            traceback.print_exc()
    hdf5 = summarize_hdf5(output_file) if exported > 0 and output_file.exists() else None
    metrics.update(processed=processed, exported=exported, hdf5=hdf5, output=str(output_file))
    reasons = evaluate_annotate(processed, exported, hdf5)
    report["passed"] = not reasons
    report["failure_reasons"] = reasons


# ---------------------------------------------------------------------------------------------------------
# generate (and annotate --engine lab): Lab scripts through Arena's interop callback, as a subprocess
# ---------------------------------------------------------------------------------------------------------
def _run_lab_subprocess(args: argparse.Namespace, plan: dict, report: dict, report_path: Path, stage: str) -> None:
    cmd = plan["lab_command"]
    output_file = _resolve(args.output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    log_path = report_path.with_suffix(".log")
    metrics = report["metrics"]
    metrics.update(lab_command=plan["lab_command_line"], log=str(log_path), output=str(output_file))
    report["progress"]["stage"] = f"lab_{stage}"
    _write_report(report_path, report)
    timed_out = False
    t0 = time.perf_counter()
    with open(log_path, "w") as log:
        proc = subprocess.Popen(
            cmd, env=lab_env(headless=True), cwd=str(_REPO_ROOT), stdout=log, stderr=subprocess.STDOUT
        )
        try:
            returncode = proc.wait(timeout=args.timeout_s)
        except subprocess.TimeoutExpired:
            timed_out = True
            proc.kill()
            returncode = proc.wait()
    metrics.update(returncode=returncode, timed_out=timed_out, duration_s=round(time.perf_counter() - t0, 1))
    hdf5 = summarize_hdf5(output_file) if output_file.exists() else None
    metrics["hdf5"] = hdf5
    if stage == "generate":
        reasons = evaluate_generate(returncode, timed_out, hdf5, args.min_generated, args.accept_timeout)
    else:
        reasons = evaluate_generate(returncode, timed_out, hdf5, 1, False)
    report["passed"] = not reasons
    report["failure_reasons"] = reasons


def _run_generate(args: argparse.Namespace, plan: dict, report: dict, report_path: Path) -> None:
    _run_lab_subprocess(args, plan, report, report_path, "generate")


RUNNERS = {
    "smoke": _run_smoke,
    "record": _run_record,
    "annotate": _run_annotate,
    "generate": _run_generate,
}


if __name__ == "__main__":
    sys.exit(main())
