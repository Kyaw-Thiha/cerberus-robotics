"""Synthetic traces for the E-series driver gate (no Isaac). Never imported in real mode.

Every scenario writes the same files the box writes — trace JSONL, physics dump, `readback.json` **through the real
`q3_readback.verify`**, report and contact JSONL — so the CPU gate exercises the real writers and the real gate, not
a label-only mock. Scenario knobs set the per-variant end-effector rise, holds and cube motion.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

CUBE = (0.40, 0.0, 0.324)
CUBE_EDGE = 0.052
Q_PITCH = (0.0, 0.7071068, 0.0, 0.7071068)  # 90 deg about +y in xyzw
APPROACH = (0.0, 0.0, -1.0)
PAD_OFFSET = 0.0636
PAD_FACE_Y = {"link7": -0.021898, "link8": 0.021898}

# Default behaviour: Stage A repeats, the 4.0 cm cube interacts with the wedge, no-cube rises are small, the flat
# pad boxes hold. Branch names get the same defaults unless a scenario overrides them.
BASE = {
    "E4": {"rise": 24.0, "held": False, "sep": 0.054, "disp": 0.001},
    "E5": {"rise": 3.0, "held": True, "sep": 0.040, "disp": 0.001, "cube_edge": 0.040},
    "E5B": {"rise": 3.0, "held": True, "sep": 0.040, "disp": 0.001, "cube_edge": 0.040},
    "E0": {"rise": 1.0, "held": False, "no_cube": True, "sep": 0.062},
    "E1": {"rise": 0.5, "held": False, "no_cube": True, "sep": 0.062},
    "E2": {"rise": 1.5, "held": True, "sep": 0.052, "disp": 0.001},
    "PZ_m12": {"rise": 1.2, "held": True, "sep": 0.052, "disp": 0.001},
    "PZ_m19": {"rise": 0.8, "held": True, "sep": 0.052, "disp": 0.001},
    "BEST10": {"rise": 1.2, "held": True, "sep": 0.052, "disp": 0.001},
    "PF": {"rise": 18.0, "held": False, "sep": 0.052, "disp": 0.001},
    "CUBE_A3_0": {"rise": 2.5, "held": True, "sep": 0.052},
    "CUBE_A3_m12": {"rise": 2.0, "held": True, "sep": 0.052},
    "CUBE_A10_0": {"rise": 2.0, "held": True, "sep": 0.052},
    "CUBE_A10_m12": {"rise": 1.8, "held": True, "sep": 0.052},
    "E3": {"rise": 12.0, "held": False, "sep": 0.054, "disp": 0.001},
}
SCENARIOS: dict[str, dict] = {
    "default": {},
    "r4_stop": {"E4": {"rise": 4.0}},
    "r5_not_primary": {"E5": {"rise": 20.0, "held": False}},
    "r1_chain": {"E0": {"rise": 22.0}, "A3n": {"rise": 8.0}, "A10n": {"rise": 3.0},
                 "CUBE_A10_0": {"rise": 2.5, "held": True, "sep": 0.052},
                 "CUBE_A10_m12": {"rise": 2.0, "held": True, "sep": 0.052}},
    "r3_flat": {"E0": {"rise": 2.0}, "E2": {"rise": 20.0, "held": False}, "PF": {"rise": 18.0, "held": False}},
    "other": {"E0": {"rise": 7.0}, "E2": {"rise": 8.0}},
    "e5_readback_fail": {"__readback_fail": ["E5"]},
}
DEFAULTS = {"rise": 24.0, "held": False, "sep": 0.054, "disp": 0.001}


def config(scenario: str, name: str) -> dict:
    sc = SCENARIOS.get(scenario, {})
    cfg = dict(DEFAULTS)
    cfg.update(BASE.get(name, {}))
    cfg.update({k: v for k, v in (sc.get(name) or {}).items()})
    return cfg


def _arm_groups(scale: float | None) -> dict:
    base = {"arx5_joint1": (50.0, 3.0), "arx5_joint2": (50.0, 2.0), "arx5_joint3": (80.0, 3.0),
            "arx5_joint4": (30.0, 3.0), "arx5_joint5": (30.0, 2.5), "arx5_joint6": (20.0, 1.0)}
    out = {}
    for key, (s, d) in base.items():
        k = float(scale) if scale else 1.0
        out[key] = {"stiffness": s * k, "damping": d * k, "effort": 20.0}
    return out


def _observed(spec: dict, asset_path: str) -> dict:
    padboxes = "padboxes" in asset_path
    pad_cols = []
    if padboxes:
        for link, face in PAD_FACE_Y.items():
            centre = face + math.copysign(0.0025, face)
            pad_cols.append((link, {
                "path": f"/World/envs/env_0/Robot/link/{link}/colliders/{link}_pad_box", "type": "Cube",
                "approximation": None, "contact_offset": 0.0, "rest_offset": 0.0,
                "translate": [0.0635, centre, -0.001057], "scale": [0.015, 0.005, 0.018328],
                "active": True, "collision_enabled": True, "material": None,
            }))
    else:
        for link in ("link7", "link8"):
            pad_cols.append((link, {
                "path": f"/World/envs/env_0/Robot/link/{link}/colliders/{link}_collision", "type": "Mesh",
                "approximation": "convexHull", "contact_offset": None, "rest_offset": None,
                "translate": None, "scale": None, "active": True, "collision_enabled": True, "material": None,
            }))
    pads = {link: {"colliders": [c]} for link, c in pad_cols}
    if spec.get("pad_friction") is not None or spec.get("combine"):
        mat = {"static_friction": float(spec.get("pad_friction") or 0.0),
               "dynamic_friction": float(spec.get("pad_friction") or 0.0),
               "combine": (spec.get("combine") or "").lower() or None}
        for link in pads:
            pads[link]["colliders"][0]["material"] = dict(mat)
    edge = 0.001 if spec.get("cube_mode") == "none" else float(spec.get("cube_edge_m") or CUBE_EDGE)
    cube_mat = None
    if spec.get("cube_friction") is not None:
        cube_mat = {"static_friction": float(spec["cube_friction"]),
                    "dynamic_friction": float(spec["cube_friction"]),
                    "combine": (spec.get("combine") or "").lower() or None}
    cube_cols = [{
        "path": "/World/envs/env_0/dex_cube/geometry/mesh", "type": "Mesh", "approximation": "convexHull",
        "contact_offset": None, "rest_offset": None, "translate": None, "scale": None, "active": True,
        "collision_enabled": spec.get("cube_mode") != "none", "material": cube_mat,
    }]
    return {
        "source": "fake",
        "robot": {"usd_path": asset_path, "layer": asset_path},
        "pads": pads,
        "cube": {"path": "/World/envs/env_0/dex_cube", "colliders": cube_cols, "kinematic":
                 spec.get("cube_mode") == "none", "edge_m": edge, "extents_m": [edge, edge, edge],
                 "mass": None, "approximation": "convexHull"},
        "drives": {"arx5_gripper": {"stiffness": [spec.get("drive_stiffness", 1000.0)] * 2,
                                    "damping": [spec.get("drive_damping", 100.0)] * 2,
                                    "effort": [spec.get("drive_effort", 50.0)] * 2},
                   **_arm_groups(spec.get("arm_drive_scale"))},
        "sim": {"dt": spec.get("dt", 0.01), "decimation": spec.get("decimation", 5),
                "solver": {"solver_position_iteration_count": 64 if spec.get("solver") else 4,
                           "solver_velocity_iteration_count": 16 if spec.get("solver") else 0}},
    }


def _contacts(step: int, cfg: dict, normal: tuple[float, float, float]) -> dict:
    if cfg.get("no_cube") or not cfg.get("touch", True):
        pairs = [{"pad": "link7", "count": 0}, {"pad": "link8", "count": 0}]
        return {"available": True, "backend": "fake", "pairs": pairs, "total": 0}
    pairs = []
    for pad, sign in (("link7", 1.0), ("link8", -1.0)):
        pairs.append({"pad": pad, "count": 1,
                      "points_w": [[round(CUBE[0] + sign * 0.026, 6), round(CUBE[1], 6), round(CUBE[2], 6)]],
                      "normals_w": [[round(-sign * normal[0], 6), round(normal[1], 6), round(normal[2], 6)]],
                      "force_n": [12.5], "separation_m": [0.0]})
    return {"available": True, "backend": "fake", "pairs": pairs, "total": 2}


def _row(step, phase, f1, f2, pick_z, eef_z, cfg, success=False, lift=0.0, commanded=0.0, touch=False):
    mid = [CUBE[0], CUBE[1], CUBE[2] + PAD_OFFSET + lift]
    row = {
        "step": step, "phase": phase, "finger_m": [round(f1, 5), round(f2, 5)],
        "eef_z": round(eef_z, 4), "pick_z": round(pick_z, 4),
        "pick_xy": [round(CUBE[0] + cfg.get("disp", 0.0) * min(1.0, step / 60.0), 4), round(CUBE[1], 4)],
        "success": bool(success),
        "pad_w": [[round(mid[0], 4), round(mid[1] + 0.0244, 4), round(mid[2], 4)],
                  [round(mid[0], 4), round(mid[1] - 0.0244, 4), round(mid[2], 4)]],
        "pad_q_xyzw": [list(Q_PITCH), list(Q_PITCH)],
        "eef_quat_xyzw": list(Q_PITCH),
        "arm_joint_tracking_err_rad": {"per_joint_rad": [0.001, 0.002, 0.001, 0.0, 0.001, 0.0],
                                       "max_abs_rad": 0.002},
        "pad_cube_contacts": _contacts(step, cfg, (0.0, 0.0, 1.0)) if touch else
        {"available": True, "backend": "fake", "pairs": [], "total": 0},
        "cube_net_force_w": {"available": True, "attr": "net_forces_w",
                             "force_w": [0.0, 0.0, round(9.81, 3)] if touch else [0.0, 0.0, 0.0]},
        "control_step": step,
    }
    return row


def _attempt(cfg: dict, commanded: float = 0.0) -> list[dict]:
    rows = []
    step = 0
    rise = float(cfg.get("rise", 0.0)) / 1000.0
    held = bool(cfg.get("held"))
    for _ in range(3):
        step += 1
        rows.append(_row(step, "above_pick", 0.044, 0.044, CUBE[2] + 0.1, 0.43, cfg, commanded=commanded))
    for _ in range(3):
        step += 1
        rows.append(_row(step, "descend_pick", 0.044, 0.044, CUBE[2], CUBE[2], cfg, commanded=commanded))
    closed = float(cfg.get("sep", 0.054)) / 2.0
    for i in range(20):
        step += 1
        frac = min(1.0, (i + 1) / 8.0)
        f = 0.044 + (closed - 0.044) * frac
        eef_z = CUBE[2] + 0.004 + rise * (i / 19.0)  # exact rise from the first to the last close row
        rows.append(_row(step, "close", f, f, CUBE[2], eef_z, cfg, commanded=commanded,
                         touch=(i >= 12), lift=0.0))
    cube_rise = 0.09 if held else 0.0
    for i in range(10):
        step += 1
        frac = (i + 1) / 10.0
        rows.append(_row(step, "lift", closed, closed, CUBE[2] + cube_rise * frac,
                         CUBE[2] + 0.004 + rise + 0.05 * frac, cfg, held, lift=cube_rise * frac,
                         commanded=commanded, touch=True))
    for _ in range(24):
        step += 1
        rows.append(_row(step, "above_place", closed, closed, CUBE[2] + cube_rise,
                         CUBE[2] + 0.004 + rise + 0.05, cfg, held, lift=cube_rise,
                         commanded=commanded, touch=True))
    return rows


def write(name: str, spec: dict, attempts: int, trace: Path, dump: Path, *, scenario: str = "default",
          readback_path: Path | None = None, report_path: Path | None = None,
          contact_path: Path | None = None, asset_path: str = "") -> None:
    cfg = config(scenario, name)
    commanded = float(spec.get("grasp_z_offset", 0.0))
    asset_path = asset_path or spec.get("asset_path") or "data/assets/go2_arx5/go2_arx5_patched.usd"
    trace.parent.mkdir(parents=True, exist_ok=True)
    with trace.open("w") as fh:
        for _ in range(attempts):
            for row in _attempt(cfg, commanded):
                fh.write(json.dumps(row) + "\n")

    # Physics dump: the env-side values the box writes.
    dump.parent.mkdir(parents=True, exist_ok=True)
    dump.write_text(json.dumps({
        "variant": name, "source": "fake", "num_envs": 1, "dt": 0.01, "decimation": 5,
        "control_dt": 0.05, "device": "cuda:0",
        "actuators": {"arx5_gripper": {"stiffness": [1000.0, 1000.0], "damping": [100.0, 100.0],
                                       "effort_limit": [50.0, 50.0]}},
        "contact_sensor": "bodies=dex_cube", "applied": spec, "scene_keys": ["dex_cube", "robot"],
    }, indent=2))

    # Read-back through the REAL verifier.
    import q3_readback as R

    requested = {**spec, "asset": asset_path}
    observed = _observed(spec, asset_path)
    doc = {"variant": name, "requested": requested, "observed": observed}
    fail = set(SCENARIOS.get(scenario, {}).get("__readback_fail") or [])
    if name in fail:
        observed["cube"]["edge_m"] = CUBE_EDGE  # the resize silently did not apply
    try:
        doc.update(R.verify(requested, observed))
    except R.ReadbackError as exc:
        doc.update({"ok": False, "error": str(exc), "checks": []})
    (readback_path or (trace.parent / "readback.json")).write_text(json.dumps(doc, indent=2))

    report = {"progress": {"attempts": [{"index": i, "status": "done_without_success"} for i in range(attempts)],
                           "recorded": 0},
              "metrics": {"pick_name": spec.get("pick_entity", "dex_cube")}}
    (report_path or (trace.parent / "report.json")).write_text(json.dumps(report, indent=2))

    # Per-step contact JSONL (close/lift rows that actually touch).
    contact_path = contact_path or (trace.parent / "contact_normals.jsonl")
    contact_path.write_text("")
    with trace.open() as src, contact_path.open("a") as out:
        for line in src:
            row = json.loads(line)
            if row["pad_cube_contacts"].get("total"):
                out.write(json.dumps({"step": row["step"], "pad_cube_contacts": row["pad_cube_contacts"],
                                      "cube_net_force": row["cube_net_force_w"]}) + "\n")
