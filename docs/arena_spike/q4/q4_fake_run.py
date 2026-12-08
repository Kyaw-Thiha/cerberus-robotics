"""Fake box runner for the Q4 ladder gate — writes the SAME artefact names as ``q4_run.py`` (CONTRACT 3.3).

Never imported in real mode. Every scenario writes schema-valid data through the same constants and the same row
layout the Q3 CPU gate used (``q3_arena_fake.py``): a trace whose metrics ``q3_arena_driver.parse_trace`` and
``verdicts.trial_tags`` compute for real (so PENETRATION / EXPELLED / BLOCKED / HELD are *derived*, not labels),
``report.json``, ``physics_dump.json``, ``readback.json`` (through ``q4_physics.verify_physics`` when it exists),
``contact_normals.jsonl``, ``arm_error.jsonl``, ``stills/`` and ``run.log``.

The scenario table drives the physical situation per variant: close rise (mm), how many trials hold, and the failure
kind (which sets the finger separation / cube displacement so the real verdict code emits the tag). A scenario can
also ask for a startup crash, a fast CUDA failure, a stills OOM or a read-back failure — the driver's recovery paths.

    python3 docs/arena_spike/q4/q4_fake_run.py --variant G0 --spec-json '{}' --attempts 3 \
        --out-dir /tmp/q4/G0 --scenario default

Exit codes match the contract: 0 ok, 3 read-back failed / NOT RUN (reason in readback.json), 4 build failed.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

CUBE = (0.40, 0.0, 0.324)
CUBE_EDGE_M = 0.048
Q_PITCH = (0.0, 0.7071068, 0.0, 0.7071068)  # 90 deg about +y, xyzw
PAD_FACE_OFFSET_M = 0.0636
DT_CONTROL = 0.05

PNG_1X1 = (b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x06\x00\x00\x00"
           b"\x1f\x15\xc4\x89\x00\x00\x00\nIDATx\x9cc\x00\x00\x00\x02\x00\x01\xe5\x27\xde\xbc\x00\x00\x00"
           b"\x00IEND\xaeB`\x82")

# Defaults by variant family: rung 1 fails at the current settings, the pipeline reproduces the 21-26 mm rise.
DEFAULT_FAIL = {"rise": 24.0, "held": 0, "kind": "ok"}

# --- scenarios -------------------------------------------------------------------------------------------------
# Each scenario maps variant name -> config; "@gate" carries the injectable GPU-gate answer. A config key may be a
# scalar (all trials) or a list (per trial). "kind" picks the physics that makes the real verdict code emit a tag:
#   ok: sep 0.054, cube still      penetration: sep 0.044 (below width - 3 mm), cube still
#   expelled: cube moves 3 cm       blocked: sep 0.051 (within 3 mm of width), fingers stop 0.55 s, cube slips 2 cm
SCENARIOS: dict[str, dict] = {
    "default": {
        "G0": {"rise": 1.0, "held": 2},
        "K0": {"rise": [23.7, 26.0, 21.3]},
        "K1": {"rise": [2.0, 2.5, 1.5], "held": 2},
        "K2": {"rise": [1.5, 1.5, 2.0], "held": 2},
        "K3": {"rise": 12.0, "held": 0},
        "K0z": {"rise": [23.7, 26.0, 21.3]},
        "ACCEPT10": {"rise": [0.5, 0.6, 0.4, 0.7, 0.5, 0.4, 0.6, 0.5, 0.5, 0.6], "held": 7},
    },
    "g3_holds_accept_fails": {
        "G0": {"rise": 24.0}, "G1": {"rise": 24.0}, "G2": {"rise": 24.0},
        "G3": {"rise": [1.2, 1.6, 1.0], "held": 2},
        "K1": {"rise": [2.0, 2.0, 2.0], "held": 2},
        "ACCEPT10": {"rise": 24.0, "held": 3},
    },
    "only_g8_holds": {
        "G0": {"rise": 24.0}, "G1": {"rise": 24.0}, "G2": {"rise": 24.0}, "G3": {"rise": 24.0},
        "G4": {"rise": 24.0}, "G5": {"rise": 24.0}, "G6": {"rise": 24.0}, "G7": {"rise": 24.0},
        "G8": {"rise": [1.0, 1.2, 0.9], "held": 2},
        "G8-G1": {"rise": [1.0, 1.0, 1.0], "held": 2},
        "G8-G2": {"rise": [1.0, 1.0, 1.0], "held": 2},
        "G8_min": {"rise": [1.0, 1.0, 1.0], "held": 2},
        "K1": {"rise": [2.0, 2.0, 2.0], "held": 2},
        "ACCEPT10": {"rise": 0.6, "held": 6},
    },
    "nothing_penetration": {
        **{name: {"rise": 24.0, "kind": "penetration"} for name in
           ["G0", "G1", "G2", "G3", "G4", "G5", "G6", "G7", "G8", "G2_10mm"]},
    },
    "nothing_expelled": {
        **{name: {"rise": 24.0, "kind": "expelled"} for name in
           ["G0", "G1", "G2", "G3", "G4", "G5", "G6", "G7", "G8", "G2G3"]},
    },
    "nothing_blocked": {
        **{name: {"rise": 24.0, "kind": "blocked"} for name in
           ["G0", "G1", "G2", "G3", "G4", "G5", "G6", "G7", "G8", "G34x10", "G34x10_half"]},
    },
    "nothing_untagged": {
        **{name: {"rise": 24.0} for name in ["G0", "G1", "G2", "G3", "G4", "G5", "G6", "G7", "G8"]},
    },
    "blocked_half_holds": {
        **{name: {"rise": 24.0, "kind": "blocked"} for name in
           ["G0", "G1", "G2", "G3", "G4", "G5", "G6", "G7", "G8", "G34x10"]},
        "G34x10_half": {"rise": [1.0, 1.2, 0.9], "held": 2},
        "K1": {"rise": [2.0, 2.0, 2.0], "held": 2},
        "ACCEPT10": {"rise": 0.6, "held": 6},
    },
    "k0_unstable": {"G0": {"rise": 1.0, "held": 2}, "K0": {"rise": [4.0, 4.5, 3.5]}},
    "k_high_g0_held": {
        "G0": {"rise": 1.0, "held": 2},
        "K0": {"rise": 24.0}, "K1": {"rise": 24.0}, "K2": {"rise": 24.0},
        "K_absIK": {"mode": "not_supported"},
    },
    "rise_gone_not_held": {
        "G0": {"rise": 1.0, "held": 2}, "K0": {"rise": 24.0},
        "K1": {"rise": 3.0, "held": 1}, "K2": {"rise": 3.0, "held": 1},
        "R3_off0": {"rise": [2.0, 2.2, 1.8], "held": 2},
        "ACCEPT10": {"rise": 0.6, "held": 6},
    },
    "gap_between_5_and_15": {
        "G0": {"rise": 1.0, "held": 2}, "K0": {"rise": 24.0},
        "K1": {"rise": 10.0, "held": 2}, "K2": {"rise": 10.0, "held": 2},
    },
    "rung_r_stack_fine": {
        **{name: {"rise": 24.0} for name in ["G0", "G1", "G2", "G3", "G4", "G5", "G6", "G7", "G8"]},
        "REF_LAB": {"rise": 1.0, "held": 7},
    },
    "crash_once": {"G0": {"mode": "crash_once", "rise": 1.0, "held": 2},
                   "K1": {"rise": 2.0, "held": 2}, "ACCEPT10": {"rise": 0.6, "held": 6}},
    "crash_x3": {"G0": {"mode": "crash_x3"}},
    "cuda_once": {"G0": {"mode": "cuda_once", "rise": 1.0, "held": 2},
                  "K1": {"rise": 2.0, "held": 2}, "ACCEPT10": {"rise": 0.6, "held": 6}},
    "torch_false": {"@gate": {"torch_cuda": False}},
    "stills_oom": {"G0": {"rise": 1.0, "held": 2, "stills": "oom"},
                   "K1": {"rise": 2.0, "held": 2}, "ACCEPT10": {"rise": 0.6, "held": 6}},
    "readback_fail": {"G0": {"mode": "readback_fail"}},
    "timeout": {"G0": {"mode": "timeout", "rise": 1.0, "held": 2}},
    "short_run": {"G0": {"short": True}},
    "short_accept": {"G0": {"rise": 1.0, "held": 2}, "K1": {"rise": 2.0, "held": 2},
                     "ACCEPT10": {"short": True, "rise": 0.6, "held": 6}},
    "only_g1_holds": {
        "G0": {"rise": 24.0}, "G1": {"rise": [1.0, 1.0, 1.0], "held": 2},
        "G2": {"rise": 24.0}, "G3": {"rise": 24.0}, "G4": {"rise": 24.0},
        "G5": {"rise": 24.0}, "G6": {"rise": 24.0}, "G7": {"rise": 24.0}, "G8": {"rise": 24.0},
    },
    "stills_oom_early": {"G0": {"mode": "stills_oom_early", "rise": 1.0, "held": 2},
                         "K1": {"rise": 2.0, "held": 2}, "ACCEPT10": {"rise": 0.6, "held": 6}},
    "gate_dies_after_first": {"G0": {"mode": "crash_once", "rise": 1.0, "held": 2},
                              "@gate": {"fail_after": 1}},
    "crash_after_refusal": {"G0": {"mode": "crash_after_refusal"}},
    "timeout_cut": {"G0": {"mode": "timeout_cut"}},
    "accept_timeout": {"G0": {"rise": 1.0, "held": 2}, "K1": {"rise": 2.0, "held": 2},
                       "ACCEPT10": {"mode": "timeout", "rise": 0.6, "held": 7}},
    "accept_timeout_cut": {"G0": {"rise": 1.0, "held": 2}, "K1": {"rise": 2.0, "held": 2},
                           "ACCEPT10": {"mode": "timeout_cut", "rise": 0.6, "held": 6}},
    "g1_and_g3_hold": {
        "G0": {"rise": 24.0}, "G1": {"rise": [2.0, 2.0, 2.0], "held": 2},
        "G2": {"rise": 24.0}, "G3": {"rise": [2.0, 2.0, 2.0], "held": 2},
        "G4": {"rise": 24.0}, "G5": {"rise": 24.0}, "G6": {"rise": 24.0}, "G7": {"rise": 24.0},
        "G8": {"rise": 24.0}, "K1": {"rise": [2.0, 2.0, 2.0], "held": 2},
        "ACCEPT10": {"rise": 0.6, "held": 6},
    },
    "empty_trace_notrun": {"G0": {"mode": "empty_trace"}},
    "bad_spec": {"G0": {"mode": "bad_spec"}},
    "report_short": {"G0": {"mode": "report_short", "rise": 1.0, "held": 2}},
    "missing_lift_last": {"G0": {"rise": 1.0, "held": 2, "drop_lift_last": True}},
}


def load_file(path: str | None) -> None:
    """Merge an extra scenario file (the driver passes --scenario-file to every fake child, N10)."""
    if not path:
        return
    extra = json.loads(Path(path).read_text())
    for name, table in extra.items():
        SCENARIOS.setdefault(name, {}).update(table)


def config(scenario: str, name: str) -> dict:
    sc = SCENARIOS.get(scenario, {})
    cfg = dict(DEFAULT_FAIL)
    cfg.update({k: v for k, v in (sc.get(name) or {}).items()})
    return cfg


def gate_for(scenario: str, call: int = 1) -> dict:
    """The injectable gate answer. ``@gate.fail_after = N`` makes every call after N report torch False."""
    gate = {"nvidia_smi_ok": True, "torch_cuda": True}
    gate.update((SCENARIOS.get(scenario, {}).get("@gate")) or {})
    fail_after = gate.pop("fail_after", None)
    if fail_after is not None and call > int(fail_after):
        gate["torch_cuda"] = False
    return gate


def trial_values(cfg: dict, trial: int, attempts: int) -> dict:
    def pick(key, default):
        value = cfg.get(key, default)
        if isinstance(value, list):
            return value[trial % len(value)]
        return value

    kind = pick("kind", "ok")
    sep = {"penetration": 0.044, "expelled": 0.054, "blocked": 0.051}.get(kind, 0.054)
    disp = 0.03 if kind == "expelled" else 0.001
    slip = 0.02 if kind == "blocked" else 0.0
    return {
        "rise": float(pick("rise", 24.0)),
        "held": trial < int(pick("held", 0)),
        "sep": float(pick("sep", sep)),
        "disp": float(pick("disp", disp)),
        "slip": float(pick("slip", slip)),
    }


# --- trace generation -------------------------------------------------------------------------------------------
def _row(step: int, phase: str, f1: float, f2: float, pick_x: float, pick_y: float, pick_z: float,
         eef_z: float, mid, cfg: dict, touch: bool) -> dict:
    row = {
        "step": step, "phase": phase, "finger_m": [round(f1, 5), round(f2, 5)],
        "eef_z": round(eef_z, 4), "pick_z": round(pick_z, 4),
        "pick_xy": [round(pick_x, 4), round(pick_y, 4)],
        "success": False,
        "pad_w": [[round(mid[0], 4), round(mid[1] + 0.0244, 4), round(mid[2], 4)],
                  [round(mid[0], 4), round(mid[1] - 0.0244, 4), round(mid[2], 4)]],
        "pad_q_xyzw": [list(Q_PITCH), list(Q_PITCH)],
        "eef_quat_xyzw": list(Q_PITCH),
        "arm_joint_tracking_err_rad": {"per_joint_rad": [0.001, 0.002, 0.001, 0.0, 0.001, 0.0],
                                       "max_abs_rad": 0.002},
        "pad_cube_contacts": ({"available": True, "backend": "fake",
                               "total": 2, "pairs": _contact_pairs(pick_z)}
                              if touch else {"available": True, "backend": "fake", "pairs": [], "total": 0}),
        "cube_net_force_w": {"available": True, "attr": "net_forces_w",
                             "force_w": [0.0, 0.0, round(9.81, 3)] if touch else [0.0, 0.0, 0.0]},
        "control_step": step,
    }
    return row


def _contact_pairs(z: float) -> list[dict]:
    pairs = []
    for pad, sign in (("link7", 1.0), ("link8", -1.0)):
        pairs.append({"pad": pad, "count": 1,
                      "points_w": [[round(CUBE[0] + sign * 0.026, 6), round(CUBE[1], 6), round(z, 6)]],
                      "normals_w": [[0.0, 0.0, 1.0]], "force_n": [12.5], "separation_m": [0.0]})
    return pairs


def attempt_rows(values: dict, rigid: bool) -> list[dict]:
    rows: list[dict] = []
    step = 0
    rise = values["rise"] / 1000.0
    held = values["held"]
    closed = values["sep"] / 2.0
    disp = values["disp"]
    slip = values["slip"]
    cube_rise = 0.09 if held else 0.0

    def pad_mid(cube_x, cube_y, cube_z):
        return [cube_x, cube_y, cube_z + PAD_FACE_OFFSET_M]

    for _ in range(3):
        step += 1
        rows.append(_row(step, "settle" if rigid else "above_pick", 0.044, 0.044, CUBE[0], CUBE[1],
                         CUBE[2] + 0.1, 0.43, pad_mid(CUBE[0], CUBE[1], CUBE[2] + 0.1), values, False))
    if not rigid:
        for _ in range(3):
            step += 1
            rows.append(_row(step, "descend_pick", 0.044, 0.044, CUBE[0], CUBE[1], CUBE[2], CUBE[2],
                             pad_mid(CUBE[0], CUBE[1], CUBE[2]), values, False))

    close_rows = 30
    eef_close_end = CUBE[2] + 0.004 + rise
    for i in range(close_rows):
        step += 1
        frac = i / (close_rows - 1)
        # Fingers travel to the close target over the first 18 rows and stop for the last 12 (0.55 s), so the real
        # verdict code can see a BLOCKED stop.
        travel = min(1.0, (i + 1) / 18.0)
        f = 0.044 + (closed - 0.044) * travel
        eef_z = CUBE[2] + 0.004 + rise * frac
        cube_x = CUBE[0] + disp * frac
        rows.append(_row(step, "close", f, f, cube_x, CUBE[1], CUBE[2], eef_z,
                         pad_mid(cube_x, CUBE[1], CUBE[2]), values, touch=(i >= 14)))

    lift_rows = 10
    for i in range(lift_rows):
        step += 1
        frac = (i + 1) / lift_rows
        cube_x = CUBE[0] + disp + slip * frac
        cube_z = CUBE[2] + cube_rise * frac
        eef_z = eef_close_end + 0.10 * frac
        mid = pad_mid(cube_x, CUBE[1], cube_z) if held and slip == 0.0 else [cube_x, CUBE[1], eef_z + PAD_FACE_OFFSET_M]
        rows.append(_row(step, "lift", closed, closed, cube_x, CUBE[1], cube_z, eef_z, mid, values, True))

    top_rows = 24  # 1.2 s at 0.05 s: the HELD stability window
    for _ in range(top_rows):
        step += 1
        cube_x = CUBE[0] + disp + slip
        cube_z = CUBE[2] + cube_rise
        eef_z = eef_close_end + 0.10
        mid = pad_mid(cube_x, CUBE[1], cube_z) if held and slip == 0.0 else [cube_x, CUBE[1], eef_z + PAD_FACE_OFFSET_M]
        rows.append(_row(step, "top" if rigid else "above_place", closed, closed, cube_x, CUBE[1], cube_z,
                         eef_z, mid, values, True))
    return rows


# --- read-back --------------------------------------------------------------------------------------------------
def asset_basename(spec: dict) -> str:
    """The USD basename the request resolves to (q4_physics owns the mapping; a local map is the fallback)."""
    try:
        import q4_physics

        name = q4_physics.requested_asset_basename(spec)
        if name:
            return name
    except Exception:  # noqa: BLE001
        pass
    if spec.get("asset") == "padboxes":
        return "go2_arx5_padboxes10.usd" if float(spec.get("pad_box_thickness_mm", 5.0)) == 10 else "go2_arx5_padboxes.usd"
    return {"patched": "go2_arx5_patched.usd", "shipped": "go2_arx5_shipped.usd"}.get(
        str(spec.get("asset") or "patched"), "go2_arx5_patched.usd")


def observed_doc(spec: dict) -> dict:
    """Echo of what a built env would show for this spec (fake env; the real gate is q4_readback.verify)."""
    edge = 0.04 if spec.get("cube_edge_m") == 0.04 else CUBE_EDGE_M
    thickness = float(spec.get("pad_box_thickness_mm", 5.0)) / 1000.0
    pads = {}
    for link, face in (("link7", -0.021898), ("link8", 0.021898)):
        if spec.get("asset") == "padboxes":
            collider = {
                "path": f"/World/envs/env_0/Robot/link/{link}/colliders/{link}_pad_box", "type": "Cube",
                "approximation": None, "contact_offset": spec.get("contact_offset"),
                "rest_offset": spec.get("rest_offset"),
                "translate": [0.0635, face + math.copysign(thickness / 2.0, face), -0.001057],
                "scale": [0.015, thickness, 0.018328], "active": True, "collision_enabled": True,
            }
        else:
            collider = {
                "path": f"/World/envs/env_0/Robot/link/{link}/colliders/{link}_collision", "type": "Mesh",
                "approximation": "convexHull", "contact_offset": spec.get("contact_offset"),
                "rest_offset": spec.get("rest_offset"), "translate": None, "scale": None,
                "active": True, "collision_enabled": True,
            }
        if spec.get("pad_friction") is not None:
            collider["material"] = {"static_friction": float(spec["pad_friction"]),
                                    "dynamic_friction": float(spec["pad_friction"]),
                                    "combine": spec.get("combine")}
        pads[link] = {"colliders": [collider]}
    arm_scale = float(spec.get("arm_drive_scale") or 1.0) * float(spec.get("rigid_gain_scale") or 1.0)
    drives = {"arx5_gripper": {"stiffness": [spec.get("drive_stiffness", 1000.0)] * 2,
                               "damping": [spec.get("drive_damping", 100.0)] * 2,
                               "effort": [spec.get("drive_effort", 50.0)] * 2}}
    for i, (stiff, damp) in enumerate([(50.0, 3.0), (50.0, 2.0), (80.0, 3.0), (30.0, 3.0),
                                       (30.0, 2.5), (20.0, 1.0)], start=1):
        drives[f"arx5_joint{i}"] = {"stiffness": [stiff * arm_scale], "damping": [damp * arm_scale],
                                    "effort": [20.0]}
    solver = bool(spec.get("solver"))
    asset = asset_basename(spec)
    robot_prim = "/World/envs/env_0/Robot"
    return {"source": "fake", "robot": {"usd_path": asset}, "asset": {"usd_path": asset},
            "collision_offsets_scope": "finger_colliders",
            "robot_other_colliders": [{"path": "/World/envs/env_0/Robot/base_link/colliders/base_collision",
                                       "contact_offset": None, "rest_offset": None},
                                      {"path": "/World/envs/env_0/Robot/leg/colliders/leg_collision",
                                       "contact_offset": None, "rest_offset": None}],
            "pads": pads,
            "cube": {"path": "/World/envs/env_0/dex_cube", "edge_m": edge, "approximation": "convexHull",
                     "kinematic": False, "mass": 0.05,
                     "colliders": [{"path": "/World/envs/env_0/dex_cube/geometry/mesh", "type": "Mesh",
                                    "approximation": "convexHull", "active": True, "collision_enabled": True,
                                    "contact_offset": None, "rest_offset": None, "translate": None,
                                    "scale": None,
                                    "material": ({"static_friction": spec.get("cube_friction"),
                                                  "dynamic_friction": spec.get("cube_friction"),
                                                  "combine": spec.get("combine")}
                                                 if spec.get("cube_friction") is not None else None)}]},
            "drives": drives,
            "sim": {"dt": spec.get("dt", 0.01), "decimation": spec.get("decimation", 5),
                    "solver": {"solver_position_iteration_count": 64 if solver else 4,
                               "solver_velocity_iteration_count": 16 if solver else 0},
                    "articulation_solver": {"solver_position_iteration_count": 64 if solver else 4,
                                            "solver_velocity_iteration_count": 16 if solver else 0},
                    "scene_solver": {"min_position_iteration_count": 64 if solver else 4,
                                     "max_position_iteration_count": 64 if solver else 4,
                                     "min_velocity_iteration_count": 16 if solver else 0,
                                     "max_velocity_iteration_count": 16 if solver else 0},
                    "enable_ccd": bool(spec.get("ccd")), "gpu_dynamics": False,
                    "articulation_selection": "robot", "robot_prim": robot_prim,
                    "articulation_prims": [robot_prim],
                    "robot_articulation_prims": [robot_prim],
                    "other_articulation_prims": ["/World/kitchen/door"]}}


def _physics_module():
    path = HERE / "q4_physics.py"
    if not path.is_file():
        return None
    import importlib.util

    spec = importlib.util.spec_from_file_location("q4_physics", path)
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    except Exception:  # noqa: BLE001
        return None
    return mod if callable(getattr(mod, "verify_physics", None)) else None


def readback_doc(spec: dict, requested: dict, cfg: dict) -> dict:
    observed = observed_doc(requested)
    if cfg.get("mode") == "readback_fail":
        observed["cube"]["edge_m"] = CUBE_EDGE_M
        return {"ok": False, "verify_source": "fake",
                "error": "cube_edge_m: requested 0.04, observed 0.048 (fake read-back failure)",
                "requested": requested, "observed": observed, "checks": [], "failures": ["cube_edge_m"]}
    mod = _physics_module()
    if mod is not None:
        try:
            doc = dict(mod.verify_physics(requested, observed))
            doc["verify_source"] = "q4_physics"
            doc.setdefault("requested", requested)
            doc.setdefault("observed", observed)
            return doc
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "verify_source": "q4_physics", "error": f"{type(exc).__name__}: {exc}",
                    "requested": requested, "observed": observed, "checks": [], "failures": ["verify raised"]}
    return {"ok": True, "verify_source": "fake", "requested": requested, "observed": observed,
            "checks": ["fake env echoes every knob"], "failures": []}


# --- crash / OOM simulation -------------------------------------------------------------------------------------
def _bump(out: Path) -> int:
    path = out / ".fake_launches"
    count = int(path.read_text()) if path.is_file() else 0
    count += 1
    path.write_text(str(count))
    return count


def _write(path: Path, doc) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2) if not isinstance(doc, str) else doc)


def write_artifacts(name: str, spec: dict, attempts: int, out: Path, scenario: str) -> None:
    cfg = config(scenario, name)
    requested = attempts
    if cfg.get("short") or cfg.get("mode") == "timeout_cut":
        attempts = max(1, attempts - 1)  # a run cut short: fewer attempts than requested
    rigid = spec.get("procedure") == "rung1_rigid"
    trace = out / "trace.jsonl"
    trace.parent.mkdir(parents=True, exist_ok=True)
    groups = []
    for trial in range(attempts):
        groups.append(attempt_rows(trial_values(cfg, trial, attempts), rigid))
    if cfg.get("drop_lift_last") and groups:
        groups[-1] = [row for row in groups[-1] if row["phase"] == "close"]
    with trace.open("w") as fh:
        for rows in groups:
            for row in rows:
                fh.write(json.dumps(row) + "\n")

    _write(out / "report.json", {
        "progress": {"attempts": [{"index": i, "status": "done_without_success"} for i in range(attempts)],
                     "recorded": 0},
        "attempts_requested": requested, "attempts_done": attempts,
        "metrics": {"pick_name": "dex_cube", "procedure": spec.get("procedure"),
                    "hold": spec.get("hold"), "rigid": rigid},
        "source": "fake"})
    _write(out / "physics_dump.json", {
        "variant": name, "source": "fake", "num_envs": 1,
        "dt": spec.get("dt", 0.01), "decimation": spec.get("decimation", 5), "control_dt": DT_CONTROL,
        "device": "cuda:0",
        "actuators": {"arx5_gripper": {"stiffness": [spec.get("drive_stiffness", 1000.0)] * 2,
                                       "damping": [spec.get("drive_damping", 100.0)] * 2,
                                       "effort_limit": [spec.get("drive_effort", 50.0)] * 2}},
        "contact_sensor": "bodies=dex_cube", "applied": spec, "scene_keys": ["dex_cube", "robot"]})

    requested = dict(spec)
    _write(out / "readback.json", readback_doc(spec, requested, cfg))

    with trace.open() as src, (out / "contact_normals.jsonl").open("w") as contacts, \
            (out / "arm_error.jsonl").open("w") as errors:
        for line in src:
            row = json.loads(line)
            if row["pad_cube_contacts"].get("total"):
                contacts.write(json.dumps({"step": row["step"], "phase": row["phase"],
                                           "pad_cube_contacts": row["pad_cube_contacts"],
                                           "cube_net_force": row["cube_net_force_w"]}) + "\n")
            errors.write(json.dumps({"step": row["step"], "phase": row["phase"],
                                     "max_abs_rad": 0.002,
                                     "action_norm": 0.001 if row["phase"] in ("settle", "hold") else 0.05}) + "\n")

    stills = out / "stills"
    if spec.get("stills", True) and cfg.get("stills", "ok") != "oom":
        stills.mkdir(parents=True, exist_ok=True)
        for trial in range(attempts):
            for label in ("pregrasp", "close_end", "lift_top"):
                (stills / f"attempt_{trial:02d}_{label}.png").write_bytes(PNG_1X1)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--spec-json", default="{}")
    ap.add_argument("--attempts", type=int, default=3)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--scenario", default="default")
    ap.add_argument("--scenario-file", default="")
    args = ap.parse_args(argv)
    load_file(args.scenario_file)
    spec = json.loads(args.spec_json or "{}")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg = config(args.scenario, args.variant)
    launch = _bump(out)
    mode = cfg.get("mode")

    if mode == "crash_x3" or (mode == "crash_once" and launch == 1):
        print("a crash has occurred: appState='startup', blas_thread_shutdown_ -> __libc_fork", flush=True)
        return 139
    if mode == "cuda_once" and launch == 1:
        print("RuntimeError: No CUDA GPUs are available", flush=True)
        return 1
    if mode == "stills_oom_early" and launch == 1 and spec.get("stills", True):
        print("ERROR_OUT_OF_DEVICE_MEMORY vkAllocateMemory failed before the trace was written", flush=True)
        return 4
    if mode == "crash_after_refusal":
        _write(out / "readback.json", {"ok": False, "not_run": True,
                                       "reason": "NOT SUPPORTED: mount_z_m=0.0 (fake refusal before a crash)"})
        print("a crash has occurred: appState='startup', blk=0", flush=True)
        return 139
    if mode == "bad_spec":
        _write(out / "readback.json", {"ok": False, "not_run": True,
                                       "reason": "BAD SPEC: hold='nope' is not one of ('as_run', 'zero_delta')"})
        print("[q4fake] BAD SPEC refusal", flush=True)
        return 2
    if mode == "not_supported":
        _write(out / "readback.json", {"ok": False, "not_run": True,
                                       "error": "NOT SUPPORTED: absolute-mode IK is not exposed by this action config",
                                       "verify_source": "fake"})
        _write(out / "report.json", {"progress": {"attempts": [], "recorded": 0}, "not_run": True})
        return 3

    write_artifacts(args.variant, spec, args.attempts, out, args.scenario)
    if mode == "report_short":
        report = json.loads((out / "report.json").read_text())
        report["attempts_done"] = max(0, int(report.get("attempts_requested") or args.attempts) - 1)
        _write(out / "report.json", report)
        print("[q4fake] report claims one attempt fewer than the trace", flush=True)
    if mode == "timeout":
        print("driver timeout: the run was cut at the launch timeout", flush=True)
        return 124
    if mode == "timeout_cut":
        print("driver timeout: the run was cut before all attempts were written", flush=True)
        return 124
    if mode == "empty_trace":
        (out / "trace.jsonl").write_text("")
        _write(out / "report.json", {"status": "not_run", "attempts_requested": args.attempts,
                                     "attempts_done": 0,
                                     "reason": "mount_z=0.0 refused: the fixed arm_mount_joint is baked at 0.07"})
        print("[q4fake] empty trace with a runner not_run reason", flush=True)
        return 0
    if cfg.get("stills") == "oom" and spec.get("stills", True):
        print("ERROR_OUT_OF_DEVICE_MEMORY vkAllocateMemory failed (stills)", flush=True)
        return 4
    if mode == "readback_fail":
        print("read-back NOT OK: cube_edge_m", flush=True)
        return 3
    print(f"[q4fake] {args.variant} scenario={args.scenario} attempts={args.attempts} done", flush=True)
    return 0


# --- prediction (dry-run only) ----------------------------------------------------------------------------------
def predicted_trials(scenario: str, name: str, attempts: int) -> list[dict]:
    """The trial metrics this scenario would produce, without writing anything (used by --mode dry-run)."""
    cfg = config(scenario, name)
    out = []
    kind = cfg.get("kind", "ok")
    kind_tag = {"penetration": "PENETRATION", "expelled": "EXPELLED", "blocked": "BLOCKED"}.get(kind)
    for trial in range(attempts):
        values = trial_values(cfg, trial, attempts)
        tags = ["HELD"] if values["held"] else []
        if not values["held"] and kind_tag:
            tags.append(kind_tag)  # mirror what verdicts.trial_tags derives from the same geometry
        out.append({"trial": trial, "rise_mm": values["rise"], "held": values["held"],
                    "tags": tags, "sep_end_m": values["sep"], "cube_disp_m": values["disp"],
                    "cube_slip_m": values["slip"]})
    return out


if __name__ == "__main__":
    raise SystemExit(main())
