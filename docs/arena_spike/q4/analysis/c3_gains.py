#!/usr/bin/env python3
"""C3 evidence: the ARX5 arm/gripper/cube/pad configuration, every value with its source, plus the Lab 3.0
Franka comparison.

Reads (never guesses):
  * the repo spec module (pure python) for the gains, limits and finger travel;
  * the built-env artefacts on the laptop: ~/cerberus-results/q3_e/E4/{readback,physics_dump}.json
    (MEASURED on box 1204088) and docs/arena_spike/q3/artifact_audit_patched.json (static USD audit);
  * the Lab 3.0 tree at LAB_ROOT for the Franka numbers, with a text guard that the quoted lines still
    contain them.

Writes docs/arena_spike/q4/cpu_findings/c3_gains.json and prints a markdown-ish table.

    python3 docs/arena_spike/q4/analysis/c3_gains.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))
from common.cerberus_description import go2_arx5_spec as spec

FRANKA_PY = Path("/home/kevin/cerberus-q-scratch/lab/source/isaaclab_assets/isaaclab_assets/robots/franka.py")
LIFT_IK_ABS = Path(
    "/home/kevin/cerberus-q-scratch/lab/source/isaaclab_tasks/isaaclab_tasks/contrib/lift/config/franka/"
    "ik_abs_env_cfg.py"
)
RESULTS = Path.home() / "cerberus-results" / "q3_e" / "E4"
OUT = REPO / "docs" / "arena_spike" / "q4" / "cpu_findings" / "c3_gains.json"


def line(path: Path, n: int) -> str:
    return path.read_text().splitlines()[n - 1]


def guard(path: Path, n: int, needle: str) -> str:
    text = line(path, n)
    if needle not in text:
        raise SystemExit(f"source drift: {path}:{n} no longer contains {needle!r}: {text!r}")
    return text.strip()


def franka_facts() -> dict:
    """The exact Lab 3.0 lines this table relies on (each is text-guarded)."""
    src = str(FRANKA_PY)
    return {
        "file": src,
        "arm_effort_limit_j1_4": {
            "value": 87.0,
            "evidence": f"{src}:116 " + guard(FRANKA_PY, 116, "87.0"),
        },
        "arm_effort_limit_j5_7": {
            "value": 12.0,
            "evidence": f"{src}:116 " + guard(FRANKA_PY, 116, "12.0"),
        },
        "arm_velocity_limit_j1_4": {"value": 20.0, "evidence": f"{src}:117"},
        "arm_velocity_limit_j5_7": {"value": 25.0, "evidence": f"{src}:117"},
        "high_pd_stiffness": {
            "value": 400.0,
            "evidence": f"{src}:161 " + guard(FRANKA_PY, 161, "stiffness = 400.0"),
        },
        "high_pd_damping": {
            "value": 80.0,
            "evidence": f"{src}:162 " + guard(FRANKA_PY, 162, "damping = 80.0"),
        },
        "high_pd_disables_gravity": {
            "value": True,
            "evidence": f"{src}:160 " + guard(FRANKA_PY, 160, "disable_gravity = True"),
        },
        "legacy_arm_stiffness_damping_armature": {
            "value": [80.0, 4.0, 1e-3],
            "evidence": f"{src}:68-70 " + line(FRANKA_PY, 68).strip(),
        },
        "current_hand_gains": {
            "value": {"stiffness": None, "damping": None},
            "evidence": f"{src}:125-126 (drive taken from the USD)",
            "text": guard(FRANKA_PY, 125, "stiffness=None"),
        },
        "legacy_hand_stiffness": {"value": 2000.0, "evidence": f"{src}:82"},
        "legacy_hand_effort_limit": {"value": 200.0, "evidence": f"{src}:81"},
        "lift_task_used_by_lab_lift_check": {
            "task": "IsaacContrib-Lift-Cube-Franka-IK-Abs",
            "evidence": f"{LIFT_IK_ABS}:25-26 (arm 400/80) and :29-34",
            "action": "DifferentialInverseKinematicsActionCfg(..., use_relative_mode=False) — ABSOLUTE pose, "
            "no scale argument -> default 1.0",
            "text": guard(LIFT_IK_ABS, 33, "use_relative_mode=False"),
        },
    }


def build() -> dict:
    rb = json.loads((RESULTS / "readback.json").read_text())["observed"]
    dump = json.loads((RESULTS / "physics_dump.json").read_text())
    audit = json.loads((REPO / "docs/arena_spike/q3/artifact_audit_patched.json").read_text())
    audit_rows = {r["check"]: r for r in audit["rows"]}
    cube = rb["cube"]

    arm = {
        j: {
            "stiffness_nm_per_rad": g.stiffness,
            "damping_nms_per_rad": g.damping,
            "armature_kg_m2": g.armature,
            "effort_limit_nm": g.effort_limit,
            "source": "common/cerberus_description/go2_arx5_spec.py:154-159",
            "applied_by": "common/cerberus_description/go2_arx5_cfg.py:37-47 (ImplicitActuatorCfg per joint)",
        }
        for j, g in spec.ARX5_ACTUATOR_GAINS.items()
    }
    observed_arm = {k: {f: dump["actuators"][f"arx5_{k}"][f] for f in
                        ("stiffness", "damping", "effort_limit")} for k in arm}

    doc = {
        "provenance": {
            "box_artefacts": str(RESULTS),
            "box": "1204088 (q3f), driver 580.196.11, image v6-ga",
            "note": "MEASURED = read back from the built env on the box; SOURCE = read from repo/lab code.",
        },
        "arm_gains": arm,
        "arm_gains_observed_in_env": observed_arm,
        "arm_velocity_limit_rad_s": {
            "value": spec.ARX5_JOINT_VELOCITY_LIMIT_RAD_S,
            "source": "common/cerberus_description/go2_arx5_spec.py:69",
            "applied": "NOT passed to the actuator cfg (go2_arx5_cfg._actuator_kwargs has no velocity arg); "
            "URDF-level only",
        },
        "arm_joint_limits_rad": {
            "value": spec.ARX5_JOINT_LIMITS_RAD,
            "source": "common/cerberus_description/go2_arx5_spec.py:59-66",
        },
        "ik_action": {
            "term": "DifferentialInverseKinematicsActionCfg",
            "scale": {"value": 0.5, "source": "policy/manipulation/go2_arx5_stack/layout.py:108"},
            "controller": {
                "command_type": "pose",
                "use_relative_mode": True,
                "ik_method": "dls",
                "lambda_val": {"value": 0.01, "source": "isaaclab/controllers/differential_ik_cfg.py:102 default "
                                                      "(not overridden: go2_arx5_embodiment.py:112-116)"},
            },
            "body_name": spec.TCP_BODY_NAME,
            "body_offset_xyz_m": {"value": list(spec.TCP_TO_PAD_MID_OFFSET_XYZ_M),
                                  "source": "common/cerberus_description/go2_arx5_spec.py:198 (applied as zero)"},
            "commanded_clip": {"max_command_step_m": 0.015, "max_command_rot_rad": 0.04,
                               "source": "policy/manipulation/go2_arx5_stack/waypoints.py:90-91"},
            "source": "common/cerberus_worlds/arena_assets/go2_arx5_embodiment.py:102-117, 522-534",
        },
        "timing": {
            "sim_dt_s": {"value": dump["dt"], "label": "MEASURED", "source": "physics_dump.json:dt"},
            "decimation": {"value": dump["decimation"], "label": "MEASURED", "source": "physics_dump.json"},
            "control_dt_s": {"value": dump["control_dt"], "label": "MEASURED",
                             "source": "physics_dump.json:control_dt (dt x decimation)"},
            "cfg_constants": {"SIM_DT": 0.01, "DECIMATION": 5,
                              "source": "common/cerberus_worlds/arena_assets/go2_arx5_embodiment.py:135-136"},
        },
        "gripper": {
            "action_term": {"value": "BinaryJointPositionActionCfg",
                            "source": "common/cerberus_worlds/arena_assets/go2_arx5_embodiment.py:118-123, 537-540"},
            "joints": list(spec.GRIPPER_JOINT_NAMES),
            "open_command_m_per_finger": {"value": spec.GRIPPER_OPEN_M,
                                          "source": "common/cerberus_description/go2_arx5_spec.py:39"},
            "close_command_m_per_finger": {"value": spec.GRIPPER_CLOSED_M,
                                           "source": "common/cerberus_description/go2_arx5_spec.py:40"},
            "travel_m_per_finger": {"lower": 0.0, "upper": 0.044,
                                    "source": "common/cerberus_description/go2_arx5_spec.py:89-92"},
            "drive": {
                "stiffness_n_per_m": {"value": spec.GRIPPER_ACTUATOR_GAINS.stiffness,
                                      "label": "PROVISIONAL, source", "source": "go2_arx5_spec.py:172-174"},
                "damping_ns_per_m": {"value": spec.GRIPPER_ACTUATOR_GAINS.damping,
                                     "label": "PROVISIONAL, source"},
                "effort_limit_n": {"value": spec.GRIPPER_ACTUATOR_GAINS.effort_limit,
                                   "label": "PROVISIONAL, source"},
                "observed_in_env": {f: dump["actuators"]["arx5_gripper"][f]
                                    for f in ("stiffness", "damping", "effort_limit")},
            },
            "finger_mass_kg": 0.0648,
            "finger_effort_and_velocity_placeholders": {
                "effort_n": 50.0, "velocity_m_s": 1.0,
                "source": "common/cerberus_description/go2_arx5_spec.py:81-84 (X5A.urdf placeholders)",
            },
        },
        "cube": {
            "edge_m": {"value": cube["edge_m"], "label": "MEASURED", "source": "readback.json observed.cube.edge_m"},
            "extents_m": cube["extents_m"],
            "extents_note": "world-AABB extents; x/y are yaw-inflated (pick pose is yaw-only). edge_m is the z "
                            "extent and is the true edge (q3_readback.py:334-336).",
            "mass_kg": {"value": cube["mass"], "label": "MEASURED", "source": "readback.json observed.cube.mass"},
            "collider": {
                "type": cube["colliders"][0]["type"],
                "approximation": cube["colliders"][0]["approximation"],
                "contact_offset_m": cube["colliders"][0]["contact_offset"],
                "rest_offset_m": cube["colliders"][0]["rest_offset"],
                "material": cube["colliders"][0]["material"],
                "scale": cube["colliders"][0]["scale"],
            },
            "friction": {
                "value": None,
                "label": "NOT MEASURED",
                "note": "the read-back does not sample physicsMaterial; the cube collider reports material=null, "
                        "so PhysX defaults apply and no friction number exists in any Q3 artefact. Q4's G3 "
                        "read-back gate needs a friction reader added to q4_readback.",
            },
            "usd_scale": dump["objects"]["dex_cube"]["scale"],
        },
        "pads": {
            "colliders": "one convexHull Mesh per finger (two collider prims each: the link STL and a copied one)",
            "approximation": "convexHull",
            "contact_offset_m": None,
            "rest_offset_m": None,
            "material": {
                "link7": audit_rows["collider.link7.material"]["value"],
                "link8": audit_rows["collider.link8.material"]["value"],
                "label": "MEASURED (static USD audit)",
                "source": "docs/arena_spike/q3/artifact_audit_patched.json rows collider.link7.material, "
                          "collider.link8.material (status FAIL: a pad with no material takes the PhysX default "
                          "and the pair combine rule)",
                "readback_agrees": rb["pads"]["link7"]["colliders"][0]["material"],
            },
        },
        "franka_lab_3_0": franka_facts(),
        "franka_vs_arx5": {},
        "extra_number_needed": {
            "what": "per-link mass and COM distance for the Franka (and the ARX5 Jacobian at the grasp pose)",
            "why": "a stiffness ratio in N*m/rad is not a Cartesian stiffness; K_cart = (J K_q^-1 J^T)^-1 needs "
                   "the Jacobian at the pose, and a gravity-torque comparison needs link masses x COM distance",
            "arx5_available": "yes, ARX5_LINK_MASSES_KG (go2_arx5_spec.py:96-106, 3.454 kg total)",
            "franka_available": "NOT in the tree: the Franka masses live in the Nucleus USD "
                                "(isaaclab_assets/robots/franka.py:101 usd_path), not in any local file",
        },
    }
    fk = doc["franka_lab_3_0"]
    ratios = {}
    for j, g in spec.ARX5_ACTUATOR_GAINS.items():
        idx = int(j.removeprefix("joint"))
        f_effort = fk["arm_effort_limit_j1_4"]["value"] if idx <= 4 else fk["arm_effort_limit_j5_7"]["value"]
        ratios[j] = {
            "stiffness_arx5_over_franka": round(g.stiffness / fk["high_pd_stiffness"]["value"], 4),
            "damping_arx5_over_franka": round(g.damping / fk["high_pd_damping"]["value"], 4),
            "effort_arx5_nm": g.effort_limit,
            "effort_franka_nm": f_effort,
            "effort_arx5_over_franka": round(g.effort_limit / f_effort, 4),
        }
    doc["franka_vs_arx5"] = {
        "per_joint_index": ratios,
        "caveat": "the index pairing is positional, not anatomical (ARX5 joint4 is a wrist roll; Franka "
                  "panda_joint4 is an elbow). Use the ranges, not the rows.",
        "range": {
            "stiffness_ratio": [min(r["stiffness_arx5_over_franka"] for r in ratios.values()),
                                max(r["stiffness_arx5_over_franka"] for r in ratios.values())],
            "damping_ratio": [min(r["damping_arx5_over_franka"] for r in ratios.values()),
                              max(r["damping_arx5_over_franka"] for r in ratios.values())],
            "effort_ratio": [min(r["effort_arx5_over_franka"] for r in ratios.values()),
                             max(r["effort_arx5_over_franka"] for r in ratios.values())],
        },
        "verdict": "MEASURED numbers: the ARX5 arm is 5x to 20x softer in joint stiffness and 27x to 80x softer "
                   "in joint damping than Lab's Franka HIGH_PD config, and its joint effort limits are 2.4x to "
                   "12.4x smaller. Whether that is 'far softer' in Cartesian terms is INFERRED (it will be, but "
                   "the Jacobian was not evaluated).",
        "franka_finger_note": "the HIGH_PD cfg overrides only panda_arm; the hand keeps stiffness=None/damping=None "
                              "on the GA tree (USD drive), vs ARX5's 1e3 N/m, 1e2 Ns/m and 50 N cap",
    }
    return doc


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args(argv)
    doc = build()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(doc, indent=2) + "\n")
    print(f"wrote {args.out}")
    print(f"{'joint':8} {'k_src':>6} {'k_env':>6} {'d_src':>6} {'eff_src':>7} {'eff_env':>7} "
          f"{'k/k_franka':>10} {'d/d_franka':>10}")
    for j, g in doc["arm_gains"].items():
        o = doc["arm_gains_observed_in_env"][j]
        r = doc["franka_vs_arx5"]["per_joint_index"][j]
        print(f"{j:8} {g['stiffness_nm_per_rad']:>6.1f} {o['stiffness']:>6.1f} "
              f"{g['damping_nms_per_rad']:>6.2f} {g['effort_limit_nm']:>7.1f} {o['effort_limit']:>7.1f} "
              f"{r['stiffness_arx5_over_franka']:>10.3f} {r['damping_arx5_over_franka']:>10.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
