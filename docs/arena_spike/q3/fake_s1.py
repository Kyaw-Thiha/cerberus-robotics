"""Fake S1 environment for the CPU gate (Track Q3 Stage 0e).

Produces trial dicts in exactly the schema `s1_harness.py` writes, so the driver's real result writer, the real
verdict logic and the real upload path all run without Isaac. The numbers are synthetic and labelled
``"source": "fake"`` in every result document; this module is never imported on the box in real mode.

Scenario encoded here (the one the CPU geometry predicts):
  * the convex-hull fingers (V0..V8) close on a slanted face and pass the cube: PENETRATION in most trials;
  * the explicit pad boxes grip and lift: HELD in 3/3 for padboxes_V0/V8.
That drives the real branch rule S1 -> s1b -> stage3 and exercises every writer on the way.
"""

from __future__ import annotations

CUBE_WIDTH_M = 0.052


def _trial(variant: str, index: int, *, held: bool, penetration: bool) -> dict:
    if held:
        close = {
            "sep_end_m": CUBE_WIDTH_M,
            "stopped_s": 1.2,
            "at_limit": False,
            "cube_disp_m": 0.002,
            "finger_travel_m": {"joint7": 0.026, "joint8": 0.026},
            "force_filtered_n": {"joint7": 6.1, "joint8": 5.8},
            "force_raw_n": {"link7": 7.0, "link8": 6.5},
            "pads_in_sensor": True,
            "sensor_configured": True,
            "pads_with_contact": 2,
        }
        lift = {"cube_z_rise_m": 0.092, "pad_mid_dist_top_m": 0.004, "stable_s": 1.0}
    elif penetration:
        close = {
            "sep_end_m": 0.030,
            "stopped_s": 0.0,
            "at_limit": False,
            "cube_disp_m": 0.004,
            "finger_travel_m": {"joint7": 0.014, "joint8": 0.014},
            "force_filtered_n": {"joint7": 0.3, "joint8": 0.2},
            "force_raw_n": {"link7": 0.4, "link8": 0.3},
            "pads_in_sensor": True,
            "sensor_configured": True,
            "pads_with_contact": 0,
        }
        lift = {"cube_z_rise_m": 0.0, "pad_mid_dist_top_m": 0.06, "stable_s": 0.0}
    else:
        close = {
            "sep_end_m": CUBE_WIDTH_M + 0.001,
            "stopped_s": 1.0,
            "at_limit": False,
            "cube_disp_m": 0.001,
            "finger_travel_m": {"joint7": 0.026, "joint8": 0.026},
            "force_filtered_n": {"joint7": 0.5, "joint8": 0.4},
            "force_raw_n": {"link7": 0.5, "link8": 0.5},
            "pads_in_sensor": True,
            "sensor_configured": True,
            "pads_with_contact": 0,
        }
        lift = {"cube_z_rise_m": 0.0, "pad_mid_dist_top_m": 0.02, "stable_s": 0.0}
    return {
        "variant": variant,
        "trial": index,
        "source": "fake",
        "cube_width_m": CUBE_WIDTH_M,
        "close": close,
        "lift": lift,
        "phases": ["settle", "hold", "close", "lift", "top"],
    }


def physics_dump(spec: dict) -> dict:
    return {
        "source": "fake",
        "gravity": [0.0, 0.0, 0.0],
        "dt": spec.get("dt", 0.01),
        "decimation": spec.get("decimation", 5),
        "robot_gravity_disabled": True,
        "close_ramp_steps": spec.get("close_ramp_steps", 0),
        "ccd": spec.get("ccd", False),
        "solver": bool(spec.get("solver", False)),
        "asset": spec.get("asset", "patched"),
        "cube": {"edge_m": CUBE_WIDTH_M, "mass_kg": 0.05},
    }


def run_group(names: list[str], specs: dict[str, dict], trials: int) -> dict:
    out = {}
    for name in names:
        spec = specs.get(name, {})
        padboxes = spec.get("asset") == "padboxes"
        rows = [_trial(name, i, held=padboxes, penetration=not padboxes) for i in range(trials)]
        out[name] = {
            "variant": name,
            "spec": spec,
            "trials": rows,
            "physics_dump": physics_dump(spec),
            "error": None,
        }
    return out
