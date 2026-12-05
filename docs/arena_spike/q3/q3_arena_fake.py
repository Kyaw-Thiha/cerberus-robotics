"""Synthetic traces for the Arena-path driver gate (no Isaac). Never imported in real mode.

Scenario: the convex-hull fingers (V0/P3/P4) close past a cube that barely moves; the flat pad boxes (P1/P2) close on
it and lift it. Rows use the recorder's `_trace_row` schema, so `parse_trace`, the tags, the writers and the upload run
exactly as they will on the box.
"""

from __future__ import annotations

import json
from pathlib import Path

CUBE = (0.40, 0.0, 0.326)
Q_PITCH = (0.0, 0.7071068, 0.0, 0.7071068)  # 90 deg about +y in xyzw (Lab 3.0 storage)
APPROACH = (0.0, 0.0, -1.0)
PAD_OFFSET = 0.0636


def _row(step, phase, f1, f2, pick_z, eef_z, success=False, lift=0.0, commanded=0.0):
    # pad mid = cube + pad-face offset + commanded offset (so achieved == commanded in the fake)
    mid = [CUBE[0], CUBE[1], CUBE[2] + PAD_OFFSET + lift + commanded]
    return {
        "step": step, "phase": phase, "finger_m": [round(f1, 5), round(f2, 5)],
        "eef_z": round(eef_z, 4), "pick_z": round(pick_z, 4),
        "pick_xy": [round(CUBE[0], 4), round(CUBE[1], 4)], "success": bool(success),
        "pad_w": [[round(mid[0], 4), round(mid[1] + 0.0244, 4), round(mid[2], 4)],
                  [round(mid[0], 4), round(mid[1] - 0.0244, 4), round(mid[2], 4)]],
        "pad_q_wxyz": [[1, 0, 0, 0], [1, 0, 0, 0]],
        "eef_quat_wxyz": list(Q_PITCH),
    }


def _attempt(held: bool, commanded: float = 0.0):
    rows = []
    step = 0
    for _ in range(3):
        step += 1
        rows.append(_row(step, "above_pick", 0.044, 0.044, CUBE[2] + 0.1, 0.43, commanded=commanded))
    for _ in range(3):
        step += 1
        rows.append(_row(step, "descend_pick", 0.044, 0.044, CUBE[2], CUBE[2], commanded=commanded))
    closed = 0.052 if held else 0.030
    for i in range(20):
        step += 1
        frac = min(1.0, (i + 1) / 8.0)
        f = 0.044 + (closed / 2.0 - 0.044) * frac
        rows.append(_row(step, "close", f, f, CUBE[2], CUBE[2] + 0.004, commanded=commanded))
    rise = 0.09 if held else 0.0
    for i in range(10):
        step += 1
        z = CUBE[2] + rise * (i + 1) / 10.0
        rows.append(_row(step, "lift", closed / 2.0, closed / 2.0, z,
                         0.33 + rise * (i + 1) / 10.0, held, lift=rise * (i + 1) / 10.0,
                         commanded=commanded))
    for _ in range(24):  # >= 1 s at the top so the stability window is real
        step += 1
        rows.append(_row(step, "above_place", closed / 2.0, closed / 2.0, CUBE[2] + rise, 0.43, held,
                         lift=rise, commanded=commanded))
    return rows


def write(name: str, spec: dict, attempts: int, trace: Path, dump: Path) -> None:
    held = bool(spec.get("asset") == "padboxes")
    trace.parent.mkdir(parents=True, exist_ok=True)
    commanded = float(spec.get("grasp_z_offset", 0.0))
    with trace.open("w") as fh:
        for _ in range(attempts):
            for row in _attempt(held, commanded):
                fh.write(json.dumps(row) + "\n")
    (trace.parent / "readback.json").write_text(json.dumps({
        "ok": True, "variant": name, "requested": spec,
        "checks": [{"check": "asset", "ok": True}], "observed": {"source": "fake"},
    }, indent=2))
    dump.parent.mkdir(parents=True, exist_ok=True)
    dump.write_text(json.dumps({
        "variant": name, "source": "fake", "num_envs": 1, "dt": 0.01, "decimation": 5,
        "control_dt": 0.05, "device": "cuda:0",
        "actuators": {"arx5_gripper": {"stiffness": spec.get("drive_stiffness", 1.0e3),
                                       "damping": spec.get("drive_damping", 1.0e2),
                                       "effort_limit": spec.get("drive_effort", 50.0)}},
        "contact_sensor": "absent", "applied": spec,
    }, indent=2))
