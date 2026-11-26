"""The standing-share audit must name the cause, not just the share.

Session 9's tour was refused for standing 57 % of the time with no explanation in the report. These synthetic logs
carry a known cause per segment, so the attribution is pinned: a stop dwell, a robot pushing a wall, a clearance cap,
and plain walking.
"""

from __future__ import annotations

import numpy as np
import standing_audit

DT = 0.02
FPS = 1.0 / DT


def segment(steps: int, *, speed: float, command: float, dwell: bool = False, **extra) -> dict:
    n = steps
    t = np.arange(n) * DT
    x = speed * t
    pose = np.zeros((n, 7), dtype=np.float64)
    pose[:, 0] = x
    pose[:, 1] = 1.0
    pose[:, 6] = 1.0
    log = {
        "t": t,
        "pose_xyzw": pose,
        "cmd": np.stack([np.full(n, command), np.zeros(n), np.zeros(n)], axis=1),
        "goal_xy": np.tile(np.array([100.0, 1.0]), (n, 1)),
        "dwell": np.full(n, dwell, dtype=bool),
    }
    for key, value in extra.items():
        log[key] = np.full(n, value)
    return log


def concat(parts: list[dict]) -> dict:
    """Concatenate segments on one clock: each part starts where the previous one ended."""
    out: dict = {}
    t_offset = 0.0
    for part in parts:
        for key, value in part.items():
            values = np.asarray(value).copy()
            if key == "t":
                values = values + t_offset
                t_offset = float(values[-1]) + DT
            out.setdefault(key, []).append(values)
    return {key: np.concatenate(values) for key, values in out.items()}


def test_a_dwell_and_a_stuck_robot_are_attributed_separately():
    dwell = segment(int(6 * FPS), speed=0.0, command=0.0, dwell=True)
    stuck = segment(int(6 * FPS), speed=0.0, command=0.5)
    walking = segment(int(6 * FPS), speed=0.5, command=0.5)
    # keep the walking segment moving forward from where the standing one left it
    log = concat([dwell, stuck, walking])
    report = standing_audit.attribute(log)
    assert report["stationary_fraction"] > 0.4, report
    assert report["causes_by_steps"].get("stop dwell", 0) > 0
    assert report["causes_by_steps"].get("stuck", 0) > 0
    assert "curvature cap" not in report["causes_by_steps"]
    # the dwell runs straight into the stuck segment (the robot never moves), so it is one window; its dominant
    # cause is the stuck one, which is exactly the distinction the tool exists to make
    assert len(report["windows"]) == 1, report["windows"]
    window = report["windows"][0]
    assert window["dominant_cause"] == "stuck"
    assert set(window["causes"]) >= {"stop dwell", "stuck"}


def test_the_binding_cap_is_named():
    row = {"vx": 0.5, "cap_m_s": 0.4, "cap_clearance_cap": 0.4, "cap_curvature_cap": 0.8}
    assert standing_audit.classify_step(row, speed=0.2, dist_goal=5.0) == "clearance cap"
    row = {"vx": 0.5, "cap_m_s": 0.3, "cap_clearance_cap": 0.6, "cap_curvature_cap": 0.3}
    assert standing_audit.classify_step(row, speed=0.2, dist_goal=5.0) == "curvature cap"
    assert standing_audit.classify_step({"vx": 0.05}, speed=0.05, dist_goal=0.5) == "goal approach"
    assert standing_audit.classify_step({"vx": 0.05}, speed=0.05, dist_goal=9.0) == "slow command"
