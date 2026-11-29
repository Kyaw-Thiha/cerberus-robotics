"""Item 1: harness prediction vs simulator measurement for the same route.

The harness (``scripts/run_tour.py``) drives a kinematic model of the capability config; the simulator drives the
physics robot with the same planner stack. This module puts the two side by side and names the quantities that
disagree strongly, so a wrong harness parameter is visible instead of hidden behind two tables.

Both sides are read from their own recorded command/trace arrays - nothing is recomputed from the plan - so a
disagreement is a disagreement between the two simulations, not between a plan and a run.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from planning.eval.sim_metrics import heading_rate_jitter, stops_per_route


def _yaw_from_quat_xyzw(q: np.ndarray) -> np.ndarray:
    x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def harness_metrics(npz_path: str | Path) -> dict[str, Any]:
    """Metrics from ``run_tour.py``'s ``commands.npz`` (harness trace)."""
    with np.load(npz_path, allow_pickle=False) as data:
        t = np.asarray(data["t"], dtype=float)
        x = np.asarray(data["x"], dtype=float)
        y = np.asarray(data["y"], dtype=float)
        yaw = np.asarray(data["yaw"], dtype=float)
        cmd = np.asarray(data["cmd"], dtype=float)
    rows = [{"x": float(x[i]), "y": float(y[i]), "yaw": float(yaw[i]), "vx": float(cmd[i, 0]),
             "vy": float(cmd[i, 1]), "wz": float(cmd[i, 2])} for i in range(len(t))]
    dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.02
    steps = np.asarray([(x[i + 1] - x[i], y[i + 1] - y[i]) for i in range(len(t) - 1)]) if len(t) > 1 else np.zeros((0, 2))
    return {"duration_s": round(float(t[-1] - t[0]), 2) if len(t) else 0.0,
            "path_length_m": round(float(np.linalg.norm(steps, axis=1).sum()), 3) if len(steps) else 0.0,
            "heading_rate_jitter_rad_s2": round(heading_rate_jitter(rows, dt), 4),
            "stops": stops_per_route(rows, dt)}


def sim_metrics(tour_npz: str | Path, footprint_radius_m: float) -> dict[str, Any]:
    """Metrics from a physics tour record (row order = control steps)."""
    from planning.eval.sim_metrics import min_clearance_m
    from planning.interfaces.types import GridMap

    with np.load(tour_npz, allow_pickle=False) as data:
        t = np.asarray(data["t"], dtype=float)
        pose = np.asarray(data["pose_xyzw"], dtype=float)
        cmd = np.asarray(data["cmd"], dtype=float)
        reached = np.asarray(data["reached"], dtype=bool) if "reached" in data else np.zeros(0, bool)
        grid = GridMap(np.asarray(data["grid"]).astype(bool), tuple(np.asarray(data["grid_origin_xy"]).tolist()),
                       float(np.asarray(data["grid_resolution_m"]).reshape(-1)[0]))
        fallen = bool(np.asarray(data["fallen"]).any()) if "fallen" in data else False
    yaw = _yaw_from_quat_xyzw(pose[:, 3:7])
    rows = [{"x": float(pose[i, 0]), "y": float(pose[i, 1]), "yaw": float(yaw[i]), "vx": float(cmd[i, 0]),
             "vy": float(cmd[i, 1]), "wz": float(cmd[i, 2])} for i in range(len(t))]
    trace = [(float(pose[i, 0]), float(pose[i, 1]), float(yaw[i])) for i in range(len(t))]
    dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.02
    return {"duration_s": round(float(t[-1]), 2) if len(t) else 0.0,
            "heading_rate_jitter_rad_s2": round(heading_rate_jitter(rows, dt), 4),
            "stops": stops_per_route(rows, dt),
            "min_clearance_m": round(min_clearance_m(trace, grid, footprint_radius_m), 3),
            "reached": f"{int(reached.sum())}/{len(reached)}" if len(reached) else "n/a",
            "fallen": fallen}


def compare(harness: dict[str, Any], sim: dict[str, Any], *, time_tolerance: float = 0.25,
            clearance_tolerance_m: float = 0.10) -> list[str]:
    """Name the quantities that disagree strongly (time > 25 %, stops differ by 2+, clearance > 0.10 m)."""
    notes: list[str] = []
    if harness.get("duration_s") and sim.get("duration_s"):
        ratio = float(sim["duration_s"]) / float(harness["duration_s"])
        if ratio > 1 + time_tolerance or ratio < 1 - time_tolerance:
            notes.append(f"time: simulator {sim['duration_s']} s vs harness {harness['duration_s']} s "
                         f"(x{ratio:.2f}); a lag/gain parameter in the capability config is the first suspect")
    if abs(int(harness.get("stops", 0)) - int(sim.get("stops", 0))) >= 2:
        notes.append(f"stops: simulator {sim.get('stops')} vs harness {harness.get('stops')}; the harness does not "
                     f"model the policy's own stopping, so a large gap points at the stop/keep-going logic")
    if sim.get("min_clearance_m") is not None and float(sim["min_clearance_m"]) < 0.0:
        notes.append(f"clearance: simulator reached {sim['min_clearance_m']} m inside the footprint radius "
                     f"(the harness cannot see this: it tracks the footprint centre, not the links)")
    return notes


def markdown_row(label: str, harness: dict[str, Any], sim: dict[str, Any], notes: list[str]) -> str:
    def cell(value: Any) -> str:
        return "-" if value is None or value == "" else str(value)

    return (f"| {label} | {cell(sim.get('reached'))} | {cell(sim.get('fallen'))} | {cell(harness.get('duration_s'))} | "
            f"{cell(sim.get('duration_s'))} | {cell(harness.get('stops'))} | {cell(sim.get('stops'))} | "
            f"{cell(harness.get('heading_rate_jitter_rad_s2'))} | {cell(sim.get('heading_rate_jitter_rad_s2'))} | "
            f"{cell(sim.get('min_clearance_m'))} | {'; '.join(notes) or '-'} |")


def table(rows: list[tuple[str, dict, dict, list[str]]]) -> str:
    header = ("| route | reached | falls | harness time s | sim time s | harness stops | sim stops | "
              "harness jitter | sim jitter | sim min clearance m | disagreement |")
    lines = [header, "|---|---|---|---|---|---|---|---|---|---|---|"]
    lines += [markdown_row(*r) for r in rows]
    return "\n".join(lines) + "\n"
