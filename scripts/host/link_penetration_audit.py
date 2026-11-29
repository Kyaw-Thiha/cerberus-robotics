#!/usr/bin/env python3
"""Item 3: per-link penetration against the real scene meshes, from a recorded tour.

Replaces the grid-footprint audit as the penetration gate. For every ``--stride-th`` frame it runs forward
kinematics from the recorded root pose and the recorded joint positions (mapped by NAME), and measures how deep each
link's collision geometry is inside the wall / door-structure triangles of the composed USD.

    python3 scripts/host/link_penetration_audit.py --tour run/tour.npz \
        --scene-usd $DATA/scenes/grscenes/home/scenes/ID_usd/scene_doors_open.usd \
        --out run/link_penetration.json --gate-threshold-m 0.02

Exit 0 when every link stays under the gate threshold, 1 when a link exceeds it (the gate), 2 on bad input.
The report is per link and per group (leg / arm / body) with depth, time, pose and the motion label, so "which link,
how deep, where, during which motion" is answered from one file.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from common.cerberus_eval import link_penetration as lp

DEFAULT_URDF = "data/assets/go2_arx5/urdf/go2_arx5.urdf"


def yaw_from_quat_xyzw(q) -> float:
    x, y, z, w = (float(v) for v in q)
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def motion_label(prev, cur, dt: float) -> str:
    speed = math.hypot(cur[0] - prev[0], cur[1] - prev[1]) / max(dt, 1e-6)
    yaw_rate = abs(yaw_from_quat_xyzw(cur[3:7]) - yaw_from_quat_xyzw(prev[3:7])) / max(dt, 1e-6)
    if speed > 0.15:
        return f"driving {speed:.2f} m/s"
    if yaw_rate > 0.4:
        return f"rotating {yaw_rate:.2f} rad/s"
    return "standing"


def audit(tour: dict, model: lp.UrdfModel, grid: lp.TriangleGrid, *, stride: int, gate_m: float,
          door_points: list[list[float]] | None = None, floor_band_m: float = 0.06,
          t_window: tuple[float, float] | None = None) -> dict:
    pos = np.asarray(tour["root_pos"], dtype=np.float64)
    quat = np.asarray(tour["root_quat_xyzw"], dtype=np.float64)
    joints = np.asarray(tour["joint_pos"], dtype=np.float64)
    names = np.asarray([str(n) for n in tour["joint_names"]]) if "joint_names" in tour else None
    times = np.asarray(tour["t"], dtype=np.float64)
    if names is None:
        raise SystemExit("tour has no joint_names: the audit maps joints by name and never by index")
    pose7 = np.hstack([pos, quat])  # (N, 7): the motion label and the worst-frame record need both
    frames = range(0, len(pos), max(1, stride))
    if t_window is not None:
        # a window is how a single moment seen in a clip (a leg at a wall corner) is re-measured on its own
        frames = [i for i in frames if t_window[0] <= float(times[i]) <= t_window[1]]
    per_frame: list[dict] = []
    per_link: dict[str, dict] = {}
    motion_counts: dict[str, int] = {}
    door = {"crossings": 0, "crossings_with_overlap": 0, "max_depth_in_door_m": 0.0}
    prev = None
    for i in frames:
        dt = float(times[i] - times[max(0, i - 1)]) if i > 0 else 0.02
        label = motion_label(prev if prev is not None else pose7[i], pose7[i], dt if i > 0 else 0.02)
        prev = pose7[i]
        values = lp.joint_value_map(names, joints[i])
        frame = lp.audit_frame(model, grid, pos[i], quat[i], values, margin_m=gate_m, floor_band_m=floor_band_m)
        in_door = bool(door_points) and any(
            math.hypot(pos[i, 0] - p[0], pos[i, 1] - p[1]) < 0.6 for p in door_points)
        if in_door:
            door["crossings"] += 1
        deepest = max(frame.items(), key=lambda kv: kv[1]["depth_m"], default=(None, {"depth_m": 0.0}))
        per_frame.append({"t": round(float(times[i]), 3), "link": deepest[0],
                          "depth_m": round(float(deepest[1]["depth_m"]), 4),
                          "point": deepest[1].get("point"), "motion": label,
                          "goal_index": (int(tour["goal_index"][i]) if "goal_index" in tour else None),
                          "xy": [round(float(pos[i, 0]), 3), round(float(pos[i, 1]), 3)]})
        for link, row in frame.items():
            if row["depth_m"] <= 0.0:
                continue
            entry = per_link.setdefault(link, {"group": lp.link_group(link), "depth_m": 0.0, "frames": 0,
                                               "contact_frames": 0, "first_t": None, "worst": None,
                                               "motions": {}})
            entry["frames"] += 1
            if row["depth_m"] > entry["depth_m"]:
                entry["depth_m"] = float(row["depth_m"])
                entry["worst"] = {"t": float(times[i]), "point": row.get("point", []),
                                  "pose_xyzw": [float(v) for v in pose7[i]],
                                  "motion": label, "method": row.get("method")}
            if row["contact"]:
                entry["contact_frames"] += 1
                key = label.split()[0]
                entry["motions"][key] = entry["motions"].get(key, 0) + 1
            if in_door:
                door["max_depth_in_door_m"] = max(door["max_depth_in_door_m"], float(row["depth_m"]))
                if row["contact"]:
                    door["crossings_with_overlap"] += 1
        motion_counts[label.split()[0]] = motion_counts.get(label.split()[0], 0) + 1
    worst = max((e["depth_m"] for e in per_link.values()), default=0.0)
    groups: dict[str, dict] = {}
    for entry in per_link.values():
        g = groups.setdefault(entry["group"], {"depth_m": 0.0, "links": [], "contact_frames": 0})
        g["depth_m"] = max(g["depth_m"], entry["depth_m"])
        g["links"].append(entry)
        g["contact_frames"] += entry["contact_frames"]
    segments = _segments(per_frame, gate_m)
    return {"frames_audited": len(per_frame), "stride": stride, "gate_threshold_m": gate_m,
            "max_depth_m": round(worst, 4), "pass": worst <= gate_m, "links": per_link, "groups": groups,
            "motion_counts": motion_counts, "door": door, "segments": segments,
            "per_frame": per_frame if len(per_frame) <= 4000 else per_frame[::2]}


def _segments(per_frame: list[dict], gate_m: float, gap_s: float = 0.5) -> list[dict]:
    """Contiguous runs (frames closer than ``gap_s``) where some link is deeper than the gate.

    This is what a film cutter or a planner needs: the windows to avoid, with the link, the depth and the sim time.
    """
    runs: list[list[dict]] = []
    for row in per_frame:
        if row["depth_m"] <= gate_m:
            continue
        if runs and row["t"] - runs[-1][-1]["t"] <= gap_s:
            runs[-1].append(row)
        else:
            runs.append([row])
    out = []
    for run in runs:
        worst = max(run, key=lambda r: r["depth_m"])
        out.append({"t_start_s": run[0]["t"], "t_end_s": run[-1]["t"], "frames": len(run),
                    "link": worst["link"], "max_depth_m": worst["depth_m"], "at_t_s": worst["t"],
                    "at_xy": worst["xy"], "goal_index": worst["goal_index"], "motion": worst["motion"],
                    "links": sorted({r["link"] for r in run if r["link"]})})
    return out


def markdown(report: dict) -> str:
    verdict = "PASS" if report["pass"] else "FAIL"
    header = (f"frames {report['frames_audited']} (stride {report['stride']}), "
              f"gate {report['gate_threshold_m']} m, worst {report['max_depth_m']:.3f} m -> {verdict}")
    lines = [header, "",
             "| link | group | max depth m | frames inside | frames > gate | motions |",
             "|---|---|---|---|---|---|"]
    for link, e in sorted(report["links"].items(), key=lambda kv: -kv[1]["depth_m"]):
        motions = ", ".join(f"{k} {v}" for k, v in sorted(e["motions"].items())) or "-"
        lines.append(f"| {link} | {e['group']} | {e['depth_m']:.3f} | {e['frames']} | {e['contact_frames']} | {motions} |")
    if report.get("segments"):
        lines += ["", "| window start s | end s | frames | link | depth m | motion |", "|---|---|---|---|---|---|"]
        for seg in report["segments"]:
            lines.append(f"| {seg['t_start_s']} | {seg['t_end_s']} | {seg['frames']} | {seg['link']} | "
                         f"{seg['max_depth_m']} | {seg['motion']} |")
    if report.get("door"):
        d = report["door"]
        lines += ["", (f"door zone: frames {d['crossings']}, frames with overlap > gate "
                       f"{d['crossings_with_overlap']}, max depth in the zone "
                       f"{d['max_depth_in_door_m']:.3f} m")]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tour", required=True)
    parser.add_argument("--urdf", default=DEFAULT_URDF)
    parser.add_argument("--scene-usd", required=True)
    parser.add_argument("--out", default=None)
    parser.add_argument("--stride", type=int, default=2, help="audit every Nth control frame (2 = 25 Hz at 50 Hz)")
    parser.add_argument("--gate-threshold-m", type=float, default=0.02)
    parser.add_argument("--floor-band-m", type=float, default=0.06,
                        help="points below this world height are not tested: door thresholds, skirting bases and the "
                             "floor's own trim are walkable surfaces, and a foot 1 cm inside one is not a wall "
                             "intrusion. The band is reported so the exclusion is visible (config: gate threshold).")
    parser.add_argument("--plan", default=None, help="plan_s16.json: door_segment poses mark the door zones")
    parser.add_argument("--mesh-rule", default="wall", choices=("wall", "visible"),
                        help="'wall' = the collided wall/jamb triangles (the physics test); 'visible' = every mesh the "
                             "renderer draws (what a viewer sees). Run both to tell a visual overlap from a real one.")
    parser.add_argument("--mesh-near", default=None,
                        help="x,y,radius: with --mesh-rule visible, keep only meshes whose bounds come this close "
                             "(the whole visible house is millions of triangles and does not fit in a window run)")
    parser.add_argument("--t-window", default=None,
                        help="T0,T1 sim seconds: only frames inside this window (re-measure one moment of a clip)")
    parser.add_argument("--flags", default=None,
                        help="write the flagged windows (clip, sim time range, link, depth) as JSON for the film/"
                             "planner gate")
    parser.add_argument("--check-feet", action="store_true",
                        help="print the kinematic foot height at the first frame (the FK convention check)")
    args = parser.parse_args(argv)

    t0 = time.time()
    with np.load(args.tour, allow_pickle=False) as data:
        tour = {k: data[k] for k in data.files if k in ("root_pos", "root_quat_xyzw", "joint_pos", "joint_names",
                                                        "t", "pose_xyzw")}
    if "root_pos" not in tour or "joint_pos" not in tour:
        print(f"{args.tour}: not a tour record with root_pos/joint_pos", file=sys.stderr)
        return 2
    model = lp.UrdfModel(args.urdf)
    near = None
    if args.mesh_near:
        mx, my, mr = (float(v) for v in args.mesh_near.split(","))
        near = (mx, my, mr)
    tris, wall_paths, tri_prim, prim_bounds = lp.scene_triangles(args.scene_usd, rule=args.mesh_rule,
                                                                near_xy_radius=near)
    if not len(tris):
        print(f"{args.scene_usd}: no wall triangles selected", file=sys.stderr)
        return 2
    grid = lp.TriangleGrid(tris, cell_m=0.5, tri_prim=tri_prim, prim_bounds=prim_bounds)

    if args.check_feet:
        names = np.asarray([str(n) for n in tour["joint_names"]])
        values = lp.joint_value_map(names, np.asarray(tour["joint_pos"])[0])
        poses = lp.forward_kinematics(model, np.asarray(tour["root_pos"])[0],
                                      np.asarray(tour["root_quat_xyzw"])[0], values)
        feet = {k: poses[k][1] for k in poses if k.endswith("_foot")}
        print(json.dumps({"root": poses[model.root][1].tolist(),
                          "feet_z": {k: round(float(v[2]), 4) for k, v in feet.items()},
                          "note": "the feet should sit near the floor height of the recorded root_z"}, indent=2))

    door_points = []
    if args.plan:
        plan = json.loads(Path(args.plan).read_text())
        for route in plan.get("routes", []):
            for p in route:
                if p.get("door_segment"):
                    door_points.append([p["x"], p["y"]])
    t_window = None
    if args.t_window:
        t_window = tuple(float(v) for v in args.t_window.split(","))
    report = audit(tour, model, grid, stride=args.stride, gate_m=args.gate_threshold_m,
                   door_points=door_points or None, floor_band_m=args.floor_band_m, t_window=t_window)
    report.update({"floor_band_m": args.floor_band_m, "tour": args.tour, "scene_usd": args.scene_usd,
                   "urdf": args.urdf,
                   "mesh_rule": args.mesh_rule, "wall_meshes": len(wall_paths), "triangles": len(tris),
                   "audit_seconds": round(time.time() - t0, 2),
                   "method": ("URDF collision points, FK from the record, parity/normal inside tests against wall "
                              "triangles of the composed USD (jamb/frame meshes included)")})
    text = markdown(report)
    print(text)
    if args.flags:
        Path(args.flags).write_text(json.dumps({"label": "per-link mesh penetration, simulator record",
                                                "tour": args.tour, "gate_threshold_m": args.gate_threshold_m,
                                                "floor_band_m": args.floor_band_m,
                                                "segments": report["segments"]}, indent=1, default=float) + "\n",
                                    encoding="utf-8")
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2, default=float) + "\n", encoding="utf-8")
        Path(args.out).with_suffix(".md").write_text(text, encoding="utf-8")
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
