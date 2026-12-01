#!/usr/bin/env python3
"""Session 17 track F: inventory of existing footage and logs, with a place map for the house.

Every clip that already exists is one recorded route (``tour.npz`` + ``tour_*.mp4`` + ``poses.json``). This script
answers, for each route: which places it covers and when, which logs exist for each time window, and which windows
the Session 16 penetration audit already flagged. It writes a JSON record and a Markdown table; it renders nothing.

Places are named stops from the route files (``route*.json``: Kitchen, Corridor, Dining Room, ...). GRScenes homes
carry no room labels, so a cell's place is "the named stop you reach first when walking there on the free-space
grid" (a geodesic Voronoi over the occupancy grid) -- an assignment from the route vocabulary, not a semantic floor
plan. ``rooms.yaml`` structural zones (``planning.zones``) are reported alongside as the coarser container.

    python3 scripts/host/s17_inventory.py --data DIR --grid occupancy.npz --out DIR
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections import deque
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]

#: named stops per route file (metres, world frame). Routes that share a stop share its name.
STOP_FILES = ("route_ext.json", "route.json", "route_loop.json", "route_r1.json", "route_r2.json",
              "route_r3.json", "route_r4.json", "route_r5.json")
#: route files that stop at an unnamed waypoint ("Stop 3") add no place name: only the named vocabulary is used
GENERIC_STOP = re.compile(r"^Stop \d+$")


def load_grid(path: Path) -> dict:
    z = np.load(path, allow_pickle=True)
    return {"grid": np.asarray(z["grid"]), "origin_xy": tuple(float(v) for v in z["origin_xy"]),
            "resolution_m": float(z["resolution_m"])}


def named_stops(data: Path) -> list[dict]:
    seen: dict[str, tuple[float, float]] = {}
    for name in STOP_FILES:
        path = data / name
        if not path.is_file():
            continue
        for stop in json.loads(path.read_text()):
            key = str(stop["name"])
            if GENERIC_STOP.match(key):
                continue
            xy = (round(float(stop["stop_xy"][0]), 3), round(float(stop["stop_xy"][1]), 3))
            seen.setdefault(key, xy)
    return [{"name": k, "stop_xy": list(v)} for k, v in sorted(seen.items())]


def geodesic_labels(grid: dict, stops: list[dict]) -> tuple[np.ndarray, list[str]]:
    """Label every free cell with the index of the nearest named stop by 4-connected walking distance (-1 = none)."""
    arr = grid["grid"]
    res = grid["resolution_m"]
    ox, oy = grid["origin_xy"]
    labels = np.full(arr.shape, -1, dtype=np.int16)
    dist = np.full(arr.shape, np.iinfo(np.int32).max, dtype=np.int32)
    queue: deque[tuple[int, int]] = deque()
    names: list[str] = []
    for index, stop in enumerate(stops):
        x, y = stop["stop_xy"]
        col = round((x - ox) / res)
        row = round((y - oy) / res)
        if not (0 <= row < arr.shape[0] and 0 <= col < arr.shape[1]) or arr[row, col] != 0:
            continue
        names.append(stop["name"])
        labels[row, col] = index
        dist[row, col] = 0
        queue.append((row, col))
    while queue:
        row, col = queue.popleft()
        here = dist[row, col]
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            r2, c2 = row + dr, col + dc
            if not (0 <= r2 < arr.shape[0] and 0 <= c2 < arr.shape[1]):
                continue
            if arr[r2, c2] != 0 or dist[r2, c2] <= here + 1:
                continue
            dist[r2, c2] = here + 1
            labels[r2, c2] = labels[row, col]
            queue.append((r2, c2))
    return labels, names


def place_at(labels: np.ndarray, names: list[str], grid: dict, x: float, y: float) -> str:
    res = grid["resolution_m"]
    ox, oy = grid["origin_xy"]
    col = round((x - ox) / res)
    row = round((y - oy) / res)
    if not (0 <= row < labels.shape[0] and 0 <= col < labels.shape[1]):
        return "outside"
    label = labels[row, col]
    return names[label] if 0 <= label < len(names) else "unassigned"


def segments(times: np.ndarray, places: list[str], min_s: float = 0.8) -> list[dict]:
    out: list[dict] = []
    start = 0
    for i in range(1, len(places) + 1):
        if i == len(places) or places[i] != places[start]:
            t0, t1 = float(times[start]), float(times[i - 1])
            if t1 - t0 >= min_s:
                out.append({"place": places[start], "t_start": round(t0, 2), "t_end": round(t1, 2)})
            start = i
    return out


def video_meta(path: Path) -> dict:
    if not path.is_file():
        return {}
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height,r_frame_rate,nb_frames:format=duration", "-of", "json", str(path)],
                         capture_output=True, text=True, check=False).stdout
    try:
        data = json.loads(out)
        stream = data["streams"][0]
    except (ValueError, KeyError, IndexError):
        return {}
    return {"width": int(stream["width"]), "height": int(stream["height"]),
            "frames": int(stream.get("nb_frames") or 0),
            "duration_s": round(float(data["format"]["duration"]), 2)}


def flagged(tour: Path) -> list[dict]:
    path = tour / "penetration_audit.json"
    if not path.is_file():
        return []
    data = json.loads(path.read_text())
    return [{"t_start": float(s["t_start_s"]), "t_end": float(s["t_end_s"]),
             "depth_m": float(s["max_depth_m"]), "steps": int(s["steps"])} for s in data.get("segments", [])]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True, help="folder with one sub-folder per route")
    parser.add_argument("--grid", required=True, help="occupancy.npz of the house")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    data = Path(args.data).resolve()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    grid = load_grid(Path(args.grid))
    stops = named_stops(data)
    labels, names = geodesic_labels(grid, stops)
    np.savez_compressed(out / "place_grid.npz", labels=labels, names=np.array(names), **grid)

    rows: list[dict] = []
    for tour in sorted(p for p in data.iterdir() if p.is_dir()):
        npz = tour / "tour.npz"
        poses_json = next(iter(sorted(tour.glob("*.poses.json"))), None)
        meta = video_meta(next(iter(sorted(tour.glob("*.mp4"))), Path(tour / "missing.mp4")))
        if not npz.is_file():
            rows.append({"route": tour.name, "video": meta, "missing": "tour.npz"})
            continue
        log = np.load(npz, allow_pickle=True)
        t = np.asarray(log["t"], dtype=float)
        poses = np.asarray(log["pose_xyzw"], dtype=float)
        places = [place_at(labels, names, grid, float(x), float(y)) for x, y in poses[:, :2]]
        route = {
            "route": tour.name,
            "duration_s": round(float(t[-1] - t[0]), 2),
            "steps": len(t),
            "video": meta,
            "logs": {
                "telemetry": True,
                "cmd": True,
                "poses": True,
                "lidar_depth": "lidar_depth" in log.files,
                "lidar_frames": len(log["lidar_depth"]) if "lidar_depth" in log.files else 0,
                "foot_contact_per_foot": "foot_contact" in log.files,
                "planner_path": "path_xy" in log.files and len(log["path_xy"]) > 0,
                "planner_plan_json": (tour / "plan_s16.json").is_file(),
                "slam_stream": False,
                "penetration_audit": (tour / "penetration_audit.json").is_file(),
                "link_penetration": (tour / "link_penetration.json").is_file(),
                "poses_json": poses_json is not None,
            },
            "places": segments(t, places, min_s=0.8),
            "flagged": flagged(tour),
        }
        rows.append(route)

    slam = data / "slam" / "slam_both.json"
    payload = {"grid": {"origin_xy": list(grid["origin_xy"]), "resolution_m": grid["resolution_m"],
                        "shape": list(grid["grid"].shape)},
               "stops": stops, "routes": rows,
               "slam": json.loads(slam.read_text()) if slam.is_file() else None}
    (out / "inventory.json").write_text(json.dumps(payload, indent=2) + "\n")

    lines = ["# Footage and log inventory", "",
             "| route | video s | steps | places, with the time each is entered | flagged windows (s) |",
             "|---|---|---|---|"]
    for route in rows:
        if "missing" in route:
            lines.append(f"| {route['route']} | - | - | {route['missing']} | |")
            continue
        seq = " -> ".join(f"{p['place']} {p['t_start']:.1f}-{p['t_end']:.1f}" for p in route["places"])
        flags = "; ".join(f"{f['t_start']:.1f}-{f['t_end']:.1f} ({f['depth_m']:.2f} m)" for f in route["flagged"])
        lines.append(f"| {route['route']} | {route['video'].get('duration_s', 0)} | {route['steps']} "
                     f"| {seq} | {flags} |")
    (out / "inventory.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({"routes": len(rows), "places": names}, indent=1))
    for route in rows:
        if "missing" not in route:
            print(route["route"], "|", " -> ".join(f"{p['place']}@{p['t_start']:.1f}" for p in route["places"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
