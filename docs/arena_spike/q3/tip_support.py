#!/usr/bin/env python3
"""How low can the grasp go before the fingertip touches the support? (CPU, no Isaac)

Uses the measured close-end finger poses from `trace_V0.jsonl` and the two assets' actual collision geometry:

  * patched asset: the convex hull of each finger STL (the vertices the hull is built from),
  * padboxes asset: the 5 mm pad boxes.

For each, it transforms the finger-frame points by the observed body pose and reports the lowest world z, the
support top (cube bottom from the trace), and the lowest grasp height reachable before the tip meets the support.
That is the bound on `grasp_z_offset` and the candidate explanation for Q2's 2.4-6.9 cm-high grasps.

    python docs/arena_spike/q3/tip_support.py [--trace ...] [--urdf ...]
"""

from __future__ import annotations

import argparse
import json
import struct
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
DEFAULT_TRACE = HERE / "evidence/arena/trace_V0.jsonl"
DEFAULT_URDF = REPO / "data/assets/go2_arx5/go2_arx5.urdf"
if not DEFAULT_URDF.exists():  # review M2: the builder's own output path
    DEFAULT_URDF = REPO / "data/assets/go2_arx5/urdf/go2_arx5.urdf"
CUBE_EDGE = 0.052
PAD_BOX_SIZE = (0.015, 0.005, 0.060)
PAD_BOX_CENTRE = {  # finger frame, measured in artifact_padboxes.json
    "link7": (0.0635, -0.023441, 0.000502),
    "link8": (0.0635, 0.023415, -0.000224),
}


def read_stl(path: Path):
    raw = path.read_bytes()
    if raw[:5] == b"solid" and b"facet" in raw[:200]:
        pts = []
        for line in raw.decode("utf-8", "replace").splitlines():
            parts = line.split()
            if len(parts) == 4 and parts[0] == "vertex":
                pts.append((float(parts[1]), float(parts[2]), float(parts[3])))
        return pts
    count = struct.unpack("<I", raw[80:84])[0]
    pts = []
    for i in range(count):
        b = 84 + i * 50
        v = struct.unpack("<12fH", raw[b:b + 50])
        for k in range(3):
            pts.append((v[3 + 3 * k], v[4 + 3 * k], v[5 + 3 * k]))
    return pts


def urdf_mesh(urdf: Path, link: str) -> Path:
    root = ET.parse(str(urdf)).getroot()
    for e in root.findall("link"):
        if e.get("name") == link:
            return Path(e.find("collision/geometry/mesh").get("filename"))
    raise SystemExit(f"{link} not in {urdf}")


def rot(q, v):
    # The trace field is named *_wxyz but Lab 3.0 stores (x, y, z, w); proven by the body/ee positions.
    x, y, z, w = q
    vx, vy, vz = v
    tx = 2 * (y * vz - z * vy)
    ty = 2 * (z * vx - x * vz)
    tz = 2 * (x * vy - y * vx)
    return (vx + w * tx + (y * tz - z * ty),
            vy + w * ty + (z * tx - x * tz),
            vz + w * tz + (x * ty - y * tx))


def box_points(link):
    cx, cy, cz = PAD_BOX_CENTRE[link]
    sx, sy, sz = PAD_BOX_SIZE
    return [(cx + dx * sx / 2, cy + dy * sy / 2, cz + dz * sz / 2)
            for dx in (-1, 1) for dy in (-1, 1) for dz in (-1, 1)]


def last_close_frame(trace: Path) -> dict:
    rows = [json.loads(line) for line in trace.read_text().splitlines() if line.strip()]
    close = [r for r in rows if r.get("phase") == "close"]
    if not close:
        raise SystemExit(f"no close frames in {trace}")
    return close[-1]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trace", default=str(DEFAULT_TRACE))
    ap.add_argument("--urdf", default=str(DEFAULT_URDF))
    args = ap.parse_args(argv)
    row = last_close_frame(Path(args.trace))
    cube_z = float(row["pick_z"])
    support_top = cube_z - CUBE_EDGE / 2.0
    eef_z = float(row["eef_z"])
    print(f"close-end frame: step {row['step']} eef_z={eef_z:.4f} cube_z={cube_z:.4f} "
          f"support_top={support_top:.4f} fingers={row['finger_m']}")
    print(f"{'asset':10} {'link':6} {'tip_low_z':>10} {'tip-support':>12} {'d=eef-tip':>10} "
          f"{'eef_z_min':>10} {'offset_min':>10}")
    out = {}
    for asset in ("patched_hull", "padboxes"):
        for k, link in enumerate(("link7", "link8")):
            if asset == "patched_hull":
                pts = read_stl(urdf_mesh(Path(args.urdf), link))
            else:
                pts = box_points(link)
            pos = row["pad_w"][k]
            quat = (row.get("pad_q_xyzw") or row.get("pad_q_wxyz"))[k]
            world = [tuple(pos[i] + rot(quat, p)[i] for i in range(3)) for p in pts]
            tip_low = min(p[2] for p in world)
            d = eef_z - tip_low              # how far the lowest tip sits below the TCP
            eef_min = support_top + d        # TCP height when the tip touches the support
            offset_min = eef_min - cube_z
            print(f"{asset:10} {link:6} {tip_low:10.4f} {tip_low - support_top:12.4f} {d:10.4f} "
                  f"{eef_min:10.4f} {offset_min:10.4f}")
            out.setdefault(asset, {})[link] = {
                "tip_low_z": round(tip_low, 6), "tip_minus_support": round(tip_low - support_top, 6),
                "eef_to_tip": round(d, 6), "eef_z_min": round(eef_min, 6),
                "offset_min": round(offset_min, 6),
            }
    worst = max(v["eef_to_tip"] for a in out.values() for v in a.values())
    best = min(v["offset_min"] for a in out.values() for v in a.values())
    print(f"\nlargest eef-to-tip distance: {worst:.4f} m; lowest reachable grasp offset: {best:.4f} m")
    print("interpretation: tip_low_z ~= support_top means the finger already rests on the support; "
          "offset_min is the most negative grasp_z_offset that does not press the tip into it.")
    (HERE / "tip_support.json").write_text(json.dumps({"frame": row["step"], "eef_z": eef_z, "cube_z": cube_z,
                                                       "support_top": support_top, "assets": out}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
