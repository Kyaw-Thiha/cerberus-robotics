#!/usr/bin/env python3
"""C6 evidence: what the E4/E0 traces DO support, plus the two figures.

The raw PhysX pad-cube contact normals do NOT exist for these runs (contact_normals.jsonl is 0 bytes, the
trace says pad_cube_contacts.available=false). This script therefore derives every metric from fields the trace
does carry, and labels each one, then draws:

  (a) a 4-panel time series per attempt (eef_z, jaw joint sum, finger effort, finger speed) with the close start
      and the rise start marked  -> figs/c6_timeseries_E4_E0.png
  (b) a side-view animation in the plane spanned by the vertical axis and the measured finger-closing axis, drawn
      from pad_w, eef_quat_xyzw, eef_z, pick_xy/pick_z and the 0.048 m cube edge
      -> figs/c6_sideview_E4_att0.gif (and .mp4 when ffmpeg is present)

Both figures carry "PLOT FROM TRACES, NOT A SIMULATION RENDER" in the title and in the file name.

Geometry conventions (all measured, see cpu_findings/c6_contacts.md):
  * eef_quat_xyzw is Lab's (x, y, z, w).
  * approach axis = eef x-axis; closing axis = eef y-axis.
  * the pad BODIES sit PAD_TCP_OFFSET_M = 0.0636 m behind the TCP along the approach axis
    (docs/arena_spike/q3/q3_arena_driver.py:43), so the pad frame = pad_w + 0.0636 * approach.
  * each pad box is 0.015 x 0.005 x 0.018328 m with its centre 0.024398 m inboard of the finger origin
    (docs/arena_spike/q3/artifact_padboxes.json "centre_finger_frame"); drawn 5 mm thick along the closing
    axis and 18.328 mm tall.

    python3 docs/arena_spike/q4/analysis/c6_traces.py
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BANNER = "PLOT FROM TRACES, NOT A SIMULATION RENDER"
PAD_TCP_OFFSET_M = 0.0636  # q3_arena_driver.py:43
PAD_U_OFFSET_M = 0.024398  # artifact_padboxes.json centre_finger_frame[1]
PAD_THICK_M = 0.005
PAD_HEIGHT_M = 0.018328
CUBE_EDGE_M = 0.048
CONTROL_DT_S = 0.05
DEFAULT_ROOT = Path.home() / "cerberus-results" / "q3_e"


def cube_edge_of(variant_dir: Path) -> float:
    """The built cube edge from the read-back, else the nominal 0.048 m."""
    try:
        rb = json.loads((variant_dir / "readback.json").read_text())
        edge = (rb.get("observed") or {}).get("cube", {}).get("edge_m")
        return float(edge) if edge else CUBE_EDGE_M
    except (OSError, ValueError, TypeError):
        return CUBE_EDGE_M


def rows_of(trace: Path) -> list[dict]:
    return [json.loads(line) for line in trace.read_text().splitlines() if line.strip()]


def axis(q, which: int) -> tuple[float, float, float]:
    """World direction of an eef axis from an (x, y, z, w) quaternion (q3_arena_driver.py:65-75)."""
    x, y, z, w = q
    if which == 0:
        return (1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y))
    return (2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x))


def attempt_metrics(rows: list[dict], attempt: int, cube_edge: float = CUBE_EDGE_M) -> dict:
    R = [r for r in rows if r["attempt"] == attempt]
    close = [r for r in R if r["phase"] == "close"]
    lift = [r for r in R if r["phase"] == "lift"]
    if not close:
        return {"attempt": attempt, "available": False}
    z0 = close[0]["eef_z"]
    jaw = [sum(r["finger_m"]) for r in close]
    speed = [max(abs(v) for v in r["finger_vel_m_s"]) for r in close]
    effort = [max(abs(v) for v in r["finger_applied_effort_nm"]) for r in close]
    t = [(r["step"] - close[0]["step"]) * CONTROL_DT_S for r in close]

    rise1 = next((i for i, r in enumerate(close) if r["eef_z"] > z0 + 0.001), None)
    rise3 = next((i for i, r in enumerate(close) if r["eef_z"] > z0 + 0.003), None)
    # "fingers stop closing": last index from which the jaw changes by < 0.1 mm per step to the end of the close
    stop_from = None
    for i in range(len(close) - 1, 0, -1):
        if abs(jaw[i] - jaw[i - 1]) > 1e-4:
            stop_from = i - 1
            break
    if stop_from is None:
        stop_from = 0
    last = close[-1]
    app = axis(last["eef_quat_xyzw"], 0)
    close_axis = axis(last["eef_quat_xyzw"], 1)
    pad_true = [[p[i] + PAD_TCP_OFFSET_M * app[i] for i in range(3)] for p in last["pad_w"]]
    pad_mid = [(pad_true[0][i] + pad_true[1][i]) / 2 for i in range(3)]
    cube = [last["pick_xy"][0], last["pick_xy"][1], last["pick_z"]]
    top = cube[2] + cube_edge / 2

    lift_z = [r["eef_z"] for r in lift]
    return {
        "attempt": attempt,
        "available": True,
        "close_rows": len(close),
        "close_s": round(len(close) * CONTROL_DT_S, 2),
        "eef_z_close_start": z0,
        "eef_z_close_end": last["eef_z"],
        "rise_mm": round((last["eef_z"] - z0) * 1000, 1),
        "rise_1mm_at_step": rise1,
        "rise_1mm_at_s": None if rise1 is None else round(t[rise1], 2),
        "rise_3mm_at_step": rise3,
        "rise_3mm_at_s": None if rise3 is None else round(t[rise3], 2),
        "jaw_start_m": round(jaw[0], 4),
        "jaw_end_m": round(jaw[-1], 4),
        "jaw_clearance_to_cube_mm": round((jaw[-1] - cube_edge) * 1000, 1),
        "finger_speed_start_m_s": round(speed[0], 4),
        "finger_speed_end_m_s": round(speed[-1], 4),
        "fingers_still_from_s": round(t[stop_from], 2),
        "effort_start_n": round(effort[0], 2),
        "effort_max_n": round(max(effort), 2),
        "effort_end_n": round(effort[-1], 2),
        "effort_limit_n": close[0].get("finger_effort_limit_nm"),
        "pad_mid_z_at_close_end": round(pad_mid[2], 4),
        "pad_mid_minus_cube_centre_mm": round((pad_mid[2] - cube[2]) * 1000, 1),
        "pad_mid_minus_cube_top_mm": round((pad_mid[2] - top) * 1000, 1),
        "pad_u_separation_m": round(
            abs(sum((pad_true[0][i] - pad_true[1][i]) * close_axis[i] for i in range(3))), 4),
        # pad box centres sit PAD_U_OFFSET_M inboard of the finger origin, and each box is 5 mm thick, so the
        # clear gap between the two inner faces = body separation - 2 * offset - 2 * (thickness / 2)
        "pad_inner_face_gap_mm": round(
            (abs(sum((pad_true[0][i] - pad_true[1][i]) * close_axis[i] for i in range(3)))
             - 2 * PAD_U_OFFSET_M - 2 * (PAD_THICK_M / 2)) * 1000, 1),
        "arm_tracking_max_rad": (last.get("arm_joint_tracking_err_rad") or {}).get("max_abs_rad"),
        "lift_rows": len(lift),
        "eef_z_lift_start": lift_z[0] if lift_z else None,
        "eef_z_lift_peak": max(lift_z) if lift_z else None,
        "contact_available": bool((close[0].get("pad_cube_contacts") or {}).get("available")),
    }


def plot_timeseries(rows_by_variant: dict[str, list[dict]], out: Path) -> None:
    fig, axs = plt.subplots(4, 1, figsize=(11, 10), sharex=True)
    labels = {"E4": ["E4 att0", "E4 att1", "E4 att2"], "E0": ["E0 att0 (no cube)"]}
    styles = {"E4": ["-", "--", ":"], "E0": ["-"]}
    for variant, rows in rows_by_variant.items():
        for att, label, ls in zip(range(len(labels[variant])), labels[variant], styles[variant]):
            close = [r for r in rows if r["attempt"] == att and r["phase"] == "close"]
            if not close:
                continue
            t = [(r["step"] - close[0]["step"]) * CONTROL_DT_S for r in close]
            z0 = close[0]["eef_z"]
            axs[0].plot(t, [(r["eef_z"] - z0) * 1000 for r in close], ls, label=label)
            axs[1].plot(t, [sum(r["finger_m"]) * 1000 for r in close], ls, label=label)
            axs[2].plot(t, [max(abs(v) for v in r["finger_applied_effort_nm"]) for r in close], ls, label=label)
            axs[3].plot(t, [max(abs(v) for v in r["finger_vel_m_s"]) * 1000 for r in close], ls, label=label)
    axs[0].axhline(0, color="k", lw=0.6)
    axs[0].set_ylabel("eef_z − start (mm)")
    axs[0].legend(fontsize=8)
    axs[1].axhline(CUBE_EDGE_M * 1000, color="r", ls="-.", lw=0.9, label="cube edge 48 mm")
    axs[1].set_ylabel("jaw opening $q_7+q_8$ (mm)")
    axs[1].legend(fontsize=8)
    axs[2].axhline(50.0, color="r", ls="-.", lw=0.9, label="effort limit 50 N")
    axs[2].set_ylabel("max |finger effort| (N)")
    axs[2].legend(fontsize=8)
    axs[3].set_ylabel("max |finger speed| (mm/s)")
    axs[3].set_xlabel("time from the first close step (s)")
    axs[0].set_title(f"{BANNER}\nE4 (cube) vs E0 (no cube): the close phase, 20 Hz control")
    for ax in axs:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    plt.close(fig)


def anim_frames(rows: list[dict], attempt: int) -> tuple[list, str]:
    R = [r for r in rows if r["attempt"] == attempt]
    phases = []
    for ph in ("descend_pick", "close", "lift"):
        phases += [r for r in R if r["phase"] == ph]
    if not phases:
        return [], ""
    ref = phases[0]
    close_axis = axis(ref["eef_quat_xyzw"], 1)
    u = np.array([close_axis[0], close_axis[1], 0.0])
    u = u / np.linalg.norm(u)
    frames = []
    for r in phases:
        q = r["eef_quat_xyzw"]
        app = axis(q, 0)
        pads = [[p[i] + PAD_TCP_OFFSET_M * app[i] for i in range(3)] for p in r["pad_w"]]
        mid = [(pads[0][i] + pads[1][i]) / 2 for i in range(3)]
        sep = np.array([pads[0][i] - pads[1][i] for i in range(3)])
        half = np.dot(sep, u) / 2.0
        frames.append(
            {
                "phase": r["phase"],
                "step": r["step"],
                "eef_s": float(np.dot(mid, u)),
                "eef_z": mid[2],
                "pad_u": [float(np.dot(mid, u)) - half + PAD_U_OFFSET_M,
                          float(np.dot(mid, u)) + half - PAD_U_OFFSET_M],
                "pad_z": [pads[0][2], pads[1][2]],
                "jaw_mm": sum(r["finger_m"]) * 1000,
                "effort_n": max(abs(v) for v in r["finger_applied_effort_nm"]),
                "cube_s": float(np.dot([r["pick_xy"][0], r["pick_xy"][1], 0.0], u)),
                "cube_z": r["pick_z"],
            }
        )
    return frames, f"plane u=({u[0]:+.3f},{u[1]:+.3f},0) x z"


def animate(rows: list[dict], attempt: int, out_gif: Path) -> list[str]:
    frames, plane = anim_frames(rows, attempt)
    if not frames:
        return []
    front, back = [], []
    seen_close = False
    for f in frames:
        (back if seen_close else front).append(f)
        if f["phase"] == "close":
            seen_close = True
    back = back[::2]  # the close and lift at half rate; the descend at full rate
    lo = min(min(f["pad_u"]) for f in frames) - 0.06
    hi = max(max(f["pad_u"]) for f in frames) + 0.06
    zlo = min(f["cube_z"] for f in frames) - 0.04
    zhi = max(max(f["pad_z"]) for f in frames) + 0.04
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    written = []

    def draw(f):
        ax.clear()
        edge = CUBE_EDGE_M / 2
        ax.add_patch(plt.Rectangle((f["cube_s"] - edge, f["cube_z"] - edge),
                                   2 * edge, 2 * edge, fc="#c8b48a", ec="k", lw=1.0, zorder=1))
        for pu, pz in zip(f["pad_u"], f["pad_z"]):
            ax.add_patch(plt.Rectangle((pu - PAD_THICK_M / 2, pz - PAD_HEIGHT_M / 2),
                                       PAD_THICK_M, PAD_HEIGHT_M, fc="#7f9fc9", ec="k", lw=1.0, zorder=2))
        ax.plot([f["eef_s"]], [f["eef_z"]], "r+", ms=10, zorder=3)
        ax.set_xlim(lo, hi)
        ax.set_ylim(zlo, zhi)
        ax.set_aspect("equal")
        ax.set_xlabel("finger-closing axis u (m, world)")
        ax.set_ylabel("z (m)")
        ax.set_title(f"{BANNER}\nE4 attempt {attempt}, phase {f['phase']}, step {f['step']}\n"
                     f"jaw {f['jaw_mm']:.1f} mm, |effort| {f['effort_n']:.1f} N, {plane}")
        ax.grid(alpha=0.25)

    from matplotlib.animation import FuncAnimation, PillowWriter

    def update(i):
        draw(frames_all[i])

    frames_all = front + back
    anim = FuncAnimation(fig, update, frames=len(frames_all), interval=120)
    out_gif.parent.mkdir(parents=True, exist_ok=True)
    anim.save(str(out_gif), writer=PillowWriter(fps=8))
    written.append(str(out_gif))
    if shutil.which("ffmpeg"):
        mp4 = out_gif.with_suffix(".mp4")
        try:
            subprocess.run(
                ["ffmpeg", "-y", "-loglevel", "error", "-i", str(out_gif), "-movflags", "faststart",
                 "-pix_fmt", "yuv420p", str(mp4)],
                check=True, capture_output=True, timeout=180,
            )
            written.append(str(mp4))
        except (subprocess.SubprocessError, OSError):
            pass
    plt.close(fig)
    return written


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(DEFAULT_ROOT))
    ap.add_argument("--out-dir", default=str(Path(__file__).resolve().parents[1] / "cpu_findings"))
    args = ap.parse_args(argv)
    root, out = Path(args.root), Path(args.out_dir)
    figs = out / "figs"
    figs.mkdir(parents=True, exist_ok=True)

    rows = {v: rows_of(root / v / "trace.jsonl") for v in ("E4", "E0")}
    doc = {"root": str(root), "banner": BANNER, "variants": {}}
    for v, rws in rows.items():
        n_att = len({r["attempt"] for r in rws})
        doc["variants"][v] = {
            "rows": len(rws),
            "cube_edge_m": cube_edge_of(root / v),
            "attempts": [attempt_metrics(rws, a, cube_edge_of(root / v)) for a in range(n_att)],
            "contact_available_rows": sum(1 for r in rws if (r.get("pad_cube_contacts") or {}).get("available")),
        }
    (out / "c6_trace_metrics.json").write_text(json.dumps(doc, indent=2) + "\n")
    plot_timeseries(rows, figs / "c6_timeseries_E4_E0_PLOT_FROM_TRACES.png")
    written = animate(rows["E4"], 0, figs / "c6_sideview_E4_att0_PLOT_FROM_TRACES.gif")
    doc["figures"] = {
        "timeseries": str(figs / "c6_timeseries_E4_E0_PLOT_FROM_TRACES.png"),
        "animation": written,
    }
    (out / "c6_trace_metrics.json").write_text(json.dumps(doc, indent=2) + "\n")

    for v in ("E4", "E0"):
        for a in doc["variants"][v]["attempts"]:
            if not a.get("available"):
                continue
            print(f"{v} att{a['attempt']}: rise {a['rise_mm']:+.1f} mm, rise>1mm at {a['rise_1mm_at_s']} s, "
                  f"jaw {a['jaw_start_m']:.4f}->{a['jaw_end_m']:.4f} m "
                  f"(clearance {a['jaw_clearance_to_cube_mm']:+.1f} mm), effort {a['effort_start_n']:.1f}"
                  f"->{a['effort_end_n']:.1f} N, pad_mid {a['pad_mid_minus_cube_top_mm']:+.1f} mm off the "
                  f"cube top, inner-face gap {a['pad_inner_face_gap_mm']:+.1f} mm")
    print("figures:", [doc["figures"]["timeseries"], *written])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
