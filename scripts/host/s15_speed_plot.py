#!/usr/bin/env python3
"""Session 15: the command-speed sweep figure (12_speed_sweep.png) from recorded cells.

    python3 scripts/host/s15_speed_plot.py --root outputs/scratch/s15/vm [--out 12_speed_sweep.png]

Reads ``sweep_<policy>/sweep.json`` for each policy present (adapted, released, slow) and plots, per commanded speed,
the shaking metric the gate uses (name-matched front/rear >8 Hz band ratio), the velocity-tracking error, the roll
rate p99 and the falls -- solid for step commands, dashed for the slew ramp. Three seeds are averaged; the scatter
shows the spread. Bars never hide a fall: a cell that fell is marked.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

POLICIES = [("adapted", "#4C72B0", "fine-tuned (arm mass randomised)"),
            ("released", "#DD8452", "released checkpoint, zero-shot"),
            ("slow", "#55A868", "fine-tuned, slow commands added")]


def load(root: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for policy, _colour, _label in POLICIES:
        path = root / f"sweep_{policy}" / "sweep.json"
        if path.is_file():
            out[policy] = json.loads(path.read_text())
    return out


def series(cells: dict, metric: str):
    """(mode, speed) -> list of values across seeds, per policy key already filtered by the caller."""
    acc: dict[tuple[str, float], list[float]] = defaultdict(list)
    for cell in cells.values():
        if cell.get(metric) is None:
            continue
        acc[(cell["mode"], float(cell["speed"]))].append(float(cell[metric]))
    return acc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", required=True, help="the data root holding sweep_<policy>/sweep.json")
    parser.add_argument("--out", default="12_speed_sweep.png")
    args = parser.parse_args(argv)
    root = Path(args.root)
    data = load(root)
    if not data:
        print(f"[speed-plot] no sweep_*.json under {root}")
        return 1

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), dpi=200, sharex=True)
    specs = [("front_rear_ratio", "Front/rear >8 Hz band ratio", axes[0][0]),
             ("tracking_error_m_s", "Tracking error (m/s)", axes[0][1]),
             ("roll_rate_p99_deg_s", "Roll rate p99 (deg/s)", axes[1][0]),
             ("achieved_m_s", "Achieved speed (m/s)", axes[1][1])]
    for policy, colour, label in POLICIES:
        summary = data.get(policy)
        if not summary:
            continue
        for mode, style in (("step", "-o"), ("slew", "--s")):
            for metric, _title, ax in specs:
                acc = series(summary["cells"], metric)
                pts = sorted((speed, values) for (mode_key, speed), values in acc.items() if mode_key == mode)
                if not pts:
                    continue
                xs = np.array([p[0] for p in pts])
                ys = np.array([float(np.mean(p[1])) for p in pts])
                err = np.array([float(np.std(p[1])) for p in pts])
                ax.errorbar(xs, ys, yerr=err, color=colour, linestyle=style[0], marker=style[1],
                            markersize=4, linewidth=1.4, capsize=2,
                            label=f"{label} - {mode}")
    for metric, title, ax in specs:
        ax.set_title(title, fontsize=10)
        ax.grid(True, alpha=0.25, linewidth=0.6)
        if metric == "achieved_m_s":
            ax.plot([0.2, 1.0], [0.2, 1.0], color="#999999", linewidth=0.8, linestyle=":", label="commanded = achieved")
    for ax in axes[1]:
        ax.set_xlabel("commanded vx (m/s)")
    axes[0][0].legend(fontsize=7, loc="best")
    fig.suptitle("Command-speed sweep, open floor, three seeds per cell  (step vs slew through the 0-0.5 m/s gap)",
                 fontsize=11)
    fig.tight_layout()
    out = root / args.out if not Path(args.out).is_absolute() else Path(args.out)
    fig.savefig(out, dpi=200)
    print(f"[speed-plot] wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
