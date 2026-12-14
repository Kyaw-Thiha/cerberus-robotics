#!/usr/bin/env python3
"""C0 evidence: the E4 close is a downward-commanded servo, not a zero hold.

Reads the Q3 trace on the laptop and prints, per attempt, the TCP z at the start/end of the close phase,
the planned grasp z (pick_z + pick_center_dz + grasp_z_offset; E4 passed neither offset flag), and the
commanded per-step z delta that the relative-IK action scale produces from that error.

Pure python, no Isaac. Usage: python3 docs/arena_spike/q4/analysis/e4_close_rise.py [--root DIR]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

IK_ACTION_SCALE = 0.5  # policy/manipulation/go2_arx5_stack/layout.py:108
GRASP_Z_OFFSET = 0.0  # arena_mimic_go2_arx5.py:147 default; E4 launch passes no --grasp_z_offset
PICK_CENTER_DZ = 0.0  # arena_mimic_go2_arx5.py:148 default; q3_arena_run.py never passes it


def trace_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def close_table(trace: Path) -> list[dict]:
    rows = trace_rows(trace)
    out: list[dict] = []
    for attempt in sorted({r["attempt"] for r in rows}):
        close = [r for r in rows if r["attempt"] == attempt and r["phase"] == "close"]
        if not close:
            continue
        target_z = close[0]["pick_z"] + PICK_CENTER_DZ + GRASP_Z_OFFSET
        z0, z1 = close[0]["eef_z"], close[-1]["eef_z"]
        err = target_z - z1
        out.append(
            {
                "attempt": attempt,
                "close_steps": len(close),
                "target_z_m": round(target_z, 4),
                "eef_z_start_m": round(z0, 4),
                "eef_z_end_m": round(z1, 4),
                "rise_mm": round((z1 - z0) * 1e3, 1),
                "err_end_mm": round(err * 1e3, 1),
                "commanded_dz_mm_per_step": round(IK_ACTION_SCALE * err * 1e3, 2),
            }
        )
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(Path.home() / "cerberus-results" / "q3_e"))
    ap.add_argument("--variant", default="E4")
    args = ap.parse_args(argv)
    trace = Path(args.root) / args.variant / "trace.jsonl"
    table = close_table(trace)
    print(f"# {trace}")
    print(f"# {'attempt':>7} {'steps':>5} {'target_z':>9} {'z_start':>8} {'z_end':>7} {'rise_mm':>8} "
          f"{'err_mm':>7} {'cmd_dz_mm/step':>14}")
    for r in table:
        print(f"  {r['attempt']:>7} {r['close_steps']:>5} {r['target_z_m']:>9.4f} {r['eef_z_start_m']:>8.4f} "
              f"{r['eef_z_end_m']:>7.4f} {r['rise_mm']:>8.1f} {r['err_end_mm']:>7.1f} "
              f"{r['commanded_dz_mm_per_step']:>14.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
