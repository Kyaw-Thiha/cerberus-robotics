#!/usr/bin/env python3
"""Sweep grasp yaw / plate position / robot start pose for the ARX5 joint6 place margin (CPU, INFERRED).

Reads ``configs/place_margin_sweep.yaml``, runs the pure-numpy relative-DLS waypoint simulation from
``policy/manipulation/go2_arx5_stack/place_margin.py`` for every combination, writes the CSV and prints
a top-N ranking plus the explicit failed-run baseline.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
import time
from pathlib import Path

import yaml

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from common.cerberus_worlds.arena_assets.go2_arx5_embodiment import place_reference_pos
from policy.manipulation.go2_arx5_stack import layout
from policy.manipulation.go2_arx5_stack import place_margin as pm
from policy.manipulation.go2_arx5_stack.waypoints import PickPlaceConfig

CSV_FIELDS = (
    "combo_id",
    "is_baseline",
    "grasp_yaw_offset_deg",
    "plate_world_x_m",
    "plate_world_y_m",
    "robot_standoff_offset_m",
    "robot_heading_offset_deg",
    "plate_rel_x_m",
    "plate_rel_y_m",
    "min_joint6_margin_plate_rad",
    "min_joint6_margin_all_rad",
    "min_all_joint_margin_plate_rad",
    "plate_approach_reached",
    "completed",
    "final_phase",
    "steps",
    "failure_reason",
)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--config",
        default="configs/place_margin_sweep.yaml",
        help="sweep YAML (default: %(default)s)",
    )
    ap.add_argument(
        "--out-csv",
        default="outputs/place_margin_sweep.csv",
        help="CSV output path (default: %(default)s)",
    )
    ap.add_argument(
        "--out-md",
        default="outputs/place_margin_ranking.md",
        help="markdown ranking output path (default: %(default)s)",
    )
    ap.add_argument("--top", type=int, default=10, help="top combinations to print")
    ap.add_argument("--timeout-s", type=float, default=0.0, help="0 = no budget (debug only)")
    return ap


def float_range(spec: dict) -> list[float]:
    start = float(spec["start"])
    stop = float(spec["stop"])
    step = float(spec["step"])
    if step <= 0.0:
        raise ValueError(f"range step must be > 0, got {step}")
    inclusive = bool(spec.get("stop_inclusive", True))
    span = (stop - start) / step
    count = math.floor(span + 1e-9)
    if inclusive:
        count += 1
    return [round(start + i * step, 10) for i in range(max(0, count))]


def world_to_base(
    point_world: tuple[float, float, float],
    base_world: tuple[float, float, float],
    base_yaw_rad: float,
) -> tuple[float, float, float]:
    dx = point_world[0] - base_world[0]
    dy = point_world[1] - base_world[1]
    dz = point_world[2] - base_world[2]
    c, s = math.cos(base_yaw_rad), math.sin(base_yaw_rad)
    # Rz(-base_yaw) * (p_world - base_world)
    return (c * dx + s * dy, -s * dx + c * dy, dz)


def _round(value, digits=6):
    if value is None:
        return ""
    if isinstance(value, bool):
        return value
    if isinstance(value, float):
        return round(value, digits)
    return value


def make_combo(
    baseline: dict,
    *,
    grasp_yaw_offset_deg: float,
    plate_world_xy: tuple[float, float],
    standoff_offset_m: float,
    heading_offset_deg: float,
    is_baseline: bool = False,
) -> dict:
    base_nominal = tuple(float(v) for v in baseline["robot_base_world_m"])
    plate_nominal = tuple(float(v) for v in baseline["plate_world_m"])
    # Positive standoff offset moves the base away from the plate along the nominal plate->base unit vector.
    ux = base_nominal[0] - plate_nominal[0]
    uy = base_nominal[1] - plate_nominal[1]
    norm = math.hypot(ux, uy)
    ux, uy = (ux / norm, uy / norm) if norm > 0 else (0.0, 0.0)
    base_world = (
        base_nominal[0] + float(standoff_offset_m) * ux,
        base_nominal[1] + float(standoff_offset_m) * uy,
        base_nominal[2],
    )
    base_yaw = math.radians(float(baseline["robot_heading_deg"]) + float(heading_offset_deg))
    plate_world = (
        float(plate_world_xy[0]),
        float(plate_world_xy[1]),
        plate_nominal[2],
    )
    place_world = place_reference_pos(
        plate_world,
        float(baseline["plate_thickness_m"]),
        float(baseline["object_height_m"]),
    )
    pick_world = tuple(float(v) for v in baseline["pick_world_m"])
    pick_base = world_to_base(pick_world, base_world, base_yaw)
    place_base = world_to_base(tuple(place_world), base_world, base_yaw)
    q_des = pm.grasp_orientation_quat(
        math.radians(float(baseline["object_yaw_deg"])) - base_yaw,
        float(grasp_yaw_offset_deg),
        initial_quat=baseline.get("initial_eef_quat_xyzw"),
    )
    cfg = PickPlaceConfig(
        cube_size=float(baseline["object_height_m"]),
        hover_height=layout.HOVER_HEIGHT,
        ik_scale=layout.IK_ACTION_SCALE,
    )
    return {
        "grasp_yaw_offset_deg": float(grasp_yaw_offset_deg),
        "plate_world_xy": plate_world_xy,
        "plate_world": plate_world,
        "robot_standoff_offset_m": float(standoff_offset_m),
        "robot_heading_offset_deg": float(heading_offset_deg),
        "base_world": base_world,
        "base_yaw_rad": base_yaw,
        "pick_base": pick_base,
        "place_base": place_base,
        "q_des_quat": q_des,
        "cfg": cfg,
        "is_baseline": bool(is_baseline),
    }


def run_combo(kin, soft_limit_factor: float, combo: dict) -> dict:
    result = pm.simulate_waypoints(
        kin,
        combo["pick_base"],
        combo["place_base"],
        combo["q_des_quat"],
        cfg=combo["cfg"],
        soft_limit_factor=soft_limit_factor,
        max_steps=len_combo_steps(combo),
    )
    return {
        "min_joint6_margin_plate_rad": result.min_joint6_margin_plate_rad,
        "min_joint6_margin_all_rad": result.min_joint6_margin_all_rad,
        "min_all_joint_margin_plate_rad": result.min_all_joint_margin_plate_rad,
        "plate_approach_reached": result.plate_approach_reached,
        "completed": result.completed,
        "final_phase": result.final_phase,
        "steps": result.steps,
        "failure_reason": result.failure_reason,
        "plate_rel_x_m": combo["place_base"][0],
        "plate_rel_y_m": combo["place_base"][1],
    }


def len_combo_steps(combo: dict) -> int:
    cfg = combo["cfg"]
    return max(1, 8 * int(cfg.max_phase_steps))


def ranking_markdown(rows: list[dict], baseline_row: dict, top: int) -> str:
    lines = [
        "| rank | grasp yaw offset deg | plate world x,y (m) | plate rel base x,y (m) | standoff off m | heading off deg | min joint6 plate margin (rad) | min all-joint plate (rad) | completed |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    ranked = sorted(
        [r for r in rows if not r["is_baseline"] and r["min_joint6_margin_plate_rad"] != ""],
        key=lambda r: r["min_joint6_margin_plate_rad"],
        reverse=True,
    )
    for rank, row in enumerate(ranked[:top], start=1):
        lines.append(
            f"| {rank} | {row['grasp_yaw_offset_deg']:.1f} | "
            f"{row['plate_world_x_m']:.3f},{row['plate_world_y_m']:.3f} | "
            f"{row['plate_rel_x_m']:.4f},{row['plate_rel_y_m']:.4f} | "
            f"{row['robot_standoff_offset_m']:+.2f} | {row['robot_heading_offset_deg']:+.1f} | "
            f"{row['min_joint6_margin_plate_rad']:.4f} | "
            f"{row['min_all_joint_margin_plate_rad']:.4f} | {row['completed']} |"
        )
    b = baseline_row
    lines.append("")
    lines.append(
        "Baseline (failed q5 run1 attempt 0, flag 90 deg): "
        f"world plate {b['plate_world_x_m']:.3f},{b['plate_world_y_m']:.3f}; "
        f"plate rel {b['plate_rel_x_m']:.4f},{b['plate_rel_y_m']:.4f}; "
        f"min joint6 plate margin {b['min_joint6_margin_plate_rad']:.4f} rad; "
        f"min all-joint plate {b['min_all_joint_margin_plate_rad']:.4f} rad; "
        f"completed {b['completed']}."
    )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    t0 = time.time()
    config = yaml.safe_load(Path(args.config).read_text())
    baseline = config["baseline"]
    sweep_cfg = config["sweep"]
    soft_factor = float(config.get("soft_joint_pos_limit_factor", pm.DEFAULT_SOFT_LIMIT_FACTOR))
    kin = pm.load_chain()

    combos: list[dict] = []
    base_combo = make_combo(
        baseline,
        grasp_yaw_offset_deg=float(baseline["grasp_yaw_offset_deg"]),
        plate_world_xy=(
            float(baseline["plate_world_m"][0]),
            float(baseline["plate_world_m"][1]),
        ),
        standoff_offset_m=0.0,
        heading_offset_deg=0.0,
        is_baseline=True,
    )
    combos.append(base_combo)

    yaws = float_range(sweep_cfg["grasp_yaw_offset_deg"])
    plate_spec = sweep_cfg["plate_xy_world_m"]
    xs = float_range(plate_spec["x"])
    ys = float_range(plate_spec["y"])
    robot_spec = sweep_cfg["robot_start"]
    standoffs = [float(v) for v in robot_spec["standoff_offset_m"]]
    headings = [float(v) for v in robot_spec["heading_offset_deg"]]
    for yaw in yaws:
        for px in xs:
            for py in ys:
                for standoff in standoffs:
                    for heading in headings:
                        combos.append(
                            make_combo(
                                baseline,
                                grasp_yaw_offset_deg=yaw,
                                plate_world_xy=(px, py),
                                standoff_offset_m=standoff,
                                heading_offset_deg=heading,
                            )
                        )

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for idx, combo in enumerate(combos):
            if args.timeout_s and (time.time() - t0) > args.timeout_s:
                print(f"stopped by --timeout-s after {idx} combos", flush=True)
                break
            metrics = run_combo(kin, soft_factor, combo)
            row = {
                "combo_id": idx,
                "is_baseline": combo["is_baseline"],
                "grasp_yaw_offset_deg": _round(combo["grasp_yaw_offset_deg"], 4),
                "plate_world_x_m": _round(combo["plate_world"][0], 4),
                "plate_world_y_m": _round(combo["plate_world"][1], 4),
                "robot_standoff_offset_m": _round(combo["robot_standoff_offset_m"], 4),
                "robot_heading_offset_deg": _round(combo["robot_heading_offset_deg"], 4),
                "plate_rel_x_m": _round(metrics["plate_rel_x_m"], 6),
                "plate_rel_y_m": _round(metrics["plate_rel_y_m"], 6),
                "min_joint6_margin_plate_rad": _round(metrics["min_joint6_margin_plate_rad"], 6),
                "min_joint6_margin_all_rad": _round(metrics["min_joint6_margin_all_rad"], 6),
                "min_all_joint_margin_plate_rad": _round(
                    metrics["min_all_joint_margin_plate_rad"], 6
                ),
                "plate_approach_reached": metrics["plate_approach_reached"],
                "completed": metrics["completed"],
                "final_phase": metrics["final_phase"],
                "steps": metrics["steps"],
                "failure_reason": metrics["failure_reason"] or "",
            }
            writer.writerow(row)
            rows.append(row)
            if idx and idx % 200 == 0:
                print(
                    f"progress {idx}/{len(combos)} elapsed {time.time() - t0:.1f}s",
                    flush=True,
                )
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    baseline_row = rows[0] if rows else {}
    md = ranking_markdown(rows, baseline_row, args.top)
    out_md = Path(args.out_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(md, encoding="utf-8")
    print(md, end="")
    print(
        f"written {len(rows)} rows to {out_csv} and ranking to {out_md} "
        f"in {time.time() - t0:.1f}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
