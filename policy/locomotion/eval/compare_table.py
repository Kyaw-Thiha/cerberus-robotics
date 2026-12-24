#!/usr/bin/env python3
"""Compare flat and terrain test JSON files as two markdown tables (rates with n and Wilson 95%)."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[3]


def _rate_cell(row: dict[str, Any] | None, count_key: str, rate_key: str, wilson_key: str) -> str:
    if row is None:
        return "not run"
    wilson = row.get(wilson_key) or {}
    n = row.get("n", wilson.get("n"))
    rate = row.get(rate_key)
    lo = wilson.get("wilson_lo")
    hi = wilson.get("wilson_hi")
    if rate is None or lo is None or hi is None:
        return f"n={n}"
    return f"{float(rate):.3f} [{float(lo):.3f}, {float(hi):.3f}] n={n}"


def _scenarios(payload: dict[str, Any]) -> tuple[str, dict[str, dict[str, Any]]]:
    bodies = payload.get("bodies") or {}
    if not bodies:
        return "", {}
    body = payload.get("body") or next(iter(bodies))
    return str(body), bodies[body].get("scenarios") or bodies[body].get("cells") or {}


def label_from_body(body: str) -> str:
    match = re.search(r"(v\d+(?:_\d+)?)$", body)
    return match.group(1).replace("_", ".") if match else body


def _row_order() -> tuple[list[str], list[str]]:
    flat = [
        "standing_normal",
        "standing_low",
        "standing_low_holdable",
        "standing_floor",
        "standing_high",
        "walking_stowed",
        "walking_look",
        "walking_reach",
        "walking_stretched_0p3kg",
        "replay_path_old",
        "replay_path_true",
        "old_official",
    ]
    terrain = [
        "stairs_05_up",
        "stairs_05_down",
        "stairs_05_diag",
        "stairs_10_up",
        "stairs_10_down",
        "stairs_10_diag",
        "stairs_15_up",
        "stairs_15_down",
        "stairs_15_diag",
        "stairs_20_up",
        "stairs_20_down",
        "stairs_20_diag",
        "box_10",
        "box_20",
        "box_30",
        "box_40",
        "rough_easy",
        "rough_hard",
    ]
    return flat, terrain


def _run_cell(row: dict[str, Any] | None, rate_specs: list[tuple[str, str, str]], extra: list[Any]) -> str:
    if row is None:
        return "not run"
    lines = [_rate_cell(row, *spec) for spec in rate_specs]
    lines.extend(formatter(row) for formatter in extra)
    return "<br>".join(lines)


def _table_multi(
    columns: dict[str, dict[str, Any]],
    rows: list[tuple[str, str]],
    rate_specs: list[tuple[str, str, str]],
    extra: list[Any],
) -> str:
    header = "| scenario / cell | " + " | ".join(columns) + " |"
    sep = "| --- | " + " | ".join("---" for _ in columns) + " |"
    lines = [header, sep]
    for display, key in rows:
        cells = [_run_cell(scenarios.get(key), rate_specs, extra) for scenarios in columns.values()]
        lines.append(f"| {display} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _fmt_metric(value: Any, unit: str, n: Any = None, digits: int = 2) -> str:
    if value is None:
        shown = f"n={n}" if n is not None else ""
        return f"n/a {shown}".strip()
    text = f"{float(value):.{digits}f}{(' ' + unit) if unit else ''}"
    return f"{text} (n={n})" if n is not None else text


def _hand_position_cm(row: dict[str, Any]) -> str:
    pos = row.get("hand_position_error_m") or {}
    value = pos.get("median")
    return f"hand pos med {_fmt_metric(None if value is None else float(value) * 100.0, 'cm', row.get('n'))}"


def _hand_angle_deg(row: dict[str, Any]) -> str:
    ang = row.get("hand_orientation_error_deg") or {}
    return f"hand angle med {_fmt_metric(ang.get('median'), 'deg', row.get('n'))}"


def _tilt(row: dict[str, Any]) -> dict[str, Any]:
    return row.get("tilt_deg") or {}


def _signed_mean_roll(row: dict[str, Any]) -> str:
    report = _tilt(row).get("roll_report") or {}
    value = report.get("signed_mean_roll_deg")
    if value is None:
        value = (_tilt(row).get("mean_roll") or {}).get("mean")
    return f"roll signed mean {_fmt_metric(value, 'deg', row.get('n'))}"


def _mean_size_roll(row: dict[str, Any]) -> str:
    report = _tilt(row).get("roll_report") or {}
    value = report.get("mean_size_roll_deg")
    if value is None:
        value = _tilt(row).get("mean_abs_roll_deg")
    return f"roll mean size {_fmt_metric(value, 'deg', row.get('n'))}"


def _share_above_5(row: dict[str, Any]) -> str:
    report = _tilt(row).get("roll_report") or {}
    value = report.get("share_time_above_5_deg")
    text = "n/a (S23 JSON has no roll_report)" if value is None else f"{float(value):.3f}"
    return f"roll >5 deg share {text} (n={row.get('n')})"


def _terrain_crossing(row: dict[str, Any]) -> str:
    n = row.get("crossing_time_n")
    return f"crossing med {_fmt_metric(row.get('median_crossing_time_s'), 's', n)}"


def _terrain_signed_roll(row: dict[str, Any]) -> str:
    value = row.get("signed_mean_roll_deg")
    if value is None:
        value = (_tilt(row).get("mean_roll") or {}).get("mean")
    n = row.get("tilt_samples", row.get("n"))
    return f"signed mean roll {_fmt_metric(value, 'deg', n)}"


FLAT_ROW_DISPLAY = {
    "replay_path_old": "demo path, 2.5x speed (replay_path_old)",
    "replay_path_true": "demo path, recorded speed (replay_path_true)",
}


def flat_table(columns: dict[str, dict[str, Any]], body_label: str = "body") -> str:
    flat_order, _ = _row_order()
    names = set()
    for scenarios in columns.values():
        names.update(scenarios)
    ordered = [n for n in flat_order if n in names] + sorted(names - set(flat_order))
    rows = [(FLAT_ROW_DISPLAY.get(name, name), name) for name in ordered]
    out = _table_multi(
        columns,
        rows,
        [
            ("reached", "reached_rate", "reached_wilson"),
            ("no_fall", "no_fall_rate", "no_fall_wilson"),
        ],
        [_hand_position_cm, _hand_angle_deg, _signed_mean_roll, _mean_size_roll, _share_above_5],
    )
    return (
        "### Flat tests (" + body_label + "): reached / no_fall Wilson 95%, hand error, roll report\n\n" + out
    )


def terrain_table(columns: dict[str, dict[str, Any]], body_label: str = "body") -> str:
    _, terrain_order = _row_order()
    names = set()
    for scenarios in columns.values():
        names.update(scenarios)
    ordered = [n for n in terrain_order if n in names] + sorted(names - set(terrain_order))
    rows = [(name, name) for name in ordered]
    out = _table_multi(
        columns,
        rows,
        [
            ("success", "success_rate", "success_wilson"),
            ("no_fall", "no_fall_rate", "no_fall_wilson"),
        ],
        [_terrain_crossing, _terrain_signed_roll],
    )
    return (
        "### Terrain cells (" + body_label + "): success / no_fall Wilson 95%, crossing time, roll\n\n" + out
    )


def relative_terrain_entries(
    v3_cells: dict[str, dict[str, Any]],
    reference_cells: dict[str, dict[str, Any]],
    goal_cfg: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """Success drop of v3 against the reference body in each configured cell."""
    max_drop = float(goal_cfg.get("relative_max_drop", 0.10))
    entries: dict[str, dict[str, Any]] = {}
    for name in list(goal_cfg.get("relative_cells", [])) + list(goal_cfg.get("report_only", [])):
        row = v3_cells.get(name)
        ref = reference_cells.get(name)
        report_only = name in set(goal_cfg.get("report_only", []))
        if row is None or ref is None or "success_rate" not in row or "success_rate" not in ref:
            entries[name] = {
                "value": None,
                "v3": None,
                "reference": None,
                "goal": -max_drop,
                "op": ">=",
                "ok": False,
                "report_only": bool(report_only),
                "missing": True,
            }
            continue
        diff = float(row["success_rate"]) - float(ref["success_rate"])
        entries[name] = {
            "value": diff,
            "v3": float(row["success_rate"]),
            "v3_n": int(row.get("n", 0)),
            "reference": float(ref["success_rate"]),
            "reference_n": int(ref.get("n", 0)),
            "goal": -max_drop,
            "op": ">=",
            "ok": bool(diff >= -max_drop),
            "report_only": bool(report_only),
        }
    return entries


def relative_terrain_missed(entries: dict[str, dict[str, Any]]) -> list[str]:
    """Cells that fail the relative goal; report-only cells never count as missed."""
    return [name for name, entry in entries.items() if not entry.get("report_only") and not entry.get("ok")]


def relative_terrain_goals(v3_json: str | Path, reference_json: str | Path, goal_cfg: dict[str, Any]) -> dict[str, Any]:
    """Small reader for both JSON files: relative success entries for the configured cells."""
    v3_payload = json.loads(Path(v3_json).read_text(encoding="utf-8"))
    ref_payload = json.loads(Path(reference_json).read_text(encoding="utf-8"))
    _, v3_cells = _scenarios(v3_payload)
    ref_body, ref_cells = _scenarios(ref_payload)
    entries = relative_terrain_entries(v3_cells, ref_cells, goal_cfg)
    missed = relative_terrain_missed(entries)
    return {
        "v3": str(v3_json),
        "reference": str(reference_json),
        "reference_body": ref_body,
        "entries": entries,
        "missed": missed,
        "goals_met": not missed,
    }


def _load_named(items: list[str] | None, pattern: str, directory: Path, kind_key: str) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if items:
        for item in items:
            label, path = str(item).split("=", 1)
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            _body, rows = _scenarios(data)
            out[label] = rows
        return out
    for path in sorted(directory.glob(pattern)):
        data = json.loads(path.read_text(encoding="utf-8"))
        body, rows = _scenarios(data)
        if not rows:
            continue
        label = body if not body else label_from_body(body)
        out[label] = rows
        del kind_key
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", default="outputs/s24_status/tests", help="directory with body_test_*.json and terrain_test_*.json")
    ap.add_argument("--flat", action="append", default=None, help="LABEL=PATH body_test JSON (repeatable)")
    ap.add_argument("--terrain", action="append", default=None, help="LABEL=PATH terrain_test JSON (repeatable)")
    ap.add_argument("--reference-label", default="v2.1", help="column label of the terrain reference body")
    args = ap.parse_args(argv)
    directory = Path(args.dir)
    flat = _load_named(args.flat, "body_test_*.json", directory, "flat")
    terrain = _load_named(args.terrain, "terrain_test_*.json", directory, "terrain")
    if flat:
        print(flat_table(flat))
        print()
    if terrain:
        print(terrain_table(terrain))
        ref_label = next((label for label in terrain if label == args.reference_label), None)
        v3_label = next((label for label in terrain if label == "v3"), None)
        if ref_label is not None and v3_label is not None:
            cfg = None
            try:
                import yaml

                cfg = yaml.safe_load((Path(__file__).with_name("configs") / "terrain_test.yaml").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                cfg = None
            if cfg:
                entries = relative_terrain_entries(terrain[v3_label], terrain[ref_label], cfg["goals"])
                lines = ["", "### Terrain goals: v3 success minus v2.1 (allowed drop 0.10; report-only cells listed)", ""]
                lines.append("| cell | v3 | v2.1 | diff | ok |")
                lines.append("| --- | --- | --- | --- | --- |")
                for name, entry in entries.items():
                    if entry["value"] is None:
                        lines.append(f"| {name} | not run | not run | - | {entry['ok']} |")
                    else:
                        lines.append(
                            f"| {name} | {entry['v3']:.3f} n={entry['v3_n']} | "
                            f"{entry['reference']:.3f} n={entry['reference_n']} | "
                            f"{entry['value']:+.3f} | {'report' if entry['report_only'] else entry['ok']} |"
                        )
                print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
