#!/usr/bin/env python3
"""Read the wave budget row from the Hyperstack ledger and derive the cap overrides.

Pure python (stdlib only): no API calls, no secrets, no network.  The ledger rows carry
name/id/flavour/price/timestamps only (never keys).  One ``budget`` row is appended per wave by
the coordinator; the runbook tells an unattended agent to READ that row and never to append
per-box rows.  This helper derives the three env-var overrides the Hyperstack wrapper guard
reads (``HYPERSTACK_MAX_HOURS``, ``HYPERSTACK_TOTAL_HOURS``, ``HYPERSTACK_TOTAL_SPEND``) from
that row plus the current ledger usage, and REFUSES (non-zero exit) when the requested box would
push the wave past its approved USD or hour ceiling.

Ledger usage follows ``scripts/host/hyperstack_lib.sh:hs_usage``: every ``create``/``delete``
pair is billed ``price * hours alive``; an open VM is billed from its create timestamp to ``now``.

Budget row fields (aliases accepted):
  * ``cap_usd`` (or ``usd``)            -- USD approved for this wave
  * ``hours_cap`` (or ``cap_hours``/``hours``) -- hours approved for this wave
  * ``cumulative_usd_before`` / ``cumulative_hours_before`` -- ledger baseline at grant time;
    when absent the baseline is computed from ledger rows up to the budget row's ``ts``.
  * ``track`` / ``name`` -- optional selector with ``--track``/``--wave``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Iterable, Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_PRICE_PER_HOUR = 1.086559
TS_FORMAT = "%Y-%m-%dT%H:%M:%SZ"


class BudgetRefused(RuntimeError):
    """Refused because the wave budget is missing or would be exceeded."""


def _parse_ts(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        return datetime.strptime(value, TS_FORMAT).replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def load_ledger(path: str | Path) -> list[dict[str, Any]]:
    """Read JSONL rows, skipping malformed lines."""
    p = Path(path)
    if not p.is_file():
        raise BudgetRefused(f"ledger not found: {p}")
    rows: list[dict[str, Any]] = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


def ledger_usage(
    rows: Iterable[Mapping[str, Any]],
    *,
    now: datetime | None = None,
    until: datetime | None = None,
) -> dict[str, float]:
    """Return ``{"spend_usd", "hours"}`` using the wrapper's price x time-alive arithmetic."""
    now = now or datetime.now(timezone.utc)
    open_since: dict[str, tuple[datetime, float]] = {}
    closed_spend = 0.0
    closed_hours = 0.0
    ordered: list[tuple[datetime, Mapping[str, Any]]] = []
    for row in rows:
        ts = _parse_ts(row.get("ts"))
        if ts is None:
            continue
        if until is not None and ts > until:
            continue
        ordered.append((ts, row))
    ordered.sort(key=lambda item: item[0])
    for ts, row in ordered:
        action = row.get("action")
        name = row.get("name")
        if action == "create":
            try:
                price = float(row.get("price", 0) or 0)
            except (TypeError, ValueError):
                price = 0.0
            open_since[str(name)] = (ts, price)
        elif action == "delete" and str(name) in open_since:
            start, price = open_since.pop(str(name))
            secs = (ts - start).total_seconds()
            closed_spend += price * secs / 3600.0
            closed_hours += secs / 3600.0
    end = until if until is not None else now
    open_spend = 0.0
    open_hours = 0.0
    for start, price in open_since.values():
        secs = max(0.0, (end - start).total_seconds())
        open_spend += price * secs / 3600.0
        open_hours += secs / 3600.0
    return {
        "spend_usd": closed_spend + open_spend,
        "hours": closed_hours + open_hours,
        "open_vms": sorted(open_since),
    }


def _first_number(row: Mapping[str, Any], names: Iterable[str], label: str) -> float:
    for name in names:
        if name in row and row[name] is not None:
            try:
                value = float(row[name])
            except (TypeError, ValueError) as exc:
                raise BudgetRefused(f"budget row {label} {name!r} is not numeric: {row[name]!r}") from exc
            if not math.isfinite(value) or value < 0.0:
                raise BudgetRefused(f"budget row {label} {name!r} must be finite and >= 0")
            return value
    raise BudgetRefused(f"budget row is missing {label} ({'/'.join(names)})")


def select_budget_row(
    rows: Iterable[Mapping[str, Any]],
    *,
    track: str | None = None,
    wave: str | None = None,
) -> dict[str, Any]:
    """Pick the latest ``budget`` row (optionally filtered by track/wave name)."""
    candidates: list[tuple[datetime, Mapping[str, Any]]] = []
    for row in rows:
        if row.get("action") != "budget":
            continue
        if track is not None and str(row.get("track", "")) != track:
            continue
        if wave is not None and wave not in (str(row.get("name", "")), str(row.get("track", ""))):
            continue
        ts = _parse_ts(row.get("ts"))
        if ts is None:
            continue
        candidates.append((ts, row))
    if not candidates:
        detail = f" (track={track!r}, wave={wave!r})" if (track or wave) else ""
        raise BudgetRefused(
            f"no budget row in the ledger{detail}; STOP and ask the coordinator to append ONE "
            "wave budget row (do not append per-box rows)"
        )
    candidates.sort(key=lambda item: item[0])
    return dict(candidates[-1][1])


def compute_plan(
    ledger_path: str | Path,
    *,
    box_hours: float,
    price_per_hour: float = DEFAULT_PRICE_PER_HOUR,
    track: str | None = None,
    wave: str | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Compute the guard overrides; raise :class:`BudgetRefused` when the wave cannot afford the box."""
    hours_req = float(box_hours)
    price = float(price_per_hour)
    if not math.isfinite(hours_req) or hours_req <= 0.0:
        raise BudgetRefused(f"--box-hours must be finite and > 0, got {box_hours!r}")
    if not math.isfinite(price) or price <= 0.0:
        raise BudgetRefused(f"--price must be finite and > 0, got {price_per_hour!r}")
    rows = load_ledger(ledger_path)
    budget = select_budget_row(rows, track=track, wave=wave)
    cap_usd = _first_number(budget, ("cap_usd", "usd"), "USD cap")
    cap_hours = _first_number(budget, ("hours_cap", "cap_hours", "hours"), "hours cap")

    row_ts = _parse_ts(budget.get("ts")) or (now or datetime.now(timezone.utc))
    if "cumulative_usd_before" in budget:
        base_usd = _first_number(budget, ("cumulative_usd_before",), "baseline USD")
    else:
        base_usd = ledger_usage(rows, now=row_ts, until=row_ts)["spend_usd"]
    if "cumulative_hours_before" in budget:
        base_hours = _first_number(budget, ("cumulative_hours_before",), "baseline hours")
    else:
        base_hours = ledger_usage(rows, now=row_ts, until=row_ts)["hours"]

    now_dt = now or datetime.now(timezone.utc)
    usage = ledger_usage(rows, now=now_dt)
    current_usd = usage["spend_usd"]
    current_hours = usage["hours"]
    ceiling_usd = base_usd + cap_usd
    ceiling_hours = base_hours + cap_hours
    remaining_usd = ceiling_usd - current_usd
    remaining_hours = ceiling_hours - current_hours
    box_usd = hours_req * price

    if current_usd > ceiling_usd + 1e-9:
        raise BudgetRefused(
            f"wave already spent ${current_usd:.2f} of its ${ceiling_usd:.2f} ceiling; STOP and report"
        )
    if current_hours > ceiling_hours + 1e-9:
        raise BudgetRefused(
            f"wave already used {current_hours:.2f} h of its {ceiling_hours:.2f} h ceiling; STOP and report"
        )
    if box_usd > remaining_usd + 1e-9:
        raise BudgetRefused(
            f"requested box {hours_req:g} h = ${box_usd:.2f} would exceed the wave USD ceiling: "
            f"${current_usd:.2f} spent of ${ceiling_usd:.2f} (+${remaining_usd:.2f} left); STOP and report"
        )
    if hours_req > remaining_hours + 1e-9:
        raise BudgetRefused(
            f"requested box {hours_req:g} h would exceed the wave hour ceiling: "
            f"{current_hours:.2f} h spent of {ceiling_hours:.2f} h ({remaining_hours:.2f} h left); STOP and report"
        )

    def _fmt(value: float) -> str:
        return f"{value:.6f}".rstrip("0").rstrip(".")

    overrides = {
        "HYPERSTACK_MAX_HOURS": _fmt(hours_req),
        "HYPERSTACK_TOTAL_HOURS": _fmt(ceiling_hours),
        "HYPERSTACK_TOTAL_SPEND": f"{ceiling_usd:.2f}",
    }
    return {
        "schema": "cerberus.box_a.budget_plan/1",
        "allowed": True,
        "box_hours": hours_req,
        "price_per_hour": price,
        "box_usd": round(box_usd, 4),
        "budget_row": {
            "ts": budget.get("ts"),
            "name": budget.get("name"),
            "track": budget.get("track"),
            "cap_usd": cap_usd,
            "hours_cap": cap_hours,
            "baseline_usd": base_usd,
            "baseline_hours": base_hours,
        },
        "ledger": {
            "spend_usd": round(current_usd, 4),
            "hours": round(current_hours, 4),
            "ceiling_usd": ceiling_usd,
            "ceiling_hours": ceiling_hours,
            "remaining_usd": round(remaining_usd, 4),
            "remaining_hours": round(remaining_hours, 4),
            "open_vms": usage["open_vms"],
        },
        "overrides": overrides,
    }


def format_shell(plan: Mapping[str, Any]) -> str:
    """Eval-able ``export`` lines (numbers only; no secrets)."""
    lines = []
    for key in ("HYPERSTACK_MAX_HOURS", "HYPERSTACK_TOTAL_HOURS", "HYPERSTACK_TOTAL_SPEND"):
        value = str(plan["overrides"][key])
        if not all(ch.isdigit() or ch in "." for ch in value):
            raise ValueError(f"non-numeric override {key}={value!r}")
        lines.append(f"export {key}={value}")
    return "\n".join(lines) + "\n"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    plan = sub.add_parser("plan", help="derive the cap overrides from the ledger")
    plan.add_argument("--ledger", required=True, type=Path)
    plan.add_argument("--box-hours", "--hours", dest="box_hours", required=True, type=float)
    plan.add_argument("--price", type=float, default=DEFAULT_PRICE_PER_HOUR)
    plan.add_argument("--track", default=None)
    plan.add_argument("--wave", default=None)
    plan.add_argument("--now", default=None, help="ISO timestamp override for open-VM billing")
    plan.add_argument("--format", choices=("shell", "json"), default="shell")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    now = _parse_ts(args.now) if args.now else None
    if args.now and now is None:
        print(f"[budget-guard] ERROR: bad --now timestamp {args.now!r}", file=sys.stderr)
        return 2
    try:
        plan = compute_plan(
            args.ledger,
            box_hours=args.box_hours,
            price_per_hour=args.price,
            track=args.track,
            wave=args.wave,
            now=now,
        )
    except BudgetRefused as exc:
        print(f"[budget-guard] REFUSED: {exc}", file=sys.stderr)
        return 3
    if args.format == "json":
        print(json.dumps(plan, indent=2, sort_keys=True))
    else:
        sys.stdout.write(format_shell(plan))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
