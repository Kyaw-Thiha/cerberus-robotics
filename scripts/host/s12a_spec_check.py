#!/usr/bin/env python3
"""Name-based observation/action contract check: a training-env spec against the pipeline's policy contract.

This is the check the session-12 owner asked for before any PPO deployment: the exported policy consumes an
observation vector whose *meaning* depends on term order, per-term dimensions, the joint NAMES in policy order,
the action scale and the default-pose offset. Anything positional that is off will look like "the policy does not
walk" in the house and will look fine in a tensor-shape test.

Inputs
  ``--spec``    the training environment's dump (``policy/locomotion/core/policy_spec.py`` /
                ``play.py --dump-spec``; Track B's ``obs_spec.json``): ``obs_groups.<group>.terms[].{name,dim,...}``
                plus ``action_dim``, ``action_terms``, ``joint_names_policy_order``, ``default_joint_pos``.
  ``--contract`` the pipeline's YAML contract (``common/cerberus_policies/contracts/<name>.yaml``):
                ``observation.terms[].{name,dim}``, ``height_scan.grid``, ``action.{dim,scale,use_default_offset}``,
                ``joints.order``, ``control.{sim_dt_s,decimation,policy_rate_hz}``.

It prints one line per check with AGREES / DIFFERS / UNVERIFIED and exits 1 when any check DIFFERS. UNVERIFIED is
reported rather than assumed: the height-scan convention (sign, offset, row order) is a real open question and the
contract itself marks it unverified, so the check must not pretend to have settled it.

Usage::

    python3 scripts/host/s12a_spec_check.py --spec obs_spec.json \
        --contract common/cerberus_policies/contracts/heightscan_ppo_v1.yaml [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

AGREES, DIFFERS, UNVERIFIED = "AGREES", "DIFFERS", "UNVERIFIED"


def _load_yaml(path: Path) -> dict[str, Any]:
    import yaml

    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _terms(spec: dict[str, Any], group: str) -> list[dict[str, Any]]:
    groups = spec.get("obs_groups") or {}
    if group in groups:
        return list(groups[group].get("terms") or [])
    return list(spec.get("terms") or [])


def check(spec: dict[str, Any], contract: dict[str, Any], *, group: str = "policy") -> list[dict[str, Any]]:
    """Every check as ``{"check", "status", "detail"}``; the caller prints them and exits on DIFFERS."""
    rows: list[dict[str, Any]] = []

    spec_terms = _terms(spec, group)
    contract_terms = list((contract.get("observation") or {}).get("terms") or [])
    spec_names = [str(t.get("name")) for t in spec_terms]
    contract_names = [str(t.get("name")) for t in contract_terms]
    rows.append({
        "check": "observation term names in order",
        "status": AGREES if spec_names == contract_names else DIFFERS,
        "detail": {"training": spec_names, "pipeline": contract_names},
    })
    spec_dims = {str(t.get("name")): int(t.get("dim") or 0) for t in spec_terms}
    contract_dims = {str(t.get("name")): int(t.get("dim") or 0) for t in contract_terms}
    mismatched = {n: (spec_dims[n], contract_dims[n]) for n in spec_dims.keys() & contract_dims.keys()
                  if spec_dims[n] != contract_dims[n]}
    rows.append({
        "check": "observation per-term dimensions",
        "status": AGREES if not mismatched else DIFFERS,
        "detail": mismatched or "every shared term has the same size",
    })
    spec_total = sum(spec_dims.values())
    contract_total = int((contract.get("observation") or {}).get("total_dim") or sum(contract_dims.values()))
    rows.append({
        "check": "observation total dimension",
        "status": AGREES if spec_total == contract_total else DIFFERS,
        "detail": {"training": spec_total, "pipeline": contract_total},
    })

    joints_spec = [str(n) for n in (spec.get("joint_names_policy_order") or [])]
    joints_contract = [str(n) for n in ((contract.get("joints") or {}).get("order") or [])]
    rows.append({
        "check": "joint names in policy order",
        "status": AGREES if joints_spec == joints_contract else DIFFERS,
        "detail": {"training": joints_spec, "pipeline": joints_contract},
    })

    action = contract.get("action") or {}
    terms = spec.get("action_terms") or {}
    joint_action = next(iter(terms.values()), {}) if terms else {}
    rows.append({
        "check": "action dim",
        "status": AGREES if int(spec.get("action_dim") or 0) == int(action.get("dim") or -1) else DIFFERS,
        "detail": {"training": spec.get("action_dim"), "pipeline": action.get("dim")},
    })
    scale_ok = (joint_action.get("scale") is None or action.get("scale") is None
                or float(joint_action["scale"]) == float(action["scale"]))
    rows.append({
        "check": "action scale",
        "status": AGREES if scale_ok else DIFFERS,
        "detail": {"training": joint_action.get("scale"), "pipeline": action.get("scale")},
    })
    offset_ok = bool(joint_action.get("use_default_offset")) == bool(action.get("use_default_offset"))
    rows.append({
        "check": "action uses the default-pose offset",
        "status": AGREES if offset_ok else DIFFERS,
        "detail": {"training": joint_action.get("use_default_offset"),
                   "pipeline": action.get("use_default_offset")},
    })

    control = contract.get("control") or {}
    spec_control = spec.get("control") or {}
    rate = int(round(1.0 / (float(spec_control.get("sim_dt_s") or 0.005) * int(spec_control.get("decimation") or 4))))
    rows.append({
        "check": "policy rate",
        "status": AGREES if rate == int(control.get("policy_rate_hz") or -1) else DIFFERS,
        "detail": {"training": rate, "pipeline": control.get("policy_rate_hz")},
    })

    scan = next((t for t in contract_terms if str(t.get("name")) == "height_scan"), None)
    if scan is not None:
        grid = (contract.get("height_scan") or {}).get("grid") or {}
        cells = (grid.get("rows") or 0) * (grid.get("cols") or 0)
        rows.append({
            "check": "height-scan cell count",
            "status": AGREES if cells == int(spec_dims.get("height_scan") or -1) else DIFFERS,
            "detail": {"training": spec_dims.get("height_scan"), "pipeline": cells},
        })
        rows.append({
            "check": "height-scan convention (sign/offset/row order)",
            "status": UNVERIFIED,
            "detail": (contract.get("height_scan") or {}).get("convention_status")
            or "the contract does not state a convention status",
        })
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--spec", required=True, help="training-env obs/action spec JSON")
    parser.add_argument("--contract", required=True, help="pipeline policy contract YAML")
    parser.add_argument("--group", default="policy", help="obs group name in the spec (default: policy)")
    parser.add_argument("--json", dest="json_out", default=None)
    args = parser.parse_args(argv)

    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    contract = _load_yaml(Path(args.contract))
    rows = check(spec, contract, group=args.group)
    width = max(len(r["check"]) for r in rows)
    for row in rows:
        print(f"{row['status']:<9} {row['check']:<{width}}  {json.dumps(row['detail'])[:400]}")
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    return 1 if any(r["status"] == DIFFERS for r in rows) else 0


if __name__ == "__main__":
    sys.exit(main())
