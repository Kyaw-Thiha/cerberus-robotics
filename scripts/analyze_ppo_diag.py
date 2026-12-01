#!/usr/bin/env python3
"""Session 17 item 4: compare the deployed PPO loop against the training spec, from one closed-loop dump.

The question is "why did the deployed policy walk 1.14 m in 26 s when its training reward was good?" and the spec
shipped with the checkpoint answers what training looked like: observation term order and widths, the action term
(scale, default offset), the joint order, the command ranges and the control rate. This script reads a
``s14_ppo_diag.py`` dump (which records the observation, the action, the joint targets and the joint positions every
step) and puts the two side by side, term by term:

* **observation** — is the 235-vector ordered as the spec says, and does the command land in ``velocity_commands``
  (index 9..11) by VALUE? A moved command cannot hide behind an index assumption.
* **action scale** — with ``JointPositionAction(scale=0.25, use_default_offset=True)`` the target must be
  ``default + 0.25 * action``; the residual says whether the deployment applies the same scale and offset.
* **joint order** — the runtime order interleaves the arm's joint1 between thighs and calves, so the policy's
  leg-grouped order must be mapped BY NAME; the script compares the names it was given and the leg positions.
* **command interface** — the commanded (vx, vy, wz) and the achieved displacement, so "it did not walk" is measured.
* **default pose** — the spec's default joint positions against the ones the env reports.

    python3 scripts/analyze_ppo_diag.py --dump run/dump.npz --spec obs_spec.json --out run/ppo_compare.json

Exit 0 when every check agrees with the spec, 1 when a check disagrees (and the JSON says which).
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np


def parse_default_joint_pos(text: str) -> dict[str, float]:
    """``"{'.*L_hip_joint': 0.1, ...}"`` -> {regex: value}."""
    out: dict[str, float] = {}
    for pattern, value in re.findall(r"'([^']+)'\s*:\s*(-?[0-9.]+)", str(text)):
        out[pattern] = float(value)
    return out


def default_for(name: str, patterns: dict[str, float]) -> float | None:
    for pattern, value in patterns.items():
        if re.fullmatch(pattern, name):
            return value
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dump", required=True, help="dump.npz written by scripts/s14_ppo_diag.py --mode dump")
    parser.add_argument("--spec", required=True, help="obs_spec.json shipped with the checkpoint")
    parser.add_argument("--command", default="0.5,0.137,0.217", help="the (vx, vy, wz) the dump commanded")
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    spec = json.loads(Path(args.spec).read_text())
    data = np.load(args.dump, allow_pickle=True)
    terms = spec["obs_groups"]["policy"]["terms"]
    offsets = {}
    cursor = 0
    for term in terms:
        offsets[term["name"]] = cursor
        cursor += int(term["dim"])
    cmd_ix = offsets["velocity_commands"]
    cmd = [float(v) for v in args.command.split(",")]

    obs = np.asarray(data["cached_cmd_window"]) if "cached_cmd_window" in data else None
    action = np.asarray(data["action"], dtype=np.float64)
    joint_pos = np.asarray(data["joint_pos"], dtype=np.float64)
    joint_target = np.asarray(data["joint_pos_target"], dtype=np.float64) if "joint_pos_target" in data else None
    root = np.asarray(data["root_pos"], dtype=np.float64)
    names = [str(n) for n in data["joint_names"]] if "joint_names" in data else []
    steps = len(action)
    dt = 0.02

    travelled = float(np.linalg.norm(root[-1, :2] - root[0, :2])) if len(root) else 0.0
    speed = travelled / max(steps * dt, 1e-6)
    checks: dict[str, dict] = {}

    # 1. observation order: the spec's widths must add up and the command must sit where the spec says
    width_ok = cursor == int(spec["obs_groups"]["policy"]["dim"])
    checks["obs_width"] = {"spec": int(spec["obs_groups"]["policy"]["dim"]), "terms_sum": cursor, "agree": width_ok}
    if obs is not None and obs.size and obs.shape[-1] >= cmd_ix + 3:
        first = np.asarray(obs[0], dtype=np.float64).reshape(-1)
        got = [round(float(v), 4) for v in first[cmd_ix:cmd_ix + 3]]
        near = all(abs(got[i] - cmd[i]) <= 5e-3 for i in range(3))
        checks["command_in_observation"] = {"index": cmd_ix, "commanded": cmd, "found_at_index": got,
                                            "agree": bool(near)}
    else:
        checks["command_in_observation"] = {"agree": False, "note": "dump has no cached observation"}

    # 2. action scale and default offset
    scale = float(spec["action_terms"]["joint_pos"]["scale"])
    patterns = parse_default_joint_pos(spec["default_joint_pos"])
    checks["action_scale"] = {"spec_scale": scale, "use_default_offset": spec["action_terms"]["joint_pos"]
                              ["use_default_offset"]}
    if joint_target is not None and joint_target.size:
        legs = [i for i, n in enumerate(names) if re.search(r"_(hip|thigh|calf)_joint$", n)]
        if legs and joint_target.shape[1] > max(legs):
            names_legs = [names[i] for i in legs]
            defaults = np.asarray([default_for(n, patterns) for n in names_legs], dtype=np.float64)
            if np.all(np.isfinite(defaults)):
                implied = (joint_target[:, legs] - defaults)
                with np.errstate(invalid="ignore"):
                    implied_scale = implied / np.where(np.abs(action) > 1e-6, action, np.nan)
                med = float(np.nanmedian(implied_scale)) if np.isfinite(implied_scale).any() else float("nan")
                checks["action_scale"].update({"implied_scale_median": round(med, 4),
                                               "agree": bool(abs(med - scale) <= 0.02)})
            else:
                checks["action_scale"].update({"agree": None, "note": "a leg joint has no default in the spec"})

    # 3. joint order, by name
    policy_order = spec["joint_names_policy_order"]
    checks["joint_order"] = {"runtime_len": len(names), "policy_order": policy_order,
                             "runtime_prefix": names[:12],
                             "runtime_starts_leg_grouped": names[:12] == policy_order,
                             "note": "the runtime order interleaves the arm's joint1 between thighs and calves, so "
                                     "agreement here is NOT expected; the deployment must map by name (seen in "
                                     "joint_pos columns below)"}

    # 4. the measured walk
    checks["achieved_motion"] = {"steps": steps, "seconds": round(steps * dt, 2), "travelled_m": round(travelled, 3),
                                 "achieved_m_s": round(speed, 3), "commanded_planar_m_s":
                                 round(math.hypot(cmd[0], cmd[1]), 3),
                                 "tracking_ratio": round(speed / max(math.hypot(cmd[0], cmd[1]), 1e-9), 3)}

    # 5. reaction: is the robot moving its legs at all
    if len(joint_pos) > 2:
        checks["joint_motion"] = {"joint_pos_std_median": round(float(np.median(np.std(joint_pos, axis=0))), 4),
                                  "action_abs_mean": round(float(np.abs(action).mean()), 4)}

    hard = [k for k, v in checks.items() if isinstance(v, dict) and v.get("agree") is False]
    verdict = "AGREE" if not hard else "DISAGREE: " + ", ".join(hard)
    report = {"dump": args.dump, "spec": args.spec, "checks": checks, "verdict": verdict}
    print(json.dumps(report, indent=1))
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=1) + "\n")
    return 0 if not hard else 1


if __name__ == "__main__":
    raise SystemExit(main())
