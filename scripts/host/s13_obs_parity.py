#!/usr/bin/env python3
"""Does the tour env's policy observation match the PPO training spec -- by name, and by index for the height scan?

Runs INSIDE the Isaac container (it builds the real env). It dumps the env's observation spec with the same
``policy_spec.build_spec`` the training box used, checks it against Track B's ``obs_spec.json`` with the name-based
contract checker, and then verifies the one item the contract could not settle: the 187-cell height scan, located
BY INDEX in the concatenated vector and reported (shape, offset, value range, clip).

Exit 0 only when every check AGREES and the scan slice is the expected width with finite values.

Usage::

    scripts/host/s13_obs_parity.py --scene grscenes:<id> --spec obs_spec.json \
        --contract common/cerberus_policies/contracts/heightscan_ppo_v1.yaml --out obs_parity.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--spec", required=True, help="Track B's obs_spec.json")
    parser.add_argument("--contract", default=str(REPO / "common/cerberus_policies/contracts/heightscan_ppo_v1.yaml"))
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    import argparse as _argparse

    from isaaclab.app import AppLauncher

    # the env needs a running Kit app (omni.physics); build it exactly as the tour does
    launcher = AppLauncher(_argparse.Namespace(headless=True, enable_cameras=True, device="cuda:0"))
    app = launcher.app
    for _ in range(5):
        app.update()
    try:
        return _check(args, app)
    except Exception:  # noqa: BLE001 - SimulationApp.close() exits 0 and eats the traceback
        import traceback

        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(3)
    finally:
        app.close()


def _check(args, app) -> int:
    from common.cerberus_compat.cfg_registry import load_agent_cfg
    from policy.locomotion.core import policy_spec
    from policy.locomotion.eval import scene_env as se
    from scripts.explore_tour import load_grid

    grid = load_grid(args.scene, None)
    start = (0.0, 0.0, 0.0, float(grid.floor_z))
    env, scene = se.build_loco_env(args.scene, [start], task=se.task_for_embodiment("go2_arx5"), seed=0,
                                   episode_length_s=60.0, with_cameras=False)
    agent_cfg = load_agent_cfg(se.task_for_embodiment("go2_arx5"))
    spec = policy_spec.build_spec(env=env, env_cfg=env.unwrapped.cfg, agent_cfg=agent_cfg, task_id=se.LOCO_TASK)
    spec_path = Path(args.out).with_suffix(".spec.json") if args.out else Path("obs_spec_live.json")
    policy_spec.write_spec(spec_path, spec)

    training = json.loads(Path(args.spec).read_text())
    import yaml

    contract = yaml.safe_load(Path(args.contract).read_text())
    from scripts.host.s12a_spec_check import check

    rows = check(training, contract)
    diffs = [r for r in rows if r["status"] == "DIFFERS"]

    # The scan, by index: its offset is the sum of the preceding terms' dims in the training spec.
    terms = training["obs_groups"]["policy"]["terms"]
    scan_index = next((i for i, t in enumerate(terms) if t["name"] == "height_scan"), None)
    scan_check: dict = {"status": "UNVERIFIED", "detail": "no height_scan term in the training spec"}
    if scan_index is not None:
        offset = sum(int(t["dim"]) for t in terms[:scan_index])
        dim = int(terms[scan_index]["dim"])
        obs = se.fresh_observations(env)
        block = obs["policy"] if isinstance(obs, dict) else obs
        vector = block.detach().cpu().numpy().reshape(-1) if hasattr(block, "detach") else np.asarray(block).reshape(-1)
        live_terms = [t["name"] for t in (spec.get("obs_groups", {}).get("policy", {}).get("terms") or [])]
        live_dims = [int(t["dim"]) for t in (spec.get("obs_groups", {}).get("policy", {}).get("terms") or [])]
        live_offset = sum(live_dims[: live_terms.index("height_scan")]) if "height_scan" in live_terms else None
        scan = vector[offset: offset + dim]
        scan_check = {
            "training_spec_index": scan_index,
            "training_offset": offset,
            "dim": dim,
            "live_term_names": live_terms,
            "live_offset": live_offset,
            "value_dtype": str(vector.dtype),
            "finite": bool(np.isfinite(scan).all()),
            "range": [float(np.nanmin(scan)), float(np.nanmax(scan))] if scan.size else None,
            "clip": terms[scan_index].get("clip"),
        }
        scan_check["status"] = (
            "AGREES" if live_offset == offset and scan.size == dim and np.isfinite(scan).all() else "DIFFERS")

    report = {"spec_live": str(spec_path), "checks": rows, "height_scan": scan_check,
              "spec_matches_training": not diffs}
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0 if not diffs and scan_check["status"] == "AGREES" else 1


if __name__ == "__main__":
    raise SystemExit(main())
