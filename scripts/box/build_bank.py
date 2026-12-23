#!/usr/bin/env python3
"""Build the arm trajectory bank (A3 builder) and write a result JSON."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.box import job_common as jc


def build_plan(args, defaults):
    data = defaults["data_dir"]
    bank = defaults["bank_dir"]
    hdf5 = defaults["hdf5"]
    scripted = str(Path(data) / "box_d" / "demos" / "pick_place_scripted" / "pick_place_scripted.hdf5")
    dart = str(Path(data) / "box_k_dart" / "demos" / "pick_place_dart" / "pick_place_dart.hdf5")
    drawer_s19 = defaults["drawer_dataset"]
    drawer_it300 = str(Path(data) / "box_k" / "il" / "drawer_it300_rollouts")
    argv = [
        sys.executable, "-m", "policy.locomotion.arm_trajectory_bank",
        "--scripted-hdf5", scripted,
        "--dart-hdf5", dart,
        "--drawer-s19", drawer_s19,
        "--drawer-it300", drawer_it300,
        "--out-dir", bank,
    ]
    return {
        "config_files": ["policy/locomotion/arm_trajectory_bank/builder.py"],
        "parameters": {
            "sources": {"scripted": scripted, "dart": dart, "drawer_s19": drawer_s19,
                        "drawer_it300": drawer_it300},
            "bank_dir": bank,
        },
        "commands": [{"name": "build_bank", "argv": argv, "output_dir": bank}],
        "notes": ["CPU builder from A3; sources missing on laptop -> NOT RUN here",
                  f"hdf5_default={hdf5}"],
    }


def main(argv=None):
    ap = jc.common_parser(__doc__)
    args = ap.parse_args(argv)
    defaults = jc.resolve_defaults(args)
    return jc.finalize("build_bank", build_plan(args, defaults), args, defaults)


if __name__ == "__main__":
    raise SystemExit(main())
