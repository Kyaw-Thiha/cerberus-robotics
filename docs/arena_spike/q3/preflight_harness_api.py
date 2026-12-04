#!/usr/bin/env python3
"""Run the shared GA attribute preflight over the NEW Track Q3 harness (CPU, no simulator).

`scripts/host/preflight_ga_api.py` scans a fixed FILES list. The S1 harness is new, and it uses three receivers the
shared list does not know (`sensor`, `ee`, `cube`). This wrapper reuses that script's AST collector and checker
unchanged, adds the receivers and the file, and exits 1 on any miss. It exists so the q13 failure class (a Lab
attribute that no import check sees) cannot reach the box through the harness.

    python docs/arena_spike/q3/preflight_harness_api.py --lab-root <IsaacLab/source>
"""

from __future__ import annotations

import argparse
import pathlib
import re
import sys

REPO = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "scripts" / "host"))

import preflight_ga_api as pf

EXTRA_RECEIVERS = {
    "sensor": ("isaaclab/isaaclab/sensors/contact_sensor/base_contact_sensor_data.py",),
    "ee": (
        "isaaclab/isaaclab/sensors/frame_transformer/frame_transformer_data.py",
        "isaaclab/isaaclab/sensors/frame_transformer/base_frame_transformer_data.py",
    ),
    "cube": (
        "isaaclab_physx/isaaclab_physx/assets/rigid_object/rigid_object_data.py",
        "isaaclab/isaaclab/assets/rigid_object/base_rigid_object_data.py",
    ),
    "cube1": (
        "isaaclab_physx/isaaclab_physx/assets/rigid_object/rigid_object_data.py",
        "isaaclab/isaaclab/assets/rigid_object/base_rigid_object_data.py",
    ),
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lab-root", default="/home/kevin/cerberus-q-scratch/lab/source")
    ap.add_argument("--root", default=str(REPO))
    args = ap.parse_args()
    lab = pathlib.Path(args.lab_root)
    if not lab.is_dir():
        print(f"[skip] no Lab source at {lab}; cannot check attribute chains", file=sys.stderr)
        return 1
    receivers = {**pf.RECEIVERS, **EXTRA_RECEIVERS}
    files = ["docs/arena_spike/q3/s1_harness.py"]
    cache: dict[str, str] = {}
    misses, checked = [], 0
    for rel in files:
        path = pathlib.Path(args.root) / rel
        if not path.exists():
            print(f"[skip] {rel}: absent")
            continue
        # collect() reads pf.RECEIVERS, so hand it the merged mapping for the duration of the call.
        saved = pf.RECEIVERS
        pf.RECEIVERS = receivers
        try:
            chains = pf.collect(path)
        finally:
            pf.RECEIVERS = saved
        for srcs, attr, line, fname in chains:
            texts = []
            for src in srcs:
                if src not in cache:
                    f = lab / src
                    cache[src] = f.read_text(errors="ignore") if f.exists() else ""
                texts.append(cache[src])
            if not any(texts):
                misses.append((fname, line, attr, f"{srcs} missing"))
                continue
            checked += 1
            found = any(re.search(rf"\b{re.escape(attr)}\b", t) for t in texts)
            print(f"{'ok' if found else 'MISS':4s} {fname}:{line}  "
                  f"{', '.join(s.split('/')[-1] for s in srcs)} :: {attr}")
            if not found:
                misses.append((fname, line, attr, srcs))
    print(f"\nchecked {checked} attribute chains, {len(misses)} missing")
    for m in misses:
        print("MISS", m)
    return 1 if misses else 0


if __name__ == "__main__":
    raise SystemExit(main())
