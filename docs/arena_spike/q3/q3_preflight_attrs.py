#!/usr/bin/env python3
"""Preflight the Lab attribute chains the E-series code uses, with the shared checker's own logic.

`scripts/host/preflight_ga_api.py` scans a fixed file list; the E-series added files that read Lab data
(`robot.data.joint_pos`, `robot.data.joint_pos_target`). This wrapper imports that script's `RECEIVERS` and
`collect()` and scans the q3 files too, so the preflight covers what will actually run on the box. It does not modify
the shared checker.

    python3 docs/arena_spike/q3/q3_preflight_attrs.py --lab-root /path/to/IsaacLab/source
"""

from __future__ import annotations

import argparse
import importlib.util
import pathlib
import re
import sys

REPO = pathlib.Path(__file__).resolve().parents[3]
SHARED = REPO / "scripts/host/preflight_ga_api.py"
FILES = [
    "scripts/arena_mimic_go2_arx5.py",
    "docs/arena_spike/q3/q3_arena_run.py",
    "docs/arena_spike/q3/q3_contacts.py",
    "docs/arena_spike/q3/q3_arena_driver.py",
]


def load_shared():
    spec = importlib.util.spec_from_file_location("preflight_ga_api", SHARED)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lab-root", default="/home/kevin/cerberus-q-scratch/lab/source")
    ap.add_argument("--root", default=str(REPO))
    args = ap.parse_args()
    shared = load_shared()
    lab = pathlib.Path(args.lab_root)
    cache: dict[str, str] = {}
    misses, checked = [], 0
    for rel in FILES:
        p = pathlib.Path(args.root) / rel
        if not p.exists():
            print(f"[skip] {rel}: absent")
            continue
        for srcs, attr, line, fname in shared.collect(p):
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
    sys.exit(main())
