#!/usr/bin/env python3
"""Preflight: every Lab attribute the recorder/harness touches must exist in the GA source tree.

Why this exists: q13 died on a leftover `robot.data.net_forces_w` that no import check can see and that the geometry
unit tests never executed. This scans the *attribute chains* our code uses, maps the receiver to a Lab data class by
name, and greps the GA tree for the attribute there. It imports nothing from Lab and needs no simulator.

    python scripts/host/preflight_ga_api.py --lab-root /path/to/IsaacLab/source

Exit code 1 on any miss.
"""
from __future__ import annotations

import argparse
import ast
import pathlib
import re
import sys

# receiver name -> (subdir, class file/name in the GA tree)
# Each receiver maps to every file that may declare its data fields: the backend implementation plus the
# backend-agnostic base class the property is actually documented on.
RECEIVERS: dict[str, tuple[str, ...]] = {
    "_robot": (
        "isaaclab_physx/isaaclab_physx/assets/articulation/articulation_data.py",
        "isaaclab/isaaclab/assets/articulation/base_articulation_data.py",
    ),
    "robot": (
        "isaaclab_physx/isaaclab_physx/assets/articulation/articulation_data.py",
        "isaaclab/isaaclab/assets/articulation/base_articulation_data.py",
    ),
    "_sensor": ("isaaclab/isaaclab/sensors/contact_sensor/base_contact_sensor_data.py",),
    "_cube": (
        "isaaclab_physx/isaaclab_physx/assets/rigid_object/rigid_object_data.py",
        "isaaclab/isaaclab/assets/rigid_object/base_rigid_object_data.py",
    ),
    "obj": (
        "isaaclab_physx/isaaclab_physx/assets/rigid_object/rigid_object_data.py",
        "isaaclab/isaaclab/assets/rigid_object/base_rigid_object_data.py",
    ),
}
FILES = [
    "scripts/arena_mimic_go2_arx5.py",
    "docs/arena_spike/control_a_franka.py",
    "docs/arena_spike/q8_hold_ab.py",
]


def collect(path: pathlib.Path) -> list[tuple[str, str, int]]:
    """(receiver class file, attribute, line) for every `<receiver>.data.<attr>` chain."""
    tree = ast.parse(path.read_text())
    out = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Attribute):
            continue
        # match X.data.attr
        base = node.value
        if isinstance(base, ast.Attribute) and base.attr == "data" and isinstance(base.value, ast.Name):
            recv = base.value.id
            if recv in RECEIVERS:
                out.append((RECEIVERS[recv], node.attr, node.lineno, path.name))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lab-root", default="/home/kevin/cerberus-q-scratch/lab/source")
    ap.add_argument("--root", default=".")
    a = ap.parse_args()
    lab = pathlib.Path(a.lab_root)
    cache: dict[str, str] = {}
    misses, checked = [], 0
    for rel in FILES:
        p = pathlib.Path(a.root) / rel
        if not p.exists():
            print(f"[skip] {rel}: absent")
            continue
        for srcs, attr, line, fname in collect(p):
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
            # The PhysX data classes build many fields through the pointer-offset wrapper, so a plain
            # `def name` / `name:` is not always there; a word-boundary mention in any declaring file is the
            # strongest cheap evidence, and it still fails for names those classes never mention (net_forces_w).
            found = any(re.search(rf"\b{re.escape(attr)}\b", t) for t in texts)
            status = "ok" if found else "MISS"
            print(f"{status:4s} {fname}:{line}  {', '.join(s.split('/')[-1] for s in srcs)} :: {attr}")
            if not found:
                misses.append((fname, line, attr, srcs))
    print(f"\nchecked {checked} attribute chains, {len(misses)} missing")
    for m in misses:
        print("MISS", m)
    return 1 if misses else 0


if __name__ == "__main__":
    sys.exit(main())
