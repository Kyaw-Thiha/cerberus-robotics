#!/usr/bin/env python3
"""Write a copy of the fused robot with finger collision boxes fitted to the X5A meshes."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common.cerberus_description.finger_colliders import build_finger_usd
from common.cerberus_description.go2_arx5_spec import default_fused_usd_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=default_fused_usd_path())
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    output = args.output or args.source.with_name(args.source.stem + "_fingers" + args.source.suffix)
    counts = build_finger_usd(args.source, output)
    summary = ", ".join(f"{link}: {count}" for link, count in sorted(counts.items()))
    print(f"wrote {output} ({summary} boxes)")


if __name__ == "__main__":
    main()
