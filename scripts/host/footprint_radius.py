#!/usr/bin/env python3
"""Print the planning radius of a footprint JSON (hull max norm + margin). One number, no side effects."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


def radius_of(path: str | Path) -> float:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    hull = np.asarray(data["hull"], dtype=float)
    return float(np.linalg.norm(hull, axis=1).max()) + float(data.get("margin_m", 0.10))


if __name__ == "__main__":
    print(f"{radius_of(sys.argv[1]):.3f}")
