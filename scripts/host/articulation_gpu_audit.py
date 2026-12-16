#!/usr/bin/env python3
"""Launch the Box A articulation GPU audit from inside the Isaac Lab container.

UNRUN on the CPU laptop (UNTESTED IN SIMULATOR): this wrapper only puts the repo root on ``sys.path`` and calls
the lazy-import ``common.cerberus_worlds.compiler.articulation_audit.gpu_stage.main``. Each candidate is loaded as
the AUDITED OBJECT from the audit record (isolated scene-object reference or model USD, never the whole
interaction scene as one articulation). ``--usd`` is an optional box-local interaction-scene override. Exact
commands and honesty labels are in ``docs/articulation_audit_runbook.md``.

Usage (same launcher pattern as ``scripts/host/compiler_smoke.py``)::

    $ISAACLAB_PATH/isaaclab.sh -p scripts/host/articulation_gpu_audit.py \
        --usd <scene>/start_result_interaction.usd --audit <audit.json> --out-dir <gpu_results_dir> --headless
"""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]


def main(argv: list[str] | None = None) -> int:
    if str(_REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(_REPO_ROOT))
    from common.cerberus_worlds.compiler.articulation_audit.gpu_stage import (
        main as gpu_main,
    )

    return gpu_main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
