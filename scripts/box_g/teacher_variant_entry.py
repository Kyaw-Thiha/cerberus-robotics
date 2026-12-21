#!/usr/bin/env python3
"""Run the teacher train/eval entry points with a variant teacher.yaml (never edits teacher.yaml).

Usage: python scripts/box_g/teacher_variant_entry.py --teacher-config V.yaml {train|eval} [script args...]
Patches ``staged_reset_buffer.DEFAULT_TEACHER_CONFIG`` before the target script imports env_cfg.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

TARGETS = {
    "train": "scripts/train_articulated_open_teacher.py",
    "eval": "scripts/eval_teacher.py",
}


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if "--teacher-config" not in args:
        print("usage: teacher_variant_entry.py --teacher-config V.yaml {train|eval} [args...]", file=sys.stderr)
        return 2
    idx = args.index("--teacher-config")
    config_path = Path(args[idx + 1]).resolve()
    del args[idx:idx + 2]
    if not args or args[0] not in TARGETS:
        print(f"expected target in {sorted(TARGETS)}", file=sys.stderr)
        return 2
    target = args.pop(0)
    if not config_path.is_file():
        print(f"teacher config not found: {config_path}", file=sys.stderr)
        return 2
    import policy.manipulation.skills.articulated_open.staged_reset_buffer as srb

    srb.DEFAULT_TEACHER_CONFIG = config_path
    script = _REPO_ROOT / TARGETS[target]
    spec = importlib.util.spec_from_file_location(f"_boxg_{target}_entry", script)
    if spec is None or spec.loader is None:
        print(f"cannot load {script}", file=sys.stderr)
        return 2
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return int(module.main(args))


if __name__ == "__main__":
    raise SystemExit(main())
