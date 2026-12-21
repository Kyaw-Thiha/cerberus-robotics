#!/usr/bin/env python3
"""Run the teacher train/eval entry points with a variant teacher.yaml (never edits teacher.yaml).

Usage: python scripts/box_g/teacher_variant_entry.py --teacher-config V.yaml {train|eval} [script args...]
Patches ``staged_reset_buffer.DEFAULT_TEACHER_CONFIG`` before the target script imports env_cfg and,
for an L3 variant carrying ``box_g_l3.zero_handle_friction``, zeroes the handle friction event on
the loaded env cfg. Simulator behaviour is UNTESTED IN SIMULATOR.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import yaml

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.box_g import boxg_common as common

TARGETS = {
    "train": "scripts/train_articulated_open_teacher.py",
    "eval": "scripts/eval_teacher.py",
}


def _install_zero_handle_friction_patch() -> None:
    import common.cerberus_compat.cfg_registry as registry

    original = registry.load_env_cfg

    def patched(task: str):
        cfg = original(task)
        if not common.zero_out_handle_friction_cfg(cfg):
            raise RuntimeError("L3 zero_handle_friction: env cfg has no cabinet_physics_material params")
        return cfg

    registry.load_env_cfg = patched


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
    cfg_data = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    if common.zero_handle_friction_requested(cfg_data):
        _install_zero_handle_friction_patch()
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
