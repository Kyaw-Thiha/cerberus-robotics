"""Repo-root pytest harness for CPU-only torch environments without Isaac Lab.

On the GPU box (Isaac Lab installed) and on the laptop default env (no torch), this is a
no-op. In the CPU torch venv (torch installed, no ``isaaclab_tasks``), pytest 9's package
collector imports ``policy/locomotion/__init__.py`` (which registers Isaac Lab tasks) for
any test under that directory. We expose the package directories as namespace-like modules so
the port's pure/torch-CPU tests import their modules without executing the task-registration
__init__ (which only matters in the simulator).
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent


def _cpu_torch_without_isaaclab() -> bool:
    return (
        importlib.util.find_spec("torch") is not None
        and importlib.util.find_spec("isaaclab_tasks") is None
    )


def _expose_package_without_init(name: str, directory: Path) -> None:
    if name in sys.modules:
        return
    module = types.ModuleType(name)
    module.__path__ = [str(directory)]
    sys.modules[name] = module


if _cpu_torch_without_isaaclab():
    _loc_dir = _REPO_ROOT / "policy" / "locomotion"
    # pytest 9 resolves this package as top-level ``locomotion`` because ``policy`` has no __init__.
    _expose_package_without_init("locomotion", _loc_dir)
    _expose_package_without_init("policy", _REPO_ROOT / "policy")
    _expose_package_without_init("policy.locomotion", _loc_dir)
    _expose_package_without_init("policy.locomotion.plugins", _loc_dir / "plugins")
