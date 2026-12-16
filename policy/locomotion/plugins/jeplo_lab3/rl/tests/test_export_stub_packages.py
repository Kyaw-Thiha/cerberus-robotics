"""CPU tests that export_untrained_v2 always installs its CPU-only policy package stubs.

Runs in both the laptop default env and venv_cpu (no torch import at module load). Even when
``isaaclab_tasks`` is importable (container/GPU box), the real ``policy/locomotion/__init__.py``
must not execute: it imports Isaac Lab task registration. This exporter never needs Isaac.
"""

from __future__ import annotations

import importlib
import importlib.util
import sys
import types
from pathlib import Path

_RL_DIR = Path(__file__).resolve().parents[1]
_REPO_ROOT = Path(__file__).resolve().parents[6]


def _load_export_module():
    name = "_jeplo_export_stub_packages_under_test"
    spec = importlib.util.spec_from_file_location(name, _RL_DIR / "export_untrained_v2.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


export_mod = _load_export_module()


def test_always_installs_stub_packages_even_when_isaaclab_tasks_is_importable(tmp_path, monkeypatch):
    # Make isaaclab_tasks importable (as in the container), without importing it.
    fake_pkg = tmp_path / "isaaclab_tasks"
    fake_pkg.mkdir()
    (fake_pkg / "__init__.py").write_text("# fake container package\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    importlib.invalidate_caches()
    assert importlib.util.find_spec("isaaclab_tasks") is not None

    saved = {k: v for k, v in sys.modules.items() if k == "policy" or k.startswith("policy.")}
    for name in list(saved):
        sys.modules.pop(name, None)
    try:
        export_mod._ensure_cpu_policy_packages()
        assert isinstance(sys.modules["policy"], types.ModuleType)
        loco = sys.modules["policy.locomotion"]
        assert isinstance(loco, types.ModuleType)
        assert loco.__path__ == [str(_REPO_ROOT / "policy" / "locomotion")]
        plugins = sys.modules["policy.locomotion.plugins"]
        assert plugins.__path__ == [str(_REPO_ROOT / "policy" / "locomotion" / "plugins")]
        # Submodules import through the stubs without running policy/locomotion/__init__.py
        # (which would import isaaclab_tasks and register Lab tasks).
        layout_spec = importlib.import_module("policy.locomotion.jeplo_layout.layout_spec")
        assert layout_spec.arm_aware_layout().total_obs_dim == 1051
        assert "isaaclab_tasks" not in sys.modules
    finally:
        for name in [k for k in list(sys.modules) if k == "policy" or k.startswith("policy.")]:
            if name not in saved:
                sys.modules.pop(name, None)
        sys.modules.update(saved)
