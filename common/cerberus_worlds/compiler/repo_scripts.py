"""Load a flat script module by path (``scripts/host/extract_doors.py``) without touching ``sys.path``.

Several reusable implementations in this repo live as flat scripts under ``scripts/`` (``extract_doors``,
``open_doors``, ``run_tour``, ``scene_materials_to_preview``), not as importable packages: they were written as pods
entry points. Tests get them onto ``sys.path`` through ``pytest.ini``, but a library module (this compiler) must not
depend on the caller's ``sys.path`` -- measured failure: ``ModuleNotFoundError: No module named 'extract_doors'`` when
the compiler ran through ``python -m`` instead of pytest, which silently downgraded door extraction to the gap fallback.

A file-path import is explicit, works from any cwd, and gives each script its own module object (the same script may be
imported here and by a test; both get the same code).
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_CACHE: dict[str, object] = {}


def repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def load_script(name: str, relative_path: str | None = None):
    """Import ``scripts/<relative_path or name>.py`` as module ``name`` (cached)."""
    if name in _CACHE:
        return _CACHE[name]
    path = repo_root() / "scripts" / (relative_path or f"{name}.py")
    if not path.is_file():
        raise ModuleNotFoundError(f"{path} does not exist (looked for script {name!r})")
    spec = importlib.util.spec_from_file_location(f"_cerberus_script_{name}", path)
    if spec is None or spec.loader is None:  # pragma: no cover
        raise ImportError(f"cannot build an import spec for {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    _CACHE[name] = module
    return module
