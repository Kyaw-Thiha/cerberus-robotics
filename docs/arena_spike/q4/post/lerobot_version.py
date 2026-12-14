#!/usr/bin/env python3
"""Which LeRobot codebase version must we write, v2.1 or the trainer's? (PLAN Rung 4, brief item 3.)

Two independent probes, both cheap and CPU-only:

* **installed**: import ``lerobot`` and read ``CODEBASE_VERSION`` from its dataset module. This is the writer/reader
  a training run would actually use on the machine that runs this script.
* **clone**: read the local lerobot checkout with ``git describe`` and take ``CODEBASE_VERSION`` out of its source
  with an AST-free regex. This is the fallback when ``lerobot`` is not installed (the Isaac image ships without it:
  ``docs/arena_mimic_check.md:564``) and it is evidence, not memory: the value and the file:line are printed.

The trainer question (MEASURED, 2026-12-07):
* ``grep -rn lerobot pixi.toml pyproject.toml policy/`` finds nothing: this repo does not provision a LeRobot trainer.
* ``/home/kevin/Documents/Projects/lerobot`` is ``v0.4.1-3-gb464d9f8b`` and its ``CODEBASE_VERSION = "v3.0"``
  (``src/lerobot/datasets/lerobot_dataset.py:79``).
* ``docs/arena_mimic_check.md:394`` records the trainer LeRobot as 0.7.1, also ``v3.0``, and that it *refuses* v2.1.

So the target is **v3.0**; Arena 0.4.0's own converter writes v2.1 and is the wrong target.

Usage:
    python docs/arena_spike/q4/post/lerobot_version.py [--clone PATH] [--json PATH] [--expect v3.0]

Exit codes: 0 probes agree on the expected version; 1 probes disagree or are missing; 2 bad arguments.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

DEFAULT_CLONE = Path("/home/kevin/Documents/Projects/lerobot")
DEFAULT_EXPECT = "v3.0"
_VERSION_RE = re.compile(r'^[ \t]*CODEBASE_VERSION[ \t]*=[ \t]*"([^"]+)"', re.MULTILINE)
_CANDIDATE_FILES = ("src/lerobot/datasets/lerobot_dataset.py", "src/lerobot/datasets/dataset_metadata.py")


def probe_installed() -> dict:
    """CODEBASE_VERSION of the importable ``lerobot`` (the trainer's reader, if it is provable)."""
    out: dict = {"probe": "installed"}
    try:
        import lerobot  # noqa: F401
    except Exception as exc:  # noqa: BLE001 - absence is the finding, not an error
        out.update(installed=False, reason=f"{type(exc).__name__}: {exc}")
        return out
    out["installed"] = True
    try:
        from importlib import metadata

        out["version"] = metadata.version("lerobot")
    except Exception as exc:  # noqa: BLE001
        out["version"] = None
        out["version_error"] = f"{type(exc).__name__}: {exc}"
    for module_name, attr in (("lerobot.datasets.lerobot_dataset", "CODEBASE_VERSION"),
                              ("lerobot.datasets.dataset_metadata", "CODEBASE_VERSION")):
        try:
            module = __import__(module_name, fromlist=[attr])
        except Exception as exc:  # noqa: BLE001 - report the module that was missing, try the next
            out.setdefault("module_errors", {})[module_name] = f"{type(exc).__name__}: {exc}"
            continue
        out["codebase_version"] = getattr(module, attr)
        out["codebase_version_from"] = f"{Path(module.__file__).name}:{attr}"
        break
    return out


def probe_clone(root: str | Path | None) -> dict:
    """CODEBASE_VERSION read out of a local lerobot checkout's source, plus its git description."""
    out: dict = {"probe": "clone"}
    if not root:
        out.update(found=False, reason="no --clone given")
        return out
    root = Path(root)
    if not (root / ".git").exists() and not root.is_dir():
        out.update(found=False, root=str(root), reason="not a directory")
        return out
    out["root"] = str(root)
    try:
        proc = subprocess.run(["git", "-C", str(root), "describe", "--tags", "--always"], capture_output=True,
                              text=True, timeout=30, check=False)
        out["git_describe"] = (proc.stdout or "").strip() or None
        proc = subprocess.run(["git", "-C", str(root), "log", "-1", "--format=%H %ci"], capture_output=True,
                              text=True, timeout=30, check=False)
        out["git_head"] = (proc.stdout or "").strip() or None
    except Exception as exc:  # noqa: BLE001 - git absent is not fatal
        out["git_error"] = f"{type(exc).__name__}: {exc}"
    for rel in _CANDIDATE_FILES:
        path = root / rel
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        match = _VERSION_RE.search(text)
        if match:
            line = text[: match.start()].count("\n") + 1
            out.update(found=True, codebase_version=match.group(1), source=f"{rel}:{line}")
            return out
    out.update(found=False, reason="CODEBASE_VERSION not found in " + ", ".join(_CANDIDATE_FILES))
    return out


def verdict(installed: dict, clone: dict, expect: str = DEFAULT_EXPECT) -> dict:
    """Do the probes agree with each other and with the version the converter is about to write?"""
    seen = {k: v.get("codebase_version") for k, v in (("installed", installed), ("clone", clone))
            if v.get("codebase_version")}
    checks, failures = [], []
    if not seen:
        failures.append("no probe found a lerobot CODEBASE_VERSION (install lerobot or pass --clone)")
    for name, value in seen.items():
        checks.append(f"{name}.codebase_version={value}")
        if value != expect:
            failures.append(f"{name} is {value}, the converter writes {expect}")
    if len(set(seen.values())) > 1:
        failures.append(f"probes disagree: {seen}")
    return {"expect": expect, "versions": seen, "checks": checks, "failures": failures, "ok": not failures}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clone", default=str(DEFAULT_CLONE), help="local lerobot checkout ('' to skip)")
    ap.add_argument("--expect", default=DEFAULT_EXPECT)
    ap.add_argument("--json", default="", help="write the probe document here")
    args = ap.parse_args(argv)

    doc = {"probe": "lerobot_version", "expect": args.expect,
           "installed": probe_installed(), "clone": probe_clone(args.clone or None)}
    doc["verdict"] = verdict(doc["installed"], doc["clone"], args.expect)
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(doc, indent=2) + "\n")
    print(json.dumps(doc, indent=2))
    return 0 if doc["verdict"]["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
