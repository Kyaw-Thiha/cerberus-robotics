#!/usr/bin/env python3
"""Check every config-constructor keyword the S1 harness passes against the installed Lab source (CPU, no Isaac).

This is the q13 failure class one level earlier: a `Cfg(field=...)` whose field does not exist raises at env-build
time, inside Kit, on the box. The preflight only checks `.data.<attr>` chains; this checks constructor kwargs.

    python docs/arena_spike/q3/check_cfg_kwargs.py --lab-root /path/to/IsaacLab/source

Exit 1 on any unknown keyword. Classes are resolved by name across the whole source tree; fields are collected along
the base classes named inside the tree (a pragmatic MRO, enough for these cfg dataclasses).
"""

from __future__ import annotations

import argparse
import ast
import pathlib
import sys

TARGET_FILE = pathlib.Path(__file__).resolve().parent / "s1_harness.py"


def _index_classes(root: pathlib.Path) -> dict[str, tuple[set[str], tuple[str, ...]]]:
    """name -> (fields, base names) for every class in the tree."""
    out: dict[str, tuple[set[str], tuple[str, ...]]] = {}
    for path in root.rglob("*.py"):
        try:
            tree = ast.parse(path.read_text(errors="ignore"))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.ClassDef):
                continue
            fields = {s.target.id for s in node.body
                      if isinstance(s, ast.AnnAssign) and isinstance(s.target, ast.Name)}
            bases = tuple(b.id for b in node.bases if isinstance(b, ast.Name))
            if node.name in out:
                out[node.name][0].update(fields)
            else:
                out[node.name] = (fields, bases)
    return out


def _all_fields(name: str, index: dict, seen: set[str] | None = None) -> set[str]:
    seen = seen or set()
    if name in seen or name not in index:
        return set()
    seen.add(name)
    fields, bases = index[name]
    for base in bases:
        fields |= _all_fields(base, index, seen)
    return fields


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lab-root", default="/home/kevin/cerberus-q-scratch/lab/source")
    ap.add_argument("--file", default=str(TARGET_FILE))
    args = ap.parse_args()
    root = pathlib.Path(args.lab_root)
    if not root.is_dir():
        print(f"no Lab source at {root}", file=sys.stderr)
        return 1
    index = _index_classes(root)
    tree = ast.parse(pathlib.Path(args.file).read_text())
    misses, checked = [], 0
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        name = func.attr if isinstance(func, ast.Attribute) else (func.id if isinstance(func, ast.Name) else None)
        if not name:
            continue
        kwargs = {k.arg for k in node.keywords if k.arg}
        if not kwargs:
            continue
        if name not in index:
            continue
        fields = _all_fields(name, index)
        if not fields:
            continue
        checked += 1
        unknown = sorted(kwargs - fields)
        status = "ok" if not unknown else "MISS"
        print(f"{status:4s} {name}({', '.join(sorted(kwargs))})")
        if unknown:
            misses.append((node.lineno, name, unknown))
    print(f"\nchecked {checked} constructor calls, {len(misses)} with unknown keywords")
    for line, name, unknown in misses:
        print(f"MISS line {line}: {name} -> {unknown}")
    return 1 if misses else 0


if __name__ == "__main__":
    raise SystemExit(main())
