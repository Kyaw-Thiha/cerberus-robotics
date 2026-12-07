#!/usr/bin/env python3
"""Preflight the Lab attribute chains the Q4 code uses (brief section 6; CONTRACT rule 5).

`scripts/host/preflight_ga_api.py` scans a fixed file list and only understands `<receiver>.data.<attr>` for the five
receivers it maps. This wrapper imports that script's `RECEIVERS` and `collect()` and:

* scans every Q4 file that reads Lab data (plus the shared files they use) with the shared checker's own logic;
* extends the scan to `.data.<attr>` chains whose receiver the shared checker does not map, and to the chains written
  in the "Attribute chains" sections of `status/ctrl.md` / `status/phys.md`, then greps the whole Lab tree for the
  attribute name — any zero hits is a MISS;
* writes the report to `Q4/evidence/preflight_ga_api_q4.txt`; 0 missing is the gate.

    python3 docs/arena_spike/q4/q4_preflight_attrs.py [--lab-root /path/to/lab/source] [--out ...]

Exit code 1 on any miss.
"""

from __future__ import annotations

import argparse
import ast
import importlib.util
import pathlib
import re
import sys

REPO = pathlib.Path(__file__).resolve().parents[3]
Q4 = REPO / "docs/arena_spike/q4"
SHARED = REPO / "scripts/host/preflight_ga_api.py"

FILES = [
    "docs/arena_spike/q4/q4_run.py",
    "docs/arena_spike/q4/q4_rigid.py",
    "docs/arena_spike/q4/q4_hold.py",
    "docs/arena_spike/q4/q4_kin.py",
    "docs/arena_spike/q4/q4_trace.py",
    "docs/arena_spike/q4/q4_physics.py",
    "docs/arena_spike/q4/q4_readback.py",
    "docs/arena_spike/q4/q4_stills.py",
    "docs/arena_spike/q4/q4_assets.py",
    "docs/arena_spike/q4/q4_ladder_driver.py",
    "docs/arena_spike/q4/q4_fake_run.py",
    # shared files the Q4 code imports or drives
    "scripts/arena_mimic_go2_arx5.py",
    "policy/manipulation/go2_arx5_stack/waypoints.py",
]
STATUS_FILES = ["docs/arena_spike/q4/status/ctrl.md", "docs/arena_spike/q4/status/phys.md"]


def load_shared():
    spec = importlib.util.spec_from_file_location("preflight_ga_api", SHARED)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def data_chains(path: pathlib.Path) -> list[tuple[str, int, str]]:
    """Every ``<name>.data.<attr>`` chain: (receiver, line, attr). Catches receivers the shared map omits."""
    try:
        tree = ast.parse(path.read_text())
    except SyntaxError as exc:
        return [("", 0, f"SYNTAX ERROR: {exc}")]
    out = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Attribute):
            continue
        base = node.value
        if isinstance(base, ast.Attribute) and base.attr == "data" and isinstance(base.value, ast.Name):
            out.append((base.value.id, node.lineno, node.attr))
    return out


USD_CLASS = {
    "physxScene": "PhysxSceneAPI", "physxArticulation": "PhysxArticulationAPI",
    "physxRigidBody": "PhysxRigidBodyAPI", "physxCollision": "PhysxCollisionAPI",
    "physxMaterial": "PhysxMaterialAPI", "material:binding": "MaterialAPI",
    "physics:": "UsdPhysics",
}


def status_chains(path: pathlib.Path) -> list[tuple[int, str, str]]:
    """Chains written in a status file's attribute section: (line, word, kind).

    ``kind`` is ``data`` for a Python ``.data.<attr>`` chain and ``usd-schema`` for a USD/PhysX schema attribute; the
    latter is checked by the schema class the Lab source imports (``PhysxSceneAPI`` …), because the attribute string
    itself lives in the USD schema, not in the Lab Python tree.
    """
    if not path.is_file():
        return []
    out = []
    in_section = False
    for number, line in enumerate(path.read_text().splitlines(), start=1):
        if line.lstrip().startswith("#"):
            in_section = "attribute chain" in line.lower()
        if not in_section:
            continue
        for token in re.findall(r"`([^`]+)`", line):
            data = re.findall(r"\.data\.([A-Za-z_][A-Za-z0-9_]*)", token)
            for attr in data:
                out.append((number, attr, "data"))
            if data:
                continue
            for prefix, klass in USD_CLASS.items():
                if prefix in token:
                    out.append((number, klass, "usd-schema"))
                    break
            else:
                if re.fullmatch(r"[a-z_][a-z0-9_]*", token):
                    out.append((number, token, "data"))
    return out


class TreeGrep:
    """Whole-tree word search with an in-memory cache (the laptop has no Lab install, only the source tree)."""

    def __init__(self, root: pathlib.Path):
        self.files = sorted(root.rglob("*.py")) if root.is_dir() else []
        self._cache: dict[str, bool] = {}

    def has(self, word: str) -> bool:
        if word not in self._cache:
            pattern = re.compile(rf"\b{re.escape(word)}\b")
            self._cache[word] = any(pattern.search(path.read_text(errors="ignore")) for path in self.files)
        return self._cache[word]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lab-root", default="/home/kevin/cerberus-q-scratch/lab/source")
    ap.add_argument("--root", default=str(REPO))
    ap.add_argument("--out", default=str(Q4 / "evidence" / "preflight_ga_api_q4.txt"))
    ap.add_argument("--status", default=",".join(STATUS_FILES))
    args = ap.parse_args(argv)
    shared = load_shared()
    lab = pathlib.Path(args.lab_root)
    tree = TreeGrep(lab)
    lines: list[str] = []
    misses: list[str] = []
    checked = 0

    def emit(text: str) -> None:
        lines.append(text)
        print(text)

    emit(f"lab root: {lab} ({len(tree.files)} .py files)")
    for rel in FILES:
        path = pathlib.Path(args.root) / rel
        if not path.is_file():
            emit(f"[skip] {rel}: absent")
            continue
        if path.suffix != ".py":
            continue
        for srcs, attr, line, fname in shared.collect(path):
            texts = []
            for src in srcs:
                f = lab / src
                texts.append(f.read_text(errors="ignore") if f.exists() else "")
            if not any(texts):
                emit(f"MISS {fname}:{line} {attr}: mapped source files missing")
                misses.append(f"{fname}:{line} {attr}")
                continue
            checked += 1
            found = any(re.search(rf"\b{re.escape(attr)}\b", text) for text in texts)
            emit(f"{'ok' if found else 'MISS':4s} {fname}:{line} mapped :: {attr}")
            if not found:
                misses.append(f"{fname}:{line} mapped {attr}")
        mapped = {(line, attr) for _srcs, attr, line, _fname in shared.collect(path)}
        for receiver, line, attr in data_chains(path):
            if attr.startswith("SYNTAX"):
                emit(f"MISS {rel}: {attr}")
                misses.append(f"{rel}: {attr}")
                continue
            if (line, attr) in mapped:
                continue  # already checked by the shared checker against its mapped class files
            checked += 1
            found = tree.has(attr)
            emit(f"{'ok' if found else 'MISS':4s} {rel}:{line} tree :: {receiver}.data.{attr}")
            if not found:
                misses.append(f"{rel}:{line} tree {attr}")

    for rel in (args.status or "").split(","):
        rel = rel.strip()
        if not rel:
            continue
        path = pathlib.Path(args.root) / rel
        chains = status_chains(path)
        emit(f"[status] {rel}: {len(chains)} chains in the attribute section")
        for line, word, kind in chains:
            checked += 1
            found = tree.has(word)
            emit(f"{'ok' if found else 'MISS':4s} {rel}:{line} status[{kind}] :: {word}")
            if not found:
                misses.append(f"{rel}:{line} status {kind} {word}")

    emit(f"\nchecked {checked} attribute chains, {len(misses)} missing")
    for miss in misses:
        emit(f"MISS {miss}")
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    print(f"\nreport: {out}")
    return 1 if misses else 0


if __name__ == "__main__":
    sys.exit(main())
