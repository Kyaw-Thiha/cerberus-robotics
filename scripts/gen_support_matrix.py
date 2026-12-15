#!/usr/bin/env python3
"""Generate docs/support_matrix.md from skills, algorithms, combos config and cell JSONs (CPU-only).

Contract-test flags: pass ``--contract-flags`` (JSON mapping or pytest --junitxml file) or omit it to run
each adapter's pure contract check (imports/calls the adapter; no heavy imports). Only meaningful
(skill, algorithm, data_source) combinations from policy/manipulation/eval/support_matrix.yaml are emitted
unless ``--all-combos`` is given.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from policy.manipulation.algorithms.base import available_algorithms
from policy.manipulation.datasets.schema import DATA_SOURCES
from policy.manipulation.eval.support_matrix import (
    adapter_contract_checks,
    load_contract_flags,
    load_skill_names,
    render_support_matrix,
)

DEFAULT_OUT = "docs/support_matrix.md"
DEFAULT_RESULTS_DIR = "outputs/support_matrix"
DEFAULT_COMBINATIONS = "policy/manipulation/eval/support_matrix.yaml"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=DEFAULT_OUT, help="markdown output path")
    parser.add_argument(
        "--results-dir",
        default=DEFAULT_RESULTS_DIR,
        help="directory of per-cell result JSONs (absent/empty => every cell NOT RUN)",
    )
    parser.add_argument(
        "--skills",
        nargs="*",
        default=None,
        help="plain list of skill/task names (omit to read the skill registry)",
    )
    parser.add_argument(
        "--skills-root",
        default="policy/manipulation/skills",
        help="skills root used when --skills is omitted",
    )
    parser.add_argument(
        "--algorithms",
        nargs="*",
        default=None,
        help="algorithm names (omit for the algorithm registry)",
    )
    parser.add_argument(
        "--data-sources",
        nargs="*",
        default=None,
        help="data_source values (omit for all schema sources)",
    )
    parser.add_argument(
        "--contract-flags",
        default=None,
        help="JSON mapping algorithm -> bool, or a pytest --junitxml file (omit: run adapter contract checks)",
    )
    parser.add_argument("--pinned-configs", default=None, help="JSON file mapping algorithm -> config hash")
    parser.add_argument(
        "--combinations-config",
        default=DEFAULT_COMBINATIONS,
        help="YAML config of allowed (skill, algorithm, data_source) combinations (default: %(default)s)",
    )
    parser.add_argument(
        "--all-combos",
        action="store_true",
        help="ignore the combinations config and emit the full Cartesian product",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        skills = load_skill_names(skills_root=_REPO_ROOT / args.skills_root, explicit=args.skills)
    except Exception as exc:  # noqa: BLE001 - actionable CLI error
        print(f"error: {exc}", file=sys.stderr)
        return 2
    algorithms = args.algorithms if args.algorithms is not None else available_algorithms()
    data_sources = args.data_sources if args.data_sources is not None else list(DATA_SOURCES)
    results_dir = Path(args.results_dir)
    if not results_dir.is_absolute():
        results_dir = _REPO_ROOT / results_dir
    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = _REPO_ROOT / out_path
    if args.contract_flags:
        cf_path = Path(args.contract_flags)
        if not cf_path.is_absolute():
            cf_path = _REPO_ROOT / cf_path
        contract_flags = load_contract_flags(cf_path, algorithms=algorithms)
    else:
        contract_flags = adapter_contract_checks(algorithms)
    combinations_config: Path | None
    if args.all_combos:
        combinations_config = None
    else:
        combinations_config = Path(args.combinations_config)
        if not combinations_config.is_absolute():
            combinations_config = _REPO_ROOT / combinations_config
    try:
        text = render_support_matrix(
            skills=skills,
            algorithms=algorithms,
            results_dir=results_dir,
            data_sources=data_sources,
            contract_flags=contract_flags,
            pinned_configs=args.pinned_configs,
            combinations_config=combinations_config,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"error: {exc}", file=sys.stderr)
        return 2
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text)
    print(f"wrote {out_path} ({len(text.splitlines())} lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
