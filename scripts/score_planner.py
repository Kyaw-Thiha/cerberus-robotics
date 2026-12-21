#!/usr/bin/env python3
"""Score the language planner on the 30-instruction test set.

    python3 scripts/score_planner.py --backend table
    python3 scripts/score_planner.py --backend llm --fixtures <recorded_outputs.json>

The ``llm`` mode replays recorded model outputs from the fixtures file; no live model is called (NOT RUN live).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from planning.task_orchestrator.core.skills import load_registry
from planning.task_orchestrator.planner.core.config import load_planner_config
from planning.task_orchestrator.planner.core.factory import build_language_planner
from planning.task_orchestrator.planner.core.llm_backend import LLMPlanner
from planning.task_orchestrator.planner.core.scene import load_scene_graph
from planning.task_orchestrator.planner.core.scoring import ScoreSummary, score_planner
from planning.task_orchestrator.planner.core.types import StepList

_FIXTURES_DIR = _REPO_ROOT / "planning" / "task_orchestrator" / "planner" / "tests" / "fixtures"
DEFAULT_SET = _FIXTURES_DIR / "instructions.json"
DEFAULT_SCENE = _FIXTURES_DIR / "scene_kitchen.json"


def _resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else _REPO_ROOT / p


class _FixedOutputClient:
    def __init__(self, raw: str):
        self.raw = raw

    def complete(self, prompt: str, *, temperature: float = 0.0, max_tokens: int | None = None) -> str:
        return self.raw


class _RecordedOutputsPlanner:
    """LLM backend replayed from recorded raw outputs keyed by instruction text (never a live call)."""

    name = "llm"

    def __init__(self, outputs: dict[str, str], config: dict[str, Any]):
        self.outputs = outputs
        self.config = config
        self.max_steps = int(config["max_steps"])

    def plan(self, instruction: str, scene: Any, skills: Any) -> StepList:
        if instruction not in self.outputs:
            return StepList.rejection("no recorded model output for this instruction")
        return LLMPlanner(_FixedOutputClient(self.outputs[instruction]), self.config).plan(instruction, scene, skills)


def _load_entries(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    entries = data.get("instructions") if isinstance(data, dict) else None
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"{path}: expected an 'instructions' list")
    return entries


def _llm_fixture_entries(entries: list[dict[str, Any]], fixtures_path: Path) -> tuple[list[dict[str, Any]],
                                                                                      dict[str, str]]:
    data = json.loads(fixtures_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("schema") != "cerberus.chain.llm_recorded_outputs/1":
        raise ValueError(f"{fixtures_path}: expected schema cerberus.chain.llm_recorded_outputs/1")
    cases = data.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError(f"{fixtures_path}: expected a non-empty 'cases' list")
    by_id = {str(e["id"]): e for e in entries}
    selected: list[dict[str, Any]] = []
    outputs: dict[str, str] = {}
    seen: set[str] = set()
    for case in cases:
        if not isinstance(case, dict):
            raise ValueError(f"{fixtures_path}: each case must be an object")
        iid = str(case.get("instruction_id", ""))
        if iid not in by_id:
            raise ValueError(f"{fixtures_path}: unknown instruction_id {iid!r}")
        if iid in seen:
            raise ValueError(f"{fixtures_path}: duplicate instruction_id {iid!r}")
        if "instruction" in case and case["instruction"] != by_id[iid]["instruction"]:
            raise ValueError(f"{fixtures_path}: instruction text mismatch for {iid!r}")
        raw = case.get("raw_output")
        if not isinstance(raw, str):
            raise ValueError(f"{fixtures_path}: case {iid!r} needs a string raw_output")
        seen.add(iid)
        selected.append(by_id[iid])
        outputs[by_id[iid]["instruction"]] = raw
    return selected, outputs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backend", required=True, choices=("table", "llm"))
    parser.add_argument("--fixtures", default=None,
                        help="recorded model outputs JSON; required for --backend llm, ignored for table")
    parser.add_argument("--set", default=str(DEFAULT_SET), help="instruction test set JSON")
    parser.add_argument("--scene", default=str(DEFAULT_SCENE), help="scene graph JSON")
    parser.add_argument("--skills", default=str(_REPO_ROOT / "planning" / "task_orchestrator" / "skill_registry.json"))
    parser.add_argument("--config", default=None, help="planner config YAML (default configs/planning/planner.yaml)")
    parser.add_argument("--details", action="store_true", help="include per-case scores in the JSON output")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = load_planner_config(args.config)
    scene = load_scene_graph(_resolve(args.scene))
    skills = load_registry(_resolve(args.skills))
    entries = _load_entries(_resolve(args.set))
    if args.backend == "table":
        planner = build_language_planner(cfg, name="table")
        summary: ScoreSummary = score_planner(planner, entries, scene, skills, backend="table",
                                              max_steps=int(cfg["max_steps"]))
    else:
        if not args.fixtures:
            parser.error("--backend llm requires --fixtures <recorded_outputs.json> (no live model route configured)")
        selected, outputs = _llm_fixture_entries(entries, _resolve(args.fixtures))
        planner = _RecordedOutputsPlanner(outputs, cfg)
        summary = score_planner(planner, selected, scene, skills, backend="llm", max_steps=int(cfg["max_steps"]))
    print(json.dumps(summary.to_dict(include_cases=args.details), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
