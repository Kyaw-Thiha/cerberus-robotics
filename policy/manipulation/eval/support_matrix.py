"""Support-matrix generation (deterministic) from skills, algorithms and per-cell result JSONs.

A cell is ``VALIDATED`` only if ALL of these hold:
1. the adapter contract-test passed flag is true;
2. a MEASURED reference-run JSON exists for the (algorithm, data_source) pair (label == MEASURED,
   integer successes in range, n_eval_episodes > 0);
3. a pinned config hash is present and equals the cell's ``config_hash``.

Otherwise the cell says ``NOT RUN``.  Pure python.
"""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

from policy.manipulation.algorithms.base import available_algorithms, get_algorithm
from policy.manipulation.datasets.schema import DATA_SOURCES

VALIDATED = "VALIDATED"
NOT_RUN = "NOT RUN"
EXTRA_COMPONENTS: tuple[str, ...] = ("leg_policy_v2", "place")
DEFAULT_COMBINATIONS_CONFIG = Path(__file__).with_name("support_matrix.yaml")
_DEFAULT_COMBINATIONS = object()


def load_cell_results(results_dir: str | Path | None) -> list[dict[str, Any]]:
    """Load every cell JSON in ``results_dir`` (sorted filename order); empty if absent."""
    if results_dir is None:
        return []
    path = Path(results_dir)
    if not path.is_dir():
        return []
    cells: list[dict[str, Any]] = []
    for file in sorted(path.glob("*.json")):
        data = json.loads(file.read_text())
        if not isinstance(data, dict):
            continue
        if "algorithm" in data and "data_source" in data and "label" in data:
            cells.append(data)
    return cells


def _algorithm_token_match(text: str, algorithm: str) -> bool:
    pattern = rf"(^|[._/\\\-\[\] ]){re.escape(algorithm)}($|[._/\\\-\[\] ])"
    return re.search(pattern, text) is not None


def parse_pytest_junitxml(path: str | Path) -> list[dict[str, Any]]:
    """Parse a pytest ``--junitxml`` report into a list of testcase outcome dicts (pure stdlib)."""
    tree = ET.parse(str(path))
    root = tree.getroot()
    cases: list[dict[str, Any]] = []
    for case in root.iter("testcase"):
        name = str(case.attrib.get("name", ""))
        classname = str(case.attrib.get("classname", ""))
        failure = case.find("failure")
        error = case.find("error")
        skipped = case.find("skipped")
        if failure is not None:
            outcome = "failed"
        elif error is not None:
            outcome = "error"
        elif skipped is not None:
            outcome = "skipped"
        else:
            outcome = "passed"
        cases.append(
            {
                "name": name,
                "classname": classname,
                "outcome": outcome,
            }
        )
    return cases


def contract_flags_from_junitxml(
    path: str | Path, algorithms: Sequence[str] | None = None
) -> dict[str, bool]:
    """Map each algorithm to True iff pytest recorded >=1 passed test and 0 failed/error tests for it.

    Matches testcase name/classname containing the algorithm token (e.g. parametrized ``[act]`` ids or
    per-package ``test_<algo>_package`` modules). Skipped tests neither pass nor fail an algorithm.
    """
    names = list(available_algorithms() if algorithms is None else sorted({str(a) for a in algorithms}))
    cases = parse_pytest_junitxml(path)
    flags: dict[str, bool] = {}
    for algorithm in names:
        matched = [
            case
            for case in cases
            if _algorithm_token_match(f"{case['classname']} {case['name']}", algorithm)
        ]
        passed = sum(1 for case in matched if case["outcome"] == "passed")
        failed = sum(1 for case in matched if case["outcome"] in ("failed", "error"))
        flags[algorithm] = passed >= 1 and failed == 0
    return flags


def adapter_contract_check(name: str) -> bool:
    """Pure import/call contract check for one adapter (no heavy imports; returns False on any error)."""
    try:
        adapter = get_algorithm(name)
        described = adapter.describe()
        if not isinstance(described, Mapping) or described.get("name") != name:
            return False
        if "data_source" not in set(adapter.required_dataset_fields()):
            return False
        policy = adapter.build_eval_policy("contract-check-checkpoint")
        return callable(policy)
    except Exception:  # noqa: BLE001 - a broken adapter is a failed contract check, not an exception
        return False


def adapter_contract_checks(algorithms: Sequence[str] | None = None) -> dict[str, bool]:
    """Run ``adapter_contract_check`` for every requested (default: registered) algorithm."""
    names = list(available_algorithms() if algorithms is None else sorted({str(a) for a in algorithms}))
    return {name: adapter_contract_check(name) for name in names}


def load_contract_flags(
    source: Mapping[str, Any] | str | Path | None,
    algorithms: Sequence[str] | None = None,
) -> dict[str, bool]:
    """Load ``{algorithm: bool}`` from a mapping, a JSON file, or a pytest JUnit XML file."""
    if source is None:
        return {}
    if isinstance(source, Mapping):
        return {str(k): bool(v) for k, v in source.items()}
    path = Path(source)
    if path.suffix.lower() == ".xml":
        return contract_flags_from_junitxml(path, algorithms)
    data = json.loads(path.read_text())
    if not isinstance(data, dict):
        raise ValueError(f"contract flags file {path} must contain a JSON object")
    return {str(k): bool(v) for k, v in data.items()}


def load_combinations_config(source: Mapping[str, Any] | str | Path | None) -> dict[str, Any]:
    """Load and validate the meaningful (skill, algorithm, data_source) combinations config."""
    if source is None:
        return {}
    if isinstance(source, Mapping):
        data: Any = source
    else:
        data = yaml.safe_load(Path(source).read_text()) or {}
    if not isinstance(data, Mapping) or not isinstance(data.get("combinations"), list):
        raise ValueError("support matrix combinations config must contain a 'combinations' list")
    known = set(available_algorithms())
    cleaned = []
    for idx, entry in enumerate(data["combinations"]):
        if not isinstance(entry, Mapping):
            raise ValueError(f"combinations[{idx}] must be a mapping")
        skills = entry.get("skills")
        algs = entry.get("algorithms")
        sources = entry.get("data_sources", list(DATA_SOURCES))
        if not isinstance(skills, list) or not skills or any(not isinstance(v, str) or not v for v in skills):
            raise ValueError(f"combinations[{idx}].skills must be a non-empty list of strings")
        if not isinstance(algs, list) or not algs or any(not isinstance(v, str) or not v for v in algs):
            raise ValueError(f"combinations[{idx}].algorithms must be a non-empty list of strings")
        if not isinstance(sources, list) or any(not isinstance(v, str) or not v for v in sources):
            raise ValueError(f"combinations[{idx}].data_sources must be a list of strings")
        unknown_algs = [a for a in algs if a not in known]
        if unknown_algs:
            raise ValueError(f"combinations[{idx}] references unknown algorithm(s) {unknown_algs}")
        unknown_sources = [s for s in sources if s not in DATA_SOURCES]
        if unknown_sources:
            raise ValueError(f"combinations[{idx}] references unknown data_source(s) {unknown_sources}")
        cleaned.append(
            {"skills": list(skills), "algorithms": list(algs), "data_sources": list(sources)}
        )
    raw_pending = data.get("pending_rows", [])
    if not isinstance(raw_pending, list):
        raise ValueError("support matrix combinations config 'pending_rows' must be a list")
    pending = []
    for idx, entry in enumerate(raw_pending):
        if not isinstance(entry, Mapping):
            raise ValueError(f"pending_rows[{idx}] must be a mapping")
        fields = {key: entry.get(key) for key in ("component", "algorithm", "data_source", "variant")}
        bad = [key for key, value in fields.items() if not isinstance(value, str) or not value]
        if bad:
            raise ValueError(f"pending_rows[{idx}] missing non-empty string field(s) {bad}")
        if fields["algorithm"] not in known:
            raise ValueError(f"pending_rows[{idx}] references unknown algorithm {fields['algorithm']}")
        if fields["data_source"] not in DATA_SOURCES:
            raise ValueError(f"pending_rows[{idx}] references unknown data_source {fields['data_source']}")
        note = entry.get("note", "")
        if not isinstance(note, str):
            raise ValueError(f"pending_rows[{idx}].note must be a string")
        pending.append({**fields, "note": note})
    raw_measured = data.get("measured_evidence", [])
    if not isinstance(raw_measured, list):
        raise ValueError("support matrix combinations config 'measured_evidence' must be a list")
    measured = []
    for idx, entry in enumerate(raw_measured):
        if not isinstance(entry, Mapping):
            raise ValueError(f"measured_evidence[{idx}] must be a mapping")
        fields = {key: entry.get(key) for key in ("component", "algorithm", "data_source", "status")}
        bad = [key for key, value in fields.items() if not isinstance(value, str) or not value]
        if bad:
            raise ValueError(f"measured_evidence[{idx}] missing non-empty string field(s) {bad}")
        variant = entry.get("variant", "-")
        if not isinstance(variant, str) or not variant:
            raise ValueError(f"measured_evidence[{idx}].variant must be a non-empty string")
        result = entry.get("result", "")
        pointer = entry.get("pointer", "")
        if not isinstance(result, str) or not isinstance(pointer, str):
            raise ValueError(f"measured_evidence[{idx}].result/pointer must be strings")
        measured.append({**fields, "variant": variant, "result": result, "pointer": pointer})
    return {"combinations": cleaned, "pending_rows": pending, "measured_evidence": measured}


def allowed_combinations(
    config: Mapping[str, Any],
    skills: Sequence[str] | None = None,
    algorithms: Sequence[str] | None = None,
    data_sources: Sequence[str] | None = None,
) -> list[tuple[str, str, str]]:
    """Expand the configured allowed combos, filtered to the requested skills/algorithms/sources."""
    skill_filter = None if skills is None else {str(s) for s in skills}
    algo_filter = None if algorithms is None else {str(a) for a in algorithms}
    source_filter = None if data_sources is None else {str(s) for s in data_sources}
    combos: set[tuple[str, str, str]] = set()
    for entry in config.get("combinations", []):
        for skill in entry["skills"]:
            if skill_filter is not None and skill not in skill_filter:
                continue
            for algorithm in entry["algorithms"]:
                if algo_filter is not None and algorithm not in algo_filter:
                    continue
                for source in entry.get("data_sources", DATA_SOURCES):
                    if source_filter is not None and source not in source_filter:
                        continue
                    combos.add((skill, algorithm, source))
    return sorted(combos)


def load_pinned_configs(
    source: Mapping[str, Any] | str | Path | None,
) -> dict[str, str]:
    """Load ``{algorithm or 'algorithm|data_source' or '*': config_hash}`` pinned hashes."""
    if source is None:
        return {}
    if isinstance(source, Mapping):
        return {str(k): str(v) for k, v in source.items()}
    path = Path(source)
    data = json.loads(path.read_text())
    if not isinstance(data, dict):
        raise ValueError(f"pinned configs file {path} must contain a JSON object")
    return {str(k): str(v) for k, v in data.items()}


def _pinned_hash_for(
    algorithm: str, data_source: str, pinned_configs: Mapping[str, str]
) -> str | None:
    for key in (f"{algorithm}|{data_source}", algorithm, "*"):
        if key in pinned_configs and pinned_configs[key].strip():
            return pinned_configs[key].strip()
    return None


def _contract_flag_for(algorithm: str, contract_flags: Mapping[str, bool]) -> bool:
    if algorithm in contract_flags:
        return bool(contract_flags[algorithm])
    return bool(contract_flags.get("*", False))


def cell_is_validated(
    cell: Mapping[str, Any] | None,
    *,
    contract_passed: bool,
    pinned_config_hash: str | None,
) -> bool:
    """True iff contract passed + MEASURED reference-run JSON + matching non-empty pinned config hash."""
    if not contract_passed:
        return False
    if cell is None:
        return False
    if cell.get("label") != "MEASURED":
        return False
    successes = cell.get("successes")
    n_eval = cell.get("n_eval_episodes")
    if isinstance(successes, bool) or not isinstance(successes, int):
        return False
    if isinstance(n_eval, bool) or not isinstance(n_eval, int) or n_eval <= 0:
        return False
    if successes < 0 or successes > n_eval:
        return False
    cell_hash = cell.get("config_hash")
    if not isinstance(cell_hash, str) or not cell_hash.strip():
        return False
    if not isinstance(pinned_config_hash, str) or not pinned_config_hash.strip():
        return False
    return cell_hash.strip() == pinned_config_hash.strip()


def _reference_cell(
    cells: Sequence[Mapping[str, Any]], algorithm: str, data_source: str | None
) -> Mapping[str, Any] | None:
    matches = []
    for cell in cells:
        if cell.get("algorithm") != algorithm:
            continue
        if data_source is not None and cell.get("data_source") != data_source:
            continue
        matches.append(cell)
    for cell in matches:
        if cell.get("label") == "MEASURED":
            return cell
    return matches[0] if matches else None


def _status_and_evidence(
    cells: Sequence[Mapping[str, Any]],
    algorithm: str,
    data_source: str | None,
    contract_flags: Mapping[str, bool],
    pinned_configs: Mapping[str, str],
) -> tuple[str, str]:
    cell = _reference_cell(cells, algorithm, data_source)
    source_key = "n/a" if data_source is None else data_source
    pinned = _pinned_hash_for(algorithm, source_key, pinned_configs)
    if cell is None:
        pinned = _pinned_hash_for(algorithm, source_key, pinned_configs) or _pinned_hash_for(
            algorithm, "-", pinned_configs
        )
        cell = _reference_cell(cells, algorithm, None) if data_source is None else None
    contract_passed = _contract_flag_for(algorithm, contract_flags)
    if cell_is_validated(cell, contract_passed=contract_passed, pinned_config_hash=pinned):
        success_rate = cell["successes"] / cell["n_eval_episodes"]
        lo, hi = cell.get("wilson_ci_95") or [None, None]
        evidence = (
            f"MEASURED {cell['successes']}/{cell['n_eval_episodes']} "
            f"({success_rate:.3f}, Wilson 95% CI {lo}-{hi}), config_hash={cell['config_hash']}"
        )
        return VALIDATED, evidence
    reasons = []
    if not contract_passed:
        reasons.append("contract test not passed")
    if cell is None or cell.get("label") != "MEASURED":
        reasons.append("no MEASURED reference run")
    if not pinned:
        reasons.append("no pinned config hash")
    elif cell is not None and cell.get("config_hash") and cell.get("config_hash") != pinned:
        reasons.append("config hash mismatch")
    return NOT_RUN, "; ".join(reasons) if reasons else NOT_RUN


def _normalize_skills(
    skills: Iterable[str | Mapping[str, Any] | Any],
) -> list[str]:
    names: list[str] = []
    for item in skills:
        if isinstance(item, str):
            name = item
        elif isinstance(item, Mapping):
            name = str(item.get("name", ""))
            if not name and "tasks" in item:
                for task in item["tasks"]:
                    names.append(str(task))
                continue
        else:
            name = str(getattr(item, "name", ""))
        if name:
            names.append(name)
    if not names:
        raise ValueError("skills list is empty or has no names")
    return names


def load_skill_names(
    skills_root: str | Path | None = None,
    explicit: Iterable[str | Mapping[str, Any] | Any] | None = None,
    discover: Any = None,
) -> list[str]:
    """Skill names from an explicit plain list (works without registry) or from the skill registry."""
    if explicit is not None:
        return _normalize_skills(explicit)
    skills_dir = Path(skills_root) if skills_root is not None else Path(__file__).parents[1] / "skills"
    if discover is not None:
        return _normalize_skills(discover(skills_dir))
    try:
        from policy.manipulation.skills.registry import discover_skills
    except ImportError as exc:
        raise ValueError(
            "skill registry is unavailable; pass an explicit plain list of skill/task names"
        ) from exc
    specs = discover_skills(skills_dir)
    return _normalize_skills(specs)


def build_matrix_rows(
    *,
    skills: Sequence[str],
    algorithms: Sequence[str],
    results_dir: str | Path | None,
    data_sources: Sequence[str] | None = None,
    contract_flags: Mapping[str, bool] | str | Path | None = None,
    pinned_configs: Mapping[str, str] | str | Path | None = None,
    combinations_config: Mapping[str, Any] | str | Path | None = _DEFAULT_COMBINATIONS,
) -> list[dict[str, Any]]:
    """Deterministic matrix rows over allowed (skill, algorithm, data_source) combinations.

    By default only meaningful combinations from policy/manipulation/eval/support_matrix.yaml are
    emitted; pass ``combinations_config=None`` for the full Cartesian product.
    """
    algo_names = sorted({str(a) for a in algorithms})
    skill_names = sorted(set(_normalize_skills(skills)))
    sources = list(DATA_SOURCES) if data_sources is None else list(data_sources)
    flags = load_contract_flags(contract_flags, algorithms=algo_names)
    pinned = load_pinned_configs(pinned_configs)
    cells = load_cell_results(results_dir)
    pending_rows: list[dict[str, Any]] = []
    measured_entries: list[dict[str, Any]] = []
    if combinations_config is _DEFAULT_COMBINATIONS:
        combinations_config = load_combinations_config(DEFAULT_COMBINATIONS_CONFIG)
    if combinations_config is None:
        combos = [
            (skill, algorithm, source)
            for skill in skill_names
            for algorithm in algo_names
            for source in sources
        ]
    else:
        loaded = load_combinations_config(combinations_config)
        pending_rows = loaded.get("pending_rows", [])
        measured_entries = loaded.get("measured_evidence", [])
        combos = allowed_combinations(
            loaded,
            skills=skill_names,
            algorithms=algo_names,
            data_sources=sources,
        )
    measured_by_key = {
        (entry["component"], entry["algorithm"], entry["data_source"], entry["variant"]): entry
        for entry in measured_entries
    }
    consumed: set[tuple[str, str, str, str]] = set()

    def resolve_row(
        component: str,
        algorithm: str,
        source: str,
        variant: str,
        status: str,
        evidence: str,
    ) -> tuple[str, str]:
        entry = measured_by_key.get((component, algorithm, source, variant))
        if entry is None:
            return status, evidence
        consumed.add((component, algorithm, source, variant))
        result = entry["result"].strip()
        pointer = entry["pointer"].strip()
        text = f"{result} — {pointer}" if result and pointer else (result or pointer or entry["status"])
        return entry["status"], text

    rows: list[dict[str, Any]] = []
    for skill, algorithm, source in combos:
        status, evidence = resolve_row(
            skill, algorithm, source, "-", *_status_and_evidence(cells, algorithm, source, flags, pinned)
        )
        rows.append(
            {
                "component": skill,
                "algorithm": algorithm,
                "data_source": source,
                "variant": "-",
                "status": status,
                "evidence": evidence,
            }
        )
    for entry in pending_rows:
        if (
            entry["component"] not in skill_names
            or entry["algorithm"] not in algo_names
            or entry["data_source"] not in sources
        ):
            continue
        status, evidence = _status_and_evidence([], entry["algorithm"], entry["data_source"], flags, pinned)
        if entry["note"]:
            evidence = f"{evidence}; {entry['note']}"
        status, evidence = resolve_row(
            entry["component"],
            entry["algorithm"],
            entry["data_source"],
            entry["variant"],
            status,
            evidence,
        )
        rows.append(
            {
                "component": entry["component"],
                "algorithm": entry["algorithm"],
                "data_source": entry["data_source"],
                "variant": entry["variant"],
                "status": status,
                "evidence": evidence,
            }
        )
    known_algorithms = set(available_algorithms())
    for entry in measured_entries:
        key = (entry["component"], entry["algorithm"], entry["data_source"], entry["variant"])
        if key in consumed or entry["component"] in EXTRA_COMPONENTS:
            continue
        if (
            entry["component"] not in skill_names
            and entry["algorithm"] != "-"
            and entry["algorithm"] in known_algorithms
        ):
            continue
        if entry["algorithm"] in known_algorithms and entry["algorithm"] not in algo_names:
            continue
        if entry["data_source"] in DATA_SOURCES and entry["data_source"] not in sources:
            continue
        result = entry["result"].strip()
        pointer = entry["pointer"].strip()
        evidence = f"{result} — {pointer}" if result and pointer else (result or pointer or entry["status"])
        consumed.add(key)
        rows.append(
            {
                "component": entry["component"],
                "algorithm": entry["algorithm"],
                "data_source": entry["data_source"],
                "variant": entry["variant"],
                "status": entry["status"],
                "evidence": evidence,
            }
        )
    for component in EXTRA_COMPONENTS:
        status, evidence = resolve_row(
            component, "-", "-", "-", *_status_and_evidence(cells, component, None, flags, pinned)
        )
        rows.append(
            {
                "component": component,
                "algorithm": "-",
                "data_source": "-",
                "variant": "-",
                "status": status,
                "evidence": evidence,
            }
        )
    return rows


def render_support_matrix(
    *,
    skills: Sequence[str],
    algorithms: Sequence[str],
    results_dir: str | Path | None,
    data_sources: Sequence[str] | None = None,
    contract_flags: Mapping[str, bool] | str | Path | None = None,
    pinned_configs: Mapping[str, str] | str | Path | None = None,
    combinations_config: Mapping[str, Any] | str | Path | None = _DEFAULT_COMBINATIONS,
) -> str:
    """Generate the markdown support matrix (deterministic; golden-testable)."""
    rows = build_matrix_rows(
        skills=skills,
        algorithms=algorithms,
        results_dir=results_dir,
        data_sources=data_sources,
        contract_flags=contract_flags,
        pinned_configs=pinned_configs,
        combinations_config=combinations_config,
    )
    lines = [
        "# Support Matrix",
        "",
        "Generated by `scripts/gen_support_matrix.py`; deterministic, do not edit by hand.",
        "",
        "A cell is **VALIDATED** only if ALL hold: adapter contract test passed flag, a MEASURED reference-run",
        "JSON exists, and a pinned config hash matches the cell's `config_hash`. Otherwise the cell is **NOT RUN**.",
        "Only the meaningful (skill, algorithm, data_source) combinations in",
        "`policy/manipulation/eval/support_matrix.yaml` are emitted. Cells with evidence in the YAML are labelled",
        "with that evidence status (MEASURED, NOT SOLVED, FAILED, SUPERSEDED, NOT VALID, NOT ACCEPTED,",
        "NOT VALIDATED); everything else is NOT RUN.",
        "",
        "| Component | Algorithm | Data source | Variant | Status | Evidence |",
        "|---|---|---|---|---|---|",
    ]
    for row in rows:
        lines.append(
            "| {component} | {algorithm} | {data_source} | {variant} | {status} | {evidence} |".format(
                **row
            )
        )
    return "\n".join(lines) + "\n"
