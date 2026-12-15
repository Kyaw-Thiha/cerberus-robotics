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
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from policy.manipulation.datasets.schema import DATA_SOURCES

VALIDATED = "VALIDATED"
NOT_RUN = "NOT RUN"
EXTRA_COMPONENTS: tuple[str, ...] = ("leg_policy_v2", "place")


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


def load_contract_flags(
    source: Mapping[str, Any] | str | Path | None,
) -> dict[str, bool]:
    """Load ``{algorithm: bool}`` contract-test flags from a mapping or JSON file."""
    if source is None:
        return {}
    if isinstance(source, Mapping):
        return {str(k): bool(v) for k, v in source.items()}
    path = Path(source)
    data = json.loads(path.read_text())
    if not isinstance(data, dict):
        raise ValueError(f"contract flags file {path} must contain a JSON object")
    return {str(k): bool(v) for k, v in data.items()}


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
) -> list[dict[str, Any]]:
    """Deterministic matrix rows: skills x algorithms x data_source (+ leg_policy_v2/place rows)."""
    flags = load_contract_flags(contract_flags)
    pinned = load_pinned_configs(pinned_configs)
    cells = load_cell_results(results_dir)
    sources = list(DATA_SOURCES) if data_sources is None else list(data_sources)
    skill_names = sorted(set(_normalize_skills(skills)))
    algo_names = sorted({str(a) for a in algorithms})
    rows: list[dict[str, Any]] = []
    for skill in skill_names:
        for algorithm in algo_names:
            for source in sources:
                status, evidence = _status_and_evidence(cells, algorithm, source, flags, pinned)
                rows.append(
                    {
                        "component": skill,
                        "algorithm": algorithm,
                        "data_source": source,
                        "status": status,
                        "evidence": evidence,
                    }
                )
    for component in EXTRA_COMPONENTS:
        status, evidence = _status_and_evidence(cells, component, None, flags, pinned)
        rows.append(
            {
                "component": component,
                "algorithm": "-",
                "data_source": "-",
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
) -> str:
    """Generate the markdown support matrix (deterministic; golden-testable)."""
    rows = build_matrix_rows(
        skills=skills,
        algorithms=algorithms,
        results_dir=results_dir,
        data_sources=data_sources,
        contract_flags=contract_flags,
        pinned_configs=pinned_configs,
    )
    lines = [
        "# Support Matrix",
        "",
        "Generated by `scripts/gen_support_matrix.py`; deterministic, do not edit by hand.",
        "",
        "A cell is **VALIDATED** only if ALL hold: adapter contract test passed flag, a MEASURED reference-run",
        "JSON exists, and a pinned config hash matches the cell's `config_hash`. Otherwise the cell is **NOT RUN**.",
        "No GPU reference run has been recorded for any cell in this initial matrix, so every cell is NOT RUN.",
        "",
        "| Component | Algorithm | Data source | Status | Evidence |",
        "|---|---|---|---|---|",
    ]
    for row in rows:
        lines.append(
            "| {component} | {algorithm} | {data_source} | {status} | {evidence} |".format(**row)
        )
    return "\n".join(lines) + "\n"
