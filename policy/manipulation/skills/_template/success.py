"""Success predicate stub for a new skill.

Implement a pure-numpy predicate with this signature (trajectory dict + parameters loaded from
skill.yaml's ``strict_success`` -> frozen result dataclass). Keep heavy imports out of module scope.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def success(traj: Mapping[str, Any], params: Mapping[str, Any] | None = None) -> Any:
    """Return the pre-registered success result for ``traj``; replace this stub."""
    raise NotImplementedError(
        "Implement the pure-numpy predicate here: validate the trajectory keys, compute each "
        "sub-criterion from the numeric parameters in skill.yaml strict_success, and return a "
        "result dataclass before collecting any data."
    )
