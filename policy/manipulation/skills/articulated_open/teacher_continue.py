"""Pure planning helpers for resuming the articulated_open teacher (RSL-RL split checkpoints)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

DEFAULT_CONTINUE_MAX_ITERATIONS = 400
DEFAULT_CONTINUE_SAVE_INTERVAL = 50
DEFAULT_CONTINUE_EVAL_ITERATIONS: tuple[int, ...] = (200, 300, 400)


def resume_plan(
    loaded_iter: int,
    *,
    max_iterations: int = DEFAULT_CONTINUE_MAX_ITERATIONS,
    save_interval: int = DEFAULT_CONTINUE_SAVE_INTERVAL,
    eval_iterations: Sequence[int] = DEFAULT_CONTINUE_EVAL_ITERATIONS,
) -> dict[str, Any]:
    """Plan a continuation from checkpoint ``loaded_iter`` to an absolute total iteration budget.

    RSL-RL's ``OnPolicyRunner.load`` sets ``current_learning_iteration = checkpoint["iter"]`` and
    ``learn(N)`` loops ``range(current, current + N)`` with periodic saves at ``it % save_interval
    == 0`` plus a final save at the last index. ``max_iterations`` is the absolute total, so
    ``remaining = max_iterations - loaded_iter`` ends at index ``max_iterations - 1``.
    """
    if isinstance(loaded_iter, bool) or not isinstance(loaded_iter, int) or loaded_iter < 0:
        raise ValueError(f"loaded_iter must be a non-negative int, got {loaded_iter!r}")
    if isinstance(max_iterations, bool) or not isinstance(max_iterations, int) or max_iterations <= 0:
        raise ValueError(f"max_iterations must be a positive int, got {max_iterations!r}")
    if max_iterations <= loaded_iter:
        raise ValueError(
            f"max_iterations ({max_iterations}) must exceed loaded_iter ({loaded_iter})"
        )
    if isinstance(save_interval, bool) or not isinstance(save_interval, int) or save_interval <= 0:
        raise ValueError(f"save_interval must be a positive int, got {save_interval!r}")
    evals = [int(x) for x in eval_iterations]
    if any(x <= loaded_iter or x > max_iterations for x in evals):
        raise ValueError(
            f"eval_iterations {evals} must be > loaded_iter ({loaded_iter}) and <= max_iterations ({max_iterations})"
        )
    last_iter = int(max_iterations) - 1
    periodic = [it for it in range(int(loaded_iter), int(max_iterations)) if it % save_interval == 0]
    targets = []
    for iteration in evals:
        if iteration == int(max_iterations):
            checkpoint = f"model_{iteration}.pt"
            source = f"final alias of model_{last_iter}.pt after {max_iterations} total iterations"
        elif iteration % save_interval == 0:
            checkpoint = f"model_{iteration}.pt"
            source = f"periodic save at it % {save_interval} == 0"
        else:
            raise ValueError(
                f"eval_iterations entry {iteration} is not on a save_interval ({save_interval}) "
                "or max_iterations boundary"
            )
        targets.append(
            {"iteration": iteration, "checkpoint": checkpoint, "source": source}
        )
    return {
        "loaded_iter": int(loaded_iter),
        "max_iterations": int(max_iterations),
        "iterations_remaining": int(max_iterations) - int(loaded_iter),
        "last_iteration_index": last_iter,
        "save_interval": int(save_interval),
        "periodic_saves": periodic,
        "final_save": f"model_{last_iter}.pt",
        "final_alias": f"model_{max_iterations}.pt",
        "eval_targets": targets,
    }


def describe_checkpoint_dict(loaded: Mapping[str, Any]) -> dict[str, Any]:
    """Summarize the parts of an RSL-RL split checkpoint that resume restores (no tensor values)."""
    actor = loaded.get("actor_state_dict")
    critic = loaded.get("critic_state_dict")
    optimizer = loaded.get("optimizer_state_dict")
    actor_keys = sorted(actor) if isinstance(actor, Mapping) else []
    critic_keys = sorted(critic) if isinstance(critic, Mapping) else []
    opt_ok = (
        isinstance(optimizer, Mapping)
        and isinstance(optimizer.get("state"), Mapping)
        and isinstance(optimizer.get("param_groups"), list)
    )
    iter_value = loaded.get("iter")
    return {
        "keys": sorted(str(k) for k in loaded),
        "iter": int(iter_value) if isinstance(iter_value, int) and not isinstance(iter_value, bool) else None,
        "has_actor_state_dict": isinstance(actor, Mapping),
        "has_critic_state_dict": isinstance(critic, Mapping),
        "has_optimizer_state_dict": opt_ok,
        "optimizer_state_entries": len(optimizer["state"]) if opt_ok else 0,
        "optimizer_param_groups": len(optimizer["param_groups"]) if opt_ok else 0,
        "actor_has_distribution_std_param": "distribution.std_param" in actor_keys,
        "actor_state_keys": actor_keys,
        "critic_state_keys": critic_keys,
        "obs_normalizer_keys": sorted(
            k for k in [*actor_keys, *critic_keys] if "normalizer" in k.lower()
        ),
        "has_rnd_state": "rnd_state_dict" in loaded,
        "infos_present": loaded.get("infos") is not None,
    }
