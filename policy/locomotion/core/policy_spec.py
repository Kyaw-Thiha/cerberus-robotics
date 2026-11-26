"""Write the deployment spec a legs-only policy needs, from the LIVE env it trained in.

Why from the live env and not from source
-----------------------------------------
A policy's observation is a stack of terms in a fixed order, each with its own scale, clip, noise and
history; its action is a joint-position target with a scale and a default offset. Three of those four
(action scale, obs term order, default joint pose) have already caused a silent deployment bug in this
project, and two of them are only *regexes* in the config (`joint_names: [.*]`): the concrete order
exists only once the asset is loaded. So the spec is read from the running env, where both the terms
and the resolved joint names are real.

The consumer is Track A's name-based deployment test: it loads this JSON, maps joint names (never
positions) onto the fused body, and compares its own observation vector term-by-term against the
training env's. Everything here is introspection with per-section fallbacks -- a field this Isaac Lab
version does not expose is written as null with a note, never allowed to abort the run.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

SPEC_SCHEMA = "cerberus.locomotion-obs-spec/1"


def _scalar(value: Any) -> Any:
    """list/tuple/number/bool -> JSON-safe; anything tensor-like -> list; else str()."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if hasattr(value, "tolist"):
        try:
            return value.tolist()
        except Exception:  # noqa: BLE001 - a proxy array without tolist()
            pass
    if isinstance(value, (list, tuple)):
        return [_scalar(v) for v in value]
    return str(value)


def _term_entries(manager, group: str) -> list[tuple[str, Any]]:
    """(name, term_cfg) pairs for one observation group, across Isaac Lab versions.

    Lab 3.0: ``active_terms`` is ``{group: [name, ...]}`` and the term cfgs live in ``_group_obs_term_cfgs``.
    Lab 2.x: ``active_terms`` is ``{group: [(name, cfg), ...]}``. Both shapes are handled, because the spec
    dumper runs on whichever stack the training box happens to have.
    """
    active = getattr(manager, "active_terms", None)
    if not isinstance(active, dict):
        return []
    entries = active.get(group) or []
    cfgs = getattr(manager, "_group_obs_term_cfgs", None)
    if isinstance(cfgs, dict) and isinstance(cfgs.get(group), list):
        return [(str(name), cfg) for name, cfg in zip(entries, cfgs[group])]
    out = []
    for entry in entries:
        if isinstance(entry, (list, tuple)) and len(entry) == 2:
            name, cfg = entry
            out.append((str(name), cfg))
        else:
            out.append((str(entry), None))
    return out


def _term_dim(manager, group: str, name: str, index: int) -> int | None:
    """Flattened dim of one observation term, from the manager's per-term shapes in term order."""
    table = getattr(manager, "group_obs_term_dim", None)
    if not isinstance(table, dict):
        return None
    dims = table.get(group) or []
    if index >= len(dims):
        return None
    shape = dims[index]
    if not isinstance(shape, (list, tuple)):
        return None
    total = 1
    for axis in shape:
        if isinstance(axis, int):
            total *= axis
        else:
            return None
    return total


def _obs_group_dim(manager, group: str) -> Any:
    for attr in ("group_obs_dim", "group_observation_dim"):
        table = getattr(manager, attr, None)
        if isinstance(table, dict) and group in table:
            dim = table[group]
            if isinstance(dim, (list, tuple)) and len(dim) == 1:
                dim = dim[0]
            return _scalar(dim)
    return None


def _noise(term_cfg) -> dict | None:
    """The term's noise model as plain numbers (the deployment adapter must NOT add noise)."""
    noise = getattr(term_cfg, "noise", None)
    if noise is None:
        return None
    return {
        "operation": _scalar(getattr(noise, "operation", None)),
        "n_min": _scalar(getattr(noise, "n_min", None)),
        "n_max": _scalar(getattr(noise, "n_max", None)),
    }


def _group_history(manager, group: str) -> Any:
    """History length of one observation group, if this version exposes the group cfg."""
    cfg = getattr(manager, "cfg", None)
    group_cfg = getattr(cfg, group, None) if cfg is not None else None
    return _scalar(getattr(group_cfg, "history_length", None))


def _robot(env) -> Any:
    try:
        return env.unwrapped.scene["robot"]
    except Exception:  # noqa: BLE001 - a task without a "robot" key
        return None


def build_spec(*, env, env_cfg, agent_cfg, task_id: str, checkpoint: str | None = None,
               payload: dict | None = None) -> dict:
    """Assemble the spec dict. Never raises for a missing field."""
    spec: dict[str, Any] = {"schema": SPEC_SCHEMA, "task_id": task_id, "checkpoint": checkpoint}

    robot = _robot(env)
    joint_names: list[str] = []
    default_joint_pos: Any = None
    if robot is not None:
        joint_names = [str(name) for name in getattr(robot, "joint_names", [])]
        cfg = getattr(robot, "cfg", None)
        default_joint_pos = _scalar(getattr(cfg, "init_state", None) and cfg.init_state.joint_pos)
    # Runtime masses, read back from the physics view: the only honest proof that a payload event
    # actually reached the bodies (a config dump only proves it was configured).
    try:
        body_mass = getattr(getattr(robot, "data", None), "body_mass", None)
        if body_mass is not None:
            masses = body_mass.tolist() if hasattr(body_mass, "tolist") else body_mass
            totals = [float(sum(row)) for row in masses]
            bases = [float(row[0]) for row in masses]
            spec["body_mass_kg"] = {
                "base_min": round(min(bases), 4),
                "base_max": round(max(bases), 4),
                "total_min": round(min(totals), 4),
                "total_max": round(max(totals), 4),
                "num_envs": len(totals),
            }
    except Exception as exc:  # noqa: BLE001
        spec["body_mass_error"] = repr(exc)

    spec["joint_names_policy_order"] = joint_names
    spec["default_joint_pos"] = default_joint_pos
    spec["num_joints"] = len(joint_names)

    # Actions: the joint names here are the policy's OUTPUT order, which is not necessarily the
    # articulation's order -- the adapter must map by name either way, but it needs to know which
    # list is which.
    actions: dict[str, Any] = {}
    try:
        action_manager = env.unwrapped.action_manager
        for name, term in (getattr(action_manager, "_terms", None) or {}).items():
            cfg = getattr(term, "cfg", None)
            actions[str(name)] = {
                "class": type(term).__name__,
                "joint_names": [str(n) for n in getattr(term, "_joint_names", [])] or None,
                "scale": _scalar(getattr(cfg, "scale", None)),
                "offset": _scalar(getattr(cfg, "offset", None)),
                "clip": _scalar(getattr(cfg, "clip", None)),
                "use_default_offset": _scalar(getattr(cfg, "use_default_offset", None)),
            }
        total = getattr(action_manager, "total_action_dim", None)
        spec["action_dim"] = int(total) if total is not None else None
    except Exception as exc:  # noqa: BLE001
        spec["action_error"] = repr(exc)
    spec["action_terms"] = actions

    # Observations: order matters more than anything else here.
    groups: dict[str, Any] = {}
    try:
        obs_manager = env.unwrapped.observation_manager
        for group in getattr(obs_manager, "active_terms", {}).keys() if hasattr(
            getattr(obs_manager, "active_terms", None), "keys") else ["policy"]:
            terms = []
            for index, (name, cfg) in enumerate(_term_entries(obs_manager, group)):
                terms.append({
                    "name": name,
                    "func": getattr(cfg, "func", None) and f"{getattr(cfg.func, '__module__', '?')}:"
                            f"{getattr(cfg.func, '__name__', '?')}",
                    "scale": _scalar(getattr(cfg, "scale", None)),
                    "clip": _scalar(getattr(cfg, "clip", None)),
                    "history_length": _scalar(getattr(cfg, "history_length", None)),
                    "dim": _term_dim(obs_manager, group, name, index),
                    "noise": _noise(cfg),
                })
            groups[group] = {
                "dim": _obs_group_dim(obs_manager, group),
                "terms": terms,
                "history_length": _group_history(obs_manager, group),
            }
        spec["obs_groups"] = groups
    except Exception as exc:  # noqa: BLE001
        spec["obs_error"] = repr(exc)

    # Commands: the range the policy was trained to follow.
    try:
        commands = {}
        for name, term in (getattr(env.unwrapped.command_manager, "_terms", None) or {}).items():
            cfg = getattr(term, "cfg", None)
            commands[str(name)] = {
                "class": type(term).__name__,
                "ranges": _scalar(getattr(cfg, "ranges", None)),
                "resampling_time_range_s": _scalar(getattr(cfg, "resampling_time_range", None)),
            }
        spec["commands"] = commands
    except Exception as exc:  # noqa: BLE001
        spec["command_error"] = repr(exc)

    # Physics facts the training run ran under: the payload it saw, and the control rate.
    try:
        spec["control"] = {
            "sim_dt_s": float(getattr(env_cfg.sim, "dt", 0.0)),
            "decimation": int(getattr(env_cfg, "decimation", 0)),
            "policy_dt_s": float(getattr(env_cfg.sim, "dt", 0.0)) * int(getattr(env_cfg, "decimation", 0)),
            "episode_length_s": float(getattr(getattr(env_cfg, "episode_length_s", 0.0), "real", 0.0))
            if hasattr(getattr(env_cfg, "episode_length_s", 0.0), "real") else _scalar(
                getattr(env_cfg, "episode_length_s", None)),
        }
    except Exception as exc:  # noqa: BLE001
        spec["control_error"] = repr(exc)
    if payload is not None:
        spec["payload"] = payload
    spec["agent"] = {
        "seed": _scalar(getattr(agent_cfg, "seed", None)),
        "num_steps_per_env": _scalar(getattr(agent_cfg, "num_steps_per_env", None)),
        "clip_actions": _scalar(getattr(agent_cfg, "clip_actions", None)),
    }
    return spec


def write_spec(path: str | Path, spec: dict) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(spec, indent=2, sort_keys=True) + "\n")
    return target


def dump_policy_spec(path, *, env, env_cfg, agent_cfg, task_id, checkpoint=None, payload=None) -> dict:
    """build + write in one call, so the caller needs one line and no error handling."""
    spec = build_spec(env=env, env_cfg=env_cfg, agent_cfg=agent_cfg, task_id=task_id,
                      checkpoint=checkpoint, payload=payload)
    write_spec(path, spec)
    return spec
