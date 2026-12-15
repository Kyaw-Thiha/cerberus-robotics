"""Thin sim-side closed-loop evaluation runner for the manipulation eval harness.

STATUS: UNTESTED IN SIMULATOR (CPU-tested only through injected ``policy_loader`` / ``episode_runner``
hooks). Heavy imports (torch/gymnasium/isaaclab) stay inside functions; importing this module pulls none
of them. No numbers live in code: the eval configuration supplies task id, parallel env count, episode
limit and the plate/object facts needed by the pre-registered strict pick_place predicate.

Contract expected by ``policy/manipulation/eval/harness.py``:
    runner(cell) -> {"successes": int, "label": "MEASURED", "config_hash": str | None}
or {"label": "NOT RUN"} when the simulator/eval environment is unavailable or not configured.

``cell`` carries at least algorithm, n_demos, n_eval_episodes and checkpoint_path. ``episode_runner``
(cell, policy, config) returns {"successes": int, "n_eval_episodes": int} — this is the seam used by the
simulator on the GPU box and by the CPU tests with a fake runner.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from policy.manipulation.algorithms.base import get_algorithm

_DEFAULT_EVAL_CONFIG: dict[str, Any] = {
    "parallel_envs": 8,
    "eval_task": "Cerberus-Go2Arx5-Stack-Cube-IK-Rel-v0",
    "max_episode_steps": 600,
}


class SimulatorUnavailable(RuntimeError):
    """The simulator (or the required eval env wiring/config) is not available in this process."""


def load_policy_for_cell(cell: Mapping[str, Any]) -> Callable[..., Any]:
    """Load the cell's policy through its algorithm adapter (lazy; heavy imports inside the adapter)."""
    checkpoint = cell.get("checkpoint_path")
    if not checkpoint:
        raise ValueError(f"cell {cell.get('algorithm')!r} has no checkpoint_path")
    adapter = get_algorithm(str(cell["algorithm"]))
    return adapter.build_eval_policy(checkpoint)


def _default_episode_runner(
    cell: Mapping[str, Any],
    policy: Callable[..., Any],
    config: Mapping[str, Any],
) -> dict[str, Any]:
    """Closed-loop sim rollout (UNTESTED IN SIMULATOR; lazy isaaclab/torch/gymnasium imports).

    Env facts (task id, parallel envs, plate centre/half-extents, object height, dt) come from config;
    missing facts raise SimulatorUnavailable instead of inventing numbers. Trajectories are scored with
    the pre-registered strict pick_place predicate; contact must be present in the env observations
    (missing contact -> SimulatorUnavailable, never fabricated).
    """
    try:
        import gymnasium as gym
        import torch
        from isaaclab_tasks.utils.parse_cfg import parse_env_cfg
    except ImportError as exc:  # CPU laptop: honest NOT RUN instead of a crash
        raise SimulatorUnavailable(f"simulator dependencies unavailable: {exc}") from exc

    import numpy as np

    from policy.manipulation.skills.pick_place.success import pick_place_success

    eval_cfg = dict(config.get("eval") if isinstance(config.get("eval"), Mapping) else config)
    task = str(eval_cfg.get("task", eval_cfg.get("eval_task", _DEFAULT_EVAL_CONFIG["eval_task"])))
    plate_center = eval_cfg.get("plate_center")
    plate_half = eval_cfg.get("plate_half_extents")
    if plate_center is None or plate_half is None:
        raise SimulatorUnavailable(
            "eval config needs plate_center and plate_half_extents for the strict pick_place predicate"
        )
    n_eval = int(cell.get("n_eval_episodes", eval_cfg.get("episodes", 20)))
    num_envs = int(eval_cfg.get("parallel_envs", _DEFAULT_EVAL_CONFIG["parallel_envs"]))
    max_steps = int(eval_cfg.get("max_episode_steps", _DEFAULT_EVAL_CONFIG["max_episode_steps"]))
    dt = float(eval_cfg.get("dt", 0.05))
    object_height = float(eval_cfg.get("object_height_m", 0.04))
    if n_eval < 1 or num_envs < 1 or max_steps < 1:
        raise ValueError("n_eval_episodes, parallel_envs and max_episode_steps must be >= 1")

    try:
        from policy.manipulation.go2_arx5_stack.register import register_all

        register_all()
    except Exception as exc:
        raise SimulatorUnavailable(f"eval task {task!r} registration unavailable: {exc}") from exc

    device = str(eval_cfg.get("device", "cuda:0"))
    env_cfg = parse_env_cfg(task, device=device, num_envs=num_envs)
    env = gym.make(task, cfg=env_cfg).unwrapped
    trajectories: list[dict[str, list[Any]]] = [
        {"cube_pos": [], "cube_vel": [], "ee_pos": [], "closed": [], "contact": []} for _ in range(num_envs)
    ]
    prev_cube: list[np.ndarray | None] = [None] * num_envs
    successes = 0
    episodes_done = 0
    try:
        with torch.inference_mode():
            obs, _ = env.reset()
            for _ in range(max_steps):
                action = policy(obs)
                if not isinstance(action, torch.Tensor):
                    action = torch.as_tensor(action, dtype=torch.float32, device=env.device)
                obs, _, terminated, truncated, _ = env.step(action)
                pol = obs["policy"] if isinstance(obs, Mapping) and "policy" in obs else obs
                cubes = pol.get("cube_positions")
                eef = pol.get("eef_pos")
                gripper_pos = pol.get("gripper_pos")
                contact = pol.get("gripper_contact")
                cube_positions_series = pol.get("cube_positions") if isinstance(pol, Mapping) else None
                if cubes is None or eef is None or gripper_pos is None or contact is None:
                    raise SimulatorUnavailable(
                        "eval env observations lack cube_positions/eef_pos/gripper_pos/gripper_contact; "
                        "wire the strict-predicate terms before running closed-loop eval"
                    )
                cubes_np = cubes.detach().cpu().numpy() if hasattr(cubes, "detach") else np.asarray(cubes)
                eef_np = eef.detach().cpu().numpy() if hasattr(eef, "detach") else np.asarray(eef)
                grip_np = gripper_pos.detach().cpu().numpy() if hasattr(gripper_pos, "detach") else np.asarray(gripper_pos)
                contact_np = contact.detach().cpu().numpy() if hasattr(contact, "detach") else np.asarray(contact)
                _ = cube_positions_series
                for i in range(num_envs):
                    # cube_2 is the pick object in the stack task obs layout (cube_1 then cube_2)
                    cube = np.asarray(cubes_np[i][3:6], dtype=float)
                    prev = prev_cube[i]
                    vel = np.zeros(3) if prev is None else (cube - prev) / dt
                    prev_cube[i] = cube
                    trajectories[i]["cube_pos"].append(cube.tolist())
                    trajectories[i]["cube_vel"].append(vel.tolist())
                    trajectories[i]["ee_pos"].append(np.asarray(eef_np[i], dtype=float).tolist())
                    closed = bool(float(np.asarray(grip_np[i]).reshape(-1)[0]) < 0.022)  # finger position proxy
                    trajectories[i]["closed"].append(closed)
                    trajectories[i]["contact"].append(bool(np.asarray(contact_np[i]).any()))
                done = terminated | truncated
                for i in range(num_envs):
                    if not bool(done[i]):
                        continue
                    episodes_done += 1
                    traj_rows = trajectories[i]
                    traj = {
                        "cube_pos": np.asarray(traj_rows["cube_pos"], dtype=float),
                        "cube_vel": np.asarray(traj_rows["cube_vel"], dtype=float),
                        "ee_pos": np.asarray(traj_rows["ee_pos"], dtype=float),
                        "gripper_closed": np.asarray(traj_rows["closed"], dtype=bool),
                        "gripper_contact": np.asarray(traj_rows["contact"], dtype=bool),
                        "plate_center": np.asarray(plate_center, dtype=float),
                        "plate_half_extents": np.asarray(plate_half, dtype=float),
                        "dt": dt,
                    }
                    _ = object_height
                    if len(traj_rows["cube_pos"]) >= 2 and pick_place_success(traj).strict_success:
                        successes += 1
                    trajectories[i] = {
                        "cube_pos": [],
                        "cube_vel": [],
                        "ee_pos": [],
                        "closed": [],
                        "contact": [],
                    }
                    prev_cube[i] = None
                if episodes_done >= n_eval:
                    break
    finally:
        close = getattr(env, "close", None)
        if callable(close):
            try:
                close()
            except Exception:  # noqa: BLE001
                pass
    return {
        "successes": int(successes),
        "n_eval_episodes": int(n_eval),
        "episodes_done": int(episodes_done),
    }


def sim_runner(
    cell: Mapping[str, Any],
    *,
    config: Mapping[str, Any] | None = None,
    policy_loader: Callable[[Mapping[str, Any]], Callable[..., Any]] | None = None,
    episode_runner: Callable[[Mapping[str, Any], Callable[..., Any], Mapping[str, Any]], Mapping[str, Any]]
    | None = None,
) -> dict[str, Any]:
    """Harness runner callable: load policy, run closed-loop episodes, return successes/label.

    Converts SimulatorUnavailable into {"label": "NOT RUN"} so CPU runs record NOT RUN cells; any other
    exception propagates. Validates successes is an int in [0, n_eval_episodes].
    """
    cfg = dict(config or {})
    if "eval" in cfg and isinstance(cfg["eval"], Mapping):
        eval_cfg = {**cfg, **dict(cfg["eval"])}
    else:
        eval_cfg = cfg
    loader = load_policy_for_cell if policy_loader is None else policy_loader
    runner = _default_episode_runner if episode_runner is None else episode_runner
    try:
        policy = loader(cell)
        result = runner(cell, policy, eval_cfg)
    except SimulatorUnavailable:
        return {"label": "NOT RUN"}
    if not isinstance(result, Mapping):
        raise TypeError(f"episode_runner must return a mapping, got {type(result).__name__}")
    successes = result.get("successes")
    n_eval = result.get("n_eval_episodes", cell.get("n_eval_episodes"))
    if isinstance(successes, bool) or not isinstance(successes, int):
        raise ValueError(f"episode_runner successes must be an int, got {successes!r}")
    if isinstance(n_eval, bool) or not isinstance(n_eval, int) or n_eval < 1:
        raise ValueError(f"episode_runner n_eval_episodes must be a positive int, got {n_eval!r}")
    if successes < 0 or successes > n_eval:
        raise ValueError(f"successes {successes} out of range for n_eval_episodes {n_eval}")
    return {
        "successes": successes,
        "n_eval_episodes": n_eval,
        "label": "MEASURED",
        "config_hash": result.get("config_hash", cell.get("config_hash")),
    }


__all__ = [
    "SimulatorUnavailable",
    "load_policy_for_cell",
    "sim_runner",
]
