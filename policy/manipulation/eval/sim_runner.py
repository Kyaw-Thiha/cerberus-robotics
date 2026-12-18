"""Closed-loop evaluation runner for the manipulation eval harness (light kitchen pick_place env).

The eval environment is the same Lightwheel-kitchen ``go2_arx5_kitchen_pick_place`` env the scripted
demos were recorded in (``scripts/arena_mimic_go2_arx5.py record`` with the accepted place-fix physics
overrides from ``configs/pick_place_demos.yaml``).  Heavy imports (torch/gymnasium/isaaclab/omni) stay
inside functions; importing this module pulls none of them.

Contract expected by ``policy/manipulation/eval/harness.py``:
    runner(cell) -> {"successes": int, "label": "MEASURED", "config_hash": str | None}
or {"label": "NOT RUN", "error": str} when the simulator/eval environment is unavailable.

Policy observations mirror the training dataset: ``concat(joint_pos, joint_vel, eef_pos, eef_quat,
gripper_pos)`` duplicated as ``observation.state`` and ``observation.environment_state``. Gripper
contact comes from one PhysX ``RigidContactView`` per parallel env (pad links vs the pick object), and
every episode is scored with the pre-registered strict ``pick_place_success`` predicate using the live
randomized plate pose.
"""

from __future__ import annotations

import os
import random
import sys
import tempfile
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from policy.manipulation.algorithms.base import get_algorithm

_DEFAULT_EVAL_CONFIG: dict[str, Any] = {
    "parallel_envs": 8,
    "eval_task": "go2_arx5_kitchen_pick_and_place",
    "max_episode_steps": 600,
    "dt": 0.05,
    "device": "cuda:0",
    "seed": 1,
    "plate_half_extents": [0.05, 0.05],
    "plate_thickness_m": 0.01,
    "object_height_m": 0.04,
}
_STATE_KEYS = ("joint_pos", "joint_vel", "eef_pos", "eef_quat", "gripper_pos")
_EVAL_APP = None  # keep the Kit SimulationApp alive for the process lifetime
_EVAL_ENV: dict[str, Any] | None = None


class SimulatorUnavailable(RuntimeError):
    """The simulator (or the required eval env wiring/config) is not available in this process."""


def load_policy_for_cell(cell: Mapping[str, Any]) -> Callable[..., Any]:
    """Load the cell's policy through its algorithm adapter (lazy; heavy imports inside the adapter)."""
    checkpoint = cell.get("checkpoint_path")
    if not checkpoint:
        raise ValueError(f"cell {cell.get('algorithm')!r} has no checkpoint_path")
    adapter = get_algorithm(str(cell["algorithm"]))
    return adapter.build_eval_policy(checkpoint)


def _find_prim_env(stage, env, name: str, env_idx: int, robot: bool = False):
    """Find a prim inside parallel env ``env_idx`` (robot links live under an instanceable reference)."""
    ns = f"/World/envs/env_{env_idx}"

    def _resolve(raw: str) -> str:
        out = str(raw).replace("{ENV_REGEX_NS}", ns)
        if env_idx != 0:
            out = out.replace("/env_0/", f"/env_{env_idx}/")
        return out

    from pxr import Usd, UsdPhysics

    roots: list[str] = []
    try:
        roots.append(_resolve(str(env.scene["robot" if robot else name].cfg.prim_path)))
    except Exception:  # noqa: BLE001 - fall back to the env subtree scan
        pass
    if robot:
        roots.append(f"{ns}/Robot")
    roots.append(ns)
    for path in roots:
        root = stage.GetPrimAtPath(path)
        if not root:
            continue
        best = None
        for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
            if prim.GetName() != name or not prim.IsActive():
                continue
            has_col = any(
                q.HasAPI(UsdPhysics.CollisionAPI) for q in Usd.PrimRange(prim, Usd.TraverseInstanceProxies())
            )
            score = (2 if prim.HasAPI(UsdPhysics.RigidBodyAPI) else 0) + (1 if has_col else 0)
            if best is None or score > best[0]:
                best = (score, prim)
        if best is not None:
            return best[1]
    try:
        raw = env.scene["robot" if robot else name].cfg.prim_path
    except Exception:  # noqa: BLE001
        raw = "?"
    raise RuntimeError(f"prim {name!r} not found under {ns} (roots={roots}, cfg={raw})")


class _PadCubeContacts:
    """One PhysX RigidContactView per parallel env: pad bodies (link7, link8) -> pick object."""

    def __init__(self, env, cube_name: str, num_envs: int):
        import omni.usd
        import q3_contacts

        self.q3 = q3_contacts
        self.dt = float(env.cfg.sim.dt)
        self.views: list[Any] = []
        stage = omni.usd.get_context().get_stage()
        if stage is None:
            raise RuntimeError("USD stage unavailable")
        manager = q3_contacts._physx_manager()
        sim = manager.get_physics_sim_view()
        for i in range(num_envs):
            cube = _find_prim_env(stage, env, cube_name, i, robot=False)
            p7 = _find_prim_env(stage, env, "link7", i, robot=True)
            p8 = _find_prim_env(stage, env, "link8", i, robot=True)
            if cube is None or p7 is None or p8 is None:
                raise RuntimeError(f"env_{i} prims not found (cube={cube}, link7={p7}, link8={p8})")
            view = sim.create_rigid_contact_view(
                [str(cube.GetPath())],
                filter_patterns=[[str(p7.GetPath()), str(p8.GetPath())]],
                max_contact_data_count=128,
            )
            self.views.append(view)

    def contact(self, i: int) -> bool:
        q3 = self.q3
        forces, _points, normals, _seps, counts, starts = self.views[i].get_contact_data(dt=self.dt)
        forces = q3._to_list(forces)
        normals = q3._to_list(normals)
        counts = q3._to_list(counts)
        starts = q3._to_list(starts)
        total = 0.0
        for j in range(2):
            try:
                start = int(starts[0][j])
                count = int(counts[0][j])
            except Exception:  # noqa: BLE001 - some Sim builds flatten the per-pair arrays
                start = int(starts[j])
                count = int(counts[j])
            for k in range(start, start + count):
                total += abs(float(q3._normal_force_value(forces[k], normals[k])))
        return bool(total > 0.0)


def _install_offline_floorplan_fallback() -> None:
    """Prefer a cached Lightwheel floorplan USD when the floorplan API is unreachable (HTTP 504)."""
    try:
        from lightwheel_sdk.loader import floorplan_loader

        original_get_usd = floorplan_loader.get_usd

        def cached_get_usd(scene=None, layout_id=None, style_id=None, backend="robocasa", *args, **kwargs):
            name = f"{backend}-{scene}-{layout_id}-{style_id}"
            cached = Path.home() / ".cache" / "lightwheel_sdk" / "floorplan" / name / "scene.usd"
            if cached.is_file():
                return cached, {"layout_id": layout_id, "style_id": style_id}
            return original_get_usd(scene, layout_id, style_id, backend, *args, **kwargs)

        floorplan_loader.get_usd = cached_get_usd
    except Exception:  # noqa: BLE001 - no Lightwheel SDK or no cache: leave the loader untouched
        pass


def _build_eval_env(eval_cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Build the Lightwheel kitchen pick_place env with the same composition/physics as demo collection."""
    global _EVAL_APP
    import yaml

    repo = Path(__file__).resolve().parents[3]
    q4 = repo / "docs" / "arena_spike" / "q4"
    q3 = repo / "docs" / "arena_spike" / "q3"
    for p in (str(repo), str(q4), str(q3)):
        if p not in sys.path:
            sys.path.insert(0, p)

    cfg = yaml.safe_load((repo / "configs" / "pick_place_demos.yaml").read_text())
    from scripts.collect_scripted_demos import build_place_spec

    spec = build_place_spec(cfg)
    import q4_physics

    asset = q4_physics.asset_for(spec)
    if asset:
        # Must be set before the recorder module is imported (go2_arx5_cfg resolves the USD at import).
        os.environ["CERBERUS_GO2_ARX5_USD"] = str(asset)
        os.environ["CERBERUS_FUSED_USD"] = str(asset)

    _install_offline_floorplan_fallback()

    import scripts.arena_mimic_go2_arx5 as rec

    num_envs = int(eval_cfg.get("parallel_envs", _DEFAULT_EVAL_CONFIG["parallel_envs"]))
    max_steps = int(eval_cfg.get("max_episode_steps", _DEFAULT_EVAL_CONFIG["max_episode_steps"]))
    dt = float(eval_cfg.get("dt", _DEFAULT_EVAL_CONFIG["dt"]))
    seed = int(eval_cfg.get("seed", _DEFAULT_EVAL_CONFIG["seed"]))
    device = str(eval_cfg.get("device", _DEFAULT_EVAL_CONFIG["device"]))
    data_root = os.environ.get("DATA")
    if data_root:
        out_dir = Path(data_root) / "il_grid_red" / "eval_tmp"
        out_dir.mkdir(parents=True, exist_ok=True)
    else:
        out_dir = Path(tempfile.mkdtemp(prefix="cerberus-eval-"))
    argv = [
        "record",
        "--headless",
        "--overwrite",
        "--pick_kind",
        "arena",
        "--pick_object",
        "dex_cube",
        "--num_envs",
        str(num_envs),
        "--num_demos",
        "1",
        "--max_attempts",
        "1",
        "--output",
        str(out_dir / "eval_dummy.hdf5"),
        "--seed",
        str(seed),
        "--device",
        device,
        "--hold_mode",
        str(spec.get("hold", "as_run")),
        "--lift_speed_m_s",
        str(float(spec.get("lift_speed_m_s", 0.10))),
        "--lift_speed_scale",
        str(float(spec.get("lift_speed_scale", 1.0))),
        "--settle_delay_s",
        str(float(spec.get("settle_delay_s", 0.0))),
        "--pick_center_dz",
        str(float(spec.get("pick_center_dz", 0.0) or 0.0)),
        "--grasp_yaw_deg",
        str(float(spec.get("grasp_yaw_deg", 0.0))),
        "--grasp_pitch_deg",
        str(float(spec.get("grasp_pitch_deg", 90.0))),
        "--grasp_forward_offset_m",
        str(float(spec.get("grasp_forward_offset_m", 0.0))),
        "--place_forward_offset_m",
        str(float(spec.get("place_forward_offset_m", 0.0))),
        "--descend_place_speed_scale",
        str(float(spec.get("descend_place_speed_scale", 1.0))),
        "--place_hold_steps",
        str(int(spec.get("place_hold_steps", 0))),
        "--max_episode_steps",
        str(max_steps),
    ]
    rec_args = rec.build_parser().parse_args(argv)
    plan = rec.resolve_plan(rec_args)
    rec.registry.get_backend(rec.BACKEND).prepare_scene_env(plan["scene_id"])
    # Launch Kit before composing the env: Isaac modules imported earlier fail with "No module named 'omni.physics'".
    _EVAL_APP = rec._launch_app(rec_args)
    rec._purge_leaked_isaaclab_assets()
    rec.registry.get_backend(rec.BACKEND).register_embodiment(rec.GO2_ARX5_EMBODIMENT)
    name, env_cfg, _kwargs = rec._compose_env(rec_args, mimic=True)
    q4_physics.apply_physics_overrides(env_cfg, spec)
    # Non-terminating episodes driven for exactly max_steps, like the scripted recorder.
    env_cfg.terminations.success = env_cfg.terminations.success.replace(func=rec._never_terminate, params={})
    if getattr(env_cfg.terminations, "time_out", None) is not None:
        env_cfg.terminations.time_out = None
    env_cfg.observations.policy.concatenate_terms = False
    env_cfg.episode_length_s = float(max_steps) * dt
    import gymnasium as gym

    env = gym.make(name, cfg=env_cfg).unwrapped
    opts = rec.emb.options_from_namespace(rec_args)
    pick_name = rec.emb.pick_entity_name(opts)
    random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except Exception:  # noqa: BLE001
        pass
    probe = _PadCubeContacts(env, pick_name, num_envs)
    scoring = cfg.get("scoring") or {}
    plate_size = scoring.get("plate_size_m", [0.10, 0.10])
    return {
        "env": env,
        "probe": probe,
        "pick_name": pick_name,
        "plate_name": rec.emb.PLATE_NAME,
        "plate_half_extents": [float(plate_size[0]) / 2.0, float(plate_size[1]) / 2.0],
        "plate_thickness_m": float(scoring.get("plate_thickness_m", _DEFAULT_EVAL_CONFIG["plate_thickness_m"])),
        "num_envs": num_envs,
        "max_steps": max_steps,
        "dt": dt,
    }


def _get_eval_env(eval_cfg: Mapping[str, Any]) -> dict[str, Any]:
    global _EVAL_ENV
    if _EVAL_ENV is None:
        _EVAL_ENV = _build_eval_env(eval_cfg)
        print(f"[eval] env built: pick={_EVAL_ENV['pick_name']} envs={_EVAL_ENV['num_envs']}", flush=True)
    return _EVAL_ENV


def _default_episode_runner(
    cell: Mapping[str, Any],
    policy: Callable[..., Any],
    config: Mapping[str, Any],
) -> dict[str, Any]:
    """Closed-loop sim rollout in the kitchen pick_place env; strict pre-registered scoring."""
    try:
        import numpy as np
        import torch
    except ImportError as exc:  # CPU laptop: honest NOT RUN instead of a crash
        raise SimulatorUnavailable(f"simulator dependencies unavailable: {exc}") from exc

    from common.cerberus_compat.isaac_data import as_tensor
    from policy.manipulation.skills.pick_place.success import pick_place_success

    eval_cfg = dict(config.get("eval") if isinstance(config.get("eval"), Mapping) else config)
    n_eval = int(cell.get("n_eval_episodes", eval_cfg.get("episodes", 20)))
    max_steps = int(eval_cfg.get("max_episode_steps", _DEFAULT_EVAL_CONFIG["max_episode_steps"]))
    if n_eval < 1 or max_steps < 1:
        raise ValueError("n_eval_episodes and max_episode_steps must be >= 1")

    try:
        state = _get_eval_env(eval_cfg)
    except SimulatorUnavailable:
        raise
    except Exception as exc:
        raise SimulatorUnavailable(f"eval env build failed: {type(exc).__name__}: {exc}") from exc

    env = state["env"]
    probe = state["probe"]
    pick_name = state["pick_name"]
    plate_name = state["plate_name"]
    num_envs = state["num_envs"]
    dt = float(eval_cfg.get("dt", state["dt"]))
    plate_half = np.asarray(
        eval_cfg.get("plate_half_extents", state["plate_half_extents"]), dtype=float
    )
    plate_thickness = float(eval_cfg.get("plate_thickness_m", state["plate_thickness_m"]))

    successes = 0
    episodes_done = 0
    while episodes_done < n_eval:
        obs, _ = env.reset()
        reset = getattr(policy, "reset", None)
        if callable(reset):
            reset()
        env_origins = as_tensor(env.scene.env_origins)
        plate_pos = as_tensor(env.scene[plate_name].data.root_pos_w) - env_origins
        plates = [
            np.asarray(
                [float(plate_pos[i, 0]), float(plate_pos[i, 1]), float(plate_pos[i, 2]) + plate_thickness / 2.0],
                dtype=float,
            )
            for i in range(num_envs)
        ]
        trajs = [
            {"cube_pos": [], "cube_vel": [], "ee_pos": [], "closed": [], "contact": []}
            for _ in range(num_envs)
        ]
        for _step in range(max_steps):
            pol = obs["policy"] if isinstance(obs, Mapping) and "policy" in obs else obs
            with torch.inference_mode():
                state_vec = torch.cat([pol[k] for k in _STATE_KEYS], dim=-1).float()
                batch_obs = {
                    "observation.state": state_vec,
                    "observation.environment_state": state_vec.clone(),
                }
                raw_action = policy(batch_obs)
                if torch.is_tensor(raw_action):
                    action_np = raw_action.detach().to("cpu", torch.float32).numpy().reshape(num_envs, -1)
                else:
                    action_np = np.asarray(raw_action, dtype=np.float32).reshape(num_envs, -1)
            # Fresh (non-inference) tensor: an inference-mode action breaks later env updates.
            action = torch.as_tensor(action_np, dtype=torch.float32, device=env.device)
            obs, _rew, _term, _trunc, _info = env.step(action)
            cube_pos = as_tensor(env.scene[pick_name].data.root_pos_w) - env_origins
            cube_lin = as_tensor(env.scene[pick_name].data.root_lin_vel_w)
            pol2 = obs["policy"] if isinstance(obs, Mapping) and "policy" in obs else obs
            eef_pos = pol2["eef_pos"]
            close_cmd = action[:, 6] < 0.0
            for i in range(num_envs):
                trajs[i]["cube_pos"].append(np.asarray(cube_pos[i].tolist(), dtype=float))
                trajs[i]["cube_vel"].append(np.asarray(cube_lin[i].tolist(), dtype=float))
                trajs[i]["ee_pos"].append(np.asarray(eef_pos[i].tolist(), dtype=float))
                trajs[i]["closed"].append(bool(close_cmd[i].item()))
                trajs[i]["contact"].append(bool(probe.contact(i)))
        for i in range(num_envs):
            if episodes_done >= n_eval:
                break
            traj = {
                "cube_pos": np.asarray(trajs[i]["cube_pos"], dtype=float),
                "cube_vel": np.asarray(trajs[i]["cube_vel"], dtype=float),
                "ee_pos": np.asarray(trajs[i]["ee_pos"], dtype=float),
                "gripper_closed": np.asarray(trajs[i]["closed"], dtype=bool),
                "gripper_contact": np.asarray(trajs[i]["contact"], dtype=bool),
                "plate_center": plates[i],
                "plate_half_extents": plate_half,
                "dt": dt,
            }
            try:
                ok = bool(pick_place_success(traj).strict_success)
            except ValueError:
                ok = False
            episodes_done += 1
            if ok:
                successes += 1
        print(
            f"[eval] cell {cell.get('algorithm')} n{cell.get('n_demos')}: episodes={episodes_done}/{n_eval} "
            f"successes={successes}",
            flush=True,
        )
    return {
        "successes": int(successes),
        "n_eval_episodes": int(n_eval),
        "episodes_scored": int(episodes_done),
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

    Converts SimulatorUnavailable into {"label": "NOT RUN", "error": ...} so CPU runs record NOT RUN
    cells; any other exception propagates. Validates successes is an int in [0, n_eval_episodes].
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
    except SimulatorUnavailable as exc:
        return {"label": "NOT RUN", "error": f"SimulatorUnavailable: {exc}"}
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
