"""The frozen Go2 rough policy inside a GRScenes home: env composition, per-env resets, command hook, state reads.

POD-ONLY in practice: every function that touches Isaac imports it inside the call, but this module lives under
``policy.locomotion`` whose ``__init__`` registers the tasks and therefore needs Isaac Lab. The pure parts it relies
on (spawn separation, metrics, assertions, clip selection) live in ``common/cerberus_eval`` and are tested locally.

Why a new composition instead of the navigation env (the H2 blocker, ``docs/reports/scene_eval_phase0.md``):
``plain_usd``'s ``build_env`` makes a 33-D navigation observation with no velocity command, while the policy needs
its 235-D training observation. The policy is frozen and must not be reshaped, so this builds the task it was
trained in -- ``Isaac-Velocity-Rough-Unitree-Go2-Cerberus-Play-v0`` -- and changes only what the scene requires:

* ``scene.terrain`` -> the preprocessed scene USD (``TerrainImporterCfg(terrain_type="usd")``);
* the height scanner's ray-cast target -> the scene's ``scan_proxy.usd`` (one clean triangle mesh, ceilings removed,
  because a downward ray from 20 m above the base would otherwise hit the ceiling);
* the terrain curriculum terms -> ``None`` (they index the generator terrain that no longer exists);
* the command manager -> a never-resampling, non-heading command buffer that only :class:`VelocityCommandHook`
  writes;
* the reset events -> deterministic (no random pose, no joint scale).

Everything the policy depends on stays identical: observation group and term order, the Play cfg's noise-off
settings, ``JointPositionAction`` with scale 0.25, decimation 4 at dt 0.005 (50 Hz), PhysX.

POD-CHECK items (cannot be verified without the app; the first sim step in ``scripts/scene_eval.py`` reports them):
terrain spawn frame == world frame; ``env_spacing`` + a shared USD leaves per-env collision filtering unverified, so
spawns must be far apart (:func:`common.cerberus_eval.scene_assertions.check_spawn_separation`); the teleport in
:func:`reset_envs_to` must be visible in the next observation.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from common.cerberus_eval.scene_assertions import check_spawn_separation
from common.cerberus_worlds.scene_geometry import floor_proxy_path, scan_proxy_path

LOCO_TASK = "Isaac-Velocity-Rough-Unitree-Go2-Cerberus-Play-v0"
ARM_LOCO_TASK = "Isaac-Velocity-Rough-Unitree-Go2-Arx5-Cerberus-Play-v0"


def task_for_embodiment(embodiment: str | None) -> str:
    """The Play task for an embodiment name. ``go2_arx5`` is the fused Go2 + ARX5 body (arm held stowed)."""
    if embodiment in (None, "", "go2"):
        return LOCO_TASK
    if embodiment == "go2_arx5":
        return ARM_LOCO_TASK
    raise ValueError(f"unknown embodiment {embodiment!r}; expected 'go2' or 'go2_arx5'")
RENDER_SCENE_PRIM_PATH = "/World/render_scene"
SCAN_PROXY_PRIM_PATH = "/World/scan_proxy"
HEIGHT_FLOOR_PRIM_PATH = "/World/height_floor"
GROUND_PRIM_PATH = "/World/ground"
DEFAULT_EPISODE_S = 120.0
DEFAULT_ENV_SPACING_M = 2.0
MIN_SPAWN_SEPARATION_M = 0.8
SCENE_LIGHT_INTENSITY = 2000.0
SCENE_LIGHT_COLOR = (0.75, 0.75, 0.75)
NEVER_S = 1.0e9


def resolve_scene(scene_id: str) -> dict[str, Any]:
    """``scene_id`` (``grscenes:<folder>``) -> the plain_usd backend's scene dict, through the registry only."""
    from common.cerberus_worlds.registry import get_backend

    return get_backend("plain_usd").load_scene(scene_id)


def prepare_scene(scene_id: str) -> None:
    """Set the process env the scene needs (MDL_SYSTEM_PATH). Call BEFORE the Isaac app launches."""
    from common.cerberus_worlds.registry import get_backend

    get_backend("plain_usd").prepare_scene_env(scene_id)


class _SceneDictPackage:
    """Adapter: a scene dict that carries the backend's compiled-package paths, shaped like a CompiledScene."""

    def __init__(self, scene: dict[str, Any]) -> None:
        self.collision_proxy = scene["collision_proxy"]
        self.render_layer = scene.get("render_layer")
        self.lidar_proxy = scene["scan_proxy"] if scene.get("scan_proxy") else scene["lidar_proxy"]
        self.floor_proxy = scene["floor_proxy"]


@dataclass(frozen=True)
class LocoScenePaths:
    """What the loco env spawns for a scene, and in which role.

    ``terrain_usd`` is the ONLY thing PhysX cooks. For a raw dataset scene that is the scene itself (session-16
    behaviour). For a compiled package it is the package's ``collision_proxy.usd`` - a few hundred boxes - and the
    detailed geometry is a VISUAL layer with collisions off. That split is the compiler's point: the cook scales with
    the geometry handed to PhysX, and a 13-50 M-triangle retail scene costs 8+ minutes of ``omni.physx.cooking``
    before the first physics step (measured session 17; it is why session 16 could not drive the store).
    """

    terrain_usd: Path
    render_layer: Path | None
    scan_proxy: Path
    floor_proxy: Path


def loco_scene_paths(scene: dict[str, Any], *, scan_proxy: str | Path | None = None,
                     compiled: Any | None = None) -> LocoScenePaths:
    """Resolve the spawn paths for ``scene``, honouring a compiled package when one is given.

    Pure (no isaaclab, no pxr), so the pytest suite covers it without a simulator. ``compiled`` is anything with
    ``collision_proxy``, ``render_layer``, ``lidar_proxy`` and ``floor_proxy`` attributes (a CompiledScene).
    """
    usd_path = scene.get("usd_path")
    if not usd_path:
        raise ValueError(f"scene {scene.get('scene_id')!r} has no usd_path (the stock scene is not supported here)")
    usd = Path(usd_path)
    if compiled is None and scene.get("collision_proxy") and scene.get("render_layer"):
        # The plain_usd backend already reports the package it found (``compiled_package``) in the scene dict, so a
        # caller that only has the dict still gets the slim collider + visual layer without passing anything.
        compiled = _SceneDictPackage(scene)
    if compiled is not None:
        collision = Path(compiled.collision_proxy)
        render_layer = Path(compiled.render_layer) if compiled.render_layer else None
        proxy = Path(scan_proxy) if scan_proxy is not None else Path(compiled.lidar_proxy)
        floor = Path(compiled.floor_proxy)
        # One definition of completeness lives in compiler.types (REQUIRED_FILES / CompiledScene.complete); the loader
        # names every missing file at once instead of dying on the first one.
        missing = []
        try:
            missing = list(compiled.missing_files)
        except AttributeError:  # a dict-shaped package or an older object: fall back to the two files it must have
            missing = [n for n, f in (("collision_proxy.usd", collision), ("render_layer.usd", render_layer))
                       if f is not None and not f.is_file()]
        if missing:
            where = getattr(compiled, "root", None) or getattr(compiled, "collision_proxy", "")
            raise FileNotFoundError(
                f"compiled package {Path(where).name if where else '?'} is incomplete: missing {', '.join(missing)} "
                f"(recompile the scene; `compile` exits 3 on this)")
    else:
        collision = usd
        render_layer = None
        proxy = Path(scan_proxy) if scan_proxy is not None else scan_proxy_path(usd)
        floor = floor_proxy_path(usd)
    if not proxy.is_file():
        raise FileNotFoundError(
            f"height-scan proxy {proxy} is missing: run scripts/build_scan_proxy.py --scene {scene.get('scene_id')}"
        )
    if not floor.is_file():
        raise FileNotFoundError(
            f"height-scan floor proxy {floor} is missing: run scripts/build_floor_proxy.py --scene "
            f"{scene.get('scene_id')}"
        )
    return LocoScenePaths(terrain_usd=collision, render_layer=render_layer, scan_proxy=proxy, floor_proxy=floor)


def author_collision_off(stage: Any, root_path: str) -> int:
    """Set ``physics:collisionEnabled = false`` on every prim under ``root_path``; returns how many it changed.

    A visual layer spawned with ``UsdFileCfg(collision_props=None)`` still gets cooked: the flag stops the spawner adding
    collision properties, not the file's own prims from being colliders. Measured session 17 on
    ``MV5M25QKTKJZ2AABAAAAAAI8``: 282 ``Cooking::cookConvexMesh`` warnings over 7 min 55 s with the render layer
    spawned that way, i.e. the visual layer was the thing being cooked, not the 316-box collision proxy. Writing the
    attribute is the only reliable way to keep PhysX off it.

    Pure pxr (takes an already-open stage), so pytest covers it with usd-core and no simulator.
    """
    from pxr import Usd, UsdPhysics

    root = stage.GetPrimAtPath(root_path)
    if not root or not root.IsValid():
        return 0
    changed = 0
    for prim in Usd.PrimRange(root):
        # Mesh, plus the Xforms that carry instanced geometry: a collider is any prim with CollisionAPI, and disabling on
        # every prim of the subtree covers both without having to classify.
        api = UsdPhysics.CollisionAPI.Apply(prim)
        attr = api.CreateCollisionEnabledAttr()
        if attr.Get() is not False:
            attr.Set(False)
            changed += 1
    return changed


def apply_loco_scene(env_cfg: Any, scene: dict[str, Any], *, scan_proxy: str | Path | None = None,
                     compiled: Any | None = None) -> None:
    """Swap the generated terrain for the scene and point the sensors at their proxies.

    With ``compiled`` (a compiled package) the terrain is the package's ``collision_proxy.usd`` (boxes), the detailed
    scene is spawned as a VISUAL-only layer with collisions off, and the sensors read the package's lidar/floor proxies.
    Without it, the behaviour is exactly session 16's: the raw scene USD is the terrain.
    """
    import isaaclab.sim as sim_utils
    from isaaclab.assets import AssetBaseCfg
    from isaaclab.terrains import TerrainImporterCfg

    paths = loco_scene_paths(scene, scan_proxy=scan_proxy, compiled=compiled)

    scene_cfg = env_cfg.scene
    scene_cfg.terrain = TerrainImporterCfg(
        prim_path=GROUND_PRIM_PATH,
        terrain_type="usd",
        usd_path=str(paths.terrain_usd),
        collision_group=-1,
        debug_vis=False,
    )
    if paths.render_layer is not None:
        # VISUAL ONLY. `collision_props=None` stops the spawner adding CollisionAPI to the meshes, and the render layer
        # is authored from the preview scene (no rigid bodies), so PhysX never cooks it. If this ever gains colliders the
        # cook time comes straight back, which is why the test asserts the spawn is collision-free.
        scene_cfg.render_scene = AssetBaseCfg(
            prim_path=RENDER_SCENE_PRIM_PATH,
            spawn=sim_utils.UsdFileCfg(usd_path=str(paths.render_layer), visible=True, collision_props=None),
        )
    scene_cfg.sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(intensity=SCENE_LIGHT_INTENSITY, color=SCENE_LIGHT_COLOR),
    )
    # VISIBLE, not `visible=False`: Isaac Lab's ray caster builds its target meshes from the prims it can see, and an
    # invisible prim contributes NOTHING. Measured in session 17 on a compiled home: with the proxy spawned invisible,
    # 0 of the JEPLO pattern's 1500 rays hit anything; flipping the live prim's visibility to `inherited` mid-run made
    # 1443 of 1500 hit. The proxy is never rendered into a camera the policy uses (the chase/ego cameras see the real
    # scene), so making it visible costs nothing and fixes the depth signal.
    scene_cfg.scan_proxy = AssetBaseCfg(
        prim_path=SCAN_PROXY_PRIM_PATH,
        spawn=sim_utils.UsdFileCfg(usd_path=str(paths.scan_proxy), visible=True),
    )

    # The HEIGHT SCANNER targets a FLOOR-ONLY mesh, not the scan proxy: the policy trained on flat ground where its
    # downward 20 m rays read one constant floor height. With walls/furniture kept, every furniture or wall top
    # under a ray injects a spike the frozen policy has never seen (the owner's check). LiDAR keeps scan_proxy.
    scene_cfg.height_floor = AssetBaseCfg(
        prim_path=HEIGHT_FLOOR_PRIM_PATH,
        spawn=sim_utils.UsdFileCfg(usd_path=str(paths.floor_proxy), visible=True),  # see the scan_proxy note above
    )
    scanner = getattr(scene_cfg, "height_scanner", None)
    if scanner is None:
        raise ValueError("the rough Play cfg has no scene.height_scanner; the policy would get no 187-cell scan")
    scanner.mesh_prim_paths = [HEIGHT_FLOOR_PRIM_PATH]

    # The curriculum terms index the generator terrain that scene_cfg.terrain no longer is.
    curriculum = getattr(env_cfg, "curriculum", None)
    for name in ("terrain_levels", "terrain_level_max", "terrain_level_frac_at_max"):
        if curriculum is not None and getattr(curriculum, name, None) is not None:
            setattr(curriculum, name, None)


def apply_deterministic_commands(env_cfg: Any) -> None:
    """One command source (the hook), one start pose (the driver's teleport), no randomisation.

    The stock velocity task resamples the command every 10 s, replaces the commanded yaw rate with a heading
    controller on every env, randomises the reset pose and scales the reset joint positions. Any of those would
    silently override the navigation command or teleport the robot mid-episode.
    """
    command = env_cfg.commands.base_velocity
    command.heading_command = False
    command.rel_standing_envs = 0.0
    command.resampling_time_range = (NEVER_S, NEVER_S)
    command.debug_vis = False

    reset_base = env_cfg.events.reset_base
    reset_base.params["pose_range"] = {"x": (0.0, 0.0), "y": (0.0, 0.0), "yaw": (0.0, 0.0)}
    reset_base.params["velocity_range"] = {axis: (0.0, 0.0) for axis in ("x", "y", "z", "roll", "pitch", "yaw")}
    env_cfg.events.reset_robot_joints.params["position_range"] = (1.0, 1.0)


def write_timings(path: str | Path | None, timings: dict[str, float]) -> None:
    """Write (or update) the build-stage timings JSON; no behaviour change, diagnostics only."""
    if path is None:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    existing: dict[str, Any] = {}
    if path.is_file():
        try:
            existing = json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            existing = {}
    existing.update({k: round(float(v), 3) for k, v in timings.items()})
    path.write_text(json.dumps(existing, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def build_loco_env(
    scene_id: str,
    spawn_poses: Sequence[Sequence[float]],
    *,
    task: str = LOCO_TASK,
    num_envs: int | None = None,
    episode_length_s: float = DEFAULT_EPISODE_S,
    seed: int = 0,
    env_spacing: float = DEFAULT_ENV_SPACING_M,
    scan_proxy: str | Path | None = None,
    compiled: Any | None = None,
    timings_path: str | Path | None = None,
    with_cameras: bool = False,
    camera_resolution: tuple[int, int] | None = None,
    extra_sensors: dict[str, Any] | None = None,
    extra_objects: dict[str, Any] | None = None,
) -> tuple[Any, dict[str, Any]]:
    """``gym.make`` the Play task in the scene and teleport every env to its ``(x, y, yaw[, floor_z])`` spawn.

    ``extra_objects`` adds rigid bodies (``RigidObjectCfg`` by name) to the scene **before** ``gym.make``. That ordering
    is not cosmetic: session 17 D found that constructing ``RigidObject(cfg)`` after the sim is running makes PhysX
    refuse the body ("Failed to create rigid body at /World/envs/env_0/props/object"), while a config placed on the scene
    before ``gym.make`` is built with the rest of the scene.

    Returns ``(wrapped_env, scene)`` where ``wrapped_env`` is the ``RslRlVecEnvWrapper`` the runner and the policy
    expect (same wrapper ``attack_env.build_attack_env`` uses). Call AFTER AppLauncher has started.
    """
    import importlib

    import gymnasium as gym
    import isaaclab_tasks  # noqa: F401  (registers the tasks)
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

    importlib.import_module("policy.locomotion")  # by name: `import policy.locomotion` shadows a local name
    from common.cerberus_compat.cfg_registry import load_env_cfg

    n = len(spawn_poses) if num_envs is None else int(num_envs)
    if n != len(spawn_poses):
        raise ValueError(f"num_envs={n} but {len(spawn_poses)} spawn poses were given")
    problems = check_spawn_separation(spawn_poses, MIN_SPAWN_SEPARATION_M)
    if problems:
        raise ValueError("spawn poses are too close for a shared scene: " + "; ".join(problems))

    t0 = time.perf_counter()
    scene = resolve_scene(scene_id)
    t_scene = time.perf_counter()
    env_cfg = load_env_cfg(task)
    if os.environ.get("CERBERUS_DISABLE_FABRIC") == "1" and hasattr(env_cfg, "sim"):
        # Replay teleports the articulation directly. With Fabric the renderer keeps the prim transforms from spawn
        # (measured session 7: sim root = logged, USD base = 0, robot never on camera); USD I/O lets the physics
        # step publish the transforms the renderer reads.
        env_cfg.sim.use_fabric = False
    t_cfg = time.perf_counter()
    env_cfg.scene.num_envs = n
    env_cfg.scene.env_spacing = float(env_spacing)
    env_cfg.episode_length_s = float(episode_length_s)
    env_cfg.seed = int(seed)
    apply_loco_scene(env_cfg, scene, scan_proxy=scan_proxy, compiled=compiled)
    apply_deterministic_commands(env_cfg)
    for sensor_name, sensor_cfg in (extra_sensors or {}).items():
        # an optional sensor (e.g. the JEPLO LiDAR) must go through the scene manager so its buffers initialise
        setattr(env_cfg.scene, sensor_name, sensor_cfg)
    for object_name, object_cfg in (extra_objects or {}).items():
        # rigid bodies must exist BEFORE gym.make; see the docstring for the PhysX failure this prevents
        setattr(env_cfg.scene, object_name, object_cfg)
    if with_cameras:
        # only the clip/replay step needs a capture-capable visualizer; metric runs must not pay for rendering
        from policy.locomotion.core.script_utils import ensure_capture_visualizer

        ensure_capture_visualizer(env_cfg)
        if camera_resolution is not None:
            width, height = (int(v) for v in camera_resolution)
            if width <= 0 or height <= 0:
                raise ValueError("camera resolution must be positive")
            env_cfg.viewer.resolution = (width, height)
    t_apply = time.perf_counter()

    # gym.make is where the scene USD stage loads, the scan-proxy mesh is built and the articulation is
    # initialised. They are one call in Isaac Lab, so they are timed together and named for what they cover.
    raw_env = gym.make(task, cfg=env_cfg)
    t_make = time.perf_counter()
    if compiled is not None or (scene.get("render_layer") and scene.get("collision_proxy")):
        # The visual layer must not be a collider: PhysX cooks whatever has collision enabled, and on a 13 M-triangle
        # commercial scene that is 7+ minutes before the first step (measured 282 cook warnings past 7:55 on the
        # round-4 box). Authored after the spawn, because the spawner cannot be asked to strip it.
        try:
            import omni.usd

            changed = author_collision_off(omni.usd.get_context().get_stage(), RENDER_SCENE_PRIM_PATH)
            print(f"[scene_env] render layer collisions off on {changed} prim(s) under {RENDER_SCENE_PRIM_PATH}",
                  flush=True)
        except Exception as exc:  # the attribute is an optimisation, never a reason to lose a run
            print(f"[scene_env] could not disable collisions on the render layer: {exc}", flush=True)
    env = RslRlVecEnvWrapper(raw_env, clip_actions=None)
    env.reset()  # initialises the managers/buffers; the teleport below is what actually places the robots
    t_reset = time.perf_counter()
    reset_envs_to(env, spawn_poses)
    t_teleport = time.perf_counter()

    timings = {
        "scene_resolve_s": t_scene - t0,
        "cfg_load_s": t_cfg - t_scene,
        "scene_apply_s": t_apply - t_cfg,
        "gym_make_s__stage_load_mesh_build_articulation_init": t_make - t_apply,
        "wrapper_and_reset_s": t_reset - t_make,
        "teleport_s": t_teleport - t_reset,
        "build_total_s": t_teleport - t0,
    }
    write_timings(timings_path, timings)
    print("[scene_env] build timings: " + json.dumps({k: round(v, 2) for k, v in timings.items()}), flush=True)
    return env, scene


def build_flat_env(
    *,
    task: str = LOCO_TASK,
    num_envs: int = 1,
    episode_length_s: float = 600.0,
    seed: int = 0,
    extra_sensors: dict[str, Any] | None = None,
    extra_objects: dict[str, Any] | None = None,
) -> tuple[Any, dict[str, Any]]:
    """The same Play task on its own generated flat terrain: the reference run with no GRScenes geometry.

    Session 17 needed a control for two questions at once: does a policy track a commanded speed when the house is
    not in the way (the scene's friction, height scan and contact geometry all change the answer), and does the
    deployed pipeline agree with the training environment (item 4)? This builds the task exactly as
    :func:`build_loco_env` does minus ``apply_loco_scene`` - the stock terrain generator, the stock height scanner and
    the same deterministic command buffer - so the only difference from the house run is the world.

    Call AFTER AppLauncher has started. Returns ``(wrapped_env, {"scene_id": "flat", "usd_path": None})``.
    """
    import importlib

    import gymnasium as gym
    import isaaclab_tasks  # noqa: F401  (registers the tasks)
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

    importlib.import_module("policy.locomotion")
    from common.cerberus_compat.cfg_registry import load_env_cfg

    env_cfg = load_env_cfg(task)
    if os.environ.get("CERBERUS_DISABLE_FABRIC") == "1" and hasattr(env_cfg, "sim"):
        env_cfg.sim.use_fabric = False
    env_cfg.scene.num_envs = int(num_envs)
    env_cfg.episode_length_s = float(episode_length_s)
    env_cfg.seed = int(seed)
    apply_deterministic_commands(env_cfg)
    for sensor_name, sensor_cfg in (extra_sensors or {}).items():
        setattr(env_cfg.scene, sensor_name, sensor_cfg)
    for object_name, object_cfg in (extra_objects or {}).items():
        # rigid bodies must exist BEFORE gym.make, exactly as in build_loco_env
        setattr(env_cfg.scene, object_name, object_cfg)
    raw_env = gym.make(task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(raw_env, clip_actions=None)
    env.reset()
    print("[scene_env] build timings: flat terrain (no scene USD), stock height scanner", flush=True)
    return env, {"scene_id": "flat", "usd_path": None, "variant": "flat"}


def reset_envs_to(env: Any, poses: Sequence[Sequence[float]]) -> Any:
    """Teleport the envs named by ``poses``; returns the fresh observation.

    ``poses`` is one entry per env, each ``(x, y, yaw)`` / ``(x, y, yaw, floor_z)`` in the scene/world frame (metres,
    radians) or ``None`` to leave that env running (the navigation loop starts episodes on individual envs). The
    teleport is a write to the sim state, not a randomisation: it is the only way to give each env its own start
    pose, since ``init_state`` is one value for the whole articulation cfg.
    """
    import torch

    from common.cerberus_compat.quat import to_isaac

    raw = env.unwrapped
    n = raw.num_envs
    if len(poses) != n:
        raise ValueError(f"{len(poses)} poses for {n} envs")
    selected = [(i, p) for i, p in enumerate(poses) if p is not None]
    if not selected:
        return env.get_observations()
    device = raw.device
    ids = torch.tensor([i for i, _ in selected], device=device, dtype=torch.long)
    active = [p for _, p in selected]
    asset = raw.scene["robot"]

    default_root = asset.data.default_root_state[ids].clone()
    x = torch.tensor([float(p[0]) for p in active], device=device, dtype=default_root.dtype)
    y = torch.tensor([float(p[1]) for p in active], device=device, dtype=default_root.dtype)
    yaw = torch.tensor([float(p[2]) for p in active], device=device, dtype=default_root.dtype)
    floor_z = torch.tensor([float(p[3]) if len(p) > 3 else 0.0 for p in active], device=device, dtype=default_root.dtype)
    root = default_root.clone()
    root[:, 0] = x
    root[:, 1] = y
    root[:, 2] = default_root[:, 2] + floor_z
    half = yaw / 2.0
    quats = torch.stack([torch.cos(half), torch.zeros_like(half), torch.zeros_like(half), torch.sin(half)], dim=1)
    root[:, 3:7] = torch.tensor([to_isaac(tuple(q)) for q in quats.tolist()], device=device, dtype=root.dtype)

    asset.write_root_pose_to_sim(root[:, :7], env_ids=ids)
    asset.write_root_velocity_to_sim(torch.zeros((len(active), 6), device=device, dtype=root.dtype), env_ids=ids)
    asset.write_joint_state_to_sim(
        asset.data.default_joint_pos[ids].clone(),
        torch.zeros((len(active), asset.num_joints), device=device, dtype=root.dtype),
        env_ids=ids,
    )
    raw.scene.write_data_to_sim()
    if getattr(raw, "episode_length_buf", None) is not None:
        raw.episode_length_buf[ids] = 0
    termination = getattr(raw, "termination_manager", None)
    if termination is not None and hasattr(termination, "reset"):
        termination.reset(ids)
    return env.get_observations()


class VelocityCommandHook:
    """The B1 command channel: writes ``vel_command_b`` directly, the buffer the command term itself samples.

    Same mechanism ``adversarial_robustness.attack_env.ManagerBasedHooks.apply_command`` uses for x/y (confirmed in
    H2), extended to the yaw rate. Re-applied every step because the term would otherwise overwrite it on its own
    (long) timer.
    """

    def __init__(self, env: Any, command_name: str = "base_velocity") -> None:
        self.env = env.unwrapped
        self.term = self.env.command_manager.get_term(command_name)

    def apply(self, commands: Any) -> None:
        """``commands``: tensor (num_envs, 3) of ``(vx, vy, wz)``."""
        self.term.vel_command_b[:, :3] = commands

    def zero(self) -> None:
        self.term.vel_command_b[:, :3] = 0.0


def load_policy(env: Any, task: str = LOCO_TASK, checkpoint: str | None = None, device: str | None = None):
    """Load the frozen actor as ``obs -> actions``: the H2 path (``train_adversary.load_frozen_policy``'s sequence).

    ``check_checkpoint_format`` -> ``make_runner`` -> ``runner.load`` -> ``runner.get_inference_policy``, applied to
    the scene env (an ``RslRlVecEnvWrapper``) instead of a throwaway env. Nothing is trained; parameters are frozen
    and the policy is put in eval mode.
    """
    from common.cerberus_compat.cfg_registry import load_agent_cfg
    from common.cerberus_compat.rsl_rl_compat import (
        check_checkpoint_format,
        make_runner,
    )

    if checkpoint is None:
        raise ValueError("a checkpoint path is required")
    agent_cfg = load_agent_cfg(task)
    fmt = check_checkpoint_format(checkpoint)
    print(f"[scene_env] frozen policy checkpoint format: {fmt}")
    runner = make_runner(env, agent_cfg, log_dir=None, device=device or getattr(agent_cfg, "device", "cuda:0"))
    runner.load(checkpoint)
    policy = runner.get_inference_policy(device=env.unwrapped.device)
    for parameter in policy.parameters():
        parameter.requires_grad_(False)
    policy.eval()
    return policy


def fresh_observations(env: Any):
    """Recompute the observation after a command write; ``get_observations()`` can return the cached reset value."""
    return env.unwrapped.observation_manager.compute()


def read_poses(env: Any):
    """``(num_envs, 3)`` tensor of ``(x, y, yaw)`` in the world frame."""
    import torch

    from common.cerberus_compat.quat import from_isaac

    data = env.unwrapped.scene["robot"].data
    # Isaac Lab 3.0's ProxyArray reports shape (num_envs,) for pose terms even though one entry holds 3/4 values,
    # so index per env instead of slicing (measured 2026-11-24; slicing raised "quaternion last dim must be 4").
    n = int(env.unwrapped.num_envs)
    pos = torch.stack([data.root_pos_w[i] for i in range(n)])[:, :3]
    q = torch.stack([from_isaac(data.root_quat_w[i]) for i in range(n)])
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return torch.stack([pos[:, 0], pos[:, 1], yaw], dim=1)


def read_fall_flags(env: Any):
    """Per-env True when a NON-timeout termination term fired (base contact / illegal contact)."""
    import torch

    raw = env.unwrapped
    manager = getattr(raw, "termination_manager", None)
    flags = torch.zeros(raw.num_envs, dtype=torch.bool, device=raw.device)
    if manager is None:
        return flags
    for name in getattr(manager, "active_terms", []):
        if name == "time_out":
            continue
        try:
            term = manager.get_term(name)
        except Exception as e:  # noqa: BLE001 - a term that cannot be read is not a fall signal
            print(f"[scene_env] WARNING: termination term {name!r} unreadable ({type(e).__name__}: {e})")
            continue
        if term is not None:
            flags |= term.bool()
    return flags


def stand_metrics(env: Any, base_name: str = "base", foot_names: Sequence[str] = ("FL_foot", "FR_foot", "RL_foot", "RR_foot")):
    """``{"base_minus_foot_z": tensor}`` or None when the bodies are not in this articulation."""
    asset = env.unwrapped.scene["robot"]
    base_ids = asset.find_bodies(base_name)[0]
    foot_ids = asset.find_bodies(list(foot_names))[0]
    if not base_ids or len(foot_ids) < 4:
        return None
    z = asset.data.body_pos_w[:, :, 2]
    return {"base_minus_foot_z": z[:, base_ids[0]] - z[:, foot_ids].mean(dim=1)}


def nonfinite_obs_rows(obs: Any) -> list[int]:
    """Indices of envs whose observation holds a NaN/inf (torch tensor)."""
    import torch

    if not isinstance(obs, torch.Tensor):
        return []
    return torch.nonzero(~torch.isfinite(obs).all(dim=1)).flatten().tolist()
