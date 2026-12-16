# JEPLO environment (`go2_parkour`) — Lab 3.0 / Python 3.12 breakage list

Scope: porting `third_party/jeplo/training/go2_parkour` (JEPLO, GPL-3.0; local checkout
`/home/kevin/Documents/Projects/cerberus-robotics/third_party/jeplo/...`) from Isaac Lab 2.3.2 / Python 3.11 to
Isaac Lab 3.0.0 / Isaac Sim 6.2.0 / Python 3.12 for the fused `GO2_ARX5_CFG` embodiment.

Evidence is from the two read-only Lab source trees on the laptop:
`data/ref/IsaacLab-v2.3.2` and `data/ref/IsaacLab-v3.0.0` (paths below are relative to `source/` unless noted).
Nothing in this table was run in a simulator (CPU-only session): every "fix" is a source-level port.
Round 2 added CPU torch testing in the CPU venv (`data/ref/venv_cpu`, torch 2.11 CPU) and comparisons against
the REAL Lab 3.0 `isaaclab.utils.math` loaded by file path. Labels: MEASURED = observed on this laptop
(diff/reading/CPU numpy + CPU torch tests), INFERRED = derived from source, NOT RUN = simulator execution.
Simulator-facing code remains UNTESTED IN SIMULATOR.

Status legend: **DONE** = fixed in `policy/locomotion/plugins/jeplo_lab3/env/`; **TODO** = not fixed here.

## 1. Summary table

| # | Area | JEPLO `go2_parkour` site (file:line) | Lab 2.3.2 evidence | Lab 3.0 evidence | Cause | Fix in port | Status |
|---|---|---|---|---|---|---|---|
| 1 | Python pin | `pyproject.toml:8` `requires-python = ">=3.10,<3.12"` | — | `source/isaaclab/pyproject.toml:18` `requires-python = ">=3.12"` | Package metadata forbids installing on the Lab 3.0 Python 3.12 env | Do not `pip install` the JEPLO package; plugin package has no `<3.12` pin (or relax to `<3.13` if packaged) | DONE |
| 2 | Sensor factory error (`Mid360RayCaster`) | `sensor/mid360_raycaster.py:30` `class Mid360RayCaster(RayCaster)` | `sensors/ray_caster/ray_caster.py:15` plain `class RayCaster(SensorBase)` (2.3.2) | `isaaclab/utils/backend_utils.py:51-58`; `isaaclab/sensors/ray_caster/ray_caster.py:12` `class RayCaster(FactoryBase, BaseRayCaster)` | `FactoryBase.__init_subclass__` rejects any subclass whose `__module__` does not start with `isaaclab` (see §2) | Subclass the concrete backend mixin class instead: `isaaclab_physx.sensors.ray_caster.RayCaster` (no `FactoryBase` in its MRO, `isaaclab_physx/.../ray_caster.py:177`). Set `RayCasterCfg.class_type` to the port class if declared in a scene cfg | DONE |
| 3 | Ray-caster internals changed to warp-first | `sensor/mid360_raycaster.py:33-64` (`_initialize_rays_impl`, `_update_buffers_impl(env_ids)`, `_apply_offset` with torch tensors, `self._view.count`) | `sensors/ray_caster/ray_caster.py:216-308` (torch `ray_starts`/`ray_directions`, override points) | `isaaclab/sensors/ray_caster/base_ray_caster.py:219-249,273-337`; `isaaclab_physx/sensors/ray_caster/ray_caster.py:177-271` | 3.0 rays live in Warp `ProxyArray` (`ray_starts`, `ray_directions`) and `_update_buffers_impl(env_mask: wp.array)` launches Warp kernels; PhysX subclass adds CUDA-graph capture | Ported `Mid360RayCaster` subclasses the PhysX implementation, samples Livox rays into the `ray_starts`/`ray_directions` torch views for the masked envs before calling `super()._update_buffers_impl(env_mask)`; offset applied with 3.0 xyzw `math_utils.quat_apply` | DONE |
| 4 | Quaternion convention wxyz → xyzw | `sensor/mid360_raycaster.py:25,43,69-71`; `sensor/spherical_depth_generator.py:189-192,205-208`; `tasks/go2_loco_env.py:436-437,543-546,843-844,1115-1118`; `tasks/go2_loco_events.py:71-76`; `tasks/go2_loco_env_cfg.py:234` (`rot=(0.0, 1.0, 0.0, 0.0)`) | `isaaclab/utils/math.py:274-300` returns `[qw,qx,qy,qz]`; `:456` unpacks `q_w,q_x,q_y,q_z`; `ray_caster_cfg.py` OffsetCfg default `(1,0,0,0)` | `isaaclab/utils/math.py:289` returns `[qx,qy,qz,qw]`; `:451` unpacks `q_x,q_y,q_z,q_w`; `ray_caster_cfg.py:34` OffsetCfg default `(0,0,0,1)` `(x,y,z,w)` | All Lab 3.0 orientation helpers now read/write xyzw; the JEPLO literal offset `(0,1,0,0)` silently changes meaning (180° about x in wxyz → 180° about y in xyzw) | Literal offset converted to `(1.0, 0.0, 0.0, 0.0)` (180° about x in xyzw). Every `math_utils` call uses the 3.0 xyzw API; no manual wxyz reordering anywhere in the port; CPU test asserts old/new meaning differs (§3) | DONE |
| 5 | `SphericalDepthGenerator` reads `ray_hits_w` and robot root pose as torch tensors | `sensor/spherical_depth_generator.py:191-192,202,205-208` | `sensors/ray_caster/ray_caster_data.py:25` `ray_hits_w: torch.Tensor`; articulation data fields are torch tensors | `isaaclab/sensors/ray_caster/ray_caster_data.py:50-66` returns `ProxyArray`; `assets/articulation/base_articulation_data.py:336,756,1364,1370,...` return `ProxyArray` | ProxyArray is warp-first; number ops forward with a one-time DeprecationWarning but are not the intended API | `as_tensor(...)` (`common/cerberus_compat/isaac_data.py`) / `.torch` used at every sensor/asset read in the port | DONE |
| 6 | `patterns` API | `sensor/lidar_pattern.py:24,75-88` (`PatternBaseCfg` subclass) | `sensors/ray_caster/patterns/patterns_cfg.py:22-25` `func(cfg, device) -> (starts, dirs)` | `sensors/ray_caster/patterns/patterns_cfg.py:22-25` identical signature | Compatible | Kept; pattern function is torch-only, math moved to a numpy helper for CPU tests | DONE |
| 7 | `Scan mode` data file path / packaging | `sensor/livox_scan_generator.py:79-95` loads `scan_mode/<name>.npy` next to module | — | — | Data file not shipped in the plugin (6.4 MB `mid360.npy`); not committed to git | Loader resolves `JEPLO_SCAN_MODE_DIR` env var → plugin `scan_mode/` → repo `third_party/jeplo/training/go2_parkour/go2_parkour/sensor/scan_mode`; raises clear error if absent; test loads the real file when the checkout exists (skip otherwise) | DONE |
| 8 | DirectRLEnv construction: scene entities must be declared in scene cfg | `tasks/go2_loco_env.py:333-403` (`_setup_scene` manually creates robot/sensors/terrain and calls `self.scene.clone_environments`, `filter_collisions`) | `scene/interactive_scene.py:217` `clone_environments`; `:277` `filter_collisions`; `envs/direct_rl_env.py:77-...` builds scene then calls `_setup_scene` | `scene/interactive_scene.py:153-173` `scene_from_cfg` + clone plan only when scene cfg has entity fields; `_add_entities_from_cfg` `:757-840`; `envs/direct_rl_env.py:149` `instantiate(self.cfg.scene)`; no `clone_environments` method | Manually spawned robot/sensors in `_setup_scene` are not replicated across envs by Lab 3.0's clone plan | `Go2LocoSceneCfg(InteractiveSceneCfg)` declares terrain, robot, height scanners, mid360, contact sensor, light; `_setup_scene` only binds references and does terrain goal bookkeeping | DONE |
| 9 | DirectRLEnv API: `cfg.validate()`, obs dict path, UI/camera | `tasks/go2_loco_env.py:539-551,570-671,835-853` | `envs/direct_rl_env.py` 2.3.2 has `viewport_camera_controller` and calls `_get_observations` directly | `envs/direct_rl_env.py:87` `validate(cfg)`; `:119` `_init_sim`; `:738` `_compute_observations` applies obs noise; `viewport_camera_controller` creation removed (old `ViewportCameraController` is a deprecated shim, `envs/ui/viewport_camera_controller.py:36-49`); `sim.has_gui` is a property (`sim/simulation_context.py:303`) | Port code touched `self.viewport_camera_controller`, `sim.has_gui()`; obs hook signature unchanged (`_get_observations(self)`), but returning `{"policy","depth"}` relies on rsl_rl wrapper to keep extra keys | Guarded camera tracking (`getattr(self, "viewport_camera_controller", None)`); keep `_get_observations(self, pure=False)` returning `{"policy","depth"}`; `_compute_observations` only touches `obs["policy"]` (depth passes through); no `sim.has_gui()` call | DONE |
| 10 | Sim backend config moved | `tasks/go2_loco_env_cfg.py:23,164-174` `SimulationCfg(physx=PhysxCfg(...))` imported from `isaaclab.sim` | `sim/simulation_cfg.py:412` `physx: PhysxCfg = PhysxCfg()`; `PhysxCfg` exported from `isaaclab.sim` | `sim/simulation_cfg.py:114` `physics: PhysicsCfg | None`; `PhysxCfg` lives in `isaaclab_physx/physics/physx_manager_cfg.py:33`; `isaaclab/sim/__init__.pyi` does not export `PhysxCfg`; `enable_external_forces_every_iteration` deprecated (`isaaclab_physx/physics/physx_manager.py:900`); default backend on Lab 3.0 velocity cfgs is Newton | Constructing `SimulationCfg(physx=...)` raises TypeError / unknown kwarg; and Newton default would change the plant | Build `SimulationCfg(dt=1/200, render_interval=decimation, physics_material=..., physics=PhysxCfg(gpu_max_rigid_patch_count=...))` with lazy import of `PhysxCfg` from `isaaclab_physx.physics`, and call `common.cerberus_compat.physics.pin_physx(self.sim)` + `sim_cfg.use_newton_actuators = False` | DONE |
| 11 | `Physx` material cfg types | `tasks/go2_loco_env_cfg.py:166-172,197-203` `sim_utils.RigidBodyMaterialCfg` | `sim/spawners/materials/physics_materials_cfg.py` 2.3.2 | `terrains/terrain_importer_cfg.py:94` expects `RigidBodyMaterialBaseCfg`/fragments; `sim_utils.RigidBodyMaterialCfg` still exported (`isaaclab/sim/__init__.pyi:121`) but is the PhysX subclass (`isaaclab_physx/.../physics_materials_cfg.py:308`) | Type mismatch if used where base fragment expected; should still work where legacy accepted | Keep `RigidBodyMaterialCfg` for `physics_material` (documented legacy accepted) and pin PhysX | DONE |
| 12 | Terrain importer/generator instantiation & cfg | `terrain/parkour_terrain_importer.py:37,55-58` (`cfg.validate()`, `ParkourTerrainGenerator(...)`) | `terrains/terrain_importer.py:77` `cfg.validate()`; `:89` `self.cfg.terrain_generator.class_type(...)` | `terrains/terrain_importer.py:71` `validate(cfg)`; `:89` `instantiate(self.cfg.terrain_generator, device=...)`; `terrain_importer_cfg.py:24`, `terrain_generator_cfg.py:31` `class_type` now `type|str`; `TerrainImporterCfg.visual_material` default MISSING resolved in `__post_init__` (`:80,124`) | Direct constructor call bypasses cfg machinery; cfg.validate still exists via configclass but new `validate()` helper is canonical; `visual_material=None` explicit is fine | `ParkourTerrainImporter` port calls `ParkourTerrainGenerator(cfg=..., device=...)` (or `instantiate`) and uses `validate(cfg)`-compatible `cfg.validate()`; declares `class_type` string/class for terrain and terrain generator in the scene cfg | DONE |
| 13 | Terrain generator base class changes | `terrain/parkour_terrain_generator.py:20-45` subclasses `TerrainGenerator`; overrides `_add_sub_terrain(..., sub_terrain_goal)` and `_get_terrain_mesh(...) -> 7-tuple` | `terrains/terrain_generator.py:294,342` same override points; `_get_terrain_mesh -> (mesh, origin)` | `terrains/terrain_generator.py:105-185` base `__init__` calls `_generate_curriculum_terrains()` then `_add_terrain_border()` and concatenates; `_add_sub_terrain(mesh,origin,row,col,cfg)` `:294`; `_get_terrain_mesh(...) -> 2-tuple` `:342`; proportions dtype float `:216,237` | Base API changed for `_add_sub_terrain` / `_get_terrain_mesh` signature; JEPLO overrides both with different arity, still valid because overridden methods call each other; base also mutates `sub_cfg.*` before generation | Kept JEPLO overrides (self-consistent); documented that base method signatures differ and must not be called; ported `cfg.copy()` → `.copy()` still works (`configclass` adds `copy`), proportions cast `dtype=float` in port | DONE |
| 14 | Terrain border / ray-caster mesh prims | `terrain/parkour_terrain_generator.py:158` `make_border` | `terrains/trimesh/utils.py:make_border` | same import path exists (`isaaclab/terrains/trimesh/utils.py`) | Compatible | unchanged | DONE |
| 15 | Actuator / motor API: `class_type` & config field renames | `motor/random_dc_motor.py:15,50-55`; `assets/unitree_actuator.py:9,95-100,125-130` | `actuators/actuator_base_cfg.py` has `effort_limit`, `velocity_limit`, `effort_limit_sim`, `velocity_limit_sim`; `DCMotorCfg` fields `effort_limit`, `saturation_effort`, `velocity_limit`; `DelayedPDActuatorCfg` `min_delay/max_delay` | `actuators/actuator_base_cfg.py:39,52,73,79,86,93` renames: `actuator_effort_limit`, `actuator_velocity_limit`, `joint_effort_limit`, `joint_velocity_limit` (old names deprecated aliases); `actuator_pd_cfg.py:28,40,47,62,81` `class_type` may be `"{DIR}.actuator_pd:DCMotor"` string; `actuator_collection.py:34,297-355` `instantiate(actuator_cfg, **kwargs)` drives groups | Custom `RandomDCMotorCfg`/`UnitreeActuatorCfg` with `class_type` class objects still work; but old cfg kwargs emit rename/conflict warnings | Ported configs use `actuator_effort_limit` / `actuator_velocity_limit`, keep `class_type = <our class>` (class object, resolved directly by `instantiate`) | DONE |
| 16 | Actuator `compute` / `_clip_effort` signatures | `motor/random_dc_motor.py:29-46` calls `self._clip_effort(self.computed_effort)`; `assets/unitree_actuator.py:78-91` overrides `_clip_effort(self, effort)` and calls `super().compute(...)` | `actuators/actuator_pd.py:295` `_clip_effort(self, effort)` 1-arg in 2.3.2; `DCMotor.compute` same as IdealPD | `actuators/actuator_pd.py:227` Implicit, `:319-336` IdealPD `compute`, `:421` `DCMotor._clip_effort(self, effort, joint_vel)` 2-arg; `IdealPDActuator.compute` calls `self._clip_effort(self.computed_effort, joint_vel)` | `RandomDCMotor.compute` calls `_clip_effort` with 1 arg -> TypeError; `UnitreeActuator._clip_effort(effort)` misses `joint_vel` arg -> TypeError when `super().compute` calls it | Port `RandomDCMotor.compute` to call `_clip_effort(effort, joint_vel)` and compute torque with 3.0 `DCMotor` semantics; `UnitreeActuator._clip_effort(self, effort, joint_vel=None)` accepts the 3.0 argument and keeps the JEPLO torque-speed curve | DONE |
| 17 | Actuator base init / helper methods / gains ownership | `assets/unitree_actuator.py:47-57` `self._parse_joint_parameter(...)`; `tasks/go2_loco_env.py:928-936` writes `actuator.stiffness[env_ids,:]`; `:655-656` reads `actuators["GO2HV"].stiffness` | `actuators/actuator_base.py:312` `_parse_joint_parameter`; implicit actuator stiffness tensor mutable | `actuators/actuator_base.py:23` `resolve_joint_parameter(...)` module function; `:137-233` new constructor signature; no `_parse_joint_parameter`; `actuators/actuator_pd.py:131-180` implicit `stiffness/damping` are articulation-owned and setters warn/ignore (`_warn_articulation_owned_write`); `base_articulation.py:1109,1157` `write_joint_stiffness_to_sim_index` / `write_joint_damping_to_sim_index`; actuator group key for our embodiment is `"base_legs"` not `"GO2HV"` | `AttributeError` on `_parse_joint_parameter`; gain-curriculum assignment silently ignored on implicit actuators; wrong group key on GO2_ARX5 | Ported `UnitreeActuator` uses `resolve_joint_parameter`; env applies gain curriculum via `write_joint_stiffness_to_sim_index`/`write_joint_damping_to_sim_index` on the leg joint indices (works for both implicit and explicit backends) and reads stiffness/damping from `robot.data.joint_stiffness/joint_damping.torch` (no group-name dependency) | DONE |
| 18 | `UnitreeActuator` / `RandomDCMotor` `ArticulationActions` | `assets/unitree_actuator.py:11,17`; `motor/random_dc_motor.py:17` | `utils/types.py:ArticulationActions` fields `joint_positions/joint_velocities/joint_efforts` (+ indices) | `utils/types.py:17-40` unchanged fields (+ `joint_indices` optional) | Compatible | unchanged | DONE |
| 19 | Robot is not legs-only Go2; asset order interleaves | `tasks/go2_loco_env.py:62-88` asserts `joint_names == POLICY_JOINT_NAMES`; `tasks/go2_loco_env_cfg.py:209` `GO2_CFG_UNITREE`; `:234` offset; `assets/unitree.py:72-160` hand-built UrdfFileCfg Go2s | `GO2_CFG_*` in JEPLO build from a URDF file with 12 joints | Embodiment `GO2_ARX5_CFG` (`common/cerberus_description/go2_arx5_cfg.py`) is 20 DoF (12 legs + joint1..6 + joint7/8), robot joint order interleaves arm joint1 between legs, `UNITREE_GO2_CFG` USD (no hand-built URDF); `base_articulation.py:531,555` find_bodies/find_joints; `go2_arx5_spec.py:GO2_ARX5_BASE_PRIM_REL_PATH="Geometry/base"` | Assert fails; positional slices mix arm joint1 into leg tensors; JEPLO's Go2 URDF robot must not be used | Env cfg robot = `GO2_ARX5_CFG` from `common/cerberus_description` (asset/masses/URDF untouched) with only the leg actuator group swapped to JEPLO `UnitreeActuatorCfg_Go2HV` (`assets/go2_arx5.py`); all policy leg tensors/actions/obs resolved **by joint name** via `find_joints(POLICY_JOINT_NAMES, preserve_order=True)`; arm joints (6) resolved by name too | DONE |
| 20 | Robot root/body properties via PhysX view | `tasks/go2_loco_env.py:96-102` `root_physx_view.get_masses()` and `.get_material_properties()` then torch `.mean(dim=1)` | `assets/articulation/articulation.py` `root_physx_view`; PhysX tensor API returned torch tensors in 2.3.2 | `isaaclab_physx/assets/articulation/articulation.py:187,4653` `root_physx_view` is deprecated; `root_view.get_masses()` returns warp array (`articulation_data.py:1756`, `wp.clone`); material events wrap via `wp.to_torch(...)` (`isaaclab_physx/envs/mdp/events.py:118`); `base_articulation_data.py:756` `body_mass` | Warp arrays have no torch `.mean(dim=1)` / slicing semantics expected by JEPLO | Mass delta uses `data.body_mass.torch`; material mean uses `wp.to_torch(root_view.get_material_properties())` (lazy import warp); all under `as_tensor` | DONE |
| 21 | Event terms import path | `tasks/go2_loco_env_cfg.py:20` `import isaaclab_tasks.manager_based.locomotion.velocity.mdp as mdp` | `isaaclab_tasks/manager_based/locomotion/velocity/mdp/__init__.py` exists in 2.3.2 | 3.0 tree has no `manager_based` package (`isaaclab_tasks/core/velocity/mdp` and `isaaclab/isaaclab/envs/mdp`); the five used terms live in `isaaclab/envs/mdp/events.py:152,237,460,1217,1407` and are exported by `isaaclab.envs.mdp` (`envs/mdp/__init__.pyi:55-71`) | ModuleNotFoundError at import | Import `isaaclab.envs.mdp as mdp` in the port | DONE |
| 22 | Event functions use render/root writers & ProxyArray | `tasks/go2_loco_events.py:28-88` (`env._robot.write_root_pose_to_sim`, `write_root_velocity_to_sim`, `env._robot.data.default_root_state[env_ids]`, `env._robot.data.root_quat_w`) | 2.3.2 `write_root_pose_to_sim` primary API; data fields torch | `base_articulation.py:2936,2978` writers deprecated in favour of `_index` variants; `base_articulation_data.py:329` `default_root_state` ProxyArray; `write_root_pose_to_sim_index(root_pose=..., env_ids=...)` `:641`; `write_root_velocity_to_sim_index` `:811` | Deprecated aliases still work, ProxyArray indexing works noisily; root pose layout still 7 = pos3+quat4 (now xyzw) | Ported events use `as_tensor(...).torch`/`.clone()` and the `_index` writers; orientation composition stays `quat_mul(root_quat, quat_from_euler_xyz(...))` which is convention-consistent in 3.0 xyzw | DONE |
| 23 | Contact sensor / data API | `tasks/go2_loco_env.py:121-123,573-577,728-729` (`find_bodies` on contact sensor, `net_forces_w`, `net_forces_w_history`, data indexing) | `sensors/contact_sensor/contact_sensor.py` plain SensorBase; data fields torch | `sensors/contact_sensor/contact_sensor.py:12-29` FactoryBase; `base_contact_sensor.py:258` `find_bodies`; `isaaclab_physx/.../contact_sensor_data.py:74-105` `net_forces_w`, `net_forces_w_history` return `ProxyArray`; `contact_sensor_cfg.py:24` `class_type` str; `history_length` moved into ContactSensorCfg (`:79`) | ProxyArray not torch; `class_type` instantiation path changed (we do not subclass) | `ContactSensorCfg` instantiated via scene cfg (factory resolves); reads wrapped with `as_tensor(...)`; `history_length=3`, `track_air_time=True`, `track_pose=True` remain cfg fields | DONE |
| 24 | `root_state_w`, `soft_joint_pos_limits`, etc. ProxyArray + 20 DoF | `tasks/go2_loco_env.py:614-620,649-660,702-718,843-846` | data fields torch (12-joint robot) | `base_articulation_data.py:336,421,518,731,964,975,1001,1051,1064,1364,1370,1394,1400,1412,1430` all `ProxyArray`; joint tensors are 20-wide on GO2_ARX5 | Arithmetic on ProxyArray triggers warnings, `.clone()`/`.pow()` forward but `.shape` slicing on 20-DoF yields wrong obs/action dims | All data reads via `.torch` (`as_tensor`) and all policy/leg/arm slices computed from named joint id lists; arm-aware layout defines exact 62-D frame | DONE |
| 25 | `set_joint_position_target` all-joints | `tasks/go2_loco_env.py:469-474` targets all robot joints | sets 12 joints | `base_articulation.py:3238-3253` deprecated; 20-DoF robot needs `joint_ids` | Arm joints would receive leg targets (or broadcasting error) | Port writes leg targets with `set_joint_position_target_index(target, joint_ids=leg_ids)`; arm handled by IK action term (arm-aware) or default stowed PD (v1) | DONE |
| 26 | Gains read from `actuators["GO2HV"]` | `tasks/go2_loco_env.py:655-656` | group named GO2HV in JEPLO asset | Our GO2_ARX5 leg group from `UNITREE_GO2_CFG` is `"base_legs"` (`isaaclab_assets/robots/unitree.py:112-123`); we replace it with `"base_legs": UnitreeActuatorCfg_Go2HV(...)` | KeyError "GO2HV" | Port reads the leg group by the constant `LEG_ACTUATOR_GROUP = "base_legs"` or joint-level data; documented in port map | DONE |
| 27 | Debug draw imports (`is_play_env`) | `tasks/go2_loco_env.py:243-254` `import isaacsim; from isaacsim.core.utils.extensions import enable_extension; omni.isaac.debug_draw` | Sim 5.1 paths | Sim 6.2 may still provide `isaacsim.core.utils.extensions`, but `omni.isaac.debug_draw` extension path is legacy; Play cfg default `is_play_env=False` | Only Play variant hits it; could fail in GUI | Ported Play cfg sets `is_play_env=False` by default for headless eval and guards debug draw behind `cfg.is_play_env and flag`, lazy imports; visual markers use 3.0 marker configs (`isaaclab.markers.config` still exports GREEN/RED_ARROW, `markers/config/__init__.py:14,80,103`) | DONE |
| 28 | `_get_observations` uses `.data` on every step and `_depth_buffer` | `tasks/go2_loco_env.py:595-598` (calls generator update; writes depth on `common_step_counter % 5 == 0`) | same | 3.0 lazy sensor updates default `lazy_sensor_update=True` (`interactive_scene_cfg.py:96`), sensor data refreshed only when `.data` read and elapsed time ≥ update_period; `SensorBase.update(dt)` advances timestamps (`sensor_base.py:197-217`); direct env scene.update calls `sensor.update(dt, force_recompute=False)` (`interactive_scene.py:477-515`) | With `update_period = sim.dt*decimation`, reading `.data` inside `_get_observations` works, but calling generator `update()` on every obs request (incl. terminal obs/diagnostics) is sensitive to ordering | Keep same cadence: sensor configs set `update_period = sim.dt * decimation`; `_get_observations` reads `.data` (forces refresh when due) then updates depth generator; terminal/play reads use `pure=True` guard where needed | DONE |
| 29 | `gymnasium` env metadata / autoreset / obs space | `tasks/go2_parkour/__init__.py:6-14` register kwargs; `tasks/go2_loco_env.py:105-107,668-671` | RSL-RL wrapper 2.x | `direct_rl_env.py:63-66` metadata adds `autoreset_mode=SAME_STEP`; `direct_rl_env.py:624-656` gym spaces built from `action_space`/`observation_space` ints (`state_space=0` allowed); step returns 5-tuple as before | Compatible at env level; RSL-RL wrapper side is track jrl | Keep `action_space=12` and `observation_space` from layout; register play/train ids (item 4) | DONE |
| 30 | Terrain expects `env_spacing`/`num_envs` injected by scene | `terrain/parkour_terrain_importer.py:35-67`; `tasks/go2_loco_env.py:340-378` sets terrain cfg num_envs/env_spacing before constructing importer | 2.3.2 InteractiveScene sets them similarly? JEPLO did it manually in `_setup_scene` | 3.0 InteractiveScene `_add_entities_from_cfg` sets `asset_cfg.num_envs = self.cfg.num_envs; asset_cfg.env_spacing = self.cfg.env_spacing` before `instantiate` (`interactive_scene.py:778-782`) | Manual creation skipped scene injection but did its own assignment; declaring terrain in scene cfg makes scene do it | Terrain declared in `Go2LocoSceneCfg`; env reads `self.scene.terrain`; port also keeps ratio column assignment in `_setup_scene` | DONE |
| 31 | `terrain_generator` uses `self.cfg.seed` / default difficulty | `terrain/parkour_terrain_generator.py:96-101` `self.np_rng` | base sets `self.np_rng` from cfg.seed or global state (2.3.2 line ~147 same) | 3.0 base same (`terrain_generator.py:147`), plus `cfg.sub_terrain_border_width` custom field exists on port cfg | Compatible | unchanged | DONE |
| 32 | `omni.log` import | `terrain/parkour_terrain_importer.py:21`, `terrain/parkour_terrain_generator.py:13` (unused) | available | Kit still ships `omni.log` in Sim 6.2 (not verified from tree) | Low risk; unused import | Port drops unused `omni.log` imports | DONE |
| 33 | `mdp.randomize_rigid_body_com` param name | `tasks/go2_loco_env_cfg.py:65-72` `com_range` | `envs/mdp/events.py:400` function signature `com_range` | `envs/mdp/events.py:460-501` class term still accepts `com_range` dict; uses `sample_uniform_from_ranges`; same cfg params | Compatible | unchanged | DONE |
| 34 | `mdp.randomize_rigid_body_mass` params | `tasks/go2_loco_env_cfg.py:45-64` | function | 3.0 class term `envs/mdp/events.py:237-354` accepts same `asset_cfg`, `mass_distribution_params`, `operation`, `recompute_inertia` (new optional `min_mass`, `distribution`) | Compatible | unchanged | DONE |
| 35 | Play UI window (`go2_loco_env_window.py`) | `tasks/go2_loco_env_window.py` imports `isaaclab.envs.ui.BaseEnvWindow` | BaseEnvWindow path exists 2.3.2 | `isaaclab/envs/ui` still exists; window not required for training/headless eval | Task card port list omits window; `ui_window_class_type` is `None` in JEPLO cfg (line 160) so window class unused | Not ported; UI controls listed as optional TODO | TODO (not required) |

Notes:
- Row 1: nothing else in `go2_parkour` uses a Python 3.12-removed module (checked `distutils`, `imp`, `asyncore`,
  `collections.Mapping`: absent). `scan_mode/*.npy` loads via `np.load` unchanged (MEASURED on CPU with $PY).
- Row 3/4: `RayCasterCfg.offset.rot` is passed to `torch.tensor(cfg.offset.rot)` inside the sensor; the value is
  xyzw in 3.0 and must be converted at the literal site, not at the call site (MEASURED by reading
  `ray_caster_cfg.py:34` and `base_ray_caster.py:226-229`).
- Row 7: `mid360.npy` is 6.4 MB; not committed (third_party checkout is read-only/gitignored). If the GPU box has
  no `third_party/jeplo` checkout, copy that directory into the plugin `env/sensor/scan_mode/` or set
  `JEPLO_SCAN_MODE_DIR`.
- Row 10/11: `common/cerberus_compat/physics.pin_physx` is the repo's existing helper for the Lab 3.0 PhysX pin;
  reusing it avoids hand-writing the preset selection.
- Row 19: JEPLO's `GO2_CFG_UNITREE` / `GO2_CFG_ROBOTLAB` are NOT ported; they would hand-build a Go2 URDF robot.
  Only the Go2 actuator model (`unitree_actuator.py`, `random_dc_motor.py`) is ported and applied to the leg
  actuator group of `GO2_ARX5_CFG`.

## 2. The `Factory class Mid360RayCaster must be defined within the 'isaaclab' package` error

Where the check is: `IsaacLab-v3.0.0/source/isaaclab/isaaclab/utils/backend_utils.py:51-58`:

```python
def __init_subclass__(cls, **kwargs):
    ...
    module_parts = cls.__module__.split(".")
    if module_parts[0] != "isaaclab":
        raise ImportError(f"Factory class {cls.__name__} must be defined within the 'isaaclab' package.")
```

Why it fires for JEPLO: in 3.0 `isaaclab.sensors.RayCaster` is now a backend-dispatching `FactoryBase`
(`isaaclab/sensors/ray_caster/ray_caster.py:12`: `class RayCaster(FactoryBase, BaseRayCaster)`). Defining
`class Mid360RayCaster(RayCaster)` in `go2_parkour/sensor/mid360_raycaster.py:30` triggers
`FactoryBase.__init_subclass__` at import time; `cls.__module__` is `go2_parkour.sensor.mid360_raycaster`, whose
first component is not `isaaclab`, so the ImportError is raised **at class definition time**, before any sensor is
constructed.

Hypotheses tested by reading the source (no simulator run):

1. **Subclass registration / monkeypatching `FactoryBase`**: rejected as cheapest. `FactoryBase.register`
   (`backend_utils.py:63-68`) registers backend *implementations* keyed by physics backend name
   (`physx`/`newton`/`ovphysx`), not custom sensor classes; and `RayCaster.resolve_class` imports the class named
   `_backend_class_names[backend]` from `isaaclab_<backend>.sensors.ray_caster` (`backend_utils.py:119-125`), so a
   registry entry alone is not enough without a custom subclass of `FactoryBase` (which the check forbids outside
   `isaaclab`). Rejected.
2. **`class_type` path string**: setting `RayCasterCfg.class_type = "<module>:Mid360RayCaster"` only changes which
   class the cfg instantiates; the class itself would still be defined as a `RayCaster` subclass in our module and
   still fails at import. Works only together with option 3 (class must not inherit `FactoryBase`). Not sufficient
   alone.
3. **Build the sensor without a `FactoryBase` subclass (CHOSEN)**: the concrete PhysX implementation
   `isaaclab_physx/sensors/ray_caster/ray_caster.py:177` is
   `class RayCaster(_PhysXRayCasterMixin, BaseRayCaster)` and has no `FactoryBase` in its MRO. Subclassing it in our
   plugin (and instantiating it directly, or via `class_type` string/class) does not invoke the package check. This
   keeps 3.0's warp ray-casting kernels, pose tracking and CUDA-graph path intact and only overrides
   `_initialize_rays_impl`/`_update_buffers_impl` to swap in the time-varying Livox scan. The port pins PhysX anyway
   (`common.cerberus_compat.physics`), so a PhysX-specific base is acceptable; if Newton were ever used, the port
   would need an equivalent subclass of the Newton base. The alternate "subclass `BaseRayCaster` directly" would
   require re-implementing `_initialize_pose_tracking` from `_PhysXRayCasterMixin` — more code, same result.
   **Chosen: cheapest and reversible.**

CPU test of the decision: a test asserts our port class's MRO contains no `FactoryBase` and that its module is not
under `isaaclab` (torch/isaaclab not needed if the module is loaded with a stub; test uses AST/static check and is
skipped if it would require isaaclab import).

## 3. Quaternion order (wxyz → xyzw): every site in `go2_parkour`

Lab 3.0 convention change: `isaaclab/utils/math.py`:
- `quat_from_euler_xyz` now returns `[qx, qy, qz, qw]` (`:289`); 2.3.2 returned `[qw, qx, qy, qz]` (`:300`).
- `euler_xyz_from_quat` now unpacks `q_x, q_y, q_z, q_w` (`:451`); 2.3.2 unpacked `q_w, q_x, q_y, q_z` (`:456`).
- `quat_conjugate` negates the first three components (`:234` region), `quat_from_matrix`, `axis_angle_from_quat`,
  `standardize_quaternion` all assume xyzw.
- `ray_caster_cfg.py:34` OffsetCfg `rot` default is `(0.0, 0.0, 0.0, 1.0)` = xyzw identity.

Sites in `go2_parkour` (all are orientation calls/literals; all handled in port — no positional reordering needed
inside `math_utils` calls because 3.0 functions accept and return xyzw consistently):

| Site (JEPLO) | What it does | Port action |
|---|---|---|
| `sensor/mid360_raycaster.py:43` `self._offset_quat = torch.tensor(self.cfg.offset.rot)` | sensor-frame ray rotation | reads 3.0 xyzw offset (literal fixed in cfg, below) |
| `sensor/mid360_raycaster.py:69-71` `quat_apply(self._offset_quat..., ray_directions)` | rotate ray dirs by offset | unchanged call, xyzw now correct |
| `sensor/spherical_depth_generator.py:189-192` `quat_apply(root_quat_w, offset_pos)`, `quat_mul(root_quat_w, offset_rot)` | sensor world pose | unchanged calls, xyzw now correct |
| `sensor/spherical_depth_generator.py:205-208` `quat_apply_inverse(quat_w..., points_w-pos_w)` | world→sensor frame hits | unchanged call, xyzw |
| `tasks/go2_loco_env.py:436-437` `quat_apply_inverse(yaw_quat(root_quat_w), goal_w-root_pos_w)` | goal in base frame | unchanged calls, xyzw |
| `tasks/go2_loco_env.py:543-545` `quat_apply_yaw(root_quat_w, tracking offset)` | camera eye | guarded camera code, xyzw |
| `tasks/go2_loco_env.py:843` `euler_xyz_from_quat(root_quat_w)` | roll/pitch cutoff | unchanged call, xyzw |
| `tasks/go2_loco_env.py:1115-1118` `quat_from_euler_xyz(zeros, zeros, heading)`, `quat_mul(root_quat_w, ...)` | velocity-arrow orientation | unchanged calls, xyzw |
| `tasks/go2_loco_events.py:71-76` `quat_from_euler_xyz(roll,pitch,yaw)`, `quat_mul(root_state[:,3:7], delta)` | reset orientation | unchanged calls, xyzw; root_state layout unchanged (pos3+quat4) |
| `tasks/go2_loco_env_cfg.py:234` `OffsetCfg(pos=(...), rot=(0.0, 1.0, 0.0, 0.0))` | 2.3.2 wxyz 180° about x | **changed to `(1.0, 0.0, 0.0, 0.0)`** (xyzw 180° about x). Leaving `(0,1,0,0)` would be 180° about y in xyzw — a silent wrong lidar tilt |

CPU test (no torch): pure numpy helper + test show in xyzw rotation 180° about x maps `(0,0,1)` to `(0,0,-1)` and
`(0,1,0)` to `(0,-1,0)`, whereas the old wxyz literal `(0,1,0,0)` interpreted as xyzw is 180° about y (maps `(0,0,1)`
to `(0,0,-1)` and `(1,0,0)` to `(-1,0,0)`): assert the two differ and our literal passes the expected transform.
Torch-based test of `math_utils` calls is marked `pytest.importorskip("torch")` (runs on the GPU box).

## 4. DirectRLEnv / sim backend change list (all rows handled in port)

1. `isaaclab.envs.direct_rl_env` `_init_sim` now instantiates the scene via `instantiate(self.cfg.scene)`
   (`direct_rl_env.py:149`) and calls `self._setup_scene()` afterward; scenes must declare entities in the scene cfg
   (row 8).
2. `cfg.validate()` is still a method on configclass (`utils/configclass.py:120`) but 3.0 internals call the free
   `validate(cfg)` (`utils/configclass.py:170`); custom `validate` overrides remain supported.
3. `_get_observations(self)` is now called from `_compute_observations` (`direct_rl_env.py:738-745`), and the
   returned dict is stored in `self.obs_buf`; observation noise model would only be applied to `obs["policy"]`.
   JEPLO's extra `"depth"` key passes through untouched.
4. `reset()` calls `_compute_observations` instead of `_get_observations` (`direct_rl_env.py:355`); our `_terminal_obs`
   capture in `_get_dones` calls `self._get_observations(pure=True)` directly and is unaffected.
5. `viewport_camera_controller` is no longer created by `DirectRLEnv`; old class is a deprecated shim
   (`envs/ui/viewport_camera_controller.py:36-49`).
6. `SimulationContext.has_gui` is a property (`simulation_context.py:303`); JEPLO doesn't call it outside `has_gui`
   checks in Play debug? (grep shows only `self.cfg.is_play_env` — no direct `has_gui` call in go2_parkour).
7. `SimulationCfg` backend field `physx` → `physics` (`sim/simulation_cfg.py:114`), `use_newton_actuators`
   (`:100`) defaults True in 3.0; `PhysxCfg` moved to `isaaclab_physx` (`physx_manager_cfg.py:33`).
8. `Articulation` is a `FactoryBase`; its concrete PhysX class is `isaaclab_physx/assets/articulation/articulation.py`.
   `set_joint_position_target`, `write_root_pose_to_sim`, `write_root_velocity_to_sim` are deprecated aliases
   (`base_articulation.py:2936,2978,3238`); `root_physx_view` is deprecated (`articulation.py:4653`).
9. Data fields are `ProxyArray` (`utils/warp/proxy_array.py:28`), Warp-first, `.torch` needed for torch ops.
10. Actuators are an `ActuatorCollection` mapping with string `class_type` configs and `instantiate(cfg, **kwargs)`
    (`actuator_collection.py:34,297-355`); implicit actuator gains are articulation-owned
    (`actuator_pd.py:131-180`).
11. `ContactSensor` is also a `FactoryBase` (`sensors/contact_sensor/contact_sensor.py:12-29`); data accessors are
    ProxyArray (`isaaclab_physx/.../contact_sensor_data.py:74-105`); `history_length`/`track_air_time`/`track_pose`
    remain cfg fields (`contact_sensor_cfg.py`).
12. Event term module path changed (row 21); event functions/classes accept the same parameters (`envs/mdp/events.py`).
13. `mdp.reset_joints_by_scale` signature `(env, env_ids, position_range, velocity_range, asset_cfg=...)` unchanged
    (`events.py:1407`), `push_by_setting_velocity` unchanged (`:1217`), `randomize_rigid_body_material` class term
    (`:152`), `randomize_rigid_body_mass` (`:237`), `randomize_rigid_body_com` (`:460`).
14. `DirectRLEnvCfg` still has `decimation`, `episode_length_s`, `observation_space`, `state_space`, `action_space`;
    `num_observations` etc deprecated (`direct_rl_env_cfg.py:125-225`).

## 5. Terrain generator API (rows 12-14, 30-32)

- `TerrainImporterCfg.class_type` is now `type[TerrainImporter] | str = "{DIR}.terrain_importer:TerrainImporter"`
  (`terrain_importer_cfg.py:24`); `TerrainGeneratorCfg.class_type` similarly (`terrain_generator_cfg.py:31`).
  `TerrainImporter` invokes `instantiate(self.cfg.terrain_generator, device=self.device)`
  (`terrain_importer.py:89` in 3.0 vs `class_type(...)` in 2.3.2 `:89`).
- `TerrainImporter.__init__` calls `validate(cfg)` (`terrain_importer.py:71`); `visual_material` default is MISSING
  and resolved per terrain type in `__post_init__` (`terrain_importer_cfg.py:80,124`) — JEPLO passes
  `visual_material=None` explicitly (fine); `physics_material` type widened to base material cfg / fragments
  (`:94`).
- `TerrainGenerator` base `__init__` (`terrain_generator.py:105-185`) is unchanged in control flow; method
  signatures `_add_sub_terrain(..., cfg)` (`:294`) and `_get_terrain_mesh -> (mesh, origin)` (`:342`) differ from
  JEPLO's overrides (`parkour_terrain_generator.py:117-182` returns 7 values and `_add_sub_terrain` takes
  `sub_terrain_goal`). Because both are overridden and only called by JEPLO's own methods, the port works as-is;
  the base's other methods (`_add_terrain_border`, cache) are not used by the override path. Proportions arrays are
  cast `dtype=float` in 3.0 (`:216,237`) — no behavioral difference.
- `RayCaster` pattern func signature unchanged (`patterns_cfg.py:22-25`).
- Terrain is a scene entity in 3.0: `InteractiveScene` special-cases `TerrainImporterCfg` in
  `_add_entities_from_cfg` (`interactive_scene.py:778-782`) and sets `num_envs`/`env_spacing` on it from the scene
  cfg (JEPLO did this manually at `go2_loco_env.py:346-349`).

## 6. Actuator / motor API (rows 15-18, 25-26)

- Config field renames (`actuator_base_cfg.py:39-97`): use `actuator_effort_limit` (actuator-model clip) and
  `actuator_velocity_limit` (model speed) or `joint_effort_limit`/`joint_velocity_limit` (solver limits); old
  `effort_limit*`/`velocity_limit*` are deprecated aliases accepted for now.
- `class_type` fields are lazy `str | type` (`actuator_pd_cfg.py:28-81`); `ActuatorCollection` builds each group via
  `instantiate(actuator_cfg, **kwargs)` (`actuator_collection.py:338-355`). Custom classes in our plugin work as
  class objects (or `"module:Class"` strings).
- `ActuatorBase.__init__` signature changed (`actuator_base.py:137-233`): receives `joint_names`, `joint_ids`,
  `num_envs`, `device`, `actuator_effort_limit`, `actuator_velocity_limit`; `_parse_joint_parameter` (2.3.2
  `:312`) is gone, replaced by module-level `resolve_joint_parameter` (`:23`).
- `DCMotor._clip_effort(self, effort, joint_vel)` now takes `joint_vel` (`actuator_pd.py:421`); 2.3.2 was 1-arg
  (`actuator_pd.py:295`). `IdealPDActuator.compute` passes `joint_vel` (`:319-336`).
  `RandomDCMotor.compute` (`motor/random_dc_motor.py:29-46`) and `UnitreeActuator._clip_effort`
  (`assets/unitree_actuator.py:78-91`) must accept/pass it.
- Implicit actuator `stiffness`/`damping` properties forward to articulation-owned buffers and ignore assignment
  (`actuator_pd.py:131-180`); the supported writer is `write_joint_stiffness_to_sim_index` /
  `write_joint_damping_to_sim_index` (`base_articulation.py:1109,1157`). For explicit models (`UnitreeActuator`)
  the stiffness/damping tensors are owned by the actuator (`_construction_stiffness/damping`, set in
  `IdealPDActuator.__init__`, `:284-314`; `_bind_actuator_parameters` only binds implicit groups,
  `actuator_collection.py:375`); the port mutates `actuator.stiffness/damping[env_ids, :]` in place and never
  calls the sim writers (round-3 B2).
- `ArticulationActions` fields unchanged (`utils/types.py:17-40`).
- Port decision: `GO2_ARX5_CFG` robot asset is unchanged; the leg group `"base_legs"` is replaced by JEPLO's
  `UnitreeActuatorCfg_Go2HV` (12 leg joints by regex `.*_hip_joint`, `.*_thigh_joint`, `.*_calf_joint`, stiffness
  25, damping 0.5, friction 0.01, min_delay 0, max_delay 4) because the JEPLO env/reward/gain curriculum were
  tuned against that actuator; arm joint1..6 and gripper groups keep the embodiment's implicit PD actuators.

## 7. Everything else the diff showed

- `isaaclab_tasks` package layout moved (`manager_based/` removed; `core/velocity`, `contrib/...`), row 21.
- `isaaclab_sim` exports (`isaaclab/sim/__init__.pyi`): `UrdfFileCfg`, `DomeLightCfg`, `RigidBodyMaterialCfg`,
  `ArticulationRootPropertiesCfg`, `PreviewSurfaceCfg` still exported; `PhysxCfg` is not in the pyi (lives in
  `isaaclab_physx.physics`). JEPLO's `assets/unitree.py` `UnitreeUrdfFileCfg` fields
  `replace_cylinders_with_capsules` / `asset_path` not audited because that robot config is not ported.
- `isaaclab.markers.config` still exists as package `markers/config/__init__.py`
  (`RAY_CASTER_MARKER_CFG:14`, `RED_ARROW_X_MARKER_CFG:80`, `GREEN_ARROW_X_MARKER_CFG:103`); JEPLO imports
  `from isaaclab.markers.config import ...` still valid.
- `VisualizationMarkers` cfg `.replace(...)` method still present via configclass (`utils/configclass.py:118`).
- `ArticulationCfg` `spawn` includes new `fix_root_link` field handled by `common/cerberus_description`; the env
  port uses `GO2_ARX5_CFG` unchanged.
- `SimulationCfg.use_fabric` etc unchanged; `render_mode`/`--headless` launcher handled by
  `common/cerberus_compat/launcher.py` (outside env).
- `gymnasium` `AutoresetMode.SAME_STEP` metadata new (`direct_rl_env.py:63-66`); no env code depends on the old
  two-step autoreset.

## 8. Status counts

- DONE rows: 1-6, 8-32 (32 rows); row 7 loader done (data not committed is documented inside row 7); row 35
  optional Play UI window is not ported (cfg `ui_window_class_type=None`).
- **MEASURED on CPU torch (venv_cpu, torch 2.11 CPU, round 2):**
  - `policy/locomotion/plugins/jeplo_lab3/env/tests` (command `python -m pytest
    policy/locomotion/plugins/jeplo_lab3/env/tests -q`, tests uniquely named `test_jenv_*.py`):
    default laptop env (no torch) -> **48 passed, 8 skipped** (torch/real-math skips); CPU-torch venv ->
    **59 passed, 1 skipped** (only missing real `mid360.npy`). Layout+rl tests: default env 28 passed,
    2 skipped; venv_cpu 35 passed (after S2 1051 update).
  - Real Lab 3.0 `isaaclab.utils.math` loaded by path (package __init__ needs missing `lazy_loader`; file imports
    only torch/numpy/stdlib) and compared to env code: xyzw Mid360 offset literal `(1,0,0,0)` = 180° about x,
    `torch_ops.quat_to_matrix` == `matrix_from_quat`, `quat_rotate_inverse` == `quat_apply_inverse`,
    `euler_xyz_from_quat_xyzw` == `euler_xyz_from_quat`, yaw (`yaw_quat` / `quat_apply_yaw`) agreement.
  - Actual `SphericalDepthGenerator` pipeline (fake `isaaclab.assets`, real math module) on a known root
    Euler rotation + Mid360 mount: sensor pose, per-bin projection and scan normalisation recover the exact
    synthetic ranges and match numpy `spherical_depth_math`.
  - Height-scan post-processing (`tasks/height_scan_math.py`, new shared helper) matches numpy/torch and
    real `quat_apply_yaw` rotated ray grids; event functions exercised with stub env torch tensors
    (`reset_root_state_uniform`, `randomize_motor_zero_offset`), which found/fixed the double-`.torch`
    `as_tensor(...).torch` unwrap in `go2_loco_events.py`.
  - Command curriculum + all 15 reward formulas verified numpy vs torch; arm occlusion wrapper numpy/torch
    tested (torch_mask line-151 batched broadcast bug found by venv_cpu parity test, fixed in place + regression
  test; env wrapper calls torch_mask directly, local fallback removed).
- **Round-3 review fixes (B1-B3, S2,S3,S5,S6,S9, nits 1/3/6) — MEASURED on CPU tests / source evidence:**
  B1 applied_torque sliced to 12 leg joints; B2 gains only on `base_legs` actuator tensors (sim
  `joint_stiffness` stays 0); B3 nominal base mass from startup mass-event `default_mass` + nonzero
  assertion non-Play; S2 JEPLO-order 19 contact slots with Head_upper/Head_lower zero-padded and 2-D
  arm contact forces in privileged arm block (`arm-aware 69 / total 1051`; layout_spec + env/layout in
  sync); S3 `env.arm_payload.enabled: false` default for fused env; S5 all non-leg joints (arm+gripper)
  reset to default pos/zero vel in `_reset_idx`; S6 feet pinned by name preserve_order; S9 single
  layout source; nit1 no `root_state_w`/`default_root_state`/`_ALL_INDICES`; nit3 random_dc_motor dead
  `_joint_vel` removed; nit6 npz pre-flight in `ArmAwareEnvCfg`.
- **UNTESTED IN SIMULATOR:** every class instantiated against real `isaaclab`/Sim 6.2 (Mid360 ray caster,
  terrain importer/generator, env/action terms, events Manager, contact/height sensors, PhysX backend,
  Go2HV actuator dynamics, Play render loop). No simulator run, no training/eval run.
- **Round-4 final CPU counts (MEASURED, both interpreters; default `.pixi` no torch, `$VP` CPU torch venv):**
  - `plugins/jeplo_lab3/env/tests`: default **55 passed, 10 skipped**; `$VP` **68 passed, 1 skipped** (real
    `mid360.npy` absent).
  - `jeplo_layout/tests`: default **11 passed**; `$VP` **11 passed**.
  - `analysis/arm_lidar_blocking/tests`: default **13 passed, 2 skipped**; `$VP` **15 passed**.
  - `tasks/arm_aware_v2/tests`: default **53 passed, 6 skipped**; `$VP` **58 passed, 1 skipped**.
  - `plugins/jeplo_lab3/rl/tests`: default **22 passed, 3 skipped**; `$VP` **30 passed**.
  - `plugins/jeplo_lab3/rl/eval/tests`: default **19 passed, 1 skipped**; `$VP` **21 passed**.
  - Whole-repo `pytest --collect-only -q -p no:cacheprovider`: default **3466 collected, 2 unrelated errors**
    (docs/arena_spike q4 tests missing worktree `data/` URDF); `$VP` **2964 collected, 19 unrelated errors**
    (ROS/cv2/missing external deps); **0 errors from env/layout/analysis/arm_aware_v2/rl**.


## 9. Round-4 review fixes (review_env_round2 blockers + SHOULD-FIX decisions)

Labels: MEASURED = CPU test/source reading on this laptop; simulator paths stay UNTESTED IN SIMULATOR.

- **BLOCKER 1 (fixed, MEASURED)**: Lab 3.0 `EventManager._resolve_common_term_cfg(min_argc=2)` requires the
  first two term parameters (`env`, `env_ids`) to have no defaults. Removed the `env_ids=None` defaults from
  `env/tasks/go2_loco_events.py:randomize_motor_zero_offset` and
  `policy/locomotion/tasks/arm_aware_v2/env_terms.py:resample_arm_goal`.
- **BLOCKER 1 sweep test (new)**: `env/tests/test_jenv_term_signatures.py` extracts Lab 3.0's literal
  `_populate_term_defaults` + `_resolve_common_term_cfg` from the reference tree by AST, AST-sweeps every
  `EventTerm`/`ObsTerm`/`RewTerm` registration in `go2_loco_env_cfg.py`, `go2_loco_arm_aware.py` and
  `arm_aware_v2/env_cfg.py` (custom funcs resolved to their source signatures/params), applies the manager
  `min_argc` (events 2, obs/reward 1), and has a positive control that rejects the pre-fix signature.
- **BLOCKER 2 (fixed, MEASURED CPU torch)**: `go2_loco_arm_aware.py` called `as_tensor(x).torch` at 8 sites
  (double unwrap: `as_tensor` already returns the tensor -> `AttributeError`). Now uses the single-unwrap
  helper `_to_torch` from `go2_loco_env.py` at all 8 sites. `env/tests/test_jenv_arm_unwrap_cpu.py` has a
  static AST guard (no `.torch` on `as_tensor`/`_to_torch` results) and a CPU-torch test that runs the real
  arm-aware methods on Lab-3 ProxyArray look-alikes (policy `(3,1051)`, depth `(3,2,25,60)`, both arm
  interfaces). Old source scan: 8 offending sites; now 0.
- **SHOULD-FIX 6 / (a) self-collision filter (CPU MEASURED)**: self-collision is disabled on the fused
  GO2_ARX5 USD so the GPU contact hook cannot reject arm/trunk overlaps. `reachable_pose_set.py` now has a
  CPU kinematic filter (`capsule_trunk_overlap_mask`) using the arm capsules from
  `policy/locomotion/analysis/arm_lidar_blocking/config.yaml` (`base_link` mount excluded) against the trunk
  collision box `0.3762 x 0.0935 x 0.114 m` from the embodiment URDF (yaml
  `reachable_pose_set.self_collision_filter`, threshold `clearance_m`); overlapping poses are rejected after
  perturbation before density, manifest records `self_collision_filter` and `counts.after_selfcollision`.
  No pose set regenerated on this laptop. CPU config run: 102 rejected of 1399 perturbed; pre-filter final
  1024 had 73 overlapping poses (review reported 77/1024 with their capsule set); filtered final set 0
  overlaps.
- **SHOULD-FIX 3 / (b) manipulability weight (INFERRED TUNING)**: HIT kappa/lambda unchanged (0.3/0.15,
  raw max 0.045); YAML `rewards.manipulability_penalty_weight` set to `3.3333333333333335` with
  `manipulability_penalty_target_fraction: 0.05`: max per-step penalty = 5% of max per-step JEPLO tracking
  reward `0.05 * (2.0 + 1.0) / (0.3 * 0.15) = 3.3333` (step_dt cancels). Formula in YAML comment and tested
  in `test_arm_aware_v2_config.py`.
- **SHOULD-FIX 2 / (c) arm-contact scale**: privileged `arm_contact_forces` (2 dims) now multiplied by 0.01
  in `go2_loco_arm_aware._privileged_extra`, matching the 19-slot JEPLO contact block; widths/layout
  unchanged (warm-start new columns were zero-initialised). CPU torch test asserts the 0.01 scale.
- **SHOULD-FIX 7 / (d) contact slot order**: the "JEPLO order" of the 19 contact slots is now labelled
  ASSUMED/INFERRED everywhere (verified only against the JEPLO go2 URDF body list; JEPLO records only
  `(num_envs, 19)`). Box A step 3c prints `contact_sensor.body_names`; `env/smoke_arm_aware.py` also records
  it in JSON (`sanity.contact_sensor_body_names`); if it differs, reorder before warm start or zero the 19
  columns on warm start.
- **SHOULD-FIX 5 / (e) occlusion parity rule**: training (arm-aware, `arm_occlusion_mask: true`) blanks
  arm-occluded depth pixels to JEPLO no-hit `1.0`; deployment must add the matching optional arm mask
  (same by-name arm joints / 25x60 grid / Mid360 offset / capsule config / `1.0` overwrite) before feeding
  the policy. Deploy side is a REQUEST (deploy track; not edited here). Flat v1 has the flag false.
- **New smoke runner**: `env/smoke_arm_aware.py` (thin, lazy imports, UNTESTED IN SIMULATOR) CLI
  `--task/--num-envs/--steps/--out`: AppLauncher headless, creates task, reset + random steps, shape/finite
  checks, warm-up-excluded per-step wall time, sanity prints (stiffness max 0, delta_mass nonzero non-Play,
  19 + 2 contact slots, priv width 69/50, sensor body names), JSON report. CPU tests
  `env/tests/test_jenv_smoke_arm_aware_cpu.py`.
