# GPU box checklist — JEPLO Lab 3.0 env (`plugins/jeplo_lab3/env`)

Everything in this package is **UNTESTED IN SIMULATOR**. **MEASURED on CPU (round 4):** tests are uniquely
named `test_jenv_*.py` so this command really collects under the default interpreter:
`$PY -m pytest policy/locomotion/plugins/jeplo_lab3/env/tests -q` -> **55 passed, 10 skipped** (no torch);
CPU-torch venv `$VP -m pytest policy/locomotion/plugins/jeplo_lab3/env/tests -q` -> **68 passed, 1 skipped**
(only missing real `mid360.npy`). CPU torch tests include the REAL Lab 3.0 `isaaclab.utils.math` loaded by
file path against env quaternion / spherical-depth / height-scan / yaw code, numpy-vs-torch rewards + command
curriculum, stub-env event tests, the Lab 3.0 manager-term signature sweep, and the real arm-aware methods
on Lab-shaped ProxyArray fake data. Round-4 fixed review blockers 1-2 (event-term `env_ids` defaults +
sweep test; arm-aware single unwrap via `_to_torch`) and SHOULD-FIX decisions (a self-collision pose-set
filter, b manipulability weight 3.3333 INFERRED TUNING = 5% of JEPLO tracking, c arm-contact scale 0.01,
d contact-slot order labelled ASSUMED, e train/deploy occlusion parity rule), plus new `smoke_arm_aware.py`.
This file is the ordered first-launch diagnostic list: do not skip ahead, and stop at the first failure.

Task ids (registered by `env/register.py`, 6 unique ids):
- flat arm-stowed reproduction: `Isaac-Go2-Arx5-JeploLab3-v1` (Play: `...-Play-v1`)
- arm-aware extension: `Isaac-Go2-Arx5-JeploLab3-ArmAware-v2` (Play: `...-ArmAware-Play-v2`)
- arm-aware joint-target interface: `Isaac-Go2-Arx5-JeploLab3-ArmAware-v2-JointTargets`
  (Play: `...-ArmAware-Play-v2-JointTargets`)

Env cfg flags (MEASURED source/AST + CPU tests): `arm_occlusion_mask` False for v1 / True for arm-aware
(logged in `params/env.yaml`; env prints `[jenv] arm_occlusion_mask=<bool>`), `arm_interface` `"ik"`
(default) or `"joint_targets"` (layout identical 845/1051 in both modes).

## 0. Before launching the app (host-side)

1. Python/Lab: `python --version` is 3.12 and `isaaclab`/`isaaclab_physx`/`isaaclab_tasks` are the pinned 3.0.0
   tree (Sim 6.2). Do **not** `pip install third_party/jeplo/training/go2_parkour` (its `pyproject.toml:8` says
   `requires-python <3.12`); the plugin is imported from the repo source only.
2. Seed data:
   - JEPLO scan table: `env/sensor/livox_scan_math.resolve_scan_mode_file("mid360")` must find `mid360.npy`.
     Resolution order: `JEPLO_SCAN_MODE_DIR` → plugin `env/sensor/scan_mode/` → repo
     `third_party/jeplo/training/go2_parkour/go2_parkour/sensor/scan_mode/`. The 6.4 MB table is not committed
     to git (GPL checkout data); point `JEPLO_SCAN_MODE_DIR` at it if `third_party/jeplo` is not on the box.
     Expected: FOV-filtered `mid360` rays > 0 and `n_samples = round(3000 * fov_fraction)` (the print in
     `Mid360RayCaster._initialize_rays_impl`, "Mid360 rays per frame: N").
   - Arm-aware only: reachable pose-set `npz` at `outputs/arm_aware_v2/reachable_pose_set/reachable_pose_set.npz`
     (path from `policy/locomotion/tasks/arm_aware_v2/configs/arm_aware_v2.yaml`; generate on the box with
     `reachable_pose_set.py` if absent). `resample_arm_goal` raises FileNotFoundError before step 0 otherwise.
     Must contain `poses` `(N, 6)` and `ee_positions` `(N, 3)`; N > 0.
3. Static import check (no Sim needed; only compiles):
   `python -m compileall -q policy/locomotion/plugins/jeplo_lab3/env` — must exit 0.

## 1. App + task registration (Kit started / after `isaacsim.SimulationApp`)

1. Import the task registry / env modules; check the six `gym.spec(id)` entries exist and resolve their
   `env_cfg_entry_point` strings (Play ids append `_PLAY` to the cfg class, e.g. `Go2LocoEnvCfg_PLAY`,
   `ArmAwareJointTargetsEnvCfg_PLAY`). Failure here is usually import-time:
   - `Factory class Mid360RayCaster must be defined within the 'isaaclab' package` must NOT appear; our
     `Mid360RayCaster` subclasses `isaaclab_physx.sensors.ray_caster.RayCaster`, not `isaaclab.sensors.RayCaster`
     (breakage §2).
   - `module 'isaaclab.envs' has no attribute ...` / event import errors: events use `isaaclab.envs.mdp`.
2. Instantiate `Go2LocoEnvCfg` / `ArmAwareEnvCfg` (or the Play variants) **without** `AppLauncher` first only
   if the config module is imported after the app; constructing configs needs `isaaclab` but not the stage.
   Check in Python:
   - `cfg.observation_space == 845` (v1) or `1051` (arm-aware);
   - `cfg.obs_proprio_dim == 45` or `62`; `cfg.obs_priv_dim == 50` or `69` (69 = 50 + 17 arm + 2 arm contact);
   - arm-aware: `cfg.arm_config` is the loaded YAML dict and the two `arm_pose_goal_*` events exist;
   - `cfg.arm_occlusion_mask is True` for arm-aware, `False` for v1; `cfg.arm_interface == "ik"` by default
     (or `"joint_targets"` only on the `...-JointTargets` cfg class).

## 2. First env creation (use 1–4 envs and the Play cfg: `Go2LocoEnvCfg_PLAY` / `ArmAwareEnvCfg_PLAY`)

Round-4 smoke runner (after AppLauncher / inside the container):

```bash
python policy/locomotion/plugins/jeplo_lab3/env/smoke_arm_aware.py \
  --task Isaac-Go2-Arx5-JeploLab3-ArmAware-v2 --num-envs 4 --steps 50 \
  --out outputs/s18_status/box_a/step3b_smoke_arm_aware.json --headless
```

`env/smoke_arm_aware.py` (UNTESTED IN SIMULATOR; CPU-tested helpers/CLI) launches AppLauncher headless,
creates the registered task with `--num-envs`, resets, checks obs shapes/finite values, runs 1 excluded
warm-up step + `--steps` timed random-action steps (CUDA-synchronized, per-step wall time and
env-steps/s), prints the sanity values below (joint-stiffness max 0, delta_mass abs-max nonzero for
non-Play, 19 contact slots + 2 arm contact slots, priv width 69 for arm-aware / 50 for flat v1,
`contact_sensor.body_names`), writes JSON (`cerberus.jeplo_lab3_env_smoke/1`) and exits nonzero on any
failed check.  Use it for flat v1 / ArmAware-v2 / ArmAware-v2-JointTargets.

Order of likely failures here:
1. **Scene/clone lifecycle**: `self.scene` must contain `articulations["robot"]`, `terrain`,
   `sensors["contact_sensor"|"height_scanner"|"height_scanner_small"|"mid360"]`. If a KeyError appears, the
   scene cfg entity declaration or `InteractiveSceneCfg` clone plan rejected an entry (check sky light/terrain
   prim paths, `{ENV_REGEX_NS}/Robot` assets).
2. **Robot asset**: 27 rigid bodies, 20 joints, root body `base`, base prim anchored at
   `{ENV_REGEX_NS}/Robot/Geometry/base` for the four raycasters/height scanners. If `find_joints` by name fails
   or the leg order assertion fires, the fused USD changed — do not silently index positionally.
   - v1 flat robot must be `GO2_ARX5_CFG` with `base_legs` = JEPLO `UnitreeActuatorCfg_Go2HV`.
   - Arm pose at spawn: stowed (joint1..6 = 0); gripper open (joint7/8 = 0.044).
3. **PhysX pin**: `SimulationCfg.physics` must be concrete `PhysxCfg` and `use_newton_actuators=False`
   (`common.cerberus_compat.physics.pin_physx`); every Cerberus measurement is PhysX. If the robot sinks/
   explodes at spawn, check backend first (`[physics]`/type(cfg.sim.physics)).
4. **Mid360 initialization**: prints `Mid360 rays per frame: N`; if it errors during `sim.reset()`, check
   `ray_starts`/`ray_directions` are `ProxyArray` around `wp.from_torch(...)` and that
   `_update_buffers_impl` writes `.torch` views for the mask; check `cfg.scene.mid360.offset.rot` is xyzw
   `(1.0, 0.0, 0.0, 0.0)` (180° about x), **not** `(0,1,0,0)` (that is 180° about y in 3.0).
5. **Terrain**: `ParkourTerrainImporter` constructed from `PARKOUR_TERRAINS_CFG` with 10 rows × 30 cols and the
   four+ sub-terrain proportions made uniform in `Go2LocoEnvCfg.__post_init__`; env goal arrays must have shape
   `(num_envs, num_goals, 3)` and `terrain.env_origins` updated by column assignment in `_setup_scene`.
   `terrain_generator` caches disabled; generation uses `scipy`/`trimesh` from the box env.

## 3. Reset + one observation (call `env.reset()` then `env._get_observations()`)

1. After reset, check tensors are finite and shapes:
   - `obs["policy"].shape == (N, 845)` (v1) or `(N, 1051)` (arm-aware);
   - `obs["depth"].shape == (N, 2, 25, 60)`.
   If the shape assertion in `Go2LocoEnv._get_observations` fails, check `layout.py` vs cfg vs the hard-coded
   JEPLO base block dimensions — they must match `ARM_AWARE_V2_LAYOUT` / `FLAT_V1_LAYOUT`.
2. Non-policy joints (`self._non_leg_joint_ids_t`) must have written default targets at init/reset: arm held
   stowed, gripper open. If gripper closes or arm droops on reset, inspect `_write_hold_targets` (Lab 3.0
   `set_joint_position_target_index` with `joint_ids`) and that `_reset_idx` called it after `super()._reset_idx`.
3. 19-D contact-force privileged block: the **ASSUMED/INFERRED** JEPLO order is base, Head_upper,
   Head_lower, 4 hips, 4 thighs, 4 calves, 4 feet. That order is verified **only** against the JEPLO Go2
   URDF body list (BFS/type-major prior) — JEPLO's code records only `# (num_envs, 19)` and resolves
   feet by name. Box A step 3c prints `contact_sensor.body_names` and `env/smoke_arm_aware.py` records
   the same list in its JSON `sanity.contact_sensor_body_names`; compare it against
   `joint_names.JEPLO_CONTACT_BODY_NAMES`. If it differs, reorder before the warm start
   (`weight_expansion` tags) or zero the 19 columns on warm start. Fused GO2_ARX5 has no head links, so
   slots 1-2 (Head_upper/Head_lower) must be 0; confirm the other 17 bodies resolve by name
   (`select_indices_or_zero_pad`; log valid count). Arm-body contact forces (`base_link`, `eef_link`) are
   appended to the arm-aware privileged arm block as `arm_contact_forces` (2 dims, **scaled by 0.01
   like the 19-slot block**), giving privileged 69 and policy obs 1051. v1 stays 50 / 845.
4. Gain curriculum (B2): for Play `gain_curriculum_progress=1.0` sets leg targets around 30/1; verify
   `robot.actuators["base_legs"].stiffness/damping` changed and **arm/gripper gains untouched**. Box check:
   after first reset log `robot.data.joint_stiffness[:, leg_ids].max()` — it MUST be 0 (gains never written
   through sim writers; explicit actuator tensors only).

## 4. Step the env (zero actions, then small action noise; ~10–50 steps)

1. `env.step(torch.zeros(N, 12))` (or random bounded) must return 5-tuple; rewards finite; `reset_terminated`/
   `reset_time_outs` bool `(N,)`. Zero/NaN fallback: check the 12 leg targets are written with
   `joint_ids=self._leg_joint_ids_t` and not all 20 joints; check `_actions`-based `joint_pos_target` defaults
   use named leg default positions.
2. Robot stands still in Play on flat ground; base height ≈ 0.4 m at spawn; no foot explosion. If the robot
   immediately falls, check PhysX pin, leg actuator (Go2HV torque-speed curve vs stock), then qpos default.
3. Mid360/depth: in a scene with geometry the depth image must not be all 1.0 — if it is, check `ray_hits_w`
   units/xyzw offset and that `mesh_prim_paths=["/World/ground"]` matches generated terrain mesh; verify
   `SphericalDepthGenerator` reads `scanner.data.ray_hits_w` through `.torch` (ProxyArray) and updates on
   `common_step_counter % 5 == 0`; 10-frame stack filled via 2-frame `depth_buffer`.
   Arm occlusion: when `cfg.arm_occlusion_mask` is true, each fetched depth frame calls
   `ArmOcclusionMasker.apply` (`env/sensor/arm_occlusion.py`) with arm joints mapped BY NAME; occluded pixels
   become `1.0` (JEPLO no-hit). `torch_mask.arm_occlusion_pixel_mask` is called directly (its line-151
   batched broadcast bug is fixed and covered by a num_envs=4 regression test under venv_cpu). If the mask
   is all-False for a big arm pose, check `sensor_pose_in_base` xyzw->wxyz conversion and capsule config.
   **Train/deploy parity rule (round-4 SHOULD-FIX 5):** arm-aware training (`arm_occlusion_mask: true`)
   blanks arm-occluded depth pixels to the no-hit value `1.0` (= 2.0 m max range), because a Lab
   RayCaster only hits terrain and never sees the arm; a deployed physical Mid-360 does see the arm at
   ~0.1–0.5 m. The deploy track must add the matching optional arm mask to its depth conversion/camera
   input (same by-name arm joints, same 25x60 pixel grid, same Mid360 offset, same capsule config, same
   `1.0` overwrite) before feeding the policy, and record whether it was active. Flat v1 has the flag
   false. The env side does NOT change; the deploy-side mask is a REQUEST to the deploy track (logged in
   `jeplo_env.md`). Never run an arm-aware policy on unmasked arm returns.
4. Height scan 300-D (`height_scanner` 20×15 grid at 0.1 m) and reward-only small scanner (`0.4×0.3`) must read
   `.data.ray_hits_w.torch`; `height_scan_features` (`tasks/height_scan_math.py`) applies the JEPLO
   nan_to_num/clip*0.5 formula (numpy/torch unit-tested, CPU torch MEASURED).
5. Render/UI: Play cfg is headless-safe; no `viewport_camera_controller`, no `go2_loco_env_window` imports.
   If someone toggles the old debug-viz path, `omni.isaac.debug_draw` is legacy; leave `is_play_env` debug off.

## 5. Arm-aware-specific checks (only after §4 passes for v1)

1. Action term constructed in `Go2LocoArmAwareEnv.__init__` from `cfg.arm_interface`:
   - `"ik"` (default): `DifferentialInverseKinematicsAction` term logs resolved `joint_ids` = six arm joints
     (`joint1..joint6`) and body `eef_link`; `body_offset=None`.
   - `"joint_targets"`: `JointPositionActionCfg` (absolute, preserve_order, 6 arm joints) with targets =
     sampled reachable-pose `arm_goal_q`; DCPC goal is FK of those commanded joints (INFERRED rule).
   If `joint_ids` length ≠ 6 or the term gets all 20 joints, stop — arm control will drive legs.
2. Reset fills `env.arm_goal_q` `(N,6)`, `arm_goal_pos_b` `(N,3)`, `arm_goal_rot_b` `(N,3,3)` from the npz via
   `arm_aware_v2.env_terms.resample_arm_goal` (FK). Confirm goals vary across envs and `arm_goal_pos_b` is in
   the Go2 `base` frame; interval event resamples each env every 3–6 s (`[:3,6]` sampled per env).
3. Frame layout:
   - arm-most columns `[45:51]` = `q - default` (6, canonical joint1..6), `[51:57]` = `qd` (6), `[57:62]` =
     DCPC `[goal-cur (3), norm, manip]`.
   - Critic proprio (`[989:1051]`) and privileged block (`[920:989]`: base 50 `[920:970]`, 17-D arm
     block `[970:987]`, 2-D arm contact `[987:989]`); policy total 1051.
     Print slices from `env/layout.py` and compare against `obs["policy"]` columns.
4. Arm motion: after ~50 steps the arm moves toward the sampled goal (`relative_pose_action` clipped by
   `arm_max_command_step_m` / `arm_max_command_rot_rad`, scaled by `arm_ik_scale`); DCPC goal delta shrinks;
   no NaN. If arm jitters at limits, check IK scale/dls and `body_offset=None` (per spec).
5. Reward: `_extra_reward_rates` adds `manipulability_penalty` (graded HIT via
   `torch_ops.graded_manipulability_penalty`; HIT kappa 0.3 / lambda 0.15 unchanged; YAML weight is
   **3.3333333333333335, INFERRED TUNING** so the max per-step penalty is 5% of the max per-step JEPLO
   tracking reward: `0.05 * (2.0 + 1.0) / (0.3 * 0.15) = 3.3333`, step_dt cancels) and `base_tilt_penalty`
   (`enabled: false`, weight 0.0 by default). Check episode reward keys include both and tilt term is zero
   when disabled. Commands remain JEPLO v1 base-velocity ranges (no roll/pitch command).
6. Reset behaviour: `_arm_reset` clears action state and writes arm joints back to default stowed; next steps
   resume the configured interface (IK or joint targets). Arm/gripper gains never enter the leg gain curriculum.
7. Pose-set self-collision filter (round-4 SHOULD-FIX 6): self-collision is disabled on the fused GO2_ARX5
   USD, so the GPU contact hook cannot reject arm/trunk overlaps (`gpu_contact_check` reads ~0 N). The CPU
   `reachable_pose_set.capsule_trunk_overlap_mask` filter now rejects poses whose arm capsules (from
   `policy/locomotion/analysis/arm_lidar_blocking/config.yaml`, `base_link` mount excluded) come within
   radius + `clearance_m` of the trunk box `0.3762 x 0.0935 x 0.114 m` (yaml
   `reachable_pose_set.self_collision_filter`); the manifest records `self_collision_filter` and
   `counts.after_selfcollision`.  Regenerate nothing locally: on the box the generated npz must come from
   the updated sampler; verify `manifest.self_collision_filter.status == "RUN"` and `rejected > 0` (CPU
   MEASURED on the repo config: 102 rejected of 1399 perturbed, 73/1024 overlaps in the pre-filter set).

## 6. Training wrapper hand-off

1. The rl track (`plugins/jeplo_lab3/rl`) wraps the env and consumes `{"policy","depth"}`; confirm the wrapper
   takes `"depth"` separately and slices the layout via `env/layout.py` (arm-aware 62-D frame × 10 history,
   privileged extras appended, critic = 62-D proprio).
2. Throughput smoke: 64 envs / 3 updates (per arm_aware_v2 launcher) with `--throughput-json`; check no per-step
   GPU→CPU syncs from `.torch` reads except intended eval/logging; validate `num_envs` matches cfg before
   scaling to 4096.

## Likely failure table (in order of probability)

| Symptom | Likely cause | First file to inspect |
|---|---|---|
| `Factory class Mid360RayCaster must be defined within 'isaaclab' package` | still inheriting `isaaclab.sensors.RayCaster` | `env/sensor/mid360_raycaster.py` (must subclass `isaaclab_physx...RayCaster`) |
| `ModuleNotFoundError: go2_parkour` / `isaaclab_tasks.manager_based...` | old JEPLO import | must be plugin-relative imports + `isaaclab.envs.mdp` |
| cfg error `SimulationCfg(physx=...)` / `unexpected keyword` | Lab 3.0 `physics=PhysxCfg`; `use_newton_actuators=False` | `env/tasks/go2_loco_env_cfg.py` + `pin_physx` |
| scene entity missing / CPU-only clone plan | entity not declared in `Go2LocoSceneCfg` | `env/tasks/go2_loco_env_cfg.py` (`Go2LocoSceneCfg`) |
| `KeyError: 'eef_link'` / `find_joints` mismatch | fused USD not the expected GO2_ARX5_CFG | `env/tasks/go2_loco_env.py` named-id assertions |
| obs shape assertion `Expected obs: 845/1051` | `layout.py`/cfg/handler dims inconsistent | `env/layout.py`, `go2_loco_arm_aware.py` hooks |
| delta_mass zero at startup / event default_mass missing | mass randomization event not applied or renamed | `go2_loco_events.nominal_base_mass_from_event`, `go2_loco_env.py` startup assertion |
| sim `joint_stiffness` nonzero after reset | sim writers called / wrong gain path | `_write_leg_gains` must only touch `robot.actuators["base_legs"].stiffness/damping` |
| `obs` all NaN / robot falls immediately | Newton backend selected, or wrong quat order on Mid360 offset | `common/cerberus_compat/physics.py`, `env/tasks/go2_loco_env_cfg.py` `rot=(1,0,0,0)` |
| depth all 1.0 | ray mesh path / `.torch` data access / scan table missing | `env/sensor/spherical_depth_generator.py`, `mid360_raycaster.py`, `JEPLO_SCAN_MODE_DIR` |
| arm-aware FileNotFoundError npz | reachable pose set not generated on box | `arm_aware_v2/configs/arm_aware_v2.yaml` `reachable_pose_set.npz_path` |
| arm does not move / IK error | action term resolved wrong joints or goal buffers not filled | `env/tasks/go2_loco_arm_aware.py`, `arm_aware_v2/env_terms.resample_arm_goal` |
| `RuntimeError` in torch_mask | batched broadcast regression in `torch_mask.py` | fixed line 151 `d1.unsqueeze(0)`; see `arm_lidar_blocking/tests/test_dynamic_mask.py` batched regression test |
| arm occlusion mask all false | arm joint names not mapped by name or sensor pose quat order | `Go2LocoEnv._apply_arm_occlusion_mask`, `arm_occlusion.py` xyzw->wxyz |
| joint_targets task not found | id not in rl YAML / registry | `env/register.py` `...-ArmAware-v2-JointTargets`; REQUEST rl YAML |
| gripper closes at spawn | non-leg default targets not written | `Go2LocoEnv._write_hold_targets` (`go2_loco_env.py`) |
| `AttributeError: _ui_in_place_rotation` in Play | missing playback state | `Go2LocoEnv.__init__` initializes UI placeholders |
