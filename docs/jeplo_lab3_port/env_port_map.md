# JEPLO Lab 3.0 env port map

Maps every `third_party/jeplo/training/go2_parkour/go2_parkour/...` source file to its port in
`policy/locomotion/plugins/jeplo_lab3/env/...`, the breakage rows applied, and what is tested on CPU.
All simulator-facing code is **UNTESTED IN SIMULATOR**; CPU tests: `+++env/tests/test_plugin_env_cpu.py`.
GPL-3.0 derived: only inside `plugins/jeplo_lab3/env/` (README at plugin root).

## Modules

| JEPLO source | Port path | Port changes (breakage rows) | CPU test |
|---|---|---|---|
| `sensor/lidar_pattern.py` | `env/sensor/lidar_pattern.py` + `env/sensor/lidar_math.py` (pure numpy) | geometry in numpy helper; torch/isaaclab wrapper keeps `RaySphericalSlicePatternCfg` and `func(cfg, device)` signature (row 6) | `test_lidar_pattern_geometry` |
| `sensor/livox_scan_generator.py` | `env/sensor/livox_scan_generator.py` + `env/sensor/livox_scan_math.py` (pure numpy) | scan-mode file dir resolution `JEPLO_SCAN_MODE_DIR` → plugin `scan_mode/` → repo `third_party` checkout (6.4 MB `mid360.npy` not committed); same FOV filter / cursor cycling / direction formula (row 7) | `test_scan_mode_loading_when_checkout_present`, `test_scan_mode_resolution_error_lists_searched_paths` |
| `sensor/mid360_raycaster.py` | `env/sensor/mid360_raycaster.py` | subclasses `isaaclab_physx.sensors.ray_caster.RayCaster` (no `FactoryBase`; row 2); rewrites `ProxyArray` warp `ray_starts`/`ray_directions` via `.torch` for masked envs then delegates to PhysX impl; offset xyzw (rows 3,4) | static AST check `test_mid360_raycaster_avoids_factory_base` |
| `sensor/spherical_depth_generator.py` | `env/sensor/spherical_depth_generator.py` + `env/sensor/spherical_depth_math.py` (pure numpy) | `.torch` via `as_tensor`; xyzw offset; torch pipeline preserved (row 5,4) | `test_depth_binning_and_normalisation` |
| `utils/depth_noise.py` | `env/sensor/depth_noise.py` | copied; no isaaclab dependency (torch only) | compile check |
| `terrain/parkour_terrain_generator_cfg.py` | `env/terrain/parkour_terrain_generator_cfg.py` | relative imports | compile check |
| `terrain/parkour_sub_terrains_cfg.py` | `env/terrain/parkour_sub_terrains_cfg.py` | relative imports | compile check |
| `terrain/parkour_sub_terrians.py` | `env/terrain/parkour_sub_terrians.py` | relative imports; JEPLO spelling kept for diff; scipy interpolate import unchanged | compile check |
| `terrain/parkour_terrains_cfg.py` | `env/terrain/parkour_terrains_cfg.py` | relative imports | compile check |
| `terrain/parkour_terrain_generator.py` | `env/terrain/parkour_terrain_generator.py` | relative imports; unused `omni.log` removed; proportion `dtype=float` (row 13) | compile check |
| `terrain/parkour_terrain_importer.py` | `env/terrain/parkour_terrain_importer.py` | Lab 3.0 `terrain_importer` imports; keeps direct generator construction; explicit class_type selected in scene cfg (row 12) | compile check |
| `terrain/utils.py` | `env/terrain/utils.py` | relative imports (scipy binary_dilation unchanged) | compile check |
| `motor/random_dc_motor.py` | `env/motor/random_dc_motor.py` | `_clip_effort(effort, joint_vel)` 2-arg (row 16); cfg renamed limits (row 15) | compile check |
| `assets/unitree_actuator.py` | `env/assets/unitree_actuator.py` | `resolve_joint_parameter` replaces `_parse_joint_parameter`; `_clip_effort(effort, joint_vel=None)` (rows 16-17) | compile check |
| `assets/unitree.py` (Go2 robot) | **not ported**; `env/assets/go2_arx5.py` instead | never hand-build a robot: uses `GO2_ARX5_CFG` asset/masses/URDF and swaps only the leg actuator group `base_legs` to `UnitreeActuatorCfg_Go2HV` for the 12 leg joint names; arm/gripper keep embodiment implicit PD (row 19) | `test_robot_asset_is_go2_arx5_not_handbuilt` |
| `tasks/command_curriculum.py` | `env/tasks/command_curriculum.py` | same formulas with numpy/torch dispatch (`array_ops`) | `test_command_curriculum_numpy` |
| `tasks/go2_loco_rewards.py` | `env/tasks/go2_loco_rewards.py` | same formulas, numpy/torch dispatch; `action_smoothness_l2` uses `where` instead of bool multiply; all 15 JEPLO terms unchanged | `test_reward_formulas_numpy`, `test_reward_numpy_matches_torch_when_available` |
| `tasks/go2_loco_events.py` | `env/tasks/go2_loco_events.py` | lazy isaaclab/torch imports; `*_index` root writers; `as_tensor` ProxyArray reads; xyzw consistent (row 22) | compile check |
| `tasks/go2_loco_env_cfg.py` | `env/tasks/go2_loco_env_cfg.py` | scene entities declared in `Go2LocoSceneCfg` (row 8); robot `GO2_ARX5_CFG` with JEPLO Go2HV legs + `Geometry/base` prim anchors (row 19); `SimulationCfg(physics=PhysxCfg(...))` + `pin_physx` (row 10); `isaaclab.envs.mdp` (row 21); Mid360 xyzw offset `(1,0,0,0)` (row 4); leg-only reset joint event; robot material `RigidBodyMaterialCfg` | static checks; compile |
| `tasks/go2_loco_env.py` | `env/tasks/go2_loco_env.py` | DirectRLEnv 3.0 port: scene entities from `Go2LocoSceneCfg` (row 8); all state via `as_tensor(...).torch` (rows 5,24); leg/arm joints by NAME (`POLICY_JOINT_NAMES`, `ARM_JOINT_NAMES`) and 12-D leg action applied with `joint_ids` (rows 19,25); explicit 19-D contact-force vector by body name (zero-pad missing, see decision below); `write_joint_stiffness/damping_to_sim_index` gain curriculum restricted to leg joints (row 17); hooks for arm-aware subclass; removed camera-tracking debug draw; no Play UI window | compile + static; all runtime paths UNTESTED IN SIMULATOR |
| `tasks/go2_loco_env_window.py` | not ported (task list omits it; JEPLO cfg `ui_window_class_type=None`) | — | — |
| `tasks/go2_loco_ppo_cfg.py` | owned by jrl (`rl/` task) — not ported here | — | — |

## Decisions (logged)

1. **19-D contact-force block**: JEPLO's privileged 50-D block contains `contact_forces * 0.01` (19 dims)
   from its 2.3.2 Go2 asset (JEPLO comment `go2_loco_env.py:577`). Our fused robot has 27 rigid bodies.
   To keep the exact 845-D (flat) observation width we pick a fixed 19-body list by name
   (`joint_names.JEPLO_CONTACT_BODY_NAMES` = 17 Go2 bodies + arm `base_link` + `eef_link`) and zero-pad
   any missing body (`select_indices_or_zero_pad`). INFERRED choice; outermost 2 dims are arm bodies
   (privileged/critic-only information, not used by the deployed policy).
2. **Leg actuator**: robot asset is `GO2_ARX5_CFG`; only `actuators["base_legs"]` is replaced with
   JEPLO's `UnitreeActuatorCfg_Go2HV` (12 leg joints by exact names, stiffness 25, damping 0.5,
   friction 0.01, delay 0..4). `leg_actuator="embodiment"` keeps stock group.
3. **Scan data**: `sensor/scan_mode/*.npy` not committed (mid360 6.4 MB, GPL checkout data); resolution
   order documented in `livox_scan_math.py`.
4. **Privileged `_physics_parameters`**: material props mean per env via `wp.to_torch(root_view.get_material_properties())`;
   zeros if backend lacks material view. `_delta_masses` uses `data.default_mass` (Lab 3.0 lazy property;
   if it captures the post-startup mass the delta is 0 — privileged-only, logged).
5. **Gain curriculum**: written through Lab 3.0 articulation writers (`write_joint_stiffness_to_sim_index`,
   `write_joint_damping_to_sim_index`) on the 12 leg joints; fallback writes explicit actuator tensors.
   Arm/gripper gains are never randomized by the env (arm-aware uses fixed embodiment PD gains).
6. **Reset joint randomization**: event restricted to the 12 leg joints by name so the arm stays at its
   stowed/goal pose (old JEPLO event scaled all joints).
7. **Observations**: flat layout identical to JEPLO (45-D frame × 10 history, 300 height, 50 priv,
   45 critic = 845); arm-aware layout extends per-frame to 62-D (item 3 `layout.py`).
8. **Torch-free formulas**: numpy path used in CPU tests; torch path used by env (same function bodies).

## Round-2 additions (CPU torch MEASURED; simulator UNTESTED IN SIMULATOR)

- `env/layout.py` is now an adapter over the non-GPL single source `policy/locomotion/jeplo_layout/layout_spec.py`
  (all dims/offsets/term names derive from `BASE_PROPRIO_TERMS` / `PRIV_TERMS` / `ARM_EXTRA_TERMS`; identical
  layout for `arm_interface` `"ik"` and `"joint_targets"`).
- `env/sensor/arm_occlusion.py` (`ArmOcclusionMasker`, flag `cfg.arm_occlusion_mask`: false v1 / true arm-aware)
  masks dynamically arm-occluded depth pixels to JEPLO no-hit `1.0` using
  `policy/locomotion/analysis/arm_lidar_blocking/{dynamic_mask,torch_mask}.py`; arm joints mapped BY NAME.
  Local corrected torch twin fallback exists for upstream `torch_mask.py:151` broadcast bug (REQUEST logged).
- `env/tasks/go2_loco_arm_aware.py`: `arm_interface` `"ik"` (default) or `"joint_targets"` (sampled reachable
  joint goals via `JointPositionActionCfg`; DCPC goal = FK of commanded joints, INFERRED rule); cfg classes
  `ArmAwareJointTargetsEnvCfg(_PLAY)` and register ids `...-ArmAware-v2-JointTargets` / Play.
- `env/tasks/height_scan_math.py` (`height_scan_features`), `array_ops` nan_to_num/clip; `go2_loco_events`
  double-`.torch` bug fixed.
- Tests: `env/tests/test_jenv_*.py` only (unique basenames); CPU torch venv (torch 2.11 CPU) runs real Lab 3.0
  `isaaclab.utils.math` by path, `SphericalDepthGenerator` pipeline on CPU torch, yaw/height scan, rewards,
  command curriculum and event functions. Counts in status file (`jeplo_env.md`).

- S3 (round 3): `policy/locomotion/plugins/jeplo_lab3/configs/jeplo_lab3_cts.yaml` default `env.arm_payload.enabled: false` for the fused `GO2_ARX5_CFG` env (the arm is physically modelled; the legs-only JEPLO payload event would double-count ~1.6 kg on `base`). Authors' base-mass randomisation (-2..+5 kg) remains active. rl-owned file edited minimally per coordinator decision; note in REQUESTS.
