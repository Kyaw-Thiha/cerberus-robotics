# JEPLO Lab 3.0 env port map

Maps every `third_party/jeplo/training/go2_parkour/go2_parkour/...` source file to its port in
`policy/locomotion/plugins/jeplo_lab3/env/...`, the breakage rows applied, and what is tested on CPU.
All simulator-facing code is **UNTESTED IN SIMULATOR**; CPU tests: `env/tests/test_jenv_*.py` (see status counts in `jeplo_env.md`).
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
| `tasks/go2_loco_env.py` | `env/tasks/go2_loco_env.py` | DirectRLEnv 3.0 port: scene entities from `Go2LocoSceneCfg` (row 8); all state via `as_tensor(...).torch` (rows 5,24); leg/arm joints by NAME (`POLICY_JOINT_NAMES`, `ARM_JOINT_NAMES`) and 12-D leg action applied with `joint_ids` (rows 19,25); explicit 19-D JEPLO-order contact-force vector by body name (Head_* zero-padded; see decision below) plus 2-D arm contact forces in privileged arm block; gain curriculum written only to `robot.actuators["base_legs"].stiffness/damping` explicit tensors (row 17); hooks for arm-aware subclass; removed camera-tracking debug draw; no Play UI window | compile + static; all runtime paths UNTESTED IN SIMULATOR |
| `tasks/go2_loco_env_window.py` | not ported (task list omits it; JEPLO cfg `ui_window_class_type=None`) | — | — |
| `tasks/go2_loco_ppo_cfg.py` | owned by jrl (`rl/` task) — not ported here | — | — |

## Decisions (logged)

1. **19-D contact-force block (S2, round 3; order ASSUMED — round-4 SHOULD-FIX 7)**: JEPLO's privileged
   50-D block contains `contact_forces * 0.01` (19 dims). The 19-slot order (base, Head_upper, Head_lower,
   4 hips, 4 thighs, 4 calves, 4 feet) is **INFERRED/ASSUMED**: verified only against the JEPLO Go2 URDF
   body list and type-major joint prior; JEPLO's code records only `# (num_envs, 19)` and resolves feet by
   name. The fused GO2_ARX5 USD omits the two head links, so those slots are zero-padded by name
   (`joint_names.JEPLO_CONTACT_BODY_NAMES`); all 17 fused Go2 bodies map in that assumed order. Box A step
   3c prints `contact_sensor.body_names` (also recorded by `env/smoke_arm_aware.py`); if the order differs,
   reorder before warm start (`weight_expansion` tags) or zero the 19 columns on warm start. Arm-body
   contact forces (`base_link`, `eef_link`) go into the privileged arm block (`arm_contact_forces`, 2 dims;
   `ARM_CONTACT_BODY_NAMES`, **scaled by 0.01** like the 19-slot block in round 4), making arm-aware
   privileged 69 and total observation **1051** (v1 unchanged 845). Outermost 2 dims are
   privileged/critic-only.
2. **Leg actuator**: robot asset is `GO2_ARX5_CFG`; only `actuators["base_legs"]` is replaced with
   JEPLO's `UnitreeActuatorCfg_Go2HV` (12 leg joints by exact names, stiffness 25, damping 0.5,
   friction 0.01, delay 0..4). `leg_actuator="embodiment"` keeps stock group.
3. **Scan data**: `sensor/scan_mode/*.npy` not committed (mid360 6.4 MB, GPL checkout data); resolution
   order documented in `livox_scan_math.py`.
4. **Privileged `_physics_parameters`**: material props mean per env via `wp.to_torch(root_view.get_material_properties())`;
   zeros if backend lacks material view. `_delta_masses` (B3, round 3) takes the nominal base mass from
   the startup event `randomize_rigid_body_mass_base` (`func.default_mass`, cloned before
   randomization) via `go2_loco_events.nominal_base_mass_from_event`; non-Play asserts max|delta| > 0
   at startup (Play/no-event -> zero delta). `data.default_mass` is NOT used (lazy clone read after
   startup would always equal randomized mass).
5. **Gain curriculum (B2, round 3)**: written ONLY to explicit actuator tensors
   `robot.actuators["base_legs"].stiffness/damping[env_ids, :]` on the 12 leg joints (JEPLO mechanism).
   The articulation sim writers are never called (they do not reach explicit actuator computation and
   would enable a PhysX PD drive on leg DOFs); box check: `robot.data.joint_stiffness[:, leg_ids].max()`
   after first reset must be 0. Arm/gripper gains are never randomized by the env.
6. **Reset joint randomization**: event restricted to the 12 leg joints by name so the arm stays at its
   stowed/goal pose (old JEPLO event scaled all joints).
7. **Observations**: flat layout identical to JEPLO (45-D frame × 10 history, 300 height, 50 priv,
   45 critic = 845); arm-aware layout extends per-frame to 62-D (17-D arm block), privileged to 69
   (17-D arm block + 2-D arm contact forces), critic proprio 62, total 1051 (`env/layout.py` adapter over
   `policy/locomotion/jeplo_layout/layout_spec.py`, single source). S5: all non-leg joints (arm 1..6 +
   gripper 1..2) reset to default pos / zero vel in `_reset_idx`; S6 feet pinned by name preserve_order.
   Nit 1: no deprecated `root_state_w` / `default_root_state` / `_ALL_INDICES` usage.
8. **Torch-free formulas**: numpy path used in CPU tests; torch path used by env (same function bodies).

## Round-2 additions (CPU torch MEASURED; simulator UNTESTED IN SIMULATOR)

- `env/layout.py` is now an adapter over the non-GPL single source `policy/locomotion/jeplo_layout/layout_spec.py`
  (all dims/offsets/term names derive from `BASE_PROPRIO_TERMS` / `PRIV_TERMS` / `ARM_EXTRA_TERMS`; identical
  layout for `arm_interface` `"ik"` and `"joint_targets"`).
- `env/sensor/arm_occlusion.py` (`ArmOcclusionMasker`, flag `cfg.arm_occlusion_mask`: false v1 / true arm-aware)
  masks dynamically arm-occluded depth pixels to JEPLO no-hit `1.0` using
  `policy/locomotion/analysis/arm_lidar_blocking/{dynamic_mask,torch_mask}.py`; arm joints mapped BY NAME.
  The upstream `torch_mask.py:151` batched broadcast bug is fixed in place (follow-up commit); env wrapper calls
  `torch_mask.arm_occlusion_pixel_mask` directly (local fallback removed).
- `env/tasks/go2_loco_arm_aware.py`: `arm_interface` `"ik"` (default) or `"joint_targets"` (sampled reachable
  joint goals via `JointPositionActionCfg`; DCPC goal = FK of commanded joints, INFERRED rule); cfg classes
  `ArmAwareJointTargetsEnvCfg(_PLAY)` and register ids `...-ArmAware-v2-JointTargets` / Play.
- `env/tasks/height_scan_math.py` (`height_scan_features`), `array_ops` nan_to_num/clip; `go2_loco_events`
  double-`.torch` bug fixed.
- Tests: `env/tests/test_jenv_*.py` only (unique basenames); CPU torch venv (torch 2.11 CPU) runs real Lab 3.0
  `isaaclab.utils.math` by path, `SphericalDepthGenerator` pipeline on CPU torch, yaw/height scan, rewards,
  command curriculum and event functions. Counts in status file (`jeplo_env.md`).

- S3 (round 3): `policy/locomotion/plugins/jeplo_lab3/configs/jeplo_lab3_cts.yaml` default `env.arm_payload.enabled: false` for the fused `GO2_ARX5_CFG` env (the arm is physically modelled; the legs-only JEPLO payload event would double-count ~1.6 kg on `base`). Authors' base-mass randomisation (-2..+5 kg) remains active. rl-owned file edited minimally per coordinator decision; note in REQUESTS.


## Round-4 review fixes (CPU MEASURED; simulator UNTESTED IN SIMULATOR)

- **BLOCKER 1**: removed `env_ids=None` defaults from `go2_loco_events.randomize_motor_zero_offset` and
  `arm_aware_v2/env_terms.resample_arm_goal` (Lab 3.0 `EventManager` min_argc=2 rule); new
  `env/tests/test_jenv_term_signatures.py` runs Lab's literal resolver over every registered custom term in
  the plugin/arm_aware_v2 cfgs + positive control.
- **BLOCKER 2**: `go2_loco_arm_aware.py` single-unwraps through `go2_loco_env._to_torch` (8 `as_tensor(x).torch`
  sites removed); `env/tests/test_jenv_arm_unwrap_cpu.py` static AST guard + CPU-torch real-method test
  (policy `(N,1051)`, depth `(N,2,25,60)`).
- **SHOULD-FIX 6 (self-collision)**: `reachable_pose_set.py` `capsule_trunk_overlap_mask` filters arm
  capsules (analysis `config.yaml`, `base_link` excluded) against the trunk box `0.3762 x 0.0935 x 0.114 m`
  using `reachable_pose_set.self_collision_filter` (`enabled`, `capsule_config_path`,
  `trunk_box_size_m`, `trunk_box_center_m`, `clearance_m`, `excluded_links`); manifest records
  `self_collision_filter` + `counts.after_selfcollision`. CPU: 102 rejected of 1399 perturbed; 0 overlaps in
  filtered output. Note: since the filter runs before density, the final count can stay `num_target`; the
  npz on the box must be generated from this updated sampler (no local regeneration).
- **SHOULD-FIX 3 (manipulability weight)**: HIT kappa/lambda unchanged; YAML
  `rewards.manipulability_penalty_weight: 3.3333333333333335` + `manipulability_penalty_target_fraction: 0.05`
  (INFERRED TUNING: 5% of max JEPLO tracking reward per step; formula in YAML comment + config test).
- **SHOULD-FIX 2 (arm-contact scale)**: `go2_loco_arm_aware._privileged_extra` multiplies
  `_arm_contact_forces()` by 0.01; layout widths unchanged; CPU-torch test checks it.
- **SHOULD-FIX 7 / 5**: contact-slot order labelled ASSUMED (see Decision 1); train/deploy arm-occlusion
  parity rule documented (training blanks occluded pixels to no-hit `1.0`; deploy track must add the
  matching optional mask before the policy; REQUEST logged).
- **New env smoke runner**: `env/smoke_arm_aware.py` (thin, lazy, UNTESTED IN SIMULATOR) with CLI `--task`,
  `--num-envs`, `--steps`, `--out`: headless AppLauncher, task creation, reset, random steps, shape/finite
  checks, warm-up-excluded per-step wall time, README_box sanity prints (stiffness max 0, delta_mass
  nonzero non-Play, 19 + 2 contact slots, priv width 69/50, contact sensor body names) and JSON report.
  Used by Box A step 3b for flat v1 / ArmAware-v2 / ArmAware-v2-JointTargets.
- **Round-4 final counts (MEASURED both interpreters)**: env 55 passed/10 skipped (default) and 68/1
  (venv_cpu); jeplo_layout 11/11; analysis 13/2 and 15/0; arm_aware_v2 53/6 and 58/1; rl 22/3 and 30/0;
  rl/eval 19/1 and 21/0; whole-repo collect-only 3466 collected/2 unrelated errors (default) and
  2964/19 unrelated (venv_cpu), 0 errors from owned suites.
