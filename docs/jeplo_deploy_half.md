# JEPLO deployment half on Isaac Sim 6.2 / Isaac Lab 3.0

Scope: the CPU-side deployment layer for running a JEPLO-style perceptive leg policy (v1 adapted ONNX pair now,
v2 later) inside the Sim 6.2 / Isaac Lab 3.0 stack. Code lives in `policy/locomotion/plugins/jeplo_lab3/deploy/`
(GPL-3.0-derived, optional plugin; see its README).

Honesty labels: every number/claim is tagged **MEASURED** (observed in a run), **INFERRED** (derived, not
observed) or **NOT RUN**. The sim-side checks are **UNTESTED IN SIMULATOR** on this laptop. Line references are to
this worktree unless marked **local checkout** (`third_party/jeplo`, GPL-3.0, gitignored).

## How v1 consumes observations at run time

Sources: JEPLO training stack (local checkout): `third_party/jeplo/training/go2_parkour/go2_parkour/tasks/go2_loco_env.py`,
`.../tasks/go2_loco_env_cfg.py`, `.../sensor/spherical_depth_generator.py`; their RSL-RL fork:
`third_party/jeplo/training/rsl_rl/rsl_rl/modules/jepa_estimator_sensor_ss.py`,
`.../modules/actor_critic_teacher_cts.py`, `.../runners/on_policy_runner_teacher_cts.py`; their deployment node:
`third_party/jeplo/deployment/go2_deploy/deploy/src/deploy.cpp` and `.../scripts/view_lidar_depth.py`. Our existing
v1 adapter: `plugins/jeplo/backend.py`, `plugins/jeplo/sensor.py`, `plugins/jeplo/pattern.py`,
`docs/reports/jeplo_spike.md`, `docs/locomotion_v2_recipe.md` §2.

### Model split and ONNX contract (MEASURED shapes, adapted pair)

The deployed student is exported from `OnPolicyRunnerTeacherCTS.export_policy_onnx`
(`on_policy_runner_teacher_cts.py:932-1036` **local checkout**):

| file | inputs | outputs |
|---|---|---|
| `sensor_estimator.onnx` (JEPA encoder + GRU, 10 Hz) | `prop_hist[1,450]`, `depth_stack[1,2,25,60]`, `hidden_in[1,512]` | `feature[1,512]`, `hidden_out[1,512]`, `depth_latent[1,64]`, `prop_hist_latent[1,32]` |
| `policy.onnx` (student encoder + actor, 50 Hz) | `proprio_hist[1,450]`, `high_feat[1,512]` | `actions[1,12]` |

- Export input/output names and wrapper: `on_policy_runner_teacher_cts.py:944-975` (policy) and `:984-1025`
  (estimator). Metadata listing: `:747-754`.
- Shapes **MEASURED** on this laptop with `onnxruntime` on the adapted pair at
  `outputs/scratch/s12/b/jeplo/adapted_onnx` (main checkout, gitignored; pod copy
  `/workspace/cerberus-data/s12b/jeplo/adapted_onnx`, `scripts/host/s12b_jeplo_export.sh:15`): the four
  estimator outputs and both policy inputs match the table exactly, dtype `tensor(float)`.
- `high_feat` is the 512-D JEPA latent: `JepaEstimatorSensorSS.get_feature_dim()` returns
  `latent_pred_hidden_dim = 512` (`jepa_estimator_sensor_ss.py:165,256-260` **local checkout**), and the estimator
  export returns `hidden_out` as both `feature` and `hidden_out` (`on_policy_runner_teacher_cts.py:998-1004`).

### 45-D proprioceptive frame, order and scaling (50 Hz)

Per control step the frame is exactly 45 numbers, concatenated in this order
(`go2_loco_env.py:611-623` **local checkout**; deployment node `deploy.cpp:1932-1949`):

| slice | term | source | observation scale |
|---|---|---|---|
| `[0:3]` | base angular velocity in body frame | `root_com_ang_vel_b` (training `go2_loco_env.py:614`); deploy IMU gyro `deploy.cpp:1927-1937` | `* 0.25` |
| `[3:6]` | projected gravity in body frame | `projected_gravity_b` (`go2_loco_env.py:615`) | `* 1.0` (none) |
| `[6:8]` | commanded `vx, vy` | `_cmd_lin_vel` (`go2_loco_env.py:616`) | `* 2.0` |
| `[8:9]` | commanded `wz` | `_cmd_ang_vel` (`go2_loco_env.py:617`) | `* 0.25` |
| `[9:21]` | joint positions minus default pose | `joint_pos - default_joint_pos` (`go2_loco_env.py:618`); deploy `qj - default_angles` (`deploy.cpp:1945-1946`) | `* 1.0` |
| `[21:33]` | joint velocities | `joint_vel` (`go2_loco_env.py:619`) | `* 0.05` |
| `[33:45]` | previous raw actions | `_actions` (`go2_loco_env.py:620`); deploy `raw_action_` (`deploy.cpp:1948`) | `* 0.1` |

- Joint order is the 12-joint contract order
  `FL/FR/RL/RR_hip_joint, FL/FR/RL/RR_thigh_joint, FL/FR/RL/RR_calf_joint`
  (`go2_loco_env.py:62-75` **local checkout**; deploy `sim_joint_names` `deploy.cpp:625-630`).
- Default joint positions: hips `0.1,-0.1,0.1,-0.1` (FL,FR,RL,RR), thighs `0.8,0.8,1.0,1.0`, calves `-1.5` all
  (`deploy.cpp:638-643`; `plugins/jeplo/backend.py:38-42`).
- Training adds uniform observation noise to the frame: `±0.05` angular velocity, `±0.05` projected gravity,
  `0` commands, `±0.01` joint pos, `±0.01` joint vel, `0` actions (`go2_loco_env.py:624-635` **local checkout**).
  Inference adds no noise.
- Both training and deployment clip the 45-D frame to `±100.0` (`deploy.cpp:665,1951-1954`; training itself has
  no clip in `_get_observations`, but values are bounded by the scales and default action clip below).
- Projected gravity is body-frame `R(q)^T (0,0,-1)` with the robot quaternion. In their Lab 2.3.2 stack quaternions
  are WXYZ; the deployment node computes the same vector directly from (w,x,y,z) at `deploy.cpp:528-533`. In Lab
  3.0 quaternions are XYZW, so the port must convert or use an XY-subscript-free formula (`deploy/quat.py`).

### History of 10 frames -> `proprio_hist[1,450]`

- **Newest first.** Training builds `obs_buffer = cat([current, obs_buffer[:, :-1, :]], dim=1)` and flattens it
  (`go2_loco_env.py:637-645` **local checkout**). Deployment shifts the 450-vector right by 45 and writes the
  current frame at the start: `std::copy_backward(...); std::copy_n(proprio_obs_, 45, prop_hist_.begin())`
  (`deploy.cpp:1956-1960`).
- `policy.onnx` receives all 450 dims (`proprio_hist`) plus the 512-D latent (`high_feat`) and returns 12 raw
  actions (`on_policy_runner_teacher_cts.py:954-958`): inside the exported wrapper the student encoder consumes
  the full 450 and the actor sees only the current frame `proprio_hist[..., :45]` concatenated with the student
  latent (`on_policy_runner_teacher_cts.py:954-958`).
- Each policy step shifts a new frame in; the engine is 50 Hz (`deploy.cpp:598-599`; training sim 200 Hz,
  decimation 4 -> 50 Hz, `go2_loco_env_cfg.py:161-166`).

### Depth input: 25 x 60 spherical depth image, 2-frame stack

1. **Ray pattern.** 25 vertical rays over `-4.5..45.5 deg`, 60 horizontal over `-60..60 deg`, directions
   `x=cos(v)cos(h), y=cos(v)sin(h), z=sin(v)` in the sensor frame (`spherical_depth_generator.py:66-86` reads the
   grid from the scorer; `go2_loco_env_cfg.py:231-241` sets `offset pos=(0.275,0,0.148) rot=(0,1,0,0)` in their
   Lab 2.3.2 WXYZ convention and `max_distance=2.0`). Their training raycaster is `Mid360RayCaster` driven by a
   Livox scan generator (`mid360_raycaster.py:30-72`); our plugin uses the `RaySphericalSlicePatternCfg` pattern
   with the same FOVs (`plugins/jeplo/pattern.py`, `docs/reports/jeplo_spike.md:27-30`).
2. **Projection into bins** (`spherical_depth_generator.py:195-233` **local checkout**): transform hits into the
   sensor frame (`:204-208`), `r = norm(points)+1e-6` (`:211`), valid = finite and `r > 0.1` (`:212`),
   `theta = asin(z/r)`, `phi = atan2(y,x)` (`:213-214`),
   `bin = round((angle - low)/res)` with `res = (high-low)/num_bins` (`:217-218`), bin indices checked in range
   (`:220-221`), scatter-min into a grid initialised to `max_distance` (`:226-233`). Unfilled bins and hits farther
   than `max_distance` end at `max_distance`. Multiple hits in a bin keep the minimum range.
3. **Per-frame processing** (`spherical_depth_generator.py:291-316`): add Gaussian noise `std=0.005 m`
   (`:301`), clamp to `[0, 2.0]` and divide by `2.0` (`:302`), then bottom-row exponential dropout: last 5 % of
   rows (`int(25*(1-0.05)) = 23` -> rows 23,24), probability `0.5 * exp(log(2)*t)` so row 23 drops with 0.5 and
   row 24 with 1.0; dropped pixels are set to `1.0` (`:304-314`).
4. **Temporal accumulation**: ring buffer of `lidar_num_stacked = 10` processed frames (`go2_loco_env_cfg.py:244`;
   `spherical_depth_generator.py:47-60,126-137`), minimum over the 10 frames is published every
   `depth_update_freq = 5` env steps (`go2_loco_env_cfg.py:244-251`; `:136-137`), i.e. 10 Hz from a 50 Hz policy.
   Training-only random shape/Perlin occlusions (`spherical_depth_generator.py:97-115,139-177`) are NOT in the
   released deployment node and are not added by our adapter (`plugins/jeplo/sensor.py` docstring).
5. **Depth stack**: the policy/estimator takes `num_depth_stack = 2` frames (`go2_loco_env_cfg.py:249`). The
   training buffer shifts one published image every 5 steps (`go2_loco_env.py:594-598,665-666`); the deployment
   node keeps `(prev_depth_frame, latest_depth_frame)` as channels 0,1 (`deploy.cpp:1962-1978`, size
   `sensor_size = {2,25,60}` at `:694`) and accepts images as 8-byte header `[uint32 w][uint32 h]` + `h*w` float32
   normalised values (`view_lidar_depth.py:110-118,44`).
6. **JEPA encoder** (`jepa_estimator_sensor_ss.py:159-296` **local checkout**): input is the 25x60 depth image
   (2 channels) zero-padded to 32x64 (`:262-270`), encoded by a small ViT (`SmallViT`, patch 4x8, embed 128,
   depth 6, 4 heads, CLS pooling -> 64-D `depth_latent`, `:196-205`, `:144-156`). In parallel the 450-D proprio
   history goes through a 450->512->256->32 ELU MLP (`:207-213`) to `prop_hist_latent` (32-D). The two are
   concatenated (96-D) and fed to a `GRUCell(96, 512)` (`:223-226,292-296`) whose hidden output (512-D) is the
   `feature`/`high_feat`. The estimator carries its 512-D hidden state between calls and runs every 5 policy
   steps (10 Hz): training `_estimator_update_interval = 5` (`on_policy_runner_teacher_cts.py:153,282-301`),
   deployment `wm_update_interval = 5` (`deploy.cpp:690,1980-1986`).
7. **No running observation normaliser**: CTS config sets `empirical_normalization = False`
   (`on_policy_runner_teacher_cts.py:129`); scaling is only the fixed per-term scales above and the depth /2.0
   normalisation. The exported ONNX graph includes no normalizer.

### Command ranges (training-distribution bound)

- Training command sampler: `vx, vy in [-1, 1]` (low `[0.5,0.5,-2.0]`/high `[1.0,1.0,2.0]` magnitude with nonzero
  probabilities `[0.9, 0.75, 0.5]`, resampled every 4 s): `go2_loco_env.py:150-156,183` **local checkout**.
  Waypoint commands clip yaw rate to `±1.0 rad/s` (`:445-454`) and stop at the goal (`:456-459`).
- Deployment joystick/ZMQ clips `vx ±2.5`, `vy ±1.5`, `wz ±3.0` (`deploy.cpp:667-669`); the planner contract for
  the adapted checkpoint uses `min_nonzero_speed 0.5`, `max_speed {vx 1.0, vy 0.0, wz 2.0}`, straight `[0.6, 0.9]`,
  `configs/capabilities/jeplo_adapted.yaml:4-13` (the matched contract limiter lives in
  `common/cerberus_eval/scripted_path.py` / `plugins/jeplo/backend.py:95-103`).

### Action space, scale and offset (12 leg joints)

- Raw actor output: 12-D (one per leg joint in contract order). Training target:
  `action * 0.25 + default_joint_pos + motor_zero_offset`, clamped to `(-100, 100)`
  (`go2_loco_env.py:469-474` **local checkout**; `go2_loco_env_cfg.py:178-180`; `action_scale = 0.25`).
- Deployment target: `default_angles[i] + action * 0.25` (`deploy.cpp:676-678,2016-2021`). With their default
  `use_raw_actions = false`, the node additionally smooths `action = 0.8*new + 0.2*prev` and halves the hip
  targets (`i < 4`) (`deploy.cpp:2001-2021`). Our existing v1 adapter and the new runner use the plain
  `action*0.25 + default` formula from the task card (no smoothing / no hip half-scale); that difference is logged
  under RISKS.
- Lab velocity tasks apply the same formula through `JointPositionActionCfg(scale=0.25, use_default_offset=True)`
  (`source/isaaclab_tasks/.../core/velocity/velocity_env_cfg.py:155` and `go2/rough_env_cfg.py:61` in the Lab 3.0
  ref), so feeding raw actions to `env.step` is equivalent to the training/deployment formula.

### Why this cannot run on Lab 3.0 unchanged

`docs/locomotion_v2_recipe.md:59-70` (Path A §2.6) records that the authors' training stack requires Python 3.11 /
`isaaclab==2.3.2.post1` (WXYZ quaternions), while the current image is Python 3.12 / Lab 3.0 (XYZW quaternions).
The deployment half in this directory reimplements the required conversions and pure-numpy pieces on the Lab 3.0
contract; it does not import the authors' training code.

## Quaternion conventions across the repo (item 3 audit)

Lab 3.0 stores quaternions as XYZW everywhere (the Lab 3.0 ref `isaaclab/utils/math.py` documents `quat_apply`,
`quat_apply_inverse`, `quat_mul`, `quat_to_matrix` as `(x, y, z, w)`, and
`source/isaaclab/isaaclab/sensors/ray_caster/ray_caster_cfg.py:34-35` documents `OffsetCfg.rot` as `(x, y, z, w)`).
JEPLO was trained on Lab 2.3.2 (WXYZ), so its deployment code uses WXYZ; `deploy/quat.py` provides
`quat_rotate_inverse_xyzw`, `projected_gravity_xyzw`, `xyzw_to_wxyz`, `wxyz_to_xyzw` for the port.

Sites where a leg-policy observation (or its inputs) is built from a quaternion:

| site | convention used | verdict on Lab 3.0 |
|---|---|---|
| `common/cerberus_compat/quat.py:40-50,78-88` (`isaac_quat_convention`, `from_isaac`/`to_isaac`) | detects native order from `isaaclab` version (`xyzw` for major >= 3), converts explicitly | OK |
| `common/cerberus_compat/quat.py:90-105` `projected_gravity_from_quat(q_xyzw)` | explicitly XYZW; formula `R(q)^T (0,0,-1)` | OK |
| `policy/locomotion_policy/locomotion_policy/inference_node.py:98-100,312-321` | passes ROS `[q.x, q.y, q.z, q.w]` (XYZW) to `projected_gravity_from_quat` | OK |
| `scripts/jeplo_nav.py:29,190-209` | reads `data.root_quat_w` as `q_xyzw` (Lab 3.0), calls `projected_gravity_from_quat(q_xyzw)`; converts to WXYZ only for its own `sensor_pose_w`/camera rig at `:192-194,146-148` | OK for observation |
| `policy/locomotion/eval/scene_env.py:452-477,551-560` | builds teleport quats in WXYZ then `to_isaac`; reads poses with `from_isaac` (WXYZ) for yaw | OK |
| `policy/locomotion/tasks/arm_aware_v2/torch_ops.py:227-256,279-287` | `quat_to_matrix`, `quat_rotate_inverse`, `euler_xyz_from_quat_xyzw` all take XYZW | OK |
| `policy/locomotion/tasks/arm_aware_v2/env_runtime.py:56-65` | passes `root_quat_w` / `body_quat_w` to the XYZW torch ops | OK |
| `policy/locomotion/tasks/arm_aware_v2/env_terms.py:156-161` | passes `root_quat_w` to `euler_xyz_from_quat_xyzw` | OK |
| `policy/locomotion/eval/push_recovery_eval.py:517-520` | calls Lab's native `euler_xyz_from_quat(root_quat_w)` (native order matches installed Lab) | OK |
| `policy/locomotion/adversarial_robustness/attack_env.py:81,90-99` | uses Lab-native `data.projected_gravity_b` vector, no order assumption | OK |
| `scripts/spawn_hold_go2_arx5.py:415,427-429` | derives tilt from `data.projected_gravity_b` vector | OK |
| `common/cerberus_worlds/arena_assets/go2_embodiment.py:194` | uses Lab `mdp.projected_gravity` term (native) | OK |
| `scripts/check_isaac_quat_convention.py:77-99` | explicit `wxyz`/`xyzw` argument, predicts projected gravity for both | OK |
| `scripts/host/clip_qa.py:238-246,269-271` | `quat_to_matrix` unpacks XYZW; reads `base_quat_xyzw` | OK |
| `common/cerberus_compat/contact_geometry.py:1-20,25-55` | explicitly XYZW (manipulation pad geometry, not leg obs) | OK |
| `planning/interfaces/conversions.py:30-45` | `yaw_from_quat(x,y,z,w)` / `quat_from_yaw` = `(0,0,sin,cos)` ROS XYZW (planner pose, not leg obs) | OK |

### RISKS (do not edit outside own paths; flagged for review)

1. **Existing JEPLO LiDAR offset quaternion is authored in WXYZ but handed to a Lab 3.0 XYZW field.**
   `RayCasterCfg.OffsetCfg.rot` is documented XYZW in the Lab 3.0 ref (`ray_caster_cfg.py:34-35`), but
   `scripts/jeplo_nav.py:39,61,282`, `scripts/jeplo_nav_eval.py:82`, `scripts/host/course_eval.py:72` and
   `scripts/house_tour.py:695` pass `OFFSET_QUAT_WXYZ = (0.0, 1.0, 0.0, 0.0)` (WXYZ = 180 deg about x) directly.
   Under XYZW that tuple is 180 deg about **y** (`x -> -x, z -> -z`), not 180 deg about x (`x -> x, y -> -y,
   z -> -z`); the corrected Lab 3.0 tuple is `(1.0, 0.0, 0.0, 0.0)`. The existing adapter's `project_rays` uses
   only the distance from the origin so its depth values are unaffected by ray direction, but the ray pattern
   points the other way in the horizontal/vertical plane. Our `scripts/jeplo_v1_inference_check.py` uses
   `(1.0, 0.0, 0.0, 0.0)` and `deploy/quat.py`.
2. **Yaw formulas that assume WXYZ on Lab 3.0 `root_quat_w`.** `scripts/scene_stills.py:186-190`,
   `scripts/scene_arm_grasp.py:118-121`, and `scripts/scene_pick_place.py:427-430` compute
   `atan2(2*(q0*q3 + q1*q2), 1 - 2*(q2^2+q3^2))`, which is the WXYZ yaw formula, on `data.root_quat_w`
   (XYZW on Lab 3.0). On a yaw-only XYZW rotation `(0,0,sin,cos)` this evaluates `atan2(0,-1) = pi` instead of
   the actual yaw. `scripts/scene_stills.py:218-221` later converts `(q3,q0,q1,q2)` for the rig, contradicting
   its own line 188 comment.
3. **Stale "w,x,y,z" comment / mislabelled logs.** `scripts/house_tour.py:275` comments `root_quat_w` as
   `# w,x,y,z` (it is XYZW on Lab 3.0) and writes it raw into `imu_gt` (`:272-278,354-358`);
   `scripts/scene_clip.py:126-128` stores XYZW under key `root_quat_wxyz` (its own round trip at `:153` is
   order-agnostic, but external readers of the key are not); `scripts/scene_arm_grasp.py:247-249` and
   `scripts/scene_pick_place.py:566-569` log raw `root_quat_w` as `base_quat_wxyz` for the camera rig (unlike
   `scripts/scene_clip.py:538-541`, which converts). None of these feed the leg-policy observation, but they
   will mislead a phase-0 diff that trusts the names.
4. **Deployment action post-processing differs from the task-card formula.** `deploy.cpp:678,2001-2021` defaults
   `use_raw_actions=false`: it smooths `0.8*new + 0.2*previous` and halves hip targets (`i < 4`). Our v1 adapter
   and `LegPolicyRunner` implement the plain `action*0.25 + default_joint_pos`; if the deployed v1 policy is ever
   compared on hardware/sim against the C++ node, this difference (and the fact that `plugins/jeplo/backend.py`
   also omits it) should be checked.
5. **Spherical projection vs ray order on the authors' exact pattern.** `RaySphericalSlicePatternCfg` places
   rays at bin edges of `SphericalDepthGenerator`'s half-open rounding bins (`lidar_pattern.py:42-49` puts
   angles at `low + res/2 + i*res`; the generator bin formula at
   `spherical_depth_generator.py:217-218` rounds `(theta-low)/res`, so those rays are half-bin ties and
   round-half-even sends alternating columns to a neighbour). The existing adapter avoids this with
   `project_rays` (ray-order reshape, `plugins/jeplo/sensor.py:92-103`); arbitrary hits / real scans need the
   spherical projection. The Box A check exposes both (`--lidar-projection spherical|ray_order`).

## Deployment module API (items 2-4)

All modules live under `policy/locomotion/plugins/jeplo_lab3/deploy/` (GPL-3.0-derived optional plugin; see
`README.md`).

- `deploy/quat.py` — Lab 3.0 XYZW helpers: `quat_rotate_inverse_xyzw(q, v)` (equals Lab 3.0
  `quat_apply_inverse`), `projected_gravity_xyzw(q)`, `xyzw_to_wxyz(q)`, `wxyz_to_xyzw(q)`. CPU-tested against
  hand-computed rotations (identity, 90 deg x/y/z, yaw 30 deg, composed `(0.5,0.5,0.5,0.5)`, plus a mixed-order
  case showing a WXYZ input fed to the XYZW function gives a different result).
- `deploy/lidar_to_depth_image.py` — pure-numpy port of the generator: `project_to_spherical_grid`,
  `process_scan`, `SphericalDepthAccumulator` (10-frame ring, min every 5 steps = 10 Hz). Lab 3.0 helpers:
  `points_in_sensor_frame_xyzw`, `ranges_from_raycaster_hits` (range from sensor; rotation-invariant but expects
  XYZW argument), `points_from_ranges_and_directions`, `project_hits_to_depth_image`,
  `SphericalDepthAccumulator.update_hits`. Lab side labelled **UNTESTED IN SIMULATOR**.
- `deploy/jepa_encoder_infer.py` — `open_onnx_sessions(models_dir|encoder_path+actor_path)` (lazy
  `import onnxruntime`, CPUExecutionProvider, validates the exact v1 input/output shapes), `NumpySession` (numpy
  reference path with the same `.run(output_names, feeds)` interface), and `LegPolicyRunner`:
  - holds the 10-frame 45-D proprio history (newest first, zero-padded at the oldest end, matching
    `deploy.cpp:1956-1960` and `plugins/jeplo/backend.py`), builds `proprio_hist[1,450]`;
  - runs the encoder on every `estimator_every` control step (`N = 5`, from `deploy.cpp:690`
    `wm_update_interval = 5`, i.e. 10 Hz at 50 Hz; training `_estimator_update_interval = 5`,
    `on_policy_runner_teacher_cts.py:153`) with `prop_hist[1,450]`, `depth_stack[1,2,25,60]` (previous/current
    published depth image, `deploy.cpp:1962-1978`), and carried `hidden_in[1,512]`;
  - runs the actor every step with `proprio_hist[1,450]` + cached `high_feat[1,512]`;
  - returns `actions[12]` and `joint_targets` keyed by joint name = `default_joint_pos + 0.25 * action`
    (`go2_loco_env.py:469-474`; `deploy.cpp:2016-2021`), with helpers `joint_targets_to_array` and
    `runtime_leg_indices(runtime_joint_names)` for the fused articulation order where arm `joint1` interleaves
    the legs. Observation inputs are accepted as name-keyed mappings or 12-arrays in `joint_order`.
  - The task-card formula is implemented (no deploy-node 0.8/0.2 smoothing or hip *0.5; logged in RISKS).
- CPU tests: `$PY -m pytest policy/locomotion/plugins/jeplo_lab3/deploy/tests -q` -> **22 passed, 2 skipped**
  (skips: synthetic ONNX build because `onnx` package is not installed on this laptop; adapted-ONNX smoke unless
  `JEPLO_ADAPTED_ONNX_DIR` is set). With `JEPLO_ADAPTED_ONNX_DIR` pointing at the main checkout's
  `outputs/scratch/s12/b/jeplo/adapted_onnx`, the adapted-ONNX smoke passes (1 passed), giving MEASURED end-to-end
  CPU inference through the real adapted pair (still not in simulator).

## Box A check script: `scripts/jeplo_v1_inference_check.py` (item 5)

Status: **UNTESTED IN SIMULATOR** on the laptop. Its pure helpers are CPU-tested; the Isaac Sim/Lab path is not
run here. The script's top-level imports are stdlib + numpy + `deploy/*`; every simulator import (`torch`,
`isaaclab`, `policy.locomotion.eval.scene_env`) is lazy inside `run` / `main`.

What it does:

- Builds the fused Go2+ARX5 **locomotion** Play task via `policy.locomotion.eval.scene_env`:
  `build_flat_env(task=scene_env.task_for_embodiment("go2_arx5"), ...)` by default, or `build_loco_env(scene,
  [(x, y, yaw, floor_z)], ...)` with `--env scene --scene <id> --start x,y[,yaw]`. It reuses the existing eval
  harness (same task id `Isaac-Velocity-Rough-Unitree-Go2-Arx5-Cerberus-Play-v0`, deterministic command hook
  `VelocityCommandHook`, same telemetry helpers as the tour/speed-sweep).
  - Decision/log: the task card names `policy/manipulation/go2_arx5_stack/env_cfg.py`, but that cfg is the
    fixed-base tabletop manipulation task (`Go2Arx5StackEnvCfg`: `fix_base=True`, no leg action term, no velocity
    command;     `policy/manipulation/go2_arx5_stack/env_cfg.py:319-426`), so it cannot stand/walk or fall. The
    walking robot is the `go2_arx5` locomotion task (`policy/locomotion/core/platforms/go2_arx5/env_cfg.py:110-145`)
    used by the existing tour/eval scripts. The script uses the walking task.
- Loads the adapted v1 ONNX pair with `open_onnx_sessions` from `--models` (or `JEPLO_MODELS`); no model is copied
  into git. The adapted pair lives on the pod at `/workspace/cerberus-data/s12b/jeplo/adapted_onnx`
  (`scripts/host/s12b_jeplo_export.sh:15`) and in the local main checkout's
  `outputs/scratch/s12/b/jeplo/adapted_onnx`. Capability/command rules are documented from
  `configs/capabilities/jeplo_adapted.yaml` (recorded in JSON).
- Adds the `jeplo_lidar` RayCaster (authors' 25x60 spherical-slice pattern, max range 2.0 m, offset pos
  `(0.275, 0, 0.148)`, offset rot corrected to Lab 3.0 XYZW `(1, 0, 0, 0)`; see RISKS item 1) at 50 Hz.
- Loop: stands with zero command for `--stand-steps` (default 50 = 1 s), then walks with forward command
  `--vx 0.6 m/s` for `--walk-steps` (default 150; enforced >= 100 = 2 s). Each step: rate/hook command, update the
  depth accumulator with the exact JEPLO processing (`deploy/lidar_to_depth_image.py`), build the 45-D
  observation with `deploy/jepa_encoder_infer.py`, run `LegPolicyRunner`, convert the runner's joint targets to
  the Lab velocity action-manager raw action (`target = env_default + 0.25*raw`, so the diagnostic
  `--action-scale`/`--action-offset` actually change the sim target), step the env, read body-frame base
  linear/angular velocity, base z, and termination flags.
- Writes JSON (`--out`): commanded vs measured base velocity mean/median for stand and walk, displacement/speed,
  `fell`/`fall_step` (termination flags OR base z < `--fall-height`, default 0.15 m), env sim dt/decimation/control
  dt (read from the built env cfg; not overridden by the script to keep env construction reused unchanged),
  estimator/actor call counts, per-step trace, and observation dumps for step 0 and the first walking step
  (raw inputs, scaled 45-D frame + labels, 450-D history, depth image and depth stack, feature/hidden, actions,
  name-keyed joint targets, hashes). Exit code 0 if no fall, else 1.

Diagnosis diff arguments (card list):

| diff item | argument(s) | default |
|---|---|---|
| quaternion order | `--quat-order {xyzw,wxyz}` | `xyzw` (Lab 3.0) |
| LiDAR pattern | `--lidar-pattern {authors,fov_endpoints,bin_centres}`, `--lidar-offset-quat {x180,legacy}`, `--lidar-projection {ray_order,spherical}` | `authors`, `x180`, `ray_order` |
| normalisation | `--normalisation {jeplo,none}` (obs scales + depth /2.0 vs raw) | `jeplo` |
| joint order | `--joint-order {contract,runtime_slice}` | `contract` (by name) |
| action scale/offset | `--action-scale <float>`, `--action-offset {default,zero}` | `0.25`, `default` |
| decimation / dt | `--dt <s>` (controller/logging dt) + env `sim_dt`, `decimation`, `env_control_dt` logged and compared (`dt_matches_env`) | `0.02` |

CPU tests added: `scripts/tests/test_jeplo_v1_inference_check.py` (parser defaults/switches, all three ray
patterns' angles, XYZW/WXYZ conversion, quat rotate/mul/sensor pose, ray-order range grid, velocity summary,
JSON-safe observation dump, AST check that no simulator libraries are imported at module top level). Full run:
`$PY -m pytest policy/locomotion/plugins/jeplo_lab3/deploy/tests scripts/tests/test_jeplo_v1_inference_check.py -q`
-> **30 passed, 2 skipped** (both skips are the optional `onnx`/adapted-model tests; see item 4).
