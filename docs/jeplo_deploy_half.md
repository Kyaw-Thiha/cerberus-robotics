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

### RISKS — item 6 verification verdicts (CONFIRMED BUG / NOT A BUG + evidence)

Verified against the pinned Isaac Lab 3.0.0 reference (`data/ref/IsaacLab-v3.0.0`, VERSION `3.0.0`, commit
`e3f7d9f`), the Lab 2.3.2 reference, `common/cerberus_compat/quat.py`, git history and the measured reports.

1. **RISK 1 (JEPLO LiDAR offset quaternion handed to `RayCasterCfg.OffsetCfg.rot`) — CONFIRMED BUG.**
   - H1 (Lab 3.0 data is XYZW, so the raw WXYZ tuple is wrong): **supported**. `root_quat_w` is documented and
     decorated XYZW: `source/isaaclab/isaaclab/assets/articulation/base_articulation_data.py:1094`
     ("Root link orientation (x, y, z, w)"), `:1369-1372` (`QUAT_XYZW_ELEMENT_NAMES`), and
     `source/isaaclab/isaaclab/utils/leapp/leapp_semantics.py:51` (`["qx","qy","qz","qw"]`).
     `source/isaaclab/isaaclab/sensors/ray_caster/ray_caster_cfg.py:34-35` documents
     `OffsetCfg.rot` as "(x, y, z, w)"; `base_ray_caster.py:225-229` applies it with
     `math_utils.quat_apply(offset_quat, ray_directions)`, whose ref docs say "(x, y, z, w)"
     (`utils/math.py:623-637`). The Lab 2.3.2 ref contrasts: `ray_caster_cfg.py:30-31` "(w, x, y, z)" and
     `utils/math.py:628-637` WXYZ. `common/cerberus_compat/quat.py:39-50` returns `xyzw` for installed major
     >= 3, and the measured probe reports `docs/reports/phase0_ga_parity.md:49` and
     `docs/reports/ga_retrain_and_gate_report.md:13,36` record `root_quat_w` as `xyzw`.
   - H2 (a conversion/shim elsewhere made the older runs use it correctly): **refuted**. The four call sites
     (`scripts/jeplo_nav.py:61,282`, `scripts/jeplo_nav_eval.py:82`, `scripts/host/course_eval.py:72`,
     `scripts/house_tour.py:695`) pass `OFFSET_QUAT_WXYZ` raw; no `to_isaac`/`to_xyzw` is applied at or before
     the RayCasterCfg construction (grep `to_isaac|to_xyzw|OffsetCfg`), and `common/cerberus_compat/quat.py`
     contains no monkeypatch/shim for ray casters. `scripts/jeplo_nav.py` with `OFFSET_QUAT_WXYZ` was added in
     `cf9786f` (2026-11-24 02:37), after `f56617a` (2026-11-23 22:21) already stated "root_quat_w is XYZW on
     Lab 3.0"; `OFFSET_QUAT_WXYZ` was carried through `C2a1ebf` and the other scripts import it.
   - Geometry check (pure arithmetic, MEASURED on CPU): the sensor pattern midpoint ray at elevation 20.5 deg,
     azimuth 0 is `(0.9367, 0, 0.3502)`. Lab 3.0 `quat_apply` with the corrected XYZW 180-deg-x tuple
     `(1,0,0,0)` gives `(0.9367, 0, -0.3502)` (forward/down, as the authors' Lab 2.3.2 `(0,1,0,0)` was meant to);
     with the raw tuple `(0,1,0,0)` interpreted as XYZW it gives `(-0.9367, 0, -0.3502)` (backward/down = 180 deg
     about y). The measured JEPLO tour/nav results in `docs/reports/jeplo_spike.md:48-64` (11.33 m walk, 5/5
     success) therefore ran with the wrong ray orientation; see "RESULT IMPACT" in the status file.
     > Superseded: ray directions were wrong in Lab 3.0 (quaternion order); not comparable to current runs; re-run pending.
2. **RISK 2 (yaw formula that assumes WXYZ applied to Lab 3.0 `root_quat_w`) — CONFIRMED BUG.**
   - H1 (formula is WXYZ; input is XYZW): **supported** by the same ref (`root_quat_w` XYZW,
     `base_articulation_data.py:1094,1369-1372`; `utils/math.py:623-637` XYZW) and by arithmetic: for a yaw-only
     XYZW quaternion `(0, 0, sin(a/2), cos(a/2))` with `a=30 deg` or 90 deg, the formula
     `atan2(2*(q0*q3 + q1*q2), 1 - 2*(q2^2 + q3^2))` evaluates to `atan2(0, -1) = 180 deg` (MEASURED with
     numpy); reading the same data as WXYZ gives the true yaw (30/90 deg).
   - H2 (the scripts were written for an older WXYZ stack / a shim): **partially explains creation but does not
     excuse current code**. `scene_stills.py`/`scene_arm_grasp.py` were created 2026-11-23 03:14/04:17
     (`218adc0`/`c87c6d7`), before the 22:21 commit `f56617a` that fixed the camera rig calls with the message
     "root_quat_w is XYZW on Lab 3.0"; that commit patched `scene_stills.py:218-221` and `scene_clip.py:538-541`
     but left the yaw formulas untouched. `scene_pick_place.py` copied the same formula on 2026-11-29
     (`fdda9c1`) after the convention was already documented/measured. `scene_clip.py:334-335` has the same
     formula (missed in the first audit list, added here). No `from_isaac`/`to_isaac` is applied at any of these
     sites. Sites: `scripts/scene_stills.py:186-190`, `scripts/scene_arm_grasp.py:118-121`,
     `scripts/scene_pick_place.py:427-430`, `scripts/scene_clip.py:333-335`.
3. **RISK 3 (mislabelled quaternion logs/comments) — CONFIRMED BUG (metadata/stream/log contract).**
   - `scripts/house_tour.py:272-278` `gt()` appends raw `root_quat_w` (XYZW on Lab 3.0) into positions 3..6,
     while every stream consumer reads those positions as WXYZ: `scripts/host/streams_to_rosbag.py:89-92,102`
     (`_yaw_pitch_roll` unpacks `w,x,y,z`),      `:118` (`quat_wxyz_to_matrix(gt[3:7])`), `:102` (`imu_message`
     sets `w=gt[3], x=gt[4],...`), `scripts/host/lidar_validity.py:156` ("quat wxyz(4)"), and the existing
     audit `docs/arena_spike/q3/quat_audit.md` rows 15-16 already flags old-stack stream wxyz vs new data.
     Confirmed bug: every `house_tour.py` stream ground-truth orientation written on Lab 3.0 is component-rotated
     before consumers interpret it.
   - `scripts/scene_clip.py:126-128` stores raw `root_quat_w` under key `root_quat_wxyz`; `apply_state`
     (`:153`) writes the same raw values back into Lab's XYZW API, so its own round trip is order-agnostic but
     the field name and any external reader are wrong. Confirmed semantic bug. Fixed later: v2 state files carry
     `"state_version": 2` and store WXYZ; unversioned pre-fix files (raw XYZW under that key) are converted with
     a warning in `apply_state`, and unknown versions are refused.
   - `scripts/scene_arm_grasp.py:247-249` and `scripts/scene_pick_place.py:566-569` pass raw `root_quat_w` as
     `base_quat_wxyz` to `PoseLog.append`, which converts `base_quat_wxyz -> base_quat_xyzw` (`camera_rig.py:807-816`);
     the logged `base_quat_xyzw` is therefore re-ordered a second time and wrong. Confirmed bug.
   - Stale comments: `scripts/house_tour.py:275` (`# w,x,y,z`), `scripts/scene_clip.py:184` (`# (w, x, y, z)`,
     while `:201` unpacks `x, y, z, w`), and `scripts/scene_stills.py:188` comment (`(w,x,y,z)`); confirmed
     metadata defects.
4. **RISK 4 (deployment action post-processing differs from task-card formula) — NOT A BUG in this deployment
   half.** `third_party/jeplo/deployment/go2_deploy/deploy/src/deploy.cpp:678,2001-2021` (local checkout) really
   defaults to `use_raw_actions=false` (0.8/0.2 action smoothing and 0.5x hip indices 0-3), while the task card
   specifies `action*0.25 + default_joint_pos`; our adapter/runner implement the specified formula and the
   difference is a documented behaviour option of the authors' C++ node, not a wrong-order bug. Kept as a
   deployment note (no script fix).
5. **RISK 5 (spherical projection vs ray order on the authors' exact pattern) — NOT A BUG in existing code.**
   Re-checked `third_party/jeplo/training/go2_parkour/go2_parkour/sensor/lidar_pattern.py:42-49` (ray angles at
   `low + res/2 + i*res`) against `spherical_depth_generator.py:217-218` (`round((angle-low)/res)`): those rays
   sit on half-bin ties and round-half-even sends alternating columns/rows to a neighbour, but the existing
   adapter deliberately uses `project_rays` (ray-order reshape, `plugins/jeplo/sensor.py:92-103`) and every
   cited script uses that adapter; no code is wrong today. Our new deploy pipeline defaults to ray-order and
   exposes `bin_centres` + `spherical` for diagnosis (see item 5).

### Item 7 fix status

Fixed the confirmed quaternion bugs through the shared helpers (`common/cerberus_compat/quat.py`
`from_isaac`/`to_isaac` and the existing `common/cerberus_eval/camera_rig.yaw_of`), tiny diffs only:
`scripts/jeplo_nav.py` (`OFFSET_QUAT_ISAAC = to_isaac(OFFSET_QUAT_WXYZ)` used in both `OffsetCfg` sites),
`scripts/jeplo_nav_eval.py`, `scripts/host/course_eval.py`, `scripts/house_tour.py` (import the Lab-native
constant; `StreamRecorder.gt()` converts `root_quat_w` via `from_isaac` for the WXYZ stream contract),
`scripts/scene_stills.py` / `scene_arm_grasp.py` / `scene_pick_place.py` / `scene_clip.py` (yaw via
`cr.yaw_of(from_isaac(...))`; `scene_clip.capture_state/apply_state` convert to/from WXYZ;
`scene_arm_grasp.py`/`scene_pick_place.py` PoseLog inputs converted via `from_isaac`; stale comments fixed).
CPU regression tests: `scripts/tests/test_quat_risk_fixes.py` (15 passed after fix; 14 failed / 1 passed before the
fix on the pre-fix tree). RESULT IMPACT is recorded in `outputs/s18_status/leg_deploy.md` (item 7).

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

### Depth-stack timing (training vs deployment) — added item 15

- **Training** keeps a depth buffer of `num_depth_stack + depth_delay = 2 + 1 = 3` frames
  (`third_party/jeplo/.../go2_loco_env.py:222-224`, `go2_loco_env_cfg.py:249-251`), shifts a new depth image in every
  `depth_update_freq = 5` policy steps (`go2_loco_env.py:596-598`), and feeds `depth_buffer[:, :2]` = the two
  **oldest** frames (`go2_loco_env.py:666`). That is a one-estimator-frame (~100 ms at 10 Hz) delay with the newest
  image excluded.
- **Authors' deployment** (`third_party/jeplo/deployment/go2_deploy/deploy/src/deploy.cpp:1944-1958` **local
  checkout**) and `LegPolicyRunner` default (`depth_delay_frames=0`) feed `[previous estimator-time depth, current
  depth]` with **no delay**. `LegPolicyRunner(depth_delay_frames=1)` reproduces training's oldest-two-of-three
  timing (tested in `deploy/tests/test_jepa_encoder_infer.py`).
- **INFERRED-risk for Box A step 2 diagnosis:** this timing difference is not a crash, but could affect walk
  quality; the check script exposes `--depth-delay-frames 1` and records `depth_delay_frames` in JSON `args` so the
  default deployment timing (0) can be A/B-tested against training parity (1) within the 30-minute diagnostic box.

## Box A check script: `policy/locomotion/plugins/jeplo_lab3/deploy/v1_inference_check.py` (item 5)

Status: **UNTESTED IN SIMULATOR** on the laptop. Its pure helpers are CPU-tested; the Isaac Sim/Lab path is not
run here. The script's top-level imports are stdlib + numpy + `deploy/*`; every simulator import (`torch`,
`isaaclab`, `policy.locomotion.eval.scene_env`) is lazy inside `run` / `main`.

What it does:

- Builds the fused Go2+ARX5 **locomotion** Play task via `policy.locomotion.eval.scene_env`: by default
  `build_flat_env(task=go2_arx5.flat_play_task_id, ...)` with the genuinely flat Play task
  `Isaac-Velocity-Flat-Unitree-Go2-Arx5-Cerberus-Play-v0` (terrain_type `plane`, LiDAR mesh `/World/ground`), or
  `build_loco_env(scene, [(x, y, yaw, floor_z)], ...)` with `--env scene --scene <id> --start x,y[,yaw]`. It reuses
  the existing eval harness (rough Play task only for `--env scene`, deterministic command hook
  `VelocityCommandHook`, same telemetry helpers). The script records the terrain type/row/column, detected
  quaternion convention (`common.cerberus_compat.quat.isaac_quat_convention`) and Lab/Sim versions, and marks `run_label` MEASURED only after >=1 simulator step.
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
| LiDAR pattern | `--lidar-pattern {authors,fov_endpoints,bin_centres}`, `--lidar-offset-quat {x180,legacy}`, `--lidar-projection {ray_order,spherical}` (`spherical` is unreliable with `authors`: half-bin ties; use `ray_order` or `bin_centres`) | `authors`, `x180`, `ray_order` |
| normalisation | `--normalisation {jeplo,none}` (obs scales + depth /2.0 vs raw) | `jeplo` |
| joint order | `--joint-order {contract,runtime_slice}` | `contract` (by name) |
| action scale/offset | `--action-scale <float>`, `--action-offset {default,zero}` | `0.25`, `default` |
| decimation / dt | `--dt <s>` (controller/logging dt) + env `sim_dt`, `decimation`, `env_control_dt` logged and compared (`dt_matches_env`) | `0.02` |

CPU tests added: `policy/locomotion/plugins/jeplo_lab3/deploy/tests/test_v1_inference_check.py` (parser defaults/switches, all three ray
patterns' angles, XYZW/WXYZ conversion, quat rotate/mul/sensor pose, ray-order range grid, velocity summary,
JSON-safe observation dump, AST check that no simulator libraries are imported at module top level). Full run:
`$PY -m pytest policy/locomotion/plugins/jeplo_lab3/deploy/tests policy/locomotion/plugins/jeplo_lab3/deploy/tests/test_v1_inference_check.py -q`
-> **30 passed, 2 skipped** (both skips are the optional `onnx`/adapted-model tests; see item 4).
