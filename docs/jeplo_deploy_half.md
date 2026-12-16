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
