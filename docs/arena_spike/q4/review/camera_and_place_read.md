# camread — camera observations in the Arena/Mimic pipeline, camera plumbing, and the descend_place drop

Read-only CPU pass on `integration`. Nothing edited, nothing executed against Isaac (no isaaclab on this box —
`python -c "import isaaclab"` → ModuleNotFoundError), no network.

Labels: **READ** = I opened the cited file at that line. **MEASURED (box)** = a number someone recorded from a GPU
run, cited to the doc that holds it. **INFERRED** = my reasoning from READ code or MEASURED data; not run.

Facts that make the rest readable:

* The fused robot prim is `{ENV_REGEX_NS}/Robot` (`common/cerberus_worlds/arena_assets/go2_embodiment.py:88`,
  re-exported and used at `go2_arx5_embodiment.py:517`), and links are **nested one prim per link**:
  `Geometry/base/base_link/link1/link2/link3/link4/link5/link6/eef_link`
  (`common/cerberus_description/go2_arx5_spec.py:203`). Franka's `Robot/panda_hand/wrist_cam` path shape
  (`third_party/IsaacLab-Arena/isaaclab_arena/embodiments/franka/franka.py:286`) does **not** transfer.
* ARX5 arm joints are `joint1..joint6`; fingers are `joint7/joint8` on `link7/link8`
  (`go2_arx5_spec.py:35,41`). The wrist joint is therefore **joint6**, whose parent link is `link5`.
* The robot is spawned with **gravity disabled** for manipulation
  (`go2_arx5_embodiment.py:506-515`), so arm sag is a servo/IK property, not a gravity load on links.

---

## (1)(i) Does the recorder store camera observations to HDF5?

**No — not one image, for four independent reasons.** Any one of them is sufficient.

1. **The recorder only ever writes `obs_buf["policy"]`.**
   `ActionStateRecorderManagerCfg` has exactly five terms
   (`third_party/IsaacLab-Arena/submodules/IsaacLab/source/isaaclab/isaaclab/envs/mdp/recorders/recorders_cfg.py:66-74`)
   and the observation term is `record_pre_step → ("obs", self._env.obs_buf["policy"])`
   (`.../recorders/recorders.py:41-45`). There is no camera term in that class.
2. **The policy group contains no image term.** `Go2Arx5ObservationsCfg.PolicyCfg` declares `actions, joint_pos,
   joint_vel, eef_pos, eef_quat, gripper_pos` and nothing else
   (`common/cerberus_worlds/arena_assets/go2_arx5_embodiment.py:624-645`), built by
   `make_observations_cfg` (`:647-670`). So `obs_buf["policy"]` is six low-dimensional state terms and no
   image array, whatever `concatenate_terms` is.
3. **No camera sensor exists in the scene.** The embodiment's scene cfg is `Go2Arx5SceneCfg(robot, ee_frame)`
   (`go2_arx5_embodiment.py:588-596`, set at `:717-719`); `camera_config` is never assigned (Arena's base leaves it
   `None`, `embodiment_base.py:67`, and only composes it when non-None: `get_scene_cfg` `:185-196`).
   `docs/arena_mimic_check.md:229` records the same finding ("`grep camera` … returns only docstring hits").
4. **Even with cameras on, images would land in a group the recorder ignores.** Arena's camera observations are
   one ObsTerm per `(camera, dtype)` inside a separate **`camera_obs`** group
   (`third_party/IsaacLab-Arena/isaaclab_arena/utils/cameras.py:95-144`, group wrapper at `:135-139`), written by a
   *different* recorder term `PreStepFlatCameraObservationsRecorder` →
   `("camera_obs", self._env.obs_buf["camera_obs"])` (`isaaclab_arena/utils/isaaclab_utils/recorders.py:11-22`)
   which lives only on `ArenaEnvRecorderManagerCfg` (`:48-52`). Our record path replaces the recorder manager with
   plain `ActionStateRecorderManagerCfg()` (`scripts/arena_mimic_go2_arx5.py:1156`), discarding that term.
   Same in the annotate port: `MimicRecorderManagerCfg(ActionStateRecorderManagerCfg)` adds only `datagen_info` and
   `subtask_term_signals` (`scripts/arena_mimic_go2_arx5.py:1508-1532`).

Corroborating measurements: the converter documents the observed layout as `data/demo_N/actions` + flat
`data/demo_N/obs/<term>` + `obs/datagen_info/**`, with the state vector being only
`joint_pos, joint_vel, eef_pos, eef_quat, gripper_pos` (`docs/arena_spike/q4/post/hdf5_to_lerobot.py:5-13,40`);
`docs/arena_mimic_check.md:396` says LeRobot "records …the same information Mimic's HDF5 has, minus `datagen_info`",
and `:401` lists `observation.images.<camera>` as something that appears "if we ever add a camera".
Recording has also never produced a non-empty demo file in the Q4 runs: `hdf5: null`, `demos.hdf5` 6,176 B with no
episodes (MEASURED (box) `docs/arena_spike/q4/status/watch.md:31-34`), because only `SUCCEEDED` episodes export
(`scripts/arena_mimic_go2_arx5.py:1159`) and every attempt died in `descend_place`.

## (1)(ii) Does Mimic generation re-render images, or only replay states?

**It re-simulates and re-renders from scratch; it never copies images out of the source demos — and for this
embodiment it currently emits no image obs at all.**

* Generation is a physics rollout, not a resample of recorded frames: `generate_dataset.py` always starts Kit with
  rendering support — `app_launcher = AppLauncher(args_cli, enable_cameras=True)`
  (`submodules/IsaacLab/scripts/imitation_learning/isaaclab_mimic/generate_dataset.py:59-61`, READ) — and
  `DataGenerator` steps the env (`.../isaaclab_mimic/datagen/generation.py:118`, READ) then exports through the
  recorder manager (`:202-214`, READ).
* What it takes from the source demo is **poses/actions/subtask boundaries only**: `eef_pose`, `object_poses`,
  `target_eef_pose`, `gripper_action` per subtask
  (`.../datagen/data_generator.py:293-320`, READ). No pixel path exists in the datagen code.
* **Therefore images in a generated file are fresh renders, and they exist only if (a) cameras are enabled, (b) a
  camera sensor exists, and (c) the observation group that the recorder writes carries image terms.**
  Lab's own visuomotor Mimic works because its images are ordinary `policy`-group terms: `table_cam`, `wrist_cam`,
  `table_cam_depth`, … (`source/isaaclab_tasks/isaaclab_tasks/contrib/stack/config/franka/stack_ik_rel_visuomotor_cosmos_env_cfg.py:34-56`, READ; note
  `concatenate_terms = False` at `:57-60`, required for image terms).
* For **our** stack none of (b)/(c) holds, so generated demos are state-only — same six terms as (1)(i).
  One asymmetry to plan around: in `mimic` mode Arena wires `mimic_recorder_config` (consumed at
  `generation.py:204`) from the demo recorder, which is `ArenaEnvRecorderManagerCfg()` **only when
  `embodiment.enable_cameras`** (`isaaclab_arena/environments/arena_env_builder.py:358,387-389`, READ), and
  `PickPlaceMimicEnvCfg` does not override it (`isaaclab_arena/tasks/pick_and_place_task.py:218-225,326-368` — only
  the G1 class sets a recorder). So the day cameras are enabled, **generate would start writing `obs/camera_obs/...`
  while record and annotate (which hard-replace `env_cfg.recorders`) would not.** That would silently produce seed
  demos without images and generated demos with them. Fix both at once (see (2)).

---

## (2) Where `enable_cameras` is plumbed, and how the two composition systems relate

### Two independent switches, only one of them wired

| switch | where | what it actually does |
|---|---|---|
| `app_args.enable_cameras` | `scripts/arena_mimic_go2_arx5.py:682-694` (`_launch_app`), set from `--capture-dir` at `:693` | turns the **RTX renderer** on in Kit; costs VRAM and makes `env.step` render (review M3, `docs/arena_spike/q4/review/review_ctrlphys.md:280-286`) |
| `args_cli.enable_cameras` | `go2_arx5_embodiment.py:913` inside `get_env`: `enable_cameras=bool(getattr(args_cli, "enable_cameras", False))` → `Go2Arx5Embodiment.__init__(enable_cameras, …)` `:674-688` → `EmbodimentBase.__init__` stores it `:61` | decides whether `camera_config` is composed into scene + observations (`embodiment_base.py:185-210`) |

Our record/annotate parser **never defines `--enable_cameras`** (`scripts/arena_mimic_go2_arx5.py:107-200`; the only
`AppLauncher.add_app_launcher_args` call is the throwaway parser at `:687`, parsed with `[]` at `:689`). And
`get_env(args)` receives *our* namespace (`scripts/arena_mimic_go2_arx5.py:806-807`). **So the embodiment always gets
`enable_cameras=False` in this pipeline** — line 913's `getattr` default. Enabling the renderer today buys only the
`_make_capture_rig` stills/video cameras (`scripts/arena_mimic_go2_arx5.py:1013-1030`, built only when
`--capture-dir`, `:1192`), nothing the policy or recorder can see.

The other switch is Arena's own `--enable_cameras` (`isaaclab_arena/cli/isaaclab_arena_cli.py:77-82`: "Add the
environment's camera sensors and observations"), which Arena's own runner scripts use but ours bypass.

### How `sensor_configs.py` composes (and why it is not the Arena path)

`common/cerberus_description/sensors/sensor_configs.py` is the **SLAM/eval rig**, not the Arena embodiment:
`go2_arx5_embodiment.py` does not import it (grep: no match), and its only consumers are
`attach_sensor_suite` / `get_suite` on an `InteractiveSceneCfg`
(`common/cerberus_description/sensors/sensor_suite.py:93-115,127-131`) plus the SLAM backends and the
`test_sensor_suite.py` tests (e.g. `:154`). Its content:

* `WRIST_CAMERA_CFG = None` (`sensor_configs.py:144`) is now a live field of three suites —
  `LIDAR_CAMERA_SUITE:151`, `CAMERA_ONLY_SUITE:161`, `CAMERA_STEREO_SUITE:185` — and `active_sensors()` already
  reports `wrist_camera` (`sensor_suite.py:77-83`), with a test asserting the boolean map
  (`sensors/tests/test_sensor_suite.py:154`).
* The quaternion note (`sensor_configs.py:22-33`) is the one thing that must be honoured anywhere a camera `rot` is
  written: literals are w-first and routed through `to_isaac`, because Lab 3.0's `OffsetCfg.rot` is **xyzw** while
  Lab 2.x was wxyz. Arena configs write xyzw directly (Franka: `rotation_xyzw` at `franka.py:296`). Cross-check:
  `docs/arena_integration_log.md:374` and `data/reports/overnight/NOTES.md:37` both state Lab 3.0 is xyzw everywhere.
* Front-camera bodies are parented on the Go2 base: `{ENV_REGEX_NS}/Robot/base/...` with `pos=(0.32,±0.06,0.05)`,
  30 Hz, 640×480, LEFT `["rgb","depth"]`, RIGHT `["rgb"]` (`sensor_configs.py:99-139`). That prim path is
  **compatible with this scene** (the fused USD has `Geometry/base` under `Robot`), so a "body front camera"
  variant is a copy of `FRONT_CAMERA_LEFT_CFG` and nothing else.
* `SHOWCASE_CAMERA_CFG` (`:194-208`) is the existing fixed-third-person template: prim **outside** `Robot`
  (`{ENV_REGEX_NS}/ShowcaseCamera`), 1280×720, rgb, static offset, explicitly *not* parented so it inherits no body
  tilt (`:195-199`). A "fixed third-person global camera" is this shape with a static `pos`/`rot`.

### Exact functions/classes to edit

**A. `common/cerberus_worlds/arena_assets/go2_arx5_embodiment.py`**

1. New rig class next to the other `@configclass` definitions inside `_build_arena_classes()` (it needs isaaclab,
   which is why it must live there, `:561-586`):
   `class Go2Arx5CameraCfg(ArenaCameraCfg)` — import `ArenaCameraCfg` from
   `isaaclab_arena.utils.cameras` (same import Arena's Franka/Droid use, `franka.py:43`). Fields:
   * `wrist_cam: CameraCfg` — `prim_path="{ENV_REGEX_NS}/Robot/Geometry/base/base_link/link1/link2/link3/link4/link5/wrist_cam"`,
     `data_types=["rgb","depth"]` (10 cm proximal of joint6, mount maths below), `update_period=0.0`.
   * `global_cam: CameraCfg` — either shape selected by a `camera_mode` enum:
     `"fixed"` → `prim_path="{ENV_REGEX_NS}/GlobalCam"`, static eye pose looking at the counter;
     `"body"` → `{ENV_REGEX_NS}/Robot/Geometry/base/front_cam` with `pos=(0.32,0,0.05)`, rot `_ROS_FRONT_ROT`
     equivalent in xyzw.
   `ArenaCameraCfg.camera_names()` (dataclass fields, `utils/cameras.py:47-49`) then enumerates both automatically;
   `get_cfg()` tiles them by default (`:51-74`) — fine for 1 env, and it is what makes `ArenaEnvRecorderManagerCfg`
   able to record them.
2. `Go2Arx5Embodiment.__init__` (`:674-728`): accept `camera_mode: str | None` (and/or an explicit rig), set
   `self.camera_config = make_camera_rig(camera_mode)` before `super().__init__` returns, and **do not** call
   `add_camera_variations` unless variation is actually wanted (`embodiment_base.py:251-258` randomises extrinsics
   and intrinsics — wrong for a fixed third-person camera).
3. `get_env` (`:842`, embodiment construction at `:911-919`): pass the resolved switch,
   e.g. `enable_cameras=bool(getattr(args_cli, "enable_cameras", False)) and camera_mode is not None`, and
   `camera_mode=getattr(args_cli, "camera_mode", None)`. (Line 913 is the single line that currently hard-feeds
   `False`.)
4. Optional but recommended for visuomotor: extend `make_observations_cfg` (`:647-670`) with an
   `images: bool` flag that adds `ObsTerm(func=mdp_isaac_lab.image, params={"sensor_cfg": SceneEntityCfg("wrist_cam"),
   "data_type": "rgb", "normalize": False})` **into `PolicyCfg`** (the group the recorder writes), instead of
   relying on Arena's `camera_obs` group. Keep `concatenate_terms = False` (`:640-642`) — required.

**B. `scripts/arena_mimic_go2_arx5.py`**

5. `build_parser` / `_add_common` (`:100-200`): add `--enable_cameras` (store_true) and `--camera_mode
   {none,fixed,body,wrist}` so the namespace `get_env` reads actually carries the switch; keep
   `--capture-dir` as the renderer switch or fold the two together at `:693`.
6. `_run_record` `:1156` — `env_cfg.recorders = ActionStateRecorderManagerCfg()` →
   `ArenaEnvRecorderManagerCfg()` (import from `isaaclab_arena.utils.isaaclab_utils.recorders`) **or** subclass and add
   `record_pre_step_flat_camera_observations = PreStepFlatCameraObservationsRecorderCfg()`.
7. `_run_annotate` `MimicRecorderManagerCfg` (`:1531-1534`) — add the same camera term, so replay-annotated episodes
   keep the images they replay with.
8. `_launch_app` `:682-694` — make `enable_cameras` come from one place (the env flag), not only `capture_dir`;
   today it is possible to have cameras rendering and no camera observations, or vice versa.

**C. `common/cerberus_description/sensors/sensor_configs.py`** — only if the SLAM rig should share the wrist camera:
set `WRIST_CAMERA_CFG` (`:144`) to the same `CameraCfg` object (construct it once; `SensorSuiteCfg` is `frozen=True`,
`sensor_suite.py:22`, so the value is shared, not copied) and accept that `active_sensors()` gains
`wrist_camera: True` for all three suites, which the existing test pins (`tests/test_sensor_suite.py:154,205`).
Do **not** expect this to affect Arena: nothing in the Arena path imports it.

### Wrist mount maths (READ from the URDF, arithmetic run here)

`data/assets/go2_arx5/urdf/go2_arx5.urdf` (parsed with a regex in this session):

```
joint5 origin in link4 : (0.06775, 0.0005, -0.0865)  rpy 0 0 0
joint6 origin in link5 : (0.02895, 0.0,   0.0865)    rpy -3.1416 0 0     <-- the wrist joint
joint7 origin in link6 : (0.08657, 0.024896, -0.0002436)
```

`|joint6 - joint5| = sqrt(0.02895² + 0.0865²) = 0.0912 m`: **the whole forearm (joint5→joint6) is 9.1 cm.**

* 10 cm proximal of joint6 along the forearm therefore falls just **past link5's origin**, at
  `joint6 + 0.10 * unit(link5_origin − joint6) = (0.02895,0,0.0865) + 0.10·(−0.317,0,−0.948)
  = (−0.0028, 0.0, −0.0083)` in the `link5` frame — i.e. **`offset.pos = (0.0, 0.0, 0.0)` on `link5` is within 3 mm of
  the requested point** (positive/negative x chosen by which side of the forearm you clamp).
* Practical consequence (INFERRED): at 10 cm proximal the camera is at the elbow-side end of the forearm, ~10 cm
  behind the wrist plus `GO2_ARX5_TCP_OFFSET_XYZ = (0.1502,0,0)` (`go2_arx5_spec.py:128`) to the TCP → a 250 mm
  standoff looking at a 40-48 mm object. A 24 mm-focal/aperture-20.955 pinhole (the repo's standard,
  `sensor_configs.py:96-98`) will NOT frame the gripper at that distance; that rig is a scene camera. Either keep
  the 10 cm mount and use a long focal length / narrow aperture, or clamp at ~6 cm proximal (mid-forearm) if the
  intent is a "wrist view of the jaws".
* Orientation: the camera must look **along +X of `link6`/`eef_link`** (the approach axis, since joint6 flips the
  frame by π). Write the rotation w-first and route it through `common.cerberus_compat.quat.to_isaac` exactly as
  `sensor_configs.py:30-33` does, or write xyzw directly and say so in the comment — the two conventions are the
  single most likely source of a "camera looks backwards" bug (`sensor_configs.py:22-28`).

---

## (3) The `descend_place` drop: ranked causes

State of the evidence (all MEASURED (box), `docs/arena_spike/q4/status/watch.md`):

* 10/10 ACCEPT10 attempts end `script_failed`, `failure_reason: "timeout in descend_place after 300 steps:
  pos_err=0.0207 m, rot_err=0.0679 rad"` (`:116`), `hdf5: null` (`:31`).
* The cube drops **8.3–8.4 cm** in every attempt, landing at 0.335–0.336 m = plate/counter height, "at the start of
  `descend_place`" (`:31,162-166`); K2 attempt 0: 0.4236 → 0.3354 m by step 344, arm then parked 2 cm short of its
  target for 150 steps (`:108-112`).
* During the *lift* the same grip carries the cube 8.5 cm (`:119`); during lateral transport in `above_place` the cube
  dips 0.4135 → 0.394 → 0.421 m while the arm translates (`:119`) — i.e. it **slides inside the jaws**; per-trial
  `cube_slip_m` is 0.139–0.206 m over the episode (`docs/arena_spike/q4/evidence/box_results/committed_config.json`).
* The accepted config is the pad-box + `hold=as_run` config; `grasp_forward_offset_m` is **not** in the spec, so the
  default `0.0` was used (`scripts/arena_mimic_go2_arx5.py:160-168`; `docs/arena_spike/q4/q4_run.py:210` only passes
  it when the spec sets it).
* There is still **no** pad↔cube contact data anywhere (`docs/arena_spike/q4/cpu_findings/c6_contacts.md:1-25`;
  `contact_normals.jsonl` 0 bytes, every trace row `available: false`).

### What the code does and does not change at the phase boundary (READ)

* `Phase.ABOVE_PLACE` and `Phase.DESCEND_PLACE` **both command `GRIPPER_ACTION_CLOSE = -1.0`**
  (`policy/manipulation/go2_arx5_stack/waypoints.py:247-253,26-27`). The gripper only opens at `Phase.OPEN` after the
  descent has *arrived* (`:255-259`) or in a terminal branch (`:330,344-347,356-360`).
* Hold modes gate **only `CLOSE` and `LIFT`** (`:367-372`) and the LIFT ramp only (`_command_target`, `:309-321`).
  Nothing in `as_run`/`zero_delta`/`closed_loop` changes at `descend_place`.
* `limit_scale` is non-1 only for `Phase.LIFT` (`:366`).
* The only command that changes at the boundary is the position target, which drops by `hover_height`
  (0.10 m) under a 15 mm/step clip (`max_pos_action = 0.015/0.5`, `:177`, `PickPlaceConfig.max_command_step_m=0.015`
  `:93`) — a 0.3 m/s descent lasting ~7 control steps.
* Arrival at `ABOVE_PLACE` is looser (1.5 cm) than at `DESCEND_PLACE` (6 mm),
  `hover_pos_tol` = 0.015 / `fine_pos_tol` = 0.006 (`:97-98`) used at `:234,250,253,338` — so the descent may begin with up to
  ~1.5 cm of lateral offset *and* a residual rotation error, both of which persist as the arm goes down.

### Ranking

**1. The grasp is not a pinch: the pads engage near the cube's top corners, so the "hold" is a one-directional
support that disappears on the first downward command.** `grasp_forward_offset_m` defaults to 0, and the flag's own
help text says the pads sit **0.0636 m beyond `eef_link`**, i.e. a TCP-at-object grasp "closes past the object"
(`scripts/arena_mimic_go2_arx5.py:160-168`; number measured by `usd_checks.grasp_geometry`, and
`go2_arx5_spec.py:188-200` records it as `TCP_TO_PAD_MID_OFFSET_XYZ_M`, currently applied as `(0,0,0)`). The box
numbers agree with a top-corner grasp rather than a wrap: the pad midpoint ends **0.2–2.6 mm *above* the cube's top
face**, the jaw stays 5–9 mm wider than a 48 mm cube, and the fingers stop after 1.9–2.5 mm of travel
(MEASURED (box) `c6_contacts.md:1-5,60-80`; `watch.md:73-77`). A cube resting on the ramp gets carried up and
laterally, and is released the moment the hand moves down. This explains **determinism at the exact step the descent
starts** and why the lift works. It also explains the measured lateral slip during `above_place`.
*(file:line for the fix surface: `scripts/arena_mimic_go2_arx5.py:160-168` `--grasp_forward_offset_m`, default 0.0;
`common/cerberus_description/go2_arx5_spec.py:188-200` `TCP_TO_PAD_MID_OFFSET_XYZ_M`; `waypoints.py:229`
`grasp_z_offset` only shifts z, never the tool axis.)*

**2. The place target is horizontally out of reach, so the descent never happens — the arm stalls 2 cm away for 300
steps and the phase fails regardless of the cube.** The 0.0207 m residual is not z: the cube lands at 0.335–0.336 m
and the release target resolves to ≈0.338 m from `place_reference_pos` (`go2_arx5_embodiment.py:386-399`:
`plate_z + t/2 − h/2`, then `+ h + place_margin` in `waypoints.py:229`, with `plate_z = riser + t/2 + margin`
at `:339-341` and the riser at 0.30 m, `layout.TABLE_TOP_Z`). So z is satisfied to a few mm and the residual is in
x/y — consistent with `layout.py:14-19`'s reach envelope (x∈[0.30,0.46], |y|≤0.14) and with the accepted run never
having tuned `grasp_forward_offset_m`/`pick_center_dz` (both defaults). Under `as_run` the servo commands only
`ik_scale`(0.5)×error (`waypoints.py:169-179,188-200`), so any obstacle or IK-limit produces a **persistent** 2 cm
offset rather than a growing one. This cause explains the timeout and the "sits 2 cm short", not the release itself.
*(Needs the one measurement the trace already carries but nobody has read per-axis: `target_pose` vs `eef_z`/`pick_xy`
in the `descend_place` rows, `scripts/arena_mimic_go2_arx5.py:1383-1389`; `docs/arena_spike/q4/TRACE_SCHEMA.md` §C.)*

**3. Early gripper open — ruled out by code for the step in question.** Both place waypoints command CLOSE
(`waypoints.py:247-259`); the earliest OPEN is the `Phase.OPEN` waypoint after arrival, and the FAILED fallback that
emits `GRIPPER_ACTION_OPEN` fires only after `max_phase_steps = 300` (`:350-360`), i.e. ~15 s after the observed
drop. There is no path in `step()` that can flip the gripper sign on the transition step: the `arrived` branch reads
the *new* waypoint before composing the action, and its gripper is CLOSE too (`:333-373`).

**4. Hold-mode / command change — not a cause of the release, but it does explain the 2 cm stall.** Mode-dependent
code touches only CLOSE and LIFT (`:309-321,367-372`); `descend_place` uses `relative_ik_action` in every mode.
Keep this in mind for the test design: raising gains or switching to `closed_loop` (K2) did not stop the drop
(`watch.md:108-112` the K2 attempt drops the same way), which is itself evidence against "the servo let go" and for
cause 1.

**5. Descent target below the plate (arithmetic/asset mismatch) — possible, not supported by the numbers.** The
release height is derived from `object_height_m` (default 0.048-ish) while the pick probe uses a 0.042 edge
(`scripts/arena_mimic_go2_arx5.py:1336`), and `place_margin` is only 4 mm (`waypoints.py:91`); a 6 mm error plus
`as_run` lag would put the pads into the plate at the bottom of the descent. The measured final cube z equals plate
height and the arm's final z is 0.3353 — i.e. the pads did reach the plate surface — so this cannot be excluded
without the per-axis residual of cause 2, but it is not needed to explain a drop that happens at the phase start.

### Smallest tests that separate these (none run here)

1. Re-read the existing `descend_place` trace rows and report the residual per axis (`target_pose` vs the next row's
   `eef`: `scripts/arena_mimic_go2_arx5.py:1383-1389`). If x/y dominates → cause 2 is primary and the cube is being
   knocked out on the way. CPU-only, no GPU spend.
2. Re-run one attempt with `--grasp_forward_offset_m 0.0636` (the value the flag documents) and one with
   `--pick_center_dz` set so the pads are centred on the cube; the drop should move from "always at descend start" to
   "only if the descent stalls". This is the single-variable test that decides cause 1.
3. Add a `stop_and_hold` variant: after `above_place` arrival, command zero motion for 40 steps with the gripper
   closed. If the cube falls while the arm is stationary, cause 1 is confirmed outright; if it only falls once the
   descent starts, the trigger is the downward command and the same conclusion follows with a sharper attribution.
4. Only then spend on camera work: the wrist RGB-D is exactly the instrument that would have shown this in one clip,
   which is why (2) and (3) are the same ticket.

---

## Evidence index (READ unless noted)

| claim | file:line |
|---|---|
| recorder terms = 5, obs group = `policy` only | `third_party/IsaacLab-Arena/submodules/IsaacLab/source/isaaclab/isaaclab/envs/mdp/recorders/recorders_cfg.py:66-74`; `.../recorders/recorders.py:41-45` |
| our policy group has no image term | `common/cerberus_worlds/arena_assets/go2_arx5_embodiment.py:624-645` |
| no camera in the arena scene cfg | `go2_arx5_embodiment.py:588-596,717-719`; `docs/arena_mimic_check.md:229` |
| Arena camera obs group + term names | `third_party/IsaacLab-Arena/isaaclab_arena/utils/cameras.py:95-144` |
| Arena camera recorder term | `third_party/IsaacLab-Arena/isaaclab_arena/utils/isaaclab_utils/recorders.py:11-22,48-52` |
| record path uses the plain recorder | `scripts/arena_mimic_go2_arx5.py:1156-1159` |
| annotate port recorder | `scripts/arena_mimic_go2_arx5.py:1508-1532` |
| generate always enables rendering | `.../scripts/imitation_learning/isaaclab_mimic/generate_dataset.py:59-61` |
| generation re-simulates, exports via recorder | `.../datagen/generation.py:118,202-214` |
| datagen takes poses/actions only | `.../datagen/data_generator.py:293-320` |
| visuomotor Mimic keeps images in `policy` | `.../isaaclab_tasks/contrib/stack/config/franka/stack_ik_rel_visuomotor_cosmos_env_cfg.py:34-60` |
| mimic recorder falls back to the camera-aware one | `third_party/IsaacLab-Arena/isaaclab_arena/environments/arena_env_builder.py:358,387-389` |
| `enable_cameras` reaches the embodiment (or not) | `go2_arx5_embodiment.py:913`; `scripts/arena_mimic_go2_arx5.py:682-694,806-807` |
| Arena's own camera CLI flag | `third_party/IsaacLab-Arena/isaaclab_arena/cli/isaaclab_arena_cli.py:77-82` |
| `camera_config` composition | `third_party/IsaacLab-Arena/isaaclab_arena/embodiments/embodiment_base.py:67,185-210,242-249` |
| Franka wrist-cam template | `.../embodiments/franka/franka.py:282-299` |
| SLAM rig / wrist placeholder / quat note | `common/cerberus_description/sensors/sensor_configs.py:22-33,96-139,144,146-187` |
| suite attach + frozen field | `common/cerberus_description/sensors/sensor_suite.py:22,39,93-115` |
| wrist-joint / link chain / TCP | `common/cerberus_description/go2_arx5_spec.py:35,41,128,188-205`; `data/assets/go2_arx5/urdf/go2_arx5.urdf` joint4-8 origins |
| place target arithmetic | `go2_arx5_embodiment.py:339-341,386-399`; `policy/manipulation/go2_arx5_stack/waypoints.py:229` |
| phase table, gripper per phase, arrival tolerances | `policy/manipulation/go2_arx5_stack/waypoints.py:26-27,91,97-98,234-262,330-373` |
| D7 / D5 measurements | `docs/arena_spike/q4/status/watch.md:31,108-119,162-166`; `docs/arena_spike/q4/REPORT.md:11,42` |
| no pad↔cube contact data | `docs/arena_spike/q4/cpu_findings/c6_contacts.md:1-25,60-80` |
| accepted config (no grasp-offset key) | `docs/arena_spike/q4/evidence/box_results/committed_config.json`; `docs/arena_spike/q4/q4_run.py:200-210` |
