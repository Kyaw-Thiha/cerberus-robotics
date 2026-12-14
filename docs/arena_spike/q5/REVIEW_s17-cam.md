# Independent review: s17-cam (2026-12-14)

Reviewer scope: branch `s17-cam` vs `main`, read-mostly, CPU-only. All numbers labelled MEASURED /
INFERRED / NOT RUN. Local arena comparison tree: `/tmp/arena_img` fetched at the image's build commit
`276d9731356e77e974173f6c47cf53d719a764a9` (the Docker image itself is not in the local daemon; see
`docs/arena_spike/q5/ARENA_PIN.md` for provenance).

## Verdict

**CLEAN** for the three blockers: the recorder now has one pinned Arena source/import path, camera config is
composed and tested, and the `--export_all` diagnostic is loud and refuses the default training path. No
high-severity blockers remain. Open items are evidence gaps (success-path camera_obs not measured, Mimic
generate not run) and low notes.

## Findings

| id | severity | file:line | finding | status |
|---|---|---|---|---|
| F1 | high | `scripts/arena_mimic_go2_arx5.py:1370-1379` | `_camera_recorder_cfg_cls()` tried both Arena paths (`isaaclab_arena.terms.recorders` and `isaaclab_arena.utils.isaaclab_utils.recorders`) and silently fell back; the image Arena `276d973` has the class only at `terms.recorders`, while `third_party` `311d0f0` has it only at `utils.isaaclab_utils.recorders`. No single source of truth; wrong-Arena drift could be masked. | **fixed**: single import `from isaaclab_arena.terms.recorders import PreStepFlatCameraObservationsRecorderCfg`; `docs/arena_spike/q5/ARENA_PIN.md` records pin, why, full image-vs-third_party drift table; test `test_camera_recorder_import_is_a_single_pinned_path`. |
| F2 | med | `scripts/arena_mimic_go2_arx5.py:311-315,448-449,501,716-717,1762-1772` | `--export_all` was only in help text: it wrote failed episodes to the same HDF5 shape/name as training demos, did not refuse default `data/demos` output, printed no warning on a normal run, and was not marked in the plan/report. A diagnostic file could be mistaken for training data. | **fixed**: refuses `data/demos` (exit 2), warns loudly (plan + stderr in normal runs), sets `plan["diagnostic_export_all"]` / `report["metrics"]["diagnostic_export_all"]`, summarizes the diagnostic output on read-back; tests `test_export_all_refuses_the_default_training_output_directory`, `test_export_all_explicit_output_is_loud_in_the_plan`, `test_export_all_default_record_dry_run_exits_2`. |
| F3 | med | `scripts/arena_mimic_go2_arx5.py:1716-1723,1762-1772` | Camera-observation recording on the SUCCESS path was not observed on a box: `--export_all` measurement is from a FAILED episode only. Code reading confirms success and diagnostic use the same `env.recorder_manager`, the same `CameraActionStateRecorderManagerCfg` built once at `1385-1405`, and the same export sequence (`record_pre_reset` -> `set_success_to_episodes` -> `export_episodes([0])`), differing only in the success flag (`True` vs `False`). `EXPORT_SUCCEEDED_ONLY` exports the success-flagged episode. | **open (evidence gap, not a code defect)**: success-path camera_obs is **INFERRED**; failed-episode HDF5 `camera_obs/{wrist_cam_rgb,wrist_cam_depth,global_cam_rgb}` at 128x128/504 steps is **MEASURED** in `q5/REPORT.md`. Mimic generate re-render is **INFERRED from code, NOT RUN**. |
| F4 | low | `common/cerberus_description/sensors/arm_camera_config.py:35,84-85` + `common/cerberus_worlds/arena_assets/go2_arx5_embodiment.py:648-654` | Camera rate is fixed by `CAMERA_UPDATE_PERIOD_S = 0.0` (not a CLI knob). Lab 3.0 marks a sensor outdated on every `scene.update`/access when `update_period=0`; with the scene default `lazy_sensor_update=True`, capture happens when the `camera_obs` observation terms read the cameras once per control step, matching the reported 504-step HDF5 (MEASURED in `q5/REPORT.md`). If `lazy_sensor_update` is ever turned off, the same setting updates every physics substep (5x control here, decimation=5). | **open (low, documented risk; not a blocker)**. Resolution, RGB/depth data types, modes and randomization slot are configurable; the control-rate pin itself is intentionally constant. |
| F5 | low | `common/cerberus_description/sensors/arm_camera_config.py:143-144` | `WRIST_CAMERA_CFG` in `sensor_configs.py` remains `None`; the Arena wrist camera is defined in `arm_camera_config.py` and composed by the embodiment, not in the SLAM suite. This is deliberate (`docs/sensor_setup.md:72-73`) and keeps SLAM rigs unchanged. | **open (by design, informational)**. |
| F6 | low | `common/cerberus_description/sensors/tests/test_arm_camera_config.py:68-85,241-252`; `common/cerberus_worlds/arena_assets/tests/test_go2_arx5_embodiment.py:507-541` | Tests existed for defaults/modes/resolution and axis rotation, but lacked an explicit none-mode-only-wrist assertion, a second resolution override (320) on both cameras, an explicit numeric optical-axis look-at test, and an embodiment+CLI+`CameraCfg` composition test. | **fixed**: added the four tests above; all pass. |
| F7 | low | `docs/arena_spike/q5/REPORT.md:26-28`; `docs/sensor_setup.md:88-94` | Q5 report still described the removed dual-path try/except; sensor setup did not point to the Arena pin. | **fixed**: report updated to the single pinned import and `ARENA_PIN.md` link; sensor setup links `ARENA_PIN.md`. |
| F8 | low | `docs/arena_spike/q5/proof_fixed_grid.png`, `proof_body_grid.png` | Two proof PNGs are committed (392,263 + 597,262 B ≈ 0.94 MiB). No GRScenes data, USD, videos, `.npy` or large binaries are in `git diff --stat main...s17-cam`; only these evidence stills. | **open (accepted, non-blocking evidence)**. |
| F9 | low | `docs/arena_spike/q5/REPORT.md` / `/tmp/arena_img` provenance | Docker image is absent locally, so the image Arena tree was obtained from GitHub codeload at the image's exact build commit `276d973...` (Dockerfile ARG + recorded image config blob build args). File contents of that commit are MEASURED; identity with the image layer is INFERRED from the recorded build provenance. | **open (documented in `ARENA_PIN.md`)**. |

## (a) Camera config composition — checked

- **Wrist mount**: `WRIST_CAMERA_EYE_IN_LINK5_XYZ=(0,0,0.19)`, `WRIST_CAMERA_MOUNT_DISTANCE_M=0.1075` m
  from `joint6` (URDF origin `(0.02895,0,0.0865)`), above the link5 housing top `z=0.1151`; look-at at TCP/pad
  midpoint `(0.17915,0,0.0865)`. **Tests MEASURED pass**: mount distance, clearance AABB test, and the real
  link5/link6 STL ray test (with ignored assets linked from MAIN) all pass.
- **Quaternion order**: Lab 3.0 `CameraCfg.OffsetCfg.rot` is documented `(x, y, z, w)` in the installed Lab
  source (`third_party/IsaacLab-Arena/submodules/IsaacLab/.../camera_cfg.py:47`); `sensor_configs.py:12-28`
  states the convention note; `arm_camera_config.py` documents xyzw explicitly and `_camera_cfg` sets
  `convention="ros"` (camera axis convention: +Z forward, -Y up). Numeric test confirms rotating the optical
  +Z axis gives the eye->pad direction (`test_wrist_mount_quaternion_is_xyzw_and_matches_look_at`).
- **Global camera**: `--camera_mode fixed|body|none`; fixed is scene camera `{ENV_REGEX_NS}/GlobalCam` at
  robot-relative eye `(-0.55,-0.55,0.85)` looking at pick area `(0.34,0,0.33)`; body is
  `{ENV_REGEX_NS}/Robot/Geometry/base/front_cam` at `(0.32,0,0.05)` with `ROS_FRONT_ROT_XYZW`; **none composes
  wrist only and adds no global camera** (explicit test).
- **Resolution / depth / rate / randomization**: resolution CLI validates 16..8192 (default 224, square) and
  overrides both cameras; wrist is `["rgb","depth"]`, global is `["rgb"]`; both `update_period=0.0` (control-rate
  use, see F4); `--camera_randomization off|light|full` validated/stored and explicitly **not applied**
  (unimplemented slot), documented in code and `sensor_setup.md`.
- **Embodiment composition**: `Go2Arx5Embodiment.__init__` validates `CameraRigSpec` even when cameras off and
  sets `camera_config = None` unless `enable_cameras`; `get_env` forwards the resolved spec fields; `_camera_cfg`
  uses configured resolution, `pos/rot_xyzw`, `convention="ros"`, `update_period`. Added source-composition test
  covering this wiring.

## (b) Arena pin / recorder import — fixed

Pinned to image Arena `276d9731356e77e974173f6c47cf53d719a764a9`; code has one import path
`isaaclab_arena.terms.recorders`. Full `diff -rq` summary (MEASURED, package `isaaclab_arena`, excluding
`__pycache__`): 342 diff lines = 229 files differ, 96 only-in-image, 17 only-in-third_party; every symbol our
code imports is listed in `docs/arena_spike/q5/ARENA_PIN.md` with image/third_party paths and status. Critical
drifts recorded: recorder class MOVED to `terms/recorders.py`; `TaskTerminationCfg`, `CompletionCriteria`,
`IsaacLabArenaManagerBasedRLMimicEnv` exist only in the image; `register_asset` now requires class-body
`registry_name` (our embodiments set it); `EmbodimentBase.name` -> `registry_name`; `ArenaCameraCfg` changed
observation-term functions for Lab 3.0.

## (c) Success-path camera-obs recording — read result

- Recorder construction (`_run_record`, `1385-1405`): adds Arena's `PreStepFlatCameraObservationsRecorderCfg`
  only when `camera_sensors_enabled(args)`; `DatasetExportMode` is `EXPORT_SUCCEEDED_ONLY` by default. Same code
  path is used for annotate (`MimicCameraRecorderManagerCfg`).
- Success export (`1716-1723`): `record_pre_reset([0], force_export_or_skip=False)` ->
  `set_success_to_episodes([0], [[True]])` -> `export_episodes([0])`. Diagnostic failed export (`1762-1772`)
  calls the exact same three methods with `[[False]]`. Same `env.recorder_manager`; same recorder class; success
  flag and `DatasetExportMode` are the only differences. Therefore success-path camera_obs is **INFERRED** to
  work; no successful episode has been run yet.
- **MEASURED on box** (from `q5/REPORT.md`, not re-run here): failed-episode diagnostic HDF5 contains
  `data/demo_0/camera_obs/{wrist_cam_rgb (T,H,W,3) uint8, wrist_cam_depth (T,H,W,1) float32, global_cam_rgb
  (T,H,W,3) uint8}` next to `obs/*`, 504 steps at 128x128.
- **NOT RUN**: success-path HDF5 with camera_obs; Mimic annotate/generate with cameras; Mimic generate camera
  re-render is **INFERRED from code** (re-simulation writes recorder `camera_obs` if cameras enabled) and needs
  a pod.

## Checks run (MEASURED, MAIN python, cwd `/tmp/r2/camrev`)

- `python -m pytest common/cerberus_description/sensors/tests/test_arm_camera_config.py
  common/cerberus_description/sensors/tests/test_camera_proof.py
  common/cerberus_worlds/arena_assets/tests/test_go2_arx5_embodiment.py
  scripts/tests/test_arena_mimic_go2_arx5.py docs/arena_spike/q5/tests/test_cam_box_session.py -q -rs`
  -> **132 passed, 1 skipped** (skip: `test_object_grasped_by_gripper_with_fakes` via
  `pytest.importorskip("torch")`, torch not installed in the MAIN pixi env; no failure). Ignored test
  data/arx-model paths symlinked from MAIN for the URDF/STL tests; no tracked files added.
- `python -m pytest common/cerberus_description/sensors/tests/
  policy/manipulation/go2_arx5_stack/tests/test_waypoints.py -q` -> **95 passed, 7 skipped**.
- Focused camera tests (`-k "mesh or none_mode or resolution_override or xyzw"`) -> **8 passed**, including the
  link5/link6 STL ray test.
- `python -m ruff check` on all changed/new Python files (camera config/tests, camera proof, embodiment/tests,
  arena_mimic script/tests, q5 helpers, waypoints) -> **All checks passed**.
- Secret scan of `git diff main...s17-cam`: no key/token/.env values (only a shell script referencing
  `$MAIN/.env` by path). No GRScenes/USD/MP4/`.npy` files in the branch diff; two proof PNGs only (F8).
