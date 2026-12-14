# q4ctrl status

Updated: 2026-12-08T03:00Z

Owner of: `Q4/TRACE_SCHEMA.md`, `Q4/q4_run.py`, `Q4/q4_rigid.py`, `Q4/q4_hold.py`, `Q4/q4_kin.py`, `Q4/q4_trace.py`,
`Q4/tests/test_ctrl_*.py`, this file. Shared edits (logged in `SHARED_CHANGES.md`): `waypoints.py`,
`scripts/arena_mimic_go2_arx5.py`.

## Done

- **`Q4/TRACE_SCHEMA.md`** — every existing trace key with file:line, frame and unit (verified against
  `~/cerberus-results/q3_e/E4/trace.jsonl`: exactly the 19 keys of §A/§B), the Q4 additions (§C), and both procedures'
  phase names (§D). Documented deviation: the plan's 1 s `top` hold is written as `phase="lift"` + `subphase="top"`
  because `q3_arena_driver.parse_trace` only counts `lift`/`above_place` rows for `stable_s` and `verdicts.HELD`
  needs `stable_s >= 1.0` (logged in `DECISIONS.md`).
- **Hold modes (PLAN C1)** — `waypoints.py`: `hold_mode` (`as_run` default = byte-identical to pre-Q4),
  `zero_delta` (literal zero pose command in CLOSE/LIFT), `closed_loop` (`closed_loop_action`: delta = clip(err, 15 mm),
  action = delta / ik_scale), plus `lift_speed_m_s` (0.10), `lift_speed_scale`, `settle_delay_s`, `control_dt`,
  `command_target` and `phase_elapsed_s`. Existing `policy/manipulation/go2_arx5_stack` tests still pass (39).
  `Q4/q4_hold.py` is the CPU plant the tests use plus the closed-form steady state (as_run 2F/K, closed_loop F/K,
  zero_delta drift F/K per step; `d >= limit` means no fixed point and the drift is `d - limit`).
- **Kinematics (`Q4/q4_kin.py`)** — URDF FK (base frame), geometric Jacobian, Lab-formula DLS IK (`lambda_val=0.01`),
  lift trajectory. MEASURED cross-check on the laptop: FK at q=0 gives `(0.2479, -0.0005, 0.2265)` in the base frame;
  with the robot root at z 0.335 that is z 0.5615, the E4 trace's first `eef_z`. Jacobian vs finite differences 2e-7.
  The runner re-checks FK against the live TCP on the box (2 mm) at reset AND at the settled grasp pose and refuses
  (exit 3, `report.json.not_run`) on a mismatch.
- **Rung-1 rigid procedure (`Q4/q4_rigid.py`)** — absolute joint targets, no action manager (the substep loop of
  `manager_based_rl_env.py:205-229` with our own target writer), settle → FK gate → close (step or ramp) → hold →
  lift (solved once, replayed) → top (1 s). The arm is placed on the cube (`cube_start="pad_midpoint"`, closing axis
  snapped to the cube's faces); the cube is never teleported. Traces, `arm_error.jsonl` and `contact_normals.jsonl`
  are written per control step through `q4_trace.py`; stills fire at `pregrasp`/`close_end`/`lift_top`.
- **Runner (`Q4/q4_run.py`)** — CONTRACT 3.3 CLI, both procedures, artefact names fixed, the q4phys read-back gate
  before the first trial, exit codes 0/3/4. `pick_pipeline` wraps the recorder exactly as `q3_arena_run.py` does
  (patched `_compose_env` + `gym.make`, its `STATE`/`install_step_probe`/`physics_dump` seam) and adds the Q4 trace
  extras, `arm_error.jsonl`, and stills at the phase boundaries. `ik_mode=absolute` and `mount_z_m != 0.07` are
  documented NOT SUPPORTED (exit 3, reason in `readback.json`); `mount_z_m=0.07` is accepted (the baked value).
- Tests: `python3 -m pytest docs/arena_spike/q4/tests/test_ctrl_*.py -q` → **57 passed**
  (`test_ctrl_kin.py` 15, `test_ctrl_hold.py` 14, `test_ctrl_rigid.py` 14, `test_ctrl_run.py` 14).
  `ruff check docs/arena_spike/q4/q4_*.py docs/arena_spike/q4/tests/test_ctrl_*.py` → clean.

## Review fixes (`review/review_ctrlphys.md`, `review/review_driver.md` H5)

| item | fix | test |
|---|---|---|
| **C1** lists into Lab joint writes | `q4_rigid.make_write_batch`: `torch.tensor([values], dtype=torch.float32, device=env.device)`; used by `_set_targets`, `write_joint_position_to_sim_index`, `write_joint_velocity_to_sim_index`; `report.write_kind` says which path ran | `test_ctrl_rigid::test_joint_writes_are_float32_tensors_on_the_env_device` (stub torch: dtype/device/shape (1,8)/(1,20)), `::test_make_write_batch_values_and_fallback` |
| **H2** planned from the spawn pose | `PRE_SETTLE_STEPS = 10` physics steps with the arm held at its reset targets BEFORE reading the cube pose (the recorder's `--pre_settle_steps`); `pre_settle_steps` spec key; offset gate now on the approach axis as well as the closing axis (8 mm each) and a refusal status `offset_out_of_tolerance` | `::test_plans_from_the_settled_cube_pose`, `::test_offset_gate_covers_the_approach_axis` |
| **H4** empty trace looked fresh | `TraceWriter` creates `trace.jsonl` on the first row only | `::test_trace_file_appears_only_with_the_first_row`, `::test_fk_mismatch_refuses_to_run` |
| **M1** rigid path unseeded | `seed_random_and_torch(seed)` in `_build_env_rigid` (random + torch, the recorder's `--seed`) | `test_ctrl_run::test_seed_random_and_torch_seeds_both` |
| **M2** crash lost the report | `RigidRunner.run` returns `status="error"` + `traceback` instead of re-raising; `report.json` carries `attempts_requested`/`attempts_done` so a partial trace is detectable | `test_ctrl_rigid::test_a_crash_inside_an_attempt_returns_the_report`, `test_ctrl_run::test_run_rigid_keeps_the_report_when_an_attempt_crashes`, `::test_report_carries_attempts_requested` |
| **M3** one rig per attempt | `q4_run.SharedStills`: one `StillsRecorder` per run, `.attempt` swapped per attempt; pick path patches `_make_capture_rig` to a no-op when the launch is stills-only | `test_ctrl_run::test_shared_stills_builds_one_recorder_for_the_whole_run` |
| **M4** lift scale inert for as_run | `limit_scale` on `relative_ik_action`/`closed_loop_action`, applied during LIFT only for every mode (1.0 byte-identical) | `test_ctrl_hold::test_lift_speed_scale_slows_the_command_limit_for_as_run_too`, `::test_lift_speed_scale_does_not_touch_the_close_phase`, `::test_zero_delta_stays_zero_at_half_speed` |
| **M5** env vars after the import | both build paths set `CERBERUS_GO2_ARX5_USD`/`CERBERUS_FUSED_USD` before `import scripts.arena_mimic_go2_arx5`; cfg-level override kept | `test_ctrl_run::test_usd_env_vars_are_set_before_the_recorder_import[run_pick|_build_env_rigid]` |
| **M6** missing URDF/asset = exit 4 | `unsupported_reason` checks `q4_kin.DEFAULT_URDF` (rung 1) and `q4_physics.asset_for(spec)` before any Kit launch → exit 3 with the path | `::test_missing_urdf_is_exit_3_not_run`, `::test_missing_asset_is_exit_3_not_run`, `::test_an_unknown_asset_key_is_exit_2` |
| **L1** no mirrored-yaw retry | `plan_grasp` retries `-grasp_yaw_deg` on non-convergence and reports `mirrored` | `test_ctrl_rigid::test_plan_grasp_retries_the_mirrored_yaw_when_plus90_fails`, `::test_first_lift_command_for_a_y_negative_cube_is_reachable` |
| **L3** unguarded read-back in run_rigid | same try/except as the pick path → failed gate, exit 3, `readback.json` | `test_ctrl_run::test_exit_3_when_the_readback_observer_raises` |
| **L4** empty arm_error.jsonl without the probe | `arm_tracking_from_env` direct read for every row; probe/dump/capture failures go into `report.json.metrics.q4` (via a `_write_report` wrapper) | `test_ctrl_run::test_arm_tracking_from_env_reads_the_articulation_directly` |
| **L5** malformed spec was exit 3 | `BAD SPEC:` → exit 2 (`exit_code_for`) | `::test_a_malformed_hold_is_exit_2` |
| **H5** video keys | see the capture block below | `test_ctrl_run::test_capture_keys_reach_the_recorder`, `::test_video_factory_only_when_capture_is_requested`, `::test_run_rigid_wires_the_video_factory_into_the_runner`, `test_ctrl_rigid::test_video_frames_are_added_every_n_steps_and_the_writer_is_closed`, `::test_a_raising_camera_never_costs_the_trial` |

Review items **not** fixed here because they belong to q4phys: H1 (solver read-back reads `arts[0]`, possibly the
kitchen door), H3 (`PhysxCollisionCfg` fallback changes scope), L2 (engine material check), L6 (fake pad geometry),
L7 (1.0 s float accumulation). My code does not depend on their internals; the `_readback_doc` call sits behind the
same gate either way.

## Second-pass review fixes (`review/review_ctrlphys.md` "Second pass")

| item | fix | test (mutation-checked) |
|---|---|---|
| **N1** no render before capture | `_record_frame` calls `env.sim.render()` before the frame, like every proven capture site | `test_ctrl_rigid::test_video_frames_are_added_every_n_steps_and_the_writer_is_closed` (asserts the render/capture order); deleting the render call turns it red |
| **N2** writer unclosed on a crash | `run_attempt` is a thin wrapper with a `finally: self._finish_video(None)` (close only, no record) | `::test_a_crash_closes_the_video_writer`; replacing the finally with `pass` turns it red |
| **N3** fixes tested only at the helper | call-site tests: the rigid build must call `seed_random_and_torch`; the pick path must fill `arm_error.jsonl` from `arm_tracking_from_env` when the probe leaves no sample. Both run the **real** `_build_env_rigid`/`run_pick` against fake modules (`sys.modules` injection), so deleting either line is red | `test_ctrl_run::test_rigid_build_calls_seed_random_and_torch`, `::test_pick_path_wires_the_arm_error_fallback_stills_and_diagnostics` |
| **N4** multi-attempt video stills collide | `attempt_video_class()`: `StillsVideo` whose `close()` renames `still_NNN.png` to `still_XX_NNN.png` (attempt parsed from `attempt_XX.mp4`); used by both procedures | `test_ctrl_run::test_attempt_video_prefixes_the_stills_with_the_attempt` |
| **N5** list writes reachable without torch | `run_rigid` refuses (`exit 3`, `readback.json` + `report.json` reason) when `runner.write_kind == "list"` | `test_ctrl_run::test_run_rigid_refuses_when_torch_is_missing` |
| **N6** "FAILED" in stills-only logs | `_make_capture_rig` returns a neutral note and the recorder prints it verbatim (shared edit logged) | `::test_pick_path_wires_the_arm_error_fallback_stills_and_diagnostics` (asserts the note has no `FAILED`) |
| **N7** pre-settle trusted the command buffer | pre-settle writes `[GRIPPER_OPEN_M] * 2` | `test_ctrl_rigid::test_pre_settle_holds_a_known_open_finger_value`; the fake now keeps the command buffer across a reset, so the old code is red |
| **N9** fully refused variant read as "short run" | `report.json` always carries a top-level `status` and `reason` (all-refused, FK abort, crash, read-back failure, build failure) | `::test_a_refused_variant_has_a_top_level_reason`, `::test_all_refused_attempts_put_the_status_in_the_reason` |
| **N10** hard 8 mm gate | `offset_tol_mm` spec key (default 8.0), recorded in `report.json` and `readback.json` | `::test_offset_tolerance_is_a_spec_key` (12 mm passes at 20 mm), `test_ctrl_run::test_rigid_readback_document_records_the_offset_tolerance` |
| **N14** (optional) applied offset not recorded | pick path: `metrics.q4.pick_center_dz` + `pick_center_dz_clamp` ("applied verbatim"); rigid path: `attempt.pick_center_dz` | `::test_pick_path_wires_the_arm_error_fallback_stills_and_diagnostics` |

**For q4driver (N9):** `report.json` now always has a top-level `status` and `reason`, including when every attempt is
refused (`reason` lists the refusal statuses, e.g. `offset_out_of_tolerance on all 2 attempts`) and when the trace is
therefore empty — use it in place of the "short run: 0 of N" text. `readback.json` on a refusal also has `not_run` and
`reason`.

## Capture keys implemented (**for q4driver / q4_video.py**, review H5)

`q4_run.py` now reads these spec keys: `capture_dir` (str), `capture_width` (default 640), `capture_height` (360),
`capture_single` (bool), `capture_every` (default 3), `capture_fps` (default 10).

* `pick_pipeline`: the recorder gets `--capture-dir <capture_dir> --capture-attempts <attempts> --capture-every
  <n> --capture-fps <fps>`, and `rec._make_capture_rig` is patched to `q3_capture.build_rig(env, opts, width=…,
  height=…, single=…)` with `rec._AttemptVideo = q3_capture.StillsVideo` — the same rig and writer `q3_video.py` used.
  Output: `attempt_XX.mp4` per attempt plus `still_NNN.png` (first/middle/last), both directly in `capture_dir`.
* `rung1_rigid`: the same rig is built once per run; a frame every `capture_every` control steps; writes
  `attempt_XX.mp4` + `still_NNN.png` in `capture_dir`; `attempt["video"] = {requested, frames, path, stills, errors}`.
* Cameras are enabled at launch (`AppLauncher(enable_cameras=True)`, keyed off the recorder's `capture_dir`) whenever a
  capture OR stills is requested. With `capture_dir` set, the stills recorder is NOT built: the video writer already
  saves the three PNGs, so there is one camera owner per launch (VRAM).
* A camera exception never fails a trial or changes the exit code; `q4_video.py`'s `capture_supported` /
  `failure_kind` logic then sees "no video" instead of a crash. The three stills for a normal experiment run come from
  `q4_stills` as before, one rig per run.

## Mount z and pick_center_dz (brief item 5)

- **mount_z_m — NOT SUPPORTED except the baked value.** The arm base is the *fixed* joint `arm_mount_joint` at
  `(0, 0, 0.07)` in `data/assets/go2_arx5/go2_arx5.urdf` (joint origin), baked into the fused USD by
  `scripts/convert_go2_arx5_urdf_to_usd.py`; `layout.ARM_BASE_Z = ROBOT_BASE_Z + GO2_ARX5_MOUNT_XYZ[2]`
  (`layout.py:35-37`) repeats it. The robot root sits at `ROBOT_BASE_POS = (0, 0, 0.335)` (`layout.py:36`) with identity
  yaw, which is why FK in the base frame plus 0.335 reproduces the recorded `eef_z` (0.5615 at q=0). PhysX fixed joints
  cannot be re-posed after the stage is built, so `mount_z_m=0.0` needs a rebuilt asset (q4phys). `q4_run` accepts
  `mount_z_m=0.07` (it equals the baked value, recorded in `readback.json`) and refuses anything else with
  `NOT SUPPORTED: mount_z_m` + exit 3, so the driver marks `R3_mount0.0` NOT RUN with the reason instead of running a
  variant that silently did nothing.
- **pick_center_dz — supported.** It shifts the grasp target z (`scripts/arena_mimic_go2_arx5.py:1212` in the pick
  pipeline; `plan_grasp(pick_center_dz=...)` in the rigid path) and is threaded through `q4_run --pick_center_dz`.
  `grasp_z_offset` (a further TCP z offset inside `PickPlaceConfig`) is also passed through when present.

## Attribute chains (for the preflight)

Every one read in `/home/kevin/cerberus-q-scratch/lab/source` (tag v3.0.0):

- `env.cfg.decimation`, `env.cfg.sim.dt` — `manager_based_env.py` (cfg), `manager_based_rl_env.py:215`.
- `env._physics_handles_decimation` — `manager_based_env.py:96,206`; `manager_based_rl_env.py:214`.
- `env._sim_step_counter`, `env.episode_length_buf`, `env.common_step_counter` — `manager_based_rl_env.py:216,228-229`.
- `env.physics_dt`, `env.step_dt` — `manager_based_env.py:260,268`.
- `env.scene.write_data_to_sim()`, `env.scene.update(dt=...)`, `env.scene.env_origins` — `manager_based_rl_env.py:218,224`.
- `env.sim.step(render=False)`, `env.sim.reset()` — `manager_based_rl_env.py:219`; recorder `:1184`.
- `robot.find_joints(names, preserve_order=True)` — `task_space_actions.py:64`.
- `robot.data.body_names`, `body_pos_w`, `body_quat_w`, `joint_pos`, `joint_vel`, `joint_pos_target` —
  `base_articulation.py` data layer (the same fields q3 used, `q3_arena_run.py:326-340`).
- `robot.set_joint_position_target_index(target=..., joint_ids=...)` — `base_articulation.py:1641` (deprecated in 3.x
  but it forwards to `actuators.target_command.set_position_index`, `:1670-1676`; the repo already relies on it,
  `go2_arx5_embodiment.py:441-468`).
- `robot.write_joint_position_to_sim_index(position=..., joint_ids=...)` — `base_articulation.py:997`.
- `robot.write_joint_velocity_to_sim_index(velocity=..., joint_ids=...)` — `base_articulation.py:1051`.
- `robot.data.root_pos_w` (base pose for the base-relative FK) — articulation data layer.
- DiffIK action term semantics (relative mode: `desired = current + scale*action`; DLS `J^T(JJ^T+λ²I)^-1 e`) —
  `task_space_actions.py:198-208,257-264`; `differential_ik.py:254-257`; `differential_ik_cfg.py:98-105`.
- `DifferentialIKController.action_dim` = 7 for absolute pose (`differential_ik.py:82-90`) → `ik_mode=absolute` is
  NOT SUPPORTED with the 7-D action (see `unsupported_reason`).

## Only testable with fakes (watch on the first box run)

- `q4_run.py`'s Isaac build (`_build_env_rigid`, `run_pick`'s `gym.make` gate): COMPILE-CHECKED and read against the
  Lab source, never executed on this laptop (no torch/isaaclab). The rigid *sequence* is executed end to end on a fake
  env, including the real trace writers and `parse_trace`.
- The read-back shim: on the box `q4_physics.install_runtime_physics/observe_physics/verify_physics` run for real; here
  a stand-in is used. If `q4_physics` is missing, `q4_run` falls back to `q3_readback` with a log line.
- Stills: `q4_stills.StillsRecorder` is imported lazily; if it is missing the runs proceed without stills. In
  `pick_pipeline` the cameras are enabled by passing the recorder `--capture-dir ... --capture-attempts 0` (the
  recorder's rig is what flips `AppLauncher(enable_cameras=True)`; 0 attempts means no MP4). **Cost:** with cameras on,
  `env.step` renders every `sim.render_interval` physics steps (`manager_based_rl_env.py:222`), so variants run slower
  than E4. If the cap is at risk the driver can send `stills=false` (spec key, already honoured).
- The 1 s `top` hold is written as `phase="lift"` + `subphase="top"` (see TRACE_SCHEMA §D).

## Not run

- No GPU, no box, no Kit, no Lab. Nothing here has touched a simulator. (CONTRACT 1.4.)
- `pick_pipeline` end-to-end with the Q4 extras in a real trace: the recorder edit is syntax- and lint-checked and the
  extra keys are unit-tested through `q4_trace`, but the recorder cannot be imported here (no torch). First box run
  must confirm `trace.jsonl` carries §C keys and that `parse_trace` still splits attempts.

## Needs from others

- `q4driver`: `readback.json` must contain `ok: true` before you parse a variant; a documented refusal is
  `ok: false` + `not_run: true` + `reason` (exit 3). `report.json` is written as a skeleton first, so it exists even on
  a crash — use the trace for the verdict.
- `q4phys`: `stills` are on by default; if the stills rig OOMs, `StillsRecorder` returns an error dict per label and the
  trial continues (no trace cost). The runner relies on `asset_for/apply/install/observe/verify` exactly as documented
  in CONTRACT 3.2.
- Coordinator: `18905fc` accidentally included `DECISIONS.md` and `SHARED_CHANGES.md` in a commit (append-only files
  are theirs to commit). No content was lost or rewritten; both files keep their lines. I did not revert (no reset
  allowed) — please take ownership of them going forward.

## How to verify

```bash
python3 -m pytest docs/arena_spike/q4/tests/test_ctrl_kin.py docs/arena_spike/q4/tests/test_ctrl_hold.py \
    docs/arena_spike/q4/tests/test_ctrl_rigid.py docs/arena_spike/q4/tests/test_ctrl_run.py -q
ruff check docs/arena_spike/q4/q4_kin.py docs/arena_spike/q4/q4_hold.py docs/arena_spike/q4/q4_rigid.py \
    docs/arena_spike/q4/q4_trace.py docs/arena_spike/q4/q4_run.py docs/arena_spike/q4/tests/test_ctrl_*.py
python3 -m pytest policy/manipulation/go2_arx5_stack -q      # the pre-existing waypoint suite must stay green
```

Box-side dry check of one spec (no Kit needed for the refusal paths):

```bash
python3 docs/arena_spike/q4/q4_run.py --variant R3_mount0.0 --out-dir /tmp/q4x \
    --spec-json '{"procedure":"pick_pipeline","mount_z_m":0.0}'   # -> exit 3, readback.json NOT SUPPORTED
```
