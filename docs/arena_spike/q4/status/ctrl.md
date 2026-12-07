# q4ctrl status

Updated: 2026-12-08T00:05Z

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
