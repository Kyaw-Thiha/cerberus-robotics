# Q4 trace schema (`trace.jsonl`) — owner q4ctrl

One JSON object per **control step** (one `env.step`, or one `q4_run.py` rigid substep block), appended one per line.
The file is a **superset** of the Q3 recorder trace, so `docs/arena_spike/q3/q3_arena_driver.py::parse_trace` and
`docs/arena_spike/q3/verdicts.py` parse it unchanged (CONTRACT 3.4).

Sources of truth for the existing keys: `scripts/arena_mimic_go2_arx5.py:1075-1103` (`_trace_row`), the recorder's
per-step `extra` block at `scripts/arena_mimic_go2_arx5.py:1269-1363`, and the Q3 probe merge at
`docs/arena_spike/q3/q3_arena_run.py:471-479`. Key list verified against a real Q3 file:
`~/cerberus-results/q3_e/E4/trace.jsonl` carries exactly the 19 keys listed in groups A and B (checked 2026-12-07).

## Frames and units (read this before using a key)

* **World** = the USD stage world frame. **Env-local** = world minus `env.scene.env_origins` (`scripts/arena_mimic_go2_arx5.py:803-809`).
  For env 0 the origins are zero, so the two coincide numerically; the schema still names the frame per key.
* **Base frame** = the Go2 `base` body frame. FK/IK in `q4_kin.py` is computed in this frame. The arm mount is the
  fixed `arm_mount_joint` at `(0, 0, 0.07)` in that frame (`data/assets/go2_arx5/go2_arx5.urdf`, `arm_mount_joint`),
  and the robot root sits at `ROBOT_BASE_POS = (0, 0, 0.335)` (`policy/manipulation/go2_arx5_stack/layout.py:36`).
* Quaternions are **(x, y, z, w)**, Lab 3.0 convention (`scripts/arena_mimic_go2_arx5.py:1062-1073`). The Q3 file
  `q3_arena_driver.py:66-79` documents that the `*_wxyz`-named older keys always held xyzw values.
* Times: one row = `control_dt = sim.dt * decimation` = `0.01 * 5` = **0.05 s** for the committed config
  (`policy/manipulation/go2_arx5_stack/env_cfg.py:341-345`); `q3_arena_driver.parse_trace` defaults to the same 0.05.

## A. Base keys (exist today; meaning must not change)

| key | type / unit | frame | meaning | written at |
|---|---|---|---|---|
| `attempt` | int | — | attempt index (0-based, in-process resets) | `arena_mimic_go2_arx5.py:1389` |
| `step` | int | — | 1-based control step inside the attempt; **must restart at 1 for each attempt** (it is how `parse_trace` splits attempts) | `:1353` / `:1091` |
| `phase` | str | — | state-machine phase for the step (see §D) | `:1354` |
| `finger_m` | [float, float], m | joint space | joint7, joint8 positions (per-finger slide, 0 = closed, 0.044 = open) | `:1093` |
| `eef_z` | float, m | env-local | TCP (`eef_link`) height; the **rise** metric is its change over the close | `:1094`, `:1356` |
| `pick_z` | float, m | world | pick-object centre height | `:1095`, `:1357` |
| `pick_xy` | [float, float], m | world | pick-object centre x, y | `:1096`, `:1358` |
| `success` | bool | — | task success term at that step | `:1097` |
| `pad_w` | [[x,y,z],[x,y,z]], m | world | `link7`, `link8` body origins (NOT the pad faces; `parse_trace` adds `PAD_FACE_OFFSET_M = 0.0636` along the approach axis) | `:1098`, `:1359` |
| `pad_q_xyzw` | [[4],[4]] | world | `link7`, `link8` body orientations | `:1099` |
| `eef_quat_xyzw` | [4] | env-local | TCP orientation | `:1100`, `:1362` |

## B. Q3 keys (exist today on the Arena path; meaning must not change)

| key | type / unit | meaning | written at |
|---|---|---|---|
| `finger_vel_m_s` | [float, float] | joint7/joint8 velocity | `arena_mimic_go2_arx5.py:1289-1292` |
| `finger_applied_effort_nm` | [float, float] | torque the drive applies (prismatic joints: reported in the joint's effort unit, N) | `:1294-1298` |
| `finger_effort_limit_nm` | [float, float] | the same joint's effort limit (50 N) | `:1296-1299` |
| `pad_cube_geometry` | dict or str | pad-vs-cube arithmetic from body poses (`common/cerberus_compat/contact_geometry.py`) | `:1306-1321` |
| `pad_cube_force_matrix_n` | nested list or absent | contact sensor force matrix magnitudes | `:1323-1326` |
| `pad_cube_net_force_n` | list or absent | contact sensor net force magnitudes | `:1327-1329` |
| `contact` | str (only on failure) | why the sensor read failed | `:1331-1332` |
| `arm_joint_tracking_err_rad` | {"per_joint_rad": [6], "max_abs_rad": float} | `joint_pos - joint_pos_target` for joint1..joint6 | `q3_arena_run.py:471-479` via `:326-340` |
| `pad_cube_contacts` | dict | raw PhysX pad↔cube contacts: `{available, total, pairs:[{pad, count, normals_w, force_n}], ...}` | `q3_arena_run.py:471-479`, `q3_contacts.py` |
| `cube_net_force_w` | dict | cube net contact force (vector + magnitude) | `q3_arena_run.py:471-479` |
| `control_step` | int | the probe's own global counter (does not reset per attempt) | `q3_arena_run.py:471-479` |

The `pad_cube_*` keys are absent on runs where the cube's PhysX view has no contact-report API (the E5B bug, PLAN C5).

## C. Q4 additions (additive only; absent keys must be ignored by old parsers)

| key | type / unit | written in | meaning |
|---|---|---|---|
| `procedure` | str | both | `"pick_pipeline"` or `"rung1_rigid"` |
| `variant` | str | both | the ladder variant name (`G0`..`G8`, `K0`..`K3`, `R3_*`, `ACCEPT10`, `REF_LAB`) |
| `hold_mode` | str | both | `as_run` / `zero_delta` / `closed_loop` in force for this step |
| `arm_action_pos` | [3], m | pick_pipeline | the raw position part of the action sent to `env.step` (= target − eef, clipped) |
| `arm_action_rot` | [3], rad (axis-angle) | pick_pipeline | the raw rotation part of the action |
| `arm_action_norm_pos` / `_rot` | float | pick_pipeline | norms of the two above |
| `target_pose` | [3], m | both | the pose the servo is aiming at this step (env-local). In `closed_loop` LIFT this is the *ramped* target |
| `gripper_action` | float | pick_pipeline | +1 open, −1 close (`GRIPPER_ACTION_*`) |
| `finger_target_m` | [float, float], m | both | joint7/joint8 **position targets** read back from the articulation (`data.joint_pos_target`) |
| `command_delta` | [3], m | both | the pose delta this step will command (`ik_scale * action`, or the rigid-mode target minus the previous target) |
| `cube_quat_xyzw` | [4] | both | live pick-object orientation (needed for the close-axis alignment check; `pick_xy`/`pick_z` already carry position) |
| `pad_mid_w` | [3], m, world | both | midpoint of `link7`/`link8` body origins (redundant with `pad_w`, written for the rung-1 offset vector) |
| `pad_cube_offset` | [3], m | rung1_rigid | cube centre minus the **pad-face** midpoint (`mid(link7,link8) + 0.0636 m` along the approach axis — the `parse_trace` convention, `q3_arena_driver.py:44,169-184`), world, written on the first close row only (PLAN rung 1 wants it within 8 mm along the closing axis; the projections are in `report.json`) |
| `lift_target_z` | float, m | both | the lift command target z (env-local). `lift_speed_scale` shrinks the per-step command limit **during LIFT only, for every hold mode** (review M4: `closed_loop` additionally ramps the target itself; `as_run`/`zero_delta` keep the static endpoint but move no faster than `15 mm x scale` per step, so rung 3's half-speed lift is real for all three; scale 1.0 is byte-identical) |
| `phase_elapsed_s` | float, s | both | time since the current phase started |
| `subphase` | str | rung1_rigid | `"ramp"` / `"top"` during the lift, `""` elsewhere |
| `ik_error_m` | float, m | rung1_rigid | residual FK position error of the solved joint target at this step |
| `arm_joint_tracking_source` | str | pick_pipeline | `"direct"` when the Q3 contact probe could not be installed and the arm error was read straight from the articulation (review L4) |

A failed still capture is recorded in `report.json` (`attempts[i].stills`, `stills_error`), never as a trace row.

`command_delta` is informational in `pick_pipeline` (the action term re-anchors at `process_actions`, so the effective
delta is `scale * action` from the pose at the start of the step — `isaaclab/envs/mdp/actions/task_space_actions.py:198-208`).

## D. Phases

`pick_pipeline` uses the existing names (`waypoints.py:39-50`): `above_pick`, `descend_pick`, `close`, `lift`,
`above_place`, `descend_place`, `open`, `retreat`, `done`, `failed`.

`rung1_rigid` uses: `settle`, `close`, `hold`, `lift`, `top` (CONTRACT 3.4). **One deviation, logged in `DECISIONS.md`:**
the plan's 1 s at the top is written with `phase="lift"` and `subphase="top"`, not `phase="top"`, because
`parse_trace` (`q3_arena_driver.py:129-130`) only counts `lift`/`above_place` rows when it measures `stable_s`, and
`verdicts.py:131-140` needs `stable_s >= 1.0` for `HELD`. A literal `phase="top"` would make HELD unreachable with the
unchanged parser, which CONTRACT 3.4 requires. `q4reads`/the driver can filter `subphase == "top"` for display.

## E. Writer requirements

* Every attempt starts with `step = 1`; `attempt` increments. Do not write rows after the attempt's last step.
* Write each row immediately (line-buffered append) so a crash keeps the evidence.
* Rounding: the base keys keep the recorder's rounding (`4-5` decimals); additions keep `>= 4` decimals and never
  write `NaN`/`Infinity` (JSON would be invalid).
* A row for a phase must carry the keys that phase is defined by: `close` rows must carry `finger_m`, `pick_xy`,
  `pick_z`, `eef_z`, `pad_w`, `eef_quat_xyzw`; `lift`/`top` rows must carry `pick_z`, `pick_xy`, `pad_w`.
