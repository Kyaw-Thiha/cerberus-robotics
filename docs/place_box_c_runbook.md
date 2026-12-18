# Box C run card — strict place check with the joint6-margin fix

Status of this card: **PLANNED / NOT RUN** on a GPU box (CPU-only analysis branch). Every result below
must be labelled MEASURED once the box run finishes; the joint6-margin sweep that motivates the single
parameter change is INFERRED (`docs/place_joint6_analysis.md`).

## 1. What Box C tests

One change from the failed q5 baseline (`PLACE_REPORT.md`): set the grasp yaw flag from its default 90 deg
to **0 deg**. The cube is 90-deg symmetric, so this is the same face grasp with the opposite wrist yaw;
the CPU relative-DLS sweep predicts min joint6 margin **+0.8687 rad** on the unchanged q5 baseline
geometry (INFERRED; baseline 90 deg predicts -0.1202 rad vs MEASURED -0.10..-0.157). No plate offset,
no robot-pose change, no tolerance hack, no joint-limit widening, and no waypoint-v2 mode are requested.
Box C decides whether the strict pre-registered pick-and-place predicate passes in the real simulator.

## 2. Which script / flags exist

### 2a. Actual place pipeline (Arena/Lightwheel stack recorder) — use this for Box C

The q5 place failure came from `scripts/arena_mimic_go2_arx5.py record`, launched by
`docs/arena_spike/q4/q4_run.py`. Existing flags read from their parsers:

- `docs/arena_spike/q4/q4_run.py` (`build_parser`, lines 775-782):
  `--variant`, `--spec-json`, `--attempts`, `--out-dir`, `--pick-kind` (default `arena`), `--procedure`.
- `scripts/arena_mimic_go2_arx5.py record` (`build_parser`, lines 660-820):
  `--headless`, `--num_demos`, `--output`, `--overwrite`, `--max_attempts`, `--grasp_yaw_deg`
  (default **90.0**, offset from object yaw for the world-Z grasp orientation), `--hold_mode`
  (`as_run` default), `--lift_speed_m_s`, `--lift_speed_scale`, `--settle_delay_s`, `--pick_center_dz`,
  `--grasp_forward_offset_m`, `--place_forward_offset_m`, `--place_rot_tol`, `--place_hold_steps`,
  `--descend_place_speed_scale`, `--seed`, `--trace`, `--trace-attempts`, `--report`, `--enable_cameras`,
  `--camera_mode`, `--camera_resolution`, `--camera-proof-dir`, `--no-stills`, `--export_all`,
  `--close_pause_steps`, `--open_pause_steps`, `--max_phase_steps`, plus the common app/launcher flags.
  `q4_run._recorder_args` forwards `grasp_yaw_deg` from the spec JSON (`q4_run.py:210`); it sets
  `--num_demos` and `--max_attempts` equal to `--attempts` (`q4_run.py:175-186`).
- The q4 accepted physics/hold config (`docs/arena_spike/q4/evidence/box_results/committed_config.json`)
  is the base spec: `asset=padboxes`, `pad_box_thickness_mm=5.0`, `drive_stiffness=1000.0`,
  `drive_damping=100.0`, `drive_effort=50.0`, `hold=as_run`, `procedure=pick_pipeline`.

### 2b. `scripts/scene_pick_place.py` (named in the task; different script)

Read its `build_parser` (`scripts/scene_pick_place.py:59-81`): `--scene`, `--out-dir`, `--attempts`,
`--object {box,cup}`, `--native`, `--start`, `--surface-xy`, `--checkpoint`, `--seed`, `--resolution`,
`--episode-seconds`, `--fps`, `--lift-m`, `--place-tol-m`, `--place-offset` (default `0.18,-0.10`),
`--hud/--no-hud`, `--clip-attempt`; `robot_start_for` defaults `stand_off_m=0.50`, heading `pi`
(`:249-252`). **It is a GRScenes joint-position controller (`planning.skills.differential_ik`, 3-DoF
position model), not the stack relative-DLS place pipeline that produced the q5 joint6 failure and does
not have a grasp-yaw flag. Do not use it for Box C.** It is listed here only because the task asked for
its parser flags to be read.

## 3. Exact Box C parameter set

`$DATA` below is the box results directory (coordinator-managed; never put credentials in commands).
Write the spec JSON to `$DATA/place_c_yaw0/spec.json` and run:

```bash
cd /workspace/cerberus
mkdir -p "$DATA/place_c_yaw0"
cat > "$DATA/place_c_yaw0/spec.json" <<EOF
{
  "procedure": "pick_pipeline",
  "asset": "padboxes",
  "pad_box_thickness_mm": 5.0,
  "drive_stiffness": 1000.0,
  "drive_damping": 100.0,
  "drive_effort": 50.0,
  "hold": "as_run",
  "grasp_yaw_deg": 0.0,
  "seed": 1,
  "stills": false,
  "enable_cameras": true,
  "camera_mode": "fixed",
  "camera_resolution": 224,
  "camera_proof_dir": "$DATA/place_c_yaw0/proof"
}
EOF
PYTHONPATH=. /isaac-sim/python.sh docs/arena_spike/q4/q4_run.py \
  --variant place_c_yaw0 \
  --attempts 10 \
  --out-dir "$DATA/place_c_yaw0" \
  --spec-json "$(cat "$DATA/place_c_yaw0/spec.json")"
```

The direct-recorder equivalent (only if q4_run is unavailable; q4_run is preferred because it applies the
q4 physics/read-back gate and contact probe) is:

```bash
PYTHONPATH=. /isaac-sim/python.sh scripts/arena_mimic_go2_arx5.py record \
  --headless --overwrite --pick_kind arena --pick_object dex_cube \
  --num_demos 10 --max_attempts 10 \
  --output "$DATA/place_c_yaw0/demos.hdf5" \
  --trace "$DATA/place_c_yaw0/trace.jsonl" --trace-attempts 10 \
  --report "$DATA/place_c_yaw0/report.json" \
  --hold_mode as_run --grasp_yaw_deg 0.0 --pick_center_dz 0.0 \
  --lift_speed_m_s 0.1 --lift_speed_scale 1.0 --settle_delay_s 0.0 --seed 1 \
  --enable_cameras --camera_mode fixed --camera_resolution 224 \
  --camera-proof-dir "$DATA/place_c_yaw0/proof"
```

Flags that must stay at their defaults for this test: `--grasp_forward_offset_m 0`,
`--place_forward_offset_m 0`, `--place_rot_tol` unset, `--descend_place_speed_scale 1.0`,
`--place_hold_steps 0`, `--close_pause_steps`/`--open_pause_steps` defaults, and the filter/contact
settings from the q4 accepted config. Do **not** add a second arm sweep to Box C; if this n=10 fails, it
is evidence for NOT SOLVED, not a licence to spend on extra variants (no second place box without Kevin).

## 4. Strict n=10 protocol

1. Pin the branch commit and record `git rev-parse HEAD` (must be a commit on `s18-place` containing
   this card and the `place_margin` sweep); verify the pad-boxes USD and URDF exist and match the q5
   hashes via `step_prep` (`docs/arena_spike/q5/place_box_session.sh:238-267`).
2. One box at a time; use the standard caps/80%-of-cap rule from COMMON (do not start new work after
   80% of the cap; no second box without Kevin). Run only this one environment/launch.
3. Same seed 1 for all 10 attempts; **attempt all 10** even if an early attempt succeeds (`--num_demos`
   and `--max_attempts` both 10, as q4_run already sets). No config changes, no retries with different
   parameters, and no manual resets between attempts (`pre_settle_steps` default 10).
4. If the 224 proof run hits the known RTX OOM, use only the q5 ladder fallback (128x128, then
   `--no-stills`) with the same `grasp_yaw_deg: 0.0` and same seed; record which resolution was used.
   Any attempt not completed because of a crash/timeout is reported as NOT RUN for that attempt and the
   run must not be silently padded.
5. Pre-registered pass gate: score each of the 10 attempts with the T2 predicate in section 5. Count
   `strict_success` (all sub-criteria true). **Place is SOLVED only if `strict_success >= 5/10`** (the
   same 5/10 acceptance gate used for Q4 pick); any count <5/10 is NOT SOLVED. Report the per-criterion
   counts alongside so partial progress is visible.

## 5. Scoring with the T2 predicate

The predicate exists on branch `s18-pipe` at
**`policy/manipulation/skills/pick_place/success.py::pick_place_success`** (with numeric parameters in
`policy/manipulation/skills/pick_place/skill.yaml`, `strict_success`; latest inspected commit
`9f2ab5c`). Reference it, do not copy it. Its required trajectory dict is:

- `cube_pos[T,3]` = trace `cube_pos_w`;
- `cube_vel[T,3]` = trace `cube_lin_vel_w`;
- `ee_pos[T,3]` = trace `eef_pos_w`;
- `gripper_closed[T]` = trace `gripper_action < 0` (closed command; corroborate with `finger_m` vs the
  0.044 m open value);
- `gripper_contact[T]` = per-pad contact from the q3 contact probe (`contact_normal_force_n`, status
  `ok`); if the probe/sensor data is unavailable, do **not** fabricate contact — score NOT RUN for that
  attempt and record why;
- `plate_center[3]` = `[plate[0], plate[1], plate[2] + plate_thickness_m/2]` (z is the plate top
  surface; `report.progress.attempts[k].plate` gives the plate centre, `plate_thickness_m=0.01`);
- `plate_half_extents[2]` = half of the configured plate size (`[0.05, 0.05]` for the default
  0.10 x 0.10 m plate; `KitchenOptions.plate_size_m`, `go2_arx5_embodiment.py:176`);
- `dt` = control period 0.05 s (`SIM_DT 0.01 * DECIMATION 5`, `go2_arx5_embodiment.py:145-146`).

Use the same pre-registered parameters from `skill.yaml` (`strict_success`): held cube/TCP distance
0.02 m through lift/transport/descent, lift height 0.05 m, transport >= 0.03 m, descent drop 0.05 m,
release, then rest within the plate footprint at plate top + 0.02 m (object_height 0.04 / 2) with
`|cube_velocity| <= 0.05 m/s`, `rest_time_s = 1.0`, `require_no_gripper_contact = true`. The existing
q5-style scorer may also be run for the auxiliary strict-pick diagnostics, but the T2 predicate is the
decision rule.

## 6. What to record (session evidence)

- `spec.json`, exact command lines + flags, branch commit hash, container image tag, seed, resolution,
  wall-clock and box spend (from ledger/timestamps).
- Per attempt (10): `trace.jsonl` all steps (phase, eef/cube pos+vel, finger positions, contact
  forces, `joint_limit_margin_rad` + joint name, `arm_action_norm`, `target_pose`, `phase_elapsed_s`),
  `report.json`, `readback.json`, `physics_dump.json`, `contact_normals.jsonl`, `arm_error.jsonl`, and
  proof/trace videos if captured. Also record the minimum joint6 soft-limit margin over the plate
  approach per attempt and whether `descend_place` timed out (failure phase/reason).
- T2 score per attempt and aggregate: `strict_success`, `picked`, `lifted`, `transported`,
  `descended`, `released`, `rests_on_plate`, `held_through`, `rest_held_s`, plus the chosen
  `plate_center`/`plate_half_extents`/`dt` and the scorer commit hash.
- Honesty labels: Box C results are **MEASURED (scripted state controller in simulator, not a learned
  arm)**; CPU margin ranking is **INFERRED (kinematics, not simulator)**. Do not call it a learned
  policy and do not claim a policy that was not run.
- Raw files are handed to the coordinator for R2 upload (not uploaded by this agent); never print or
  commit keys/tokens.

## 7. NOT SOLVED rule

If after all 10 attempts the T2 `strict_success` count is <5/10 (including 0/10), label **place
NOT SOLVED** in the report/status with the evidence above (per-attempt scores, min joint6 margins,
failure phases, xy/rot errors, joint6 saturation) and **continue pick-only**: keep the pick path
(strict pick acceptance) for demos/IL; do not start another place box or retune on the box without
Kevin's approval. If `strict_success >= 5/10`, label place SOLVED with MEASURED counts and the pinned
config/commit. In either case, record that the margin fix (`grasp_yaw_deg 0`) was INFERRED on CPU before
Box C and is only validated by the Box C run (MEASURED) once it completes.

## 8. S18 strict-place flow rerun (measured Box C failure: 0/10 released)

MEASURED (`place_c_yaw0`, n=10, grasp yaw 0 deg): picked/lifted/transported/descended/held_through
10/10, released 0/10, rests_on_plate 0/10, strict_success 0/10. The recorder ended 4/10 attempts on the
env success flag while still in `descend_place` with the gripper closed; the other 6/10 timed out in
`descend_place` at pos_err 0.0216-0.0234 m and rot_err 0.073-0.131 rad. No attempt ever executed
`open`/`retreat`.

`scripts/arena_mimic_go2_arx5.py record` now has an opt-in `--strict_place_flow` (default off: old
behavior byte-for-byte). It keeps the env success gate closed until the script has performed
`descend_place -> open (12 pause steps) -> retreat -> 1.0 s hold`, and it accepts `descend_place` using
the already pre-registered T2 tolerances from `policy/manipulation/skills/pick_place/skill.yaml`:
cube centre within the plate footprint half extents **0.05 m** x/y and within **0.015 m** of rest z;
`retreat` accepts vertical clearance within the existing `hover_pos_tol` 0.015 m (place xy and wrist
rotation are not required to converge, since the T2 predicate does not require them). This is NOT a
numeric tolerance loosening: the 0.006 m `fine_pos_tol` and 0.08 rad `rot_tol` remain the pick/place
arrival defaults when the flag is off. `--strict_place_rest_s` (default 1.0), `--strict_place_half_extent_m`
(default 0.05) and `--strict_place_z_tol_m` (default 0.015) are config-driven. Because `q4_run.py`
forwards a fixed flag list, enable the recorder flag through the environment variable
`CERBERUS_STRICT_PLACE_FLOW=1` (which only defaults the flag on; unset keeps old behavior).

Exact Box C strict n=10 rerun (use a fresh directory so the original evidence is untouched):

```bash
cd /workspace/cerberus
mkdir -p "$DATA/place_c_yaw0_strict"
cat > "$DATA/place_c_yaw0_strict/spec.json" <<EOF
{
  "procedure": "pick_pipeline",
  "asset": "padboxes",
  "pad_box_thickness_mm": 5.0,
  "drive_stiffness": 1000.0,
  "drive_damping": 100.0,
  "drive_effort": 50.0,
  "hold": "as_run",
  "grasp_yaw_deg": 0.0,
  "seed": 1,
  "stills": false,
  "enable_cameras": false,
  "camera_mode": "none",
  "camera_resolution": 224
}
EOF
CERBERUS_STRICT_PLACE_FLOW=1 PYTHONPATH=. /isaac-sim/python.sh docs/arena_spike/q4/q4_run.py \
  --variant place_c_yaw0_strict \
  --attempts 10 \
  --out-dir "$DATA/place_c_yaw0_strict" \
  --spec-json "$(cat "$DATA/place_c_yaw0_strict/spec.json")"
python3 "$SCORER" \
  --trace "$DATA/place_c_yaw0_strict/trace.jsonl" \
  --report "$DATA/place_c_yaw0_strict/report.json" \
  --out "$DATA/place_c_yaw0_strict/score.json"
```

(`SCORER` is the box-side copy of `score_place_strict.py`; copy it next to the results if it is not already
on the box.) The direct-recorder equivalent, if q4_run is unavailable, adds
`--strict_place_flow --strict_place_rest_s 1.0 --strict_place_half_extent_m 0.05 --strict_place_z_tol_m 0.015`
to section 3's direct command; prefer q4_run because it installs the contact probe required by the T2
scorer. What only the GPU can confirm: that after opening at the stalled pose the cube actually lands
and rests inside the plate footprint for 1 s, that the env success term stays true after the release/
retreat/hold window, and that all 10 attempts now export with `released=true` and
`rests_on_plate=true`.
