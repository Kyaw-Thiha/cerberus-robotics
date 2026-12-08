# Q4 independent review — Part `ctrlphys` (box-side code)

Reviewer: `q4review` (read-only). Date: 2026-12-08. Branch `s17-q3`, HEAD `ce3f8a9` at review time.
Scope (my brief): `Q4/q4_run.py`, `Q4/q4_rigid.py`, `Q4/q4_hold.py`, `Q4/q4_kin.py`, `Q4/q4_trace.py`,
`Q4/TRACE_SCHEMA.md`, the hold-mode changes in `policy/manipulation/go2_arx5_stack/waypoints.py` and the new flags in
`scripts/arena_mimic_go2_arx5.py`, `Q4/q4_physics.py`, `Q4/q4_readback.py`, `Q4/q4_assets.py`, `Q4/q4_stills.py`, the
`q3_arena_run.py` fix, and their tests. No file outside this review and `status/review.md` was modified.
The `driver` part is a separate pass and is **not** reviewed here (the driver files were being edited during this
review).

Method: source read against Lab 3.0 at `/home/kevin/cerberus-q-scratch/lab/source` (tag `v3.0.0`); the laptop-side
arithmetic recomputed with the reviewed modules themselves (`q4_kin`, `q4_rigid` helpers, a copy of the trace/verdict
path); tests run; five mutations applied to a scratch copy in `/tmp` (never in the repo; all killed).

Labels: **MEASURED** (file:line or a run in this review), **INFERRED** (say from what), **NOT RUN**.

---

## 1. Ranked findings

### CRITICAL

**C1. Rung 1 writes joint targets and joint state as plain Python lists, on APIs Lab declares as
`torch.Tensor | wp.array`; the shape/dtype guard silently skips lists, so nothing catches it here.**
`Q4/q4_rigid.py:314` (`set_joint_position_target_index(target=[values], ...)`), `:321`
(`write_joint_position_to_sim_index(position=[pos], ...)`), `:322` (`write_joint_velocity_to_sim_index(velocity=[[0.0]*n], ...)`).
- Lab 3.0 signature: `base_articulation.py:1641` / `:997` / `:1051`, concrete PhysX impls
  `isaaclab_physx/.../articulation.py:1106`, `:1207`; the value is handed to `wp.launch(..., inputs=[position, ...])`
  (`articulation.py:1150`) and to `actuators.target_command.set_position_index` →
  `actuator_collection.py:826-850` (also `wp.launch(inputs=[value, ...])`).
- **MEASURED (source):** the guard those paths use, `asset_base.py:263-286`, asserts shape/dtype only for `int/float`,
  `wp.array` and `torch.Tensor`; a list falls through **silently**. So a wrong shape would not be caught either.
- **NOT VERIFIED (no warp on the laptop):** whether `wp.launch` coerces a nested Python list to a warp array and, if
  it does, on which device. If it does not (or coerces to the CPU default), the very first rung-1 attempt raises,
  `run_attempt` never returns, `main` writes `status: crash` and exits 4 — rung 1 is lost on the first box launch.
  Every Lab call site in the tree passes tensors (`binary_joint_actions.py:157`, `joint_actions.py:198`,
  `task_space_actions.py:223`, `tests/test_articulation.py:1107`), and no repo code passes a list.
- Why it matters on the box: rung 1's control (G0) is the rung the branch table hangs on; a write-path failure costs
  the ladder's first slot and reads as `build_failed`.
- Smallest fix (owner `q4ctrl`, ~6 lines): build `torch.tensor([...], dtype=torch.float32, device=self.env.device)`
  in `_set_targets` and `_teleport_arm` (or use `common.cerberus_compat.isaac_data.as_tensor`, which the repo already
  uses for reads) and extend `test_ctrl_rigid` to assert the write type. Cost on the laptop: zero.

### HIGH

**H1. The solver read-back checks `arts[0]` — whichever articulation the stage traversal visits first — not the
robot.**
`Q4/q4_readback.py:405-420` (`_find_articulation_prims`), `:536` (`art = arts[0]`), used by `verify` at `:190-207`.
- **MEASURED:** the kitchen background has a door joint (`~/cerberus-results/q3_e/E4/run.log`: `door_joint`,
  `door_handle`, 112 handle matches). A jointed door is an articulation, and the background is spawned before the
  robot, so traversal order plausibly puts the door first. `sim["articulation_prim_count"]` (written at `:527`) will
  say whether the first box run had more than one.
- Two failure modes, both bad: (a) `install_runtime_physics` writes 64/16 on **every** articulation root
  (`q4_physics.py:_articulation_root_prims`, called at `:560-578`), so the gate can read the *door's* prim and pass
  while the robot's PhysX actor was never proved to carry 64/16 — a silent pass on the wrong object; (b) if the door's
  prim is not writable in time, the gate fails and G5, G8 and the six `G8-*` variants that keep G5 (7-8 variants,
  ~20-30 min) are NOT RUN for a reason unrelated to the knob.
- Smallest fix (owner `q4phys`): select the prim whose path contains `/Robot` (and assert exactly one), or record both
  and gate on the robot's.

**H2. Rung 1 plans the grasp from the cube's *spawn* pose, before it has settled, so the pads start ~6 mm above the
cube centre — the plan's "cube at the pad midpoint" is not achieved and nothing gates it.**
`Q4/q4_rigid.py:446` (cube pose read immediately after `_reset()` at `:436`), `:448-455` (`plan_grasp`), `:466`
(settle only *after* the arm is placed), `:484` (the offset vector is computed against the stale `cube_pos`).
- **MEASURED (source):** the pick object is spawned at `top + object_height/2 + PICK_SPAWN_CLEARANCE_M`
  (`common/cerberus_worlds/arena_assets/go2_arx5_embodiment.py:342`, `:169`; defaults 0.30 + 0.04/2 + 0.01 = 0.33) and
  rests at `0.30 + 0.048/2 = 0.324` (E4 `pick_z` = 0.324 in all three attempts). Drop = 6 mm.
- **MEASURED (source):** the pick recorder does exactly the missing step — `--pre_settle_steps` (default 10 zero-action
  steps) before planning (`scripts/arena_mimic_go2_arx5.py:1215-1216`, default at `:145`), which is why E4 planned at 0.324.
- Why it matters: rung 1's whole claim is "the cube is at the pad midpoint, aligned". A 6 mm high pad still contacts
  the cube's side face (the pad box is 18.3 mm tall, `ASSETS.md`), but the contact height, and so the wedge's vertical
  component — the phenomenon under test — is changed, and G0's "not held" would send the ladder to the physics
  variants for a reason the plan did not introduce. The bias is visible in the report
  (`pad_cube_offset.approach_axis_mm`) but not gated (`within_8mm_close_axis` checks only the closing axis).
- Smallest fix (owner `q4ctrl`): run ~10 physics steps with the arm held at its reset targets *before* reading the cube
  pose and planning (the recorder's pre-settle, reused); or plan from the settled pose after `run_phase("settle")` by
  moving step 1 before the plan.

**H3. If the finger-scoped `PhysxCollisionCfg` import fails, G6 silently becomes a whole-robot offset and the gate
still passes.**
`Q4/q4_physics.py:270-307` (fallback at `:300-307`), gate at `Q4/q4_readback.py:104-108` via
`q3_readback.verify` (`q3_readback.py:104-108`), which reads only the pad colliders.
- **MEASURED (source):** the fallback `CollisionPropertiesCfg(contact_offset=0.01, ...)` applies to every collider of
  the un-instanced robot, i.e. it lifts the standing Go2's feet by up to 1 cm and moves the arm base with them. The
  gate checks that the *finger* colliders carry 0.01 and would pass. `applied["collision_offsets"]` records the
  fallback, so it is visible in `physics_dump`/`report.json` — but `verify_physics` does not fail it.
- Why it matters: G6 and G8 then run on a robot whose base height is not the committed one, and every subsequent
  number is measured on a different scene.
- Smallest fix (owner `q4phys`): in `verify`, fail when `spec["contact_offset"]` was requested and any observation
  reports `scope == "all_robot_colliders"` (or gate a foot collider's offset at the baseline).

**H4. A rigid run that crashes after the trace file is created looks like a *successful* launch with an empty trace.**
`Q4/q4_run.py:262` (`TraceWriter(...)` truncates/creates `trace.jsonl` before the first attempt), launcher rule
`docs/arena_spike/q3/q3_launch.py:96-101` (`wrote = … p.is_file() and mtime >= start`) — an empty file written during
the launch counts.
- Consequence: `q3_launch` reports `success: true, rc: 4`; the driver's artefact gate passes; the variant then ends as
  NOT RUN with a reason that hides the crash (`q4_ladder_driver.py:572` treats a zero-trial summary as not_run). No
  retry happens, and the crash's own report is the only trace of it.
- Smallest fix (owner `q4ctrl`): create `trace.jsonl` on the first `write()` (or require >= 1 line in the driver's
  artefact check).

### MEDIUM

**M1. The rigid procedure never seeds `random`/`torch`, while the pick path does.**
`Q4/q4_run.py:295-328` (`_build_env_rigid`) has no seed call; contrast `scripts/arena_mimic_go2_arx5.py:1141-1142`
(`random.seed(args.seed); torch.manual_seed(args.seed)` in `_run_record`). The spawn pose is sampled by Arena's reset
event, so rung 1 gets a different cube pose on every process while rung 2 repeats E4's poses (seed 1). The ranges are
narrow (`PICK_X_RANGE` 0.32-0.36, `PICK_Y_RANGE` 0.06-0.12), so the effect is small, but G0/K0 comparisons and any
rerun are no longer reproducible. Fix: call both seeds in `_build_env_rigid` with the recorder's `--seed` default.

**M2. A crash inside an attempt loses the runner's report, and a partial trace is then read as a trial.**
`Q4/q4_rigid.py:576-604`: the `except BaseException` records the error in `report` and **re-raises** before
`run_rigid` writes it (`Q4/q4_run.py:284-286`); `main` then overwrites `report.json` with a crash stub. The trace holds
the attempts that finished, so `parse_trace` yields fewer trials than `--attempts` and the rung rules see a partial
variant. Fix: write the report in the `finally` (or have `run_rigid` catch and write before returning exit 4) and have
the driver compare `trials` with `attempts_requested`.

**M3. `stills=True` (the default) turns cameras on for the whole pick run, which makes `env.step` render, and builds a
recorder rig that is then unused.**
`Q4/q4_run.py:142-143` (`--capture-dir … --capture-attempts 0`), `scripts/arena_mimic_go2_arx5.py:693`
(`enable_cameras = bool(capture_dir)`), `:1192` (`_make_capture_rig` is built whenever `capture_dir` is set),
Lab `manager_based_rl_env.py:211-223` (`is_rendering` = GUI **or rtx sensors** → render every `render_interval`), and
`Q4/q4_rigid.py:409-415` / `Q4/q4_run.py:432-442` (one `StillsRecorder` — and so one 2-camera rig — per attempt, never
released). Cost is a render every few physics steps for every pick variant plus up to 2 cameras per attempt retained
for the process (10 attempts on ACCEPT10); an RTX OOM is caught (stills must never cost a trial) but the stills are
then lost. Fix: one stills rig per run, and only pass `--capture-dir` when it is really needed to enable cameras.

**M4. `lift_speed_scale` / `lift_speed_m_s` are inert unless the hold mode is `closed_loop`.**
`policy/manipulation/go2_arx5_stack/waypoints.py:_command_target` returns the static waypoint target for `as_run` and
`zero_delta`. So rung 3's `R3_timing` ("lift at half speed") changes nothing if rung 2 adopted `as_run` (K0/K3) — the
variant name would claim a condition it did not apply. `TRACE_SCHEMA.md` §C says the ramp is `closed_loop` only, but
the plan's rung 3 sentence does not carry that condition. Fix: implement the ramp for all modes (move the *target*
along z for every mode) or have the driver skip the half-speed claim when the adopted mode is not `closed_loop`.

**M5. The USD asset environment variables are set *after* the recorder import, so they cannot affect the module-level
cfg the comment says they affect.**
`Q4/q4_run.py:300` then `:304-306` (rigid) and `:336` then `:341-343` (pick), versus `q3_arena_run.py:266-274`, which
sets them *before* importing the recorder after a measured failure ("Control-cycle 1 failure, 2026-12-04"). Correctness
today rests entirely on `apply_physics_overrides` rewriting `spawn.usd_path` (it does, and the gate verifies the loaded
basename), but the code reads as if the env var were the mechanism. Fix: move the two `os.environ` lines above the
`import scripts.arena_mimic_go2_arx5 as rec` (one line of reordering) and keep the cfg-level override.

**M6. A missing URDF or asset is reported as a *build failure* (exit 4), not a documented NOT RUN, and costs a Kit
launch.**
`Q4/q4_rigid.py:226` (`load_chain` inside `RigidRunner.__init__`, i.e. after `_build_env_rigid` has launched Kit);
`Q4/q4_physics.py:_apply_asset` (`:192-210`) does report a missing file, but only the gate consumes it. The handoff
(`BOX_HANDOFF_Q4.md` §2) lists `go2_arx5.urdf` among the gitignored assets to ship, so this is a real first-box risk.
Fix: check `q4_kin.DEFAULT_URDF` and `asset_for(spec)` in `unsupported_reason` (before any Kit launch) and refuse with
exit 3 and the path in `readback.json`.

### LOW

**L1. Latent IK limit with no mirrored-yaw retry (NOT triggered by the current spawn box).**
`Q4/q4_rigid.py:124-160` (`plan_grasp` always uses `grasp_yaw_deg=+90`). **MEASURED (this review, with the reviewed
`q4_kin`)**: for the yawed top-down grasp the +90 solve pins `joint6` at its -1.57 rad limit and returns
non-convergence (rot error 0.13-0.36 rad) for every cube pose with y < 0; the -90 mirror converges with 0 error for
all of them. Over the actual spawn box (`PICK_X_RANGE` × `PICK_Y_RANGE`, z 0.324 and 0.330) all 40 samples converge,
so this does not bite today; it will if the object range widens or the plate/stack task is reused. A non-converged
attempt writes **no trace rows** and, if all three do, `run_rigid` returns exit 4. Fix: on non-convergence, retry with
`grasp_yaw_deg=-90` (a symmetric grasp of the same faces) and test a y < 0 pose.

**L2. The read-back's engine material check compares *every* number returned to the friction value.**
`Q4/q4_readback.py:317-325`: `_flatten_numbers(get_material_properties())` typically carries friction **and**
restitution, so `all(abs(v - want) <= 1e-6)` would fail a correct friction request. Harmless in Lab 3.0 (no
`get_material_properties` exists — MEASURED by grep over the source tree — so the row is informational), but it is a
trap if the getter appears. Fix: read only the friction columns.

**L3. `run_rigid` does not guard `_readback_doc`, while `run_pick` does.**
`Q4/q4_run.py:245` vs `:386-398`. An observer exception (e.g. `_stage()` returning None, `q4_readback.py:585-590`) becomes
exit 4 with no `readback.json`, where the pick path records a failed gate (exit 3). Fix: reuse the pick path's
`try/except` → `{"ok": False, ...}`.

**L4. `arm_error.jsonl` stays empty when the Q3 contact probe cannot be installed.**
`Q4/q4_run.py:276-283` installs the probe; `:444-467` writes `arm_error.jsonl` only when `STATE["sample"]` is non-empty.
CONTRACT 3.3 asks for a row per control step. The recorder already has the arm target and position cheaply available;
fall back to a direct read. (Also: the probe's own failures are only printed, never recorded in `report.json`.)

**L5. `BAD SPEC` is returned as exit 3 / `not_run`, like a legitimate refusal.**
`Q4/q4_run.py:99-104` and `:519`. A driver bug (a misspelled hold mode, an unknown procedure) becomes a variant
"NOT RUN" with a reason, which the branch table is allowed to consume. Consider exit 2 for a malformed spec.

**L6. The fake rung-1 env's pad geometry does not match the measured one.**
`Q4/tests/test_ctrl_rigid.py:112-118` models pad lateral offsets as `±(0.0249 + finger)` (face separation 2×(0.0249+f))
while the measured convention the Q3 verdicts use is separation = `finger7 + finger8` (E4: 0.055 at close end against a
0.048 cube; 0.088 at open, "2+ cm slack per side", `layout.py:72`). Kinematically harmless, but it means the fake can
never show "the close stopped on the cube", and a future contact assertion written against it would be wrong. Note for
whoever extends the fake; no fix needed for this box.

**L7. Float accumulation at the HELD threshold is exactly 1.0.** `q3_arena_driver.py:180-184` sums `0.05` twenty times
= `1.0000000000000002` (MEASURED here), so 20 top rows pass `>= 1.0`. Fine, but it is one rounding change from
failing; do not shorten the top phase.

---

## 2. PLAN C1 / C2 / C8, line by line (brief item 1)

| plan sentence | where | verdict | deviation / log |
|---|---|---|---|
| C1 "each env step command delta = clip(target_pose − current_eef_pose) to the action scale … target fixed at the planned grasp pose (lift: z rises at a set speed)" | `waypoints.py:183-201` (`closed_loop_action`), `:295-315` (`_command_target`) | **MEETS** | `closed_loop` is `clip(err, 15 mm)/ik_scale` per step, lift target ramps at `lift_speed_m_s × scale`. Logged (coordinator 22:35Z) that `as_run` stays the rung-2 control because E4's actual close was already a servo. |
| C1 "Zero-delta holds are forbidden in those phases" | `waypoints.py:357-365` | **MEETS for `closed_loop`** | `zero_delta` exists only as a *tested variant* (K0z/K3z), which the plan's rung 2 control needs to reproduce. Acceptable; logged. |
| C1 "Unit-test on a fake env: apply a constant push; the servo restores the pose within tolerance, a zero-delta hold drifts" | `Q4/q4_hold.py`, `tests/test_ctrl_hold.py:44-90` | **MEETS** | Real `ScriptedPickPlace` against a stated first-order plant; the closed forms are derived in the test docstrings. The plant's `K = 300 N/m` is a **stated modelling choice**, not a measurement — the tests prove the *law*, not the real stiffness. |
| C2 "bypass IK: set the arm joint position targets directly (absolute), at the pre-grasp joint configuration" | `q4_rigid.py:311-315`, `:324-346` (own substep loop, no `apply_action`) | **MEETS** | Confirmed against `manager_based_rl_env.py:205-229` and `articulation.write_data_to_sim` (`isaaclab_physx/.../articulation.py:288-292`: `actuators.compute(); submit_commands()`), so absolute targets in the buffer are converted to efforts without the action manager. |
| C2 "arm stiffness and damping raised (x10, log the values and verify them with the read-back gate)" | `q4_physics.py:423-430` (folds `rigid_gain_scale`), `q4_readback.py:264-300` | **MEETS** | Verified per group against `q3_readback._arm_baseline()`; the gripper must *not* be scaled (checked). `arm_drive_scale` wins over `rigid_gain_scale` if both are present (no x100). |
| C2 "for the lift, solve the vertical 10 cm once with the same DLS IK and replay the joint targets as an absolute trajectory" | `q4_rigid.py:170-188` (`lift_schedule`), `q4_kin.py:381-406` | **MEETS** | 20 DLS increments replayed as 20 joint targets; **MEASURED** here at the E4 grasp pose: z −0.011 → 0.089 in the base frame, monotone, all joints inside limits. |
| C8 "stills (3 per attempt: pregrasp, end of close, top of lift)" | `q4_rigid.py:487,509,529`; `q4_run.py:211-226` + `:432-442` | **MEETS** | Rigid: three explicit labels per attempt. Pick: read off the row stream (first close step, first non-close, first non-lift). Note the pick "pregrasp" still is one close step late, and the per-attempt rig design is M3. |
| C8 "per-step traces for every attempt" | `q4_run.py:133` (`--trace-attempts attempts`), `q4_rigid` writer | **MEETS** | All attempts traced in both procedures. |
| C2 dev: "cube teleported to the pad midpoint, aligned" | `q4_rigid.py:446-466` | **DEVIATION, logged** | The arm is placed on the cube instead of teleporting the cube (DECISIONS 23:05Z) — fine — but the cube is *not settled first*, so the pads are ~6 mm high (H2). The settle gap is **not** logged. |
| Rung 3 "mount z 0.0 against 0.07" | `q4_run.py:92-98` | **NOT SUPPORTED, documented** | Refuses with exit 3 and the reason; `R3_mount0.0` becomes NOT RUN. Plan C2/§4 treated it as testable; the argument (PhysX fixed joints cannot be re-posed after the stage is built) is sound and the baked 0.07 is verified in the URDF. |
| Rung 2 branch "try absolute-mode IK if the action config supports it" | `q4_run.py:85-91` | **NOT SUPPORTED, documented** | `action_dim` 7 vs 8 argument is right (`differential_ik.py:98-105` (action_dim 7 for absolute pose) + the binary gripper). The branch then has no recourse; that is a plan gap, not a code defect. |
| §4 "rung1_rigid uses phase names settle/close/hold/lift/top" | `q4_rigid.py:449-596` | **DEVIATION, logged** | `top` is `phase="lift", subphase="top"` because `parse_trace`/`verdicts.HELD` only count `lift`/`above_place`. Correct call; `stable_s` = 1.0 (L7). |

Nothing else in C1/C2/C8 is missing. The one *unlogged* deviation is H2.

---

## 3. Lab / PhysX / USD API cross-check (brief item 2)

All paths under `/home/kevin/cerberus-q-scratch/lab/source` (tag v3.0.0), read for this review.

| call (q4 file:line) | Lab 3.0 definition | verdict |
|---|---|---|
| `robot.find_joints(names, preserve_order=True)` (`q4_rigid.py:301`) | `isaaclab_physx/.../articulation.py:335` (`resolve_matching_names`, `preserve_order`) | OK; returns (ids, names) in the requested order, which the target column order relies on. |
| `robot.data.joint_pos/joint_vel/joint_pos_target/body_pos_w/body_quat_w/root_pos_w` | same data layer the Q3 read-back proved on the box (E4 `readback.json`, `trace.jsonl`) | OK, MEASURED on the box already. |
| `set_joint_position_target_index(target=, joint_ids=)` (`:314`) | `base_articulation.py:1641` → `actuator_collection.py:715` → `:826-850` | Names/arg order OK; **list value, see C1**; deprecated in 3.x but forwards (warning only). |
| `write_joint_position_to_sim_index` / `write_joint_velocity_to_sim_index` (`:321-322`) | `base_articulation.py:997`/`:1051`; PhysX `articulation.py:1106`/`:1207` | Keyword-only, names/order OK, shape `(1, len(joint_ids))` matches; **list value, see C1**. |
| `_teleport_arm` writes all joints (`range(n)`) | same | Index convention OK (articulation order); but it also rewrites the 12 leg joints and zeroes their velocities — harmless for a fixed base, worth knowing. |
| `env.step` internals replaced (`_physics_steps`, `:324-346`) | `manager_based_rl_env.py:205-229` | Faithful: same `_sim_step_counter`, `write_data_to_sim`, `sim.step(render=False)`, `scene.update(dt)`, `episode_length_buf`, `common_step_counter`. Omits `reset_buf`/terminations/rendering by design. |
| `env.step_dt`, `physics_dt`, `cfg.decimation`, `_physics_handles_decimation` | `manager_based_env.py:260,268`; `manager_based_rl_env.py:214` | OK. |
| `env.sim.reset()` + `reset_all(env)` (`:339-359`) | `common/cerberus_compat/reset.py`; the recorder's own `reset_env` (`arena_mimic:1210-1213`) | OK and the same sequence, so per-attempt resets restore the object pose. |
| `spawn_physics_material(path, cfg, stage=stage)` (`q4_physics.py:499-501`) | `sim/spawners/materials/physics_materials.py:129-137` | OK, arg order and `stage=` correct. |
| `RigidBodyMaterialCfg(**{static/dynamic_friction, *_combine_mode})` | `isaaclab_physx/.../physics_materials_cfg.py:308` (deprecated alias), combine is a `Literal["average","min","multiply","max"]` | OK; `"max"` is valid; deprecation warning only (already used by Q3's green runs). |
| `collision_props={"/.*/link[78](/.*)?": [PhysxCollisionCfg(...)]}` (`q4_physics.py:296-299`) | `spawner_cfg.py:142-158` (mapping form), `from_files.py:340-364` (`props_expr`), `schemas_cfg.py:489` (`PhysxCollisionCfg`) | Types and pattern form OK. Reachability of the finger colliders is the make_uninstanceable question (already in `status/phys.md`); **the fallback is H3**. |
| `make_uninstanceable` on the robot/pick spawn (`:202-240`) | `from_files_cfg.py` field, applied before overrides (`from_files.py:710-711`) | Field exists; behaviour on the box = the phys status file's watch item. |
| `PhysxCfg` min/max iteration fields (`:355-372`) | `physx_manager_cfg.py:93-150` | OK; the *effective* value check is computed, not assumed (`q4_readback.py:186-207`). |
| scene `physxScene:enableCCD`, `physxScene:enableGPUDynamics`, `physxScene:min/max*IterationCount`, `physxArticulation:solver*IterationCount` (`q4_readback.py:526-545`, `q4_physics.py:591-640`) | attribute names match the schema; GPU-CCD interaction at `physx_manager.py:839-842` | Names OK. **Which articulation prim is read = H1.** |
| `UsdShade.MaterialBindingAPI.Apply/Bind(..., materialPurpose="physics")`, `prim.HasAPI(UsdPhysics.CollisionAPI)`, `Usd.PrimRange(..., TraverseInstanceProxies())`, `prim.CreateAttribute(..., Sdf.ValueTypeNames.Float/Int)` (`q4_physics.py:432-468`, `:592-608`) | USD API, all standard | OK. Note `_author_material_on_prim` binds a `/World/Q4PadMaterial` on the *stage* after the scene exists — belt-and-braces only, as documented. |
| `CameraRig(robot_prim_path="/World/envs/env_0/Robot", specs=[overview...])`, `MultiView.capture("work")` (`q4_stills.py:49-83`) | `common/cerberus_eval/camera_rig.py:869-890` (`robot_prim_path` is the *base-link* prim, but overview cameras do not use it); `q3_capture.py:27-35` | Same call as the proven Q3 video rig (`q3_capture.build_rig`), so OK for overview specs. |
| recorder seams `_compose_env`, `gym.make`, `_trace_row`, `TRACE_META`, `_launch_app`, `resolve_plan`, `physics_dump`, `STATE`, `install_step_probe` | `scripts/arena_mimic_go2_arx5.py:796,611,1096,98,682,371`; `q3_arena_run.py:353,471` | All exist with the used signatures. `gym.make` is patched at module level, which the recorder's own `import gymnasium as gym` sees — this is how the pick gate intercepts the build. |

The only API call I could **not** settle is the list-vs-tensor question (C1); everything else has a line.

---

## 4. Silent-pass hazards (brief item 3)

| # | place | behaviour | verdict |
|---|---|---|---|
| 1 | `q4_readback.verify:131-360` | every requested legacy key goes through `q3_readback.verify` in its own try/except; a raise becomes a failure row; `failures` empty ⇒ `ok` | **sound**; "nothing requested" is itself a failure (`:352-353`), so G0 cannot pass vacuously. |
| 2 | `q4_readback.verify:186-207` | solver reads the *stage* (articulation + scene) and computes the clamp; a baseline value fails | logic sound, **reads the wrong prim (H1)**. |
| 3 | `q4_physics.install_runtime_physics` | never raises, returns what happened; the gate is the authority | sound, but the whole-robot offset fallback passes the gate (**H3**). |
| 4 | `q4_physics._apply_asset` | missing file is a failure, not a skip | sound. |
| 5 | `q4_readback.verify:317-333` | engine material row is `ok=True` when the getter is missing (informational) with a `detail` that says the USD attribute was checked instead | acceptable labelling; the check itself would misfire if the getter existed (**L2**). |
| 6 | `q4_run.run_rigid:246` | read-back observer exception ⇒ exit 4 with no `readback.json` (pick path: recorded failure) | **L3**. |
| 7 | `q4_run.run_pick:404-410` | probe install failure only printed; `arm_error.jsonl` stays empty | **L4** (no trial is failed, so not a pass hazard for the verdict). |
| 8 | `q4_rigid.run_attempt:455-460` | non-converged IK ⇒ `status: ik_failed`, no rows, no exception | loud in `report.json`, but three of them make `run_rigid` return exit 4 (`:291-292`) — **L1**. |
| 9 | `q4_rigid._stills` / `q4_stills.capture` | every failure becomes a dict; trial continues | exactly what CONTRACT 3.5 asks. |
| 10 | `q4_run.unsupported_reason:100-124` | refusals happen before any env is built | sound; exit code for a malformed spec is 3, not 2 (**L5**). |
| 11 | `q4_trace.TraceWriter` | truncates `trace.jsonl` at construction | freshness trap for the launcher (**H4**). |
| 12 | `q4_physics._apply_collision_offsets:283-307` | fallback silently changes scope, recorded only in `applied` | **H3**. |

No place was found where a *requested* knob is compared against the value that was written into the same cfg object
(the usual "compares with itself" trap): dt/decimation are read from `env.cfg`, which is the authoritative source for
those two, and every other knob is read from the stage or the instantiated actuator.

---

## 5. Box-only hazards (brief item 4)

* **Module scope is clean.** `tests/test_ctrl_run.py::test_runner_modules_do_not_import_isaaclab_at_module_scope`
  parses all five runner modules for `isaaclab/omni/pxr/torch/gymnasium` at top level — **MEASURED**: the test exists
  and passes. `q4_kin` imports numpy and `xml.etree` only; `q4_hold` imports `waypoints` only.
* **Device:** the only values that cross into Lab are the lists of C1. Reads are converted with `to_list`/`_extract`
  (CPU-side `.tolist()`), so no cuda tensor leaks into JSON.
* **Single env:** the runner assumes `num_envs == 1` (`_extract` takes row 0, `find_joints` ids are env-independent).
  The driver launches one variant per process with the recorder's `--num_envs` default 1, so this is consistent, but
  nothing asserts it.
* **Targets overwritten between substeps:** not possible on the rigid path (no `apply_action`); verified by reading
  the two loops. On the pick path the recorder's `env.step` is untouched.
* **Reset clears state the procedure set:** the rigid runner re-teleports and re-writes targets after every reset
  (`:462-466`), so the only state that survives is the cube's spawn pose, which is H2.
* **Hangs:** no camera/RTX call has a timeout (`q4_stills.capture` → `CameraRig.capture`); a hung render would look
  like a Kit hang and hit the 15-min launcher timeout. Accepted risk; the stills "never cost a trial" rule covers
  exceptions, not hangs.
* **Writes outside the out-dir:** none found. `demos.hdf5`, `trace.jsonl`, `arm_error.jsonl`,
  `contact_normals.jsonl`, `physics_dump.json`, `readback.json`, `report.json`, `stills/`, `stills_video/` all resolve
  under `--out-dir`. `os.environ` gets two USD paths (M5) and the recorder gets its own argv.
* **Artefact freshness:** H4 for the rigid path; the pick path's trace is created only on the first row.
* **Memory:** M3 (per-attempt camera rigs).
* **`--capture-attempts 0`:** `_run_record` skips MP4s but still builds the rig (M3).

---

## 6. Tests (brief item 5)

**Run for this review (no repo code or test was edited):**

```
python3 -m pytest docs/arena_spike/q4/tests docs/arena_spike/q3/tests \
    common/cerberus_compat/tests policy/manipulation/go2_arx5_stack -q -> 473 passed, 2 skipped
    (q3 97, compat 114 passed + 2 skipped, waypoints 39; q4 223 = ctrl 57 + phys 72 + driver 94)
python3 -m pytest <the 8 ctrlphys test files> -q                      -> 129 passed (57 ctrl + 72 phys)
ruff check docs/arena_spike/q4 (and the 20 ctrlphys/shared files)      -> All checks passed!
```

*At the commit of this review (`fb45c88`) the Q4 directory is red only in `test_driver_gate.py` (21 failures,
`gate_for() got an unexpected keyword argument 'call'`): that is the driver owner's uncommitted in-flight edit to
`q4_ladder_driver.py`/`q4_rules.py`, not a ctrlphys file, and the same suite passed 473/2 at `2d190d8` minutes
earlier. No ctrlphys test fails at any point I observed.*

### Ten most important tests: real code or trivial fake?

| test | what it exercises | verdict |
|---|---|---|
| `test_ctrl_rigid::test_attempt_phases_occur_in_order_with_the_expected_step_counts` | real `RigidRunner` sequence, real `TraceWriter`, real `parse_trace` | **real** code path; the *physics* is a kinematic fake (joint_pos jumps to target), so it proves structure, not dynamics. |
| `test_ctrl_rigid::test_targets_are_absolute_and_never_derived_from_the_measured_pose` | real runner; biases the fake's reported pose by 1.1 mm and asserts identical target writes | **real** and a good check of C2's "absolute". |
| `test_ctrl_rigid::test_close_ramps_or_steps` | real `close_target`/`close_phase_steps` through the runner | **real**; killed my "ramp removed" mutation. |
| `test_ctrl_rigid::test_trace_parses_with_the_unchanged_q3_parser` | real writer + the *unmodified* Q3 parser; asserts `stable_s >= 1.0` | **real** and the most valuable one (it is what makes HELD reachable with the log phase deviation). |
| `test_ctrl_run::test_exit_0_writes_the_contract_artefacts_and_the_trace_parses` | real `run_rigid`, real `TraceWriter`, real gate call path; fake env + fake physics module | **real** except the env/physics; asserts the six artefact names and no `summary.json`. |
| `test_ctrl_run::test_exit_3_when_the_readback_gate_fails` | real gate decision; asserts no trace is written | **real**; a good guard against "gate failed but the trace looks fresh". |
| `test_ctrl_hold::test_closed_loop_converges_and_stays_within_tolerance_under_a_push` | real `ScriptedPickPlace` + a *modelled* plant | real law, model physics; the tolerance is derived, so it cannot discover a wrong plant. |
| `test_ctrl_kin::test_fk_matches_an_independent_computation_at_random_poses` | FK vs a second URDF parser in the test + the measured stow pose | **genuinely independent**; Jacobian vs finite differences and DLS vs the Lab formula are also independent. |
| `test_phys_readback::test_solver_at_baseline_fails` (+ `test_missing_colliders_fail_every_…`) | real `verify` with hand-built observed docs | **real**; killed my "art_ok := True" mutation. |
| `test_phys_apply::test_apply_then_verify_round_trips_on_a_synthetic_perfect_build` | real apply + real verify on a synthetic env | **real**, but the synthetic build is *constructed* to echo the request, so a shared wrong assumption (e.g. which articulation prim) is invisible — the door blind spot (H1) is exactly that. |

**Mutations (scratch copy `/tmp/q4mut`, copies only; all four were applied and then restored):**

| mutation | expected | result |
|---|---|---|
| `q4_hold.predicted_steady_state_error`: `as_run` gain `ik_scale` → `1.0` | `test_as_run_settles_at_the_derived_equilibrium` fails | **killed** (1 failed, 13 passed) |
| `q4_rigid.close_target`: ramp removed (always closed) | `test_close_ramps_or_steps` fails | **killed** (1 failed) |
| `q4_readback.verify`: `art_ok = True` | `test_solver_at_baseline_fails` fails | **killed** (2 failed) |
| `q4_run.stills_labels_for`: `close_end` dropped | `test_stills_labels_follow_the_phase_boundaries` fails | **killed** (1 failed) |
| (extra) `q4_readback.verify`: `ok: not failures` → `ok: True` | many | **killed** (16 failed) — no blanket-pass hole |

No surviving mutation among the five. The gaps the tests *do* have are not mutation-shaped: the wrong-articulation
selection (H1), the pad height (H2), the list write (C1) and the execution order of the pick path (unrunnable here)
are untested because their fakes cannot see them.

---

## 7. Does rung 1's physics make sense? (brief item 6)

Recomputed with the reviewed modules and the real constants (0.048 m cube, 0.335 m base, 0.07 m mount, TCP at
`eef_link`, pad face = `pad_mid + 0.0636·approach` — the q3 convention, itself confirmed by the pad-box build:
the box centre sits at x = 0.0635 in the finger frame, `ASSETS.md`).

* **Where the pads are at close start.** The plan puts the TCP (`eef_link`) at the cube centre, and the TCP is the
  grasp point between the finger faces (the 6.36 cm is how far the pad *bodies* sit behind that plane), so the faces
  straddle the cube at the cube's mid-height. With `finger = 0.044` each, the face separation is 0.088 m vs the 0.048 m
  cube: **2.0 cm clear per side** — the same figure as `layout.py:72`. The closing target 0.0 would drive the faces
  through the cube; they stop at ≈±0.024 (4.0 cm of travel per finger) and the drive presses at its effort limit.
* **Where they actually are (H2).** ~6 mm above the cube centre, because the plan uses the *spawn* z (0.33) and the
  cube settles to 0.324 during the 1 s settle. The faces still overlap the cube's side (18.3 mm tall pad), but 6 mm
  up.
* **Lift within limits and reach.** At the E4 grasp pose the DLS lift solves z −0.011 → 0.089 in the base frame,
  monotone, all joints inside their URDF limits (joint4 reaches −0.77, joint6 −0.76, both clear of ±1.57).
* **Can the cube be knocked or fall before the close?** The fingers are 2 cm clear laterally; the pad box is 1.5 cm
  deep and 1.8 cm tall about the TCP, so no initial overlap is implied by the geometry. What cannot be checked here is
  the *arm* body's collision volume in the teleported pose (the elbow/forearm may sit below the riser top with the
  wrist 2 cm above the table): **NOT VERIFIED** — watch `pad_cube_offset` and the first attempt's `cube_disp_m` in the
  first box report. The teleport itself is instantaneous (joint-state write, no interpolation).
* **`rigid_gain_scale = 10`.** Joint stiffness 500/500/800/300/300/200 N/m, damping 30/20/30/30/25/10, effort limits
  unchanged (20/20/20/7/5/5 N·m; `c3_gains.md`). At the 0.05 s control step and a 0.005 s (G7) physics step, x10 on a
  50-80 N/m base is well inside an implicit-PD stability envelope, and the task-space stiffness at the TCP
  (≈ K_q / r², r ≈ 0.3 m → ≈ 5 kN/m) gives a millimetre-scale deflection under a 10-20 N wedge push. **INFERRED**
  (no simulator); the box's `arm_joint_tracking_err_rad` per step is the measurement.
* **The AC-model risk.** `verify` requires every `arx5_joint*` group at exactly baseline×10 with a 1e-6 tolerance.
  That is correct if `apply_overrides` scales the *asset* gains; E4's readback shows those gains are 50/50/80/30/30/20
  (N·m/rad) as instantiated, so x10 = 500/500/800/300/300/200 — matches `c3_gains.md`'s ARX5 table. OK.

---

## 8. What I could NOT check

* **No simulator, no warp, no torch on the laptop** (CONTRACT 1.4): the list-vs-tensor question (C1), the real
  dynamics of H2, the arm-body clearance in the teleport, and whether `make_uninstanceable` actually exposes the
  finger hulls are all **NOT RUN**. They are visible in the first box report (`readback.json` collider census +
  `instance_proxy` flags, `pad_cube_offset`, `arm_joint_tracking_err_rad`).
* **The pick-path build** (`_build_env_rigid`, `run_pick`'s `gym.make` hook) is compile-checked and read against Lab,
  never executed here; `test_ctrl_run` covers only the rigid side plus the pure pieces.
* **The driver's handling of my findings** — out of scope for this part; H4/M2 have driver consequences and should be
  checked in the `driver` pass.
* **The ledger/spend** — not my part.
* I saw **no key-like value** in any file I read; `KEYLIKE.md` stays untouched by me.

---

## 9. What is solid (no padding, plainly)

The read-back gate is the strongest part of this work: it reads the built stage/instances, computes the solver clamp,
refuses vacuously-requested specs, and has per-knob negative tests. The rigid procedure's structure (absolute targets,
own substep loop matching Lab's, FK self-check at reset *and* at the grasp pose, a logged offset vector, phase-accurate
stills) is a careful implementation of C2. The kinematics are validated against an independent parser, the measured
stow pose, finite differences and the Lab DLS formula — that is more than most robotics code gets. The trace schema is
a true superset and the unmodified Q3 parser round-trips on it (`test_ctrl_rigid::test_trace_parses_with_the_unchanged_q3_parser`),
including the HELD-critical `stable_s`. The hold-mode change keeps `as_run` byte-identical on the default path, which
the pre-existing 39 waypoint tests and the formula test both guard. The four mutations I tried were all caught.

The recurring weakness is the same one across the box path: the *execution order* facts that a fake cannot see — which
articulation prim is read, when the object is allowed to settle, and whether the writer accepts the value types the
runner hands it.

---

## Second pass (2026-12-08) — re-review after `a6521ec`, `4f25c7c`, `455f031`

Scope: every finding of pass 1 re-checked against the fixes, then the fixes themselves read for regressions and new
hazards. HEAD at this pass `257e8fa`; the fixes are `a6521ec` + `4f25c7c` (q4ctrl), `455f031` (q4phys), with the
"Review fixes" tables in `status/ctrl.md` and `status/phys.md`. Nothing outside this file was edited; scratch copies
under `/tmp/q4mut3` only.

### 1. Verdict per pass-1 finding

"Killed" = I mutated the fix in the `/tmp` copy and the named test failed; "survived" = the suite stayed green.

| # | verdict | fix (file:line at HEAD) | mutation result |
|---|---|---|---|
| **C1** lists into Lab writes | **FIXED** | `q4_rigid.py:99-113` (`make_write_batch`: `torch.tensor([v], float32, device=env.device)`), used at `:362-376` (`_set_targets`, `_teleport_arm`); `report.write_kind` records the path | **killed** — `test_ctrl_rigid.py:468` (`test_joint_writes_are_float32_tensors_on_the_env_device`) fails when the batch returns a list; shape `(1,8)`/`(1,20)`, dtype float32, `env.device` all asserted |
| **H1** solver gate read `arts[0]` | **FIXED** | `q4_readback.py:487-500` (`_select_articulation_roots`), `:629-655` (all roots recorded, the robot's selected, `articulation_selection`), gate row `:190-197`; `q4_physics.py:601-625` (`_solver_roots_to_write`) writes the robot root only | **killed** for the read path — `test_phys_assets_usd.py:238-269` (synthetic door+robot stage) fails when the selection is replaced by `arts[0]` and still claims `"robot"`. The *install* call site survives (N3) |
| **H2** plan from the spawn pose | **FIXED** | `q4_rigid.py:63` (`PRE_SETTLE_STEPS=10`), `:521-526` (zero-target steps before the cube pose is read), offset gate on both axes `:574-592`, `_offset_doc` `:679-700` | **killed by both tests**: `:369` (`test_plans_from_the_settled_cube_pose`) fails with `PRE_SETTLE_STEPS=0`; `:382` fails when the approach-axis leg is forced true |
| **H3** whole-robot offset fallback passed the gate | **FIXED** | `q4_readback.py:233-256` (`collision_offsets_scope`), census `:694-720` (`robot_other_colliders`) | **killed** — the scope branch cannot be disabled without failing `test_phys_readback.py` (scope tests) and `test_phys_assets_usd.py:302` (real asset: scoped passes, 30 offenders fail) |
| **H4** empty trace looked fresh | **FIXED** | `q4_trace.py:130-140` (created by the first row only) | **killed** — `test_ctrl_rigid.py:401` fails when the constructor truncates again |
| **M1** rigid path unseeded | **FIXED** | `q4_run.py:90-97` (`seed_random_and_torch`), called at `:461` | function **killed** (`test_ctrl_run.py:256`); the *call* survives (N3) |
| **M2** crash lost the report | **FIXED** | `q4_rigid.py:728-745` (status `error` + traceback returned, no re-raise), `q4_run.py:434-435` (exit 4) | **killed** — `test_ctrl_rigid.py:524` fails on a re-raise; `test_ctrl_run.py:397` covers the exit code |
| **M3** one rig per attempt | **FIXED** | `q4_run.py:295-320` (`SharedStills`), used `:432`, `:585-590` | **killed** — `test_ctrl_run.py:291` fails if a recorder is built per call. Attempt index checked end-to-end here: a shared recorder wrote `attempt_00_pregrasp.png` and `attempt_02_pregrasp.png` (MEASURED with a fake rig) |
| **M4** `lift_speed_scale` inert for `as_run` | **FIXED** | `waypoints.py:169-199` (`limit_scale`), `:361-373` (LIFT only) | **killed** — `test_ctrl_hold.py:252`. Also proved byte-identity directly, see §3 |
| **M5** env vars after the import | **FIXED** | `q4_run.py:441-446` and `:484-492` (before the recorder import; tested by AST order) | **killed** — `test_ctrl_run.py:237` fails for `_build_env_rigid` when the block is moved back below the import |
| **M6** missing asset/URDF = exit 4 | **FIXED** | `q4_run.py:120-133` (`_asset_check`), `:155`, `:85-87` (`exit_code_for`) | **killed** — `test_ctrl_run.py:199/209/220/227`; CLI checked here: bad hold → 2, unknown asset → 2, missing URDF → 3, all before any Kit import |
| **L1** no mirrored-yaw retry | **FIXED** | `q4_rigid.py:165-190` (retry `-grasp_yaw_deg` on non-convergence, reports `mirrored`) | **killed** — `test_ctrl_rigid.py:502`; the y < 0 end-to-end attempt passes (`:514`) |
| **L2** engine material compared restitution to friction | **FIXED** | `q4_readback.py:353-368`, `_material_friction_pairs` `:384` | **killed** — restoring the all-columns comparison fails 2 tests |
| **L3** unguarded read-back in `run_rigid` | **FIXED** | `q4_run.py:386-398` | **killed** — `test_ctrl_run.py:344` |
| **L4** empty `arm_error.jsonl` without the probe | **FIXED (function), wiring untested** | `q4_run.py:101-116` (`arm_tracking_from_env`), fallback block `:648-651` | the function test (`:279`) passes with or without the wiring; deleting the block at `:648-651` leaves `test_ctrl_run.py` green (30/30, N3) |
| **L5** malformed spec was exit 3 | **FIXED** | `q4_run.py:85-87`, `:165-169` | **killed** — `test_ctrl_run.py:220` |
| L6 fake pad geometry, L7 1.0 s float | unchanged by design (pass-1 note only) | — | n/a |

No fix is **FIXED-BUT-WRONG**: every one does what its status claims, and the four that matter most on the box
(C1, H2, H4, M4) also pass the independent checks in §3.

### 2. Regressions / new hazards introduced by the fixes (ranked)

**N1 (MEDIUM, `q4ctrl`) — the rigid video frame path never renders before capturing.**
`q4_rigid.py:378-392` (`_record_frame` → `self._capture_frame()`), wired in `q4_run.py:332-360` (`_video_factory`'s
`lambda: rig.capture("work")`). Every proven capture site calls `env.sim.render()` first
(`scripts/arena_mimic_go2_arx5.py:1284`, `q4_stills.py:139`), and `CameraRig.capture`'s own docstring says
`sim.render()` alone leaves the annotator empty and the orchestrator fallback costs 15 s/frame
(`common/cerberus_eval/camera_rig.py:1153-1170`). Without a render the MP4 can repeat the last frame (or every frame
identical). Evidence-only (the plan's video is the last, optional step), but a static MP4 fails the "close side view"
requirement silently. Smallest fix: call `self.env.sim.render()` inside `_record_frame`'s try before
`self._capture_frame()` (the block already never fails a trial).

**N2 (MEDIUM, `q4ctrl`) — a crash inside an attempt leaves its video writer unclosed.**
`q4_rigid.py:728-745`: the `except BaseException` records and returns, and `finally` (`:738-741`) closes nothing; the
per-attempt writer is closed only by `_finish_video` on the normal/refusal paths (`:665-677`). A physics exception
mid-attempt therefore loses that attempt's MP4 and stills (the ffmpeg writer is never closed). Smallest fix: call
`self._finish_video(...)` in the `finally`, guarded for `self._video is None`.

**N3 (MEDIUM, `q4ctrl` + `q4phys`) — three fixes are tested at the helper but not at the call site.**
Measured in the scratch copy: deleting `seed_random_and_torch(...)` at `q4_run.py:461`, deleting the L4 fallback at
`:648-651`, or replacing `_solver_roots_to_write(stage)` at `q4_physics.py:564` with "write every articulation root"
all leave the suite green (30/30, 30/30, 17 passed). The helpers themselves are well tested, but a future edit could
reintroduce the original defect with no red test. Smallest fix: one test per site that monkeypatches the callee and
asserts it was called (the box-session and AST-order tests already show the pattern).

**N4 (LOW, `q4ctrl`) — multi-attempt video stills collide.** `q3_capture.StillsVideo.close` writes
`still_000..002.png` into the capture dir with no attempt index (`docs/arena_spike/q3/q3_capture.py:86-96`), so a
3-attempt video run keeps only the last attempt's stills (the MP4s are per attempt and fine). Fix: prefix the attempt.

**N5 (LOW, `q4ctrl`) — the C1 defect is still reachable if torch cannot be imported.**
`q4_rigid.py:110-112` returns a bare list when `_import_torch()` is None (by design for the laptop fake), and
`report.write_kind` records `"list"`; nothing fails the run. On the image torch always exists, but a one-line check in
`run_rigid` (`write_kind == "list"` → exit 3 with that reason) removes the last path back to the old behaviour.

**N6 (LOW, `q4ctrl`) — a misleading log line in stills-only mode.** `q4_run.py:589-594` patches
`rec._make_capture_rig` to return `(None, "stills-only: the Q4 stills recorder owns the cameras")`; the recorder stores
it as `capture_rig_error` and prints `[INFO] capture rig: FAILED: stills-only...`. Cosmetic (nothing branches on it),
but the word FAILED in a log an operator reads is noise. Return `(None, None)` with a neutral note.

**N7 (LOW, `q4ctrl`) — the pre-settle holds `self._finger_target()` (a read-back command) instead of a known-open
value.** `q4_rigid.py:523`. `Articulation.reset` calls `actuators.reset` (`isaaclab_physx/.../articulation.py:232-235`;
`actuator_collection.py:183-194`), but whether the *command* buffer is restored is not something I could verify from
the source; if it is not, attempt ≥ 1 would close the fingers during the 0.5 s pre-settle. Measured consequence here
is nil (the arm is at the stow pose, far from the cube, and the open target is rewritten at the grasp pose before any
step), so this is a robustness nit: write `[GRIPPER_OPEN_M] * 2`.

**N8 (LOW, `q4phys`) — the offsets-scope detector is equality-based.** `q4_readback.py:241-244` flags a *non-finger*
collider whose offset equals the request. `rest_offset=0.0` is the PhysX default, so a collider that *authors* 0.0
would be indistinguishable from the fallback. Measured on the real patched asset: **30 non-finger and 4 finger
colliders, every one `None`** (queried with usd-core in this review), so the scoped G6 passes and the whole-robot form
fails with 30 offenders — no change needed unless the asset starts authoring `restOffset`.

**N9 (LOW, `q4ctrl`/`q4driver`) — a fully refused variant surfaces as "short run".**
If every attempt is refused (IK / FK / offset), `run_rigid` returns status `not_run` and **no trace rows are written**
(H4's fix), so the driver's summary reads `short run: 0 of 3 trials` instead of the refusal reason (which is in
`report.json`, unread by the driver). For G0 the driver stops the session, so the operator sees the stop with the
wrong reason. Fix (either side): copy `report.not_run`/`status` into the summary reason when the trace is empty.

**N10 (LOW, `q4ctrl`, watch item) — the new approach-axis gate is a hard refusal at 8 mm.**
`q4_rigid.py:578-590`. If the arm's PD droop at the grasp exceeds 8 mm on the approach axis, every attempt is refused,
G0 becomes NOT RUN and the driver stops the session (`q4_ladder_driver.py:700-702`). The margin is expected to be
large: E4 measured the pads 2.0-2.4 mm off the cube centre at *x1* arm gains (plan §1), and rung 1 runs at x10, and
the target is derived from the *settled* cube pose. Read `report.attempts[0].offset.approach_axis_mm` in the first G0
result; if it is close to 8, make the tolerance a spec key rather than editing code mid-session.

### 3. The specific checks the coordinator asked for

* **Tensor writes (C1).** `make_write_batch` (`q4_rigid.py:99-113`) builds shape `(1, len(values))`, dtype
  `torch.float32`, `device=env.device` (fake env: `"cpu"`; real env: the `torch.device` Lab sets), and the joint-id
  order is unchanged (`arm_ids + grip_ids` for targets; `range(n)` for the state write). Every Lab write in the Q4
  tree now goes through `_batch` — `grep` over `docs/arena_spike/q4` finds exactly the three call sites at
  `q4_rigid.py:368/375/376` and no other list-valued Lab call (`q4_run.arm_tracking_from_env` only reads). The stubs
  in `test_ctrl_rigid.py:468` assert dtype/device/shape and the fake's write list, so a future list regression is
  caught on the laptop.
* **Pre-settle before planning (H2).** The sequence is reset → 10 zero-target control steps (arm held at its measured
  q, fingers at the read-back target) → read the cube → plan → teleport → 20-step settle → offset gate → close. The
  pre-settle advances only `episode_length_buf`/`common_step_counter`; the per-attempt `step` counter still starts at 1
  and the phase counts (20 settle / 40 close / 20 lift ramp / 20 top) are unchanged (`test_ctrl_rigid.py:263`). The
  reset for attempts 2-3 is the same `env.sim.reset()` + `reset_all(env)` path the recorder uses, and E4's three
  attempts had three different cube poses through it (MEASURED: `pick_xy` 0.343/0.104, 0.353/0.059, 0.326/0.071
  env-local), so each attempt re-spawns and re-settles. The only state the pre-settle changes is the cube's fall to
  rest — the point of the fix.
* **`SharedStills` (M3).** One recorder per run; `.attempt` is swapped per attempt and the PNG names follow it
  (verified end-to-end: `attempt_00_pregrasp.png`, `attempt_02_pregrasp.png` from one recorder). A constructor failure
  returns `_NullStills` and leaves `recorder = None`, so the *next* capture retries the constructor (cheap); a rig
  build failure inside `capture` is contained by `q4_stills` and retried on the next capture (3 per attempt — the same
  behaviour as pass 1, not a regression). It does not "retry forever" in a loop, but it also never gives up; after the
  first rig failure a `disabled` flag would avoid repeated RTX-OOM attempts.
* **Capture keys (H5).** `_recorder_args` emits `--capture-dir/--capture-attempts/--capture-every/--capture-fps`, all
  of which exist in `scripts/arena_mimic_go2_arx5.py:193-196`; `rec._make_capture_rig` (called as a module global at
  `:1192`) and `rec._AttemptVideo` (`StillsVideo` supplies `add/close/path/frames/error`, the recorder's whole
  interface) match at runtime. `q4_video.py` sends `capture_dir/width/height/single` and the runner adds
  `capture_every/fps` defaults. Laptop imports: `q3_capture` imports numpy only, `q4_stills` likewise; both import and
  run here (`StillsVideo`, `SharedStills` just verified), and `_video_factory` imports `q3_capture` inside a `try`.
* **`lift_speed_scale` and `as_run` byte-identity (M4).** Independent before/after test: the pre-Q4 `waypoints.py`
  from commit `0f51432` and the current module were driven through three full `ScriptedPickPlace` episodes
  (ideal, tilted, offset start) with `hold_mode="as_run", lift_speed_scale=1.0, settle_delay_s=0`; **98/94/93 steps,
  every position/rotation component, gripper sign and phase identical**. With `lift_speed_scale=0.5` the trajectory
  differs (the knob is live). Note the scale also shrinks the *rotation* limit during LIFT (`waypoints.py:170-171`),
  which is harmless here (the orientation is converged by then) but is not literally "vertical half speed".
* **Exit code 2 and the driver.** `refuse()` writes `readback.json` with `not_run: true` and the `BAD SPEC: …` reason
  and returns 2 (`q4_run.py:85-87, 165-169`). The driver reads that reason verbatim (`q4_ladder_driver.py:562-568`,
  `prefix=""`), so a malformed spec is a NOT RUN whose reason names the bug; G0 NOT RUN stops the session
  (`:745-747`), a non-G0 exit 2 follows its rung's rules. Exit 3 keeps the documented reason (the "NOT SUPPORTED"
  branches still match, e.g. `R3_mount0.0`); exit 4 with no `readback.json` reads `build failed (exit 4)`; exit 4
  *with* a read-back (a crash after the gate) lands in the `trials != attempts` guard ("short run", N9). All three are
  conservative: no trial is counted, no retry is spent.
* **Phys gate changes.** The robot prim path is the one the recorder builds: E4's read-back carries
  `/World/envs/env_0/Robot/...`, and `_robot_prim` matches `GetName() in ("Robot", "go2_arx5")`, so the selection is
  `robot` on the box (the synthetic tests cover door-first, two-roots and no-root). The offsets-scope gate cannot fail
  a correct finger-scoped run on the current assets (30 non-finger colliders, all offsets `None`, MEASURED); the only
  equality trap is an authored `restOffset = 0.0`, which this asset does not have (N8).

### 4. Tests and mutations run at this pass

```
python3 -m pytest docs/arena_spike/q4/tests docs/arena_spike/q3/tests \
    common/cerberus_compat/tests policy/manipulation/go2_arx5_stack -q   -> 546 passed, 2 skipped  (6:03)
    (q4 296 = ctrl 86 + phys 89 + driver 121; q3 97; compat 114 passed + 2 skipped; waypoints 39)
ruff check docs/arena_spike/q4                                            -> All checks passed!
```

Six more tests exist in an *untracked* `docs/arena_spike/q4/tests/test_post_mapping.py` (another agent's in-flight
post-processing work); they pass when run alone (6 passed) and are not part of the counts above or of this review.

20 mutation runs in `/tmp/q4mut3` (fresh rsync of HEAD, assets copied in): **17 killed** — C1, H2 (pre-settle and
approach axis), H4, M1 (function), M2, M3, M4, M5, M6, L1, L3, L5, H1 (read selection, on re-run against
`test_phys_assets_usd.py`; my first harness pointed at the wrong file), H3, L2 — and **3 survived, all call sites**
(H1-install, M1-call, L4-call → N3). The pre-Q4 `as_run` comparison and the `SharedStills` filename check are the two
extra checks above. Note: a scratch copy without `.git` fails the box-session tests (7 in a full Q4-directory run) —
that is the copy, not the tree; the real tree passes 546/2.

### 5. Still open, ranked (owner, smallest fix)

- **CRITICAL / HIGH: none.** The four pass-1 HIGHs are fixed and each has a test that fails on a mutation of its
  core logic (the one exception is H1's *install* call site, N3); the CRITICAL (C1) is fixed and mutation-killed.
- **MEDIUM N1** (`q4ctrl`): rigid video frames are captured without `env.sim.render()`; add the render call inside the
  existing try.
- **MEDIUM N2** (`q4ctrl`): close the per-attempt video writer in `RigidRunner.run`'s `finally`.
- **MEDIUM N3** (`q4ctrl`/`q4phys`): add call-site tests for the M1 seed, L4 direct arm-error and H1 solver-write fixes
  (each survives a call-site mutation today).
- **LOW N4** stills filename collision; **N5** `write_kind == "list"` should refuse; **N6** neutral stills-only
  message; **N7** hold a known-open finger target in the pre-settle; **N8** equality-based offset detector (benign on
  the current asset); **N9** refused variant reports "short run" not the refusal reason; **N10** watch the
  approach-axis margin on the first G0 run.
