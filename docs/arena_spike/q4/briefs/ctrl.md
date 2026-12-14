# Brief — q4ctrl (plan items C1, C2, C8 call sites; the box-side runner for rungs 1 to 4)

## COORDINATOR UPDATE 2026-12-07 (hold audit result; read before continuing; supersedes the K-variant text below)

`cpu_findings/c0_hold_audit.md` (q4reads, MEASURED with file:line) shows the plan's premise is false for the real pipeline:
between the first `close` step and the last `lift` step the recorder sends `relative_ik_action(target - eef)` every step
(`waypoints.py:260-291`, `arena_mimic_go2_arx5.py:1248-1253`); the literal zero `hold` is used only in pre-settle. In E4 the
arm is commanded DOWN by 11.8-14.2 mm per step (commanded = `ik_scale 0.5` x error, error 24-28 mm) through the close and still rises
21-26 mm. A zero command in Lab relative mode is a JOINT-space hold (targets = current joint positions), so literal `zero_delta` is
a different control from E4, not a reproduction of it. Plan C1's `closed_loop` (full error as commanded delta, clip 15 mm per step)
differs from `as_run` only by the gain (1.0 vs 0.5) and saturates at nearly the same 15 mm in the regime that matters, so K1 is
PREDICTED (INFERRED) to behave like E4; K2 (arm gains x3) and the as-run-with-x3 control are the genuine stiffness tests.

Consequences, decided by the coordinator (logged in DECISIONS.md; PLAN.md is untouched):
* Rung 2 variants become: `K0` = `hold="as_run"` (the control that must reproduce E4's 21-26 mm; this is what the plan means by
  "the current behaviour"), `K0z` = `hold="zero_delta"` (the plan's literal K0), `K1` = `closed_loop`, `K2` = `closed_loop` +
  `arm_drive_scale=3`, `K3` = `hold="as_run"` + `arm_drive_scale=3` (E3's intent), `K3z` = `hold="zero_delta"` + `arm_drive_scale=3`
  (the plan's literal K3). Plus `K_absIK` only on the plan's branch 3. The "two extra variants per rung" limit is met by `K0z`
  and `K3z` being the literal-plan versions; `K_absIK` is explicitly allowed by the plan.
* Rule changes for rung 2: the stop rule "K0 under 10 mm: failure not stable" applies to `K0` (as_run). If `K0` reproduces but
  `K0z` or `K3z` rises under 10 mm, that is a FINDING to report (a joint hold avoids the rise), not a stop. Adoption: any rung-2
  variant with mean rise under 5 mm AND HELD in at least 2 of 3 is the fix (prefer K1/K2 as the plan names them, then by HELD count,
  then lowest rise); rule 3 (K1 and K2 both >= 15 mm while rung-1 G0 held -> `K_absIK`, report, STOP) is unchanged.
* `q4ctrl`: implement all three hold modes as the brief says; the `as_run` path must stay byte-identical to today's behaviour.
  `zero_delta` must be the literal zero pose command with the gripper command of the phase (no other change).

You are `q4ctrl`. Read `PLAN.md` (sections 1 to 4), `CONTRACT.md` (all of it, especially 3.1, 3.3, 3.4, 5) first. You own
how the arm and gripper are commanded and the box-side runner `Q4/q4_run.py` (`Q4` = `docs/arena_spike/q4`). Another agent
(`q4phys`) owns physics knobs and read-back; another (`q4driver`) owns the ladder driver and calls your runner;
`q4reads` is auditing what the as-run hold really is (`cpu_findings/c0_hold_audit.md`; read it when it appears, and
until then implement all three hold modes so the ladder does not depend on the answer).
There is no Isaac Sim on this laptop. You cannot run Lab. Everything must be written so it can be unit-tested with fakes,
and so that the code that will run on the box has been read against the Lab 3.0 source at
`/home/kevin/cerberus-q-scratch/lab/source` (tag v3.0.0). When you call a Lab/PhysX attribute, check it exists there.
Record every Lab/PhysX attribute chain you use in `Q4/status/ctrl.md` under "Attribute chains" (the driver agent feeds
them to the preflight).

## Work order

### 1. `Q4/TRACE_SCHEMA.md` first (within your first block of work; commit it)
Read `scripts/arena_mimic_go2_arx5.py` (the `record` path, `run_attempt`, the trace writer around lines 1062-1242) and
`docs/arena_spike/q3/q3_arena_run.py` (the step probe, `arm_joint_tracking_err_rad`, `pad_cube_contacts`). Write down every
trace key as it exists today (name, unit, frame, phases) and the Q4 additions (CONTRACT 3.4): phase names `settle`,
`close`, `hold`, `lift`, `top` for the rung 1 procedure; the live cube position and orientation per row; the commanded
arm action (position and rotation parts, norm) per row in `pick_pipeline`; the target pose the servo is aiming at; the
commanded finger target; `hold_mode`; the procedure name. `q4driver` parses your output with
`q3_arena_driver.parse_trace` (read it: it fixes what the existing keys must keep meaning), so additions must be additive.

### 2. Hold modes (plan C1) — `policy/manipulation/go2_arx5_stack/waypoints.py` and `Q4/q4_hold.py`
`ScriptedPickPlace` today returns `relative_ik_action(target - eef)` in every phase, scaled by `gain_pos` and clipped to
`max_pos_action` (read it). Add a `hold_mode` to the config (default `"as_run"` = today's code path, byte-identical
behaviour for existing callers and tests) with these meanings in the phases CLOSE, LIFT and any hold between them:

* `as_run`: unchanged.
* `zero_delta`: the literal zero pose command (position, rotation) with the gripper command of the phase.
* `closed_loop`: plan C1: the commanded pose delta each step equals `clip(target_pose - current_eef_pose)` to the per-step
  command limit, with the target fixed at the planned grasp pose in CLOSE, and in LIFT the target z rising from the
  grasp z at `lift_speed_m_s` (config field, default 0.10 m/s, so a 10 cm lift takes 1 s) up to the hover height.
  Commanded delta is `ik_scale * action` in Lab's action convention (read `waypoints.py` header), so the action for a
  full-error command is `err / ik_scale`, clipped to `max_pos_action`; rotation likewise. Note this is a stiffer servo than
  `as_run` (which commands `ik_scale * err`); say so in the docstring and in `DECISIONS.md`.
  Add `lift_speed_scale` support (0.5 = half speed) and `settle_delay_s` (zero-speed wait between close end and lift).

Keep the machine pure Python. Thread `hold_mode`, `lift_speed_scale`, `settle_delay_s` and `pick_center_dz` through
the recorder (`scripts/arena_mimic_go2_arx5.py`: new CLI flags with defaults that reproduce today's behaviour) and through
`q4_run.py`. Log each shared-file edit in `SHARED_CHANGES.md`.

Unit tests (`Q4/tests/test_ctrl_hold.py`, plus the existing waypoint tests must still pass: run
`python3 -m pytest policy/manipulation/go2_arx5_stack -q` before and after): a fake relative-IK arm in pure Python
with the Lab semantics (desired = current + `ik_scale * action`; the arm then moves toward the desired pose through a
spring of stiffness K and a constant external push F is added every step). Show: with `closed_loop` the pose error under a
constant push converges and stays within a stated tolerance; with `zero_delta` the pose drifts without bound (assert
the drift exceeds a multiple of the closed-loop error); with `as_run` report the equilibrium error (assert it matches
your derivation within a tolerance, and write the derivation in the test docstring). Also test the lift target rises at
the configured speed and that `settle_delay_s` and `lift_speed_scale` behave. Zero-delta holds must be impossible in
`closed_loop` (assert no zero command while the error is nonzero).

### 3. Kinematics helper `Q4/q4_kin.py` (needed by the rigid arm mode)
Pure Python/NumPy (numpy is available; there is no torch on the laptop, so keep torch out of module scope). Forward
kinematics of the ARX5 6-joint arm chain from the URDF (`data/assets/go2_arx5/go2_arx5.urdf`; parse joint origins, axes,
limits; the joint names are in `common/cerberus_description/go2_arx5_spec.py`), the geometric Jacobian, and a DLS IK step
with the same damped-least-squares formula Lab's `DifferentialIKController` uses (read
`isaaclab/.../controllers/differential_ik.py` and `differential_ik_cfg.py`; copy the formula and lambda used by the
embodiment's IK config, say where it came from). Test: FK at the zero pose and at a few random poses against an
independent computation, Jacobian against finite differences, DLS converging on reachable targets and respecting joint
limits. The runner will self-check FK against the live sim end-effector pose on the box at runtime (see 4) and refuse
to proceed if they disagree by more than 2 mm, recording that in `report.json`.

### 4. Rigid-arm Rung 1 procedure (plan C2) — `Q4/q4_rigid.py`, wired through `q4_run.py --spec-json '{"procedure":"rung1_rigid",...}'`
Goal: remove the arm controller and the planner. Arm joint position targets are written directly (absolute) and held; the
relative IK action term is not in the loop. Choose the least invasive way to bypass the action term after reading Lab 3.0's
`ManagerBasedRLEnv.step` (find it under `isaaclab/envs/`): for example a `step_rigid()` that repeats the same physics
substeps `env.step` does (apply targets, `scene.write_data_to_sim()`, `sim.step`, `scene.update`) with your own target
writer, keeping the env's own dt/decimation and counters so the trace rows line up with the existing ones. Justify the
choice in `DECISIONS.md`. Sequence per attempt (in-process resets, `trials` attempts):

1. `settle`: reset; write the arm joint state to the pre-grasp configuration (zero velocity) and set the arm targets to
   it; arm stiffness and damping are already `rigid_gain_scale` x because the runner sets `arm_drive_scale` from
   `rigid_gain_scale` before the env is built (`q4phys` applies and verifies it; you only pass the key); let the sim settle.
2. Cube placement. The plan says "cube teleported to the pad midpoint, aligned". Realise it so the cube is at rest and
   the closing axis is aligned: the preferred way is to place the ARM so the live pad midpoint coincides with the cube's
   resting centre and the closing axis is perpendicular to the cube faces (solve the pre-grasp joint configuration with
   `q4_kin` DLS from the live cube pose, the same grasp orientation convention the recorder uses: pitch and yaw
   composition, see `_compose_grasp_orientation`), because a teleported cube floating at the pad midpoint would fall under
   gravity before the pads reach it. If you instead teleport the cube, you must hold it (kinematic or gravity off) until
   contact; say which in `DECISIONS.md`. Log the offset vector between the pad midpoint and the cube centre at close start
   (the plan wants it within 8 mm along the closing axis).
3. `close`: the finger joint position targets go from open to the close target (0.0). `close_ramp_s=None` means the
   target steps immediately (same as the binary close command), a float ramps linearly over that time. Hold for the
   same number of control steps the pick script's close phase uses.
4. `hold`: `settle_delay_s` at the closed target, arm targets fixed.
5. `lift`: solve the vertical `lift_height_m` (default 0.10) ONCE with `q4_kin` DLS from the grasp configuration, in
   small increments, and replay the resulting joint targets as an absolute trajectory over `lift_height_m / (0.10 m/s *
   lift_speed_scale)` seconds. Then `top`: hold 1 s (this is what decides HELD).
6. Per control step, write a trace row (TRACE_SCHEMA), including live cube pose, pad world positions, finger state, arm
   tracking error, and per-step contact normals through the existing probe (`docs/arena_spike/q3/q3_contacts.py`, owned
   by `q4phys`'s lookup fix; call it, do not rewrite it).
The measure of the close-time "rise" in this mode is the end-effector height change from close start to close end, the same
definition `parse_trace` uses for E4 (read it), so G0 is comparable with E4's 21 to 26 mm.

Tests (`Q4/tests/test_ctrl_rigid.py`): with a fake env/robot/sim object exposing the attributes you use, run the whole
sequence on CPU and assert: the phases occur in order with the right step counts; targets are absolute and never derived
from the measured pose; the lift trajectory is monotone in z and reaches `lift_height_m` within 1 mm in FK; ramp vs step
close; `settle_delay_s`; the offset vector is logged; stills hooks are called three times per attempt with the right
labels (pregrasp, close_end, lift_top). Include a test that the runner does NOT import `isaaclab` at module scope.

### 5. The runner `Q4/q4_run.py` (CONTRACT 3.3)
CLI and artefact names exactly as in CONTRACT 3.3. `procedure="pick_pipeline"` wraps the same Arena record path that
`docs/arena_spike/q3/q3_arena_run.py` wraps (read it: it patches the cfg between `_compose_env` and `gym.make`, installs a
per-step probe, and writes `physics_dump.json`); reuse it by import where you can, or call its functions; do not fork the
logic. Use `q4_physics.apply_physics_overrides` (cfg stage) and `install_runtime_physics`, `observe_physics`,
`verify_physics` (built-env stage) from `q4phys` (CONTRACT 3.2; until `Q4/q4_physics.py` exists, import it lazily and
fall back to q3's `apply_overrides` and `q3_readback` with a clear log line, so you can test now). The read-back gate
runs after the env is built and before the first trial: if `verify_physics` is not ok, write `readback.json`, exit 3, run
no trial. Also write `arm_error.jsonl` (per control step: arm joint error per joint, and in `pick_pipeline` the IK action
magnitude position and rotation, and the hold mode in force). Call the stills recorder at the phase boundaries in both
procedures (`pregrasp`, `close_end`, `lift_top`), through `q4_stills.StillsRecorder` when it exists, as a no-op when
`stills` is false or the module is missing; a stills failure must never stop a trial.
Mount z (`mount_z_m`) and `pick_center_dz`: find how the planner/embodiment places the arm base (`DEFAULT_ROBOT_XY`, root
z, `grasp_z_offset`, and whatever the recorder uses for the "0.07" riser/mount). If the mount can be set in-process, support
it; if not, make the runner exit with a documented `NOT SUPPORTED: mount_z_m` outcome (exit code 3, reason in
`readback.json`) and say so in `status/ctrl.md`. Do not invent.

Tests (`Q4/tests/test_ctrl_run.py`): run `q4_run.py`'s logic against a fake env through every exit code path (0, 3, 4),
verify the artefact set and names, and that the trace rows parse with `q3_arena_driver.parse_trace` (import it) into
attempts with sensible rise values for a fake rise.

## Out of scope
Physics knobs, read-back checks, stills implementation (`q4phys`); ladder rules, the driver, the box session script
(`q4driver`); analysis plots (`q4reads`). Do not create or modify specs in `Q4/q4_specs.py`; if you need a key renamed,
use the changelog in CONTRACT.md and tell the coordinator in your status file.

## Finish
Update `Q4/status/ctrl.md` (done, not run, blocked, exact test commands, attribute chains, what could only be tested
with fakes and therefore must be watched on the first box run). Commit your paths. Final message per CONTRACT rule 11.
