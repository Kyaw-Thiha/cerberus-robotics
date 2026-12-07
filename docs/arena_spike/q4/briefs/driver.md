# Brief — q4driver (plan item C7: the ladder driver, rules, budget, fake run, box session, preflight)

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

You are `q4driver`. Read `PLAN.md` (all of it; sections 4, 5 and 7 are your spec) and `CONTRACT.md` (all of it) first. You
own the orchestration: the table of named variants, the branch rules between rungs, the budget, the result writers and
uploads, the fake end-to-end run, the box session script, the preflight. `Q4` = `docs/arena_spike/q4`. You depend on
two seams that other agents implement concurrently: `q4_run.py` (`q4ctrl`, CONTRACT 3.3) and `q4_physics.py` (`q4phys`,
CONTRACT 3.2). You never wait for them: you write against the contract, and your fake runner `q4_fake_run.py` stands in
for `q4_run.py`. When their real files appear, read them and check the seam still matches the contract; mismatches go
into `status/driver.md` under "Needs from others" (and the coordinator reads that file).

The Q3 driver is your model and your building block. Read first: `docs/arena_spike/q3/q3_arena_driver.py` (variant table,
`parse_trace`, summaries, upload after each variant, the E-series rules), `q3_e_rules.py` (rule functions with constants),
`q3_launch.py` (`launch_with_crash_retry`), `verdicts.py` (tags and HELD), `upload.py`, `q3_arena_fake.py` and
`tests/test_e_driver_gate.py` (how the Q3 gate ran the real driver, writers, read-back and rclone against a fake env and a
local-directory remote named `r2`), `box_session.sh`, `BOX_HANDOFF.md` (sections 1, 3, 4, 7a, 7b, 8, 9). Import them; do not
copy their code. If a Q3 function is wrong for Q4, wrap it and say why in `DECISIONS.md`, or fix it minimally with a
`SHARED_CHANGES.md` line.

## 1. `Q4/q4_specs.py` — the named variants (CONTRACT 3.1)

One dict per variant, one function `get(name) -> spec`, one `RUNGS` structure. Fixed names from PLAN section 4:

* Rung 1 (`procedure="rung1_rigid"`, `rigid_gain_scale=10`, `cube_start="pad_midpoint"`, normal cube, drive 1e3, wedge hulls
  unless stated): `G0` current settings; `G1` `close_ramp_s=2.0`; `G2` `asset="padboxes"` (5 mm); `G3` pad and cube friction 2.0,
  `combine="max"`; `G4` gripper stiffness 3e3 and effort 150 (damping unchanged); `G5` `solver=true`; `G6` `contact_offset=0.01`,
  `rest_offset=0.0`; `G7` `ccd=true` plus `dt`/`decimation` from `q4_physics.g7_spec_fragment()` (if that function does not exist
  yet, read the base values from `~/cerberus-results/q3_e/E4/physics_dump.json` and keep a TODO that the test pins); `G8` = G1+G2+G3+G4+G5+G6+G7
  merged (write the merge as code that unions the knob fragments, and test that G8 contains every fragment); leave-one-out
  `G8-G1`...`G8-G7` generated from the same fragments; the follow-up variants named in the branch table below.
* Rung 2 (`procedure="pick_pipeline"`, the physics config Rung 1 selected, applied by merging its fragments): `K0` `hold="zero_delta"`
  per the plan, but note CONTRACT section 5 and `cpu_findings/c0_hold_audit.md` when it appears: the real as-run hold may already
  be a servo. Define `K0` exactly as PLAN says (`hold="zero_delta"`), and ALSO define `K0_as_run` (`hold="as_run"`) as one of the
  at most two extra variants of rung 2; the K0 rule below uses `K0`'s result as PLAN says, and the report prints both. `K1`
  `hold="closed_loop"`; `K2` `hold="closed_loop"`, `arm_drive_scale=3`; `K3` `hold="zero_delta"`, `arm_drive_scale=3`.
* Rung 3: `R3_off0`, `R3_off-0.012`, `R3_off-0.019` (`pick_center_dz`), `R3_timing` (`settle_delay_s=0.3`, `lift_speed_scale=0.5`), and
  `R3_mount0.0` / `R3_mount0.07` (`mount_z_m`), the last two only when the planner or grasp targets assume the mount at z 0.0 (read how
  `q4ctrl` documents it in `status/ctrl.md`/`TRACE_SCHEMA.md`; if the runner reports NOT SUPPORTED, the variant is NOT RUN and logged).
* Rung 4: `ACCEPT10` = the committed config, `trials=10`, `procedure="pick_pipeline"`, the normal cube.
* Rung R: `REF_LAB`: Lab's own Franka lift (or stack) reference, unmodified, 10 attempts. Look at `docs/arena_spike/lab_lift_check.py`
  and what `q4reads` finds in `cpu_findings/c4_provenance.md`. If no unmodified Lab reference can be launched from this repo on the
  image, implement the branch and the specs, make the real-mode launch return a `NOT AVAILABLE` result with the reason, and make the
  rule treat it as an uncovered case: STOP and report. Do this part last.

## 2. `Q4/q4_rules.py` — the branch rules, pure functions with constants at the top

Inputs are per-variant trial lists (as `parse_trace` + `verdicts.trial_tags` give them: `rise_mm`, `HELD`, tags). A variant is
"HELD in n of 3" by counting trials with the HELD tag (check `verdicts.HELD_*` against the PLAN definition: cube rises >= 8 cm
and stays within 1 cm of the pad midpoint for 1 s; the Q3 constants match it, state that in a test). "Rise" for a variant is
the mean of its trials' `rise_mm` unless the PLAN says otherwise (the Q3 E-series used the max for its thresholds; the
plan's K-rules are stated per variant; use the mean and state that choice in `DECISIONS.md`; report the max and range too).

Rung 1 branches (after G0..G8 are done):
1. G0 HELD in >= 2 of 3 -> `GOTO rung2` with G0 physics.
2. else if any of G1..G7 HELD >= 2 of 3 -> adopt the one with the most HELD trials (ties: lowest mean rise, then lowest index); `GOTO rung2` with it.
3. else if only G8 HELD >= 2 of 3 -> run leave-one-out `G8-G1`..`G8-G7` (7 variants); the knobs whose removal still HOLDS are unnecessary; run ONE
   verification variant `G8_min` with all unnecessary knobs removed (counts as one of rung 1's extra variants); if it HOLDS adopt it, else adopt G8; `GOTO rung2`.
4. else (nothing HELD, including G8): classify the dominant tag across G8's trials (and, for context, all variants): in this priority order
   `PENETRATION` -> run `G2_10mm` (G2 with `pad_box_thickness_mm=10`); `EXPELLED` -> run `G2G3` (pad boxes + friction 2.0, normals logged; one combined variant
   that stands for the plan's "rerun G2 and G3"; log the reading in `DECISIONS.md`); `BLOCKED` with the cube slipping (HELD false, cube displacement during
   the lift above threshold) -> run `G34x10` (friction 10.0 and gripper stiffness/effort x10 = 1e4 / 500 N) and then `G34x10_half` (the same with
   `lift_speed_scale=0.5`). At most TWO extra variants per rung in total; log each. If one of them HOLDS (>= 2 of 3), adopt it and `GOTO rung2`. If none
   explains it (no tag matched, or the extras do not hold) -> `GOTO rungR`.

Rung 2 branches (after K0..K3, physics from rung 1):
1. K0's mean rise under 10 mm -> `STOP` ("failure not stable": report the per-trial spread and what differed between K0 and E4 using the spec diff).
2. else if K1 or K2 has mean rise under 5 mm AND HELD >= 2 of 3 -> the hold was the bug; commit that variant's config; `GOTO rung4`.
3. else if K1 and K2 both have mean rise >= 15 mm and G0 HELD (rung 1 G0 HELD >= 2 of 3) -> run the extra variant `K_absIK` (absolute-mode IK, only if the
   action config supports it: `q4ctrl` documents whether it does; if not, mark it NOT SUPPORTED and say so), log arm joint error and IK action magnitude
   from `arm_error.jsonl`, then `STOP` and report (the plan says "report").
4. else if the rise is gone (K1 or K2 mean rise under 5 mm) but not HELD >= 2 of 3 -> `GOTO rung3`.
5. anything else (for example rise between 5 and 15 mm, or K1/K2 rise >= 15 mm while G0 did not hold) -> `STOP_UNCOVERED`: the plan says stop and report;
   write exactly which numbers fell in the gap. No improvisation.

Rung 3: run the variants of section 1; also compute and log the cube-centre-to-pad-midpoint offset vector at the moment of the close for every trial
(flag when the component along the closing axis exceeds 8 mm; log which limit binds for the lowest reachable offset when a commanded offset is not
reached); pick the best by HELD count then lowest mean rise, commit that config, `GOTO rung4`.

Rung 4: `ACCEPT10` at the committed config: PASS iff HELD >= 5 of 10. PASS writes `committed_config.json` (the full effective spec and the git commit) and
`ACCEPTANCE_PASS`; FAIL writes `ACCEPTANCE_FAIL` with the table. After a PASS the post-acceptance work (annotate, generate demos, HDF5, LeRobot version
check, upload) is NOT part of this driver; write the exact commands the coordinator will use into `BOX_HANDOFF_Q4.md` as a clearly-marked TODO section
(find them from W2a's scripts if they exist: `scripts/record_scripted_demos_go2_arx5.py`, `scripts/arena_mimic_go2_arx5.py` subcommands, `docs/arena_spike/lerobot_check.py`).

Rung R: 5 of 10 or more HELD -> report "stack fine, our asset/collider/gripper setup is wrong; continue rung 1 deeper" and `STOP`; under 5 of 10 -> `STOP`
with the verdict "stack is the problem: go to Track B item 4 (W2a revival)". Both stops are final for this driver.

Every rule function returns a small dict `{"decision": ..., "next": ..., "adopt": ..., "reason": ..., "evidence": {...}}`; the driver logs and persists it. Any
result no rule covers returns `STOP_UNCOVERED`. Write one unit test per branch and per boundary (exactly 2 of 3, exactly 5 mm, 10 mm, 15 mm, exactly 5 of 10).

## 3. `Q4/q4_budget.py`

From `session_start_epoch` (the box CREATE time), now, price (`1.086559` USD/h default, overridable), and caps 2.5 h and 2.7 USD (plan section 5, constants at the top):
`elapsed_h`, `spent_usd`, `remaining_h`, `remaining_usd`, `fraction_used` (the larger of the two), `at_80_percent()` and `exhausted()`. The driver checks it before
every launch and before every relaunch of a crashed Kit process (a crash chain costs its real seconds). At 80% of either number: skip to rung 4 with the best known
config (or write the report if there is none); at 100%: stop. Estimated costs per variant for the gate: take them from the Q3 notes (about 3-5 minutes
per variant) plus the Rung 1 process start (Kit start ~35-60 s per launch), as constants you can change. Tests: boundaries at exactly 80% and 100% for both numbers; the USD cap binds first
at this price (2.7 / 1.086559 = 2.485 h); a clock injected for tests.

## 4. The driver `Q4/q4_ladder_driver.py` and the fake run `Q4/q4_fake_run.py`

CLI: `--mode real|fake|dry-run`, `--out DIR`, `--r2-target`, `--session-start-epoch`, `--cap-h 2.5 --cap-usd 2.7`, `--only NAME[,NAME]` (honoured, like Q3's fixed
`--only`), `--resume` (reads `ladder_state.json`), `--from-rung N`, `--stills/--no-stills`. Behaviour:

* One process per variant (Kit is flaky at startup): launch `q4_run.py` through `q3_launch.launch_with_crash_retry` (exit 139 startup crash, up to 3 launches per
  logical attempt, 5 s apart; every launch recorded in `launches.json`); environment `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1` for every launch.
* The GPU gate before EVERY launch: `nvidia-smi -L` through the image entrypoint AND a torch check
  (`docker run --rm --gpus all --entrypoint /isaac-sim/python.sh IMG -c "import torch;print(torch.cuda.is_available())"`); in real mode implement it as a function that
  shells out; in fake/dry-run it is injectable and tested. If a variant dies in under 5 s with `No CUDA GPUs are available` in its log, relaunch it ONCE (log it; it is not a trial).
  If the torch check prints False while nvidia-smi is healthy, STOP the ladder with a clear message (this is the box 1204088 failure).
* The runner's exit code 3 (read-back failed, or NOT SUPPORTED) marks the variant NOT RUN with the reason from `readback.json`; the ladder continues where a rule allows and
  treats the variant as missing otherwise (a missing G0 or K0 is a STOP).
* After each variant, with the REAL code: parse the trace (`q3_arena_driver.parse_trace`), compute per-trial rise, tags (`verdicts.trial_tags`), HELD, separation, cube displacement,
  the offset vector at close start; write `<variant>/summary.json` (spec, per-trial metrics, tags, rise stats, readback summary, launches, stills status) and upload summary,
  readback, physics dump, trace, report, arm_error, contact normals and stills IMMEDIATELY (`upload.upload_file/upload_tree`) before the next variant; then update and upload `ladder_state.json` and
  a running `ladder_results.md` table (per variant, per trial: rise mm, HELD, tags) — this table is section 2 of the final report.
* Stills failing (OOM) must never fail a variant: if a variant crashes during stills, relaunch it ONCE with `--no-stills`, mark stills NOT RUN.
* `dry-run` prints and writes the planned launch commands, the gate commands, the upload commands and the decision path for a supplied fake series, executing nothing.
* `fake` mode: `q4_fake_run.py` stands in for `q4_run.py`, writes the SAME artefact names with synthetic but schema-valid data driven by a scenario table you define
  (including scenarios for every branch below), and the driver code path, the writers, the verdict code and the rclone upload (to a local-directory remote named `r2`,
  as `tests/test_e_driver_gate.py` does) are the REAL ones. A fake that bypasses the writers does not count. Scenarios, one test each (real driver, fake runner, assert on
  the decision path AND the files on the fake remote): G0 holds -> K rules -> acceptance pass; G0 fails and G3 holds; only G8 holds -> leave-one-out -> `G8_min`; nothing
  holds with PENETRATION / EXPELLED / BLOCKED+slipping / untagged -> extras -> rung R; K0 under 10 mm -> STOP; K1 fixes -> rung 4 pass and fail; K1/K2 stay >= 15 mm with G0 held -> `K_absIK` -> STOP;
  rise gone not held -> rung 3 -> rung 4; uncovered gap -> STOP_UNCOVERED; budget at 80% mid-rung 1 -> jump to rung 4 with the best known config; budget exhausted -> stop;
  Kit startup crash then success; crash x3 -> NOT RUN; CUDA failure in under 5 s -> single relaunch; torch False -> stop; `--resume` after a kill picks up exactly where it stopped.

## 5. The box session `Q4/q4_box_session.sh` and `Q4/BOX_HANDOFF_Q4.md`

Modelled on `docs/arena_spike/q3/box_session.sh`: arguments `<R2_BUCKET> <R2_PREFIX> <SESSION_START_EPOCH> <CAP_H> <CAP_USD>`; no defaults for bucket/prefix; credentials only via the scoped rclone
config mounted into the container (never read `.env`, never print the config); steps `prep` (assets md5, torch CUDA, `pxr.Usd`/`UsdPhysics`, asset list including `go2_arx5_padboxes10.usd` if it exists),
the GPU gate, `ladder` (the driver in real mode), `sweep` (rclone copy of the host data dir after EVERY step), and finally an optional `video` step: only after all data is uploaded, only if no
earlier Kit process is alive and at least 0.15 h of the cap remains; it records one attempt of K0 and one of the best variant, close side view plus a wider view, 640x360, slowed 0.25x
(adapt `q3_video.py`; write the video plan from the ladder verdict); on an out-of-memory failure retry once at lower resolution with one camera; then stop. A box-side poweroff timer is the coordinator's job,
not yours. Provide `--dry-run` (prints every command it would run, runs none) and make `bash -n` pass; test the dry run in a pytest (subprocess). `BOX_HANDOFF_Q4.md` is for the coordinator: the one command, what to ship
to the box (code, the three assets plus the 10 mm asset with md5s), image and install steps (copy what is still true from Q3's handoff), what each step proves, the R2 layout, the kill-safe design, the
expected wall-clock, budget arithmetic, the postmortem lessons (7a, 7b) applied, and the first five minutes checklist.

## 6. Preflight `Q4/q4_preflight_attrs.py`

Same pattern as `docs/arena_spike/q3/q3_preflight_attrs.py` (it imports `scripts/host/preflight_ga_api.py`): scans every Q4 file that reads Lab data (`q4_run.py`, `q4_rigid.py`, `q4_physics.py`, `q4_readback.py`,
`q4_stills.py`, `q4_hold.py`, `q4_kin.py`, your own) plus the shared files they use, against `--lab-root /home/kevin/cerberus-q-scratch/lab/source`. Also read the "Attribute chains" sections that `q4ctrl` and `q4phys`
write in their status files and check those chains explicitly (the shared checker only understands `<receiver>.data.<attr>`; extend your wrapper for the others by grepping the Lab tree for the attribute name and
reporting any with zero hits). Run it when their code exists and again at the end. Save the output to `Q4/evidence/preflight_ga_api_q4.txt`; 0 missing is the gate.

## Order of work and priorities

1. specs + rules + budget with their unit tests (these need nothing from anyone); commit.
2. the driver and the fake runner, the scenario tests; commit.
3. box session script + dry run test + the handoff document; commit.
4. preflight (when the others' code exists), then re-run everything once more after the others' last commits: `python3 -m pytest docs/arena_spike/q4/tests -q` (the whole Q4 test directory,
   not only yours) plus `docs/arena_spike/q3/tests` and `common/cerberus_compat/tests` (the Q3 baseline was 211 passed, 2 skipped).
5. last: rung R and the video step.

## Finish
`Q4/status/driver.md` complete (done, NOT RUN, blocked, test commands and counts, what was only tested with a fake and must be watched on the first box run). Commit. Final message per CONTRACT rule 11.
