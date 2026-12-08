# BOX_HANDOFF_Q4 — the Q4 grasp ladder (2026-12-07)

Written by `q4driver`. Everything here is CPU-verified on the laptop; nothing in this track creates, deletes or
SSHes into a box. Read §1, §8 and §9 before starting. The whole run is ONE command.

## 1. The one command (from the repo checkout on the box)

```bash
cd ~/cerberus-q4                      # the s17-q3 checkout at the coordinator's commit, assets copied in (§2)
bash docs/arena_spike/q4/q4_box_session.sh <R2_BUCKET> <R2_PREFIX> <SESSION_START_EPOCH> 2.5 2.7
```

* `<R2_BUCKET>` and `<R2_PREFIX>` are required and are not secrets. Everything lands under `<PREFIX>/`.
* `<SESSION_START_EPOCH>` is the box **create** time: `$(date -d '2026-12-07T12:00:00Z' +%s)`. The driver subtracts it
  from `time.time()`; passing the script start instead overstates the remaining budget by the setup minutes.
* `2.5 2.7` are the PLAN section 5 caps (hours, USD) and are also the driver's defaults. Do not raise them here.
* `--dry-run` as the sixth argument prints every docker/rclone command and runs none (CPU-tested, §10).

The only credential is the scoped rclone config mounted read-only at `/run/secrets/q4-rclone.conf`; the script exports
`RCLONE_CONFIG` and `Q4_R2_TARGET=r2:<bucket>/<prefix>`. **The host file `~/.config/rclone/rclone.conf` must be the
scoped file** (the ops ship helper installs it there); do not use a personal full-access config. There is no repo
`.env` on the box; nothing secret is printed.

## 2. What to ship

Branch `s17-q3` at the coordinator's commit, plus these **gitignored** assets in `data/assets/go2_arx5/` (the URDF's
mesh paths point at the laptop's `third_party/`, so they cannot be rebuilt on the box):

| file | bytes | md5 (MEASURED on the laptop, 2026-12-07) |
|---|---|---|
| `go2_arx5_patched.usd` | 13,016,856 | `44b8980a9fe63dfdbc1b4d41f3cf6e87` |
| `go2_arx5_padboxes.usd` | 12,879,180 | `54ff359dc7b03235abf98e22434606e8` |
| `go2_arx5_padboxes10.usd` | 12,879,314 | `4c91c7da7077eea9b9bbd9bc5250b325` |
| `go2_arx5.urdf` | 25,965 | `8a3480aa7aa9c3df7dc1376415bdf856` |

`go2_arx5_padboxes.usd` must be the 2026-12-07 build (Q3 `BOX_HANDOFF.md` §2: all four finger hulls deactivated; the
read-back gate rejects an older build). `go2_arx5_padboxes10.usd` is the 10 mm build `q4phys` made for the
PENETRATION follow-up; `prep` warns if it is absent and only the `G2_10mm` branch is then NOT RUN.

Q4 code that matters: `docs/arena_spike/q4/{q4_ladder_driver.py, q4_run.py, q4_rigid.py, q4_hold.py, q4_kin.py,
q4_physics.py, q4_readback.py, q4_assets.py, q4_specs.py, q4_rules.py, q4_budget.py, q4_stills.py, q4_trace.py,
q4_video.py, q4_box_session.sh}`, the Q3 modules the driver imports (`q3_arena_driver.py`, `q3_launch.py`,
`verdicts.py`, `upload.py`), `scripts/arena_mimic_go2_arx5.py`, `policy/manipulation/go2_arx5_stack/waypoints.py`
and `common/cerberus_compat/contact_geometry.py`.

## 3. Image and launch environment

Same image as Q3: `kevinkyawthiha/cerberus-remote-v6:v6-ga` (Ubuntu 24.04 host, Docker, working NVIDIA driver). No
install inside the image: `/isaac-sim/python.sh`, torch+CUDA, `usd-core`/`PhysxSchema`, `rclone`, numpy, imageio's
ffmpeg and the Lab 3.0 stack are already there.

The image entrypoint is `/start.sh`, so a plain `docker run IMG nvidia-smi` HANGS; always override the entrypoint
(the script does):

```bash
docker run --rm --gpus all --entrypoint nvidia-smi kevinkyawthiha/cerberus-remote-v6:v6-ga -L
```

Every container gets `OMNI_KIT_ACCEPT_EULA=YES CERBERUS_DRIVER=warp LW_API_ENDPOINT=... OPENBLAS_NUM_THREADS=1
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONFAULTHANDLER=1` (the box 1204007 startup-crash remedy), the repo at
`/workspace/cerberus`, the host data dir at `/workspace/cerberus-data/s17/q4`, and the rclone config read-only.

Operator finding (box 1204007): the image pull is interrupted by the driver reboot; re-run `docker pull` after the
reboot before the GPU gate.

## 4. Steps, what each proves, expected wall clock

| step | what runs | expected | proves |
|---|---|---|---|
| `prep` | asset md5s (+ the 10 mm asset), `torch.cuda`, `pxr.Usd/UsdPhysics`, `q4_physics` import | 1-2 min | the three/four assets are the pinned builds and the interpreter can read USD |
| `gate` | `nvidia-smi -L` AND `torch.cuda.is_available()` in the image | <1 min | the GPU answers *and* torch sees it (the box 1204088 failure stops here) |
| `ladder` | `q4_ladder_driver.py --mode real` | 40-110 min | the ladder (below), one Kit process per variant, upload after each |
| `sweep` | `rclone copy` of the host data dir | <1 min | runs after every step, so logs survive a container death |
| `video` | `q4_video.py`, one process per plan entry | 3-9 min | one attempt of K0 and one of the best variant, only if ≥ 0.15 h remain. Capture is real (`q4_run.py` honours `capture_dir/width/height/single`, `a6521ec`). `q4_video.py` returns **4 = RTX OOM** (the step retries once at 480×270, single camera) and **5 = no capture support/failure** (the step logs `video NOT AVAILABLE` and does not retry). Both procedures capture stills (`stills/attempt_XX_*`) |

`prep` stops the session (exit 3) on `PREP_FAILED`; `PREP_OK_WITH_WARNINGS` means assets+torch+Usd are fine and only
the bare-interpreter `PhysxSchema` check (and possibly a missing optional 10 mm asset) is unverified.

## 5. The ladder, variant by variant

Common: fixed base, normal cube (0.048 m measured), gripper drive 1e3/1e2/50 requested and read back, 3 trials each.

Rung 1 removes the controller and the planner (`procedure="rung1_rigid"`, cube teleported to the pad midpoint, arm
joint targets absolute, arm stiffness+damping x10, read back):

| name | question |
|---|---|
| G0 | current settings: does the gripper itself hold? |
| G1 | slow close ramp 2 s |
| G2 | flat 5 mm pad boxes instead of the wedge hulls |
| G3 | pad and cube friction 2.0, combine max |
| G4 | gripper stiffness 3e3, effort 150 N |
| G5 | solver position 64 / velocity 16 (scene + articulation) |
| G6 | finger contact offset 0.01, rest offset 0 |
| G7 | half physics dt (2x substeps, same 0.05 s control step). CCD is NOT APPLIED: Lab 3.0 disables it with GPU dynamics (`q4_physics.py:22-24`); requesting it would make G7/G8 NOT RUN |
| G8 | all seven together |

Follow-ups, only as the rules ask (at most two per rung): `G8-G1..G8-G7` (leave-one-out), `G8_min`, `G2_10mm`, `G2G3`,
`G34x10`, `G34x10_half`.

Rung 2 puts the controller back (COORDINATOR UPDATE 2026-12-07, `cpu_findings/c0_hold_audit.md`: the real pipeline is
already a closed-loop servo, so `K0` is `as_run`, the actual current behaviour):

| name | hold | arm gains |
|---|---|---|
| K0 | `as_run` (control; must reproduce 21-26 mm) | x1 |
| K0z | `zero_delta` (the plan's literal hold) | x1 |
| K1 | `closed_loop` (C1) | x1 |
| K2 | `closed_loop` | x3 |
| K3 | `as_run` (E3's intent) | x3 |
| K3z | `zero_delta` | x3 |

`K_absIK` only if K1 and K2 both stay ≥ 15 mm while G0 held; it is a spec key `ik_mode="absolute"` and is NOT RUN if
the action config rejects it.

Rung 3 (`R3_off0`, `R3_off-0.012`, `R3_off-0.019`, `R3_timing` = settle 0.3 s + half-speed lift, `R3_mount0.0`,
`R3_mount0.07`) only when the rise is gone but nothing holds. Rung 4 is `ACCEPT10` (10 attempts, PASS iff ≥ 5 HELD).
Rung R is `REF_LAB` (Lab's own reference): `q4_specs.lab_reference()["available"]` is False today, so real mode
returns NOT AVAILABLE and the rule stops and reports — that is the implemented branch, not a crash.

## 5b. What "HELD" means here (read before reading a result)

The tag is `verdicts.trial_tags`' `HELD`, inherited unchanged from Q3: the cube rises ≥ 8 cm, its centre is within
1 cm of the pad midpoint **at the top row**, and `stable_s ≥ 1 s` where `stable_s` only checks z. The 1 cm radius is
therefore checked at ONE instant. Every per-trial row carries `held_strict` next to `held`: it requires every row of
that 1 s window to stay within 1 cm (`lift.pad_mid_dist_window_max_m`), and `summary.json`'s `held_definition` says so.
The Q3 tag is deliberately NOT changed (CONTRACT 3.4/verdicts), so a cube that drifts out and back inside the second
can still be tagged HELD; the strict flag is the tighter reading and must be quoted with the tag in the report.

## 6. R2 layout

```
<PREFIX>/gate.json                         # nvidia-smi + torch answer
<PREFIX>/<VARIANT>/spec.json               # the exact spec sent to the runner
<PREFIX>/<VARIANT>/summary.json            # spec, per-trial rise/tags/HELD, read-back summary, launches, stills
<PREFIX>/<VARIANT>/readback.json           # requested vs observed from the built env (q4_readback.verify)
<PREFIX>/<VARIANT>/physics_dump.json       # built env: actuator gains, dt/decimation, solver, cube, sensor
<PREFIX>/<VARIANT>/trace.jsonl             # recorder rows (+ live cube position), arm tracking per step
<PREFIX>/<VARIANT>/arm_error.jsonl         # per-step arm joint error and IK action magnitude
<PREFIX>/<VARIANT>/contact_normals.jsonl   # per-step raw contacts
<PREFIX>/<VARIANT>/report.json             # runner report (attempt statuses)
<PREFIX>/<VARIANT>/stills/attempt_XX_{pregrasp,close_end,lift_top}.png
<PREFIX>/<VARIANT>/run.log, launches.json  # every launch, rc, seconds, crash signature, CUDA relaunch
<PREFIX>/ladder_state.json                 # resumable state (series, decisions, phase, budget)
<PREFIX>/ladder_results.md                 # the per-variant/per-trial table (report section 2)
<PREFIX>/ladder_verdict.json               # decisions, committed config, acceptance, budget, gate
<PREFIX>/video_plan.json                   # K0 + best variant, run flag from the remaining budget
<PREFIX>/ACCEPTANCE_PASS|ACCEPTANCE_FAIL, committed_config.json
<PREFIX>/video/<NAME>/attempt_00*.mp4, video_summary.json
<PREFIX>/{prep,gate,ladder,video_*,session}.log
```

## 7. Kill-safe design and resume

* One Kit process per variant. The runner writes `trace.jsonl`/`report.json`; the driver parses them, writes the
  variant `summary.json`, uploads every artefact (summary, read-back, dump, trace, report, arm_error, contacts,
  stills, run.log, launches) and then `ladder_state.json` + `ladder_results.md` **before the next variant starts**.
  A crash loses at most the variant in flight.
* `ladder_state.json` is written after every variant and uploaded. On a new box/process:
  `q4_ladder_driver.py --mode real --out <same data dir> --resume ...` skips every variant already in the state and
  continues at the saved phase (a crashed variant is retried; a completed one is not). `q4_box_session.sh` adds
  `--resume` automatically when `<data dir>/ladder_state.json` exists, and `--resume` keeps the saved session start
  unless a new `--session-start-epoch` is passed explicitly (so the budget does not reset).
* The runner never writes `summary.json`; the driver derives it, so a stale summary cannot masquerade as a result.
* `contact_normals.jsonl` is streamed by the runner, so it survives a mid-variant crash.
* `--only NAME[,NAME]` runs just those variants and does not branch (for a manual probe).

## 8. First five minutes on the box

1. `prep` prints the md5s (compare with §2), `torch cuda True <gpu>`, `pxr.Usd/UsdPhysics import ok`, and
   `PREP_OK`/`PREP_OK_WITH_WARNINGS`/`PREP_FAILED`. Only `PREP_FAILED` stops.
2. `gate` prints `GATE_OK` or `GATE_FAILED torch says CUDA unavailable ...` — if the latter, stop; do not burn launches
   (box 1204088).
3. `ladder` logs `launch G0: ... env={'OPENBLAS...'}` then `G0: held n/3 mean rise ... mm`. A Kit startup crash is
   relaunched automatically (≤3 launches, 5 s apart) and is not a trial; three crashes mark the variant NOT RUN.
4. Any `READ-BACK NOT OK` line means an override did not apply; that variant is NOT RUN (G0/K0 NOT RUN stops the
   ladder, others continue where a rule allows).
5. The GPU gate runs before EVERY launch; a `torch.cuda.is_available() is False` stops the ladder with a clear reason.

## 9. Budget arithmetic (PLAN section 5)

* Caps: **2.5 h AND 2.7 USD** from the box create epoch, price **1.086559 USD/h**. The driver refuses to start a
  variant whose estimate does not fit (`Budget.can_start`), not only at 80 %/100 %.
* Launch timeout: **1800 s per variant, 3600 s for ACCEPT10**; a run cut at the timeout (rc 124) is NOT RUN/partial and
  never feeds a rule. A variant that writes fewer trials than requested is also NOT RUN (no rule sees it). 2.7 / 1.086559 = **2.4849 h**, so
  the money binds first; the driver's `fraction_used` is the larger of the two fractions.
* Estimates used by the gate: 0.06 h per rung-1 variant, 0.07 h per pipeline variant, 0.20 h for `ACCEPT10`,
  0.15 h for the video. Kit start (35-60 s per launch) is inside those numbers.
* Checked before every launch and before every relaunch of a crashed Kit process (a crash chain costs its real
  seconds). At 80 % the ladder skips to rung 4 with the best known config (or writes the report if there is none); at
  100 % it stops.
* The box `prep`+gate+image pull are outside the driver's estimate; start the clock at the create time, not at launch.

## 10. CPU verification already done (run these again if anything changed)

```bash
python3 -m pytest docs/arena_spike/q4/tests -q
python3 -m pytest docs/arena_spike/q3/tests common/cerberus_compat/tests -q   # Q3 baseline 211 passed, 2 skipped
bash -n docs/arena_spike/q4/q4_box_session.sh
bash docs/arena_spike/q4/q4_box_session.sh b p $(date +%s) 2.5 2.7 --dry-run   # prints, runs nothing
python3 docs/arena_spike/q4/q4_preflight_attrs.py                              # 0 missing is the gate
```

The fake gate runs the REAL driver, writers, verdict code and rclone upload (a local-directory alias remote named
`r2`) through `q4_fake_run.py`, which writes the same artefact names and passes the REAL `q4_readback.verify`. The
scenarios cover every branch in `q4_rules.py`, the budget jump/stop, Kit crash x1/x3, the fast CUDA relaunch, the
torch-False stop, the stills OOM retry, the read-back NOT RUN and resume.

Measured on the laptop at the last commit: `docs/arena_spike/q4/tests` **223 passed**; Q3 + `common/cerberus_compat`
**211 passed, 2 skipped**; preflight **41 chains, 0 missing**; box-session dry run rc 0. The real Kit build, the
contact probe, stills and video are NOT RUN until the box exists.

## 11. Post-acceptance work (clearly TODO; NOT part of the driver)

Only after `ACCEPTANCE_PASS` (≥ 5 of 10 HELD). The driver stops there by design. From the same container, in the
repo, with `OPENBLAS/OMP/MKL_NUM_THREADS=1`:

```bash
# 1. scripted demos through the real pipeline (the committed config's knobs as flags)
/isaac-sim/python.sh scripts/arena_mimic_go2_arx5.py record --num_demos 10 --overwrite
# 2. annotate (datagen_info + subtask signals)
/isaac-sim/python.sh scripts/arena_mimic_go2_arx5.py annotate --overwrite
# 3. generate more demos (Isaac Lab Mimic)
/isaac-sim/python.sh scripts/arena_mimic_go2_arx5.py generate --overwrite
# 4. HDF5 -> LeRobot and the version question (v2.1 written by Arena's converter vs v3.0 that LeRobot 0.7.1 wants)
python3 docs/arena_spike/lerobot_check.py --hdf5 <generated.hdf5> --out-dir <dir> --report <json>
```

The exact flags for `record` that reproduce the committed config (`close_ramp_s`, `hold`, gains, offsets) are NOT
wired into `arena_mimic_go2_arx5.py`; if `q4ctrl` did not add them, pass what exists and record the difference in the
report — do not silently claim the committed config ran. Each step uploads with `rclone copy <dir> $Q4_R2_TARGET`.

## 12. Secrets

No `.env`, key or rclone config content was read, printed or committed by this track. The box gets only the scoped
rclone config. If a key-like value is ever seen, append one line to `Q4/KEYLIKE.md` and repeat nothing.
