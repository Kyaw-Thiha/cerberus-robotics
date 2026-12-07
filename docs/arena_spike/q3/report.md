# Track Q3 final report — E-series NOT RUN (Kit launch crash); CPU evidence only

Branch `s17-q3`, worktree `/home/kevin/Documents/Projects/cerberus-q2`, 2026-12-07. All paths below are relative to
`docs/arena_spike/q3/` unless they start with `common/` or `scripts/`. Box evidence is copied to
`evidence/box_1204007/`; the laptop copy of the results is `/home/kevin/cerberus-results/q3_e`.

**Headline: the E-series did not run and produced no measurement.** Box `cerberus-s17-q3e-gpu` (id 1204007) started
the first variant (E4) twice and Isaac Kit died in both attempts at app startup with **exit 139 (SIGSEGV)** in the
recurrent, intermittent OpenBLAS thread-shutdown/fork path (`libscipy_openblas64_ blas_thread_shutdown_ ->
__libc_fork -> libomni.platforminfo.plugin`); the same signature hit the 2026-12-04 S0 smoke and that launch
succeeded on a retry. E4 has **0 trials**, no trace and no `readback.json`; E5, E0, E1, E2 and E3 were never
launched; no video exists. The CPU work before the box is intact and is the only evidence in this report: it fixed the
quaternion order in the recorder's geometry, corrected a wrong asset-audit conclusion (the shipped asset was never
collider-less), rebuilt the pad-box asset and made its read-back gate pass on the real USD, and prepared/validated the
E-series driver, rules, contact probe and upload path.

## 1. Hypotheses H1-H11 (MEASURED / INFERRED / NOT RUN)

| # | hypothesis | test | result and label | evidence |
|---|---|---|---|---|
| H1 | pad/finger collision missing, wrong or filtered | usd-core audit (corrected with instance-proxy traversal), hull cross-sections, W2a-vs-patch comparison | **MEASURED (static):** the shipped asset already has one `convexHull` per arm link (`<link>/<link>_1/<link>`, inside an instance proxy); the patch adds a second hull per link. The finger hull's inner face is a 31° wedge (2.6 mm at the tip, 19.1 mm 15 mm back). No filtered pairs, no collision groups. The in-sim test (E2, flat pads) is **NOT RUN**, so the causal link to the failure is **INFERRED** only. W2a used the same hull recipe and picked 20/20, so the wedge alone does not explain it | `artifact_audit_{shipped,patched,padboxes}.json`, `stage0_recovery.md` §0c/§3a |
| H2 | fingers tunnel through the cube | P3 slow close; P4 stiff close | **MEASURED but not a clean test:** P3 barely closes (0.073 m), P4 closes fully and expels the cube first. The E-series contact-normals test is **NOT RUN** | `evidence/arena/summary_P3.json`, `summary_P4.json` |
| H3 | mimic/coupled finger lost in conversion | asset audit + Q2 traces | **MEASURED / REFUTED:** no `physics:mimicJoint`; two independent prismatic joints; both fingers travel within 1-3 mm | `artifact_audit_*.json`, §9 |
| H4 | gripper drive too weak / wrong mode | P4 5e3/3e2/150 N vs V0 1e3/1e2/50 | **MEASURED / REFUTED as a fix:** 5e3 closes fully (0.7 mm) and expels the cube 3/3 (3.2-3.4 cm); 3e2 cannot close | `evidence/arena/summary_P4.json`, `summary_P3.json` |
| H5 | friction too low / combine mode differs | asset audit; pad-friction variant | **MEASURED (static):** pad colliders carry **no physics material** (PhysX default, average combine). The in-sim test (PF) is **NOT RUN** | audit rows `collider.link7.material`; `q3_e_rules.py` PF |
| H6 | solver iterations too low | S1 V5 | **NOT RUN** (the E-series did not launch) | — |
| H7 | pose/frame error (mount z, TCP, yaw) | asset measurement; close-phase traces | **MEASURED:** TCP is 3.15 mm from the pad faces (the 6.4 cm claim is refuted). At close start the closing-axis offset is 0.0-0.1 mm and the other horizontal axis 4.0-5.1 mm. The arm then **rises during the 2 s close**: +23.7/+24.2/+21.5 mm in Stage A. Whether the rise is arm-only or cube-driven is **NOT RUN** (E0/E3) | `artifact_audit_*.json`, `evidence/stage_a/Z0p0/`, `recompute.md` |
| H8 | success metric/frame wrong | attach test | **NOT RUN** | — |
| H9 | GA stack regression vs W2a | W2a bisect (Stage 5) | **PARTLY MEASURED:** the same image built and ran Q2's Arena path on box 1198387 (control + 5 variants, in-process resets). The W2a bisect is **NOT RUN**. The 2026-12-07 crash is a launch-environment fault, not evidence about the stack | §9b, `evidence/arena/` |
| H10 | base moves/sags, self-collision distorts pose | free-base run | **NOT RUN** (every run to date is fixed-base) | — |
| H11 | contact sensor does not include the pads / reads nothing | task cfg; sensor | **MEASURED:** the Arena path has no pad sensor (`env.scene` has `contact_sensor_dex_cube`, not `contact_pads`). A raw PhysX pad↔cube contact view was written for the E-series but **never executed** (the box crashed before E4) | `summary_V0.json` dump, `q3_contacts.py` (NOT RUN) |

The E-series existed to test H1, H2, H5, H6, H7 and H10 in one launch. None of those tests ran.

## 2. E-series results

### What ran

- Box `cerberus-s17-q3e-gpu` (1204007), created **2026-12-07T17:51:26Z**, deleted **18:06:35Z** (15 m 09 s).
- `prep` passed at 18:04:12Z (assets md5-verified, `torch cuda True NVIDIA L40`). It also printed `pxr None` and
  `PhysxSchema absent`, yet returned `PREP_OK`: that was a misleading pass. `pxr.__file__ = None` is normal for a
  namespace package and the schema is registered by the omni.physx extension at Kit startup, so the absence is
  **likely a bare-interpreter artefact, not verified**; prep now checks `pxr.Usd`/`UsdPhysics` as fatal and reports
  `PREP_OK_WITH_WARNINGS` when `PhysxSchema` is absent.
- `experiments` 18:04:14Z-18:04:50Z: the driver launched E4, the recorder wrote its plan/versions report, then Kit
  crashed ~11 s into startup. The driver revision on the box made **two launch attempts** (it had no crash-signature
  retry) and both show `rc=1 without report/trace`; the crashreporter records **exit 139 (SIGSEGV)**,
  `appState=startup`, `buildVersion 110.4.0`, `graphicsApi=vulkan`, uptime 11 s, with the top frames
  `libscipy_openblas64_-fdde5778.so!blas_thread_shutdown_+0xdf -> __libc_fork+0x41 ->
  libomni.platforminfo.plugin.so`.
- The driver then logged `E4 READ-BACK NOT OK: readback.json missing`, `E4 read-back failed: no control, stopping`,
  and stopped the session. E5, E0, E1, E2, E3 were never launched.

**Cause — measured, inferred, unknown.** **MEASURED:** the startup crash signature above, twice in a row on box
1204007. The same signature hit the S0 smoke on **2026-12-04** (box 1198108): two crash dumps,
`evidence/S0_smoke/groups/smoke/launch/attempt_2/core_dumps/crash_2026-12-04_06-27-11_35.txt` (and
`..._06-29-14_402.txt`), both `appState='startup'`, uptime 11 s, build 110.4.0 — and that launch then **succeeded on a
retry**. Boxes 1198387, 1198108 and 1199984 ran Arena-path launches with the same bare launcher and no BLAS variables.
So the crash is **recurrent and intermittent**, not new. **INFERRED:** that
`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1` prevents it — from the repo's own note at
`scripts/host/kit_retry.py:218` (2 crashes in 6 launches with default BLAS threads, 0 in 6 with them set; n=6, not
proof). **NOT KNOWN:** why box 1204007 crashed twice in a row when the earlier boxes did not.

**Fixed after the run:** `box_session.sh` passes those three variables (plus `PYTHONFAULTHANDLER=1`) to every
container; every Kit launch site (both driver launches and `q3_video.py`) now relaunches a startup crash **up to 3
times per logical attempt, 5 s apart**, without counting the relaunch as a trial, logging each launch (index, rc,
seconds, signature) into `launches.json`/`summary.json`, and charging the real time against the budget gate. Three
crashes mark the variant **NOT RUN** (`kit_startup_crash x3`) and the series **continues** to the next variant, except
E4 (no control -> stop). A non-crash failure is not retried.

### Results table (every variant, every trial)

| variant | trial 1 | trial 2 | trial 3 | held | tags | status |
|---|---|---|---|---|---|---|
| E4 (patched, normal cube, control) | no trial | no trial | no trial | 0/0 | none | **NOT RUN** — Kit SIGSEGV at startup in both attempts; 0 trials, no trace, no `readback.json`, no physics dump |
| E5 (patched, 4.0 cm cube) | — | — | — | — | — | **NOT RUN** — never launched (session stopped) |
| E0 (patched, no cube) | — | — | — | — | — | **NOT RUN** — never launched |
| E1 (pad boxes, no cube) | — | — | — | — | — | **NOT RUN** — never launched |
| E2 (pad boxes, normal cube) | — | — | — | — | — | **NOT RUN** — never launched |
| E3 (patched, normal cube, arm x3) | — | — | — | — | — | **NOT RUN** — never launched |

There is **no rise in mm, no HELD tag, no finger separation, no cube displacement, no arm joint tracking error and no
raw PhysX contact normal** for any variant. `verdict_E.json` records `variants.E4.trials=0`, `readback_failed=true`,
`readback_error="readback.json missing"`, `missing=[E5,E0,E1,E2,E3]`, `not_run=[E4]`, `verdict_tag="STOPPED"`.
Evidence: `evidence/box_1204007/{verdict_E.json,experiments.log,session.log,prep.log}`,
`evidence/box_1204007/E4/{summary.json,report.json,run.log}`.

### CPU verification of the machinery (synthetic — NOT measurements)

These validate the code paths that the box would have used; they say nothing about the robot.

| check | result | evidence |
|---|---|---|
| `pytest docs/arena_spike/q3/tests common/cerberus_compat/tests` | **206 passed, 2 skipped** | `evidence/session_prep/tests.txt` |
| full fake driver, default scenario | R4 does not fire, R5 = H1 support, R2 path runs PZ_m12/PZ_m19/BEST10 (10 trials), verdict `WEDGE_CONFIRMED`, video plan E4+BEST10 | `evidence/session_prep/verdict_E_fake_default.json`, `gate_default.log` |
| startup-crash retry | crash then success (2 launches, trials still 3), crash x3 -> NOT RUN, non-crash failure not retried, budget stops the relaunch, E4 crash x3 stops / others continue | `tests/test_q3_launch.py`, `tests/test_e_crash_handling.py` |
| fake branches | R4 stop, R5 not-primary, R1 arm chain, R3 flat-pad, "anything else" stop, E5 readback failure -> E5B, budget exhausted | `tests/test_e_rules.py`, `tests/test_e_driver_gate.py` |
| pad-box read-back gate on the real USD | passes; fails on a 4 mm box, a 3 mm-shifted box, a re-activated hull | `tests/test_readback_padboxes.py`, `artifact_padboxes.json` |
| attribute preflight | 24/24 chains (shared script), 25/25 including the q3 files | `evidence/preflight_ga_api{,_q3}.txt` |
| rclone upload path | real writers + `rclone` against a local alias remote named `r2` | `tests/test_e_driver_gate.py` |

## 3. Quaternion audit table

Convention hub: `common/cerberus_compat/quat.py` (internal **wxyz**, Lab order detected per version; Lab 3.0 =
**xyzw**). Status is by the *source* of the data, not the field name. Full notes and the list of searches are in
`quat_audit.md`.

| # | site | assumes | source | status |
|---|---|---|---|---|
| 1 | `common/cerberus_compat/contact_geometry.py` | xyzw (was wxyz) | Lab 3.0 recorder | **OK (was BUG; fixed 2026-12-07)** |
| 2 | `common/cerberus_compat/quat.py:41-87` | explicit wxyz<->xyzw | any | OK |
| 3 | `scripts/arena_mimic_go2_arx5.py:1062-1101` trace writer | xyzw | Lab tensors | OK |
| 4 | `scripts/arena_mimic_go2_arx5.py:815-821` env pose | xyzw | Lab `root_quat_w` | OK |
| 5 | `scripts/arena_mimic_go2_arx5.py:431-440` yaw/grasp compose | order-agnostic (Lab math) | Lab tensors | OK |
| 6 | `scripts/arena_mimic_go2_arx5.py:1099-1242` close/lift trace | xyzw via Lab API | Lab tensors | OK |
| 7 | `docs/arena_spike/q3/q3_arena_driver.py` `_rot_axis_xyzw` | xyzw | recorder trace | OK |
| 8 | `docs/arena_spike/q3/tip_support.py` | xyzw | recorder trace | OK |
| 9 | `scripts/record_scripted_demos_go2_arx5.py:438-470` | Lab XYZW | Lab tensors | OK |
| 10 | `policy/manipulation/go2_arx5_stack/mimic_env.py:11-141` | Lab XYZW (`PoseUtils`) | Lab obs | OK |
| 11 | `common/cerberus_description/sensors/sensor_configs.py:32-33` | wxyz -> `to_isaac` | config | OK |
| 12 | `common/cerberus_description/identity.py:151,188,287` | wxyz | URDF/contract | OK |
| 13 | `planning/interfaces/conversions.py:34-54` | ROS xyzw | ROS messages | OK |
| 14 | `slam/slam/ground_truth/ground_truth_node.py:28,39` | field named xyzw | upstream producer | **UNKNOWN** — producer not traced |
| 15 | `scripts/host/streams_to_rosbag.py:102,118,207-209` | wxyz -> ROS xyzw | old-stack npz | **UNKNOWN for new data** — correct for old streams; a Lab 3.0 stream would be wrong |
| 16 | `scripts/host/icp_odometry_npz.py:65,184`, `kiss_icp_npz.py:47,80`, `lidar_validity.py:156` | wxyz | old-stack streams | **UNKNOWN for new data** |
| 17 | `scripts/host/clip_qa.py:669-690,773` | wxyz | mcap/clip source | **UNKNOWN** |
| 18 | `common/cerberus_eval/camera_rig.py:85-100` | wxyz, internally consistent | its own `quat_from_matrix` | OK |
| 19 | `scripts/host/penetration_audit.py:34,59,101` | xyzw | sim poses | OK |
| 20 | `scripts/host/link_penetration_audit.py:37,44` | xyzw | sim poses | OK |
| 21 | `scripts/render_data_panel.py:34,287` | xyzw | sim poses | OK |
| 22 | `planning/eval/planner_vs_sim.py:21,57` | xyzw | sim poses | OK |
| 23 | `quat.py` consumers (`from_isaac`/`to_isaac`) | explicit | — | OK |

**Exhaustive? No.** The audit covers the directories listed in `quat_audit.md` for quaternion indexing and known
conversion calls. It does **not** cover: the LeRobot packaging step (not in this tree; only a checker is), the
installed Isaac Lab packages, `third_party/` (vendored, gitignored), the producer of the ground-truth/clip streams
(rows 14-17), and rows 19-22 have no known-rotation unit test. The planner follower has **no quaternion code at all**
(it consumes `Pose2D.yaw`), and Mimic annotation and the HDF5/LeRobot writers are order-agnostic or store Lab tensors
verbatim. One site was proven wrong (#1) and fixed; everything else is listed for review and untouched.

## 4. Video

**No video exists.** There are no `.mp4` or `.png` files from box 1204007; the R2 prefix has none, and the laptop copy
has none. The driver wrote `video_plan.json` with `run: false`, `entries: []`, reason
`"no fixed-series results (control missing); nothing to film"`: the video step is only planned after the fixed series,
and the fixed series stopped at E4 because no control/read-back existed. `box_session.sh` therefore never launched the
video process.

What the videos would have shown: E4's failing close (the arm rising during the 2 s close), the best variant's close
and lift, and — only if nothing held — E2's flat pad boxes for comparison, from a close side view (closing axis in
frame) and a wide view. What they would **not** show: force/normal vectors (no overlay was implemented; the 10-minute
overlay cap was respected), collision shapes as a diagnostic overlay, or anything at all on this box.

## 5. Ranked open hypotheses and the cheapest next test (ARX5 only)

Nothing was measured, so rank by blocker-then-information per dollar. Rate 1.086559 USD/h; a box needs ~0.15-0.20 h
of setup/pull before experiments. The **next session cap is 0.6 h / 0.65 USD**; the track has **0.7079 h / 0.8796 USD**
left, so after that box about **0.108 h** remains — one box, no second attempt at a six-variant run.

| rank | open question | cheapest next test | box h | USD | note |
|---|---|---|---|---|---|
| 0 | **launch blocker** (not a physics hypothesis) | rerun **E4 only**; the startup crash is intermittent and now retried 3x per attempt, with the BLAS vars set | 0.22-0.28 | 0.24-0.30 | one unlucky launch no longer ends the session; E4 crash x3 still stops it |
| 1 | H1 vs H7: is the close rise the wedge or the arm? | **E4 + E0 + E2**, 3 trials each (control, no cube, flat pads) | 0.32-0.40 | 0.35-0.43 | the pre-registered discriminator; E0 < 5 mm and E2 < 5 mm confirms the wedge |
| 2 | H5: pad friction / combine | **PF** (pad boxes + friction 2.0 + combine max), gated | +0.06 | +0.07 | only meaningful after rank 1 |
| 3 | H6: solver iterations | one variant with 64/16 position/velocity iterations, gated | +0.06 | +0.07 | cheap add-on to the same launch |
| 4 | H2: tunneling | slow-close action term (code, ~0.1 h free) + one variant | +0.10 | +0.11 | not expressible with the binary gripper action today |
| 5 | H9: W2a-vs-GA | W2a bisect | ~1.20 | ~1.30 | exceeds the remaining track cap; needs a cap decision. Weak prior: the same image built the Arena path on box 1198387 |
| 6 | H8/H10/H11 | attach test / free-base / pad force | 0.1-0.2 | 0.11-0.22 | lowest information per dollar; H11 is already "no pad sensor on this path" |

Recommendation: **only ARX5 experiments**; do not switch embodiment or stack on this track's budget. The honest first
spend is rank 0 (one E4 control) and then rank 1; both fit inside the remaining 0.7079 h / 0.8796 USD. Do not start
with the bisect.

## 6. Spend (ledger timestamps, measured)

Rate 1.086559 USD/h. Times UTC.

| box | id | created | deleted | hours | USD | cumulative h | cumulative USD |
|---|---|---|---|---|---|---|---|
| q3 | 1198108 | 2026-12-04 06:07:43 | 2026-12-04 08:23:34 | 2.2642 | 2.4602 | 2.2642 | 2.4602 |
| q3b | 1198387 | 2026-12-04 09:41:15 | 2026-12-04 10:28:39 | 0.7900 | 0.8584 | 3.0542 | 3.3186 |
| q3c | 1199984 | 2026-12-05 06:43:40 | 2026-12-05 07:04:27 | 0.3464 | 0.3764 | 3.4006 | 3.6950 |
| q3d | 1203985 | 2026-12-07 17:41:40 | 2026-12-07 17:50:00 | 0.1390 | 0.1510 | 3.5396 | 3.8460 |
| q3e | 1204007 | 2026-12-07 17:51:26 | 2026-12-07 18:06:35 | 0.2525 | 0.2744 | **3.7921** | **4.1204** |

* **This session (2026-12-07): q3d + q3e = 0.3915 h / 0.4254 USD of the 0.7 h / 0.8 USD cap.** q3d (0.139 h) failed
  provisioning with an SSH key mismatch and ran nothing; q3e (0.2525 h) ran prep and two crashed E4 launches.
* **Track total: 3.7921 h / 4.1204 USD of the 4.5 h / 5.0 USD cap** — 84.3 % of the hours, 82.4 % of the dollars,
  past Kevin's 80 % line. Remaining: 0.7079 h / 0.8796 USD. The next session is capped at 0.6 h / 0.65 USD, leaving
  about 0.108 h after it.
* The driver was invoked with `--session-budget-h 0.56`, not 0.7 (the operator's accounting); its own budget record is
  `started_epoch 1796665886, budget_h 0.56, elapsed 0.2229, remaining 0.3371, spent 0.2422`. The ledger measure of the
  whole session (both boxes) is the one to use against the cap: 0.3915 h / 0.4254 USD.
* No VM remains; every firewall rule went with its box.

## 7. Unreviewed changes to shared code

- `common/cerberus_compat/contact_geometry.py` — the one shared file edited this track: reads xyzw and decomposes
  world->eef (`R^T delta`); known-rotation test added; callers unchanged.
- `common/cerberus_compat/tests/test_contact_geometry.py` — its tests, rewritten for xyzw plus the 90°-about-z case.
- `docs/arena_spike/q14_final.sh` (earlier session) — no longer sources the repo `.env`; needs a scoped rclone config.
- `docs/arena_spike/s17q_box.sh` (earlier session) — same change for its R2 push and diagnose step.

Everything else added or changed by this track lives under `docs/arena_spike/q3/`. The post-run launch fix is in
`docs/arena_spike/q3/box_session.sh` (thread environment variables), not shared code.

**Shared-code defect found, not edited:** `scripts/arena_mimic_go2_arx5.py` has the close-frame trace block duplicated
(two consecutive `_close_extra = {}` blocks around lines 1280-1350); the second overwrites the first, so
`extra.pad_cube_geometry` is never written. Harmless for this track (the driver recomputes geometry from the raw
poses), but it should be de-duplicated.

## 8. Key-like values

No key, token or `.env` value was seen this session, and none appears in the logs or results copied from the box
(they were scanned for key-shaped strings). The earlier 2026-12-05 note stands: values were displayed once in a tool
pane then and should be rotated; they are not repeated here.

## 9. Measured background behind the labels

### 9a. Asset audit (corrected 2026-12-07)

The first audit traversed with `Usd.PrimRange` and missed colliders inside instanceable prims. Corrected counts of
**unique active collider prims** on the robot: shipped 26 (8 arm, one convexHull per link), patched 34 (16 arm — the
patch adds a **second** hull per link), pad boxes 32 with one 15 x 5 x 18.328 mm Cube per finger and all four finger
hulls deactivated. The finger hull is a wedge: 2.6 mm at the tip (x = 0.070), 8.1 mm at 0.065, 13.6 mm at 0.060,
19.1 mm at 0.055; its inner face moves 6.6 mm inboard over the 15 mm behind the tip. Pad colliders carry no material.
Evidence: `artifact_audit_{shipped,patched,padboxes}.json`, `artifact_padboxes.json`, `stage0_recovery.md` §0c-§0d.

### 9b. Box 1198387 — Q2's Arena path, 5 variants x 3 attempts (MEASURED)

The path builds and runs on this image: control built the env and ran an attempt (`done_without_success`, 262 steps).
V0 0/3 held (sep 0.0425-0.0567 m, cube moved 0-5 mm); P3 (drive 3e2) cannot close (0.073 m); P4 (drive 5e3) closes
fully (0.7 mm) and expels the cube 3/3 (3.2-3.4 cm). P1/P2 (pad boxes/friction) are **NOT VERIFIED APPLIED** — their
traces are byte-identical, which is why the read-back gate exists. Gripper gains in the built env: 1e3/1e2/50.
Evidence: `evidence/arena/`, `summary_V0.json`, `dump_V0_instrumented.json`.

### 9c. Box 1199984 — Stage A, offset 0 (MEASURED)

Three attempts, patched asset, drive 1e3, read-back passed: rise +23.7/+24.2/+21.5 mm during the close; achieved
end-of-close pad-face offset +25.9/+26.6/+23.8 mm against a commanded 0; separation 0.0544/0.0530/0.0569 m; cube moved
0.1/2.5/0.1 mm. Rule D stopped the sweep. This is still the best measured description of the failure: the grasp pose
is reached, then the arm rises while the fingers close. Evidence: `evidence/stage_a/`.

### 9d. The hand-built S1 path (MEASURED, of the path)

Six defects (D1-D7 in the earlier report text: physics preset, `joint_acc` proxy, contact view, `play/close` hang,
`AppDelegate`, actuator indices) were found and mostly fixed in `q3_compat.py`; S1 never produced physics data. This
is a record of what a hand-built env needs on GA, not a claim that the image is broken — Q2's Arena path built on it
repeatedly.

### 9e. CPU checks that the next launch will rely on

`206 passed, 2 skipped` for the q3 + compat suites; the pad-box gate passes on the real USD; the fake driver runs the
full tree through the real writers/read-back/rclone; preflight 24/24 and 25/25. Commands and outputs are in
`evidence/session_prep/tests.txt`, `evidence/preflight_ga_api{,_q3}.txt`, and `BOX_HANDOFF.md` §10.
