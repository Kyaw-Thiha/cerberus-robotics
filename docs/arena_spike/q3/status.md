# Track Q3 — status (read this first)

Branch `s17-q3`, worktree `/home/kevin/Documents/Projects/cerberus-q2`. Everything under `docs/arena_spike/q3/`.
Final state 2026-12-07 after box 1204088 (E4 and E0 measured; E2 did not run). Nothing is running; no VM exists.

## Where the track stands

- **Stage 0 (CPU): COMPLETE and pushed.** W2a recipe recovered from bytecode, asset audit, TCP-offset refutation,
  pad-hull wedge measurement, S1 harness, verdict logic with 24 CPU tests, fake-env gate, preflights.
- **Stage 1 (GPU): BLOCKED by the stack, zero trials.** Box `cerberus-s17-q3-gpu` (1198108) ran 06:07:43Z–08:23:34Z.
  The GA image could not construct an Isaac Lab environment without **six separate fixes** (D1–D5, D7 in
  `verdict_S1.json` / `report.md`), and still failed inside Lab's actuator initialisation (**D6**, the first
  `write_data_to_sim`). No grasp was measured. Full tracebacks in `evidence/run6..10.log`, `evidence/probe5..9.log`.
- Stages 2, 3, 5 and the attach test: **NOT RUN** (no env). The `--stage s2` mode is implemented and ready.

## Confirmed / refuted so far

- CONFIRMED (static): the shipped converted asset has one convexHull per arm link (the earlier "0 arm colliders"
  was an instance-proxy traversal bug, corrected 2026-12-07); the patch adds a second hull per link; the finger hull
  is a 31° wedge; pad colliders carry no material; the Arena path has **no pad sensor at all** (the `/Object` filter
  belongs to the W2a stack task, which that path never builds).
- REFUTED: "TCP is 6.4 cm past the pads" (measured 3.15 mm); a lost mimic joint (none exists; two independent
  prismatic fingers).
- RETRACTED: "the GA image cannot build an environment / stack cannot run". The image is unchanged since 2026-10-25
  and Q2 built Arena envs on it >40 times; my failures were of my hand-built env path and this box session. H9 is
  **NOT RUN** (no W2a bisect, no control run).
- OPEN: every in-sim physics question (H1, H2, H4, H5, H6, H7 mount-z, H10); H11 is "no contact sensor on the Arena
  path", not a wrong filter.
- Correction: Q2's Arena path ran gripper stiffness **1.0e3** (spec:172 → cfg:51 → embodiment overrides only gravity);
  the 5e3 line in `q.md` came from the W2a stack task cfg, which that path never builds.
- SECURITY: an earlier `.env` helper rendered key values in the tool display. They are not in git/R2, but **rotate
  W&B, R2, RunPod, Vast and Hyperstack keys**. No helper expands `.env` into a tool call from now on.

## Box and spend

| box | created (UTC) | deleted (UTC) | hours | USD |
|---|---|---|---|---|
| 1198108 | 2026-12-04 06:07:43 | 2026-12-04 08:23:34 | 2.2642 | 2.4602 |
| 1198387 | 2026-12-04 09:41:15 | 2026-12-04 10:28:39 | 0.7900 | 0.8584 |
| 1199984 (q3c) | 2026-12-05 06:43:40 | 2026-12-05 07:04:27 | 0.3464 | 0.3764 |
| 1203985 (q3d) | 2026-12-07 17:41:40 | 2026-12-07 17:50:00 | 0.1390 | 0.1510 |
| 1204007 (q3e) | 2026-12-07 17:51:26 | 2026-12-07 18:06:35 | 0.2525 | 0.2744 |
| 1204088 (q3f) | 2026-12-07 18:33:12 | 2026-12-07 19:02:28 | 0.4878 | 0.5300 |

Cumulative **4.2799 h / 4.6504 USD** of 4.5 h / 5.00 USD (95.1 % / 93.0 %). No VM remains (`list-vms` →
`{"instances": []}`); every firewall rule went with its box. **Track cap left: 0.2201 h / 0.3496 USD.** The
2026-12-07 day (q3d + q3e + q3f) used 0.8793 h; the rows sum to 0.9554 USD (the supplied 1.1110 USD is not the sum of
the ledger rows; see `spend.md`). q3d+q3e were under the 0.7 h / 0.8 USD cap; q3f was under the following 0.6 h /
0.65 USD cap.

## Continuation result (box 1198387, Q2's Arena path)

- Control: env built, one attempt ran (`done_without_success`, 262 steps). The path works on this image.
- Five variants × 3 attempts: **0 held**. V0 close ends at 0.042–0.057 m (cube 0.048, measured later) with 0–5 mm cube movement;
  P3 (drive 3e2) cannot close (0.073 m); P4 (drive 5e3) closes fully (0.7 mm) and **expels the cube 3/3**
  (3.2–3.4 cm).
- **P1 (pad boxes) and P2 (pad boxes + friction) are NOT VERIFIED APPLIED**: their traces are byte-identical to each
  other, and that run's dumps contain only `{variant, error}`. H1 and H5 stay OPEN; the q10 failure mode is back on
  the table until the read-back gate passes.
- Pose measured (corrected quaternion convention: the trace field is xyzw despite its `_wxyz` name): pads **0.25 mm**
  lateral and **2.39 cm above** the cube centre. Fingertips sit **4.2 cm above the support**; the lowest reachable
  grasp offset is **−0.019 m**, so Q2's −0.069 was ~5 cm beyond reach (the plateau).
- Gripper gains in the built env: **1e3 / 1e2 / 50 N** — Q2 ran 1e3.
- H11: this path's sensor is `contact_sensor_dex_cube`, not a pad sensor; no pad→cube force recorded (NOT RUN).

## Continuation (09:40Z): Arena path, control first

CPU work is done and committed: `q3_arena_run.py` wraps `scripts/arena_mimic_go2_arx5.py record` (Q2's path) with
cfg overrides plus a `physics_dump.json` from the built env; `q3_arena_driver.py` runs V0/P1/P2/P3/P4, 3 attempts
each, derives the tags from the recorder trace and reuses `verdicts.py`; fake gate green (V0/P3/P4 penetration,
P1/P2 held, branch LEAD). The box run starts with Q2's one-attempt smoke as the control; if that cannot build an
env, the run stops and reports a box problem.

Second box attempt: `cerberus-s17-q3b-gpu` was refused at 09:39:56Z with **"Not Enough Stock of L40"** (not credit).
Retrying the same flavor; if stock stays out, the continuation stops here and this line is the result.

## 2026-12-07 session: CPU prep complete, E-series NOT RUN

CPU preparation is complete and committed: the xyzw fix in `contact_geometry.py` with a known-rotation test and
recomputed traces, the full quaternion audit table, a pad-box asset rebuilt with 5 mm flat colliders whose inner face
is the measured pad face and a CPU read-back gate that passes on the real USD, the six E variants plus R1/R2/R3 in
`q3_arena_driver.py --stage e` with scenario tests, a raw PhysX pad↔cube contact probe, and `box_session.sh`.

### Box 1204088 (q3f): E4 and E0 measured

- **E4** (patched, normal cube): rise **23.7 / 26.0 / 21.3 mm** (mean 23.67, range 4.7), 0/3 held, no tags. Its
  close-end pad-face offsets are numerically identical to Stage A's, so **Stage A repeats** on a new box; R4 did not
  fire.
- **E0** (patched, no cube): rise **2.4 / 2.4 / 1.4 mm** (mean 2.07, range 1.0), 0/3 held; read-back confirms the cube
  was kinematic and 0.923 mm wide. The ~24 mm rise therefore **requires cube contact** and is not arm-only.
- **E5** read-back refused the resize: requested 0.04, observed **0.036923**; the built cube's edge is **0.048 m**, not
  the assumed 0.052, so the override applied but over-shrank. Constant corrected (0.048) for the next run.
- **E5B** hit the known procedural-box contact-sensor defect (`pick_box` has no contact reporter); not chased.
- **E1/E2/E3** each died in ~2.3 s with `torch.cuda.init() -> RuntimeError: No CUDA GPUs are available`, reproduced in
  a second invocation. `nvidia-smi` was healthy (L40, 41 C, 926 MiB/46068, 1 %, ECC 0) and `dmesg` had no Xid or
  bus-drop. Cause unknown; the in-sim wedge test (E2) did not run.
- Contact normals: probe returned `prims not found (cube=None, pads=[None, None])`; `contact_normals.jsonl` is 0 bytes,
  so pad↔cube normals are NOT RUN. Prim lookup fallback added after the run.
- Video: E4 started 18:50:13Z, hit RTX `ERROR_OUT_OF_DEVICE_MEMORY`, produced no mp4/png; killed at the coordinator's
  instruction, no retry. No video/stills.
- The second invocation (`--only E2,E3`) actually reran all variants because `--only` was ignored, and its E4/E0
  "success" reused the first run's artifacts; both defects are fixed after the run.

Evidence: `evidence/box_1204088/`; `report.md` §2.

The earlier E-series box (`cerberus-s17-q3e-gpu`, 1204007) launched E4 twice; Isaac Kit died at startup with **exit 139
(SIGSEGV)** in the OpenBLAS thread-shutdown/fork path (`libscipy_openblas64_ blas_thread_shutdown_ -> __libc_fork ->
libomni.platforminfo.plugin`). E4 has 0 trials, no readback and no trace; E5-E3 never ran; no video. The crash is
**recurrent and intermittent**: the same signature hit the 2026-12-04 S0 smoke (two core dumps) and that launch
succeeded on a retry; the earlier boxes ran with the bare launcher and no BLAS variables. What is measured is the
signature; that the BLAS variables prevent it is inferred from the repo's n=6 note; why 1204007 crashed twice is not
known. `box_session.sh` now passes `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`, prep reports
`PREP_OK_WITH_WARNINGS` instead of a misleading PASS, and every Kit launch site retries a startup crash up to 3 times
(5 s apart, not a trial) before marking the variant `kit_startup_crash x3` and continuing (E4 still stops).
Evidence: `evidence/box_1204007/`; report §2.

## Decisions taken cheaply / reversibly (logged per the brief)

- Work stayed under `docs/arena_spike/q3/`; shared-code changes are only the two `.env` removals listed in the report.
- S1 uses a minimal, purpose-built env instead of the W2a stack task cfg (that cfg cannot be constructed on GA, and
  the minimal env is stack-agnostic, so it also runs on the W2a tree).
- The contact sensor is disabled in S1 with `sensor_configured=false` recorded per trial, and the verdict logic does
  not count that as a mismatch. Contact-force hypotheses are therefore NOT RUN, not silently zero.
- Stills were not captured (RTX OOM history and crash budget); the npz trace is the primary evidence. Logged in every
  `physics_dump.json` as `stills`.
