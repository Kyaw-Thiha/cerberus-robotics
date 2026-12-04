# Track Q3 — status (read this first)

Branch `s17-q3`, worktree `/home/kevin/Documents/Projects/cerberus-q2`. Everything under `docs/arena_spike/q3/`.
Final state at 08:30Z, 2026-12-04. Nothing is running; no VM exists.

## Where the track stands

- **Stage 0 (CPU): COMPLETE and pushed.** W2a recipe recovered from bytecode, asset audit, TCP-offset refutation,
  pad-hull wedge measurement, S1 harness, verdict logic with 24 CPU tests, fake-env gate, preflights.
- **Stage 1 (GPU): BLOCKED by the stack, zero trials.** Box `cerberus-s17-q3-gpu` (1198108) ran 06:07:43Z–08:23:34Z.
  The GA image could not construct an Isaac Lab environment without **six separate fixes** (D1–D5, D7 in
  `verdict_S1.json` / `report.md`), and still failed inside Lab's actuator initialisation (**D6**, the first
  `write_data_to_sim`). No grasp was measured. Full tracebacks in `evidence/run6..10.log`, `evidence/probe5..9.log`.
- Stages 2, 3, 5 and the attach test: **NOT RUN** (no env). The `--stage s2` mode is implemented and ready.

## Confirmed / refuted so far

- CONFIRMED (static): shipped converted asset has 0 arm colliders; the patch's finger hull is a 31° wedge; pad
  colliders carry no material; the task contact sensor filters on a non-existent `/Object`.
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

| event | when (UTC) | note |
|---|---|---|
| created | 06:07:43 | id 1198108, n3-L40x1-bigroot, 1.086559 USD/h |
| deleted | 08:23:34 | 2.2642 h, 2.4602 USD |

No VM remains (`list-vms` → `{"instances": []}`); the firewall rule went with the box. Cap left: 2.24 h / 2.54 USD.

## Continuation (09:40Z): Arena path, control first

CPU work is done and committed: `q3_arena_run.py` wraps `scripts/arena_mimic_go2_arx5.py record` (Q2's path) with
cfg overrides plus a `physics_dump.json` from the built env; `q3_arena_driver.py` runs V0/P1/P2/P3/P4, 3 attempts
each, derives the tags from the recorder trace and reuses `verdicts.py`; fake gate green (V0/P3/P4 penetration,
P1/P2 held, branch LEAD). The box run starts with Q2's one-attempt smoke as the control; if that cannot build an
env, the run stops and reports a box problem.

Second box attempt: `cerberus-s17-q3b-gpu` was refused at 09:39:56Z with **"Not Enough Stock of L40"** (not credit).
Retrying the same flavor; if stock stays out, the continuation stops here and this line is the result.

## Decisions taken cheaply / reversibly (logged per the brief)

- Work stayed under `docs/arena_spike/q3/`; shared-code changes are only the two `.env` removals listed in the report.
- S1 uses a minimal, purpose-built env instead of the W2a stack task cfg (that cfg cannot be constructed on GA, and
  the minimal env is stack-agnostic, so it also runs on the W2a tree).
- The contact sensor is disabled in S1 with `sensor_configured=false` recorded per trial, and the verdict logic does
  not count that as a mismatch. Contact-force hypotheses are therefore NOT RUN, not silently zero.
- Stills were not captured (RTX OOM history and crash budget); the npz trace is the primary evidence. Logged in every
  `physics_dump.json` as `stills`.
