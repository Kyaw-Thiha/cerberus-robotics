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
- CONFIRMED (stack): the GA image on this box cannot build an environment; this is the immediate blocker.
- OPEN: every in-sim physics question (H1 mechanism, H2, H4, H5, H6, H7 mount-z, H10, H11 force readout).

## Box and spend

| event | when (UTC) | note |
|---|---|---|
| created | 06:07:43 | id 1198108, n3-L40x1-bigroot, 1.086559 USD/h |
| deleted | 08:23:34 | 2.2642 h, 2.4602 USD |

No VM remains (`list-vms` → `{"instances": []}`); the firewall rule went with the box. Cap left: 2.24 h / 2.54 USD.

## Immediate next steps (for whoever picks this up)

1. Find the stack digest Q2 actually ran on (0 USD; registry + image metadata). The `v6-ga` tag here is from
   2026-10-25 and is broken for env construction.
2. Re-run `docs/arena_spike/q3/q3_box_run.sh driver` on a working digest: 11 variants × 3 trials, ~35 min, ~0.65 USD.
3. If D6 persists, patch the actuator index-device creation (see `report.md` §5 item 3).

## Decisions taken cheaply / reversibly (logged per the brief)

- Work stayed under `docs/arena_spike/q3/`; shared-code changes are only the two `.env` removals listed in the report.
- S1 uses a minimal, purpose-built env instead of the W2a stack task cfg (that cfg cannot be constructed on GA, and
  the minimal env is stack-agnostic, so it also runs on the W2a tree).
- The contact sensor is disabled in S1 with `sensor_configured=false` recorded per trial, and the verdict logic does
  not count that as a mismatch. Contact-force hypotheses are therefore NOT RUN, not silently zero.
- Stills were not captured (RTX OOM history and crash budget); the npz trace is the primary evidence. Logged in every
  `physics_dump.json` as `stills`.
