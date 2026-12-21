# Chain evaluation spec (pre-registered)

**Status: PRE-REGISTERED, BEFORE ANY CHAIN DATA — every chain metric below is NOT RUN.**
The only MEASURED results in this unit are the CPU registry/executor tests (mock skills, no simulator); anything needing
Isaac Sim is UNTESTED IN SIMULATOR. Do not edit this spec after seeing chain results; deviations go in the status file.

## Chains

Stages are executed by `planning/task_orchestrator/executor` against the registry in
`planning/task_orchestrator/skill_registry.json` (schema `skill_registry.schema.json`, schema id
`cerberus.chain.skill_registry/1`). Predicates are referenced by name and version only.

**Chain A (4 stages):** navigate to the counter -> pick the cube -> navigate to the table -> place the cube.

**Chain B (6 stages):** navigate to the drawer -> open the drawer (`articulated_open`, open mode) -> then the 4 Chain A
stages (navigate to the counter -> pick the cube -> navigate to the table -> place the cube).

## Per-stage success predicates (reused, not redefined)

- **navigate:** `navigation_arrival_success` version `navigation_arrival_v1` — robot upright and not fallen; base world
  pose inside the destination skill's registered start region (from `outputs/s20_status/chain/skill_start_region_*.json`,
  loaded through the registry's `start_region` reference/loader). For `pick_place` the file records base-minus-cube
  offset bounds in the cube frame; apply that box in the cube frame. The start-region definition gap is recorded in
  `outputs/s20_status/chain/nav_inventory.md` (item 2) and is flagged, not hidden: the box is 4-7 cm, smaller than the
  0.30 m follower stop tolerance, so the box definition must be resolved before a chain box run; the strict box result
  and the 0.30 m envelope result will be reported side by side if the strict box is kept.
- **pick / place:** `pick_place_success` version `pick_place_strict_v1` (pre-registered strict predicate in
  `policy/manipulation/skills/pick_place/skill.yaml` / `success.py`, frozen; the pick stage evaluates the strict-pick
  portion and the place stage the rest-on-plate portion of that same predicate).
- **open drawer:** `articulated_open_success` version `articulated_open_strict_v1` (pre-registered in
  `policy/manipulation/skills/articulated_open/skill.yaml` / `success.py`, frozen; open = target joint >= 33% of range
  held 1.0 s, 75% reported as secondary).

Executor retry policy is the registry's: `max_retries` = 1 per manipulation stage (2 attempts), 2 for navigation
(3 attempts). A `fall` aborts the episode unless the skill marks `fall` recoverable (no default skill does). Recovery
actions: `retry_reapproach` for manipulation failures, `replan_navigation` for navigation failures, `abort` otherwise.
Failure classes are exactly: `not_started`, `partial`, `dropped_object`, `fall`, `timeout`, `unreachable`.

## Episode protocol

- At least **n = 50 chain episodes per chain** (Chain A and Chain B separately). Use the fixed seed list
  **seeds 0..49** (extend to 0..99 only if pre-registered before running; same seed list for both chains and for the
  first-attempt-only accounting). Seeds are fixed here, before any chain data.
- Each episode starts from a logged reset state in the kitchen scene with the robot base free to move; initial arm
  stowed, cube on the counter, plate on the table, drawer closed; Chain B starts at the drawer, Chain A at the counter.
  The same seeds drive scene/prop randomization if any is enabled; any change to resets is a logged deviation.
- Per stage we record: attempt number (1 = first attempt), outcome, failure class, recovery action, duration_s, and the
  strict predicate result, in the executor JSONL attempt log (`stage`, `skill`, `attempt`, `outcome`,
  `failure_class`, `duration_s`, `recovery`).
- Episode accounting:
  - **stage success (with retries):** stage passes within its registry retry budget.
  - **stage success (first attempt):** stage passes on attempt 1.
  - **conditional success:** P(stage k succeeds | stages 1..k-1 succeeded), reported per stage k.
  - **chain success with retries:** all stages succeed inside one episode under the retry policy and within the time
    budget, robot upright at the end.
  - **chain success first-attempt-only:** all stages succeed with every stage passing on attempt 1.
  - every rate reports numerator, denominator n, point estimate, and **Wilson 95% interval** (z = 1.96):
    `(p + z²/(2n) ± z sqrt(p(1-p)/n + z²/(4n²))) / (1 + z²/n)`.
- Recordings: **videos of the first 3 chain successes (by seed order) and the first 5 chain failures (by seed order)**,
  one video per selected episode (wrist + global cameras where available; mp4 saved under the session outputs videos
  directory and listed in the status/report with seed, chain and outcome). If fewer than 3 successes or 5 failures
  exist, record all that exist and say so.
- Failure-classification table: one row per chain and stage with counts of `not_started`, `partial`,
  `dropped_object`, `fall`, `timeout`, `unreachable` (and total attempts); classification follows the executor rules
  above. Unclassified failures are impossible (default = `partial` when a started skill fails its postcondition).

## Pre-registered targets

All target numbers are pre-registered thresholds, **NOT RUN** (no chain episode has been run):

| item | target | status |
|---|---|---|
| Chain A success with retries | >= 0.5 at n >= 50 | NOT RUN |
| Chain B success with retries | >= 0.5 (stretch) at n >= 50 | NOT RUN |
| drawer student (articulated_open strict) | >= 0.85 | NOT RUN |
| pick-place J2 (privileged ACT strict) | >= 0.85 | NOT RUN |
| pick-place J1 (vision ACT strict) | >= 0.80 | NOT RUN |
| carry | no-fall >= 0.95 and object retained >= 0.90 | NOT RUN |
| navigation arrivals | >= 0.9 within start region | NOT RUN |

## Arithmetic (illustrative, INFERRED)

- Five independent stages each at success probability 0.9: `0.9^5 = 0.59049` (~0.59). (Chain A has 4 stages and
  Chain B has 6; this is the arithmetic example, not a stage count.)
- A skill at `p = 0.7` with one independent retry (2 attempts): `1 - (1 - 0.7)^2 = 0.91`.
- General independent-retry formula used by the executor test: `P(stage success) = 1 - (1 - p)^(r + 1)` for `r` retries.
  This assumes independent attempts; a correlated failure (e.g. a fallen robot or a deterministic unreachable goal)
  does not improve with retries and is the reason `fall` aborts and navigation may replan.

## Labels

- Registry/executor behaviour (mock skills): MEASURED on CPU by the unit tests.
- Chain A/B success, per-stage/conditional success, videos, failure table, and all skill targets: **NOT RUN**.
- Simulator-side behaviour of the skills and navigation: UNTESTED IN SIMULATOR.
