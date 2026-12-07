# q4reviewd status — part `driver`

Updated: 2026-12-08 (review complete)

## Done
- Read PLAN.md, CONTRACT.md, briefs/review.md, the COORDINATOR UPDATE in briefs/driver.md, DECISIONS.md.
- Reviewed every driver-owned file at HEAD `db4e5f2`: `q4_specs.py`, `q4_rules.py`, `q4_budget.py`,
  `q4_ladder_driver.py`, `q4_fake_run.py`, `q4_box_session.sh`, `q4_preflight_attrs.py`, `q4_video.py`,
  `BOX_HANDOFF_Q4.md`, and the six `test_driver_*` files; read the seams they use (`q3_launch.py`,
  `q3_arena_driver.parse_trace`, `verdicts.py`, `upload.py`, `q4_run.py` exit/readback paths, `q4_physics` apply /
  verify, `q4_readback.verify`) and the new coordinator `ops/q4_ops.sh` for resume/provenance interactions.
- Wrote `Q4/review/review_driver.md`: 3 CRITICAL, 6 HIGH, 9 MEDIUM, 9 LOW, the branch table, budget table, launch-command
  diff vs Q3, upload/state/kill test, fake-path coverage, secrets, and what I could not check.

## Main findings (details and file:line in the report)
- CRITICAL: 600 s launch timeout < the driver's own 720 s ACCEPT10 estimate, and a timed-out launch counts as success.
- CRITICAL: no trial-count guard — a partial run (2/2 HELD) is adopted as "HELD 2/3"; a 9-trial acceptance becomes
  STOP_UNCOVERED.
- CRITICAL: an adopted rung-1 `close_ramp_s` is carried into rung 2/ACCEPT10 but is implemented only in `q4_rigid` and
  is neither applied nor verified in the pipeline — silently dropped.
- HIGH: falsy-zero (`mean or 1e9`) in rung-2/rung-3 rules; `--resume` without an epoch resets the budget clock; no
  `Budget.can_start` fit check; GPU gate not re-run before relaunches; video cannot record yet and is retried on any
  failure; a stills OOM before the trace is written loses the variant.

## Tests and checks I ran (no repo edits; mutations in /tmp only)
- `python3 -m pytest docs/arena_spike/q4/tests -q` → 223 passed.
- `python3 -m pytest docs/arena_spike/q3/tests common/cerberus_compat/tests policy/manipulation/go2_arx5_stack -q` →
  250 passed, 2 skipped.
- `ruff check docs/arena_spike/q4` → clean.
- `python3 docs/arena_spike/q4/q4_preflight_attrs.py` → 41 chains, 0 missing.
- Fake end to end: `default` and `nothing_penetration`; read `summary.json`, `readback.json`, `ladder_verdict.json`,
  `ladder_results.md`, `video_plan.json` and the fake bucket by eye.
- Kill during a variant + `--resume`; rerun without `--resume`; a 2 s timeout child through `q3_launch`.
- 4 mutations in `/tmp/mut4` (rules, budget, specs, driver lift window): all caught by the existing tests.

## Blocked
- Nothing. No box, no GPU, no cloud; no secrets read.

## Needs from others
- `q4driver`: C1/C2/C3, H1-H4, H6, M1-M4, M8.
- `q4ctrl`: capture keys for `q4_run.py` (H5) or a documented "capture unsupported" signal so the video step skips
  cleanly.
- coordinator: `ops/q4_ops.sh` has no resume path (H2) and `ship` creates a synthetic commit that the acceptance file
  then records as `git_commit` (M5); the handoff should state the box's rclone config must be the scoped file.

## How to verify
```bash
python3 -m pytest docs/arena_spike/q4/tests -q
python3 -m pytest docs/arena_spike/q3/tests common/cerberus_compat/tests policy/manipulation/go2_arx5_stack -q
ruff check docs/arena_spike/q4
python3 docs/arena_spike/q4/q4_preflight_attrs.py
python3 docs/arena_spike/q4/q4_ladder_driver.py --mode dry-run --fake-scenario nothing_penetration \
  --out /tmp/q4dry --r2-target r2:b/p --session-start-epoch $(date +%s)   # note: prints GOTO_RUNGR (M4)
```
