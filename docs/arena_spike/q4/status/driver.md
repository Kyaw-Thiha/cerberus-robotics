# q4driver status

Updated: 2026-12-07T22:20Z

## Done
- `Q4/q4_specs.py`: variant table (rung 1 G0..G8 from fragments, 7 leave-one-out names, the four follow-up extras,
  rung 2 K0/K0_as_run/K1/K2/K3 + K_absIK, rung 3 six variants, ACCEPT10, REF_LAB), `runtime_spec` strip list.
- `Q4/q4_rules.py`: every PLAN rung branch as a pure function returning decision/next/adopt/reason/evidence;
  uncovered results return `STOP_UNCOVERED`.
- `Q4/q4_budget.py`: ladder budget (2.5 h AND 2.7 USD from the box create epoch, price 1.086559, injectable clock).
- Tests: `Q4/tests/test_driver_specs.py`, `test_driver_rules.py`, `test_driver_budget.py` — 59 passed, ruff clean
  (2026-12-07).

## In progress
- `Q4/q4_fake_run.py` and `Q4/q4_ladder_driver.py`: driver, the runner seam, the fake end-to-end gate, then the box
  session script and handoff.

## Blocked / NOT RUN
- Nothing started on a box (CONTRACT rule 4: CPU only, no spend).

## Needs from others
- `q4ctrl`: `Q4/q4_run.py` CLI per CONTRACT 3.3 (`--variant --spec-json --attempts --out-dir`), exit codes 0/3/4,
  no `summary.json`; trace phases `settle/close/hold/lift/top` for `rung1_rigid` with the live cube position per row
  (CONTRACT 3.4); `hold` and `procedure` keys; whether absolute-mode IK is supported (`K_absIK`); whether
  `mount_z_m` can be set in-process; `ik_mode`/video capture support.
- `q4phys`: `Q4/q4_physics.py` with `g7_spec_fragment()`, `verify_physics`, `asset_for`; 10 mm pad-box asset md5.

## How to verify
```bash
python3 -m pytest docs/arena_spike/q4/tests/test_driver_specs.py docs/arena_spike/q4/tests/test_driver_rules.py \
  docs/arena_spike/q4/tests/test_driver_budget.py -q
ruff check docs/arena_spike/q4/q4_specs.py docs/arena_spike/q4/q4_rules.py docs/arena_spike/q4/q4_budget.py
```
