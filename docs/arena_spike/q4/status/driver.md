# q4driver status

Updated: 2026-12-07T23:05Z

## Done
- `Q4/q4_specs.py`: the fixed name table — rung 1 `G0..G8` built from seven knob fragments (so `G8` and the
  leave-one-out cannot drift), `G8-G1..G8-G7`, `G8_min`, `G2_10mm`, `G2G3`, `G34x10`, `G34x10_half`; rung 2
  `K0/K0z/K1/K2/K3/K3z` + `K_absIK`; rung 3 offsets/timing/mount; `ACCEPT10`; `REF_LAB`. G7 uses
  `q4_physics.g7_spec_fragment()` when it exists (it now does), else the E4-measured fallback (dt 0.005, decimation 10;
  same 0.05 s control step).
- `Q4/q4_rules.py`: every PLAN rung branch, with the 2026-12-07 coordinator redefinition of rung 2 (K0 = as_run is the
  control; K0z/K3z are the plan's literal zero hold; any rung-2 variant < 5 mm and HELD >= 2/3 is adopted, K1/K2
  preferred). Pure functions, `STOP_UNCOVERED` for anything the plan does not cover.
- `Q4/q4_budget.py`: 2.5 h AND 2.7 USD from the box create epoch, price 1.086559, injectable clock; the USD cap binds
  first at 2.4849 h.
- `Q4/q4_fake_run.py`: stands in for `q4_run.py`, writes the same artefact names, and drives the REAL
  `q3_arena_driver.parse_trace` + `verdicts.trial_tags` (PENETRATION / EXPELLED / BLOCKED / HELD are derived, not
  labels) and the REAL `q4_readback.verify` (q4phys's verifier: 7-27 checks per variant, all ok).
- `Q4/q4_ladder_driver.py`: `--mode real|fake|dry-run`, one process per variant through
  `q3_launch.launch_with_crash_retry`, GPU gate before every launch (direct commands when inside the image container,
  `docker run` from the host), read-back gate, `summary.json` from the trace, upload after every variant, resumable
  `ladder_state.json`, `ladder_results.md`, `ladder_verdict.json`, video plan, `ACCEPTANCE_PASS/FAIL` +
  `committed_config.json`, budget jump at 80 % / stop at 100 %, `--only`, `--from-rung`, `--resume`.
- `Q4/q4_box_session.sh`: prep (asset md5s incl. the 10 mm asset, torch, pxr, q4_physics import) -> gate
  (nvidia-smi + torch, stops if torch says False) -> ladder -> sweep after every step -> video last; `--dry-run`
  prints every docker/rclone command and runs none; `bash -n` clean.
- `Q4/q4_video.py`: one recording per process through `q4_run.py` with capture spec keys (no new runner CLI flags);
  `--single-camera` retry; 0.25x slowed copy.
- `Q4/BOX_HANDOFF_Q4.md`: the one command, assets+md5s, image/install, per-step proof, R2 layout, kill-safe/resume,
  budget arithmetic, postmortem lessons, first-five-minutes checklist, post-acceptance TODO commands.
- `Q4/q4_preflight_attrs.py`: shared checker + tree-grep fallback + the status files' attribute sections; current
  report `Q4/evidence/preflight_ga_api_q4.txt` — 39 chains, 0 missing (q4_run.py still absent, so its chains are
  still to be scanned).
- Tests: `test_driver_specs.py`, `test_driver_rules.py`, `test_driver_budget.py`, `test_driver_gate.py` (end-to-end,
  real writers/verdict/upload to a local `r2` alias), `test_driver_box_session.py`.

## Verified (after the last code edit)
- `python3 -m pytest docs/arena_spike/q4/tests -q` -> **223 passed** (2026-12-07; includes the other agents'
  129 tests plus this track's 94: specs 17, rules 36, budget 9, gate 23, box session 3, CLI 6 — the gate file runs
  the real driver, writers, verdict code and rclone upload to a local `r2` alias).
- `python3 -m pytest docs/arena_spike/q3/tests common/cerberus_compat/tests -q` -> **211 passed, 2 skipped**.
- `ruff check` on all `q4_*.py` and `tests/test_driver_*.py` -> clean.
- `bash -n q4_box_session.sh` and its `--dry-run` -> rc 0, 18 `[dry-run]` command lines, no file created.
- `q4_preflight_attrs.py` -> `Q4/evidence/preflight_ga_api_q4.txt`: **41 attribute chains, 0 missing** (now includes
  `q4_run.py`, `q4_rigid.py`, `q4_hold.py`, `q4_kin.py`, `q4_trace.py`, `q4_physics.py`, `q4_readback.py`,
  `q4_stills.py`, `q4_assets.py` and the ctrl/phys status sections).

## Only proven with a fake (watch on the first box run)
- The real `q4_run.py` build (`gym.make`, Lab 3.0) and the read-back on the built env; the fake passes the REAL
  `q4_readback.verify` but with an echoed observed document.
- Contact normals, stills and the capture/video path on a GPU.
- The wall-clock budget (real Kit start + trial times); CPU tests inject a fake clock.
- rclone over the network; the gate uses a local-directory alias remote named `r2` (same code path).

## Blocked / NOT RUN
- Nothing started on a box (CONTRACT rule 4: CPU only, no spend). `REF_LAB` is NOT AVAILABLE by design
  (`q4_specs.lab_reference()` and `q4_run.py::unsupported_reason` agree): rung R stops and reports.
- MEASURED seam gaps in the runner that now exists: `q4_run.py` has **no capture keys**, so `q4_video.py` will report
  NO VIDEO; `run_pick` (pick_pipeline) captures **no stills** (only `q4_rigid.py:402` honours `spec["stills"]`), so
  K*/ACCEPT10 stills are NOT RUN. Both are reported, not faked; stills never cost a trial.

## Needs from others
- `q4ctrl` / `q4_run.py` (not present yet): CLI per CONTRACT 3.3 (`--variant --spec-json --attempts --out-dir`), exit
  0/3/4, no `summary.json`; trace phases `settle/close/hold/lift/top` for `rung1_rigid` with the live cube position per
  row; `procedure`, `hold`, `cube_start`, `rigid_gain_scale`, `close_ramp_s`, `lift_height_m`, `lift_speed_scale`,
  `settle_delay_s`, `pick_center_dz`, `mount_z_m`, `stills`; whether `mount_z_m` is supported (else NOT RUN); whether
  absolute-mode IK exists (`ik_mode="absolute"`; else `K_absIK` is NOT RUN); capture keys for the video.
- `q4ctrl` (seam check against `q4_run.py` at 6fefb13): CLI matches; `refuse()` writes the reason in
  `readback.json["reason"]` (the driver now reads it); `ik_mode=absolute`, `mount_z_m=0.0` and `lab_reference` return
  exit 3 NOT SUPPORTED / NOT AVAILABLE as designed; `mount_z_m=0.07` (the baked URDF value) is accepted; the 1 s top
  window is written as phase `lift` + `subphase="top"` and the driver's lift window includes it.
- `q4phys`: `g7_spec_fragment()` now exists and is used; `q4_readback.verify` is used by the fake; the 10 mm asset is
  present (`go2_arx5_padboxes10.usd`, md5 `4c91c7da7077eea9b9bbd9bc5250b325`). Note `q4_readback.verify` fails `ccd`
  when GPU dynamics is on (Lab cannot enable CCD there) — G7/G8 will be NOT RUN on the box with that reason; that is a
  predicted, documented outcome, not a crash.

## How to verify
```bash
python3 -m pytest docs/arena_spike/q4/tests/test_driver_specs.py docs/arena_spike/q4/tests/test_driver_rules.py \
  docs/arena_spike/q4/tests/test_driver_budget.py docs/arena_spike/q4/tests/test_driver_box_session.py -q
python3 -m pytest docs/arena_spike/q4/tests/test_driver_gate.py -q     # ~4 min, real writers/upload
bash -n docs/arena_spike/q4/q4_box_session.sh
python3 docs/arena_spike/q4/q4_preflight_attrs.py
python3 docs/arena_spike/q4/q4_ladder_driver.py --mode dry-run --fake-scenario default --out /tmp/q4dry \
  --r2-target r2:b/p --session-start-epoch $(date +%s)
```
