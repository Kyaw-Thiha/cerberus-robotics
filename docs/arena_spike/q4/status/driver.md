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

## Review round (review/review_driver.md, 2026-12-07)

All CRITICAL/HIGH and every requested MEDIUM is fixed, each with a test that fails on the old code:

* C1 `launch_timeout(name)` = 1800 s, ACCEPT10 3600 s; rc 124 is NOT RUN/partial even when `q3_launch` saw fresh
  artefacts (`tests/test_driver_gate.py::test_timeout_rc124_is_not_a_success`, `test_driver_cli::test_launch_timeouts…`).
* C2 a variant whose trials != attempts is NOT RUN and every rule's `available()` requires the count; an incomplete
  ACCEPT10 is ACCEPT_FAIL (`test_driver_rules::test_short_*`, `test_acceptance_with_a_partial_run…`;
  gate `test_short_run…`, `test_short_acceptance…`).
* C3 `RIGID_ONLY_KEYS` now includes `close_ramp_s`/`lift_height_m`; adoption strips them with a `DROPPED_RIGID_ONLY`
  decision and stops when only such keys were selected (G1) (`test_driver_specs::test_rigid_only_keys…`;
  gate `test_only_g1_holding…`).
* H1 explicit None checks in every rule mean; a 0.0 mm mean is a result, not "missing"
  (`test_zero_rise_k1…`, `test_zero_rise_wins_rung3…`).
* H2 `--resume` keeps the saved session start unless an epoch is given; the box script adds `--resume` when
  `ladder_state.json` exists (`test_driver_cli::test_resume_keeps…`, `test_resume_without_an_epoch…`;
  `test_driver_box_session::test_dry_run_passes_resume…`).
* H3 `prelaunch(est)` calls `Budget.can_start` before every launch (`gate::test_budget_does_not_start…`).
* H4 the GPU gate runs through a subprocess runner hook before EVERY launch and relaunch
  (`gate::test_gpu_gate_blocks_a_relaunch…`).
* H5 video relaunch only on an RTX OOM signature; rc 5 logs NOT AVAILABLE
  (`test_driver_box_session::test_video_retries_only_on_an_oom_signature`, `test_video_without_capture_support…`).
* H6 the no-stills relaunch triggers on the OOM signature whatever `success` says (`gate::test_stills_oom_before…`).
* M1 upload `mode == "none"` is not an upload (`test_driver_cli::test_upload_without_a_target…`).
* M2 rung-3 mount variants are NOT RUN with the documented reason, not launched (`gate::test_rise_gone…`).
* M3 per-trial `commanded_offset_m`, `achieved_offset_m`, `offset_delta_m`, `at_limit` (`gate::test_rise_gone…`).
* M4 dry-run decision path derives the scenario's failure tags (`gate::test_dry_run_decision_path…`).
* M5 acceptance provenance from `$Q4_SOURCE_COMMIT` / `~/cerberus-q4/SOURCE_COMMIT`
  (`test_driver_metrics::test_source_commit…`, `test_acceptance_records…`).
* M6 `held_strict` + `held_definition` next to the unchanged Q3 HELD tag (`test_driver_metrics::test_held_tag…`).
* M8 a written read-back failure is reported ahead of the crash label (`gate::test_readback_failure_is_reported…`).
* M9 the sweep is wrapped in `timeout 180` (`test_driver_box_session::test_dry_run_sweep_has_a_timeout`).
* LOW: unused `--video-plan` removed; `missing` covers every rung; `summary.json` is re-uploaded after `uploads` is
  added; `--only` stops on any budget action; stale stills/video statements fixed; the handoff names the scoped
  rclone file. The `enrich_trials` self-comparison is replaced by a plain trace-attempt count.

## Second pass (review_driver.md "Second pass", fd753f4)

* N1 FIXED: on rc 124 the trace is parsed; a complete run (trace groups + last close/lift rows, or
  `report.attempts_done >= attempts_requested`) is used and records `timed_out: true`; a cut run is NOT RUN. ACCEPT10
  follows the same rule. Tests: `test_timeout_after_a_complete_run_uses_the_data`,
  `test_timeout_after_a_cut_run_is_not_run`, `test_acceptance_timeout_after_a_complete_run_can_pass`,
  `test_acceptance_timeout_after_a_cut_run_fails_with_the_reason`.
* N2 FIXED: rung 1 ranks its winners and tries them in order; a not-expressible winner (G1 alone) logs
  `ADOPT_NEXT_WINNER` and the next expressible one carries the physics; only when none is expressible does it stop.
  Test: `test_rung1_tries_the_next_expressible_winner`.
* N3 FIXED: `source_commit()` reads `$Q4_SOURCE_COMMIT`, then `REPO_ROOT/SOURCE_COMMIT` (`/workspace/cerberus/…`),
  then `~/cerberus-q4/SOURCE_COMMIT`, git last. Test with the container layout:
  `test_source_commit_reads_the_repo_root_next_to_the_code`.
* N4 FIXED: the video step keys on `q4_video.py`'s rc (4 = OOM retry, 5 = NOT AVAILABLE) plus the real printed
  message; the test shim prints the actual message. Tests: `test_video_retries_only_on_an_oom_signature`,
  `test_video_without_capture_support_is_not_retried`.
* N6 FIXED: the gate runs only through the launch hook (no duplicate pre-check). Test:
  `test_one_gpu_gate_call_per_launch`.
* N7 FIXED: q4_run exit 2 stops the ladder as a driver bug. Test: `test_malformed_spec_exit_2_stops_the_ladder`.
* N8 FIXED: completeness uses `report.attempts_requested/attempts_done` and requires close+lift rows in the last
  trial. Tests: `test_report_attempts_done_seam_is_enforced`, `test_last_attempt_without_lift_rows_is_not_run`.
* N9/N23 FIXED: `ACCEPTANCE_PASS/FAIL` carry `complete`, `trials_expected`, `reason` and `dropped_rigid_only`.
  Tests: `test_acceptance_timeout_after_a_cut_run_fails_with_the_reason`,
  `test_acceptance_records_the_source_commit`.
* N10 FIXED: `--scenario-file` is passed to every fake child and loaded there. Test:
  `test_scenario_file_reaches_the_fake_child`.
* N14 FIXED (driver half): a runner-reported `pick_center_dz_applied`/clamp is surfaced as `runner_offset` on the
  trial row; q4ctrl still has to write the field. Test: `test_runner_reported_applied_offset_is_surfaced`.
* ctrl N9 FIXED: an empty trace with a runner not_run reason reports that reason, not "short run". Test:
  `test_empty_trace_with_a_runner_refusal_reason_keeps_it`.
* N15 FIXED: the timeout reason names the limit and the attempt count; a timed-out run's artefact-based success is
  recorded separately (`launch_success_artefacts`).
* N16 FIXED: `--from-rung 4` without `--resume` uses `committed_config.json` or refuses with a message. Tests:
  `test_from_rung4_without_a_committed_config_refuses`, `test_from_rung4_uses_a_committed_config_file`.
* N17 FIXED: an explicit resume epoch is written into the state so a later resume keeps it. Test:
  `test_resume_with_an_explicit_epoch_records_it_in_the_state`.
* N19 FIXED: status/handoff (and the shell's NOT AVAILABLE text) now say capture is implemented (`a6521ec`) and the
  retry is rc/OOM based.
* NOT FIXED here (other owners): N5, N11-N13, N18, N20-N22 are `ops/q4_ops.sh`/coordinator items; the driver-side
  clock-skew guard (M7) remains an ops-only check.

## Live-box round (box 1204613, 2026-12-08)

* HELD is now the PLAN definition in `Q4/q4_verdicts.py`: cube rise >= 8 cm and every row of the last 1 s within
  1 cm of the pad midpoint (per-row `pad_mid_dist`), computed from the trace in the driver and in the offline
  re-verdict. The Q3 tag is kept unchanged as `HELD_Q3`; contact is a precondition only when contact data exist,
  otherwise the trial records `contact_state: NOT MEASURED`. Tests: `test_plan_held_and_q3_held_are_reported_side_by_side`,
  `test_plan_held_survives_a_noisy_height_window`, `test_plan_held_uses_the_max_rise_and_the_last_second_distance`,
  `test_contact_precondition_only_when_contact_data_exist`.
* Offline re-verdict of the pulled traces (G0..G7, K0..K3z): `Q4/evidence/reverdict_offline.md`, produced by
  `Q4/evidence/reverdict_offline.py` (no simulator). New HELD totals: G2 3/3, G3 3/3, K0 3/3, K1 3/3, K2 3/3, K3 3/3;
  G0/G1/G4/G5/G7 0/3; K0z/K3z 0/3 (frozen arm); G6/G8 have no trace (read-back NOT RUN).
* D3 FIXED in `docs/arena_spike/q3/q3_readback.py`: offset read-back uses a 1e-6 relative (float32) tolerance;
  tests `test_driver_offset_tol.py` (float32 0.0099999998 passes, a real change is still rejected). Logged in
  `SHARED_CHANGES.md`.
* `--accept-config default|NAME|PATH` runs ACCEPT10 only on that config (default = G2 physics + hold as_run + normal
  cube), writes `committed_config.json`, and still honours the budget. Tests:
  `test_accept_config_runs_acceptance_only`, `test_accept_config_accepts_a_json_file`.
* The live-run gate NVML transient retry and the box-session `--no-stills` edit are kept and committed.

## Verified (after the last code edit)
- `python3 -m pytest docs/arena_spike/q4/tests -q` -> **347 passed, 1 skipped** (2026-12-08; includes the other
  agents' suite plus this track's 143: specs 19, rules 41, budget 9, gate 45, box session 7, CLI 12, metrics 8,
  offset tolerance 2 — the gate file runs the real driver, writers, verdict code and rclone upload to a local `r2`
  alias).
- `python3 -m pytest docs/arena_spike/q3/tests common/cerberus_compat/tests policy/manipulation/go2_arx5_stack -q`
  -> **250 passed, 2 skipped**.
- `ruff check` on all `q4_*.py` and `tests/test_driver_*.py` -> clean.
- `bash -n q4_box_session.sh` and its `--dry-run` -> rc 0, 18 `[dry-run]` command lines, no file created.
- `q4_preflight_attrs.py` -> `Q4/evidence/preflight_ga_api_q4.txt`: **43 attribute chains, 0 missing** (now includes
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
- Capture/video seam (since `q4ctrl`'s `a6521ec`): `q4_run.py` honours `capture_dir/width/height/single` and both
  procedures write `stills/attempt_XX_*`. `q4_video.py` returns 4 on an RTX OOM (the session retries once at 480x270
  single camera) and 5 when capture failed/unsupported (the session logs `video NOT AVAILABLE` and does not retry).
  Nothing is faked; stills never cost a trial.

## Needs from others
- `q4ctrl` / `q4_run.py` (not present yet): CLI per CONTRACT 3.3 (`--variant --spec-json --attempts --out-dir`), exit
  0/3/4, no `summary.json`; trace phases `settle/close/hold/lift/top` for `rung1_rigid` with the live cube position per
  row; `procedure`, `hold`, `cube_start`, `rigid_gain_scale`, `close_ramp_s`, `lift_height_m`, `lift_speed_scale`,
  `settle_delay_s`, `pick_center_dz`, `mount_z_m`, `stills`; whether `mount_z_m` is supported (else NOT RUN); whether
  absolute-mode IK exists (`ik_mode="absolute"`; else `K_absIK` is NOT RUN). Capture keys are implemented.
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
