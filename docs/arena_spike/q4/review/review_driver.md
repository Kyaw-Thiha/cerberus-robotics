# Q4 review — part `driver` (orchestration, rules, budget, launch, upload, fake gate, box session)

Reviewer: `q4reviewd` (read-only). Worktree HEAD at review time: `db4e5f2` (the driver code is the same as `117bd72`;
`db4e5f2` only adds `ops/q4_ops.sh` and `briefs/review.md`). Nothing in this review changes code or tests: mutations were
made only in `/tmp/mut4`.

What I ran (MEASURED, all on the laptop, HEAD `db4e5f2`):

* `python3 -m pytest docs/arena_spike/q4/tests -q` → **223 passed** (218 s). Driver files alone: **94** (23 gate + 71
  fast).
* `python3 -m pytest docs/arena_spike/q3/tests common/cerberus_compat/tests policy/manipulation/go2_arx5_stack -q` →
  **250 passed, 2 skipped**. Combined: 473 passed, 2 skipped (matches the coordinator).
* `ruff check docs/arena_spike/q4` → clean.
* `python3 docs/arena_spike/q4/q4_preflight_attrs.py` → **41 attribute chains, 0 missing**.
* `--mode fake` end to end twice (`default`, `nothing_penetration`): 180 / 195 files on a local `r2` alias; read the
  summaries, verdicts and Markdown by eye.
* SIGKILL mid-variant, then `--resume`; and a rerun without `--resume` (both below).
* 4 mutations in `/tmp/mut4` (rules, budget, specs, driver lift window): every one was caught.

## Findings, ranked

**CRITICAL C1 — the launch timeout is shorter than the driver's own estimate for ACCEPT10, and a timed-out run counts
as a success.** `q4_ladder_driver.py:50` sets `LAUNCH_TIMEOUT_S = 600.0`, while `:49` budgets `EST_H["accept10"] = 0.20`
h = **720 s** (Q3's default was 900 s, `q3_arena_driver.py:343`). `q3_launch.launch_with_crash_retry` marks a run
successful whenever `report.json` + `trace.jsonl` exist and are fresh (`q3_launch.py:107-113`), even at rc 124. I proved
that with a child that wrote both artefacts and then slept past a 2 s timeout: record `{'success': True, 'rc': 124}`.
So ACCEPT10 (10 attempts; Q3 measured 3-4 min for 3 attempts, i.e. ~9-12 min for 10 plus stills rendering) can be killed
mid-run and still be treated as complete. Why it matters on the box: the run that decides PASS/FAIL is the one most
likely to be cut, and `rung4_decision` then sees fewer than 10 trials. Smallest fix: a per-variant timeout (`>= 1800 s`,
3600 s for ACCEPT10), and treat `rc == 124` as NOT RUN/partial (see C2). Owner `q4driver`.

**CRITICAL C2 — rules branch on fewer trials than requested; a partial run is reported as a hold.** The driver parses
whatever trace rows exist (`build_summary`, `:157-193`) and `rule_series` (`:553-558`) drops the `attempts` field, so
`rung1_decision` counts HELD over however many trials were written. I fed `q4_rules.rung1_decision` a G0 with 2 trials,
2 HELD: it returned `GOTO_RUNG2`, adopt `G0`, reason "G0 HELD 2/3" — the ladder would then skip G1..G8 on a truncated
control. The same missing guard makes a 9-trial ACCEPT10 return `STOP_UNCOVERED` instead of the acceptance gate
(`q4_rules.py:324-328`). This is reachable through C1, through an RTX OOM that kills the process after the first
attempts, or through any crash after `trace.jsonl` was opened. Smallest fix: require `len(trials) == attempts` (or a
per-variant `complete` flag derived from `report.json`) before applying any rule; a short variant is NOT RUN. Owner
`q4driver`.

**CRITICAL C3 — an adopted rung-1 `close_ramp_s` is silently dropped in rung 2 and acceptance.** `q4_specs.py:170`
(`RUNG1_ONLY_KEYS`) omits `close_ramp_s`, so `physics_fragments()` (`:173-176`) and `as_pipeline()`
(`q4_ladder_driver.py:196-201`) carry it into every `pick_pipeline` spec. Only `q4_rigid.py:169` implements it;
`q4_run.py:122-153` never maps it to a recorder flag, `q4_physics.apply_physics_overrides` (`:420-452`) does not know it,
and `q4_readback` does not verify it — so the read-back gate passes and the run proceeds without the ramp. MEASURED:
`S.physics_fragments("G1")` and `D.as_pipeline(S.get("G1"))` both contain `close_ramp_s: 2.0`, and `rg close_ramp`
finds no pipeline implementation. Why it matters: PLAN rung 1 rule 2 says a single-variant win "is a physics fix …
adopt it … go to Rung 2 with it applied"; if G1 (slow close) is the fix, rung 2 and ACCEPT10 test a different gripper
than the one that held, and the ladder can report "the fix did not transfer" and burn the cap. Owner `q4driver`
(strip rigid-only keys and record a loud `DROPPED_RIGID_ONLY` decision) plus `q4ctrl` if the ramp is to be honoured in
the pipeline.

**HIGH H1 — falsy-zero in the rung-2/rung-3 rules turns a perfect 0.0 mm rise into "no result".**
`q4_rules.py:260` and `:277` use `(mean or 1e9)`; `:314-316` uses `-(mean or 1e9)`. MEASURED: K1 = `[0.0, 0.0, 0.0]`,
HELD 2/3, K2 = 24 mm → `STOP_UNCOVERED`; with K2 = 2 mm, K2 is adopted over the perfect K1; in rung 3 a 0.0 mm variant
loses to a 2.0 mm one. A perfectly stationary closed-loop hold (`closed_loop` with no contact push) or a trace whose
close rows share an `eef_z` yields exactly 0.0, so this can hide the plan's key branch. Fix: `x if x is not None else
1e9`. Owner `q4driver`.

**HIGH H2 — `--resume` without an explicit epoch silently resets the budget clock.** `main()` fills
`--session-start-epoch` with `time.time()` when it is 0 (`:984-985`), and `load_state` adopts the saved
`session_start` only when the argument is still 0 (`:254-255`). MEASURED: state had `session_start=1796684573`, and
`--resume` without the flag logged `budget=0.000 h / 2.500 h, $0.000`. The box session always passes the epoch
(`q4_box_session.sh:185-187`), but its own batch runner `ops/q4_ops.sh launch` has no resume subcommand and the handoff
recipe is `--resume ...` (`BOX_HANDOFF_Q4.md:148-150`). Separately, rerunning the one command without `--resume`
restarts the ladder and repeats work (MEASURED: G0's fake launch marker went 1 → 2). Fix: on `--resume` always prefer
the saved `session_start` unless a new one is explicitly given, and pass `--resume` automatically when
`ladder_state.json` exists (or add an ops `resume`). Owner `q4driver`.

**HIGH H3 — the budget is checked but the next launch is never tested for fit.** `prelaunch` (`:585-605`) handles
`exhausted()` and the 80 % jump, but nothing calls `Budget.can_start()` before a launch, although it exists
(`q4_budget.py:64-69`) and the plan says enforce the cap from timestamps. A variant can start at 99.9 % and run its
whole duration past the cap; with the poweroff timer at cap + 10 min (`ops/q4_ops.sh:110-111`) a late ACCEPT10 can be
cut by the box poweroff. The overrun is bounded by one variant (~$0.2 at worst), but it is unbudgeted spend. Fix:
`prelaunch` takes the variant's `EST_H` and returns `stop`/`rung4` when `not budget.can_start(est)`. Owner `q4driver`.

**HIGH H4 — the GPU gate runs once per variant, not before every launch/relaunch.** `check_gate` is called in
`run_variant` (`:468`); `launch()` then starts up to 3 crash retries, one CUDA relaunch and one stills relaunch
(`:420-443`) with no re-gate. PLAN section 7 and the brief both say the gate runs before each launch. If the GPU dies
between attempts (the 1204088 failure mode), the relaunch burns a launch before anything notices. Fix: gate inside the
launch loop (or pass a callable to `q3_launch`). Owner `q4driver`.

**HIGH H5 — the video step cannot produce a video and spends launches proving it.** `q4_run.py` has no
`capture_dir`/capture handling (`rg capture_dir q4_run.py` shows only the stills flag at `:143` and the rigid camera
enable at `:308`), so `q4_video.py` always ends in "NO VIDEO" and rc 4 (`q4_video.py:83-87`). The box session then
retries once at 480x270 *on any nonzero rc* (`q4_box_session.sh:217`), while PLAN section 7 permits that retry only on
an out-of-memory failure — so the step deterministically costs up to 4 Kit launches (2 entries × 2 attempts) and still
delivers nothing. Owner `q4ctrl` (implement capture keys) and `q4driver` (retry only on OOM / skip when the runner
declares capture unsupported). Cost is small (~$0.05-0.15) but PLAN section 7 is unmet.

**HIGH H6 — a stills OOM that kills the process before the trace is written loses the variant.** The no-stills relaunch
requires `merged["success"]` (`:436`); if the OOM aborts the process before `report.json`+`trace.jsonl` are fresh,
`success` is False, the code falls through to "readback.json missing" and marks the variant NOT RUN — the opposite of
"stills must never cost a trial". Fix: trigger the no-stills retry on the OOM signature in the log regardless of
`success`, and do not require `stills_found == 0`. Owner `q4driver`.

## MEDIUM

* **M1 — a no-op upload is reported as done.** `upload()` (`:298-306`) returns True whenever `upload_file` does not
  raise, but `upload_file` returns `{"mode": "none"}` when no target is set (`upload.py:41-42`). A manual run without
  `--r2-target` (and without `Q3_R2_TARGET`) records successful uploads that never happened. Fix: require
  `mode != "none"`. Owner `q4driver`.
* **M2 — the rung-3 mount variants run unconditionally.** `RUNG3_NAMES` (`q4_specs.py:198`) and the rung-3 loop
  (`:736-748`) always run `R3_mount0.0` and `R3_mount0.07`, although the plan conditions them on a z = 0.0 mount
  assumption and `q4ctrl` documents 0.0 as NOT SUPPORTED and 0.07 as the baked no-op (`status/ctrl.md:43-50`).
  `R3_mount0.07` duplicates `R3_off0` (~4-5 min) and can even be "adopted" as the best variant. Fix: skip both when
  the premise is false, or run only 0.0 as a documented NOT RUN. Owner `q4driver`.
* **M3 — the rung-3 "which limit binds" evidence is missing.** PLAN rung 3 asks to log which limit binds when a
  commanded offset is not reached. The driver records `offset_at_close` (`:90-154`) and flags > 8 mm, but never compares
  `pick_center_dz` with the achieved offset nor surfaces a counter limit. Fix: add the achieved-vs-commanded delta and
  the runner's limit field to the per-trial row. Owner `q4driver`.
* **M4 — dry-run decisions ignore the scenario's failure kind.** `q4_fake_run.predicted_trials` (`:471-481`) only emits
  HELD tags, so `--mode dry-run --fake-scenario nothing_penetration` prints `GOTO_RUNGR` instead of `RUN_EXTRA
  G2_10mm` (MEASURED). Diagnostic only, but this is the coordinator's pre-box check. Fix: derive the predicted tags
  from the scenario's `kind` the way the fake trace does. Owner `q4driver`.
* **M5 — acceptance provenance is not the source commit.** `write_acceptance` records `git rev-parse HEAD` (`:781-790`)
  run inside the box container; `ops/q4_ops.sh ship` ships a `git archive` and re-inits a synthetic repo (`:120`), so
  the hash is either that box-only commit or empty (git may be absent in the image). `committed_config.json` therefore
  cannot be traced to the reviewed commit. Fix: have `ship` record the source HEAD and the driver copy it. Owner
  `q4driver` (accept an env/file), coordinator for the ship half.
* **M6 — the HELD tag's 1 cm radius is checked at one instant, not over 1 s.** `verdicts.trial_tags:95-105` requires
  `pad_mid_dist_top_m <= 0.01` only at the best row; `stable_s` only checks z. The driver pins the constants but
  imports the weaker semantics, so a cube that drifts out and back within the second can be tagged HELD. Inherited
  from Q3 (contract says import it), but the plan's wording is stricter — state this in the report's HELD definition.
* **M7 — no clock-skew guard.** The budget compares `time.time()` with the create epoch supplied by the coordinator.
  A box clock minutes behind understates spend against a hard money cap. One `date -u +%s` comparison with an
  independent clock would catch it. Owner `q4driver`/coordinator.
* **M8 — a crash followed by a read-back failure is reported as a Kit crash.** `run_variant:477-485` keys on
  `crash_count > 0 and not success` before reading `readback.json`, so a first-launch crash plus an exit-3 read-back
  failure is labelled `kit_startup_crash`, hiding the real read-back reason. NOT RUN either way; reason accuracy.
* **M9 — the sweep has no timeout.** `q4_box_session.sh:83` runs `rclone copy` with no timeout; a hung network call
  blocks the session (and the video gate) with no feedback. The per-file uploads use 180 s (`upload.py:55`). Owner
  `q4driver`.

## LOW

* `--video-plan` is parsed (`:982`) but never used.
* `finish()` "missing" only checks rung-1 and rung-2 names (`:931`); rung-3/4 gaps rely on the decision log.
* The `enrich_trials` mismatch guard (`:102-106`) compares `parse_trace`'s own grouping with itself — dead code.
* The summary is uploaded before the `uploads` field is added (`:518-520`), so the remote copy lacks it.
* `--from-rung 4` without `--resume` ignores any adopted/committed config and runs K1 defaults (`:763-768`).
* `q4_video.py:67` globs `still_*.png` at the out root, while `q4_stills` writes `stills/attempt_*.png`; those stills
  are not uploaded by the video script (the session sweep eventually covers the data dir).
* `--only` ignores a mid-list budget jump (`run_only:857-861` breaks only on "stop").
* `status/driver.md` still says `run_pick` captures no stills; `q4_run.py:421-453` now does.
* `BOX_HANDOFF_Q4.md` should state that the box's `~/.config/rclone/rclone.conf` must be the scoped file (the ops
  helper does this at `ops/q4_ops.sh:109`, but the handoff's one command does not say it).

## Plan conformance: every branch

| PLAN sentence (section 4/5) | code | test | verdict |
|---|---|---|---|
| G0 HELD ≥ 2/3 → rung 2 with G0 physics | `q4_rules.py:153-156`; early stop `q4_ladder_driver.py:627-634` | `test_g0_holds_two_of_three…`, `test_exactly_two_of_three…`; gate `default` | OK (early skip is logged in DECISIONS; rule 1 has priority) |
| Some G1..G7 HELD → adopt it | `q4_rules.py:157-165` | `test_g0_fails_and_g3_holds…`, `test_two_winners…`; gate `g3_holds_accept_fails` | OK; tie-break MEASURED by test |
| Only G8 HELD → leave-one-out ×7, smallest set, one verify | `:170-173`, `:213-234`; driver `:645-667` | `test_only_g8_holds…`, `test_leave_one_out…`, `test_leave_one_out_with_no_removable…`; gate `only_g8_holds` | OK (G8_min counted as an extra, logged) |
| PENETRATION → G2 with 10 mm boxes | `:176-179`; `q4_specs.py:140-141` | `test_penetration_branch…`; gate `nothing_penetration` | OK |
| EXPELLED → normals + G2 and G3 | `:180-183`; `G2G3` combined | `test_expelled_branch…`; gate `nothing_expelled` | OK (combined variant logged in DECISIONS) |
| BLOCKED + slipping → friction/gripper ×10, then half speed | `:135-143`, `:184-187` | `test_blocked_with_slipping…`, `test_blocked_without_slipping…`; gate `nothing_blocked` | OK |
| At most two extra variants per rung | extras lists `:176-187`; BLOCKED has two | same tests | OK |
| Nothing explains it → rung R | `:188-190` | `test_no_tag_goes_to_rung_r`; gate `nothing_untagged` | OK |
| K0 does not reproduce (< 10 mm) → STOP, spread reported | `:254-258` | `test_k0_as_run_mean_under_10mm…`; gate `k0_unstable` | OK (band 21-26 not enforced; plan's rule is only <10) |
| K1/K2 < 5 mm and HELD ≥ 2/3 → adopt, rung 4 | `:259-267` (coordinator widened to any K) | 5 tests incl. K0z/K3z/K3 and preference | OK; H1 is the 0.0 boundary |
| K1+K2 ≥ 15 mm and G0 held → K_absIK, report, STOP | `:268-275`; driver `:717-727` | `test_exactly_15mm…`, `test_after_absolute_ik…`; gate `k_high_g0_held` | OK |
| Rise gone but not HELD → rung 3 | `:276-284` | `test_rise_gone_but_not_held…`; gate `rise_gone_not_held` | OK |
| Anything else → STOP_UNCOVERED, exact numbers | `:285-289` | `test_exactly_5mm…`, `test_high_rise_without_g0…`; gate `gap_between_5_and_15` | OK |
| Rung 3 offsets 0/−0.012/−0.019, timing, mount, offset logging, pick best | `q4_specs.py:197-207`; driver `:732-759` | `test_rung3_variants…`, `test_rung3_picks…`; gate `rise_gone_not_held` | Partial: mount unconditional (M2), limit binding not logged (M3) |
| ACCEPT10, PASS iff ≥ 5/10, write committed config / FAIL table | `q4_rules.py:324-334`; driver `:762-797` | `test_acceptance_boundary…`, `test_acceptance_with_a_partial_run…`; gates `default`, `g3_holds_accept_fails` | OK at the boundary; C1/C2 make a partial 10-attempt run likely |
| Rung R: ≥5/10 stack fine, <5/10 W2a; unavailable → STOP | `:338-352`; driver `:800-816` | `test_rung_r_boundaries`; gate `…rung_r` | OK (REF_LAB NOT AVAILABLE, as designed) |
| 80 % of either cap → rung 4 or report; 100 % → stop | `q4_ladder_driver.py:585-605`; `q4_budget.py` | `test_budget_at_80_percent…`, `test_budget_exhausted…`, 9 budget tests | OK at the boundaries; H3 (no fit check), M7 (skew) |
| Uncovered result → stop and report | every rule returns `STOP_UNCOVERED` | branch tests | OK |

## Budget arithmetic

* Constants match the plan: 2.5 h, 2.7 USD, 1.086559 USD/h (`q4_budget.py:16-19`). 2.7/1.086559 = 2.4849 h, so USD
  binds first; 80 % = 1.9879 h or $2.16. MEASURED by the 9 budget tests, including exact 80 %/100 % on both caps.
* Estimates: 0.06 h (3.6 min) rung 1, 0.07 h pipeline, 0.20 h acceptance, 0.15 h video (`:49`). These match Q3's
  measured 3-5 min per 3-trial variant plus 35-60 s Kit start; ACCEPT10's 12 min is plausible.
* Worst plausible ladder: 9 rung-1 + 8 follow-up + 6 K + 6 rung-3 variants ≈ 3.6-4.2 min each ≈ 110-130 min, plus
  12 min acceptance — inside 2.5 h but with little margin. The common path (G0 holds) is ~45 min.
* Defects: no fit check before a launch (H3); the 600 s launch timeout contradicts the 720 s acceptance estimate (C1);
  no clock-skew check (M7). Crash chains are costed: `q3_launch` asks the budget before a retry (`q3_launch.py:119`).

## Launch commands, compared with Q3 `box_session.sh`

| item | Q3 | Q4 | verdict |
|---|---|---|---|
| args | bucket, prefix, epoch, [budget_h] | bucket, prefix, epoch, cap_h, cap_usd | OK |
| rclone mount | `$RCLONE_CONF` default `~/.config/rclone/rclone.conf`, read-only to `/run/secrets/…` | same at line 44/67 | OK (ops installs the scoped file there) |
| container env | EULA, CERBERUS_DRIVER, LW_API, three thread vars, PYTHONFAULTHANDLER | same (`:62-67`) | OK |
| GPU gate | prep checks torch only | separate `nvidia-smi -L` + torch, stops if torch False (`:159-182`) | Better (1204088) |
| driver gate | none | per variant, direct inside the container / docker from the host (`:353-393`) | OK; H4 for retries |
| prep | 3 assets, 12-char md5 | 4 assets, full md5, pxr, PhysxSchema, q4_physics, PREP_OK/PREP_FAILED | Better |
| driver call | q3 driver | `q4_ladder_driver.py --mode real --out … --session-start-epoch … --cap-h … --cap-usd …` | OK; no `--resume` (H2) |
| video | 3 entries, retry | per plan entry, retry at 480x270 on any failure | Retry condition wrong (H5) |
| sweep | after every step | same, plus `--dry-run` | OK; no timeout (M9) |
| dry-run | none | prints every docker/rclone command, runs none | OK (tested) |
| exit | budget/hours | ladder rc | OK |

Container needs that the driver relies on: `rclone` (uploads), `git` (acceptance provenance; may be absent → M5),
`/isaac-sim/python.sh` (runner and gate), and the repo at `/workspace/cerberus` with the four assets. The driver itself
uses `docker` only when `/isaac-sim/python.sh` is absent, so it works both on the host and inside the image.

## Upload, state, resume (kill test)

* Upload after every variant: yes — summary is rebuilt from the trace with `parse_trace` + `trial_tags`, then
  `summary.json`, `readback.json`, `physics_dump.json`, `trace.jsonl`, `report.json`, `contact_normals.jsonl`,
  `arm_error.jsonl`, `run.log`, `launches.json` and the stills tree are uploaded, then `ladder_state.json` and
  `ladder_results.md` (`:308-321`, `:259-269`). MEASURED on the local `r2` alias (180 and 195 files).
* State: `ladder_state.json` holds phase, series, decisions, committed, physics, budget. After a SIGKILL during K2 the
  state was `phase=rung1, series=[G0,K1]`, with K2's launch marker present but no summary; `--resume` skipped G0/K1 and
  reran K2. Correct.
* Rerun without `--resume` relaunches completed variants (G0 marker 1 → 2). Combined with H2 this is the main
  duplicate-spend risk.
* A timed-out launch is not surfaced as partial (C1/C2).

## Does the fake exercise the real path?

Yes for the parts that matter on CPU: the driver subprocess, the real `q3_launch`, `q3_arena_driver.parse_trace`,
`verdicts.trial_tags`, the real `q4_readback.verify` (via `q4_physics.verify_physics`), the real writers and
`upload.py` against a local `r2` alias. 23 end-to-end tests assert the decision path AND the files on the fake remote.

Bypassed (and therefore still box-only): the real `q4_run.py` build and its exit paths; real knob application and
observation; real trace contents (the fake derives tags from synthetic geometry, which is good for the verdict code but
not for the physics); real stills (1×1 PNG); `demos.hdf5` (the pipeline runner writes one per variant; the fake does
not, so its upload is untested — the session sweep covers it); the video path; the real Kit crash signature (the fake
prints a matching line, which Q3's detector accepts).

## Secrets

No `.env` read, no environment dump, no credential value printed in the driver files. The only credential path is the
read-only rclone mount, and `upload.py` redacts the config path from errors. The ops helper installs the scoped config
on the box. No KEYLIKE item was seen.

## What I could not check

* The real Kit/Isaac launch, the real `q4_run.py` behaviour and every GPU-only branch (no GPU here; `q4_run.py`,
  `q4_rigid.py`, `q4_hold.py` are `ctrlphys`'s part).
* Real timings (the 600 s timeout verdict is arithmetic plus Q3's measured range, not a box measurement).
* rclone over the network (the local alias is the same code path, but not the R2 service).
* Camera/stills/video rendering and RTX OOM behaviour.
* `ops/q4_ops.sh` execution (no box); I only read it for the resume and git-provenance interactions, since it is
  coordinator-owned and outside my part's file list.
* The 10 mm USD asset's internals (md5 only: `4c91c7da7077eea9b9bbd9bc5250b325` matches the handoff).

## What is solid

The fragment-based spec table (G8 and leave-one-out cannot drift; pinned by tests), the rule table's branch order and
boundaries (36 pure tests, exact 2/3, 5 mm, 10 mm, 15 mm, 5/10), the budget arithmetic, the reuse of the Q3 crash
retry, the per-variant writer/upload path, the fake gate, and the honest handoff's NOT RUN notes. The mutations I tried
(rules threshold, 80 % constant, G4 effort, driver lift window) were all caught by the existing tests.

# Second pass (re-review after `31366ba`)

Reviewed at HEAD `257e8fa` (driver fixes in `31366ba`; `q4ctrl`'s capture/exit-code changes in `a6521ec`/`4f25c7c`).
No code or test edits; mutations were made in `/tmp/mut5` only. Everything below is MEASURED on the laptop unless
labelled INFERRED.

Checks I ran after reading the fixes:

* `python3 -m pytest docs/arena_spike/q4/tests -q` → **296 passed** (401 s; driver subset **121** tests: specs 19,
  rules 41, budget 9, gate 32, box session 7, CLI 10, metrics 3).
* `python3 -m pytest docs/arena_spike/q3/tests common/cerberus_compat/tests policy/manipulation/go2_arx5_stack -q` →
  **250 passed, 2 skipped**.
* `ruff check docs/arena_spike/q4` → clean. `q4_preflight_attrs.py` → **43 chains, 0 missing**.
* Fake ladders read by eye (`default`, `short_accept`), plus `timeout`, a 79 % budget run, and a custom G1+G3 probe;
  `q4_box_session.sh --dry-run` (19 `[dry-run]` lines, `--resume` present, `timeout 180` present, no files created).
* 16 mutations of the fixes in `/tmp/mut5`; every one made its intended test fail (table below). Two extra probes:
  a complete 3-attempt trace returned at rc 124 (the C1 rule), and the video OOM message the real script prints.

## Verdict on every first-pass finding

Legend: FIXED = the defect is gone and a test catches a mutation of the fix; FIXED-BUT-WRONG = the intended behaviour
is wrong in a case the tests do not model; PARTIAL = the main half is in place, a requested half is not.

| item | verdict | evidence (file:line) | mutation result |
|---|---|---|---|
| C1 timeout 600 s < 720 s estimate | **FIXED-BUT-WRONG** | `q4_ladder_driver.py:50-54` (1800/3600), `:465-468`, `:473`; the *rc-124 rule* at `:502-503`, `:543-552` is the wrong half — see N1 | mutating `launch_timeout` to 600 s → `test_launch_timeouts_exceed_the_estimates` fails (caught) |
| C2 no trial-count guard | **FIXED** | `q4_ladder_driver.py:583-593` marks `trials != attempts` NOT RUN; `q4_rules.py:66-79` makes every rule refuse it; `q4_rules.py:339-344` makes a partial acceptance ACCEPT_FAIL | mutating the guard to `if False:` → `test_short_run_is_not_run…` fails (caught) |
| C3 `close_ramp_s` carried into pick | **FIXED** | `q4_specs.py:170-190` (`RIGID_ONLY_KEYS` + `physics_fragments`/`pick_spec`), `q4_ladder_driver.py:640-659` (`DROPPED_RIGID_ONLY`, G1-only stop) | removing `close_ramp_s` from `RIGID_ONLY_KEYS` → `test_rigid_only_keys_are_stripped…` fails (caught); the new G1-alone behaviour has its own regression, N2 |
| H1 falsy-zero mean | **FIXED** | `q4_rules.py:270-276`, `:327-331` (explicit `is not None`) | reverting `_mean` to `value or 1e9` → `test_zero_rise_k1…` fails (caught) |
| H2 resume budget reset | **FIXED** | `q4_ladder_driver.py:293-294`, `:1113-1128`; `q4_box_session.sh:184-190` | inverting the load_state condition → `test_resume_keeps_the_saved_session_start…` fails (caught); a subprocess test also covers the no-epoch case |
| H3 no `can_start` | **FIXED** | `q4_ladder_driver.py:702-712`; 79 % run MEASURED to still jump (see below) | disabling the check → `test_budget_does_not_start…` fails (caught) |
| H4 gate not before relaunches | **FIXED** | `q4_ladder_driver.py:435-444` (`_gated_runner`), `:476-480`; host/container commands `:395-401` | `runner=self._gated_runner` → `runner=None` → `test_gpu_gate_blocks_a_relaunch…` fails (caught); the fix double-gates, N6 |
| H5 video retry / capture | **FIXED-BUT-WRONG** | capture is now real (`q4_run.py:193-203`, `:332-359`; `status/ctrl.md:65-81`); `q4_video.py:56-60` passes `capture_dir/width/height/single` and q4_run defaults `capture_every=3`, `capture_fps=10` — the seam matches. But `q4_box_session.sh:220-229` keys the retry on a log token `q4_video.py` never prints (N4) | no test mutation: the test's docker shim prints the raw OOM token, which the real script does not; a real-message shim demonstrated no retry |
| H6 stills OOM before the trace | **FIXED** | `q4_ladder_driver.py:491-501` (OOM regardless of `success`) | adding the old `merged["success"]` precondition → `test_stills_oom_before…` fails (caught) |
| M1 no-op upload counted | **FIXED** | `q4_ladder_driver.py:337-345` (`mode != "none"`) | reverting to `return True` → `test_upload_without_a_target…` fails (caught) |
| M2 mount variants launched | **FIXED** | `q4_specs.py:208-217` (`MOUNT_Z_STATUS`), `q4_ladder_driver.py:864-867` (`skip_variant`) | disabling the skip → the rung-3 gate test fails (caught) |
| M3 achieved-vs-commanded offset / limit | **PARTIAL** | `q4_ladder_driver.py:187-201` adds `commanded_offset_m`, `achieved_offset_m`, `offset_delta_m`, `at_limit`; but `at_limit` is the *finger-joint* limit, not the counter/reach limit PLAN rung 3 asks about, and no runner field exists for the latter (N14) | nulling `commanded_offset_m` → the rung-3 gate test fails (caught) |
| M4 dry-run ignores failure kind | **FIXED** | `q4_fake_run.py:513-525`; the PENETRATION dry run now prints `RUN_EXTRA -> G2_10mm` | removing the tag derivation → `test_dry_run_decision_path…` fails (caught); but custom `--scenario-file` still does not reach the child (N10) |
| M5 acceptance provenance | **FIXED-BUT-WRONG on the box** | `q4_ladder_driver.py:910-929` checks `$Q4_SOURCE_COMMIT`, then `~/cerberus-q4/SOURCE_COMMIT`, then git; `ops/q4_ops.sh:122` writes that file on the **host**, while the driver runs in the container as root (HOME=/root, repo at `/workspace/cerberus`) and the env var is not passed (N3) | renaming the `~/cerberus-q4` path → `test_source_commit_prefers_env_then_file` fails (caught); that test cannot model the container layout |
| M6 HELD radius at one instant | **FIXED** (informational) | `q4_ladder_driver.py:199-201`, `:223-229` (`held_strict`, `held_definition`); the tag itself is unchanged by design | making `held_strict` ignore the window → `test_held_tag_is_kept…` fails (caught) |
| M7 clock skew | **FIXED** (operational) | `ops/q4_ops.sh:124-126` (`clock`, ±20 s), called by `provision:112`; the driver itself is still unguarded if run without ops (LOW note) | no test mutation (shell, no unit test); read and ran `bash -n` |
| M8 read-back failure labelled a crash | **FIXED** | `q4_ladder_driver.py:540-542` | removing the read-back-first branch → `test_readback_failure_is_reported…` fails (caught) |
| M9 sweep has no timeout | **FIXED** | `q4_box_session.sh:78`, `:83` (`timeout 180`) | removing it → `test_dry_run_sweep_has_a_timeout` fails (caught) |
| LOW unused `--video-plan` | FIXED | argument removed from `q4_ladder_driver.py` | none (no test) |
| LOW `missing` only rungs 1–2 | FIXED | `q4_ladder_driver.py:1075` (`S.RUNGS.values()`) | none |
| LOW tautological trace guard | FIXED | `q4_ladder_driver.py:108-121` (`trace_attempts`) | none |
| LOW summary uploaded before `uploads` | FIXED | `q4_ladder_driver.py:596-599` | none |
| LOW `--from-rung 4` ignores committed | **NOT FIXED** | `q4_ladder_driver.py:891-897` still falls back to `accept10_spec(rung2_spec("K1", …))` | none |
| LOW video stills glob | FIXED | `q4_video.py:73` includes `stills/*.png` | none |
| LOW `--only` ignores a budget jump | FIXED | `q4_ladder_driver.py:999-1003` breaks on any action | none |
| LOW stale "run_pick captures no stills" | FIXED for that claim | `status/driver.md` now says both procedures capture stills | none; but a new stale capture claim remains (N19) |
| LOW handoff scoped rclone | FIXED | `BOX_HANDOFF_Q4.md:19-22` | none |

## Open items from the second pass, ranked

**CRITICAL N1 — the rc-124 rule throws away a COMPLETE run (a finished acceptance can be turned into
ACCEPTANCE_FAIL).** `q4_ladder_driver.py:543-552` marks a variant NOT RUN whenever any launch returned rc 124, before
looking at the trace. `q3_launch` treats a run that wrote its artefacts as successful even at rc 124 *because the
recorder is known to hang in shutdown on this image* (`q3_launch.py:79-82`). MEASURED: the fake `timeout` scenario
writes all 3 attempts and then returns 124; `parse_trace` finds **3 complete trials**, yet the driver writes
`trials: 0, not_run: true`. For ACCEPT10 this is a finished 10-attempt run reported as ACCEPTANCE_FAIL (and the
`test_timeout_rc124_is_not_a_success` test asserts that wrong outcome, because the fake scenario is a post-completion
hang, not a cut run). Smallest fix: on `timed_out`, parse the trace; if it has `attempts` groups and the last group
has close+lift rows (or `report.attempts_done == attempts`), use it and record `timed_out: true`; otherwise NOT RUN.
Owner `q4driver`. (The C2 guard already covers the genuinely short case.)

**HIGH N2 — the G1-alone stop preempts another expressible rung-1 winner.** `q4_rules.py:166-173` picks the best
winner by HELD, then mean rise, then index; with G1 and G3 both HELD 2/3 and equal rise, G1 wins (lowest index), and
`q4_ladder_driver.py:651-655` then stops because G1's only knob is the untestable ramp. MEASURED with the real
functions: `rung1_decision` returns `GOTO_RUNG2 adopt G1 winners ['G1', 'G3']`, and `adopt("G1")` stops; G3 (friction,
expressible in the pipeline) is never used. In the fake ladder this costs a rung-1 session (~30 min) and reports "stop";
the G1-alone test only covers the single-winner case. Smallest fix: filter `winners` to candidates whose physics does
not collapse to G0 after stripping rigid-only keys, or on `adopt() == "stop"` try the next winner in rank order and stop
only when none is expressible. Owner `q4driver`.

**HIGH N3 — the acceptance source commit is still not the reviewed commit on the box.** `q4_ladder_driver.py:916`
looks for `Path.home()/"cerberus-q4"/"SOURCE_COMMIT"`; the driver runs inside the container (`q4_box_session.sh:86-99`),
where HOME is `/root` and the repo is `/workspace/cerberus`. `ops/q4_ops.sh:122` writes the file on the host at
`~/cerberus-q4/SOURCE_COMMIT` (i.e. `/workspace/cerberus/SOURCE_COMMIT` in the container); `container_argv`
(`q4_box_session.sh:62-67`) does not pass `Q4_SOURCE_COMMIT`. MEASURED with that layout simulated: with the file next
to the repo and an empty HOME, `source_commit()` returned the git HEAD (on the box, the synthetic `git init` commit from
`ops:123`, or empty if git is absent), not the file. Smallest fix: also read `Q4.parents[2]/"SOURCE_COMMIT"` (the repo
root) or pass `-e Q4_SOURCE_COMMIT="$(cat "$REPO/SOURCE_COMMIT" 2>/dev/null)"` into the ladder container. Owners
`q4driver` + coordinator.

**HIGH N4 — the video OOM retry never fires in production, and the failure is mislabelled.** `q4_video.py:90-96` prints
`NO VIDEO: RTX OOM signature in the log; …` and returns 4; `q4_box_session.sh:220-229` ignores the rc and greps the
container log for `OUT_OF_DEVICE_MEMORY|vkAllocateMemory`, which only ever appears inside `video/<name>/run.log`, not on
the container stdout. MEASURED with a docker shim that prints exactly the real message and exits 4: no
`video_K0_single.log`, and the session logged "NOT AVAILABLE … not retrying". The test
`test_video_retries_only_on_an_oom_signature` passes only because its shim writes the raw token. Smallest fix: capture
the step's rc (`q4_video.py` uses 4 = OOM, 5 = no capture support) and retry on 4, or read
`video/<name>/video_summary.json.failure_kind`. Owner `q4driver`.

**HIGH N5 — the ops helper can raise the track cap again on a second box.** `ops/q4_ops.sh:41-47` sets
`HYPERSTACK_TOTAL_SPEND = current spend + this session's 2.7` (and hours + 2.5), and `hyperstack_lib.sh:197-199`
checks only `used <= TOTAL`, never `used + new_hours <= TOTAL`. After the first Q4 box (~2.45 h, ~$2.66) a second
`create` therefore authorises another 2.5 h/2.7 USD instead of refusing at the plan's 6.9 h/7.5 USD track cap; the
ledger would reach ~9.2 h / ~$10.0. The plan says "Do not create a second box without checking the cap." Smallest fix:
set `HYPERSTACK_TOTAL_*` once to the plan's absolute 6.9 h/7.5 USD and make `hs_guard_create` check
`used + hours <= TOTAL_HOURS` and `used_usd + price*hours <= TOTAL_SPEND`. Owner coordinator (and the lib).

## MEDIUM (open)

* **N6 — two GPU gates per variant.** `run_variant:524` gates, then the first launch's `_gated_runner` gates again
  (`:437`); MEASURED: 2 calls for one variant. The fake test `gate_dies_after_first` (`fail_after=2`) encodes the
  duplicate, so removing the outer check requires adjusting that test. No Kit launch, but each gate is `nvidia-smi` +
  a fresh `torch` import (INFERRED 5-15 s each) → ~3-10 min over ~20 variants. Fix: drop the outer check (the hook is
  the one that matters), or memoise for a few seconds. Owner `q4driver`.
* **N7 — q4_run exit code 2 (BAD SPEC) is treated like a legitimate NOT RUN.** MEASURED: `q4_run.py` exits 2 and writes
  a not_run readback for a bad hold (`q4_run.py:85-87`, `:161-169`); `run_variant:562-575` has no rc-2 branch, so a
  driver-built malformed spec in a mid-rung variant is NOT RUN and the ladder continues, spending gates/launches on the
  rest of that rung. Fix: stop with "driver bug: malformed spec" on rc 2. Owner `q4driver`.
* **N8 — the `report.json` attempts seam is unused.** `q4_run`/`q4_rigid` now write `attempts_requested`/`attempts_done`
  (`q4_rigid.py:708`, `:740`, `q4_run.py:428`), but the driver only counts trace groups (`:583`). A crash inside an
  attempt that already wrote rows yields `attempts_done < attempts` while `trials == attempts`; the partial trial can
  then be scored (and, if the abort came after the top rows, tagged HELD). The pick report carries no such fields (only
  `progress.attempts`). Fix: read the report and require all requested attempts done, or require the last trial to have
  both close and lift rows. Owner `q4driver` (+ `q4ctrl` for the pick field).
* **N9 — ACCEPTANCE_PASS/FAIL does not say whether the run was complete.** `write_acceptance` (`:928-940`) writes
  `passed/held/trials/spec/source_commit` with no reason. MEASURED on `short_accept`: `ACCEPTANCE_FAIL` says
  `held: 6, trials: 9` and no indication that the run was NOT RUN/short or that the gate needs 10. Fix: add
  `complete`, `trials_expected`, `reason` (and the dropped rigid-only keys, N23). Owner `q4driver`.
* **N10 — `--scenario-file` does not reach the fake runner subprocess.** `load_scenarios` (`:1098-1106`) merges only in
  the driver process; `runner_cmd` (`:449-451`) passes `--scenario` alone. MEASURED: a custom G1+G3 scenario ran as the
  default (all variants 24 mm) in fake mode. Any future scenario added via the file is silently vacuous. Fix: pass the
  file to `q4_fake_run.py` and load it there. Owner `q4driver`.
* **N11 — the provider kill timer fires ~3 min before the driver's cap.** `ops/q4_ops.sh:81` asks for
  `round(min(2.5, 2.7/1.086559)-0.03, 2) = 2.45 h`, while the driver budgets 2.5 h and `can_start` will start an
  ACCEPT10 with 0.2 h left (e.g. a resume at 2.3 h); the box can be killed 0.15 h into it. The systemd poweroff at
  cap+10 min (`:111-113`) is later and never the binding stop. Fix: align the provider hours with 2.5 h, or let the
  driver's cap be 2.45 h, and say in the handoff which timer actually stops the box. Owner coordinator.
* **N12 — `ops down` returns 0 even when the delete failed.** `ops/q4_ops.sh:136-139` runs `hyperstack_down.sh` then a
  status pipeline; with `set -uo pipefail` (no `-e`) the branch's status is the last pipeline, so a kill.sh exit 4/5 is
  swallowed. The provider kill timer is the backstop, but the operator sees a successful `down` on an undeleted box, and
  the doc's "verify the VM list is empty" is not implemented (it prints `head -6`). Fix: `|| exit $?` on down.sh and
  fail if the VM list is non-empty. Owner coordinator.
* **N13 — ops `provision` can proceed without a provisioned box or the image.** `ops/q4_ops.sh:100-107`: a third
  rc=42 (`reboot requested`) exits the loop and execution continues to `docker pull` without verifying the box; the SSH
  wait loop also gives up silently. `docker pull` is started with `nohup … &` (`:108`) and `launch` does not wait for
  it, so `step_gate`'s `docker run` can race the pull. Fix: verify after the loop (python/docker present), and wait for
  the pull (or check `docker image inspect`) before declaring the box ready. Owner coordinator.
* **N14 — the rung-3 "which limit binds" evidence is still missing.** `at_limit` (`:198`) is the finger-joint limit;
  nothing records the counter/reach limit that makes the -0.019 offset unreachable. The commanded/achieved delta is a
  partial answer. Fix: have `q4_run` report the applied `pick_center_dz` and any clamp, and surface it in the trial row.
  Owners `q4ctrl`/`q4driver`.

## LOW (open)

* N15 `run_variant:545` reason reads "timed out (rc 124) after 124"; `launches.json.success` is true for a timed-out
  run (q3_launch's artefact-based success) while the summary says NOT RUN — harmless but confusing.
* N16 `--from-rung 4` without `--resume` still runs the K1 default rather than a committed config.
* N17 On `--resume` with an explicit epoch, `state.update(loaded)` (`:287`) overwrites the state's `session_start` with
  the saved one while the budget uses the explicit one; a later resume without the flag reverts to the old epoch.
* N18 A second `ops launch` after a completed ladder resumes (stopped) and then re-runs the video step; no
  "already finished" guard.
* N19 `status/driver.md` and `BOX_HANDOFF_Q4.md:74` still say `q4_run.py` has no capture keys and rc 5; capture was
  implemented in `a6521ec` and the seam now matches. Update the status/handoff (and the shell's NOT AVAILABLE text).
* N20 `ops down` does not turn off the sleep inhibitor; `ops ship` does not clear a stale `~/cerberus-q4`, so removed
  files can survive a re-ship.
* N21 `ops create` takes the *last* ledger create row for the fixed name (`:83-94`); if a re-create fails, it can write
  an old create timestamp and return success (the epoch is then conservative, not dangerous).
* N22 `ops precheck` prints the caps but does not price the flavor; a price above the lib's $1.20 cap only surfaces at
  `create`, after the budget row is written.
* N23 When G8/G8_min is adopted, the ramp is dropped with a `DROPPED_RIGID_ONLY` decision, but
  `committed_config.json`/`ACCEPTANCE_*` do not record which keys were dropped; the acceptance config differs from the
  rung-1 winner. Add the dropped list to the acceptance document.

## Answers to the specific regression questions

* **Per-variant timeouts / rc 124.** A timed-out ACCEPT10 is never a PASS (`rung4_decision` gets 0 trials → ACCEPT_FAIL),
  and a timed-out variant does upload what it has (MEASURED: partial trace/report/stills on the fake bucket). But the
  rule over-rejects a *complete* run (N1) and the FAIL artefact omits the reason (N9).
* **`trials == attempts` guard.** It does not block the legitimate NOT RUN paths (readback, timeout, crash, refusal all
  return earlier) and it does not break LOO/extras: a short LOO/G8_min variant is simply unavailable, so the rules take
  their conservative branch. A refused rigid attempt writes no trace rows (`q4_rigid.py:531-551`, `:569-591`), so a
  mixed 2-done/1-refused run is NOT RUN — conservative and plan-consistent (3 trials each), but stricter than before.
  The residual risk is the unused `attempts_done` seam (N8).
* **Rung-1 key stripping / G1-alone stop.** The stripping is correct and tested. The stop is too eager when another
  expressible single also holds (N2), and a G8 that included the ramp is adopted without it, with the drop recorded only
  in the decision log (N23).
* **Per-launch GPU gate.** The commands are right by inspection: inside the container it runs `nvidia-smi -L` and
  `/isaac-sim/python.sh -c "import torch;…"` directly; from the host it uses `docker run --rm --gpus all …`. It is not a
  Kit launch, but it runs twice per variant (N6), each a fresh `nvidia-smi` + torch import (INFERRED 5-15 s).
* **`Budget.can_start` vs the 80 % jump.** No early stop under the plan's caps. At 79 % (1.975 h) the run MEASURED
  `JUMP_RUNG4 → ACCEPT_FAIL`; arithmetic: just under 80 % there are 0.5 h left and the largest estimate is 0.2 h, so
  `can_start` cannot preempt the jump. Only artificial caps below ~0.2 h per session could invert the order (or a
  resume already past 95 %).
* **`--resume` from the box script.** `q4_box_session.sh:184-190` adds `--resume` when `ladder_state.json` exists; the
  dry run prints it; `load_state` keeps the saved create epoch when no epoch is passed. Resuming on a new box uses the
  new create epoch (the internal 2.7 USD cap restarts; only the ops-level track cap is cumulative — see N5/N11).
* **Video OOM-only retry.** The intent is right; the detection is dead in production (N4).
* **Seam with `q4ctrl`.** Capture keys match (`capture_dir/width/height/single` passed; `capture_every`/`capture_fps`
  default in `q4_run`); `report.json`'s `attempts_requested/attempts_done` exist for `rung1_rigid` but not the pick path
  and are not consumed (N8); exit 2 for a malformed spec is not distinguished from NOT RUN (N7).

## Coordinator's `ops/q4_ops.sh` (read-only review)

* Secrets: no command prints a value. `hs_need_key` greps for the name only; `hs_api` sources `.env` in a subshell;
  `hyperstack_api.py` masks error bodies and JSON (`redact.py`); `provision` pipes the scoped config to the box with
  `cat | ssh`, never to the console; `precheck` prints the bucket name (non-secret by the plan). `ops sh <cmd…>` is an
  unrestricted operator escape hatch by design — it could print the box env, but the box holds only the config path.
* Box left running: the provider kill timer is armed before the POST and re-armed on the real id
  (`hyperstack_up.sh:87-101`), and `up.sh` kills the VM if `wait-vm` fails; `kill.sh` verifies deletion and cancels
  timers. The `down` exit-code swallow (N12) is the one place the operator can believe a box is gone when it is not;
  the provider timer is the backstop. `inhibit off` is not part of `down` (N20).
* Create/down logic vs `hyperstack_up.sh`/`hyperstack_down.sh`: ownership checks, name prefix, live count, ledger
  accounting and the name-timer-before-POST pattern are sound. The gaps are the prospective total check (N5), the
  provider hours vs the driver cap (N11), and the stale-timestamp edge on a failed re-create (N21).
* Cap arithmetic: `caps_env` adds a full 2.5 h/2.7 USD *per create* and the lib compares only spend-so-far, so the
  track cap is not cumulative (N5). With one box the numbers are right: 6.78 h/7.35 USD against the plan's 6.9/7.5.
* Resume/launch flow: the session resumes by itself; `launch` does not wait for the docker pull (N13) and does not
  refuse a launch with very little cap left (the driver stops/jumps, but the container start and gate are still spent).

## What I could not check (second pass)

* The real Kit launch, capture/MP4 frames and RTX OOM on a GPU; the in-container `nvidia-smi`/`torch` gate timing.
* The box's HOME/container layout was simulated, not run (N3 is MEASURED on the laptop semantics, INFERRED for the
  image's bash profile).
* rclone over the network; `ops/q4_ops.sh` against a real Hyperstack account (no box, no cloud).
* The pick recorder's report fields for `attempts_done` (the code has none; N8).
