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
