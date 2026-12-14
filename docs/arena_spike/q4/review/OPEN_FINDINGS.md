# Open review findings — Q4

Compiled 2026-12-14 from the four review reports in this directory, against `main` at `4b6a81b`
(the `s17-triage` worktree). Every row below was re-checked against `docs/arena_spike/q4/status/*.md`
and, where the status was ambiguous, against the current code. Fixed findings are omitted; this is a
work list, not a changelog.

Owners are quoted from the review/status text when it names one; otherwise "Kevin/unassigned".

| ID | Severity | Source | One-line description | Owner | Suggested fix |
|---|---|---|---|---|---|
| M3 | MEDIUM | `integration_review.md` | The GPU-gate retry is unbounded in wall time, budget-blind, and has no fake scenario that exercises the retry-then-fail path. | Kevin/unassigned | Cap the retry loop by wall clock (e.g. 90 s) and/or consult `self.budget`; add a fake `{"@gate": {"nvidia_smi_ok": false}}` scenario with `time.sleep` monkeypatched. |
| M4 | MEDIUM | `integration_review.md` | `REPORT.md` §7 is not an accurate changelog of the shared-code delta: no `SHARED_CHANGES.md` line for `q3_contacts.py`, `env_cfg.py` omitted, and the "tested" claim is broader than the evidence. | Kevin/unassigned | Add one `SHARED_CHANGES.md` line per changed shared file, add `env_cfg.py`, and name the byte-identity test instead of claiming "tested" generally. |
| M5 | MEDIUM | `integration_review.md` | The float32 read-back tolerance is applied only to `contact_offset`/`rest_offset`; `pad_friction`, `cube_friction` and gripper `drive_*` still compare exactly. | Kevin/unassigned | Use `q3_readback._close` for every requested float that round-trips through USD; keep exact comparison for booleans/enums. |
| L2 | LOW | `integration_review.md` | `assert_physx` now has stub tests (added in `b2d0ad3`), but `resolve=False` on an unresolved preset container still reports the container class as a bad backend instead of "container, unresolved". | Kevin/unassigned | Detect the container case and say so in the error text; keep the new tests. |
| L3 | LOW | `integration_review.md` | `pin_physx`'s `lab3` flag is a heuristic: any cfg exposing `physics.physx` is labelled Lab 3 and gets `physics.default` written. | Kevin/unassigned | Rename the key to `preset_found`, or key the branch off `use_newton_actuators`. |
| L4 | LOW | `integration_review.md` | `TCP_TO_PAD_MID_OFFSET_XYZ_M` is threaded through IK and the ee frame but is still `(0, 0, 0)`, while comments read as if the 6.36 cm pad-mid offset is applied. | Kevin/unassigned | Make the comment say "wire-up only, applied as zero"; when enabling the measured offset, move the observed ee frame with it and state that the observation frame changed. |
| L5 | LOW | `integration_review.md` | `q4_box_session.sh` hardcodes `--no-stills`, so the driver's no-stills retry is dead code and every session loses stills. | Kevin/unassigned | Replace the literal with a `Q4_STILLS=1` pass-through (default off if that is the box policy). |
| L6 | LOW | `integration_review.md` | A skipped video step sets `video_rc=0`, so the log reads like a successful video. | Kevin/unassigned | Use a distinct skipped code (e.g. 200) and reserve 0 for "video produced". |
| L7 | LOW | `integration_review.md` | `--cube_z_override` writes `[x, y, z, 1, 0, 0, 0]`; under the repo's xyzw convention that is a 180° x rotation, not identity. | Kevin/unassigned | Write `(0, 0, 0, 1)` for xyzw, or comment the literal as deliberately wxyz if that was the intent. |
| L8 | LOW | `integration_review.md` | `_AttemptVideo` catches `BaseException` (including Ctrl-C) and the exceptional path can leave the MP4 writer unclosed. | Kevin/unassigned | Catch `Exception` on the "evidence must not fail a trial" paths and close the writer in a `finally`. |
| L9 | LOW | `integration_review.md` | The trace-row test injects a ready-made `extra={"pad_cube_geometry": ...}`, so it cannot catch the H1-style bug in the real per-step assembly. | Kevin/unassigned | Extract the real per-step `extra` builder into a small function and test that function. |
| L10 | LOW | `integration_review.md` | `Q4_DRIVER_EXTRA` and `Q4_SKIP_VIDEO` are undocumented in the handoff/script header, and `Q4_DRIVER_EXTRA` is expanded unquoted. | Kevin/unassigned | Document both with example values and quote `"${Q4_DRIVER_EXTRA:-}"` when composing the command. |
| L11 | LOW | `integration_review.md` | `pick_kind=arena` accepts any non-empty `pick_object` name, so a typo only fails after the scene starts building. | Kevin/unassigned | Warn that the name is unverified, or resolve it through `asset_registry` during `validate_options` when a registry is available. |
| L6 (pass 1) | LOW | `review_ctrlphys.md` | The fake rung-1 env models pad separation as `±(0.0249 + finger)`, not the measured `finger7 + finger8` convention, so it can never show "close stopped on the cube". | Kevin/unassigned | Align the fake pad geometry when adding contact assertions; no fix needed for the current box. |
| L7 (pass 1) | LOW | `review_ctrlphys.md` | Float accumulation at the HELD threshold is exactly `1.0` (`0.05` summed 20 times → `1.0000000000000002`), one rounding change from failing. | Kevin/unassigned | Keep the 20-row top phase (do not shorten it), or compare with an epsilon / summed `dt`. |
| N8 | LOW | `review_ctrlphys.md` (second pass) | The offsets-scope detector is equality-based; a non-finger collider authoring `restOffset = 0.0` would be indistinguishable from the whole-robot fallback. Benign on the current asset (all 30 non-finger offsets are `None`). | q4phys | Prefer an explicit runner `collision_offsets_scope` key; revisit only if an asset starts authoring `restOffset`. |
| M7 | MEDIUM | `review_driver.md` | The budget compares `time.time()` with the create epoch and has no clock-skew guard; a slow box clock understates spend against a hard cap. | q4driver / coordinator | Add one `date -u +%s` comparison against an independent clock, or reject a skew above a threshold. |
| N11 | MEDIUM | `review_driver.md` (second pass) | The provider kill timer is set to ~2.45 h while the driver budgets 2.5 h, so an ACCEPT10 started near the cap can be killed ~3 min before the driver expects. | coordinator | Align provider hours and driver cap (both 2.45 h or both 2.5 h), and state in the handoff which timer actually stops the box. |
| N12 | MEDIUM | `review_driver.md` (second pass) | `ops down` returns 0 even when the delete failed, because the last pipeline's status is used with `set -uo pipefail` (no `-e`). | coordinator | `|| exit $?` on `hyperstack_down.sh`, and fail if the VM list is still non-empty. |
| N13 | MEDIUM | `review_driver.md` (second pass) | `ops provision` can proceed after rc 42 without verifying the box, and `launch` races the backgrounded `docker pull`. | coordinator | Verify python/docker after the loop, wait for the pull (or check `docker image inspect`) before declaring ready. |
| N18 | LOW | `review_driver.md` (second pass) | A second `ops launch` after a completed ladder resumes (stopped) and then re-runs the video step; there is no already-finished guard. | coordinator | Detect a completed `ladder_state.json`/verdict and skip or require an explicit `--force`. |
| N20 | LOW | `review_driver.md` (second pass) | `ops down` does not turn off the sleep inhibitor; `ops ship` does not clear a stale `~/cerberus-q4`, so removed files can survive a re-ship. | coordinator | Call `inhibit off` from `down`; remove or version the remote tree before `ship`. |
| N21 | LOW | `review_driver.md` (second pass) | `ops create` takes the last ledger create row for the fixed name, so a failed re-create can return success with an old timestamp. | coordinator | Select the newest row only after a successful create, or key the ledger by a request id. |
| N22 | LOW | `review_driver.md` (second pass) | `ops precheck` prints the caps but does not price the flavor; a price above the library's $1.20 cap only surfaces at `create`, after the budget row is written. | coordinator | Price the flavor in `precheck` and refuse there when it exceeds the cap. |

## Also open, outside the medium/low scope

- **N5 (HIGH, `review_driver.md` second pass)** — the ops helper sets `HYPERSTACK_TOTAL_SPEND` to
  "current spend + this session's 2.7", and the library checks only `used <= TOTAL`, so a second box can
  authorise another 2.5 h/2.7 USD instead of refusing at the 6.9 h/7.5 USD track cap. Owner: coordinator
  (with the library). Fix: set the absolute track cap once and make `hs_guard_create` check
  `used + hours <= TOTAL_HOURS` and `used_usd + price*hours <= TOTAL_SPEND`.
- `camera_and_place_read.md` contains no severity-tagged finding IDs. Its open design recommendations
  (store camera observations in HDF5, the `descend_place` cause ranking, and the "smallest tests" list)
  are tracked as work items in that report rather than duplicated here.
