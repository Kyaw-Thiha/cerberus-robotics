# q4watch — live ladder monitor (box 1204613)

Budget basis: session start epoch 1796695646 (CREATE 02:07:26Z), caps 2.5 h / 2.70 USD, price 1.086559 USD/h.
Elapsed and USD below are computed from that epoch at each check. Never created, stopped, rebooted or deleted
anything; intervened zero times so far.

## Acceptance run (03:39-03:48Z): ACCEPTANCE_PASS 10/10, but no demo can be recorded

Launched 03:39:12Z as `--accept-config default` (G2 pad-box physics + `pick_pipeline` + `hold=as_run`, 10
attempts, corrected PLAN HELD from `q4_verdicts.held_metrics`). Verdict 03:48:02Z:
`stopped=true, reason="acceptance: HELD 10/10 >= 5: acceptance passed"`. Budget at the verdict
**1.6763 h / $1.8214** of 2.5 h / $2.70 (67.5 % of the tighter cap, 80 % line not reached). Video skipped
(`Q4_SKIP_VIDEO=1`). I touched nothing on the box during this run.

| attempt | rise mm | cube rise cm | mid dist mm | window max mm | HELD | tags | attempt | drop in descend |
|---|---|---|---|---|---|---|---|---|
| 0 | 1.3 | 9.69 | 2.28 | 2.33 | yes | HELD | script_failed | 8.3 cm |
| 1 | 1.2 | 9.69 | 1.85 | 1.91 | yes | HELD | script_failed | 8.4 cm |
| 2 | 0.8 | 9.77 | 1.89 | 2.00 | yes | HELD | script_failed | 8.4 cm |
| 3 | 0.7 | 9.62 | 2.01 | 2.07 | yes | HELD | script_failed | 8.3 cm |
| 4 | 1.1 | 9.59 | 2.16 | 2.20 | yes | HELD | script_failed | 8.3 cm |
| 5 | 1.2 | 9.80 | 2.27 | 2.30 | yes | HELD | script_failed | 8.4 cm |
| 6 | 1.2 | 9.76 | 2.40 | 2.42 | yes | HELD | script_failed | 8.4 cm |
| 7 | 1.2 | 9.69 | 1.92 | 1.92 | yes | HELD | script_failed | 8.4 cm |
| 8 | 0.9 | 9.61 | 1.93 | 1.99 | yes | HELD | script_failed | 8.3 cm |
| 9 | 0.9 | 9.71 | 2.10 | 2.20 | yes | HELD | script_failed | 8.3 cm |

`held_q3_trials: 0` — the old Q3 tag still denies all ten (D6); the corrected PLAN HELD awards 10/10.
`contact_states: [NOT MEASURED]` — contact_logging is still absent (D1), so the "pinch" is inferred from
kinematics only. `attempt_status_counts: {"script_failed": 10}` and `hdf5: null`: every attempt fails in
`descend_place` after 300 steps (pos_err 1.75-2.07 cm), the cube is dropped **8.3-8.4 cm back to the table**
(final cube z 0.335-0.336 m) in every attempt, and `demos.hdf5` (6,176 B) contains no episodes. MEASURED.
`committed_config.json` was written with `selected_by: "--accept-config default"`, spec
`{drive_stiffness 1000, drive_damping 100, drive_effort 50, asset padboxes, pad_box_thickness_mm 5.0,
procedure pick_pipeline, hold as_run, trials 10}`, `source_commit d8d168a`.

So: the pick half of DONE now passes 10/10 through the real pipeline; the remaining blocker to demos is the
place descent (D7), and the remaining evidence gap is pad-cube contact (D1). `ladder_verdict.json` has no
`acceptance` key (the pass is in `committed` and `committed_config.json`) — a reporting nit, not a failure.

## Final state (03:21Z): ladder stopped on the K0 rule; no rung 3, no rung 4

`ladder_verdict.json` 03:17:54Z: `phase=stopped, stopped=true`,
`reason="K0 mean rise 1.1 mm < 10 mm: the 21-26 mm rise does not reproduce, so the failure is not stable;
spread 0.8-1.3 mm"`. Budget at the verdict: 1.1739 h / $1.2755 of 2.5 h / 2.70 (47 % of the tighter cap).
The session then launched `video_K0` and `video_K2` (1 attempt each, after the uploads); both finished rc=0 at 03:26:35 and 03:35:26.
Acceptance (Rung 4, 10 attempts) never ran.

Why that stop reason is a misattribution (MEASURED): the driver adopted G2's pad-box asset into rung 2 at
03:01:10, so K0's "rise" is not the E4 wedge rise. The pad boxes remove the wedge ride-up by construction
(G2 close rise 0.0 mm, K0 1.1 mm); the 21-26 mm rise belonged to the wedge hulls (G0 0.9, G1 1.0, G7 1.9 mm
close rise in this run). The K0 rule exists to check that the *same* setup reproduces the failure; here the
setup was deliberately changed, so "the failure is not stable" is not what the numbers show.

What the numbers actually show (all MEASURED from `summary.json`/`trace.jsonl`):

| variant | cube rise (cm) per trial | dist to pad midpoint (mm) | stable_s (height window) | tag |
|---|---|---|---|---|
| K0 as_run | 9.69 / 9.69 / 9.77 | 2.3 / 1.9 / 1.9 | 0.15 / 0.20 / 0.20 | none |
| K1 closed_loop | 9.78 / 9.75 / 9.83 | 2.06 / 1.66 / 1.74 | 0.20 / 0.20 / 0.20 | none |
| K2 closed_loop + gains x3 | 10.62 / 10.56 / 10.58 | 2.25 / 1.83 / 2.15 | 0.30 / 0.30 / 0.35 | none |
| K3 as_run + gains x3 | 10.59 / 10.54 / 10.57 | 2.69 / 2.29 / 2.68 | 0.35 / 0.35 / 0.40 | none |
| K0z / K3z zero_delta | 0.0 / 0.0 | 2.1-2.6 | 15 s | none (arm frozen, never lifts) |

So every non-frozen K variant carries the cube ~10 cm and keeps it 1.7-2.7 mm from the pad midpoint; the tag
is denied only by D6 (the height-based 1 s window). Whether this is pad contact is unproven because no
pad-cube contact row exists for any variant (D1, INFERRED); the kinematics are consistent with a pad-box pinch.

## Log

| UTC | variant | state | elapsed h | USD | note |
|---|---|---|---|---|---|
| 03:00 | G6/G7 | G6 NOT RUN (read-back), G7 ran 0/3 | 0.880 | 0.956 | two session restarts and a duplicate video launch seen (see Incidents) |
| 03:01 | G8 | on | 0.895 | 0.973 | G0 0/3, G1 0/3, G2 3/3 "HELD", G3 3/3 "HELD", G4 0/3, G5 0/3, G6 NOT RUN, G7 0/3 |
| 03:17 | K3z | ladder STOP | 1.237 | 1.344 | stop rule on K0's 1.1 mm rise (misattribution, above); K0z/K3z frozen at 0.0 cm; video_K0 launched |
| 03:07 | K0z | done | 1.010 | 1.098 | K0z 0/3, mean rise 1.0 mm, tags {}; cube_rise 0.0 in all 3 (arm frozen by the zero-delta command), dist 2.1-2.6 mm; K1 launched |
| 03:04 | K0 | done | 0.947 | 1.029 | G8 NOT RUN (same offset read-back, D3) -> driver adopted G2 -> rung 2; K0 0/3, mean rise 1.1 mm, tags {}; K0z launched |

## Per-variant observations so far (from box `~/cerberus-data/s17/q4/<V>/summary.json`, `report.json`, `trace.jsonl`)

- G0 (rigid, wedge hulls, drive 1e3): 0/3 HELD; rise 0.5/1.1/1.1 mm; `ONE_FINGER` x3. Close: finger travel
  joint7 0.0, joint8 1.6 mm; sep 87.3 -> 85.6 mm; cube moved 0.1 mm; at_limit true (joint7 pinned at the open
  value 0.044). Lift: cube_z_rise 4.2 mm, cube left ~40 mm below the pad midpoint. **MEASURED.**
- G1 (G0 + 2 s close ramp): 0/3, rise ~1.0 mm, `ONE_FINGER` x3. Ramp does not change the outcome. **MEASURED.**
- G2 (pad boxes 5 mm): 3/3 `HELD`, close rise 0.0 mm, cube_z_rise 99.6 mm, cube within 0.4 mm of the pad
  midpoint at the top; fingers closed 57.5 -> 53.2 mm (joint travel 2.5/1.9 mm). **MEASURED.** This is the only
  result consistent with a real flat-pad pinch, but see the contact-evidence gap below.
- G3 (wedge hulls + pad/cube friction 2.0, combine max): 3/3 `HELD`, cube_z_rise 97.3 mm, cube within 2.8 mm of
  the pad midpoint. But the close did **nothing**: `finger_target_m` [0,0] vs `finger_m` [0.04402,0.04410], finger
  travel 0.0, sep unchanged 88.12 mm, at_limit true. **MEASURED.** INFERRED: with the jaws stuck at the open
  position the cube cannot be pinched; the cube is being dragged by friction on the wedge tips (or by another
  robot collider). Treat G3's HELD as unproven.
- G4 (gripper stiffness/effort x3): 0/3, rise 0.5 mm, `ONE_FINGER` x2. **MEASURED.**
- G5 (solver 64/16): 0/3, rise 1.0 mm, `ONE_FINGER` x3. **MEASURED.**
- G6 (contact offset 0.01, rest 0): NOT RUN. The runner applied it; the gate rejected it on float equality
  (see Defect D3). **MEASURED** (ladder.log 02:59:05).
- G7 (physics dt half; CCD refused by Lab 3.0): 0/3, rise 1.9 mm, `ONE_FINGER` x1 (2 trials untagged).
  **MEASURED.**

## Rung 2 (pick pipeline on the G2 pad-box physics)

- K1 (`closed_loop`, pad boxes): 0/3, close rise 1.0 mm, no tags, but `cube_z_rise_m` 0.0975-0.0983 and
  `pad_mid_dist_top_m` 1.7-2.1 mm with `pad_mid_dist_window_max_m` 1.7-2.1 mm. **It holds the cube; only
  `stable_s` 0.2 s denies the tag.** MEASURED.
- K2 (`closed_loop` + arm gains x3, pad boxes): 0/3, close rise -0.3 mm, no tags, `cube_z_rise_m`
  0.1056-0.1062, `pad_mid_dist_top_m` 1.8-2.3 mm, window max 1.9-2.3 mm, `stable_s` 0.3-0.35 s. **Best hold
  measured so far; tag denied by the same window.** MEASURED.
- K2 attempt 0 in `descend_place`: the cube is at 0.4236 m entering the descent, falls to 0.3354 m (the table)
  by step 344 and the arm sits at 0.3353 for the remaining 150 steps. The drop happens *during the place
  descent*, not during the lift. MEASURED.
- K0z (`zero_delta` hold, pad boxes): 0/3, close rise 1.0 mm, no tags; `cube_z_rise_m` 0.0 in all three
  trials with `stable_s` 15 s and the cube 2.1-2.6 mm from the pad midpoint. MEASURED, and consistent with the
  C1 audit: a zero-delta command re-anchors on the current pose, so the arm never moves up and the cube is
  never lifted. K0z is a frozen-arm control, not a pick. **MEASURED.**
- K0 (`as_run` hold, pad boxes): 0/3 HELD, close rise 1.1 mm, **no tags at all**. Per attempt the pick
  script itself fails: `status: script_failed`, `failure_reason: "timeout in descend_place after 300 steps:
  pos_err=0.0207 m, rot_err=0.0679 rad"` (K0/report.json progress.attempts). **MEASURED.**
- K0 attempt 0 trace (1472 rows): close 0.0 mm cube rise (the wedge lift is gone with the boxes); lift moves the
  cube 0.3261 -> 0.4114 m (**+8.5 cm**) then `above_place` 0.4135 -> 0.4210; in `descend_place` the cube is back
  at 0.335 m (it was dropped) and the arm sits 2 cm short of its target for 300 steps. **MEASURED.**
- Consequence: with G2's physics adopted, **K0 can no longer be the E4 control** the plan requires ("K0 must
  reproduce the 21 to 26 mm rise"); measured close rise is 1.1 mm, so the plan's "K0 does not reproduce the rise
  -> stop" branch is not what the driver is doing (it launched K0z). The pad-box physics removed the close-phase
  rise but it also made the recorded attempt end in a place-phase timeout, so the HELD tag has no valid attempt
  to ride on (0/3, no tags).
- **K0 is actually a hold, mis-tagged.** Its summary says `cube_z_rise_m` 0.0969/0.0969/0.0977 (9.7 cm) and
  `pad_mid_dist_top_m` 2.3/1.9/1.9 mm, but `stable_s` is only 0.15/0.20/0.20 s, so HELD is denied. The raw
  attempt-0 rows show why: lift rows 155-169 climb 0.3261 -> 0.4114 m, then `above_place` moves the cube
  0.4135 -> 0.394 (the arm translates, the cube rides with it, still 2.3 mm from the pad midpoint) -> 0.421,
  and `stable_s` walks back from the top and stops at the first row more than 1 cm below the top (3 rows). The
  code at `docs/arena_spike/q3/q3_arena_driver.py:196-201` measures **height** stability against the best row,
  while PLAN section 0 defines HELD as "within 1 cm of the PAD MIDPOINT for 1 s"; that distance is computed and
  logged as `pad_mid_dist_window_max_m` = 2.3 mm, but it is not what gates the tag. **MEASURED (code + trace).**
  This is a false negative that will hide a working pick for every K variant with a non-flat above_place path.
- INFERRED from the trace: the pad boxes grip well enough to lift the cube 8.5 cm but not well enough to keep it
  through the 12 cm place descent, and the 2 cm place error means the placement target itself is not reached.

## Defects found (box tree = repo HEAD 7e5e23e + two local edits, `git diff` on the box)

D1. **Contact instrumentation is not working** — PLAN section 4 requires raw pad-to-cube PhysX normals per
   trial, and it is the evidence that decides whether G2/G3 are grasps or friction drags.
   - G0/G1/G4/G5/G7 trace rows: `pad_cube_contacts = {"available": false, "error": "RuntimeError: Item
     indexing is not supported on wp.array objects"}`, `cube_net_force_w = {"available": false, "error": "no
     net-force field on RigidObjectData"}` on **every** row; `contact_normals.jsonl` is 0 bytes.
   - G2 `contact_normals.jsonl` has 20 rows (steps 1-20, the settle phase) and nothing after; G3 has 0 rows.
     `physics_dump.json` says `contact_sensor: "absent"`.
   - INFERRED: the sampler indexes a warp array with `[i]` (unsupported) and/or only runs in the settle phase;
     the per-trial contact evidence the plan asks for does not exist for any variant.
D2. **HELD has no contact precondition** — `docs/arena_spike/q3/verdicts.py:95-105` tags HELD from
   `lift.cube_z_rise_m`, `pad_mid_dist_top_m` and `stable_s` only. The enrichment also reports
   `top_rows: 0` for G2/G3 because `q4_ladder_driver.py:126` counts `phase == "top"` while the runner writes
   `phase="lift", subphase="top"` (TRACE_SCHEMA section D), so the "top of lift" row count is always 0. A cube
   carried by any robot collider (plate, wrist, open wedge tips) satisfies the tag. G2/G3 must not be adopted as
   a "physics fix" until pad-cube contact is recorded.
D3. **G6 wrongly NOT RUN** — `docs/arena_spike/q3/q3_readback.py:104-107` compares offsets with exact `==`
   (`v == want`), while the built env reports float32 0.009999999776482582 for 0.01. q4 already defines
   `TOL_OFFSET_M = 1e-6` in `q4_readback.py:49` but only for the scoping census, not for this check.
D6. **HELD's 1 s window is height-based, not pad-midpoint-based** — see the K0 bullet above;
   `q3_arena_driver.py:196-201` uses `pick_z >= best_z - 0.01` instead of the pad-midpoint distance PLAN
   section 0 specifies (and which the same function already computes as `pad_mid_dist_window_max_m`). Any
   correct hold whose above_place path dips >1 cm is tagged not-HELD.
D7. **The cube is dropped during `descend_place`** — in K0 attempt 0 the cube falls 0.4187 -> 0.3367 m (back to
   table height) while the arm descends, and the arm then sits 2 cm short of its place target for 300 steps
   (`descend_place` rows 195-204, `report.json` failure_reason). MEASURED. Even a correct pick cannot be
   recorded as a demo until the place phase is fixed (the pick script only exports SUCCEEDED episodes).
D5. **The pick pipeline fails in `descend_place` on every K0 attempt** (`K0/report.json`): 300 steps at a 2 cm
   position error, then `script_failed`, so no K attempt can be scored `done`. This is in the shared pick script
   (`scripts/arena_mimic_go2_arx5.py`, the `machine.failed` path at :1273-1276) and needs a place-phase fix
   before rung 2's results mean anything; a place timeout is not in the plan's rung-2 branches.
D4. **Video launched on a stopped ladder** — `q4_box_session.sh` calls `step_video` unconditionally after
   `step_ladder`; when the ladder had stopped on the gate (02:42), the session launched a G0 recording anyway,
   i.e. not "video last, after the ladder" per PLAN section 7, and G0 is neither K0 nor a best variant
   (`video_plan()` produced `[{name: G0}]` because `best_known()` falls back to the only series present).

## Incidents (not caused by q4watch)

I1. GPU gate transient. At 02:42 the driver's gate saw NVML "Unknown Error" right after the G0 Kit container
   exited, retried 40 s and stopped the ladder (`ladder_verdict.json` 02:50: gate nvidia_smi_ok false,
   phase stopped, `stopped: false`, `reason: null`). The box-tree retry patch is present but 4 x 10 s was not
   enough. The stop is also written inconsistently: phase "stopped" with `stopped: false` and `reason: null`.
I2. Three `q4_box_session.sh` starts on the box: 02:40:30 (ladder 02:40-02:42, then video_G0), 02:50:04
   (resumed "stopped", verdict in 3 s, then a **second** video_G0 while the first was still alive), 02:51:56
   (resumed with `ladder_state.json` reset to phase rung1 / stopped false / reason null, and launched G1).
   I did not start any of them and did not reset the state; the last reset is external. Two concurrent Kit
   video containers existed for ~1.5 min (GPU 0 % after they died); PLAN section 7 forbids overlapping launches.
I3. The 02:50 ladder run exited rc=0 in 3 s after resuming a stopped state; the session then spent ~2 min on a
   video launch. ~0.03 h of the cap was spent on I2/I3 with no ladder progress.

## Proposed patch (NOT applied — code is not mine)

1. **D6 (the one that changes the verdict): recompute `stable_s` from the pad-midpoint distance.** In
   `q4_ladder_driver.build_summary`/`enrich_trials` (which already has the trace rows), after
   `Q3D.parse_trace`, walk the `lift` + `above_place` rows backwards, compute for each
   `d = dist(cube, mid(pad_w) + PAD_FACE_OFFSET_M * approach_axis)` (the same formula already at
   `q3_arena_driver.py:205-217`), and set `trial["lift"]["stable_s_height"] = old value;
   trial["lift"]["stable_s"] = <consecutive rows with d <= V.HELD_RADIUS_M> * dt_control`. Then
   `verdicts.trial_tags` awards HELD for K0/K1/K2, which the raw numbers say is correct. This is a q4-owned
   file, so no SHARED_CHANGES line; do NOT edit q3_arena_driver.py for it.
   Cheapest check: rerun `build_summary` on the existing `K0/`, `K1/`, `K2/` traces on the laptop (no GPU).
2. **D7 (the real remaining failure): the cube is dropped at the start of `descend_place`.** Cheapest test:
   one K2 attempt with the place descent at half speed (`lift_speed_scale` is lift-only today, so this needs a
   place-speed key) or a deeper close (pad-box squeeze). Before that, log the cube-to-pad offset and the finger
   force per step in `descend_place` (the trace already has `pad_w`, `pick_z`, `finger_m`; add the pad-cube
   distance) so the drop is visible in the trace, not just from the final z.
3. `docs/arena_spike/q4/q4_readback.py::verify` should override the offset checks with
   `abs(v - want) <= TOL_OFFSET_M` before delegating to `q3_readback.verify`, or `q3_readback.py:106` should
   use a 1e-6 tolerance (SHARED_CHANGES line needed). One line of behaviour, unblocks G6.
2. Contact sampling: read the PhysX contact array via `to_numpy()` / `wp.to_torch` instead of `[i]`, and sample
   it in the close/lift phases, not just settle; make `contact_normals.jsonl` start with the close phase.
3. `q4_rules`/`verdicts` should require at least one pad-cube contact row with force above
   `CONTACT_MIN_N` during close or lift before HELD is emitted, or emit `HELD_NO_CONTACT` separately.
4. `q4_box_session.sh::step_video` should skip when `ladder_verdict.json` says the ladder stopped before Rung 4,
   and the launch step should refuse a second session while another `q4_box_session.sh` is alive.

## Needs from others

- Coordinator: confirm the 02:51:56 session start and the `ladder_state.json` reset are yours (I2), and whether
  the G2/G3 HELD results are to be trusted without contact evidence (D1/D2).
- q4ctrl: D1 (wp.array contact read) and the `phase`/`subphase="top"` mismatch.
- q4phys: D3 (offset equality) and the 20-row contact log.

## How to verify

```
timeout 60 bash docs/arena_spike/q4/ops/q4_ops.sh sh 'tail -n 20 ~/cerberus-data/s17/q4/ladder.log'
timeout 60 bash docs/arena_spike/q4/ops/q4_ops.sh sh 'cd ~/cerberus-data/s17/q4 && python3 -c "import json;d=json.load(open(\"G2/summary.json\"));print(d[\"held\"],d[\"trials_detail\"][0][\"lift\"])"'
timeout 60 bash docs/arena_spike/q4/ops/q4_ops.sh sh 'cd ~/cerberus-data/s17/q4 && grep -c . G2/contact_normals.jsonl; wc -c G3/contact_normals.jsonl'
```
