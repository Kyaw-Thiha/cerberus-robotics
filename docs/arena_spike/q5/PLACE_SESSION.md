# Q5 place session: launch, stop rules and 80%-of-cap reporting

This is the box session for the place diagnosis (PLACE_STEP0.md). It re-runs the old pick acceptance
with strict scoring, then sweeps the place hypotheses in priority order with cameras + proof on for
every arm. The entry point is `docs/arena_spike/q5/place_box_session.sh`.

## How to launch on the box

Run from the repo checkout on the box (the script `cd`s to the repo root itself):

```bash
bash docs/arena_spike/q5/place_box_session.sh <R2_BUCKET> <R2_PREFIX> <SESSION_START_EPOCH> [CAP_H] [CAP_USD]

# example: start epoch = the Hyperstack box CREATE time (seconds, UTC)
bash docs/arena_spike/q5/place_box_session.sh my-bucket s17/q5/place_$(date -u +%Y%m%d) \
    $(date -d '2026-12-14T09:00:00Z' +%s)
```

Typical unattended launch on the box (after the q5 provisioning/ship steps put the repo at
`~/cerberus-q5`; the scoped rclone config is already at `~/.config/rclone/rclone.conf` and is mounted
read-only into each container as `/run/secrets/q5-rclone.conf`):

```bash
cd ~/cerberus-q5
mkdir -p ~/cerberus-data/s17/q5_place
nohup bash docs/arena_spike/q5/place_box_session.sh \
    '<R2_BUCKET>' 's17/q5/place_<date>' '<SESSION_START_EPOCH>' 1.5 1.7 \
    > ~/place_box_session.out 2>&1 &
```

Dry run on the laptop (prints every planned command/spec, executes nothing, creates nothing):

```bash
DATA=/tmp/place_dry RCLONE_CONF=/tmp/absent.conf \
  bash docs/arena_spike/q5/place_box_session.sh my-bucket s17/q5/place $(date +%s) --dry-run
```

Credentials are never printed or written into logs: R2 access uses only the existing scoped rclone
config (`/run/secrets/q5-rclone.conf` inside containers). Results are swept after every step with
`rclone copy` (the q5_ops convention) and the final `r2check` step runs `rclone check` (not size
totals) of `$DATA` against `r2:<bucket>/<prefix>`, writing `$DATA/r2check.log` and a session-log line.

### Steps and controls

All camera steps launch one env, fixed global tiled cameras at 224x224 (one compile/launch per arm
parameter, `--attempts N` -> recorder `--max_attempts N` / `--num_demos N`, so the loop does not stop
early), same default seed `1` in every spec, with `enable_cameras` and a proof dir (side-by-side clip
+ overlay + stills). Every spec carries `stills: false` so only the proof cameras exist. The RTX OOM
ladder is 224x224 -> 128x128 -> `--no-stills`.

Order and params (highest prior first):

1. `run1`: instrumented baseline with `debug_closeup_camera: true`, 3 attempts.
2. `strict`: old pick acceptance re-run, baseline config, 10 attempts (128x128 if 224 OOMs). Scores
   `strict_pick_pass` next to the old `old_held_at_end_of_lift` in the log.
3. `armP`: `place_forward_offset_m` 0.02, 0.04, 0.06, 3 attempts each.
4. `armB`: `drive_stiffness` 2000 (from 1000) + `drive_effort` 100 (from 50), 3 attempts.
5. `armD`: `descend_place_speed_scale` 0.5, 0.25, 3 attempts each.
6. `armA`: `pad_friction`/`cube_friction` 1.0 and 2.0 with `combine: "max"`, 3 attempts each. These
   are the exact `q4_physics` spec keys (the applied report fields are `pad_material` /
   `cube_material`).
7. `armC`: `grasp_forward_offset_m` 0.02, 0.035, 0.05 each with `grasp_z_offset: -0.01`, 3 attempts
   each.

After every step `place_score.py` scores `$DATA/<arm>/<param>/trace.jsonl` + `report.json`, copies
`proof/attempt_XX/side_by_side.mp4` to `$DATA/videos/<arm>_<param>_attempt<k>.mp4`, writes an
aggregate JSON + markdown table, sweeps to R2 and logs one summary line.

### Release/open trigger

If an arm achieves `held_at_end_of_descend_place` AND `reached_place_waypoint` in at least 2 of its
3 attempts, the session runs the release/open check: it scores `cube_on_plate_after_release` (final
cube position vs the plate/place target, xy within 3 cm and z within 1.5 cm, only when the place
phase advanced past `descend_place`), logs `release_check ...` / `RELEASE_TRIGGERED`, and skips the
remaining lower-priority arms **except armA**, which always runs. No extra launch is needed: the
waypoint state machine already performs open + retreat.

## Caps, stop rules and the 80%-of-cap report rule

- Caps: `CAP_H=1.5` h, `CAP_USD=1.7` USD at `1.09` USD/h. The USD cap would allow ~1.56 h, so the
  time cap binds at 1.5 h.
- Stop-new-runs threshold: 80% of the cap = **1.2 h** (`STOP_H=1.2`, `STOP_FRACTION=0.80`). Once
  elapsed reaches 1.2 h, **no NEW run starts**: `stop_new` writes `$DATA/STOPPED_AT_80PCT` once and
  logs `STOPPED_AT_80PCT: elapsed ... >= ... h (80% of cap)`. Each experiment launch is also wrapped
  in a timeout equal to the remaining cap minus a 60 s sweep margin, so a hung Kit run dies at the
  cap.
- **80%-of-cap rule**: the remaining 20% of the cap is reserved for sweeping, scoring, `r2check` and
  writing the report - not for starting another experiment. When the marker is written the session
  finishes the step it just ran, scores/sweeps it, logs the marker, runs `r2check`, and reports from
  the steps that actually completed; it never launches a late "small" run to spend the remainder.
  The final session line reports elapsed / remaining h and USD and `STOPPED_AT_80PCT=1` when the
  marker fired; the box report must state this marker and quote only completed steps.
- Final step `r2check` runs `rclone check` of `$DATA` against the R2 prefix (not size totals), and
  its rc/status is logged.

## Output layout

```
$DATA/
  <arm>/<param>/trace.jsonl, report.json, readback.json, physics_dump.json
  <arm>/<param>/proof/attempt_XX/side_by_side.mp4, stills, camera_proof.json
  <arm>/<param>/score.json
  videos/<arm>_<param>_attempt<k>.mp4        # flat dir for the R2 upload
  place_results.jsonl                        # per-attempt scored rows
  aggregate.json, aggregate.md               # counts per arm and arm/param
  release_check_<arm>_<param>.json           # only when an arm step ran
  session.log, r2check.log, STOPPED_AT_80PCT
```
