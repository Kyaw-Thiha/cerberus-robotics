# Session 16 Track C: GPU run

Branch `s16-gpu` (worktree `../cerberus-s16c`, branched from `s16-planner` at `790c78a`). R2 prefix `s16/c/`.
VM: `cerberus-s16-c-main`, Hyperstack `n3-L40x1-bigroot`, 1.0866 USD/h, id 1189000, 6 h kill timer armed at creation.

## Start gate

Track A's `outputs/s16_status/a.md` says the contract suite passes (152 passed, 89 skipped) and `s16-planner` is
pushed, so the gate passed. Track B (`s16-scenes`) is at `013ee7b` on the shared worktree; not merged into this branch
yet - the commercial scene and obstacle course will be used if they land before the film build, otherwise the films
use house routes and the extra worlds become extra clips later, as the handoff allows.

## Decisions so far

- The shared worktree was on `s16-planner` with another agent's untracked Track B files, so this track works in its
  own worktree `../cerberus-s16c` on `s16-gpu` instead of switching the shared checkout under them.
- Hyperstack caps are per-run through env: 1.20 USD/h per VM, 16 USD and 12 h total, 3 creations, 2 live, ledger in
  `~/cerberus-results/hyperstack_s16c` (so this track's spend is not charged against an earlier session's ledger).
- `ifconfig.me` was unreachable from the laptop; the VM's SSH rule uses the address from `api.ipify.org`
  (`HYPERSTACK_PUBLIC_IP`). No secret is printed by any of these runs.
- Provisioning: `nvidia-570` purged, driver 580 installed, reboot, `CERBERUS_STARTUP_WINDOW_S=1500`; all checks PASS
  (ffmpeg, docker, rsync, git, env). GRScenes fetched to `~/cerberus-data/scenes` (24 GB) and the image pulled (52.8 GB).
- `s14_push.sh` now uses `rsync -L`: this worktree links `data/` and `third_party/` to the shared checkout, and
  without `-L` the VM received dangling symlinks (found and fixed before any job ran).

## What was built (this track)

- `planning/sim_tour.py`: drives a physics `TourBackend` with the s16 stack (global backend + local follower +
  capability shaper), planning each leg from the robot's real pose. Tested on the kinematic harness backend
  (`planning/tests/test_sim_tour.py`).
- `scripts/house_tour.py`: `--planner` / `--capabilities`. Without them the old circle-planner + slewed-follower chain
  runs unchanged (the s15-style baseline).
- `planning/eval/sim_metrics.py`: item-1 metrics computed from the simulator log (heading-rate jitter, stops,
  centre clearance) with hand-checked unit tests.
- `common/cerberus_eval/link_penetration.py` + `scripts/host/link_penetration_audit.py`: per-link penetration against
  the real wall/jamb triangles (URDF collision points, FK from the record with joints by NAME, parity/normal inside
  tests, depth from triangle distance), plus the gate threshold as a flag.
- `common/cerberus_worlds/wall_structure.py`: one wall/door-structure rule shared by the collider author and the audit;
  door jambs/frames/casings now get colliders, door panels (deactivated) do not.
- `scripts/s16_push_wall.py`: push-into-wall test (no ejection, no tunnelling) writing a tour-format record.
- `scripts/s16_rotation_drift.py` (item 4a) and `--yaw-rates` in the speed sweep (item 4b).
- `common/cerberus_eval/cutaway.py` + `--camera-preset dollhouse` (item 2): ceiling hidden by rule, camera ring at
  2.45-2.85 m over the floor, slower smoothing; the ego layout stays `scripts/scene_clip.py --camera ego`.
- Job wiring: `tour s16|s16_r1..3|baseline|baseline_r1|rot|colliders`, `scripts/host/s16c_queue.sh` wrapper.

## Next

1. `prep` + `colliders` on the VM (materials, doors, occupancy, proxies, footprint; then exact wall/jamb colliders).
2. `smoke` (short s16 tour) before the real runs.
3. Item 1 runs: s16 stack on the house route and r1/r2/r3, s15-style baseline on the same route; tables from
   `sim_metrics` + harness predictions.
4. Items 2, 3, 4 measurements, then 6, 7, 8, clips and films.

## Item 1: planner integration (in progress)

Runs on the physics robot, all with `--planner lattice_hull --capabilities jeplo_adapted` unless marked baseline.

- `tour_s16` (house route, 4 stops): reached 2/4 in 25.9 s, no fall. Legs 3 and 4 failed with
  "search exhausted or expansion limit reached". Root cause found and reproduced on the laptop: after the second
  stop the robot stands 0.05 m from a door jamb, where **no lattice first step is valid** (the search dies after one
  expansion). It is not the expansion limit: from the same pose 0.3-0.6 m away the planner finds a 1337/12915
  expansion route in 0.2-0.8 s. `planning/sim_tour.py` now plans from the roomiest cell within 0.3-1.5 m facing the
  goal when the real pose has no valid step, and the note records it (`plan_from_pose`, unit-tested).
- Harness prediction for the same route and planner: 3/4 goals, 56 s, on the **scene's own occupancy grid**
  (`outputs/scratch/s16c/harness/*_real`). On its own synthetic house map the harness reaches 0/4: the very first
  plan fails from the house spawn cell ("no valid first step") - the two maps differ (harness house: 65.8 % free,
  scene grid: 35.4 % free with unknown treated as blocked; 7009 free cells at a 0.25 m planning radius).
  Disagreement to note: the harness's map source is the biggest single difference; the harness is optimistic about
  free space but pessimistic about the spawn cell.
- `tour_baseline` (s15 chain: old A* + pure pursuit + slew) on the same route is in the queue.

## Item 3: per-link penetration audit

`common/cerberus_eval/link_penetration.py` + `scripts/host/link_penetration_audit.py`, run on the real
`tour_s16` record against the wall/jamb triangles of the composed USD. FK convention verified: the kinematic feet
land at z = 0.020 m on the floor (the URDF chain matches the simulator). Three false-positive modes were found and
fixed against evidence, and each fix has a test:

1. a foot 0.30 m from a corridor wall "inside" it (parity counted a wall in a neighbouring cell) -> the parity ray
   uses only its own column;
2. a foot under a door header "inside" it (parity through the header's open shell 2.5 m up) -> only meshes whose own
   world bounds contain the point are tested;
3. the floor band (thresholds, skirting bases) produced 7 frames of "foot inside a threshold" -> points below
   0.06 m are excluded and the exclusion is reported (`--floor-band-m`).

After those: 649 frames audited, 2 frames flag a hip at 0.26 m on a wall corner, where the grid says the robot was
clear; the closest triangle point lies on an EDGE there, so the mesh test cannot see depth reliably. The report keeps
that disagreement visible (the method string says "edge") instead of tuning it away. Consequence: the mesh audit is
wired as a job (`penlink`) with the 2 cm threshold from the handoff, but it currently FAILS a tour on those two
frames; the status file will carry that result rather than claim a pass. The door-crossing count needs
`door_segment` poses from the plan, and the s16 plan log has **no** door-segment poses yet (0 per route), so the door
routine check is reported as not-yet-measured rather than as zero overlaps.
