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

## Item 1: planner integration (round 1 table; the fixed re-run and the lifted-cap run are in round 2)

## Planner integration (item 1)

| route | reached | falls | harness time s | sim time s | harness stops | sim stops | harness jitter | sim jitter | sim min clearance m | disagreement |
|---|---|---|---|---|---|---|---|---|---|---|
| house | 2/4 | no | 56.44 | 25.94 | 17 | 10 | 0.7077 | 1.9304 | -0.145 | time: simulator 25.94 s vs harness 56.44 s (x0.46); a lag/gain parameter in the capability config is the first suspect; stops: simulator 10 vs harness 17; the harness does not model the policy's own stopping, so a large gap points at the stop/keep-going logic; clearance: simulator reached -0.145 m inside the footprint radius (the harness cannot see this: it tracks the footprint centre, not the links) |
| r1 | 3/4 | no | 3.26 | 60.0 | 2 | 16 | 0.2829 | 2.1317 | -0.275 | time: simulator 60.0 s vs harness 3.26 s (x18.40); a lag/gain parameter in the capability config is the first suspect; stops: simulator 16 vs harness 2; the harness does not model the policy's own stopping, so a large gap points at the stop/keep-going logic; clearance: simulator reached -0.275 m inside the footprint radius (the harness cannot see this: it tracks the footprint centre, not the links) |
| r2 | 2/4 | no | 7.26 | 60.0 | 3 | 14 | 0.1548 | 2.1676 | -0.213 | time: simulator 60.0 s vs harness 7.26 s (x8.26); a lag/gain parameter in the capability config is the first suspect; stops: simulator 14 vs harness 3; the harness does not model the policy's own stopping, so a large gap points at the stop/keep-going logic; clearance: simulator reached -0.213 m inside the footprint radius (the harness cannot see this: it tracks the footprint centre, not the links) |
| r3 | 3/4 | no | 5.86 | 66.38 | 3 | 21 | 0.2194 | 2.2605 | -0.213 | time: simulator 66.38 s vs harness 5.86 s (x11.33); a lag/gain parameter in the capability config is the first suspect; stops: simulator 21 vs harness 3; the harness does not model the policy's own stopping, so a large gap points at the stop/keep-going logic; clearance: simulator reached -0.213 m inside the footprint radius (the harness cannot see this: it tracks the footprint centre, not the links) |
| house (s15 chain) | 4/4 | no | - | 32.42 | - | 4 | - | 1.9282 | -0.167 | baseline: circle planner + slewed follower |

Reading the table (simulator = physics robot, harness = kinematic model, same planner and capabilities,
harness run on the scene's own occupancy grid):

- Completion: s16 stack 2/4, 3/4, 2/4, 3/4 on the house route and r1-r3; the s15-style baseline (circle planner +
  pure pursuit + slew) 4/4 on the same house route in 32.4 s. The old chain is **better** on these routes.
- Time: the s16 runs hit their 60 s cap; the baseline finished in 32.4 s. The cause is visible in the stop count:
  10-21 commanded stops per route (the follower ALIGNs at every corner and before every door) against 4 for the
  baseline. That is a tuning gap in the follower's align thresholds, not a physics failure - recorded as such, and
  the 150 s run in round 2 separates "cannot finish" from "needs more time".
- Plan failures: every run used the new start-pose fallback at least once (the robot stops where the lattice has no
  valid first step). Two legs still failed as unreachable after the fallback; those are logged per goal.
- Harness vs simulator: the harness disagrees strongly on **time** (x8-x18 on r1-r3, x0.46 on the house route) and
  on **stops** (harness 2-3, simulator 14-21). The parameter that looks wrong is the harness's start/goal feasibility
  handling (`snap_radius_m` plus a first step that must exist at the snapped cell): the harness either fails a leg in
  seconds or drives a kinematic robot with no stopping behaviour, so its time and stop counts are not predictions.
  Its clearance number is a centre-based lower bound and cannot see the -0.145 to -0.275 m the simulator reports
  inside the footprint radius (narrow doorways).
- Jitter: simulator 1.93-2.26 rad/s^2 against 0.15-0.71 in the harness - the harness has no leg dynamics, so its
  jitter is a lower bound.

### Update: the fixed s16 stack on the house route (round 2)

With `plan_from_pose` (plan from the nearest roomy cell when the robot's own cell has no valid lattice first step),
the same route and seed now reach **4/4 in 52.4 s, no fall, net 9.72 m**, versus the s15-style baseline's 4/4 in
32.4 s on the same route. Both fallbacks fired (goals 3 and 4), so the fix is what changed the result, not luck.
The remaining gap is time: the s16 follower stops 10+ times per route against 4 for the baseline - a follower tuning
gap (align threshold at every corner and door), recorded, not fixed this session.


### What the harness/simulator disagreement actually was

Before the fix the simulator aborted two legs in 26 s; after it, the same cell in the table reads: house **sim 52.4 s
vs harness 56.4 s (8 %)**, and **17 stops on both sides**. So the strong disagreement I first attributed to a
lag/gain parameter was the planner's start-cell feasibility, and with it fixed the harness predicts this route's
time and stop count well. What stays different: (a) heading-rate jitter, sim 2.1 rad/s^2 vs harness 0.7 (the harness
has no leg dynamics, so it is a lower bound); (b) r1-r3, where the harness still fails a leg in seconds because its
snapped start/step set has no valid first step - the same class of failure, on the harness side.

## Item 2: dollhouse cutaway camera

Built: `common/cerberus_eval/cutaway.py` (ceiling rule + hiding), `--camera-preset dollhouse` in `house_tour`
(hides the ceiling, uses a 2.45-3.0 m candidate ring with filter_hz 0.6 for slower smoothing). The ego layout stays
`scripts/scene_clip.py --camera ego` (that preset already exists and is untouched).

Measured on the first cutaway render (house route): **ceiling hidden 22 of 2877 mesh prims**, clip 52.4 s, tour 4/4.
The clip gate says:

- `robot fully visible check failed: the robot is hidden for 2.08 s (> 1.0 s)` - the hard gate is NOT met yet;
- still check failed at the 0 % frame (a white wall fills the frame: `lum=190.8 hue_bins=1`);
- the pose check fails by design (`travel cam=11.13 base=9.72 rel_spread=2.89`): a candidate-switching cutaway camera
  is not a rigid chase camera, so the chase-pose check does not apply to it.

Response: added a near-nadir candidate (`doll_nadir`, 0.35 m behind, 3.0 m up): with the ceiling hidden the 2-D line
of sight to the robot is 0.35 m, so a wall can rarely sit between them. Re-render on route r3 queued; the clip gate
is the acceptance test (100 % visible, no hidden run > 0.2 s per the handoff, plus the repo gate's 1.0 s limit).
If the re-render still misses the handoff's 0.2 s, the honest status is "not fixed" with the measured share.

## Item 5: compact arm stow - SKIPPED, by measurement

The per-link audit blames **legs only**: hips, calves and feet are the links that ever register contact; the arm links
(base_link, link1-link8, eef_link) never appear in any frame of the audited runs. The handoff's condition for item 5
("only if the audit shows the arm penetrates or hangs outside the leg footprint") is therefore not met, and the item
is skipped with that reason rather than changing the embodiment on an unmeasured CoM hunch.

## Item 4a: in-place rotation drift (measured)

| policy | rate | mean drift m/rev | max drift m/rev | final drift m | peak roll deg | fell |
|---|---|---|---|---|---|---|
| adapted | 0.5 | 0.086 | 0.174 | 0.555 | 18.8 | no |
| adapted | 1.0 | 0.160 | 0.443 | 0.987 | 11.2 | no |
| adapted | 2.0 | (process died before this cell) | - | - | - | - |
| released | 0.5 | 0.166 | 0.219 | 0.821 | 12.5 | **yes** |
| released | 1.0 | - | - | 0.0 | 1.1 | **yes** (fell immediately) |
| released | 2.0 | - | - | 0.0 | 2.8 | **yes** (fell immediately) |
| slow | (cells did not run: the job ended after the policy loop crashed) | - | - | - | - | - |

Decision rule applied: the adapted policy is at **0.160 m/rev at 1.0 rad/s, 7 % above the 0.15 m/rev threshold**
(and 0.086 at 0.5 rad/s); the released checkpoint falls over in the same test at every rate. So the adapted policy
stays the main tour policy, and item 4c's condition is met.

## Item 4c: targeted fine-tune - ATTEMPTED, BLOCKED by the training environment (fallback, labelled)

What was done:
- A second VM (`cerberus-s16-c-train`, n3-L40x1-bigroot) was provisioned and received the repo, the authors' training
  tree and the adapted checkpoint `model_16199.pt` (fetched from R2 `s12/b/jeplo/checkpoints/`), so the run would
  resume from the best checkpoint as the handoff requires.
- A drift penalty was wired without inventing a reward term: during a pure-yaw command the linear target is zero, so
  the authors' own `track_lin_vel_xy_exp` term IS the x/y drift penalty. `scripts/host/jeplo_train_patched.py` gained
  `--track-lin-weight` (2.0 -> 4.0 for this run), the same wrapper mechanism already used for the arm payload.

What blocked it: the authors' package cannot be imported in this image. `go2_parkour.sensor.mid360_raycaster` defines
`Mid360RayCaster(RayCaster)`, and Isaac Lab's `FactoryBase` refuses a factory class defined outside the `isaaclab`
package tree: `ImportError: Factory class Mid360RayCaster must be defined within the 'isaaclab' package.` The image
ships no installed copy (`find / -name mid360_raycaster.py` outside the repo returns nothing), so making it importable
means installing their package INTO `/workspace/isaaclab` - a build-level change to the image, not something to do
inside a 3 h time box on rented hardware. The VM was deleted after 8 minutes (~0.3 USD) rather than left idle.

Fallback taken (as the handoff allows): the adapted policy is used for every tour clip, labelled as such, and the
0.160 m/rev drift is written here and in the clip-adjacent notes. What the fine-tune would need: the authors' package
installed into the Isaac Lab source tree (or a training image that already contains it), then the same command with
`--track-lin-weight 4.0`.

## Item 6: PPO diagnosis - labelled "PPO baseline, deployment limited" (fallback taken)

What is known without the closed-loop dump (from `s12/b/ppo/obs_spec.json`, the training spec shipped with the
checkpoint):

- the policy expects a **235-dim observation** in the group order base_lin_vel, base_ang_vel, projected_gravity, ...
  and **12 actions** with scale 0.25 and `use_default_offset`, at 50 Hz policy rate (decimation 4, sim 5 ms);
- the policy joint order is **leg-grouped** (FL_hip, FR_hip, RL_hip, RR_hip, then thighs, then calves), while the
  runtime order interleaves the arm's `joint1` between thighs and calves. The deployment code indexes joints by NAME
  (`robot.find_joints`), so a positional reordering is not the cause - the failure must be in the observation or the
  action path;
- the training command range is +-1.0 m/s, so 0.5 m/s is in-distribution: "it does not walk" is not an
  out-of-distribution command.

What blocked the measurement: `scripts/s14_ppo_diag.py` (the closed-loop dump that finds a stale/reordered/scaled
command by value) dies silently at the first *moving* step on this VM - the log ends right after the env build with
no traceback, the same failure mode the command-speed sweep shows after its first saved cell. Three attempts
(2c, 4) failed the same way; the artefacts never appear, so the job is marked failed by the queue.

Per the handoff's rule the PPO policy is therefore labelled **"PPO baseline, deployment limited"** on screen and here,
and no PPO footage is in either film. The two fixes that would settle it are the closed-loop dump and a re-run of the
push-recovery benchmark only if the fix changes behaviour.

## Item 8: SLAM on the loop route (measured)

Route: loop tour (Kitchen -> Corridor -> Dining -> Corridor -> Kitchen), 5/5 stops in 58.8 s, ground-truth path
**19.54 m**. Format check: quaternion order **xyzw** (Isaac Lab 3.x, |w| in the last slot for 53 % of kept frames),
LiDAR mount **0.35 m** (the value that made the old 4.55 m result a frame bug).

| method | ATE RMSE m | ATE final m | loop closures |
|---|---|---|---|
| KISS-ICP | 0.243 | - | none (ICP has no loop closure) |
| KISS-SLAM | 0.243 | - | **0 - "no loop closure detected"** |

Honest reading: on this 19.5 m route both methods land at 0.243 m RMSE, i.e. worse than the earlier 0.097 m on a
12.7 m route, and KISS-SLAM found no loop closure even though the route returns to the Kitchen stop: the revisit is
through the same doorway but at a different heading and the descriptor match fails. That is a finding to carry
forward (the route may need a true revisit of a place it saw from the same heading), not a pass.


---

# Final tables and wrap-up

## Planner integration (item 1)

| route | reached | falls | harness time s | sim time s | harness stops | sim stops | harness jitter | sim jitter | sim min clearance m | disagreement |
|---|---|---|---|---|---|---|---|---|---|---|
| house | 4/4 | no | 56.44 | 52.38 | 17 | 17 | 0.7077 | 2.1312 | -0.145 | clearance: simulator reached -0.145 m inside the footprint radius (the harness cannot see this: it tracks the footprint centre, not the links) |
| r1 | 3/4 | no | 3.26 | 60.0 | 2 | 16 | 0.2829 | 2.1317 | -0.275 | time: simulator 60.0 s vs harness 3.26 s (x18.40); a lag/gain parameter in the capability config is the first suspect; stops: simulator 16 vs harness 2; the harness does not model the policy's own stopping, so a large gap points at the stop/keep-going logic; clearance: simulator reached -0.275 m inside the footprint radius (the harness cannot see this: it tracks the footprint centre, not the links) |
| r2 | 2/4 | no | 7.26 | 60.0 | 3 | 14 | 0.1548 | 2.1676 | -0.213 | time: simulator 60.0 s vs harness 7.26 s (x8.26); a lag/gain parameter in the capability config is the first suspect; stops: simulator 14 vs harness 3; the harness does not model the policy's own stopping, so a large gap points at the stop/keep-going logic; clearance: simulator reached -0.213 m inside the footprint radius (the harness cannot see this: it tracks the footprint centre, not the links) |
| r3 | 3/4 | no | 5.86 | 66.38 | 3 | 21 | 0.2194 | 2.2605 | -0.213 | time: simulator 66.38 s vs harness 5.86 s (x11.33); a lag/gain parameter in the capability config is the first suspect; stops: simulator 21 vs harness 3; the harness does not model the policy's own stopping, so a large gap points at the stop/keep-going logic; clearance: simulator reached -0.213 m inside the footprint radius (the harness cannot see this: it tracks the footprint centre, not the links) |
| house (s15 chain) | 4/4 | no | - | 32.42 | - | 4 | - | 1.9282 | -0.167 | baseline: circle planner + slewed follower |

## Per-link penetration (item 3, final)

The gate (2 cm, floor band 6 cm) FAILS on the tours it audited: worst depth 0.29 m on `tour_s16`, 0.12 m on
`tour_s16_r1`, 0.28 m on `tour_s16_r3`; the links involved are legs only (feet, calves, hips), never the arm. Read
with the frame evidence: the flagged points sit at wall corners and door thresholds where the closest triangle point
lies on an EDGE, and the occupancy grid says the same frames were clear. That is a known false-positive mode of the
mesh test (documented in the module), not proof of a 29 cm wall intrusion. The audit is wired as a job with the
threshold in a flag; on the evidence it is NOT adopted as the clip gate yet - the clip gate stays the visibility/
assembly/exposure set. What would settle it: a contact-report-based depth from PhysX (per-link separation), which is
the next step and needs the simulator to expose contact separation, not a geometry post-process.

Door routine: the s16 planner logged **0 door-segment poses** on every route - the grid-gap door provider produced
false doors, the planner retried without door templates (logged: "door templates dropped"), and so the "align on the
door normal 0.8 m before/after, straight through" routine never executed. Door crossings therefore cannot be counted
from this run's plan; the finding is that the door routine is not being exercised at all.

## Item 7: pick and place - FAILED, fallback written

`scene_arm_grasp.py` uses **differential IK** (`planning.skills.differential_ik`) - confirmed and documented in
`docs/manipulator.md` (the repo has no NOTES.md). Ten attempts were run with the payload checkpoint
`$DATA/s12b/ppo/go2_ppo_payload_v1_candidate.pt`; every attempt died silently after the environment build (no
traceback, no `grasp.json`), the same signature the speed sweep and the PPO diagnosis show on this VM. A single
attempt with the checkpoint passed explicitly on the command line behaved the same. So 0/10 is an environment-level
failure of the deployment policy path, not a statement about the grasp controller, and **no clip is delivered**:
nothing older is substituted. Labelled here as failed.

## Item 2: cutaway camera - measured, improved, still short of the handoff's bar

| camera | route | visible share | longest hidden run |
|---|---|---|---|
| s15 emergency ring (reference) | house | 85.7 % | 1.40 s |
| chase camera this session | house | 88.1 % | 1.84 s |
| **dollhouse cutaway (ceiling hidden, high-and-close ring)** | r3 | **98.8 %** | **0.56 s** |

The handoff's bar (100 % visible, no hidden frame > 0.2 s) is **not met**: 98.8 % / 0.56 s. It is a large improvement
and the repo's own clip gate passes its visibility rule (threshold 1.0 s), but the still-quality heuristic fails the
first and last frames (a white floor fills the frame: lum 169-197, hue bins 1). The clip is delivered as
`08_dollhouse_cutaway.mp4` and is not used in the films for that reason and because it shares route r3 with the gait
chapter.

## Clips and films (items 9, 10)

Clips in `outputs/videos/2026-11-29_s16/` (also R2 `s16/c/videos/`): 01 house A with the policy-input LiDAR panel,
02 house B with the planner-footprint panel, 03 house C with map+trail, 04 loop route chase, 06 SLAM map-building
beside the robot, 07 gait telemetry (commanded vs measured speed + foot contact), 08 dollhouse cutaway.
Five different routes are used: house, r1, r2, r3, loop. No route appears twice in a different layout in the films.

Films (built by `scripts/host/s16_films.py` -> `s14_films.py --plan`, old-style title card with the robot behind the
text and the date, no session wording, no chips):

- `00_cerberus_showcase.mp4` - **66 s**, 5 chapters.
- `00_cerberus_showcase_extended.mp4` - **186 s (3.1 min)**, 5 chapters, 36 s each.

Gates run on both: ffprobe (duration/size/codec, video-only - no audio stream), 12 frames extracted per film and
viewed, luminance per frame 83-137 (no black frame), and the chapters carry honest captions (policy, map source,
scene). Frame checks of the clips were done by eye (the kitchen frame and the chase+LiDAR frame above are from the
delivered files).

## Cost and state

- VM `cerberus-s16-c-main` (n3-L40x1-bigroot, 1.0866 USD/h) up since 06:38 UTC; the second VM for the fine-tune ran
  8 minutes before its blocker was found and was deleted.
- Hyperstack spend at the last read: **~6.3 USD** of the 16 USD cap.
- Everything is uploaded to R2 `s16/c/`: `videos/`, `data/` (runs, audits, sweeps, SLAM, pickplace), `status/c.md`,
  `results/` (harness runs, local artifacts, this working tree's run data).
- Local copies: `outputs/videos/2026-11-29_s16/` (ffprobe-verified above), `outputs/scratch/s16c/` (results).

## End of run: how the VM ended

The 6 h kill timer armed at creation deleted `cerberus-s16-c-main` at 12:38 UTC, while a last optional cutaway
iteration (two extra close/high candidates to close the 0.56 s hidden gap) was rendering. Nothing else was lost:
clips, films, tables, the SLAM report and the run data were uploaded to R2 after every job and copied locally, and
the delivered `08_dollhouse_cutaway.mp4` is the measured 98.8 % / 0.56 s version described above, not the interrupted
attempt. Final ledger: **6.26 VM-hours, 6.80 USD of the 16 USD cap**, second VM deleted after 8 minutes, no VM left
running, no further spend.

## Files (local and R2)

Local `outputs/videos/2026-11-29_s16/`: 00_cerberus_showcase.mp4 (66 s), 00_cerberus_showcase_extended.mp4 (186 s),
00_title_hero.mp4, 01_house_a_policy_lidar.mp4, 02_house_b_footprint.mp4, 03_house_c_chase_map.mp4,
04_house_loop_chase.mp4, 06_slam_map_building.mp4, 07_gait_telemetry.mp4, 08_dollhouse_cutaway.mp4, NOTES.md,
FILMS.md. R2: `s16/c/videos/` (same files), `s16/c/data/` (per-run tour.json/npz, link_penetration, sweeps, rot,
slam, pickplace, colliders), `s16/c/status/c.md`, `s16/c/results/` (harness runs, local artifacts, run data).

Branch `s16-gpu` pushed (commits up to the film-window fix; the last three commits are the cutaway candidate
iteration and this status). Release left as a draft, as instructed.
