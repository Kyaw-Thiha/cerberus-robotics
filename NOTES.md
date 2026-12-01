# Cerberus — working notes

Session notes that are not a status report: what was measured, what the cause was, and what the fix is. Newest
session first. The per-session status files (`outputs/s<NN>_status/<track>.md`) hold the running log and the tables;
this file holds the conclusions a later session needs before touching the code.

## Session 17 D: the silent policy death was an AttributeError hidden by `close()`

**Root cause.** `observation_manager.compute()` (and the eval package's `fresh_observations`) return a **dict** on this
Isaac Lab line — a nested one, `{"policy": {term: value, ...}}` — while `scripts/s14_ppo_diag.py` (session-12 code)
treated the result as a flat tensor: `se.fresh_observations(env).clone()` raised

```
AttributeError: 'dict' object has no attribute 'clone'
```

on the dump's **first observation**, inside the settle loop — i.e. "the policy path dies silently at the first step".
It stayed invisible for two sessions because `simulation_app.close()` calls `sys.exit()` **before** re-raising, so the
process exited 0 with the traceback swallowed: no traceback, no non-zero code, nothing in the log after the last
`flush=True` print. The same API mismatch killed the grasp script (`'dict' object has no attribute 'detach'`) and the
26 s record path.

**Fix.** One helper, `_flatten_obs()`, walks dicts/lists/tuples at any depth and concatenates the tensor leaves into one
`(B, D)` tensor; `obs_vector()` in `s14_ppo_diag.py` and the record path in `smoke_policy_path.py` both use it. And the
structural half of the fix: **`main()` now wraps its call in `try/except` and prints a `[<tag>] FAILED: <exc>` line plus
`traceback.print_exc()` before `close()` runs**, and every unattended job is invoked with `timeout --signal=KILL
<seconds>` so the last line of the log is always `<job> rc=<code>`. A silent death is now impossible: either a
traceback, a FAILED line, or a timeout rc.

**Consequence measured.** With the observation API understood, the deployed PPO at a 0.6 m/s command walked **1.256 m in
26 s**, but the per-second profile shows 0.46 / 0.56 m in the first two seconds (85 % tracking) and nothing for the
remaining 23 — 1.26 m is the distance to the wall at that start pose. The "1.14 m in 26 s" figure is a measurement
artefact of the start pose, not a policy limitation; the command arrives correctly as `obs[9:12] = [0.6, 0, 0]`.

## Session 17 (Track D): the silent policy death

### What "the policy path dies silently at the first step" actually was

Session 16 lost three jobs (the PPO closed-loop dump, the speed sweep, the scripted grasp) to a failure that left no
traceback, while the tour on the same host, image and scene ran. Two different failures were hiding under that one
symptom, and neither is in the policy code.

**Failure 0 (the big one) — the physics-only jobs turned the camera pipeline on.** `s14_ppo_diag.py`,
`s14_speed_sweep.py` and `s16_rotation_drift.py` launch Kit with `enable_cameras=True` through a bare
`argparse.Namespace`, although none of them renders anything. With cameras on, Kit brings up RTX and loads every MDL
material in the house before the env exists: measured on one host and scene, the env build goes from **61-80 s
(smoke job, cameras off) to more than 450 s (ppo_diag, cameras on)**, and RSS from 7 GB to 26 GB. Under the queue's
wall-clock caps (`timeout 900` for pick and place, `run_isaac`'s cap plus its 90 s log-growth watchdog for the rest)
a job in that state is killed **with nothing in the log after "Using Python"** — the "silent death with no traceback"
that cost session 16 three jobs. Fixed by launching with `enable_cameras=False` in those scripts.

**Why the deaths left no trace at all — `SimulationApp.close()` exits 0 and eats the traceback.** The repo already
says so in `scripts/jeplo_nav.py` ("SimulationApp.close() exits 0 and eats the traceback") and works around it with
`except Exception: traceback.print_exc(); flush; os._exit(3)`. The scripts that died silently were exactly the ones
without that guard, so an exception after the app started turned into "rc=0, no traceback, log ends, no artifact".
Every script that closes the app in a `finally` now carries the guard, and `scripts/tests/test_app_close_guard.py`
enforces it: a new Kit entry point cannot be written without it.

**Failure 1 — a segfault inside Kit's startup, before any of our code runs.** The process dies with exit code 139 and
a breakpad block in the log. The backtrace of the crashing thread is

```
__sigaction / pthread_join / libscipy_openblas64_!blas_thread_shutdown_ / __register_atfork / __libc_fork
/ libomni.platforminfo.plugin.so ...
```

i.e. Kit's platform-info plugin **forks** to collect host information, and the child runs OpenBLAS's `atfork` handler,
which tries to shut down a thread pool that does not exist in the child. This is the classic "fork after BLAS threads
were created" crash. It is a race: the same command line succeeds on the next attempt (measured: 2 of 3 identical
launches survived on `n3-L40x1-bigroot`).

Why it looked like "the policy path": the log stops before the script's first print, so nothing distinguishes it from
a policy crash. That is why every job now prints a flushed stage line (below).

**Failure 2 — the job was still loading the scene when the outer cap killed it.** The house build (169 MB scan proxy,
PhysX mesh cooking, height scanner) takes minutes on this host, and a killed child prints nothing either. Exit code
137 (SIGKILL) with a log that ends on a Kit warning is the signature.

### The fix

1. `scripts/smoke_policy_path.py` is now the **first job on every VM**: it is the `smokepath` job in
   `scripts/host/s14_jobs.sh` and the first entry of `scripts/host/s15_queue.sh`'s job list, whose expected artifacts
   (`smoke/adapted/smoke.json`, `smoke/ppo/smoke.json`, `smoke/flat/smoke.json`) the queue checks before it runs
   anything else. It: launch Kit, build the deployment env, load one
   policy, step 50 times, then step it while it moves, printing one flushed line per stage with wall clock, RSS and GPU
   memory, with `faulthandler` on and a stack dump registered for SIGTERM/SIGINT. It writes `smoke.json` (verdict +
   per-stage records) so a queue judges it by artifact. `--stop-after`, `--no-lidar` and `--app-style` bisect one
   component at a time between the tour path and a failing job.
2. Long jobs must run under a launcher that **retries a launch crash** (`scripts/host/kit_retry.sh`) and print a
   flushed progress line at least every 30 s, so a stall and a crash are distinguishable from the log alone.
3. Never judge a job by exit code alone: Isaac exits 0 with an empty output directory, and a killed child exits 137
   with a log that looks like a normal stop. The verdict comes from the artifact.

### Layout of a job that leaves nothing behind

A record of the check: the three session-16 pick-and-place attempts' logs (`s16/c/data/pickplace/attempt_*/run.log`)
end at 93 lines, on Kit's `[INFO] Using Python:` line after the platform-info table — the same place a *healthy* run
prints nothing for the next two to four minutes. Nothing was wrong with the log; there was simply nothing in it that a
healthy slow run does not also print.

## What I got wrong in session 17 (kept, so it is not repeated)

* **"The policy saturates at 0.20 m/s in the house."** Wrong. The cells started 1.2 m from a wall, drove into it and
  stood there; net displacement over 6 s then reports the distance to the wall. The per-second trace shows 0.48/0.56/
  0.83 m in the first second (96/94/83 % tracking). **Read a speed cell per second, and put the start on a known free
  line** (`planning/occupancy.py`'s grid gives the longest free run: 8.4 m at y=-0.85 here).
* **"The launch segfault is the session-16 root cause."** Only one of the causes, and the s16 pick-and-place logs have
  no crash block at all. The dominant cause was the camera pipeline being enabled (450 s+ build), and the reason the
  deaths left nothing behind is `close()` exiting 0.
* **"The job exited 0, so it worked."** Twice this session a green exit was a lie: `SimulationApp.close()` exits 0
  and eats the traceback (every unguarded Kit entry point), and `diag_job`/the queue counted those as done — including
  a run whose env build failed on a missing robot USD. A job's verdict comes from its artifact; exit 0 with no
  artifact is a failure.
* **A short A/B on launch crashes (n=8) is enough to state a rate, not to prove a mechanism.** The mechanism came from
  the backtrace plus the diff against the tour's launcher.

## Session 17: the leg in the wall (item 2) and the sweep/stop numbers (items 5, 6)

**Leg in the wall.** At 00:08.8 of the gait clip (t=8.8 s of route r3, clip time = sim time) the per-link audit at
full rate over 251 frames measures **2 mm** into the collided wall triangles — no leg is inside a physics wall. The
overlap the camera shows is with a **drawn mesh that has no collider**: `is_wall_structure_mesh` only matches paths
containing `wall` or jamb/frame/casing/threshold, and the house draws its wall surfaces as `.../Base/other/..._shell_`
meshes, which the rule ignores. Before changing the collider rule, note that the collided wall and its molding *are*
2 mm away, so the physics is intact; making the drawn shell collidable is the fix that would make the picture match the
physics.

**Follower stops — verified in the simulator, not just the harness (r1).** Session 16 on r1: 3/4 stops, 60 s cap, 16
stops. With `route_stops.py`: **4/4, 54.0 s, 9 stops**, no fall, final distances 5-8 cm. The planner's own notes show
the mechanism in the simulator ("1 shallow corner stop(s) turned into drive-throughs; kept none", "7 ... kept
[('turn too large', 3)]"), so the harness prediction transferred. Why it is not <= 6 stops is in the next paragraph.

**Follower stops.** Every commanded stop on the s16 routes was a route pose with `stop_here`: the lattice marks one at
every heading-bin change, and a one-bin change is 22.5 deg. `planning/global_planner/core/route_stops.py` clears
`stop_here` on shallow corners (25 deg tight, 60 deg roomy, never on door poses or goals) and never moves a pose:
18-19 -> 8-9 stops per route, 62 -> 53 s, still 4/4, wall contact unchanged. Force-merging every corner collides
(34-71 contact ticks), so the remaining 4-5 corner stops are real 45-67 deg turns in 0.42 m clearance.

**GRScenes household assets are scenery, not manipulable objects.** `scripts/host/scene_asset_report.py` (pure pxr, no
Kit) counted **187** graspable-sized meshes (2-16 cm at table height) in the house: **0 with a collision API, 0 with a
rigid body, 0 with a mass, 0 with friction, 0 articulated**. Kitchen components included. So the Lightwheel/Arena
kitchens are genuinely needed for Phase 2, and "add physics with a small script" is not a small script — it is 187
objects each needing a collider, a mass, a friction pair and joints for the drawers/doors.

**Speed cells.** Measure a speed cell by the first second, not by net displacement over the whole cell: at the s16
start pose there is 1.2 m of free floor, so a 6-second cell stops after 1.3 s and the 6-second average reports the
distance to the wall (0.20 m/s for every policy and every command — that is what fooled me before the per-second trace
was checked). Per second, the adapted policy tracks 96/94/89/83 % at 0.5/0.6/0.8/1.0 m/s.

## Session 17: the pick-and-place controller (Kevin asked which kind of IK it is)

`scripts/scene_arm_grasp.py` uses **differential IK**, not classical/analytic IK:
`planning.skills.differential_ik` is a damped-least-squares iterative solver on a **numeric** Jacobian (finite
differences, damping 0.05, step limit 0.12 rad, 200 iterations, 5 mm tolerance) — the Levenberg-Marquardt form
`dq = Jᵀ (J Jᵀ + λ²I)⁻¹ (−e)`.

It is differential IK applied to a **3-DoF position-only model** of the arm (`ArmModel`: pan, lift, elbow; the ARX5
wrist joints are held at zero), not to the full 6-DoF chain, and it does not solve orientation. So the honest label is
"scripted differential IK on a 3-DoF abstraction", and the arm's motion is scripted, not learned.

## Session 17 D: a systemd --user unit dies when the last SSH session closes unless linger is on

The queue was launched with `systemd-run --user --unit s17d-queue` from an SSH command. Sixteen seconds later the
journal showed `Stopping s17d-queue.service` with nothing else running: the user manager was torn down when that SSH
session ended, taking the unit with it, because `Linger=no` for `ubuntu`. `sudo loginctl enable-linger ubuntu` fixes it
(`Linger=yes`), and then the same `systemd-run` line survives disconnects. **Any detached job on these VMs must either
run under `sudo systemd-run --system` or start with linger enabled** — otherwise it looks like the job "crashed" when
nothing was wrong with it. This is the third "silent death" of the session, and like the other two it was the harness,
not the code.

## Session 17 D: four bring-up gaps, all of them "the file exists but the job cannot see it"

Starting a job on a fresh VM failed four times for four different reasons, each costing a run and a restart:

1. `scan_proxy.usd` missing — the height scanner's ray-cast target is built on the pod, not fetched:
   `CERBERUS_ON_POD=1 ... scripts/build_scan_proxy.py --scene grscenes:ID --floor-z 0.0` (without `--floor-z` it wants
   an occupancy grid and refuses).
2. `height_floor.usd` missing — the same for `build_floor_proxy.py`, and the same `--floor-z 0.0`.
3. `data/assets/go2_arx5/go2_arx5.usd` missing — `data/assets/` is git-ignored, so a fresh clone has no robot. 82 MB,
   `rsync` it.
4. `JEPLO ONNX file missing: .../adapted_onnx` — the directory was there with both ONNX files. The bug was the path:
   the queue passed the HOST path (`/home/ubuntu/cerberus-data/...`) inside `docker run`, where the same data lives at
   `/workspace/cerberus-data/...`, so `path.is_dir()` was False and the backend looked for a file with that name.

`scripts/host/s17d_queue.sh` now does 1-2 automatically and uses container paths throughout; add 3 to the bring-up.

## Session 17 D: a /32 SSH rule plus a changing laptop IP blinds the run

The VM's security rule is baked in at creation (`security_rules` in the create payload). When the laptop's public IP
changed mid-run (twice: .71.86 -> .67.246), every SSH connection timed out and there is **no documented API endpoint to
add a rule afterwards** — `PUT`/`POST` to `/core/virtual-machines/<id>/security-rules` returns 404, and the VM object
exposes the rules read-only. The queue kept running on the VM, but verification stopped, and the only recovery is to
delete and recreate the VM. For unattended runs, put the SSH rule on a wider prefix when the security posture allows it,
or expect an IP change to end the session's ability to observe.

## Session 17 D: measured results, one place

**The silent policy death was a dict.** `observation_manager.compute()` returns a group dict (sometimes with a term dict
inside); `s14_ppo_diag.py` called `.clone()` on it and died on the dump's first observation, and `close()` exits 0 before
re-raising so nothing was printed. Fixed with `common/cerberus_eval/observations.flatten_observation()` (declared term
order by name, six tests) and a guard that prints `FAILED: <exc>` plus a traceback. The dump then ran: width 235, command
by value at `obs[9]`, `fresh_vs_cached_max_abs = 0.0`, clipped share 0.0, **1.501 m in 4.0 s (0.375 m/s of a 0.5 command)**.

**PPO deployment vs training, same actor, same command, 20 s**: **1.245 m in the house vs 10.70 m on flat** (89 % of
0.6 m/s for twenty seconds; per-second 0.44 0.56 0.55 0.57 0.52 … 0.51). The house run stops where the wall is, so
"PPO baseline, deployment limited" is not supported — the policy, the command path and the spec are all clean.

**Speed ceiling**: adapted JEPLO **0.573 m/s on flat (95 % of 0.6)** for twenty seconds; the house start pose (-3.75,
0.73) has 1.2 m of floor before a wall, which is what every lower number in earlier sessions actually measured.

**Scene assets**: 187 graspable-size household meshes, **0 collision APIs, 0 rigid bodies, 0 masses, 0 frictions,
0 joints, 0 articulations**. `scripts/host/add_physics_to_scene.py` gives a render mesh real physics (verified on a USD
stage: collision/rigid body/mass/friction 0 -> 1, mass honoured), but hinge axes for drawers and doors cannot be invented
— that is why articulated kitchens need Arena/Lightwheel.

**Pick-and-place: not run.** Four faults were found and fixed on the way to creating the prop (`RigidObjectCfg` is in
`isaaclab.assets`; this build has no `sim_utils` name — the cfg classes are split across `isaaclab.sim` and
`isaaclab.sim.spawners.{shapes,materials}`; `PreviewSurfaceCfg` takes no `friction`; the rsl-rl policy needs the raw
observation, not the flattened tensor), and the fifth was PhysX refusing a rigid body created after the sim was running,
now addressed by `build_loco_env(extra_objects=...)` placing the config on the scene before `gym.make`. Ten attempts, the
success rate, the failure causes and the HUD clip have **no numbers yet** — the run needs one VM.

**Rotation protocol** is `s16_rotation_drift.py`'s (drift per revolution of travelled yaw, `--revs 10 --settle 60
--seed 0`), identical to session 16's 0.160 m/rev cell, so a difference would be a reproducibility finding; the JEPLO-slow
cells and the slow house tour did not run.

**Cost**: ~10.6 USD of 14, five VMs created and all five deleted and verified gone; ~1.5 USD of it went on a wrong
keypair, a /32 SSH rule that a changing laptop IP invalidated, and one blind run.
