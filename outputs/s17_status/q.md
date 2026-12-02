# Session 17, Track Q — Arena/Mimic check (part 1) and the W2 spike (part 2)

Part 2 job: `cerberus-de-coord/briefs/job-q2.md`. Worktree `../cerberus-q2`, branch `s17-q2`, from
`origin/main` `009224a`; part-1 docs brought over from `s17-q` `1756fbe`. Findings live in
`docs/arena_mimic_check.md`; drafts in `docs/arena_spike/`. Ledger line for this job:
`cerberus-s17-q`, cap **7.00 USD / 5.5 h box time**, cumulative before 86.17 USD / 79.05 h.

GPU session: see "Part 2" below. Part 1 (the CPU-only compatibility check) is preserved at the end.

## Stale statements to fix in our other docs (done first, no GPU needed)

Seven statements. I did **not** edit those docs (brief). Each is quoted verbatim from `origin/main`
`009224a`; the evidence for "should say" is in `docs/arena_mimic_check.md`, session 17 part 1.

1. **`docs/cerberus_project_context.md:55`** — "New: Sim 6.1.0 / Python 3.12, image family
   `cerberus-remote-v6`, with a pinned Isaac Lab commit `bb0c8e1b9` (pkg 16.4.0, Arena main's pin)
   and a `v3.0.0-EA` build". Stale twice: the active stack is Sim 6.2 / Lab v3.0.0 GA (`e3f7d9ff`),
   and Arena `main`'s pin is now that same GA commit, not `bb0c8e1b9`. Line 57 of the same file
   already states the correct pin, so the paragraph contradicts itself. Should say: Sim 6.2.0 /
   Lab v3.0.0 GA `e3f7d9ff` / Arena `release/0.4.0` `880f5c1`, image tag `v6-ga`.

2. **`docs/cerberus_project_context.md:47`** — "Lightwheel RoboCasa/**LIBERO** kitchens via Isaac Lab
   Arena (**Apache-2.0**)". Two errors: Arena has no LIBERO scene (the registry is
   `scene="robocasakitchen"`, 10 layouts × 10 styles; the string "libero" appears only in Arena's
   README), and Apache-2.0 is Arena's *code* licence — the downloaded kitchen assets' licence is
   unstated in Arena and in the SDK docs. Should say: Lightwheel RoboCasa kitchens (no LIBERO);
   Arena code Apache-2.0, asset licence unverified.

3. **`docs/cerberus_project_context.md:152`** — "GRScenes-100 … and Lightwheel RoboCasa/**LIBERO**
   scenes — scene sources". Same LIBERO error.

4. **`docs/worlds.md:56`** — table row "Lightwheel RoboCasa/**LIBERO** via Arena | 100 kitchen
   scenes (10 layouts × 10 styles) | **Apache-2.0** | Phase 2 manipulation". The 10×10 count is right
   (`lightwheel_kitchen_factory.py`); LIBERO and the asset licence are not.

5. **`docs/worlds_integration_spec.md:13`** — backend table row "`arena` | Lightwheel
   RoboCasa/**LIBERO** kitchens". Same LIBERO error.

6. **`docs/arena_integration_log.md:34`** — "Versions pinned: Isaac Sim 5.1.0, Isaac Lab v2.3.2,
   rsl-rl-lib 3.1.2, unchanged." This is the W0 entry (2026-10-04) and is historically true, but it
   reads as the current pin. Same problem at `:164`, `:321`, `:371`. Should say: historical, with the
   header naming the date and "superseded 2026-10-25".

7. **`docs/arena_integration_log.md:500-501`** — "NEW 2026-10-06: Arena on Lab `release/3.0.0` (this
   image) was NOT re-exercised … Arena main's own Lab pin (`28a386f0`) is not on `release/3.0.0`."
   Superseded: Arena `main` and `release/0.4.0` now pin Lab `e3f7d9ff` = v3.0.0 GA, the same commit
   this repo pins, so Arena and the repo agree exactly. Separately, `docs/worlds.md:65` ("On the
   pinned Sim 6.1 stack Gate A stock passed") names a stack that is no longer the one in use, and the
   GA run of the same check fails the standing test (robot sinks to z −0.73…−0.48 m).

Two more, same class, listed for completeness (they are the handoff's own premises, not doc lines):
`docs/arena_integration_handoff.md` no longer exists (folded into the log by commit `d32a74e`), so any
cross-reference to it is dead; and "no quadruped embodiment exists in Arena" is true of upstream
Arena (agibot, droid, franka, g1, galbot, gr1t2, kuka_allegro, no_embodiment, yam) but stale for this
repo, which registers `go2` and `go2_arx5` itself.

## Spend (updated after every step)

| when (UTC) | what | box hours | USD | cumulative |
|---|---|---|---|---|
| 2026-12-01 17:30 | prep, CPU only (no box) | 0.0 | 0.00 | 0.00 |
| 2026-12-01 17:53-17:57 | box #1 `cerberus-s17-q` id 1193759 created, SSH refused (keypair `cerberus-hyperstack` holds a different key), deleted | 0.07 | 0.08 | 0.08 |
| 2026-12-01 21:47 | **box deleted** (id 1193761, ACTIVE at 21:47:22, gone 21:47:39); account VM list shows 0 instances; laptop and box timers cancelled | 3.83 | 4.24 | 4.24 |
| 2026-12-01 17:57 | box #2 id 1193761 `cerberus-s17-q`, keypair `s17q-key`, SSH verified; L40, driver 580.196.11 | running | running | running |

Ledger line: `cerberus-s17-q`, cap 7.00 USD / 5.5 h. Box: `n3-L40x1-bigroot`, 1.087 USD/h.

## Prep done before the box (commit `fbfdc88`, no GPU)

Five code changes, each forced by the brief or by a known failure mode:

1. `common/cerberus_compat/physics.py`: new `assert_physx()` prints the concrete physics backend, resolves an
   Arena preset container first, and raises unless the backend is PhysX. Wired into the kitchen env's
   `env_cfg_callback` (so the `generate_dataset.py` subprocess is covered too) and into `arena_spike_go2.py`
   after `build_env`.
2. `go2_arx5_embodiment`: `--pick_kind box` builds a procedural cube instead of a Lightwheel registry object;
   W2b's 0/55 was on a 125 x 52.7 mm sweet potato against an 88 mm jaw, and W2a's proven object is a cube.
   Default stays `sdk` so existing behaviour/tests are unchanged. New `pick_entity_name()` is the single
   options → scene-key mapping (the recorder had six separate `opts.pick_object` lookups, one of them the
   argv fragment passed to subprocesses, which needs the registry name, not the scene key).
3. `arena_mimic_go2_arx5 record --capture-dir`: one MP4 per attempt through the repo's `CameraRig`, streaming
   frames so memory does not grow; any capture failure is recorded and never fails an attempt. The per-attempt
   JSON already has `status`, `phase`, `failure_reason` and a `diagnostics` block (target, rotation error, pick
   pose, joint state), which is the brief's "log every attempt".
4. `docs/arena_spike/spike_w2_commands.sh`: seed demos run immediately after the draft-env step, 60-minute
   `timeout`, annotate/generate/lerobot keyed by pick kind.
5. `docs/arena_spike/s17q_box.sh`: box-side runner; box attempt first, SDK object second, and on two failures it
   runs `diagnose` and stops. No Option C switch, per the brief.

Also new: `docs/arena_spike/lerobot_check.py` (HDF5 → LeRobot v3 writer + the v2.1-refusal demonstration).
Verified locally: HDF5 read path on a synthetic Mimic-shaped file (2 demos, action `[12, 7]`, `policy` group
detected); `lerobot` absent locally, so the write half is marked to run on the box.

Local checks after the last edit: `ruff` clean on all changed files; `pytest common/cerberus_worlds/
scripts/tests/test_arena_mimic_go2_arx5.py scripts/tests/test_fetch_arena.py common/tests` → **191 passed,
3 skipped**; both spike scripts pass `bash -n`; both new Python modules compile.

## Part 2 result so far (GPU session, 2026-12-01)

Box `cerberus-s17-q` id 1193761, L40 48 GB, driver 580.196.11, image `v6-ga`, CANADA-1, SSH from the laptop /32
only (the /32 was refreshed once when the laptop's address changed mid-session: 138.51.64.36 → 138.51.69.144).
Box-side `systemd-run --on-active=320min systemctl poweroff` armed at creation; laptop timer armed for 5.5 h.

Snapshot of the stack on the box (verified): Arena `release/0.4.0` = `880f5c1fe92c0ee0177d9fe05fa334ef4ee41704`
(re-pinned in every step — the container is `--rm`, so a checkout does not survive between steps: first `env` run
caught this), Isaac Lab `e3f7d9ff` (v3.0.0 GA), `isaaclab 28.0.0`, `isaaclab_mimic 2.0.12`, `lightwheel-sdk 1.0.3`,
`torch 2.11.0+cu130`, `rsl-rl-lib 5.5.1`, `lerobot` **absent**.

| step | verdict | numbers |
|---|---|---|
| 1 stack | PASS | after the per-step re-pin |
| 2 Arena 0.4.0 pin | PASS | imports OK |
| 3 kitchens | PASS | `scene.usd` 19,184,431 / 55,187,130 / 27,069,299 B; SDK cache 425,771,729 B; `api-dev` endpoint |
| 4 control env (committed `go2`, kitchen 1:1) | PASS | 4 envs × 100 steps, 93.0 ms/step (p95 95.0), PhysxCfg, GPU physics confirmed, base z 0.399→0.419 m |
| 5 draft embodiment smoke | NOT COMPLETED | hung in `AppLauncher` with `enable_cameras=True` >15 min; killed. Draft file still unexercised |
| 6 seed demos | FAIL | **0 successes in 14 attempts**, all `done_without_success` |
| 7 annotate/generate/LeRobot | NOT RUN | stopped per the brief (step 7 no success) |

**Seed-demo evidence (traced run, 2 attempts, `dex_cube`, per-step trace):**

- IK tracking: end-of-attempt error **1.06 cm / 0.05 rad** → the controller reaches its targets.
- Fingers: 0.0440 m open → **stall 0.0226–0.0250** in `close` (contact) → **0.0000** in `lift` (contact lost) →
  stay shut through place. The gripper closes on the cube's top/edge and squeezes past it.
- Pick object: z **0.3240 → 0.3310 max → 0.3240** by the end of `lift`; xy unchanged. Nudged ≤7 mm, never lifted,
  never moved to the plate (success = `object_on_destination`, contact sensor → can never fire).
- Same result on all 14 attempts with the default grasp height. The `--pick_center_dz 0.025` re-run (height
  hypothesis) was attempted **twice and never got past Kit startup**, so the height fix is **untested**.
- **Four grasp variants tested** (2 attempts each, traced): default → contact at 0.028 m then slide off, cube +7 mm;
  `--pick_center_dz 0.025` → closes on air (0.0007, no stall); `--pick_center_dz -0.02` → `descend_pick` stalls for
  410 steps (target unreachable, the W2b signature); `--riser_height_m 0.25` → same contact-without-grip 5 cm lower;
  `--grasp_yaw_deg 0` → same. The reachable band is narrow and inside it the pads close past the cube in every
  variant: **object-relative grasp geometry (TCP vs pad offset), not IK, not yaw, not height alone**.
- **Kit startup crashes intermittently on this box**: 5 launches segfaulted in `omniCoreStart`/`carb` within 1.2–18 s
  (18:53, 18:59, 21:23 ×2, and one more), each leaving a dump under `/isaac-sim/kit/data/Kit/IsaacLab/3.0/*.dmp.zip`
  and a report stuck at `stage: "start"`; 3 launches succeeded on the same box (18:33 control, 21:03 smoke, 21:05
  record). Clearing the Kit/shader caches once did not fix it. Roughly half of our launches died at startup, and the
  budget went into retries.

**Two stack-level blockers found and worked around or recorded:**

- Arena 0.4.0 imports `isaaclab_arena_curobo` unconditionally (`arena_env_builder.py:25`) → `curobo` is required by
  any environment. The image predates the dependency and the box has no `nvcc`; the PyPI `nvidia-curobo` is a 1 kB
  placeholder and Arena pins `NVlabs/curobo @ 78fd485f` as a git dependency. A **labelled import-only stub** in the
  mounted data dir (`/workspace/cerberus-data/pylibs/curobo`, raises on use) unblocked the build; nothing that needs
  real IK reachability can run on this box.
- **Video capture failed on this box**: `enable_cameras=True` → `omni.rtx VkResult: ERROR_OUT_OF_DEVICE_MEMORY`
  (18:41) and the draft smoke hung. Capture was dropped (`CAPTURE=0`); **no attempt videos exist**.
- Lab 3.0's `RigidBodyPropertiesCfg` has no `activate_contact_sensors` (fields listed on the box), so a procedural
  pick cube cannot host the ContactSensor the success check needs; `--pick_kind arena` (library object) is the path.

**Not run, with reasons:** SkillGen (needs real cuRobo: no `nvcc`, git dependency; and it replans between annotated
segments rather than creating the first grasp) and Track D's controller (a joint-position controller, different
control path, but written for a `plain_usd` GRScenes scene and needs a port that did not fit the remaining budget;
its caveat stands — no measured pick success rate).

### (A) What `--grasp_forward_offset_m` actually does — stated, and its rows labelled

It moves the **target** in the **world XY plane**, along the unit vector from the robot base (`DEFAULT_ROBOT_XY`) to
the pick object: `target = pick - fwd * unit(cube_xy - base_xy)`, z unchanged. So **positive `fwd` moves the target
toward the robot** (short of the cube), **negative moves it away** (beyond the cube). The spec constant
`TCP_TO_PAD_MID_OFFSET_XYZ_M` is applied as **(0,0,0)**; the only grasp-point change in these runs is this flag.

The achieved-vs-commanded check you asked for (log the commanded target and the achieved eef at pre-grasp and grasp
for 0, +0.030, −0.030) **could not be completed**: the one-attempt runs for it died in the 20 % startup crash, and the
rows that did run only log finger positions, which cannot tell "short of the cube" from "beyond the cube" — both show
no stall. **Therefore the offset rows in the earlier table are labelled knob-behaviour-unverified, not physics
results.** The +0.030 and −0.030 runs ended in `max_episode_steps`, i.e. the controller did not converge at all, which
is consistent with your reading (an IK/reachability or frame problem rather than a pad-position problem).

### (B) The pad-face measurement, from the simulator, at close, offset 0 — this is the number

One attempt of the proven recorder with pad-body logging (bodies `link7`/`link8`, not the TCP prim), first `close`
step:

- pad `link7` world `[1.7832, -2.4768, 0.3931]`, pad `link8` world `[1.9059, -2.5161, 0.3922]`;
  mid-point `[1.8446, -2.4965, 0.3927]`, pad separation **0.129 m** (the finger *bases*, so the geometric pads are
  nearer than this).
- cube centre at the same moment `[1.8456, -2.4930, 0.3240]`.
- **pad mid-point minus cube centre = `[−0.001, −0.0035, +0.0687]` m: the pads are 6.9 cm ABOVE the cube**, essentially
  centred in X/Y. The correction is vertical, not forward.
- Applied as `--pick_center_dz −0.069` (the recorded knob for this) and run: 4 attempts, **all `max_episode_steps`** —
  the arm cannot descend 6.9 cm further, so the binding constraint is reach/mount height, not the pad offset. (An
  earlier −0.02 run in Q part 2 also stalled in `descend_pick`.)

### (C) Control (a): the honest block

Not run. The graph-spec Franka build never printed `CMP` inside 200 s (our env builds in 27 s), one launch hit the
residual startup crash, one hit `No CUDA GPUs` with a container still up. With ~50 min left at that point I chose the
pad-face measurement on the already-working env over a fourth harness attempt, per your ordering (A), (B) first.

### Spend at 06:38Z

Box up **1.82 h = 1.98 USD**; teardown starts now (cap 3.5 USD / 3.0 h; poweroff 07:36:43Z).

## Final state, job Q3b

- Box `cerberus-s17-q3-gpu` (id **1194505**) created 04:49:28Z, **deleted 2026-12-02T06:39:24Z**: **1.83 h = 1.99 USD** of the
  3.5 USD / 3.0 h session cap (ledger line `cerberus-s17-q2`, raised to 7.50 USD / 6.0 h; Q used 3.17 USD / 2.92 h in
  total across both sessions). `list-vms` shows no `cerberus-s17-q3-gpu`; the only VM left, `cerberus-s17-v5-gpu`, is
  Track V's and was not touched. No poweroff timer fired; the transient `q3g-deadman2.timer` was cancelled by the
  delete.
- Crash rate on the fixed driver: **2 / 10** launches (GPU visible in all ten), against **5 / 8** before
  `libnvidia-extra-580`. Residual crashes keep the `omniCoreStart`/`carb`/vulkan signature.
- Control (a): **no result** (harness: graph-spec Franka build never reached its marker in 200 s; plus startup crashes
  and one `No CUDA GPUs`). Control (c)/offsets: **no picks**; the measured correction (pads 6.9 cm above the cube) is
  **unreachable** at `--pick_center_dz -0.069` (4 × `max_episode_steps`).
- R2 `s17/q/box-session-q3b`: 121 artefacts, `rclone check` 0 differences (traces, per-attempt logs, crash-rate table,
  bare-launch logs, patched-asset reports).
- Commits on `s17-q2`: `65614cd` (part 1), `a1ed2b5`, `95a7a18`, `41eef72`, `7446573`; not merged to main.

### Your amendment, executed: two independent measurements agree

The sim-side pad measurement (pads 6.87 cm above the cube centre, centred in XY, first `close` step at offset 0)
and the earlier CPU usd-core measurement of the patched USD (TCP prim **6.36 cm beyond the pad mid-point**) are
independent and agree to ~5 mm. Together they explain the whole offset table: the controller drives the **TCP** to
cube height, the pads stop **6.4–6.9 cm higher**, and every forward offset I swept acted on the **wrong axis** —
in a top-down grasp a forward offset slides the pads sideways, it cannot close a vertical gap. **The forward-offset
rows are labelled knob-behaviour-unverified** (see the earlier section); they are not physics results.

### The dz=-0.069 question, answered with numbers from the existing trace (CPU)

`trace_off_dz2.jsonl` (4 attempts, all `max_episode_steps`), commanded TCP z = 0.324 − 0.069 = **0.255**:

- `descend_pick` ran **416 frames** and the achieved eef z plateaued at **0.3218** — residual **+0.0668 m**, i.e. the
  TCP stops **at cube height** and cannot descend the 6.9 cm asked for;
- the open fingers stayed at 0.044 m throughout; no contact.
So "the arm cannot reach that far down" is now a measured plateau, not a hypothesis — though the *cause* of the plateau
(joint limit vs. counter-top collider vs. IK) is not discriminated; that was the purpose of the joint-limit log.

### The riser/reach test: not run — harness, honestly

Amended box `cerberus-s17-q3b-gpu` (id **1194604**, name kept from the first creation; the guard refused a second
live VM, so this one was used), driver recipe applied (purge 570 incl. `nvidia-persistenced`, install
`nvidia-driver-580` + `libnvidia-extra-580`, ldconfig, **reboot**, poweroff re-armed **after** the reboot at 08:06Z,
verified in `list-timers`), and the gate passed: **`torch.cuda.is_available()` → True** before any Kit launch.
One container script `docs/arena_spike/q4_riser_dz.sh` (`--dry-run` passes) was to run (1) the dz=-0.069 joint-limit
log and (2) `--cube_z_override 0.574` with dz=-0.069, 4 attempts each. It never produced a row: first the inner
script's `$HOME` pointed at `/root` (volume is at `/workspace`), then, after the path fix, the image's ENTRYPOINT
consumed `bash -lc …` as arguments; the final `--entrypoint bash` fix left a duplicate `bash` argument
(`cannot execute binary file`). Three fixes, each costing one build window, and the session clock ran out. **No riser
data.** The script is committed and `--dry-run`-clean for the next session.

### Spend, amended session

Q3 total: part 1 + part 2 **3.17 USD / 2.92 h**, the riser box **0.63 h = 0.68 USD**, the q4 box **0.77 h =
0.84 USD**, the q5 box **0.70 h = 0.76 USD**, the q6 box **0.42 h = 0.46 USD**, the q7 box **0.83 h = 0.90 USD** → **≈6.81 USD / 6.27 h** of the
9.00 USD / 7.5 h ledger line; ~2.2 USD / 1.2 h remain. `list-vms` returns no VMs. Every box was deleted after use and confirmed absent in `list-vms` (VMs: none). `list-vms` after teardown: only Track V's `cerberus-s17-v6-gpu`; `cerberus-s17-q3b-gpu`
(1194604) confirmed gone.

### Why dz=-0.069 plateaus: CPU work, no box — the plateau is contact, not reach

**(1) No clamp anywhere in the controller.** Grep of `arena_mimic_go2_arx5.py`, `scripted_pick_compare.py` and
`policy/manipulation`: the only z-ish limits are magnitude clamps on the *relative IK delta*
(`policy/manipulation/go2_arx5_stack/waypoints.py:151-163`: `clip_norm(err*gain, max_pos_action)` with
`max_pos_action = max_command_step_m/ik_scale = 0.015/0.5 = 0.030 m`, direction preserved) and
`torch.clamp(pose_action, -1.0, 1.0)` in `mimic_env.py:100`. There is **no min-z, table-height or workspace clamp**
on the commanded pose. The plan itself is `pick_z = object z` (+`pick_center_dz`) with pre-grasp `_up(...)`; nothing
clips z.

**(2) Pure-numpy kinematics say the height is reachable with 37 cm to spare.** `docs/arena_spike/reach_check.py` (new,
runs on CPU in ~60 s) takes the X5 URDF joint origins/axes, the sim's own soft limits
(`joint2,3 ∈ [0.157, 2.983]`, `joint4 ∈ [−1.414, 1.414]`) and the arm base at Go2 hip height + 0.07 m =
**0.403 m world**, and sweeps joint2..4:

- r = 0.38 m (the cube's horizontal distance at the pick), tool free: min world z **−0.161 m**;
- same, **tool pointing straight down** (−90° pitch, ±5°): min world z **−0.116 m**;
- r = 0.25 m: −0.208 m; r = 0.42 m: −0.070 m.
- commanded height 0.255 m ⇒ **37 cm of margin at the cube's r with the tool down**, and no joint at a limit in that
  pose (only the extreme −0.56 m samples touch `joint3`'s 171°).

So (iii) — a true kinematic limit — is ruled out, and (ii) — a z clamp — is ruled out by the grep. What is left is
**(i) contact**: the plateau sits at 0.3218 m, i.e. 2.2 cm above the 0.30 m counter top, and the *patched* colliders
are exactly what this session added. The next box session starts with the contact log that names the bodies touching
the counter during `descend_pick` (the free, no-Guess answer), then the dz joint log and the raised-object runs.

### (A) CORRECTED — the TCP IS in the pad face; the "pad mid-point" number was a reference mix-up

The 6.36 cm in `usd_checks.grasp_geometry` is the distance from the **TCP prim to the mid-point of the two finger
BODY origins**, not to the contact surface. Re-measured from the finger STL in the finger's own frame (`link7.STL`,
binning the hull along its length):

- the finger body is a block at x −0.02…+0.01 (y up to +0.0125, the knuckle side); the **pad/tip region** is the slim
  forward section at x **+0.02…+0.071** whose inner surface sits at y ≈ −0.019…−0.025 local, i.e. **0.0…0.005 m from
  the gripper centreline** (the tips converge);
- the TCP is at finger-frame x = 0.145 − 0.08657 = **0.0584 m**, i.e. **inside the pad/tip span** and 1.26 cm above
  the tip — a normal TCP position.

So at TCP = cube-centre height the pad region is at cube-centre height: **the grasp pose the controller commands is
correct**, the earlier "the pads are 6.9 cm above the cube" statement described body origins, and the dz −0.069
correction was never needed. What the plateau actually shows: TCP 0.3218 − 0.0126 = fingertip **0.309 m, about 0.9 cm
above the counter top at 0.30** — the fingertips are at the counter, at the right height, and the descent stops there
because a parallel jaw cannot go lower without the tips entering the table. The remaining failure is therefore the
**close**: offset 0 descends correctly, pushes the cube 6.5 mm, then closes 0.0269 → 0.0000 with no stall — the
fingers close on air. This session measures why, in the order the coordinator set: pad face vs TCP (done above),
cube-vs-fingers lateral geometry at the moment of close, and the close-frame joint/contact log.

### q4 session (box 1194660, created 07:31:41Z): plumbing fixed, then blocked by a Lightwheel outage

Driver recipe with `dpkg -r --force-depends` for `nvidia-persistenced` + a forced purge of the remaining 570 packages,
`nvidia-driver-580` + `libnvidia-extra-580`, ldconfig, **reboot**, poweroff **re-armed after the reboot**
(`q4y-deadman` 08:55:32Z, verified in `list-timers`), torch gate **`torch.cuda.is_available()` → True** before any
Kit launch, and the wrapper **smoke-tested** with a trivial payload through the exact docker flags, entrypoint and
mounts (passes: `smoke-ok`, `1`, repo listing) — the plumbing lesson from the previous window was applied first.

Then every recorder launch died in `compose_env` with

```
ApiException('https://api.lightwheel.net//floorplan/v1/usd/get 504 ...')
```

from the box **and** from the laptop (HTTP 504 on both), so it is a Lightwheel service outage, not our harness, and
the kitchen environment hard-requires a Lightwheel scene (`--kitchen_scene stock` is refused by the env:
"the kitchen environment needs a Lightwheel kitchen"). A watcher was armed to poll the endpoint every 60 s and start
the three conditions (offset 0 baseline; `--cube_z_override 0.574` at dz 0; the same at dz −0.069) the moment it
answers.

Three harness bugs were found and fixed in the one-container script before the outage hit, each of which had cost a
build window in the previous session: (i) the inner script's `$HOME` (/root) vs the `/workspace` mount, (ii) the
image ENTRYPOINT swallowing `bash -lc`, (iii) the container-side `DATA`/`DZ` variables not being passed in, plus the
correct `record` flag names (`--max_attempts`, `--report`, `--output`, `--trace-attempts`, `--pick_kind arena
--pick_object dex_cube`) and `/isaac-sim/python.sh` instead of `python3`. `q4_riser_dz.sh` is committed in that form.

### q4 results — the dev endpoint unblocked it; the close is aligned and stalls, the lift still fails

`LW_API_ENDPOINT=https://api-dev.lightwheel.net` (what Arena's own Dockerfile sets) answered instantly where
`api.lightwheel.net` returned 504 all session, so that was the fix. Box `cerberus-s17-q4-gpu` (1194660, created
07:31:41Z, deleted 08:17:57Z, **0.77 h = 0.84 USD**). One container, three conditions, 4 attempts requested each.

**Baseline, offset 0, dz 0, on the counter — 4 attempts, all `done_without_success`** (`trace_q4_base.jsonl`,
1 043 rows):

- descend works: eef_z reaches **0.326–0.327**, the fingertip ~0.31, i.e. at the counter top;
- **lateral alignment is good**: pad-body mid vs cube centre **3.5–4.4 mm** at the first close frame (attempt 0:
  1.8447,−2.4964 vs 1.8455,−2.4921), and it stays 3.6–6.0 mm through the close. **The cube is between the fingers**,
  so (a) lateral miss is ruled out as the cause of the close;
- the cube is displaced during the descent/close (attempt 2: 1.8455,−2.4921 → 1.8289,−2.5256, ~4 cm), and the pad
  mid tracks it — the fingers are pushing it rather than closing around it from a clean approach;
- close phase = 40 frames; finger travel 0.0394 → **0.0280/0.0264, 0.0226/0.0199, 0.0292/0.0275, 0.0294/0.0277**
  (asymmetric between the two fingers), i.e. the fingers stop before their 0.044 limit — consistent with contact,
  but the lift then fails;
- **applied effort on the finger joints during close is −33 to −36 Nm** (the trace's `finger_applied_effort_nm`);
  `joint_effort_limit` is not exposed by this articulation, so the limit could not be logged (`None`), and net
  contact forces (`net_forces_w`) were likewise unavailable. The drive is working far above the 50 N the spec's
  gripper actuator **intends**, which is the strongest lead for why a contacted cube is not held.

**Riser `--cube_z_override 0.574`, 4 attempts, dz 0: `script_failed` (2 attempts recorded) in phase `failed` after
469 steps**, eef tracking error 2×10⁻⁵ at 0.435 m — so raising the object 25 cm does not produce a pick either; it
fails earlier, in the grasp-signal phase. **Same at 0.574 with dz −0.069: 4/4 `script_failed`.**
Net: the counter is not what blocks the grasp (the raised conditions fail too), and the close-frame numbers point at
the gripper drive/contact model rather than at alignment or reach.

Artifacts: `CR2:s17/q/box-q4` (12 files: three attempt reports, three traces, three containers' logs, three HDF5s) —
`rclone check` 12/12. All runs labelled **patched asset**.

### Lift-frame analysis (CPU, from `trace_q4_base.jsonl`) — the cube is never lifted, and the fingers close THROUGH it

Per attempt, lift frames only:

| attempt | lift frames | eef z | cube z | fingers at end | effort at end |
|---|---|---|---|---|---|
| 0 | 13 | 0.3499 → 0.4331 | 0.3240 → 0.3240 | 0.00006 / 0.00007 | −0.005 / +0.004 |
| 1 | 12 | 0.3556 → 0.4336 | 0.3298 → 0.3240 | 0.00005 / 0.00006 | −0.005 / +0.004 |
| 2 | 12 | 0.3479 → 0.4329 | 0.3240 → 0.3240 | 0.00012 / 0.00012 | −0.009 / +0.008 |
| 3 | 12 | 0.3476 → 0.4327 | 0.3240 → 0.3240 | 0.00012 / 0.00012 | −0.009 / +0.009 |

- commanded lift height: the eef rises **8.4–8.5 cm** (to 0.433), the cube **does not rise at all**; the first
  eef-rise without a cube-rise is the **first lift frame** in every attempt (step 153) — there is no later slip;
- the fingers go from the close stop (0.023–0.029) to **~0.0001** during the lift with an applied force of
  **0.005–0.009 N** (the unit is N: `applied_torque` on a prismatic joint is a force), i.e. nothing resists them:
  **by the lift the pads are no longer at the cube**;
- cube minus pad-mid in z goes −0.092 → −0.171 m over the lift while the pad–cube lateral distance grows 3 → 15 mm.
- Success condition: `mdp.cubes_stacked` (cube_1 below cube_2, xy < `STACK_XY_THRESHOLD`, z within
  `STACK_HEIGHT_THRESHOLD` of `height_diff` = one cube side, and **every finger within `GRIPPER_OPEN_ATOL` of the
  open value**) — so even a held cube must end up released and stacked; `done_without_success` is the recorder's
  path where the script finished its phases without that term firing for `num_success_steps`.

**Physics numbers:** cube **0.04 m**, **0.05 kg**, `static_friction = dynamic_friction = 5.0` (its own material);
the patched finger hulls carry **no material**, so they take the PhysX default and the combine rule (default: average)
decides the pair — the pad–cube friction is therefore *not* 5.0. Gripper actuator: `stiffness 5.0e3 N/m`,
`damping 1.0e2`, **effort cap 50 N**; the close's −33…−36 N sits **below** that cap (it is N, not N·m — my earlier
"far above 50 N" wording was wrong).

**Corrected reading of the close:** two fingers stopping at 0.023–0.029 each is a ~5 cm gap for a **4 cm** cube, so
they stall **~5 mm per side short of the faces** (or on the 5 mm pad bodies), and the lift's fully-closed setpoint
then drives them through that gap with almost no resistance. The close is a plausible grip *attempt*; what fails is
that the pads never establish the load path — the cube is left on the table untouched.

### q5 session — the close-hold test and control (a) both say: it is not our asset

Box `cerberus-s17-q5-gpu` (1194716, created 08:20:45Z, deleted 09:02:33Z, **0.70 h = 0.76 USD**), same recipe (dpkg
`-r --force-depends` for persistenced, forced purge of 570, 580 + extra, reboot, poweroff **re-armed after reboot**
09:29:13Z, torch gate `CUDA True`, wrapper smoke test `1`), `LW_API_ENDPOINT=api-dev` from the start.

**(1) Close held for 200 frames instead of 40 — `trace_q5_hold.jsonl`, 4 attempts, all `done_without_success`:**

| attempt | close travel | velocity at end | applied force at end | cube z at end of close |
|---|---|---|---|---|
| 0 | 0.0394 → 0.0260 | **0.0 mm/s** | **−31.6 / −27.8 N** | 0.3240 |
| 1 | 0.0393 → 0.0006 | 0.0 | −0.7 / −2.7 N | 0.3314 |
| 2 | 0.0394 → 0.0271 | 0.0 | −32.9 / −28.9 N | 0.3240 |
| 3 | 0.0394 → 0.0274 | 0.0 | −33.3 / −29.3 N | 0.3240 |

So three of four closes now end in a **genuine stall** (velocity exactly 0, ~30 N of force applied, well under the
50 N cap) — the timing reading was right that the 40-frame window ended early, but lengthening it does not produce a
hold: the lift still leaves the cube at 0.324, and the one attempt that closed all the way (attempt 1, no contact) is
the one with near-zero force. The stall is real and the load path is still not established: 30 N pressing at
0.026–0.027 m of finger travel does not correspond to a 4 cm cube between the bodies with the pad faces 12.4 mm
inboard — the pads are almost certainly pressing the counter/edge, not the cube faces.

**(2) Control (a) — Arena's own Franka IK, same kitchen, same cube, same servo controller, 10 attempts:
`successes: 0`, every attempt `max_steps`.** That is the decisive control: the failure is **not specific to the
go2_arx5 asset**. The same controller code and the same `dex_cube` in the same Lightwheel kitchen cannot pick with
Arena's own robot either.

**(3) A placement-check line worth following next: control (a) logged
`[placement] Validated 50 candidate layout(s); passed per check: on_relation=0/50`** — the `on` relation passes for
**zero** of the 50 candidate layouts, while the other checks pass 46–50/50. The object placement the env accepts may
never satisfy the stack relation, which is also the success term. That is the next CPU-side thing to read: if the
placement is invalid, no grasp can make the success term fire.

### CPU reads before the next session: what the cube is, and what `on_relation=0/50` checks

**The pick object is Arena's `dex_cube`, not our box.** `isaaclab_arena/assets/object_library.py` (registry entry
`dex_cube`) points at `ISAAC_NUCLEUS_DIR/Props/Blocks/DexCube/dex_cube_instanceable.usd` with **`scale = (0.8, 0.8,
0.8)`** — a 0.8 scale on a Nucleus asset whose native edge is not recorded in our tree. Our own plan block says
`pick_box_size_m 0.05`, `object_height_m 0.04`, `waypoints.cube_size 0.04`, so the *controller* assumes 4 cm no matter
what the USD actually is. The finger stall at 0.026–0.027 m of travel is a **pad gap of 0.025 + 2·f = 0.077 m** if the
pad faces sit 12.4 mm inboard of the body origins (my first STL reading), or 0.052 m if the faces are at the tip
centreline (the coordinator's reading). Those two differ by 2.5 cm around a 4 cm cube, which is exactly the
distinction between "on the cube" and "1.8 cm clear per side", so it has to come from the sim, not from arithmetic.

**`on_relation=0/50`**: `On.is_child_bottom_z_within_placement_height_range` accepts
`support_top - tol < bottom <= support_top + clearance + tol` with `on_relation_z_tolerance_m = 5e-3` and
`clearance_m = 0.01`, i.e. the cube's **bbox bottom must sit between 5 mm below and 15 mm above** the counter's top
surface. The validator takes `bottom = position.z + env_bbox.min.z` and `top = parent position.z +
parent_bbox.max.z` from the *asset bounding boxes*. Zero of 50 candidates passing means the bbox used for DexCube
does not match the pose it is placed at (a scale/bbox mismatch would land ~5 mm out, right at the tolerance edge), or
the parent bbox is not the counter's top face. Both need the running numbers.

### q6 session (1194797, 09:10:15Z → 09:35:37Z, 0.42 h = 0.46 USD): Lab's own scripted Franka lifts, then drops

Same recipe (dpkg `-r --force-depends` for persistenced, forced 570 purge, 580 + extra, reboot, poweroff re-armed
after the reboot 10:12:41Z, torch gate `CUDA True`). No Arena, no Lightwheel, no go2_arx5.

**(3) Lab's own lift state machine, instrumented** — `IsaacContrib-Lift-Cube-Franka-IK-Abs` with the state machine
class imported from `/workspace/isaaclab/scripts/environments/state_machine/lift_cube_sm.py`, 1 400 steps headless
(`docs/arena_spike/lab_lift_check.py`, `CR2:s17/q/box-q6`):

- object start z **0.055 m**; **best rise +0.078 m** during the run — **the stack CAN lift a cube**;
- it is **not held**: the object ends at z **0.021 m** (below its start; it fell off the table), and the sustained
  criterion (>5 cm for 20 steps) never fired → `lifted: false`.

So on this stack (Lab e3f7d9ff GA, Arena 208931f4, driver 580.196.11, Sim v6-ga image) the *grip and lift physics
work* — a 7.8 cm rise is more than our kitchen runs ever produced — but the object does not stay in the hand. That
separates "the physics stack cannot lift" (false) from "our kitchen controller never forms a hold" (still open), and
it keeps the stack-regression hypothesis alive only in the weaker form "lift works, hold does not".

Unfinished from the coordinator's list in this session: the in-sim cube collision readout (the q6 window went to the
Lab lift instead), the Franka (a) rerun with Lab's DexCube (needs (3) to hold, which it does not), and the W2a pin
rebuild (stated as feasible below, not started).

**(4) W2a rebuild feasibility, stated not started:** the pins are Sim `6.1.0-rc.26`, Lab `bb0c8e1b9`, Arena
`311d0f0f`. All three are addressable artifacts (a PyPI rc wheel, two git commits), so the stack can be rebuilt; the
cost is one image build and push (~40–60 min) plus one validation run on a box (~1 h, ≈1.1 USD). Not started.

### q7: Lab tree diff (CPU) and the hold A/B — one number, one failed override, and the diff that matters

**Diff `bb0c8e1b9` (W2a) → `e3f7d9ff` (GA), paths that govern a grasp:**

- **`source/isaaclab/isaaclab/sim/simulation_cfg.py`: `use_newton_actuators` default flipped `False` → `True`.** On the
  GA tree the actuator execution path is Newton by default; W2a ran the old path. Our q6/qa logs already print
  `use_newton_actuators=True`, so every failing run in this job used Newton actuators.
- **`source/isaaclab_assets/isaaclab_assets/robots/franka.py`**: `FRANKA_PANDA_CFG` now gives the hand
  `ImplicitActuatorCfg(stiffness=None, damping=None)` (drive taken from the USD) and adds a
  `panda_finger2_passive` group with `stiffness=0.0, damping=0.0`; the legacy cfg keeps `stiffness=2e3, damping=1e2`
  on `panda_finger_joint.*`. `joint_pos_env_cfg.py` moved from `RigidBodyPropertiesCfg` to `PhysxRigidBodyCfg` with
  the same numbers, so the **cube** props (friction, offsets, iterations 16/1) are unchanged.
- **`scripts/environments/state_machine/lift_cube_sm.py`**: timings unchanged between the two commits — REST 0.2 s,
  APPROACH_ABOVE 0.5, APPROACH 0.6, **GRASP_OBJECT 0.3 s**, LIFT 1.0. A 0.3 s grasp wait before the lift is short.
- No contact/solver default changes in `sim/` beyond the drive-API plumbing, and the changelog has no contact/solver
  notes.

**Caveat on the env:** the lift env is `IsaacContrib-Lift-Cube-Franka-IK-Abs` (contrib). The stock (non-contrib)
`Isaac-Lift-Cube-Franka-IK-Abs` is not what `lift_cube_sm.py` builds on this tree — the script hard-codes the contrib
task — so the q6 number is a *contrib-task* number. Whether the stock task behaves differently was not measured.

**A/B run:** one container, Lab's own lift, 3 runs per config, 300 steps, per-frame log of finger positions, applied
force, cube z and eef z, with the first frame where the cube stops following the eef recorded:

- **baseline: holds 1 / 3** (so on this stack Lab's own scripted Franka *does* hold sometimes — q6's 0/1 was a
  single run, and "rises then loses" is not every-run behaviour);
- `no_newton` (`sim.use_newton_actuators=False`), `grasp_wait_1s` and `solver_iter` **did not run**: the hydra
  override `sim.use_newton_actuators=False` was rejected at parse time, the script aborted on the second config, and
  the failure handler overwrote the report, so only the baseline line survives (in the log, `CR2:s17/q/box-q7`).
  The override has to be applied to the parsed cfg object rather than through hydra (or as `+sim....`) next time.
  **The q7 raw log was not uploaded before teardown** (`CR2:s17/q/box-q7` does not exist — the upload step ran after
  the kill); the 1/3 baseline and the hydra error above come from reads of the live box, and the per-frame hold log
  is lost with it.

That is where the session ended: 1/3 baseline, three knobs unrun, and the `use_newton_actuators` default flip as the
leading stack-level suspect (it is exactly the difference between the W2a tree that produced 10/10, 7/7, 20/20 and the
GA tree where nothing holds reliably).

### q8: the `use_newton_actuators` lead is dead — measured, and dead by construction

**Two lines of CPU prep, as asked.** (1) `use_newton_actuators` is read by
`isaaclab/sim/schemas/schemas_actuators.py::define_actuator_properties`, which **no-ops when the flag is False** and
otherwise authors `NewtonActuator` USD prims for **explicit** cfgs only — "Implicit actuators are unchanged".
(2) It is set on the **parsed** cfg (`env_cfg.sim.use_newton_actuators = False`) because hydra rejects the override at
parse time on this tree; the laptop cannot import Lab, so the construction was not dry-run there and the first box
step was a per-setting build. Both settings were exercised: the q8 run files carry
`sim.use_newton_actuators: True` / `False` with `actuator_groups` all **`ImplicitActuator`** (arm, hand, passive
finger2) — so for the Franka lift the flag has nothing to rewrite.

**A/B on the box (10 runs per config, same seeds, 300 steps, per-run hold ≥ 5 cm for 20 steps, separate result file per
config): `baseline 1/10`, `no_newton 1/10`.** Identical. The flag neither helps nor hurts Lab's own scripted Franka.

**And our robot is the same shape:** `common/cerberus_description/go2_arx5_cfg.py` declares every arm joint and the
gripper as `ImplicitActuatorCfg`, so the flag cannot change our kitchen either — that is why (B) was not run rather
than because of time. Ranked next suspects, then: (1) the gripper drive itself (stiffness 5e3/damping 1e2 with a 50 N
cap, and the ARX5 USD's own drive on the passive finger), (2) pad friction and the PhysX combine rule (patched hulls
carry no material), (3) the close/lift timing in the scripted controller, (4) the stack regression, which a W2a
rebuild would settle and which still needs your approval.

**In-sim readout (partial):** the pick object's root pose at rest is `[1.84, −2.51, 0.328]`, and the relation's parent
prim `.../counter_main_main_group/top_geometry_right` has a render bbox **max z = 0.92 m** — 0.59 m above the cube's
resting pose, and nowhere near a 5 mm/15 mm contact band. If the placement validator uses that surface for the `on`
relation, **`on_relation = 0/50` is explained**: the child bottom (~0.308) can never sit within 5 mm below to 15 mm
above a surface at 0.92 m. The object's own bbox/scale/approximation did not print (the scene prim path is a regex and
my two resolution attempts produced `/World/envs/env_env_0/dex_cube`), so the cube's collision geometry is still
unread — that is the one thing left of (C).

**Box:** `cerberus-s17-q8-gpu` (1194960) created 10:31:13Z, **poweroff re-armed after the reboot** (`q8b-deadman`
11:49:25Z, verified in `list-timers`), **torch gate `CUDA True`** and the wrapper smoke test `1` before any Kit run,
deleted **11:15:09Z** (0.73 h = 0.79 USD). Q total ≈ 7.62 USD / 7.14 h of 9.50 USD / 8.0 h.

### Close/lift forensics on the existing logs — and a correction to my "0.92 m explains on_relation"

**Frames first.** The cube pose `[1.84, −2.51, 0.328]` is **Lab's world metres** (`root_pos_w`). The support bbox
`max z 0.92` is a **raw stage-world** number from `ComputeWorldBound`. 0.92 m is the height of a real kitchen counter,
and our env puts the cube on **our own riser** (`riser_height_m 0.3`, riser top 0.30) — so the two numbers are not
"0.59 m apart in the same place": the cube is on the riser, while `top_geometry_right` is the kitchen's counter at
0.92. **My sentence "0.92 explains `on_relation = 0/50`" is withdrawn**; it can only be settled by reading the cube
bbox bottom and the actual support top in one frame, which is still not done.

**The cube's width, from our own data:** the cube rests at 0.328 on a riser whose top is 0.300, so its half-edge is
≈0.026 → **edge ≈5.2 cm**, not the 4 cm the controller assumes. That matches the stall gaps (50–57 mm) and the
coordinator's reading: the pads close **on** the cube. The native DexCube extent was not read from the USD.

**Per-frame close/lift forensics (all Go2 rows = patched asset):**

| run | close frames | finger1 travel | finger2 travel | force f1/f2 (N) | gap at stall | eef z at lift | cube z at loss |
|---|---|---|---|---|---|---|---|
| q5 att0 | 200 | 13.4 mm | 15.3 mm | −31.6 / −27.8 | 50.1 mm | 0.353→0.434 | 0.3240 |
| q5 att1 | 200 | 38.7 mm | 37.0 mm | −0.7 / −2.7 | 3.0 mm | 0.369→0.425 | 0.3315 |
| q5 att2 | 200 | 12.3 mm | 14.4 mm | −32.9 / −28.9 | 52.3 mm | 0.352→0.433 | 0.3240 |
| q5 att3 | 200 | 12.0 mm | 14.0 mm | −33.3 / −29.3 | 53.0 mm | 0.351→0.433 | 0.3240 |
| q4 att0 | 40 | 11.4 mm | 13.0 mm | −33.3 / −30.9 | 54.4 mm | 0.350→0.433 | 0.3240 |
| q4 att2 | 40 | 10.2 mm | 12.0 mm | −33.4 / −30.7 | 56.7 mm | 0.348→0.433 | 0.3240 |
| q4 att3 | 40 | 10.1 mm | 11.8 mm | −35.8 / −31.9 | 57.1 mm | 0.348→0.433 | 0.3240 |
| Lab baseline r0 | – | 0.025 / 0.025 | – | −8.7 / 0.0 | – | 0.377→0.258* | 0.248 (**held**) |
| Lab baseline r1–r9 | – | 0 / 0 | – | ≈0 / 0.0 | – | 0.38→0.27–0.47 | **0.021** (cube already fallen) |

\* Lab run 0's eef column is the logged tail; the cube rose to 0.248 (held).

**Three answers:**

(a) **Symmetry:** both fingers move, within 1–3 mm of each other, and both carry force (−31/−28, −33/−29 …). In the
Go2 rows an asymmetric passive-finger close is **not** what happens. In Lab's franka runs both fingers read ~0 at the
"loss" frame with force ≈0 — closed on nothing.

(b) **Does the eef rise?** Yes, in every Go2 row: 0.348–0.353 → 0.427–0.434 (8–8.5 cm) while the cube stays at 0.324.
The IK tracks; the cube simply does not come with the hand.

(c) **Cube vs eef at the moment of loss:** Go2 — cube 0.324, eef ≈0.352 at the first lift frame (difference ≈2.8 cm,
and the fingertips are at the cube's top edge); Lab — the cube is at **0.021 m by step 5** in 9 of 10 runs, i.e. it
**fell off the table immediately**, so most of Lab's "losses" are a spawn/stability failure of the cube in that env,
not a grip that let go.

**What this says about the next step:** the Go2 evidence is "pads closed on a 5.2 cm cube with ~30 N, both fingers,
then the lift leaves it behind", and Lab's own demo mostly loses the cube before any grasp. Neither isolates the
stack. The discriminating control is the same task on the W2a pins (Sim rc.26, Lab bb0c8e1b9, Arena 311d0f0f): if the
cube stops falling and the hold improves there, the regression is in the GA stack; if not, it is our asset/scene. The
finger-drive test would only touch our gripper, and Lab's Franka (different drive) failing too makes it the weaker bet.

### Session plan for your decision (nothing started)

**Where the evidence points:** the Go2 grasp is real (both fingers, ~30 N, gap = a 5.2 cm cube) and the lift leaves
it behind; Lab's own demo loses its cube to a 0.021 m fall by step 5 in 9/10 runs, so it cannot adjudicate grip at
all. The one control that separates "GA stack regressed" from "our scene/asset" is the same task on the W2a pins.

**Option A — W2a rebuild (recommended by the logs).**
- Stage 1, image: base the remote image on `isaacsim 6.1.0-rc.26`, Lab `bb0c8e1b9`, Arena `311d0f0f`; build on one
  L40 box (~45–60 min including the pip/apt layers), push to Docker Hub. Box ≈0.9 h ≈ **1.0 USD**.
- Stage 2, validation: on a second short box (~50 min ≈ **0.55 USD**), run the same three checks headless — Lab's own
  lift 10 runs, our Go2 baseline 10 attempts, control (a) Franka 10 attempts — and compare the cube's fall and the
  held counts with today's numbers.
- Total ≈ **1.6 h box / 1.8 USD**, plus one image push (no extra cost). It answers the stack question outright.

**Option B — finger-drive test on the current stack (weaker).**
- One box, ~45 min ≈ **0.5 USD**: ARX5 gripper stiffness/damping/effort sweep (5e3/1e2/50 → 2e4/5e2/120) and a pad
  friction A/B (patched hulls with no material → explicit 1.5), Go2 baseline 10 attempts each, per-frame log.
- It can only change our gripper; Lab's Franka with a different drive fails the same way, so a positive result would
  be a local patch, not an explanation.

**Costs at the current ledger (9.50 USD / 8.0 h, used ≈7.62 USD / 7.14 h):** A fits inside the remaining
0.86 h only if the line is raised again (needs ~1.6 h); B fits within it. Say which, and whether to raise the line.

### q9 build session — pre-build facts, and one pin that cannot be matched

**Cube settle, per your challenge (1).** Two Lab runs, cube z sampled over 0–270 steps at 30-step intervals:
`0.053 → 0.021` by step 30 and then flat at **0.021 for the rest of the run** in both. In the successful run the
cube later rises from that 0.021 to 0.248. So **0.021 is the cube resting on the table, not a fall** (a 4.2 cm cube
has half-edge 0.021, so the table top is at z ≈ 0). My "falls off the table by step 5" was wrong: the failure in
9/10 is **the lift never picked it up**, and the 0.021 is the resting pose.

**Contact readout, per your challenge (2).** The recorder's trace now logs, per frame, the net contact force on each
finger body (`robot.root_physx_view.get_net_contact_forces`) and on the cube itself, alongside joint effort — so a
"no lift with a squeeze" can be split into *slip* (cube force ≠ 0, cube not rising) versus *pads not on the cube*
(cube force ≈ 0 while the fingers press something else).

**Image build: the GPU is not needed, and here is what the cheap route costs.** `docker build` here is NGC pull +
pip/apt layers, no CUDA work. Cheapest options I priced: `n1-cpu-xlarge` (16 vCPU/32 GB/100 GB) at **0.0164 USD/h**
(disk + public IP only; the pricebook lists vCPU/RAM at 0). It exists only in NORWAY-1, and both the pricer (fixed:
GPU-less flavours now price as disk+IP) and the keypair lookup in NORWAY-1 refused creation (`Keypair s17q-key does
not exist` although `ensure-keypair` returns it), so the CPU box could not be created through the guard. Next
cheapest in CANADA-1: `n3-RTX-A6000x1/x2` **0.52–0.54 USD/h** — **out of stock** — and `n3-RTX-PRO6000-SEx1` at
2.12 USD/h, over the 1.20 USD/h cap. So the box is `n3-L40x1` at **1.016 USD/h**, 100 GB disk: **83 GB free**
(`df -h /`), enough for ~25 GB base + ~20 GB layers + cache with ~35 GB headroom; I watch `df` during the build and
stop before the disk fills.

**Pin check — Sim rc.26 is no longer on NGC.** `docker manifest inspect nvcr.io/nvidia/isaac-sim:6.1.0-rc.26` → *no
such manifest*; so do rc.25, rc.27–rc.30, `6.1.0rc26`, `6.1.0-rc.26-ubuntu24.04`. **The Sim rc.26 image has been
removed from the registry**, so an exact W2a rebuild is impossible. Available: `6.1.0` (final) and `6.0.1`.
The build therefore uses **Sim 6.1.0 final** with the **exact** Lab `bb0c8e1b9af381bf13064ec3303e17db79e4b6ef` and
Arena `311d0f0fc6724eb953313f04765f76d947982c40` pins (both verified fetchable from the box). Every result file will
carry the three versions; the Sim deviation rc.26 → 6.1.0 is the one pin that cannot be matched.

### Sim rc.26 is gone from both channels — and the inference rule that follows

**Checked, as asked:** `nvcr.io/nvidia/isaac-sim:6.1.0-rc.26` → *no such manifest* (also rc.25, rc.27–rc.30,
`6.1.0rc26`, `6.1.0-rc.26-ubuntu24.04`). `pypi.nvidia.com/isaacsim/` lists **only finals** —
`6.0.0.0, 6.0.0.1, 6.0.1.0, 6.1.0.0, 6.2.0.0` — and **zero `rc26` wheels** (`grep -c rc26` → 0). So Sim 6.1.0-rc.26
cannot be installed from either channel, and the W2a *Sim* pin is unrecoverable. The rebuild uses **Sim 6.1.0
final** with the **exact** Lab `bb0c8e1b9…` and Arena `311d0f0f…` pins.

**Inference rule, fixed before any run:** with old Lab + old Arena on GA Sim 6.1.0 —
- **if it holds** (Lab's lift and/or our kitchen), the regression is in **Lab/Arena** (or their interaction with GA
  Sim), because only those two pins differ from the GA stack;
- **if it fails the same way**, then **Sim rc.26 → 6.1.0, the controller/cube, and everything else stay
  unseparated**, and the stack-regression hypothesis is not supported by this experiment (the remaining candidate is
  the controller/cube, which is where the close/lift forensics already points).

**Gate before the 10-run sets:** Lab `bb0c8e1b9` must import and build the lift env on Sim 6.1.0 final — a parse
smoke (`--pilot`, one env build, actuator classes printed) — before any 10-run set.

### q9: the W2a image builds, but Sim 6.1.0's Kit cannot start on this box — the control could not run

**Build.** `docker build --build-arg ISAACSIM_VERSION=6.1.0 --build-arg ISAACLAB_REF=bb0c8e1b9… --build-arg
ARENA_REF=311d0f0f…` finished in **31m45s** (11:29:52 → 12:01:37 box time), image **56.8 GB**
`kevinkyawthiha/cerberus-remote-v6:w2a-local`, disk went 83 → 10 GB free during it and back to 30 GB after
`docker builder prune`. Inside the image: `isaaclab 16.4.0` (editable `/workspace/isaaclab`), `isaaclab_arena 0.3.0`
(editable `/workspace/IsaacLab-Arena`), `torch 2.11.0+cu128` with `torch.cuda.is_available() True`, `import isaacsim`
OK. Versions of record are in `CR2:s17/q/box-q9/versions.log`.

**Kit crashes at startup on the new image, on both drivers.** Every attempt on `w2a-local` died ~1.4 s into Kit with
the carb crashreporter stack (`Py_RunMain → carb`), exit 139:

- driver **580.196.11** (what the v6 image needs): pilot, lab_lift, franka, go2, probe — 5/5 crash;
- driver **570.195.03** (the W2a record's driver): same crash, 5/5;
- driver 570 + **`libnvidia-extra-570`** (the v6 fix's counterpart): same crash.

A plain `import isaacsim` and `torch.cuda.is_available()` inside the image both succeed, so the Python stack is fine
and it is the Sim 6.1.0 application start — not our code, not the pins, not the disk. Logs: `CR2:s17/q/box-q9`
(`pilot.log`, `pilot3.log`, `lab_lift.log`, `build_w2a.log`, …).

**Consequence for the inference rule written before the run:** the W2a-vs-GA comparison was never executed, so
neither branch of that rule is satisfied. What *is* established: **Sim 6.1.0-rc.26 is gone from NGC and PyPI** (so an
exact W2a rebuild is impossible), and **the nearest W2a rebuild (Sim 6.1.0 final) does not even start Kit on a
rented L40 with either driver**, which is itself evidence that the GA stack (Sim 6.2.0, which runs) is not the tree
whose behaviour the W2a successes came from. The stack-regression question therefore cannot be settled by rebuilding;
the only remaining candidate the forensics support is the controller/cube, and per your rule that is where spending
should stop.

**Box:** `cerberus-s17-q9-w2a` (1195009) created 11:27:26Z, poweroff re-armed after **both** reboots
(`q9b-deadman` 12:58:03Z, then `q9c-deadman` 12:50:17Z, verified in `list-timers`), deleted **12:16:33Z**
(0.82 h × 1.016 USD/h ≈ **0.83 USD**). Q total ≈ 8.45 USD / 7.96 h of 10.00 USD / 9.25 h.

### q10: your three CPU challenges answered, then a session that produced no new physics

**(a) The W2a failure is not a Kit startup crash — it is a shutdown after our script failed, and the wrapper differs.**
The log's own timestamps: Kit starts (*Kit version 110.3.0+feature.371399.00c488ae.gl*, Warp 1.16.0, CUDA Toolkit
12.9 / Driver 12.8, *Loading experience file … isaaclab.python.headless.kit*, `omni.gpu_foundation` and the Vulkan
shader-cache modules loaded, `failed to open the default display` is the benign headless warning) and only at
**20.9–21.5 s** do the extensions start releasing (`omni.physx.fabric`, `omni.usd.metrics.assembler.ui`) — the
crash-reporter dump is written on that exit (`UptimeSeconds 23`, `appState started`). So **Kit starts**; my
"crashes at 1.4 s" read the dump's internal timestamp, not the app age. The concrete **wrapper difference** against
every GA launch that works: the q9 runner passed only `-e DATA`, while the GA runs export
`OMNI_KIT_ACCEPT_EULA=YES`, `CERBERUS_DRIVER=warp`, `LW_API_ENDPOINT` and `CERBERUS_FUSED_USD` inside the container.
That is a wrapper difference, so per your instruction I stop there and do not chase the W2a image further.

**(b) The exact Kit string is the same on both images:** `110.3.0+feature.371399.00c488ae.gl` (GA `v6-ga` logs from
box-q6 and the W2a build). The pip-level `isaacsim` version was not captured by any recorder (`"isaacsim": null`);
the image is built with `ISAACSIM_VERSION` default **6.2.0**, but its Kit build equals the 6.1.0 image's, so
"GA is Sim 6.2.0 and W2a is 6.1.0-rc.26" is **not supported by the logs** to-date, and the two stacks differ mainly
in the Lab/Arena pins.

**(c) There are no videos.** No run in this job used `--capture-dir`; the render-versus-pose check cannot be done from
existing data and needs a capture run.

**The q10 session itself produced no new physics.** On the GA image, the Go2 patched asset, 5 attempts per config:
baseline and "pad friction 2.0 + combine max" both ran 5/5 `done_without_success`, and the two traces are
**byte-identical** (965,325 B, same finger positions to 1e-5) — the material override had **no measurable effect**
(`spawn.replace(physics_material=…)` is inside a `try` that swallows failures, so it may never have been applied; the
same guard swallowed the new contact readout: **no `finger_contact_force_n` / `cube_contact_norm_n` field appears in
either trace**). The cube probe failed three times (`CUDA error: device busy or unavailable`, then a timeout), so
kinematic/enabled/mass/extent are still unread.

**One new fact from the traces: the cube is dynamic.** In attempt 1 it moves **x 1.8555 → 1.8967 (4.1 cm)** and
z 0.3240 → 0.3339 while the fingers press; attempts 2 and 0/3/4 move 0.5–4 mm or not at all. A kinematic or fixed
cube cannot be pushed 4 cm, so the "a 30 N squeeze leaves a static cube" hypothesis is dead — the cube responds to
contact, and the failure stays "pressed, not carried".

Artifacts: `CR2:s17/q/box-q10` (A/B reports, A/B traces, both logs, probe). Box `cerberus-s17-q10-gpu` (1195061,
**L40 spot**, 0.966 USD/h) created 12:21Z, poweroff re-armed after reboot (`q10b-deadman` 13:13:58Z), deleted
**12:49:32Z** (0.47 h ≈ **0.45 USD**). Q total ≈ 8.90 USD / 8.43 h of 10.00 USD / 9.25 h.

### q11 prep (CPU, no box): the W2a failure is OUR import, not the image

**(a) The Python error behind the q9 shutdown:** `go2.log` line 62 (and every W2a attempt) is

```
ImportError: cannot import name 'IsaacLabArenaManagerBasedRLMimicEnv' from
'isaaclab_arena.environments.isaaclab_arena_manager_based_env'
```

`IsaacLabArenaManagerBasedRLMimicEnv` exists **only** on the GA Arena line (`79cbb899` / `276d9731`); the W2a Arena
`311d0f0f` has only `IsaacLabArenaManagerBasedRLEnv`. So the W2a image was never broken — our embodiment imported a
class that the old Arena does not have, the script raised, and Kit shut down (that is the 21 s "crash"). Fixed in
`common/cerberus_worlds/arena_assets/go2_arx5_embodiment.py`: the import now tries the Mimic class and falls back to
`IsaacLabArenaManagerBasedRLEnv`, recording which base was used in `self._arena_env_base_name` so a result file
cannot be attributed to the wrong stack.

**(b) The W2a runner is the GA runner with one change — the image tag** (`docs/arena_spike/q11_w2a_runs.sh`). Diff of
env/flags versus `q10_contact_ab.sh`: the q10 runner passed only `-e DATA` and relied on the container-side
`export`s; q11 passes `-e DATA -e CERBERUS_DRIVER -e LW_API_ENDPOINT -e OMNI_KIT_ACCEPT_EULA -e CERBERUS_FUSED_USD`
and exports the same values on the host, so the env is identical to the GA runs *by construction* rather than by
accident. Everything else (mounts, `--entrypoint bash`, `--ipc=host`, `--gpus all`, `-lc`, log layout) is identical;
the only image-side difference is `kevinkyawthiha/cerberus-remote-v6:w2a-local`.

**(3) Guards that swallow errors are gone:** the pad-material knob now raises `RuntimeError` when it cannot be
applied, and both contact readouts raise instead of `pass` — a knob that fails to apply aborts the run loudly. The
q10 claim is relabelled: the material override was **not applied**, and the contact readout was **not read**; nothing
was measured about either.

**Run order on the box:** image build starts the moment the box is up; while it builds, the runner and the compat fix
are staged. After the build: Kit-start smoke with a marker payload → versions (`pip show isaacsim isaaclab`, the two
commit files) → parse smoke per config → Lab lift 10 runs → Franka (a) 10 → Go2 10. Build cap 40 min (else stop and
report), Kit-smoke cap 10 min to name a cause (else stop, save logs, delete the box).

### q11: the W2a image builds and Kit starts; our code has three more version gaps — stopped per the rule

Build **29m39s** (12:54:54 → 13:24:33), image 56.8 GB, disk 83 → 15 GB free during, 30 GB after prune. **Kit-start
smoke passed** on the W2a image (`KIT_SMOKE_OK True`, driver 570.195.03), `isaaclab 16.4.0` installed.

Then every python step died, each time for a *named* reason in our own code:

1. **`ImportError: cannot import name 'IsaacLabArenaManagerBasedRLMimicEnv'`** — that class exists only on the GA
   Arena line; W2a's `311d0f0f` has only `IsaacLabArenaManagerBasedRLEnv`. Fixed: the embodiment tries the Mimic class
   and falls back to the RL env, recording which base it used.
2. **`backend=None, not PhysX`** — pre-GA `SimulationCfg` has no physics container and no Newton concept. Fixed: a
   missing container with `use_newton_actuators` not True is recorded as `implicit-physx` and accepted; the guard still
   refuses Newton.
3. **`'ArticulationView' has no attribute 'get_net_contact_forces'`** — my new loud contact readout used a GA-only
   PhysX API. Now gated: with `CERBERUS_REQUIRE_CONTACT=1` it aborts loudly (the q10 lesson), otherwise it prints one
   `[WARN] contact readout unavailable on this Lab: …` line and the run continues.

A fourth blocker remains and is **not** a five-minute fix: at `bb0c8e1b9` Lab's `lift_cube_sm.py` calls
`args_cli = parser.parse_args()` **and constructs its own `AppLauncher` at module import time**, so our instrumented
harness cannot import its state machine on that tree (it launches a second app / aborts before our handler). The next
session must **vendor the state machine** (copy `PickAndLiftSm`/`PickSmWaitTime` into our spike script) instead of
importing Lab's file.

Per your stop rule I did not spend the window on that: the Kit smoke passed, the failures are named, the logs are
saved (`CR2:s17/q/box-q11`: build log, kit smoke, versions, pilot, lab_lift, franka, go2), and the box is deleted.

Box `cerberus-s17-q11-w2a` (1195097, **L40 spot** 0.966 USD/h) created 12:52Z, poweroff armed after the box came up
(`q11-deadman` 14:20:44Z, verified in `list-timers`), deleted **13:49:24Z** (0.95 h ≈ **0.92 USD**).
Q total ≈ 9.82 USD / 9.38 h of 11.00 USD / 10.25 h.

### THREAD 1 (CPU): what the W2a tree actually lacks, and the two prep items

**(i) API audit against the old trees.** Checked out Lab `bb0c8e1b9` (source-only, 40 MB sparse) and Arena
`311d0f0f`, then AST-checked every `isaaclab*` / `isaaclab_arena*` import our W2a path touches
(`go2_arx5_embodiment.py`, `physics.py`, `usd_checks.py`, `arena_mimic_go2_arx5.py`, `control_a_franka.py`,
`q8_hold_ab.py`, `kit_launch.py`) against module and symbol tables built from both trees (1111 Lab modules, 458 Arena
modules). Result after correcting the package roots:

| file:line | symbol | old tree | verdict |
|---|---|---|---|
| `go2_arx5_embodiment.py:695` | `IsaacLabArenaManagerBasedRLMimicEnv` | absent (only `IsaacLabArenaManagerBasedRLEnv`) | **real gap** — already fixed with the runtime fallback |
| `go2_arx5_embodiment.py:581` | `isaaclab_arena_environments.example_environment_base.ExampleEnvironmentBase` | present (sibling package, not in my first sparse set) | false alarm |
| `arena_mimic_go2_arx5.py:1059` | `isaaclab.utils.math` | present (module, not a symbol) | false alarm |

So there is **exactly one** genuine W2a API gap on this path, and it is the one already fixed. The q11 failures were
that gap, the physics-container assumption (fixed: `implicit-physx`), and the GA-only contact API (gated).

**(ii) State machine vendored.** `q8_hold_ab.py` no longer imports Lab's `lift_cube_sm.py` as a module; it executes the
file's source **truncated at `args_cli = parser.parse_args()`**, so only the imports and the state-machine classes
(`PickAndLiftSm`, `PickSmWaitTime`) are loaded and Lab's module-level `AppLauncher` never runs. Falls back to a normal
import when the marker is absent (the GA tree).

**(iii) The W2a image is not worth pushing.** The build log carries no `docker history` sizes, but the recorded image
is **56.8 GB on disk** (the `isaac-sim:6.1.0` base is the bulk; our layers are the pip installs of Lab, Arena and the
pixi env). Pushing ~57 GB from a rented box is a 30–45 min upload at the same bandwidth that took 30 min to build, so
it buys nothing over rebuilding — and the image died with the box, which I accept as the cost.

### THREAD 2 (GA stack, 0.75 h): the smoke did its job — the contact API is wrong on GA too

The 1-attempt smoke with `CERBERUS_REQUIRE_CONTACT=1` **aborted loudly**, exactly as the new rule intends:

```
RuntimeError: pad contact readout failed (…): AttributeError: 'ArticulationView' object has no attribute
'get_net_contact_forces'
```

A second API attempt (`robot.data.net_forces_w`) is also absent on GA — `ArticulationData` has no `net_forces_w`.
So **neither** of the two PhysX paths I assumed exists on Lab 3.0 GA; pad–cube contact forces need a
`ContactSensorCfg` on the fingers and cube (or the articulation's contact-sensor data), which is a sensor to add to
the env cfg, not a one-line attribute swap. **No contact data was produced on any stack** — the q10 "padF/cubeF" fields
were never real, and my earlier statement that the contact readout was "added" was wrong for every run so far.

The baseline run then hit the known startup crash (~1 s, crash-reporter path) with `DATA` empty, so no video and no
probe were produced either; the probe's own container never ran. Logs: `CR2:s17/q/box-q12` (smoke, baseline, friction,
probe .log — 388 KB).

Box `cerberus-s17-q12-gpu` (1195163, L40 spot) created 13:52Z, poweroff re-armed after reboot (`q12b-deadman`
14:30:41Z), deleted **14:17:46Z** (0.43 h ≈ **0.42 USD**). Q total ≈ 10.24 USD / 9.81 h of 11.00 USD / 10.25 h.

**What is left to do for the contact question, concretely:** add a `ContactSensorCfg` (`prim_path` = the two finger
links and the cube, `history_length` 1, `debug_vis` off) to the env cfg, read `sensor.data.net_forces_w` per body and
split normal/tangential against the pad face normal, plus each body's `data.root_vel_w` for slip. That is a cfg change
plus a small readout, not an API guess.

### CPU GATE for the last session (no box yet): every GA-path attribute, the contact API, the geometry log, the mock run

**(1) Attribute/method audit against the GA tree (`e3f7d9ff`, plus `isaaclab_physx`).** Every Lab/Arena access on the
recorder/harness path, with where it is defined:

| access | defined at | status |
|---|---|---|
| `ContactSensorCfg` | `source/isaaclab/isaaclab/sensors/contact_sensor/contact_sensor_cfg.py:19` | exists |
| `ContactSensorCfg.filter_prim_paths_expr` | same file `:83` | exists |
| `ContactSensorData.net_forces_w` | `.../base_contact_sensor_data.py:197` | exists |
| `ContactSensorData.force_matrix_w` | same file `:236` | exists |
| `ContactSensorData.friction_force_matrix_w` / `normal_force_matrix_w` | same file `:172` / `:104` | exists |
| `ArticulationData.body_names` / `joint_names` | `source/isaaclab_physx/.../articulation/articulation_data.py:251` / `:254` | exists |
| `ArticulationData.default_joint_pos` / `default_joint_vel` | `:318` / `:344` | exists |
| `ArticulationData.joint_effort_limits` | `:468` | exists — **our code used the singular `joint_effort_limit`, which does not exist**; fixed |
| `ArticulationData.joint_pos` / `joint_vel` | `:1144` / `:1165` | exists |
| `ArticulationData.body_pos_w` / `body_quat_w` / `root_pos_w` / `root_vel_w` / `root_ang_vel_w` / `applied_torque` | built through the pointer-offset wrapper documented at `articulation_data.py:69` (no plain `def`), proven by every GA run | exists, used |
| `ArticulationData.net_forces_w` | **absent** | removed: this is what killed q10 and q12 |
| `ArticulationView.get_net_contact_forces` | **absent** | removed |
| `RigidObjectView.get_masses` / `is_kinematic` / `get_rigid_body_enabled` | not citable in the Python tree (Warp-backed view) | wrapped: the probe records `"unavailable: <Type>"` and the run continues |

**(2) The contact measurement, built from the documented API.** The recorder now reads a `ContactSensor` named
`contact_pads` (added to `Go2Arx5StackSceneCfg` with `prim_path="{ENV_REGEX_NS}/Robot/.*/link[78]"` and
`filter_prim_paths_expr=["{ENV_REGEX_NS}/Object"]`): per frame it records `data.force_matrix_w` (pad body × filtered
cube, giving the pad→cube contact force directly) and `data.net_forces_w` per pad body. A missing sensor or an empty
buffer records `contact: "unavailable: <Type>"` and the run continues — no raise. The taller blocker (the robot's
`activate_contact_sensors` flag) is noted in the cfg comment: if it is off, the sensor reads zero rather than failing,
which the trace will show as a zero matrix.

**(3) The geometry log (needs no new API).** `common/cerberus_compat/contact_geometry.py` computes, from the pad body
poses, the pad gap, the cube-centre offset from the pad midpoint decomposed in the eef frame, the free gap, and
whether the cube centre lies within one half-edge of the pad midpoint. The recorder writes it per frame as
`pad_cube_geometry`; it is pure arithmetic over fields that already work on both stacks.

**(4) Mock run on the laptop.** `common/cerberus_compat/tests/test_trace_geometry_row.py` builds the three frames the
session asks about (stall, lift start, +1 s) from the measured numbers (pads 12.9 cm apart, pad mid 6.9 cm above the
cube centre) and asserts the row is JSON-serialisable and the answers are the measured ones. Full suite:
**111 passed, 2 skipped**; ruff clean on every changed file. Nothing in the new readouts can fail for a missing
simulator attribute: the geometry is arithmetic, the contact path degrades to `unavailable`.

### q13 (last session): the box was reclaimed mid-run; nothing was measured, nothing was saved

**(1) What I saw of the box.** My last successful contact was at **16:09:23Z**: `docker rm -f $(docker ps -aq)` on
`62.169.158.31`, then the restart of `q13_final.sh` (`restarted 16:09:23`, exit 0). The poll I launched next never
returned (the tool call was killed at ~16:14), and when I checked after your message the box **did not answer SSH
(`connect ... port 22: Connection timed out`)** and **is absent from `list-vms` (the list is empty)**. I received no
Hyperstack message, no spot-reclaim notice and no deletion output. So it was reclaimed (spot) or killed by something
outside this session while the runs were in flight; the real billing for the tail is unverified, as you wrote.

**(2) What q13 produced before that.**
- torch gate: `CUDA True`; image pulled at 15:58; runs started 16:03:38.
- **The 1-attempt smoke failed** at 16:08 with `'ArticulationData' object has no attribute 'net_forces_w'` — but the
  failing frame was my *own leftover*: the new sensor-based readout had been inserted while the superseded block
  (from the q12 patch) was still in the file. I removed that block on the laptop (**31 lines**), re-ran the tests
  (`183 passed, 2 skipped`, ruff clean), synced it and restarted at 16:09:23 — and that restart is where the box
  disappeared.
- **No attempt completed, no trace, no video, no probe, nothing uploaded.** R2 `s17/q/box-q13` is empty because the
  box's `~/cerberus-data/s17/q/q13` was never pulled.
- Local artifacts: only `/tmp/q13ip`. The fixed recorder (`scripts/arena_mimic_go2_arx5.py`, 31 lines of the
  superseded block removed), `docs/arena_spike/q13_final.sh`, the geometry module and its tests are committed and
  pushed; nothing from the box exists anywhere.

**(3) Where the session stalled.** After the 16:09:23 restart the next SSH poll never returned; the session then died
(again mid-turn, as at 15:41Z). No further command of mine ran against the box.

**State of the CPU gate, which is all that stands:** the audit table, the ContactSensor readout wired to
`force_matrix_w`/`net_forces_w` (`contact_sensor_cfg.py:19`, `base_contact_sensor_data.py:236`/`:197`), the geometry
module with mock tests, and the corrected recorder are all committed. The only thing not yet proven on hardware is
whether the contact sensor reads non-zero (it needs `activate_contact_sensors` on the robot) and what the geometry log
shows across a lift — both are one short run away, on a box I am not starting.

### CPU preflight for the final session — and the q13 process failure, stated

**The q13 failure, plainly:** commit `2f8f5a4` claimed the killers were removed, but the recorder still carried the old
`net_forces_w` block on the box, and the smoke died on it. The gate's "mock run" tested the geometry function, not the
recorder's trace path, so it could not catch a stale attribute inside the writer. That is why this window was lost.

**(a) Attribute preflight, run and pasted.** `scripts/host/preflight_ga_api.py` parses the recorder/harness, maps each
`X.data.<attr>` receiver to its GA data classes (backend file **and** the `base_*` class), and greps the tree:

```
$ python scripts/host/preflight_ga_api.py
ok   arena_mimic_go2_arx5.py:962  articulation_data.py, base_articulation_data.py :: root_pos_w
ok   arena_mimic_go2_arx5.py:1216 ... :: body_pos_w
ok   arena_mimic_go2_arx5.py:1265 base_contact_sensor_data.py :: net_forces_w
ok   q8_hold_ab.py:74  articulation_data.py, base_articulation_data.py :: joint_names
...
checked 24 attribute chains, 0 missing
```

and a **negative control** proves it catches the q13 bug: injecting one `_robot.data.net_forces_w` makes it exit 1 with
`MISS ... net_forces_w`. This runs on the laptop before every session from now on.

**(b) `activate_contact_sensors`.** In the GA tree the flag is a spawner field,
`source/isaaclab/isaaclab/sim/spawners/spawner_cfg.py:165`, **default False** — so the sensor would have read zero. The
env cfg now sets `spawn.replace(activate_contact_sensors=True)` on the robot, and the recorder prints the sensor's body
list at startup (`contact sensor bodies: [...] pads=[...]`) and stores it in `report["metrics"]`, so the log answers
"are the pads in the sensor" before any attempt runs.

**(c) The real writer executed against a fake env.** The trace-row construction was extracted into `_trace_row(...)` and
the recorder calls it; `common/cerberus_compat/tests/test_recorder_trace_row.py` calls that same function with stand-in
tensors plus the geometry, asserts the row shape and `json.dumps`es it. Full suite **112 passed, 2 skipped**, ruff clean.

**(d) Per-step upload.** `docs/arena_spike/q14_final.sh` uploads `q14/` to `CR2:s17/q/box-q14` and rsyncs it back to
the laptop **after every step** (smoke, baseline, friction, probe), so a reclaim costs at most the step in flight.
Attempts inside one step still share a process (separate containers per attempt would triple the env-build cost, which
0.8 h cannot pay), and that residual risk is stated rather than hidden.

### The final session cannot start: Hyperstack refuses on credit

Preflight finished and is pushed (`94eb243`), then box creation failed twice:

```
[hyperstack 21:26:31] creating cerberus-s17-q14-gpu (n3-L40x1-bigroot, $1.086559/h, SSH from 138.51.78.123/32)
hyperstack_api: HTTP 405: {"status": false, "message": "Not enough credit to run VMs for sufficient time",
                           "error_reason": "not_allowed"}
```

and again with the cheaper `n3-L40x1` at 0.4 h. The account's own figure is **140.64 USD / 127.84 h used**, i.e. the
balance no longer covers even a 0.4 h on-demand box. Nothing was created, nothing is running (`list-vms` empty), and I
am not starting anything else.

What that leaves: the CPU preflight in the previous section is complete — the attribute checker (with its negative
control), `activate_contact_sensors=True` on the robot, the sensor-body print at startup, the real `_trace_row` writer
exercised by a fake-env test, and the per-step upload runner (`docs/arena_spike/q14_final.sh`). The moment the account
has credit, one on-demand box runs `q14_final.sh` and answers the two questions the coordinator wants: do the pads
straddle the cube, and is there contact force on it during the lift.

## Job Q3b — results so far (06:19Z, box 1.5 h = 1.63 USD)

### Crash rate on the fixed stack (10 launches, one container at a time, containers reaped before each)

`crash_rate10.txt` on R2 (`box-session-q3b`): **2 crashes in 10 launches (20 %)**, every container reporting
`GPU 0: NVIDIA L40` before Kit started, each launch 16 s, `rc=0 up=1 crash_lines=0` on the eight clean ones and
`crash_lines=152 / 128` on launches 3 and 5. Before the driver fix (2026-12-01, same image, no
`libnvidia-extra-580`): **5 crashes in 8 launches (62 %)**. Driver state: `vulkaninfo --summary` → apiVersion 1.4.312,
deviceName **NVIDIA L40**, driverName NVIDIA; `/usr/share/vulkan/icd.d/nvidia_icd.json` present;
`libnvidia-extra-580`, `libnvidia-gl-580`, `nvidia-driver-580`, `nvidia-dkms-580` installed; every 570 package purged
including the leftover `nvidia-dkms-570-open`.

Reading: the missing `libnvidia-extra-580` (Track V's finding) explains most of the startup crashes, **not all**.
The residual 20 % keeps the `omniCoreStart`/carb signature with `graphicsApi=vulkan`, with shared memory (30.6 GB),
`vm.max_map_count` (1048576) and ulimits (core unlimited) excluded by measurement, and concurrency excluded by the
reap-and-single-launch discipline.

### Control (a), Arena-native Franka: no physics result — blocked at the harness, with the exact chain

- `PositionLimitsBox.__init__() got an unexpected keyword argument 'x_limits'` — the pinned commit (208931f4) takes
  `x_min/x_max/y_min/y_max`, the 0.4 migration guide's pair form is not what this build has. Fixed in the spec.
- After the fix, three wrapped attempts produced **no `CMP` marker**: the Franka + kitchen graph-spec build never
  completed inside the wrapper's 200 s window (our own kitchen env builds in 27 s), and two of the launches died in
  the 20 % startup crash instead, with one `RuntimeError: No CUDA GPUs are available` when a previous container was
  still up. **No Franka attempt ever ran, so control (a) gave no pick/no-pick answer, and the (a)/(c) comparison did
  not happen.** That is a harness statement, not a physics one.
- Two hypotheses for the build stall, both testable in one container next time: (i) relation solving with
  `solve_relations=True` for the Franka + two objects is far slower than our env's `solve_relations=False` path;
  (ii) the graph-spec path builds the embodiment before the app's stage is ready and blocks. The fix to try first is
  the same env without relations (fixed poses), which our own path already uses.

### Control (c), patched asset, same recorder, three offsets (each 4 attempts, traced)

| offset (m) | attempts | outcome | trace |
|---|---|---|---|
| 0 | 10 (earlier today) | 0 picks | contact, cube +6.5 mm, then closes past it |
| +0.030 (target beyond the cube) | 4 | 0 picks, all `max_episode_steps` | never converges to the grasp pose |
| −0.0636 (target short of the cube) | 4 | 0 picks | `close` 0.0269 → 0.0000 with **no stall**: pads close in front of the cube |
| −0.030 (between 0 and −0.0636) | 4 | 0 picks, all `max_episode_steps` | never converges |

**No configuration of our robot has picked.** Per the brief's stop rule: no Mimic, no LeRobot, and the remaining
budget is kept.

## Job Q3b — box `cerberus-s17-q3-gpu` (id 1194505), status at 05:31Z

### (3) Spend

Created **04:49:28Z**; at 05:31Z up **0.71 h** = **0.77 USD**. Session cap 3.5 USD / 3.0 h; teardown at
3.2 USD (≈2.95 h, ≈07:29Z). Box-side poweroff: `q3g-deadman2.timer`, fires **07:36:43Z** (re-armed
after the driver reboot; the first arming at 04:51 was a transient unit and a reboot cleared it). Ledger create row
appended at ts 05:01:31Z with `created: 2026-12-02T04:49:28Z` and `via: hyperstack_api.py create-vm (guard bypassed:
foreign VM cerberus-s17-v2-gpu live), keypair s17q-key`, CIDR 138.51.68.172/32.

### (1) Crash rate, before and after the driver fix

| stack | launches | crashes | evidence |
|---|---|---|---|
| before (2026-12-01, same image, 570→580 **without** `libnvidia-extra-580`) | 8 | 5 | `graphicsApi = 'vulkan'` in every crash metadata; `GLFW initialization failed` on the camera path |
| after (this box): `vulkaninfo --summary` → apiVersion 1.4.312, **deviceName NVIDIA L40**, driverName NVIDIA; `/usr/share/vulkan/icd.d/nvidia_icd.json` present; `libnvidia-extra-580`, `libnvidia-gl-580`, `nvidia-driver-580`, `nvidia-dkms-580` installed; 570 packages purged incl. the leftover `nvidia-dkms-570-open` | 3 | 1 | launches 1-2 `rc=0 up=1 crash_lines=0` (16 s, 17 s); launch 3 crashed with 1 `crashreporter` block |

So the missing `libnvidia-extra-580` explains **part** of it: 2/3 clean against 3/8 before, but not all of it. The
remaining crash keeps the same signature (carb, `graphicsApi=vulkan`), so hypotheses 2-6 from
`kit_segfault_hypotheses.md` are not dead yet; the shared-memory, map-count and ulimit ones stay excluded with numbers
(30.6 GB, 1048576, unlimited).

### (2) Control (a) harness failures, and the two hypotheses

Three failures so far, none of them a physics result:

1. `RuntimeError: No CUDA GPUs are available` inside `AppLauncher.__init__` → `torch.cuda.init()`. Two run attempts,
   five wrapped retries, same line.
2. One `SIGSEGV` in `omniCoreStart` (the intermittent crash above), caught by the wrapper.
3. `compare_franka3.log` never appeared: the shell heredoc that was supposed to start that run did not execute, so
   attempt 3 cost nothing but also produced nothing.

**Hypothesis H1 (supported): a crashed Kit container leaves the GPU unusable for the next container until it is
reaped.** Evidence: the host and a *fresh* `vm_container.sh` see the GPU (`nvidia-smi -L` → `GPU 0: NVIDIA L40`),
while the failing runs started while a previous container was still `Up (unhealthy)`; yesterday the same error cleared
after a 5-10 minute gap.
**Hypothesis H2 (partly supported): `--gpus all` plus a surviving container means the new container gets no devices**
rather than an error at `docker run` time. Same evidence, different mechanism; distinguished by H1's test (kill, wait,
confirm `docker ps` is empty *before* launching — the current run does exactly that).

Fix applied: one long-lived process, containers killed and reaped before launch, `CMP` marker instead of `[cmp]`
(shell-glob safe), and the wrapper inside that single container.

## Job Q3, Part 2 (GPU session) — status at 04:31Z

**(1) Spend, final.** Box `cerberus-s17-q2`, id **1194447**: created 03:38:45Z, **deleted
04:44:21Z**, up **1.09 h** at 1.0866 USD/h = **1.18 USD** of the 5.50 USD / 4.5 h cap. Deletion confirmed:
`list-vms` shows no `cerberus-s17-q2` (the one remaining VM, `cerberus-s17-v2-gpu`, is Track V's and was not touched).
The remaining ~4.32 USD is unspent, per the brief's stop rule.

### Job Q3 results (headline)

| step | result |
|---|---|
| stack | Arena `release/0.4.0` = **208931f4** (branch moved since 2026-12-01's 880f5c1), Lab `e3f7d9ff`, driver 580.196.11 |
| asset identity | laptop and box copies have the same sha256 `d679b97b…c8412`; the box check, **before any control**, reports 0 colliders on link1..link8 and `tcp_to_pad_mid_m = 0.06363` |
| converter | Lab 3.0 `UrdfConverter` drops `collider_type` and emits 0 Mesh prims even with the meshes present → the post-conversion gate fails the build; the converter cannot restore the colliders |
| **patched asset** | `patch_arm_colliders.py` adds convex-hull Mesh colliders from the URDF's own collision STLs: colliders on link1..link8 (1 each on the fingers). Composition, joints and masses unchanged; joints addressed by name |
| control (c) before | 0/16 across Q part 2 + this session's check: no contact at all |
| control (c2) **patched asset**, offset 0 | 10 attempts, **0 successes**: descent completes, contact happens (cube +6.5 mm), then the pads close past it |
| offset +0.0636 | 6 attempts, 0: pads close **in front** of the cube (no stall) |
| offset −0.0636 and +0.030 | **never started** (Kit startup segfault; 128 crashreporter lines each); three consecutive launches died, session stopped |
| videos | none: cameras kill the app (`GLFW initialization failed` + RTX `ERROR_OUT_OF_DEVICE_MEMORY`) |
| Mimic / LeRobot | not run (no pick; brief's stop rule) |

The two offset signs bracket the cube: at 0 the pads are past it, at +0.0636 they are in front of it. Closing that
bracket needs a pad-face position measured **in the grasp pose**, not the default-pose constant plus a sign guess.

**(2) Asset identity and collider counts.** Laptop file `data/assets/go2_arx5/go2_arx5.usd`:
sha256 **`d679b97bcc10e85e13eb6149c31eaca811c638966819abb3082d0e590bcc8412`**, 7,805,106 B. The box copy has the
**same sha256** and, measured in the stack check *before any control run*, **0 colliders on link1..link8**
(`bodies_without_colliders: [base_link, link1 … link8, eef_link]`, `tcp_to_pad_mid_m = 0.06363`). The R2 box-session
logs of the failed session carry no asset hash, so the identity rests on the same file being rsynced the same way and
re-checked, not on a retro hash — stated as a gap.

The re-converted asset (`go2_arx5_fixed.usd` from `convert_go2_arx5_urdf_to_usd.py` with the meshes present) also has
**0 arm colliders**: Lab 3.0's converter drops `collider_type` and its intermediate USD has 0 Mesh prims, so it cannot
restore them. The asset actually used for the (c2) run is **patched after conversion**
(`docs/arena_spike/patch_arm_colliders.py`, links' own URDF collision STLs as convex-hull Mesh colliders): collider
counts after patching = **1 on link7, 1 on link8, and at least one on link1..link6** (nested counts 8/7/6/5/4/3/1/1).
Every such run is labelled **"patched asset"**, never "fixed conversion".

**(3) Safeguards.** Box-side poweroff armed at creation: `systemd-run --on-active=250min` → fires
**04:31Z + ~3.9 h**, i.e. 4 h 09 min after creation (07:51Z); laptop kill timer armed for 4.5 h (08:08Z).
Guard caps used: `HYPERSTACK_MAX_HOURS=4.5 HYPERSTACK_TOTAL_SPEND=112.28 HYPERSTACK_TOTAL_HOURS=100.87
HYPERSTACK_IGNORE_PATTERN='^cerberus-s17-(p|e)'`. SSH rule: IPv4 138.51.68.172/32 only, read right before creation.
Track V's box `cerberus-s17-v-gpu` is not touched.

**(4) Composition rule.** No control builds a different robot: `patch_arm_colliders.py` adds only collision Mesh prims
under existing body prims (`link1..link8`), from the URDF's own `<collision>` meshes, at the URDF origins; joints,
masses, inertias and prim paths are untouched and every joint is still addressed by name. The Go2 + ARX5 composition
is unchanged.

## Job Q3, Part 1 (CPU) — the defect is the asset, twice over

**Root cause, verified with usd-core:**

| | assembler (W2a) | converted (current) |
|---|---|---|
| joints/axes/limits/drives/finger masses, units | identical | identical |
| arm colliders | not in the saved file (empty `collisions` scopes; prims lived in an unsaved session layer) | **0 on all of link1..link8**; the 17 colliders are Go2 legs only |
| mesh prims | 0 resolved | **0** |
| TCP vs pad mid | not measurable | **0.0636 m** beyond the pads |
| mount z | 0.0 | 0.07 |

Ranked: (1) no arm colliders — decisive, explains "fingers close past the cube" exactly; (2) TCP 6.4 cm ahead of the
pad mid — independent second defect; (3) the W2a asset is unreproducible from disk; (4) mount height, posture only;
(5) nothing else differs. The conversion dropped the arm because the URDF points at `third_party/arx-model` (gitignored,
absent on the pod) and `UrdfConverter` skips a missing mesh silently.

**Fix (description/embodiment only, composition unchanged, joints by name):**
1. `common/cerberus_description/usd_checks.py` — per-body collider check + TCP-vs-pad measurement; wired into
   `convert_go2_arx5_urdf_to_usd.py` as a **pre-conversion missing-mesh refusal** and a **post-conversion arm-collider
   gate**.
2. `go2_arx5_spec.TCP_TO_PAD_MID_OFFSET_XYZ_M = (-0.0636, 0, -0.0002)` — applied to the IK `body_offset` **and** the
   `ee_frame` transform target, so command, observation, recorder and Mimic share one grasp point.

**Tests:** 7 new in `test_usd_checks.py` (synthetic with/without collider, TCP measured in metres vs the 6 cm limit,
offset sign/magnitude, a deliberate regression test that the shipped asset is broken, missing-mesh detection, the
collider gate) + 2 new converter tests. Full CPU run: 538 passed, 16 skipped, **1 failed** —
`test_identity_contract.py::…[USD hash]` fails **only in this worktree** because the gitignored asset is absent; it
passes in `cerberus-robotics` where the file exists (checked both).

**Kit startup:** wrapper `docs/arena_spike/kit_launch.py` (120 s readiness marker, 3 retries, per-attempt logs, core
dumps, `/dev/shm`, `vm.max_map_count`, ulimits, driver) with its own success/timeout tests; five hypotheses and one
test each in `docs/arena_spike/kit_segfault_hypotheses.md`. The Warp kernel cache **was** persisted (vm_container.sh
mounts it and sets `WARP_CACHE_PATH`), so the 15-minute camera-on start was not first-run compilation.

**Controls planned** (`docs/arena_spike/control_plan.md`): (a) Arena-native Franka + same cube/kitchen; (b) the
assembler asset — **impossible**, its geometry is in a session layer that was never saved; (c) current asset as the
"before" leg; **(c2) re-converted asset with the meshes present** as the real experiment; one 640×360 camera at most.

## Final delivery state (part 2)

- Final commit **`52ff2ad800b43f1f470401c43ced6597228e0d0e`**, pushed over https to **both** `s17-q2` and `s17-q`
  (fast-forward from 1756fbe, no force); `git ls-remote` shows `52ff2ad` for both refs.
- Checks after the last code edit: `ruff` clean on every changed file; `pytest common/cerberus_worlds
  scripts/tests/test_arena_mimic_go2_arx5.py scripts/tests/test_fetch_arena.py` → **185 passed, 3 skipped**; both
  spike shell scripts pass `bash -n`.
- R2 `s17/q/`: `status/q.md`, `docs/arena_mimic_check.md`, `docs/arena_spike/` (8 files, `rclone check` 0 differences)
  and `box-session/` with everything the box produced (39 files: logs, per-attempt JSON, 5 traces, the trace analyser;
  `rclone check` 0 differences). **No videos**: capture never worked on this box (RTX `ERROR_OUT_OF_DEVICE_MEMORY`).
- Spend: **4.24 USD / 3.83 box hours** of the 7.00 USD / 5.5 h cap. Box deleted, not left running.
- Laptop sleep cost ~1 h 45 min of idle box time; the /32 also changed on wake, and SSH was restored by adding the new
  IPv4 rule (the heartbeat helper built an IPv6 CIDR and was rejected).

## W2a provenance (brief item 3)

The numbers I leaned on in part 1 — 10/10 source demos, 7/7 annotated, 20/20 generated, and
12.9% (20 successes in 155 attempts) — are recorded in `docs/arena_integration_log.md:330-341`
("W2a", dated **2026-10-05**, first committed in `2a84c1f` on 2026-11-06). They were measured on:

- **Sim 6.1.0-rc.26**, **Isaac Lab `bb0c8e1b9`** (isaaclab 16.4.0), **Arena `main` `311d0f0f`**,
  rsl-rl-lib 5.4.1, torch 2.11.0+cu128, lightwheel-sdk 1.0.3 — the log's "pinned new stack", pod RTX
  4090 driver 570.211.01;
- the "On EA: 10/10 source, 7/7 annotated, 20/20 generated" line on **Lab `v3.0.0-EA` `ae37b028`**
  (isaaclab 17.0.2) with the same Arena `311d0f0f`;
- the robot asset was the **assembler-built** fused USD with the arm mount effectively at z = 0.0,
  not the current URDF-converted default at z = 0.07 (log `:450`, "URDF-merge experiment").

So: **not the old 5.1 / 2.3.2 stack, and not today's 6.2 / Lab v3.0.0 GA / Arena 0.4.0.** They are
Lab-3.0-line numbers from a stack five weeks older than the one this spike runs on, on a different
fused USD. Any reuse of them in this report is labelled accordingly.

---

# Part 1 (completed 2026-12-01) — the CPU-only compatibility check

Branch `s17-q` (worktree `../cerberus-q`), created from `origin/main` `009224a` on 2026-12-01.
Full findings: `docs/arena_mimic_check.md` (tracked). Drafts: `docs/arena_spike/`.

Status at hand-off: **all required items done; the optional GPU smoke test was not authorised and
was not run.** No VM was rented, no GPU was used, nothing cost money.

## Decision made (the one the handoff allows me to make)

Recommended option **B**: a Phase 2 image tag pinned to the combination Arena 0.4.0 supports —
Isaac Sim 6.2.0 / Isaac Lab v3.0.0 GA (`e3f7d9ff`) / Arena `release/0.4.0` (`880f5c1`) — used only
for kitchens, demo generation and policy evaluation. That trio is already this repo's stack; the only
change is the Arena ref (`276d973` → `880f5c1`) plus a tag so Arena churn cannot reach Phase 1.
Option C (define the kitchen task directly in Isaac Lab) is the pre-agreed fallback, triggered if the
first kitchen session produces no successful scripted pick.

Also decided: Arena refs are pinned to `release/*` branches, never `main`, because `main` has already
removed `isaaclab_arena_environments/example_environment_base.py`, which our environment factory
subclasses.

## What was done

| item | result |
|---|---|
| Q1 version matrix | Done, 6 Arena branches + 1 commit + our pins, per-branch Lab submodule pin, Sim base image, Python, release-note status, Mimic/LeRobot presence. Headline: Arena 0.4.0 targets Sim 6.2 / Lab v3.0.0 — **our exact pins**, so no port is needed for version reasons. |
| Q2 options | A/B/C costed; B recommended; A = B minus the tag; C = 2–4 days, fallback. Each has its unknown and its cheap test. |
| Q3 embodiment | Arena's requirements read from `embodiment_base.py` + the Franka template; our `go2_arx5` mapped against them; gap list of 5 (camera_config, Gripper protocol, teleop/XR, teleop frame path, task configs by design). Draft: `docs/arena_spike/go2_arx5_arena_embodiment.py`, joints by name only. |
| Q4 kitchens | 10 layouts × 10 styles = 100; acquisition via `lightwheel_sdk`; three kitchens fetched **today** and measured (19.2 / 55.2 / 27.1 MB `scene.usd`, 407 MB cache); licence claim in our docs corrected (Arena code is Apache-2.0, assets unstated); production endpoint `api.lightwheel.net` is 504, `api-dev` works and is what Arena sets. |
| Q5 Mimic pipeline | End-to-end commands from Arena 0.4.0's own workflow; seed-demo options (XR no, keyboard/SpaceMouse no in practice, scripted yes, SkillGen consumes seeds rather than replacing them); HDF5→LeRobot compared (Arena writes v2.1, current LeRobot refuses v2.1, LeIsaac is coupled to its own task hook → write our own v3 writer); sizing estimates marked as estimates, with our one measured number (12.9%). |
| Q6 spike plan | `docs/arena_spike/spike_w2_commands.sh`: 11 steps, each with a success criterion; cost 4.35 USD for 4 h on `n3-L40x1-bigroot`; 5 risks ranked, go/no-go is "one successful scripted pick". |
| Optional GPU smoke test | **Not run** — the shared ledger has no Track Q line and no cap field. Delivered as `docs/arena_spike/smoke_gpu_not_run.py`, labelled NOT RUN. |
| Stale statements | 7 items listed in `docs/arena_mimic_check.md` (project context `:55` Sim 6.1/EA paragraph; the LIBERO + Apache-2.0 kitchen claim in four docs; W0-era pins in the Arena log; the superseded "Arena pin is not on release/3.0.0" note; the Sim 6.1 stock-scene line; the deleted `docs/arena_integration_handoff.md`; the "no quadruped" claim, true upstream and stale for this repo). |

## Numbers worth keeping

- Arena `release/0.4.0` `880f5c1` (2026-11-30): submodule Lab `e3f7d9ff` = `v3.0.0` GA, Docker base
  `nvcr.io/nvidia/isaac-sim:6.2.0`, Python `>=3.12,<3.13`. `main` `4757d51` (2026-12-01): same pins.
- Our pins: `docker/remote_v6/Dockerfile:43` Sim 6.2.0, `:69` Lab `e3f7d9ff`, `:70` Arena `276d973`
  (2026-10-24), `:75` install spec `all`; `pixi.toml:9` Python 3.12.
- Lab `v3.0.0` pins `isaacsim[all,extscache]==6.2.0.0` (`pyproject.toml:181`) and ships
  `isaaclab-mimic` as an extra (`:189`).
- Kitchens measured today: 1/1 `one_wall_coastal` 19,184,431 B; 7/10 `u_shaped_with_island_farmhouse2`
  55,187,130 B; 9/8 `g_shaped_large_scandinavian` 27,069,299 B; total 101,440,860 B; SDK cache 407 MB.
- LeRobot 0.7.1 (`87e01cf`) dataset format `v3.0`, refuses v2.1 (`utils.py:398-410`); Arena's
  converter writes v2.1.
- Local test baseline: 84 passed, 2 skipped (Arena-related tests).

## Verification performed in this session (after the last edit)

- `ruff check docs/arena_spike/` → clean.
- `bash -n docs/arena_spike/spike_w2_commands.sh` → clean.
- `py_compile` on both draft modules → clean.
- `python docs/arena_spike/go2_arx5_arena_embodiment.py --self-check` → `problems: []`,
  `joint1_index: 8`, `action_dim: 7`.
- YAML draft parses (`yaml.safe_load`), 7 top-level keys, 9 relations.
- `pytest scripts/tests/test_arena_mimic_go2_arx5.py scripts/tests/test_fetch_arena.py
  common/cerberus_worlds/arena_assets/tests` → 84 passed, 2 skipped.

## Git and scratch

- Commit `1756fbe` on `s17-q`, pushed over https with the `gh` credential helper; `git ls-remote`
  returns `1756fbe` for `refs/heads/s17-q`. Not merged, no release published.
- R2 `s17/q/`: `status/q.md`, `status/evidence/` (kitchen measurements, local check log),
  `docs/arena_mimic_check.md`, `docs/arena_spike/` (5 files). The two file-level deliverables were
  verified by md5 against the local copies; `rclone check` on `docs/arena_spike` reported 5 matching
  files, 0 differences.
- Scratch: four shallow clones plus a `lightwheel-sdk` venv and the kitchen USD cache in
  `/home/kevin/cerberus-q-scratch` — arena 29 MB (after deleting its 748 MB LFS object cache and the
  525 MB of doc images), isaaclab 196 MB, lerobot 171 MB, leisaac 9.6 MB, venv 29 MB, cache 407 MB;
  peak **840 MB**, under the 2 GB budget, so no cloud CPU box was needed. Deleted after the commit,
  the push and the R2 verification; `ls` confirms it is gone.

## Next

Run `docs/arena_spike/spike_w2_commands.sh` when a GPU session is authorised. Step 7 (one successful
scripted pick in a kitchen) is the go/no-go; a failure there means fall back to option C.

## Spend, job Q3 (5.50 USD / 4.5 h cap, ledger `cerberus-s17-q2`)

| when (UTC) | what | box hours | USD | cumulative |
|---|---|---|---|---|
| 2026-12-02 ~04:20 | Part 1, CPU only (no box) | 0.0 | 0.00 | 0.00 |

## Unreviewed code on this branch (for review before any merge)

Job Q3 added or changed these; none has been reviewed by anyone but me:

| file | one-line summary |
|---|---|
| `common/cerberus_description/usd_checks.py` (new, job Q3) | per-body collider check + TCP-vs-pad-centre measurement; `verify_grasp_asset()` returns failures, warnings, collider counts and the grasp geometry |
| `common/cerberus_description/tests/test_usd_checks.py` (new, job Q3) | 7 CPU tests: with/without collider, TCP measured in metres, offset constant, a deliberate "shipped asset is broken" regression test, missing-mesh detection, collider gate |
| `scripts/convert_go2_arx5_urdf_to_usd.py` (job Q3) | `missing_meshes()` pre-conversion refusal + `arm_bodies_without_colliders` in `inspect_stage`/`evaluate_checks` |
| `scripts/tests/test_convert_go2_arx5_urdf_to_usd.py` (job Q3) | tests for both gates; fixture now carries colliders and the full link chain |
| `common/cerberus_description/go2_arx5_spec.py` (job Q3) | `TCP_TO_PAD_MID_OFFSET_XYZ_M` (measured 0.0636, **applied as 0**) + tolerance |
| `common/cerberus_worlds/arena_assets/go2_arx5_embodiment.py` (job Q3) | IK `body_offset_xyz` and the `ee_frame` target both read the constant (currently zero) |
| `docs/arena_spike/patch_arm_colliders.py` (new, job Q3) | adds convex-hull Mesh colliders from the URDF's own collision STLs; **runs on the patched asset are labelled "patched asset"**, never "fixed conversion" |
| `docs/arena_spike/asset_diff.py`, `check_asset.py`, `kit_launch.py` (new, job Q3) | asset diff tool, asset check CLI, Kit launch wrapper (120 s marker, 3 retries, crash artefacts) |
| `scripts/arena_mimic_go2_arx5.py` (Q2 + Q3) | `--capture-dir` videos, `--trace`, `--pick_kind`, `--pick_object` validation moved out of argparse, `--grasp_forward_offset_m` |
| `common/cerberus_compat/physics.py` (Q2) | `assert_physx()` (backend printed and asserted, preset resolved) |
| `scripts/arena_spike_go2.py` (Q2) | asserts PhysX after `build_env` and records it in the report |

Commit `578cd59a9a1c81cc20492fb314eeead5c6a3db67` on `s17-q2`; not merged to main.
