# Track Q3 report — ARX5 grasp debug: a decision tree that runs itself

Branch `s17-q3`, worktree `/home/kevin/Documents/Projects/cerberus-q2`. Everything is under `docs/arena_spike/q3/`.
Box `cerberus-s17-q3-gpu` (id 1198108) was created 06:07:43Z and deleted 08:23:34Z (2.2642 h, 2.4602 USD); no VM and
no firewall rule remain.

**Headline: no grasp trial was executed.** The GA image on this box cannot construct an Isaac Lab environment. Stage 0
(CPU) completed and changed two beliefs; the GPU stage produced seven *measured* stack defects and no physics data.
That is the finding: the immediate blocker is the stack, not the ARX5 asset, and the Q2 failures cannot be re-read
until the stack can build an env.

## 1. Hypotheses

| # | hypothesis | test | result (label) | evidence | status |
|---|---|---|---|---|---|
| H1 | pad/finger collision missing, wrong or filtered | usd-core audit of the shipped and patched assets; hull cross-sections | shipped converted asset has **0 arm colliders**; the patch adds `convexHull` per finger whose inner face is a **31° wedge** (2.6 mm thick at the tip, 19 mm at −1.5 cm); no filtered pairs, no collision groups | `artifact_audit_shipped.json`, `artifact_audit_patched.json`, `stage0_recovery.md` | **CONFIRMED (static)**; in-sim consequence **NOT RUN** |
| H2 | fingers tunnel through the cube | S1 V1 (slow close), V2 (CCD/dt) | not executed: no env could be built | `verdict_S1.json` | **NOT RUN** |
| H3 | mimic/coupled finger lost in conversion | asset audit + Q2 traces | no `physics:mimicJoint` anywhere; two independent prismatic joints; Q2's own close logs show both fingers travelling within 1–3 mm of each other | audit; Q2 `q.md` close/lift forensics | **REFUTED** |
| H4 | gripper drive too weak / wrong mode | config diff (W2a vs current) | W2a used **5.0e3 N/m**; the Arena embodiment uses the spec default **1.0e3**; USD cap 50 N in both. S1 V4 not executed | `stage0_recovery.md` table | **OPEN** (config difference measured, effect unmeasured) |
| H5 | friction too low / combine mode differs | asset audit | both pad colliders carry **no physics material**, so the pad–cube pair uses the PhysX default and the average combine rule; the cube's own material is not in our tree | audit rows `collider.link7.material` | **OPEN** (static cause confirmed) |
| H6 | solver iterations too low | S1 V5 | not executed | — | **NOT RUN** |
| H7 | pose/frame error (mount z, TCP, yaw) | measure TCP against the pad faces in the link6 frame | pad-face centroids x=0.15335, TCP x=0.15020 → **3.15 mm**, inside the 8 mm tolerance. The old "TCP 6.4 cm past the pads" number measured the finger *joint origins*, not the pads; applying −0.0636 m is what left Q2 6.1 cm short. Mount z 0.07 vs 0.0 is real but a posture difference only | `stage0_recovery.md` §0c, `artifact_audit_*.json` | **6.4 cm claim REFUTED**; mount-z effect NOT RUN |
| H8 | success metric/frame wrong | attach test (section 7) | not reached (no env) | — | **NOT RUN** |
| H9 | GA stack regression vs W2a | build the harness env on GA; Stage 5 bisect | GA cannot build a minimal env: seven stack defects (D1–D7 below), including a Lab actuator device bug that blocks the first `step`. Stage 5 not reached | `verdict_S1.json`, `evidence/run6..10.log`, `probe5..9.log` | **CONFIRMED (stack cannot run)**; W2a comparison NOT RUN |
| H10 | base moves/sags, self-collision distorts pose | S1 with free base; base drift log | not executed | — | **NOT RUN** |
| H11 | contact sensor does not include the pads / reads nothing | read the task cfg; run the sensor | the task's sensor filters on `{ENV_REGEX_NS}/Object`, but the cubes are `Cube_1`/`Cube_2`; on GA the sensor also fails natively (`contact_view` None, warp-graph CUDA 700). Fixed the filter path in S1; the sensor stayed disabled because of the native fault | task cfg; `evidence/run8.log` | **CONFIRMED (config bug + native fault)**; pad-force measurement NOT RUN |

## 2. The seven stack defects (all MEASURED on the box, tracebacks kept)

Fixed in `q3_compat.py` unless stated; every one was needed before any env could be built.

| id | site | error | resolution |
|---|---|---|---|
| D1 | `SimulationCfg.physics` | `TypeError: must be a concrete PhysicsCfg, got PhysicsCfg` (the stack task assigns a `PresetCfg`) | collapse the preset to its concrete `PhysxCfg` |
| D2 | `articulation_data.py:1194` | `RuntimeError: kernel get_joint_acc_from_joint_vel expects wp.array, got ProxyArray` | bypass `joint_acc` (S1 does not use acceleration) |
| D3 | same kernel with `.warp` unwrapped | CUDA illegal memory access | same bypass |
| D4 | `contact_sensor.py:216/443` | `contact_view` is None; warp graph launch CUDA 700; filter `/Object` matches nothing | sensor disabled for S1; filter path bug kept as H11 evidence |
| D5 | `physx_manager.py:584` (`play`/`close` → `omni.kit.app.update()`) | process hangs; faulthandler stack captured | `SimulationApp(disable_viewport=True)` + skip the update pump |
| D6 | `actuator_collection.py:219` | `indices should be either on cpu or on the same device as the indexed tensor` on the first `write_data_to_sim` | **not fixed**; this is where S1 stopped |
| D7 | `AppLauncher` (deprecated) | exit 139 in **4/4** runs during launch | use a bare `SimulationApp` |

The image tag is `v6-ga`, built **2026-10-25**. Q2's successful Lab runs used the same tag days ago, so either the tag
was rebuilt or those runs took a different path. Flagged for Kevin; not resolvable from this box.

## 3. What we now know (MEASURED unless marked INFERRED)

1. The shipped URDF-converted asset has **no arm colliders**; the patch restores them as convex hulls of the whole
   finger STL (MEASURED).
2. That hull is a **wedge**: at the pad tip 2.6 mm thick, 1.5 cm behind it 19 mm with the inner face 3.4 mm closer to
   the cube. Closing contacts the cube on a 31° slanted face and pushes it forward — the +x displacement Q2 measured
   in q10 is consistent with this (geometry MEASURED; the causal link to the expulsion is INFERRED).
3. The TCP sits **3.15 mm** from the pad faces, not 63.6 mm. The Q2 TCP-offset "fix" was measuring joint origins, and
   applying −0.0636 m explains Q2's 6.1 cm shortfall exactly (MEASURED + arithmetic).
4. Pad colliders have **no material**; pad–cube friction is the PhysX default with average combine (MEASURED).
5. The stack task's contact-sensor filter points at a prim that does not exist, so the filtered pad→cube force was
   always empty (MEASURED config).
6. W2a's working recipe was `URDFConverter(collider_type=convex_hull, self_collision=False, zero drives)` +
   `RobotAssembler`; it is recovered from the deleted script's bytecode, not from any saved layer (MEASURED).
7. The GA image cannot construct an Isaac Lab env on this box without seven fixes and still fails at the first step
   (MEASURED; stage 5 never reached, so the W2a-vs-GA question is still open).

## 4. Best config change

**None validated.** No in-sim grasp was measured. The CPU evidence supports two changes to test first, in this order:
(a) flat pad boxes instead of the finger hull (asset `go2_arx5_padboxes.usd`, built and audited), and (b) an explicit
pad physics material with a high-friction combine. Neither has a number behind it yet; do not ship either as a default.

## 5. What is still open, ranked, with the cheapest next test

1. **Get a stack that builds an env.** Cheapest: re-check whether the `v6-ga` image was rebuilt after Q2 and pin the
   digest that Q2 actually ran on (0 USD, CPU + registry). If it must be rebuilt, one CPU-side image build on a GPU
   box: ~0.5 h, 0.55 USD.
2. **Re-run S1 unchanged on that stack** (the harness, driver, verdict logic and pad-box asset are ready):
   11 variants × 3 trials, ~35 min of box time, ~0.65 USD. This answers H1/H2/H4/H5/H6 in one launch.
3. **Fix D6** (actuator indices) if it persists on the pinned digest: patch the actuator collection to create indices
   on the control buffer's device (Q3 has the patch point, it needs one more layer: `PhysxActuatorControl`).
4. **Stage 2 pose check** (~5 min) once an env builds: the harness already has `--stage s2` mode.
5. **W2a bisect** (Stage 5) only if S1 finds nothing: ~1.2 h, 1.3 USD, and only if the W2a tree's own env builds.

## 6. Spend

| box | created (UTC) | deleted (UTC) | hours | USD |
|---|---|---|---|---|
| cerberus-s17-q3-gpu (1198108) | 06:07:43 | 08:23:34 | 2.2642 | 2.4602 |

Cumulative 2.2642 h / 2.4602 USD of the 4.5 h / 5.00 USD cap. Setup was ~20 min (driver 580, reboot, image pull,
CUDA gate `True`); the rest was the defect hunt. The box and its firewall rule are deleted; `list-vms` is empty.

## 7. Unreviewed changes to shared code

- `docs/arena_spike/q14_final.sh` — no longer sources the repo `.env` on the box; requires `RCLONE_CONFIG` and
  `Q3_R2_TARGET` (scoped rclone config). Not exercised by this track.
- `docs/arena_spike/s17q_box.sh` — same change for its R2 push and its diagnose step.

Everything else added by this track is new and lives under `docs/arena_spike/q3/` (harness, driver, verdict logic,
compat shims, audit tools, pad-box asset builder). No change was made to `common/`, `scripts/`, the Kit wrapper,
`usd_checks.py` gates or `assert_physx()`.

## 8. Stale docs

- `outputs/s17_status/q.md` (q4/part 1): "the TCP sits 6.4 cm past the pads" — measured against joint origins; the
  pad faces are 3.15 mm from the TCP.
- `docs/arena_spike/control_plan.md` §(b): "the W2a recipe lived in an unsaved session layer". The anonymous session
  layer is the empty one USD creates on open (one spec, `/`); the recipe was the deleted Python, now recovered.
- `stage0_recovery.md` §0b of this track supersedes the W2a-vs-current table in `q.md` (cube 0.052 vs 0.04 m, gripper
  5e3 vs 1e3 N/m, sensor filter bug).

## 9. Secrets

No key, token or `.env` value appeared in any output of this track. The box held only a bucket-scoped rclone config
(mode 600, mounted read-only into containers); no Hyperstack/RunPod/Vast/W&B key was copied. No rotation is needed on
this track's evidence.
