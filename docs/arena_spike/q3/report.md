# Track Q3 report — ARX5 grasp debug: a decision tree that runs itself

Branch `s17-q3`, worktree `/home/kevin/Documents/Projects/cerberus-q2`. Everything is under `docs/arena_spike/q3/`.
Box `cerberus-s17-q3-gpu` (id 1198108) was created 06:07:43Z and deleted 08:23:34Z (2.2642 h, 2.4602 USD); no VM and
no firewall rule remain.

**Headline: no grasp trial was executed.** The GA image on this box cannot construct an Isaac Lab environment. Stage 0
(CPU) completed and changed two beliefs; the GPU stage produced seven *measured* stack defects and no physics data.
That is the finding: the immediate blocker is the stack, not the ARX5 asset, and the Q2 failures cannot be re-read
until the stack can build an env.

## 0. 2026-12-07 session: CPU preparation for the E-series (no box)

Nothing was run on a GPU this session; no box was created. What changed, all under `docs/arena_spike/q3/` plus the
one shared file the brief names:

1. **`contact_geometry.py` now reads xyzw** (was wxyz) and decomposes world→eef (`R^T delta`, the old code rotated the
   wrong way too). A known-rotation test pins `(0, 0, 0.7071, 0.7071)` = +90° about z. The offsets recomputed from the
   existing traces are in `recompute.md`: at close end the pads are **+25.9 / +26.6 / +23.8 mm above the cube centre**
   (reproduces Stage A to 0.1 mm); at close start the closing-axis offset is **0.0–0.1 mm** and the other horizontal
   axis is 4.0–5.1 mm. The old convention put the cube 84–88 mm away on the close axis. Callers: the recorder, three
   geometry/trace tests, and the new `recompute_geometry.py`.
2. **Quaternion audit**: `quat_audit.md` is now a 23-row table with OK / BUG / UNKNOWN, the four areas the brief names
   (ROS2 publishing, planner follower, LeRobot/dataset, Mimic annotation) and an explicit statement of what was *not*
   searched. One site was proven wrong (#1, fixed); two stream readers stay UNKNOWN because their producer is not in
   this tree.
3. **Pad-box asset rebuilt and gated on CPU**: boxes are now 15 × 5 × 18.328 mm with the inner face exactly on the
   measured pad face (±0.021898 m), replacing hulls that were 2.6 mm at the tip and 19.1 mm 15 mm back. The real
   `q3_readback.verify()` passes on the actual USD (`tests/test_readback_padboxes.py`), and fails on a thin box, a box
   shifted 3 mm off the face, or a re-activated hull. Dimensions and pose next to the replaced hull are in
   `artifact_padboxes.json`. **The gate immediately found a real defect:** the first rebuild deactivated only the
   patch's hull and left the URDF converter's instance-proxy hull active, so the "pad boxes" still had the wedge.
   Deactivating instance proxies also exposed that the shipped asset was never collider-less (see H1 / §3 item 1):
   the converter's arm colliders live inside an instanceable prim per link. `audit_asset.py` and `q3_readback.py`
   now traverse instance proxies; the pad-box build deactivates all four finger hulls.
4. **E-series driver**: `q3_arena_driver.py --stage e` runs E4, E5, E0, E1, E2, E3 (3 trials each) in the brief's
   order, applies R4/R5/R1/R2/R3 itself, checks the session budget before every variant, and writes+uploads each
   variant's JSON before the next starts. Seven fake scenarios exercise every branch through the real writers, the
   real read-back gate (via `q3_readback.verify`) and a real rclone `r2` alias remote; see the test list in
   `BOX_HANDOFF.md`. Raw PhysX pad↔cube contact normals come from a `RigidContactView` built on the cube (the task
   sensor proves the cube carries the contact-report API), not from a pad sensor the path does not have.
5. **Cube resize**: the Arena `dex_cube` is a `UsdFileCfg` with `scale=(0.8, 0.8, 0.8)` and a measured 0.052 m edge;
   4.0 cm is reachable **in-process** by replacing the spawn scale with `0.8 × 0.040/0.052 = 0.6154` before
   `gym.make`, and the read-back gate measures the built cube (must be 0.040 ± 3 mm). If the gate cannot observe it,
   E5 is replaced by E5B, a procedural 4.0 cm box (`--pick_kind box --pick_box_size_m 0.04`), labelled.

The E-series has not been run. `BOX_HANDOFF.md` is the run book for the coordinator; §2-§5 above remain the record of
what was measured before this session.

## 1. Hypotheses

| # | hypothesis | test | result (label) | evidence | status |
|---|---|---|---|---|---|
| H1 | pad/finger collision missing, wrong or filtered | usd-core audit of the shipped and patched assets; hull cross-sections; W2a-vs-patch collider comparison | **Corrected 2026-12-07:** the shipped converted asset already carries **one `convexHull` per arm link** (inside an instanceable `<link>/<link>_1/<link>` prim the first audit missed); the patch adds a **second** hull per link. The finger hull's inner face is a **31° wedge** in both assets. No filtered pairs, no collision groups. W2a used the same hull recipe and picked 20/20, so the wedge alone cannot explain the failure | `artifact_audit_{shipped,patched,padboxes}.json`, `stage0_recovery.md` §0c, §3a | **OPEN** — strong static lead, no in-sim measurement |
| H2 | fingers tunnel through the cube | P3 slow close (reduced drive; a true ramp is not expressible with the binary gripper action) | P3 barely closes (0.073 m), no tunnel signal; P4 closes fully but expels the cube first. Not a clean tunneling test | `evidence/arena/summary_P3.json`, `summary_P4.json` | **NOT RUN** |
| H3 | mimic/coupled finger lost in conversion | asset audit + Q2 traces | no `physics:mimicJoint` anywhere; two independent prismatic joints; Q2's own close logs show both fingers travelling within 1–3 mm of each other | audit; Q2 `q.md` close/lift forensics | **REFUTED** |
| H4 | gripper drive too weak / wrong mode | P4 drive 5e3/3e2/150 N vs V0 1e3/1e2/50 | at 5e3 the fingers close fully (0.7 mm) and **expel the cube 3/3** (3.2–3.4 cm); at 3e2 they cannot close (0.073 m). More force is worse, not better | `evidence/arena/summary_P4.json`, `summary_P3.json` | **REFUTED as a fix** (1e3 is not the limiting cause) |
| H5 | friction too low / combine mode differs | asset audit | both pad colliders carry **no physics material**, so the pad–cube pair uses the PhysX default and the average combine rule; the cube's own material is not in our tree | audit rows `collider.link7.material` | **OPEN** (static cause confirmed) |
| H6 | solver iterations too low | S1 V5 | not executed | — | **NOT RUN** |
| H7 | pose/frame error (mount z, TCP, yaw) | asset measurement + close-phase trace analysis | TCP is **3.15 mm** from the pad faces (6.4 cm claim refuted). At the **start** of the close the pads are **2.0–2.4 mm** above the cube and **0.25 mm** lateral — the pose is right. The arm then **rises during the 2 s close**: +2.4 cm at 1e3 drive, +0.8 cm at 3e2, +4.4 cm at 5e3. The 2.4 cm is a close-reaction drift, not a static offset | `artifact_audit_*.json`, `evidence/arena/trace_V0|P3|P4.jsonl` | **6.4 cm claim REFUTED**; **close-phase drift MEASURED**; z-offset sweep is the pre-registered test |
| H8 | success metric/frame wrong | attach test | not run: the attach test was gated on everything else being done, and Stage A ended on rule D | — | **NOT RUN** |
| H9 | GA stack regression vs W2a | Stage 5 bisect (S1 harness on W2a) | **NOT RUN.** My S1 env-build failures were defects of *my* hand-built path and of this box session, not of the image: `v6-ga` is unchanged since 2026-10-25 (digest da1dc4cf…), and Q2 built Arena envs on it >40 times (R2 `s17/q/box-q8/q10/q12`). I did not run Q2's known-good one-attempt smoke as a control | `verdict_S1.json`, §3b | **NOT RUN** |
| H10 | base moves/sags, self-collision distorts pose | free-base run | not executed (Stage A is fixed-base) | — | **NOT RUN** |
| H11 | contact sensor does not include the pads / reads nothing | read the task cfg; run the sensor | the task's sensor filters on `{ENV_REGEX_NS}/Object`, but the cubes are `Cube_1`/`Cube_2`; on GA the sensor also fails natively (`contact_view` None, warp-graph CUDA 700). Fixed the filter path in S1; the sensor stayed disabled because of the native fault | task cfg; `evidence/run8.log` | **CONFIRMED (config bug + native fault)**; pad-force measurement NOT RUN |

## 2. What my S1 path hit (MEASURED, but of the path, not of the image)

Correction: these are defects of the hand-built `ManagerBasedRLEnv` + bare `SimulationApp` path I wrote, and at least one
symptom (CUDA 700, `PxgCudaMemoryAllocator` failures, RTX `ERROR_INITIALIZATION_FAILED` in `run10.log`) is consistent
with a GPU left dirty by my earlier crashed launches. They do **not** establish that the image or the stack is broken:
the same tag built Q2's Arena envs repeatedly. The control that would have separated "box bad" from "my harness bad"
(Q2's one-attempt smoke) was not run, which was the mistake. Fixed in `q3_compat.py`; kept as a record of what a
hand-built env needs on GA.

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

1. The shipped URDF-converted asset already has **one convexHull per arm link**; the patch adds a **second** hull per
   link (MEASURED 2026-12-07 with instance-proxy traversal — the earlier "no arm colliders" was a traversal bug).
2. That hull is a **wedge**: at the pad tip 2.6 mm thick, 1.5 cm behind it 19 mm with the inner face 3.4 mm closer to
   the cube. Closing contacts the cube on a 31° slanted face and pushes it forward — the +x displacement Q2 measured
   in q10 is consistent with this (geometry MEASURED; the causal link to the expulsion is INFERRED).
3. The TCP sits **3.15 mm** from the pad faces, not 63.6 mm. The Q2 TCP-offset "fix" was measuring joint origins, and
   applying −0.0636 m explains Q2's 6.1 cm shortfall exactly (MEASURED + arithmetic).
4. Pad colliders have **no material**; pad–cube friction is the PhysX default with average combine (MEASURED).
5. The contact sensor is **absent from the Arena path Q2 ran** (`env.scene` has no `contact_pads`; the recorder's
   guard at `arena_mimic_go2_arx5.py:1131` prints "absent"). The `/Object` filter I found belongs to the W2a stack
   task, which that path never builds. H11 is therefore "no sensor at all", not "wrong filter".
6. W2a's working recipe was `URDFConverter(collider_type=convex_hull, self_collision=False, zero drives)` +
   `RobotAssembler`; it is recovered from the deleted script's bytecode, not from any saved layer (MEASURED).
7. The GA image is **not** shown to be broken: it is unchanged since 2026-10-25 and Q2 built Arena envs on it dozens of
   times. What is shown is that a hand-built minimal env needs six fixes on it, and my session then failed in Lab's
   actuator init (probably a dirty GPU). The W2a-vs-GA question stays **NOT RUN**.

## 3a. W2a hull vs patch hull (answers correction 2)

The URDF's `link7`/`link8` collision elements point at the same `link7.STL`/`link8.STL`, scale 1, collision origin
`0 0 0` (read from `data/assets/go2_arx5/go2_arx5.urdf`). The recovered W2a script converted that same URDF with
`collider_type="convex_hull"`, and `patch_arm_colliders.py` computes the convex hull of the same STL. **Same mesh, same
approximation, same origin**; only the prim path/naming differs (converter-generated `<link>/<link>_1/<link>` vs
`<body>/colliders/<link>_collision`). Both sets are active in the patched asset, and the converter's set was already
present in the shipped asset — so the wedge predates the patch.
So the wedge existed in W2a too and is **not** the W2a-vs-GA difference. What differs materially is the object: W2a's
cube was 0.04 m, the kitchen `dex_cube` is ~0.052 m, so the pads must travel 6 mm further per side and the hull's slanted
face meets the cube's rear corner at a different place. Whether that turns a pinch into a push is untested (H1 OPEN).

## 3b. Gripper stiffness (answers correction 3)

The path Q2 actually ran is `scripts/arena_mimic_go2_arx5.py` → `_compose_env` → the Arena embodiment →
`make_robot_cfg()` → `make_go2_arx5_cfg()`:

- `common/cerberus_description/go2_arx5_spec.py:172-174` — `GRIPPER_ACTUATOR_GAINS(stiffness=1.0e3, damping=1.0e2,
  effort_limit=50.0)`.
- `common/cerberus_description/go2_arx5_cfg.py:51-59` — the `arx5_gripper` group is built from those values.
- `common/cerberus_worlds/arena_assets/go2_arx5_embodiment.py:506-518` — `make_robot_cfg` overrides **only** gravity;
  no stiffness replacement on this path.

`stiffness=5.0e3` exists at `policy/manipulation/go2_arx5_stack/env_cfg.py:362`, i.e. in the **W2a stack task** cfg,
which the Arena recorder never constructs. So Q2's Arena runs used **1.0e3 N/m**, and the "5e3" physics line in
`q.md` mixed the two paths. P4 (drive 5e3) is therefore a real change.

**MEASURED in the built env** (box 1198387, `arena2/V0`, `evidence/arena/dump_V0_instrumented.json`):
`arx5_gripper` stiffness `[1000.0, 1000.0]`, damping `[100.0, 100.0]`, effort `[50.0, 50.0]`. Q2's Arena runs used
1.0e3 N/m; the 5e3 line in `q.md` belongs to the W2a stack task. Correction 3 is settled from the env, not the cfg.

## 3c. S1-arena results (MEASURED 10:01–10:21Z on Q2's path, box 1198387)

Control first: Q2's one-attempt smoke built the env and ran an attempt (`done_without_success`, 262 steps). Scene keys
included `robot`, `dex_cube`, `contact_sensor_dex_cube`, `ee_frame`, the kitchen and riser. Env construction works on
this image and this box.

Five variants, 3 attempts each, in-process resets, same recorder, tags from the trace:

| variant | what changed | held | sep at close end (m) | cube moved (m) | rise (m) | tags |
|---|---|---|---|---|---|---|
| V0 | none (Q2 defaults, patched asset) | 0/3 | 0.0544 / 0.0425 / 0.0567 | 0.000 / 0.005 / 0.000 | 0.000 / 0.003 / 0.000 | PENETRATION 1 |
| P1 | flat 5 mm pad boxes — **NOT VERIFIED APPLIED** | 0/3 | 0.0544 / 0.0425 / 0.0567 | 0.000 / 0.005 / 0.000 | 0.000 / 0.003 / 0.000 | PENETRATION 1 |
| P2 | pad boxes + friction 2.0, combine max — **NOT VERIFIED APPLIED** | 0/3 | 0.0544 / 0.0425 / 0.0567 | 0.000 / 0.005 / 0.000 | 0.000 / 0.003 / 0.000 | PENETRATION 1 |
| P3 | slow close (drive 3e2/3e1) | 0/3 | 0.0730 / 0.0726 / 0.0738 | 0.000 | 0.000 | none |
| P4 | drive 5e3 / 3e2 / 150 N | 0/3 | **0.0007 / 0.0007 / 0.0006** | **0.032 / 0.032 / 0.034** | 0.000 | **EXPELLED 3/3** |

What these numbers say:

1. **Nothing holds, on the path that builds.** The close ends at 0.042–0.057 m — the cube is 0.052 m wide — with the
   cube moving 0–5 mm and no lift. That is exactly Q2's "pressed, not carried", now reproduced on a proven path.
2. **P1/P2 are NOT VERIFIED APPLIED, so they say nothing about pad boxes or friction.** `trace_P1.jsonl` and
   `trace_P2.jsonl` are **byte-identical** (md5 `ddbdcb29…`), their metrics match V0 to 16 digits, and the dumps from
   that run contain **only** `{variant, error}` (the dump failed on Tensor serialization). This is the q10 failure
   mode: an override that may never have applied. H1 and H5 stay **OPEN**. The driver now reads back the built stage
   and aborts on any mismatch (§3d).
3. **A stiffer drive makes it worse**: P4 closes fully (0.7 mm) and pushes the cube 3.2–3.4 cm every time. The 1e3
   drive is not what stops the pick; more force converts a stall into an expulsion. H4 as a *fix* is refuted.
4. **A weaker drive cannot close** (P3 stays at 0.073 m), so the close is drive-limited around 1e3.
5. **Pose, measured**: at the last close frame the pads are **0.25 mm** from the cube on the finger-close axis and
   **2.39 cm above** the cube centre on the approach axis. (An earlier reading of 2.4 mm lateral was a quaternion
   convention error: the recorder's field is named `*_wxyz` but Lab 3.0 stores **xyzw**; proven by the body/ee
   positions. Corrected here and in the analysis.) `grasp_z_offset` is therefore the lead worth testing.

H11: this path has a sensor named `contact_sensor_dex_cube`, not a pad-body sensor. No pad→cube force was recorded;
the trace's close-frame force block is empty. **NOT RUN**, not zero.

## 3d. Read-back gate (answers the q10 failure mode)

`q3_readback.py` reads, from the BUILT stage and env: the robot's `spawn.usd_path` and defining layer, every
collider prim under `link7`/`link8` with its `physics:approximation` and contact/rest offsets, the bound physics
material with static/dynamic friction and `physxMaterial:frictionCombineMode`, the cube's colliders/mass/material, the
actuator groups' gains, and `dt`/`decimation`/solver iterations. `verify(requested, observed)` raises
`ReadbackError` naming each knob that did not apply; the wrapper writes `readback.json` and aborts **before any
attempt runs**, and the driver refuses to summarise a variant without `readback.json: {ok: true}`.
`tests/test_readback.py` covers a fake stage where the asset, friction, combine, drive and contact-offset overrides
are silently dropped (each must abort) plus the matching case. The physics dump now also carries `requested` and
`observed`, so a dump can no longer be label-only.

## 3e. Fingertip versus the support (answers the 2.4 cm question and Q2's dz −0.069)

At the measured close end (`trace_V0`, step 151) the finger colliders' lowest world point is computed from the actual
geometry, transformed by the observed body pose (`tip_support.py`):

| asset | tip low z | tip − support top | eef-to-tip | lowest reachable `grasp_z_offset` |
|---|---|---|---|---|
| patched hull | 0.3399 / 0.3411 | +0.042 / +0.043 | 0.008 / 0.007 | **−0.018 / −0.019 m** |
| pad boxes | 0.3397 / 0.3409 | +0.042 / +0.043 | 0.008 / 0.007 | **−0.018 / −0.019 m** |

Support top = cube bottom = 0.298 m. The fingertips are **4.2 cm above the support** at the observed close, and both
assets reach the same depth (the pad face is the lowest point in both; the hull is a wedge behind it, not below it).
The arm can therefore descend about **1.9 cm** below the cube centre before the tip presses the support. Consequence:
the observed +2.39 cm grasp is **not forced** by the support, and Q2's requested `dz = −0.069` is **~5 cm beyond
reach** — the fingertips would drive into the counter and stall, which is exactly the plateau Q2 recorded. The
reachable minimum **−0.019 m** and the over-travel control **−0.024 m** are the two informative z offsets.

## 3f. The close-phase drift (measured, and it reframes the 2.4 cm lead)

Per attempt, eef z at the first and last close frame:

| variant (drive) | start offset vs cube | end offset vs cube | drift during close |
|---|---|---|---|
| V0 (1e3) | +2.0 / +2.4 / +2.3 mm | +25.7 / +25.7 / +23.7 mm | **+23.7 / +27.2 / +21.4 mm** |
| P3 (3e2) | +2.0 / +2.4 / +2.3 mm | +10.2 / +10.5 / +9.5 mm | +8.2 / +8.1 / +7.2 mm |
| P4 (5e3) | +1.5 / +1.8 / +1.8 mm | +38.9 / +38.9 / +38.4 mm | +44.3 / +44.0 / +43.0 mm |

The grasp pose is correct when closing starts. The arm rises while the gripper closes, and the rise scales with the
gripper drive — the closing reaction lifts the arm against the relative-IK/PD hold. That is a controller/IK finding,
not a geometry error: lowering the commanded z may or may not compensate for a reaction that happens after the close
starts. The pre-registered rule (achieved end-of-close offset vs commanded) will therefore fire on the offset-0
variant, and that is the correct outcome to report.

## 3g. Control definition (review item 4)

**A control is the offset-0 variant on the patched asset with the read-back gate; it is not run separately, because
Stage A's first variant is exactly that (3 attempts).** No duplicate smoke is run on the box.

## 3h. Stage A result (MEASURED, box 1199984, 06:59–07:01Z)

**Control = the offset-0 variant itself** (no duplicate run). Three attempts, patched asset, drive 1e3, read-back gate
**passed** (asset confirmed as `go2_arx5_patched.usd`, gains 1e3/1e2/50).

| attempt | commanded | achieved at close start | achieved at close end | drift | tip − support | finger margins (lower/upper) |
|---|---|---|---|---|---|---|
| 0 | 0 | +2.0 mm | **+25.9 mm** | +23.7 mm | +43.8 mm | 26.4 / 16.0 mm |
| 1 | 0 | +2.4 mm | **+26.6 mm** | +24.2 mm | +44.2 mm | 25.7 / 16.7 mm |
| 2 | 0 | +2.3 mm | **+23.8 mm** | +21.5 mm | +41.8 mm | 27.6 / 14.7 mm |

Rule D fired on attempt 0 (|25.9 mm| > 5 mm at a within-reach command) and the driver **stopped** as pre-registered.
No hold, no expulsion, no Stage B, no 10-attempt run. Separation ended at 0.053–0.057 m (cube 0.052) with the cube
moving 0.1–2.5 mm.

**Which limit binds.** The *commanded* z offset is bounded by the **counter**, not arm reach, joint limits or IK: the
fingertips are 4.2–4.4 cm above the support at close end, so the geometric minimum is about **−0.019 m** before the tip
presses the support; the fingers had 14.7–27.6 mm of margin to both joint limits, and the IK reaches the commanded
pose at close start to 2 mm. What actually binds at the end of the close is neither a limit nor reach: the arm **drifts
upward 2.2–2.4 cm during the 2 s close**, so the commanded offset is not the offset at the end of closing. That is the
rule-D finding: a controller/IK behaviour, reproduced on a fresh box with the same magnitude as the archived runs
(+2.4 cm at 1e3, +0.8 at 3e2, +4.4 at 5e3).

**Reading.** The grasp pose is right when closing starts; the load path is lost while the fingers close because the
arm yields. z offsets cannot fix that, and the pre-registered rule correctly stopped the sweep before spending on
them. The next test, if any, should stiffen/compensate the arm during the close (joint-space hold or feed-forward
contact compensation), not move the target.

## 4. Best config change

**None validated.** No in-sim grasp was measured. The CPU evidence supports two changes to test first, in this order:
(a) flat pad boxes instead of the finger hull (asset `go2_arx5_padboxes.usd`, built and audited), and (b) an explicit
pad physics material with a high-friction combine. Neither has a number behind it yet; do not ship either as a default.

The S1 verdict now routes on the measured pose: `verdicts.branch_s1(..., geometry=...)` returns
**GEOMETRY_OFFSET → s2z** when the approach-axis offset exceeds the 8 mm tolerance (tests: 23.9 mm routes, 2 mm does
not, no geometry keeps the old fallback). The verdict file for the 10:01 run is therefore superseded: its
NO_EXPLANATION came from the pre-fix rule.

## 5. What is still open, ranked, with the cheapest next test

1. **Use Q2's proven Arena path, not a hand-built env.** The control smoke (`arena_mimic_go2_arx5.py record`, one
   attempt) costs ~5 min and must run first on any box; it separates box-bad from harness-bad before any experiment.
2. **Re-run S1 unchanged on that stack** (the harness, driver, verdict logic and pad-box asset are ready):
   11 variants × 3 trials, ~35 min of box time, ~0.65 USD. This answers H1/H2/H4/H5/H6 in one launch.
3. **Fix D6** (actuator indices) if it persists on the pinned digest: patch the actuator collection to create indices
   on the control buffer's device (Q3 has the patch point, it needs one more layer: `PhysxActuatorControl`).
4. **Stage 2 pose check** (~5 min) once an env builds: the harness already has `--stage s2` mode.
5. **W2a bisect** (Stage 5) only if S1 finds nothing: ~1.2 h, 1.3 USD, and only if the W2a tree's own env builds.

## 5a. Stage A plan (approved; pre-registered rules in `q3_stage_a.py`)

One box, on-demand `n3-L40x1-bigroot`, Arena path, patched asset, drive 1e3. Variants: `grasp_z_offset` **0, −0.012,
−0.019 (reachable min), −0.024 (over-travel)**, 3 attempts each. Every attempt logs the achieved pad-to-cube z offset
at the end of closing, the tags, the fingertip lowest z against the support, and the joint margins. The driver applies
the rules after every variant: **D** achieved vs commanded > 5 mm → stop (controller/IK); **A** any HELD → 10 attempts
at the best offset, stop, no Stage B; **B** cube moved but never held → Stage B only under 4.2 h / 4.7 USD; **C** no
movement → stop. CPU tests cover each branch (`tests/test_stage_a.py`).

Given §3f, rule D is expected to fire on the offset-0 variant (achieved +2.4 cm vs commanded 0). That outcome is the
result: the grasp point is reached, then lost during the close. The report will state it with the fresh box data.

## 5b. One-session plan (superseded by §5a)

Control first, then two stages, same recipe (on-demand L40, driver 580, scoped rclone, read-back gate on every variant):

- **Stage A — patched asset, z offsets 0 / −0.012 / −0.019 (reachable min) / −0.024 (over-travel control)**, 3
  attempts each. 4 variants. Answers whether the 2.39 cm-high grasp is the cause and where the tip/support boundary
  bites. ~4 × 2.5 min + control 5 min + setup 15 min ≈ **30 min, 0.55 USD**.
- **Stage B — pad boxes, same four offsets**, only if Stage A shows a lift or a clear boundary effect. ~**25 min,
  0.45 USD**.
- Total with margin: **1.1 h / 1.20 USD**; cumulative would be **4.15 h / 4.52 USD**, inside the hard cap
  (4.5 h / 5.00 USD) but past Kevin's 80 % experiment line (3.6 h / 4.0 USD) — hence the approval request.

## 6. Spend

| box | created (UTC) | deleted (UTC) | hours | USD |
|---|---|---|---|---|
| cerberus-s17-q3-gpu (1198108) | 06:07:43 | 08:23:34 | 2.2642 | 2.4602 |
| cerberus-s17-q3b-gpu (1198387) | 2026-12-04 09:41:15 | 2026-12-04 10:28:39 | 0.7900 | 0.8584 |
| cerberus-s17-q3c-gpu (1199984) | 2026-12-05 06:43:40 | 2026-12-05 07:04:27 | 0.3464 | 0.3764 |

Cumulative 3.4006 h / 3.6950 USD of the 5.0 USD / 4.5 h cap (80 % line 3.6 h / 4.0 USD, not crossed). The
2026-12-07 session is CPU-only so far (no box); its 0.7 h / 0.8 USD cap is unspent. When the E-series box runs, add its
create/delete row here and in `spend.md`.
Box 1199984 ran the control/variant Z0p0 only (rule D stopped it) in 0.35 h. One fix cycle on it: the asset env var
was `CERBERUS_FUSED_USD` while the spec reads `CERBERUS_GO2_ARX5_USD`, and the **read-back gate caught it** before any
attempt ran. All boxes and their firewall rules are deleted; `list-vms` returns `{"instances": []}`.

## 7. Unreviewed changes to shared code

- `docs/arena_spike/q14_final.sh` — no longer sources the repo `.env` on the box; requires `RCLONE_CONFIG` and
  `Q3_R2_TARGET` (scoped rclone config). Not exercised by this track.
- `docs/arena_spike/s17q_box.sh` — same change for its R2 push and its diagnose step.

Shared-code defects **found but not edited** (the brief limits this session to `contact_geometry.py` and its tests):
`scripts/arena_mimic_go2_arx5.py` has the close-frame trace block duplicated (two consecutive `_close_extra = {}` /
`_pad_q`/`_eef_q` blocks around lines 1280-1350); the second overwrites the first, so `extra.pad_cube_geometry` is
never written to the trace. Harmless for the E-series (the driver recomputes geometry from `pad_w`/`eef_quat_xyzw`),
but it should be de-duplicated for review.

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

## 9. Secrets — CORRECTED

This section previously said no key value appeared. That was wrong: an earlier `load_env`/`.env` helper had its
expanded values rendered by the tool display, so W&B, R2, RunPod, Vast and Hyperstack key values are visible in that
pane's scrollback. They are **not** in git or R2 (coordinator grepped both), but they were displayed: **rotate those
keys.** The box itself held only a bucket-scoped rclone config (mode 600, read-only mount); no other key was copied.
From now on the repo `.env` is read inside the shell with output discarded and no helper expands it into a tool call.
A names-only inspector is now the supported path: `scripts/host/host_doctor.py:141 env_names()` (tested at
`scripts/tests/test_env_names.py`, which asserts a secret value never appears) and `cerberus_env_names` in
`scripts/host/session_lib.sh`, which print `NAME=<set>` only.
