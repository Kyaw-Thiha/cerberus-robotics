# Track Q3 final report — E4 repeats, E0 isolates the cube, E2 (the wedge test) did not run

Branch `s17-q3`, worktree `/home/kevin/Documents/Projects/cerberus-q2`, 2026-12-07. Paths are relative to
`docs/arena_spike/q3/` unless they start with `common/` or `scripts/`. Box evidence for this run is committed under
`evidence/box_1204088/`; the laptop copy is `/home/kevin/cerberus-results/q3_e`.

**Headline: two of the six fixed variants produced real physics.** On box `cerberus-s17-q3f-gpu` (id 1204088) **E4**
(patched asset, normal cube) rose **23.7 / 26.0 / 21.3 mm** during the close (mean **23.67**, range 4.7), 0/3 held,
no tags — it **repeats Stage A**, and its close-end pad-face offsets match Stage A's to the last float. **E0** (same
asset, no cube) rose **2.4 / 2.4 / 1.4 mm** (mean **2.07**, range 1.0), 0/3 held; the read-back confirms the cube was
kinematic and 0.923 mm wide. So the ~24 mm rise **requires cube contact**; it is not an arm-only artefact. The decisive
**E2** (flat pad boxes, normal cube) did **not run**: E1, E2 and E3 each died in ~2.3 s with
`torch.cuda.init() -> RuntimeError: No CUDA GPUs are available` while `nvidia-smi` reported a healthy L40 and `dmesg`
held no Xid or bus-drop. E5 was refused by the read-back gate (the resize over-shrank because the cube's true edge is
**0.048 m**, not 0.052), E5B hit a known contact-sensor defect on the procedural box, and no video exists. H1 (the
wedge) is therefore **still open**; H7's "arm alone" version is **refuted by E0**.

## 1. Hypotheses H1-H11 (MEASURED / INFERRED / NOT RUN)

| # | hypothesis | test | result and label | evidence |
|---|---|---|---|---|
| H1 | pad/finger collision missing, wrong or filtered | static audit; **E2 flat pad boxes** in sim | **Static part MEASURED:** one `convexHull` per arm link in the shipped asset (inside an instanceable proxy), a second patch hull per link, the finger hull is a 31° wedge (2.6 mm at the tip, 19.1 mm 15 mm back), no filtered pairs/groups. **The in-sim discriminator (E2) is NOT RUN** (CUDA failure), so the causal link to the failure is still **INFERRED**. E0 shows contact is required, not which surface | `artifact_audit_{shipped,patched,padboxes}.json`, `stage0_recovery.md` §0c/§3a, `evidence/box_1204088/` |
| H2 | fingers tunnel through the cube | P3 slow close; contact normals | **NOT RUN:** P3/P4 were not a clean tunneling test; the pad↔cube contact probe failed on this box (`prims not found`), and `contact_normals.jsonl` is 0 bytes for every variant | `evidence/arena/summary_P3.json`, `evidence/box_1204088/E4/trace.jsonl` |
| H3 | mimic/coupled finger lost in conversion | asset audit + Q2 traces | **MEASURED / REFUTED:** no `physics:mimicJoint`; two independent prismatic joints; both fingers travel together | `artifact_audit_*.json`, §9 |
| H4 | gripper drive too weak / wrong mode | P4 5e3/3e2/150 N vs V0 1e3/1e2/50 | **MEASURED / REFUTED as a fix:** 5e3 closes fully (0.7 mm) and expels the cube 3/3 (3.2-3.4 cm); 3e2 cannot close | `evidence/arena/summary_P4.json`, `summary_P3.json` |
| H5 | friction too low / combine mode differs | static audit; PF variant | **Static part MEASURED:** pad colliders carry **no physics material** (PhysX default, average combine). The in-sim PF test is **NOT RUN** | audit rows `collider.link7.material`; `q3_e_rules.py` PF |
| H6 | solver iterations too low | solver variant | **NOT RUN** | — |
| H7 | pose/frame error, or the arm alone | static pose; **E4 vs E0** | **MEASURED:** TCP is 3.15 mm from the pad faces; the close-axis offset is 0.02-0.13 mm at the last close frame (pose is right). **E4 23.67 mm vs E0 2.07 mm**: without the cube the rise collapses, so the rise is **contact-driven, not arm-only**. Whether the arm yields under contact (the "held stiffer" E3 test) is **NOT RUN** | `evidence/box_1204088/E4|E0/`, `artifact_audit_*.json`, `recompute.md` |
| H8 | success metric/frame wrong | attach test | **NOT RUN** | — |
| H9 | GA stack regression vs W2a | W2a bisect | **PARTLY MEASURED:** the same image built and ran the Arena path again on this box (E4 and E0, in-process resets), and on box 1198387. No regression is visible; the W2a bisect is **NOT RUN** | §9, `evidence/box_1204088/` |
| H10 | base moves/sags, self-collision distorts pose | free-base run | **NOT RUN** (all runs are fixed-base) | — |
| H11 | contact sensor does not include the pads / reads nothing | sensor cfg; raw contact probe | **MEASURED:** the Arena path has no pad sensor (`contact_sensor_dex_cube`, no `contact_pads`). The raw PhysX `RigidContactView` probe was attempted on E4/E0 but returned `RuntimeError: prims not found (cube=None, pads=[None, None])`; **pad-cube normals are NOT RUN, not zero** | `physics_dump.json`, `E4/trace.jsonl`, `q3_contacts.py` |

## 2. E-series results

### Box and timeline

Box `cerberus-s17-q3f-gpu` (1204088), created **2026-12-07T18:33:12Z**, deleted **19:02:28Z**. `prep` at 18:44:06Z:
assets md5-verified, `torch cuda True NVIDIA L40`, `pxr.Usd/UsdPhysics import ok`, `WARN PhysxSchema absent in this
bare interpreter`, `PREP_OK_WITH_WARNINGS`. **No Kit startup crash occurred** (every launch shows `crashes=0`), so the
v2 retry was not needed.

| variant | time | launch | result |
|---|---|---|---|
| E4 | 18:44:07-18:46:33 | 1, 145.3 s | **3 trials** |
| E5 | 18:46:38-18:47:13 | 1, 35.3 s | read-back refused the resize |
| E5B | 18:47:17-18:47:53 | 1, 35.8 s | sensor defect on the procedural box |
| E0 | 18:47:57-18:49:43 | 1, 106.4 s | **3 trials** |
| E1 | 18:49:48 | 1, 2.3 s | CUDA failure |
| E2 | 18:49:54 | 1, 2.3 s | CUDA failure |
| E3 | 18:50:00 | 1, 2.4 s | CUDA failure |

### Per-variant, per-trial (MEASURED)

| variant | trial | rise (mm) | held | tags | sep end (m) | cube disp (m) | achieved pad-face offset (mm) | arm tracking (rad) |
|---|---|---|---|---|---|---|---|---|
| E4 | 0 | **23.7** | no | none | 0.05439 | 0.0001 | +25.86 | 0.03782 |
| E4 | 1 | **26.0** | no | none | 0.05300 | 0.0025 | +26.59 | 0.04082 |
| E4 | 2 | **21.3** | no | none | 0.05690 | 0.0001 | +23.81 | 0.03747 |
| E0 | 0 | **2.4** | no | none | 0.00825 | 0.0 | +1.70 | 0.00541 |
| E0 | 1 | **2.4** | no | none | 0.00824 | 0.0 | +1.70 | 0.00541 |
| E0 | 2 | **1.4** | no | none | 0.00852 | 0.0 | +1.45 | 0.00563 |
| E5 | — | — | — | — | — | — | — | **NOT RUN** (read-back) |
| E5B | — | — | — | — | — | — | — | **NOT RUN** (sensor defect) |
| E1 | — | — | — | — | — | — | — | **NOT RUN** (CUDA) |
| E2 | — | — | — | — | — | — | — | **NOT RUN** (CUDA) |
| E3 | — | — | — | — | — | — | — | **NOT RUN** (CUDA) |

E4 summary: mean **23.67 mm**, range **4.7**, 0/3 HELD, all tags 0, mean separation 0.05476 m, mean cube displacement
0.9 mm, cube z rise mean 1.4 mm. E0 summary: mean **2.07 mm**, range **1.0**, 0/3 HELD, all tags 0, mean separation
0.00834 m, cube displacement 0, cube z rise 0. The cube's measured edge is **0.048 m** (read-back z extent), so E4's
close ends 5.4-6.9 mm wider than the cube with the cube essentially unmoved — the same "pressed, not carried" state
as Stage A.

### The three readings that matter

1. **Stage A repeats.** E4's per-trial metrics are **identical** to Stage A's trace parsed with the same code:
   rise 23.7 / 26.0 / 21.3 mm, close-end pad-face offsets +25.8637 / +26.5895 / +23.8147 mm, separation
   0.05439 / 0.05300 / 0.05690 m. The mean eef rise is 23.67 mm. A new box, the same asset and controller, the same result;
   R4 did not fire (26.0 >= 10 mm). The failure is reproducible, not a one-box accident.
2. **The rise needs the cube.** E0 (no cube: kinematic, colliders effectively gone, 0.923 mm edge) rises **2.07 mm**
   against E4's **23.67 mm**. The close ends at 8.3 mm of finger separation instead of 54.8 mm because there is nothing
   between the pads. This refutes "the arm rises during the close on its own"; the rise is a reaction to cube contact.
   It does not yet say whether the contact is the wedge or the flat pad faces — that is E2.
3. **E2 is the missing test.** E1, E2 and E3 never ran (CUDA), so the wedge hypothesis (H1) has no in-sim
   discriminator, and E3's arm-hold test is also absent. The next run should buy E2 before anything else.

### E5: the resize mechanism works; the assumed cube edge was wrong

E5's read-back refused `cube_edge_m: requested 0.04, observed 0.03692307829856878`. The built default cube's z
extent is **0.048000000715255786 m** (E4 read-back), and the resize applied exactly `0.048 × 0.6153846/0.8 =
0.0369231`. So (a) the in-process scale override **does** apply, and (b) the driver's assumed base edge **0.052 m was
wrong** (it had been inferred from rest height). With the measured 0.048 m base, 4.0 cm needs a scale factor of
0.040/0.048 and the gate would pass. This is a CPU-side constant correction, not a physics result; E5 remains NOT RUN.

E5B (the procedural 4.0 cm box fallback) failed at env construction with the known procedural-box defect:
`Sensor at path '/World/envs/env_[^/]+/pick_box' could not find any bodies with contact reporter API`. The
coordinator's instruction is not to chase it; E5B is NOT RUN.

### E1/E2/E3: the CUDA failure, exactly

Each died in ~2.3 s at Kit startup:

```
torch.cuda.init() -> torch._C._cuda_init() -> RuntimeError: No CUDA GPUs are available
```

E1 at 18:49:48Z, E2 18:49:54Z, E3 18:50:00Z, after E4 (18:46:33) and E0 (18:49:43) had run normally. A second driver
invocation at 18:58:56 reproduced the same failure in 2.3 s. GPU health at **18:58:33Z**: driver 580.196.11, L40,
41 °C, 79 W / 300 W, **926 MiB / 46068 MiB**, 1 % util, persistence On, ECC enabled, no MIG. `dmesg` shows **no Xid and
no "fallen off the bus"**; the only NVRM line is the module load at 18:38:55. A fresh container's torch saw no CUDA
while `nvidia-smi` was healthy and the driver log held no fault. The cause is **not known**; it is not a startup
crash (no `blas_thread_shutdown`, no SIGSEGV) and not a video OOM (the video started at 18:50:13, after these
failures). Evidence: `evidence/box_1204088/{E1,E2,E3}/run.log`, `gpu_health.txt`.

### Contact normals and the second invocation

- `contact_normals.jsonl` is **0 bytes** for every variant. Each E4/E0 trial's trace carries
  `pad_cube_contacts.available=false, error="RuntimeError: prims not found (cube=None, pads=[None, None])"`, so the
  pad↔cube normals are **NOT RUN**, not zero. The probe's prim lookup is fixed after the run (stage-wide name
  fallback, CPU-tested).
- The results directory's `verdict_E.json` is from the **second** driver invocation (18:58:56, launched with
  `--only E2,E3`). That invocation actually reran the whole fixed series because `run_e_series` ignored `--only`; its
  E4/E0 launches crashed with CUDA, but the launcher counted them successful because the first run's
  `report.json`/`trace.jsonl` were already on disk. **The E4/E0 numbers in that verdict are the first run's trace, not
  new physics.** Both defects (`--only` ignored, stale artefacts counted) are fixed after the run and CPU-tested.

### CPU verification of the machinery (synthetic — NOT measurements)

| check | result | evidence |
|---|---|---|
| `pytest docs/arena_spike/q3/tests common/cerberus_compat/tests` | **211 passed, 2 skipped** | `evidence/session_prep/tests.txt` |
| full fake driver, default scenario | R4 does not fire, R5 = H1 support, R2 path runs PZ_m12/PZ_m19/BEST10, verdict `WEDGE_CONFIRMED`, video plan E4+BEST10 | `evidence/session_prep/verdict_E_fake_default.json` |
| startup-crash retry | crash then success (trials still 3), crash x3 -> NOT RUN, non-crash failure not retried, stale artefacts rejected, budget stops a relaunch, E4 crash x3 stops / others continue | `tests/test_q3_launch.py`, `tests/test_e_crash_handling.py` |
| `--only` | runs exactly the requested fixed variant(s) | `tests/test_e_crash_handling.py` |
| contact-probe prim lookup | direct cfg path and stage-wide fallback both resolve | `tests/test_q3_contacts_lookup.py` |
| pad-box read-back gate on the real USD | passes; fails on a thin box, a 3 mm-shifted box, a re-activated hull | `tests/test_readback_padboxes.py` |
| attribute preflight | 24/24 chains, 25/25 including the q3 files | `evidence/preflight_ga_api{,_q3}.txt` |

## 3. Quaternion audit table

Convention hub: `common/cerberus_compat/quat.py` (internal **wxyz**, Lab order detected per version; Lab 3.0 =
**xyzw**). Status is by the *source* of the data, not the field name. Full notes and searches: `quat_audit.md`.

| # | site | assumes | source | status |
|---|---|---|---|---|
| 1 | `common/cerberus_compat/contact_geometry.py` | xyzw (was wxyz) | Lab 3.0 recorder | **OK (was BUG; fixed 2026-12-07)** |
| 2 | `common/cerberus_compat/quat.py:41-87` | explicit wxyz<->xyzw | any | OK |
| 3 | `scripts/arena_mimic_go2_arx5.py:1062-1101` trace writer | xyzw | Lab tensors | OK |
| 4 | `scripts/arena_mimic_go2_arx5.py:815-821` env pose | xyzw | Lab `root_quat_w` | OK |
| 5 | `scripts/arena_mimic_go2_arx5.py:431-440` yaw/grasp compose | order-agnostic (Lab math) | Lab tensors | OK |
| 6 | `scripts/arena_mimic_go2_arx5.py:1099-1242` close/lift trace | xyzw via Lab API | Lab tensors | OK |
| 7 | `docs/arena_spike/q3/q3_arena_driver.py` `_rot_axis_xyzw` | xyzw | recorder trace | OK |
| 8 | `docs/arena_spike/q3/tip_support.py` | xyzw | recorder trace | OK |
| 9 | `scripts/record_scripted_demos_go2_arx5.py:438-470` | Lab XYZW | Lab tensors | OK |
| 10 | `policy/manipulation/go2_arx5_stack/mimic_env.py:11-141` | Lab XYZW (`PoseUtils`) | Lab obs | OK |
| 11 | `common/cerberus_description/sensors/sensor_configs.py:32-33` | wxyz -> `to_isaac` | config | OK |
| 12 | `common/cerberus_description/identity.py:151,188,287` | wxyz | URDF/contract | OK |
| 13 | `planning/interfaces/conversions.py:34-54` | ROS xyzw | ROS messages | OK |
| 14 | `slam/slam/ground_truth/ground_truth_node.py:28,39` | field named xyzw | upstream producer | **UNKNOWN** — producer not traced |
| 15 | `scripts/host/streams_to_rosbag.py:102,118,207-209` | wxyz -> ROS xyzw | old-stack npz | **UNKNOWN for new data** |
| 16 | `scripts/host/icp_odometry_npz.py:65,184`, `kiss_icp_npz.py:47,80`, `lidar_validity.py:156` | wxyz | old-stack streams | **UNKNOWN for new data** |
| 17 | `scripts/host/clip_qa.py:669-690,773` | wxyz | mcap/clip source | **UNKNOWN** |
| 18 | `common/cerberus_eval/camera_rig.py:85-100` | wxyz, internally consistent | its own `quat_from_matrix` | OK |
| 19 | `scripts/host/penetration_audit.py:34,59,101` | xyzw | sim poses | OK |
| 20 | `scripts/host/link_penetration_audit.py:37,44` | xyzw | sim poses | OK |
| 21 | `scripts/render_data_panel.py:34,287` | xyzw | sim poses | OK |
| 22 | `planning/eval/planner_vs_sim.py:21,57` | xyzw | sim poses | OK |
| 23 | `quat.py` consumers (`from_isaac`/`to_isaac`) | explicit | — | OK |

**Exhaustive? No.** Scope and gaps are stated in `quat_audit.md`: the LeRobot packaging step is not in this tree, the
installed Lab packages and `third_party/` were not searched, the ground-truth/clip stream producers (rows 14-17) are
untraced, and rows 19-22 have no known-rotation test. The planner follower has no quaternion code; Mimic annotation
and the HDF5/LeRobot writers are order-agnostic or store Lab tensors verbatim.

## 4. Video

**No video and no stills exist.** The E4 recording started at **18:50:13Z** and produced neither an `.mp4` nor a
`.png`; after ~8 minutes the log was full of

```
[omni.rtx] VkResult: ERROR_OUT_OF_DEVICE_MEMORY
[omni.rtx] vkAllocateMemory failed ... Out of GPU memory allocating resource 'RM-Pooled Buffer Memory'
```

and `video/E4/report.json` said `passed: false, "incomplete (still running or killed)"`. The coordinator had the
operator kill the video and its parent at 18:58:4xZ so its lower-resolution retry could not start; no retry was made.
`video_plan.json` had listed E4 and E2, but E2 never produced a measurement to film.

What the videos would have shown: E4's close and lift (the arm rising during the 2 s close) and E2's flat pad boxes
next to the cube. What they do and do not show: there are no files, so they show nothing; had they been recorded, the
design had a close side view with the closing axis in frame plus a wide view, no force/normal overlay, and no
collider-visualisation overlay.

## 5. Open hypotheses and the cheapest next test (ARX5 only)

Track headroom after this box: **0.2201 h / 0.3496 USD**. That is one short box, one experiment (plus setup, and only
with a cached image); there is no room for a full six-variant run, a bisect, or a video.

| rank | open question | cheapest next test | box h | USD | note |
|---|---|---|---|---|---|
| 0 | why did a fresh container's torch see no CUDA after two successful Kit runs? | in the **same** container, before Kit: `nvidia-smi -L` **and** `python -c "import torch; print(torch.cuda.is_available())"`; if false, recreate the container / restart the host driver. Free diagnosis, then **E2 only** | 0.10-0.18 | 0.11-0.20 | a failed CUDA check must stop the box, not burn the headroom |
| 1 | **H1: is the wedge the cause?** | **E2 alone** (pad boxes + normal cube), 3 trials, no E5/E5B/video | 0.12-0.18 | 0.13-0.20 | the missing discriminator; compare its rise with E4's 23.67 mm |
| 2 | H7: does a stiffer arm hold? | **E3 alone** (arm x3 + cube), 3 trials, only if E2 shows the rise is contact-driven | 0.12-0.18 | 0.13-0.20 | after E2; E0 already removed the arm-only explanation |
| 3 | H1/E5: 4.0 cm cube interaction | **E5 alone** with the corrected base edge 0.048 (scale 0.8 × 0.04/0.048), gated | 0.12-0.18 | 0.13-0.20 | the mechanism is measured; only the constant was wrong |
| 4 | H11/E2: raw pad↔cube normals | probe now falls back to a stage-wide prim scan; run it with E2 | +0 | +0 | code fixed and CPU-tested; no extra box time |
| 5 | H9 stack bisect / H2 tunneling / H8 / H10 | not affordable at 0.22 h; do not start | >1.0 | >1.1 | revisit only if the cap is raised |

Recommendation: **ARX5 only**, and spend the remaining headroom on rank 0 + E2. Do not run E5B, the video, or the
bisect with this budget.

## 6. Spend (ledger timestamps, measured)

Rate 1.086559 USD/h. Times UTC.

| box | id | created | deleted | hours | USD | cumulative h | cumulative USD |
|---|---|---|---|---|---|---|---|
| q3 | 1198108 | 2026-12-04 06:07:43 | 2026-12-04 08:23:34 | 2.2642 | 2.4602 | 2.2642 | 2.4602 |
| q3b | 1198387 | 2026-12-04 09:41:15 | 2026-12-04 10:28:39 | 0.7900 | 0.8584 | 3.0542 | 3.3186 |
| q3c | 1199984 | 2026-12-05 06:43:40 | 2026-12-05 07:04:27 | 0.3464 | 0.3764 | 3.4006 | 3.6950 |
| q3d | 1203985 | 2026-12-07 17:41:40 | 2026-12-07 17:50:00 | 0.1390 | 0.1510 | 3.5396 | 3.8460 |
| q3e | 1204007 | 2026-12-07 17:51:26 | 2026-12-07 18:06:35 | 0.2525 | 0.2744 | 3.7921 | 4.1204 |
| q3f | 1204088 | 2026-12-07 18:33:12 | 2026-12-07 19:02:28 | 0.4878 | 0.5300 | **4.2799** | **4.6504** |

* **Track total: 4.2799 h / 4.6504 USD of the 4.5 h / 5.0 USD cap** — 95.1 % of the hours, 93.0 % of the dollars.
  **Headroom: 0.2201 h / 0.3496 USD.**
* **2026-12-07 day (q3d + q3e + q3f): 0.8793 h.** The ledger rows sum to **0.9554 USD** (0.1510 + 0.2744 + 0.5300),
  which is also the track delta (4.6504 − 3.6950). The supplied session figure of **1.1110 USD** is not the sum of the
  rows and appears to double-count q3d (0.9554 + 0.1510 ≈ 1.1064); the rows and the track delta are used here.
* Caps as applied: q3d + q3e used 0.3915 h / 0.4254 USD of the 0.7 h / 0.8 USD session cap; q3f used 0.4878 h /
  0.5300 USD of the following 0.6 h / 0.65 USD cap. The combined day (0.8793 h / 0.9554 USD) would exceed the earlier
  0.7 h / 0.8 USD cap if it were applied to both sessions together; neither individual session did.
* No VM remains; every firewall rule went with its box.

## 7. Unreviewed changes to shared code, and track-code defects

Shared code:
- `common/cerberus_compat/contact_geometry.py` — reads xyzw and decomposes world->eef; known-rotation test added.
- `common/cerberus_compat/tests/test_contact_geometry.py` — its tests, rewritten for xyzw.
- `docs/arena_spike/q14_final.sh` (earlier) — no longer sources the repo `.env`; needs a scoped rclone config.
- `docs/arena_spike/s17q_box.sh` (earlier) — same change for its R2 push and diagnose step.

Track-code defects found on this box and fixed after it (all under `docs/arena_spike/q3/`, all CPU-tested):
- `--only` was ignored by `--stage e`; the operator's `--only E2,E3` reran the whole series. Now the requested fixed
  variants only.
- The launch helper counted a crashed relaunch as success when the previous run's report/trace were already on disk;
  artefacts now count only if written during the launch (mtime).
- The assumed cube edge was 0.052 m; the built stage measures **0.048 m**. Corrected in the resize maths and the
  trace default.
- The contact probe's prim lookup returned `cube=None, pads=[None, None]`; it now falls back to a stage-wide name
  scan.

Not fixed (recorded): the procedural-box contact-sensor defect that blocks E5B; the RTX video OOM; the unexplained
"no CUDA in a fresh container" failure.

## 8. Key-like values

No key, token or `.env` value was seen this session; the box results and logs were scanned for key-shaped strings and
none were found. The earlier 2026-12-05 rotation note stands; values are not repeated.

## 9. Measured background

9a. **Asset audit (corrected 2026-12-07).** With instance-proxy traversal: shipped 26 unique active collider prims (8
arm, one convexHull per link), patched 34 (16 arm, the patch adds a second hull per link), pad boxes 32 with one
15 × 5 × 18.328 mm Cube per finger and all four finger hulls deactivated. Finger hull slice thickness: 2.6 / 8.1 /
13.6 / 19.1 mm at x = 0.070 / 0.065 / 0.060 / 0.055; inner face moves 6.6 mm inboard over the 15 mm behind the tip.
Pad colliders have no material. `artifact_audit_*.json`, `artifact_padboxes.json`, `stage0_recovery.md` §0c-§0d.

9b. **Box 1198387 (Q2's Arena path).** V0 0/3 held (sep 0.0425-0.0567 m, cube moved 0-5 mm); P3 (drive 3e2) cannot
close (0.073 m); P4 (5e3) closes fully (0.7 mm) and expels the cube 3/3 (3.2-3.4 cm). P1/P2 not verified applied
(byte-identical traces), which is why the read-back gate exists. Gripper gains 1e3/1e2/50. `evidence/arena/`.

9c. **Stage A (box 1199984).** Three attempts at offset 0. Parsed with the same driver code as E4, its trace gives
rise **23.7 / 26.0 / 21.3 mm**, achieved close-end offsets **25.86 / 26.59 / 23.81 mm**, separation
0.05439 / 0.05300 / 0.05690 m, cube moved 0.1 / 2.5 / 0.1 mm — **identical to E4's per-trial metrics on box
1204088**. (An earlier report table listed 23.7 / 24.2 / 21.5 mm for a different "drift" definition.) `evidence/stage_a/`.

9d. **CPU checks.** 211 tests pass (211 passed, 2 skipped) across `docs/arena_spike/q3/tests` and
`common/cerberus_compat/tests`; the pad-box gate passes on the real USD; the fake driver runs the full tree through
the real writers/read-back/rclone; preflight 24/24 and 25/25. `evidence/session_prep/tests.txt`,
`evidence/preflight_ga_api{,_q3}.txt`, `BOX_HANDOFF.md` §10.
