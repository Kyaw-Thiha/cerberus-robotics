# Track Q3 — status (read this first)

Branch `s17-q3` from `s17-q2` (`f3f7e98`), worktree `/home/kevin/Documents/Projects/cerberus-q2`.
Everything for this track lives under `docs/arena_spike/q3/`. Updated after every stage and box event.

**Right now (2026-12-04, ~01:10 local / 05:10Z): Stage 0 complete and pushed (`80e47ed`). Box creation requested through
the guard; see the spend table and the box section below for its state.**

Box: `cerberus-s17-q3-gpu`, id **1198108**, `38.128.233.69`, `n3-L40x1-bigroot`, on-demand, **created 06:07:43Z**
(ready 06:10:03Z). Caps set from `hs_usage` (176.16 USD / 160.53 h, inflated by the stale `cerberus-s17-e-main` row) to
usage+5.0 USD / +4.5 h. Driver 580.196.11 installed, reboot done, transient poweroff re-armed for **10:47:42Z**
(cap end 10:37:43Z + 10 min). Image pull in progress. VM will be deleted at the end; nothing left running.

## Box and spend

| when (UTC) | event | hours | USD | cumulative |
|---|---|---|---|---|
| — | none yet this track | 0.0 | 0.00 | 0.00 of 4.5 h / 5.00 USD |

Ledger line `cerberus-s17-q3` (5.00 USD / 4.5 h) is present; not edited by me. No VM of this track has been created.

## Stage state

- **0a (recover the W2a recipe): DONE.** The deleted `scripts/compose_go2_arx5.py` was recovered from its Python 3.12
  bytecode (`scripts/__pycache__/compose_go2_arx5.cpython-312.pyc`) and disassembled. The W2a arm was converted with
  `UrdfConverterCfg(collider_type="convex_hull", self_collision=False, make_instanceable=False,
  joint_drive=JointDriveCfg(drive_type="force", target_type="none", gains=PDGainsCfg(0.0, 0.0)))` and then fused with
  `isaacsim.robot_setup.assembler`. The saved assembler USDs contain no meshes/colliders (confirmed by usd-core), and
  the "unsaved session layer" in the old note is the *standard empty USD session layer* — it holds one spec (`/`) and
  nothing else. The recipe is code, as suspected, and it is now recovered.
- **0b (W2a vs current config): DONE.** Table in `stage0_recovery.md`. The real differences are: W2a 0.04 m cube vs
  the kitchen `dex_cube` ~0.052 m; W2a gripper stiffness 5e3 N/m vs the Arena embodiment's 1e3; W2a pads got their
  friction from PhysX defaults with cube friction 5.0; mount z 0.0 vs 0.07.
- **0c (static audit): DONE.** `audit_asset.py`, results in `artifact_audit_patched.json` /
  `artifact_audit_shipped.json`. Shipped converted asset: **no arm colliders at all**. Patched asset: convexHull on
  every arm body, **no material on either pad**, limits 0..0.044 per finger, no mimic, no filtered pairs, finger mass
  64.8 g.
- **0d (harness + driver): DONE (CPU).** `s1_harness.py` (Isaac side, one process per group of 4 variants, per-trial
  npz trace, per-variant JSON + upload), `verdicts.py` (pure tags + branch tree), `driver.py` (orchestration via
  `kit_launch.py`, real writer + real upload), `make_pad_box_asset.py` (S1b diagnostic asset).
- **0e (offline gate): DONE.** 23 CPU tests pass (every tag and every branch, plus harness helpers); the fake run
  `/tmp/q3-gate2` drove S1 -> PENETRATION -> S1b -> LEAD with real result files, verdict and uploads;
  `scripts/host/preflight_ga_api.py` 24 chains 0 missing; the Q3 harness preflight checks 16 chains 0 missing.
- GPU stages: not started.

## Three measurements that change the plan (all CPU, usd-core)

1. **The "TCP is 6.4 cm past the pads" claim is a measurement artifact.** `usd_checks.grasp_geometry` locates pads by
   their collider-prim *origins*, which for a converted finger are the joint origins. Measured from the pad meshes in
   the link6 frame: pad-face centroids at x=0.15335, TCP at x=0.15020 → **3.15 mm**, inside the 8 mm tolerance.
   Applying −0.0636 m to the IK offset (as Q2 did) moves the hand 6.4 cm short — which is exactly the stall Q2 saw.
   `TCP_TO_PAD_MID_OFFSET_XYZ_M` must stay 0.
2. **The finger convex hull is a wedge, not a pad.** At the pad tip (x=0.071 in the finger frame) the hull is 2.6 mm
   thick; 1.5 cm behind it (x=0.056) it is 19 mm thick and its inner surface is 3.4 mm closer to the cube. Closing
   therefore contacts the cube on a slanted face behind the pad and pushes it out along +x — matching q10's measured
   4.1 cm cube displacement during close. This is the leading H1 mechanism and it is testable with explicit pad boxes
   (S1 variant "padboxes").
3. **The stack task's contact sensor filter points at `{ENV_REGEX_NS}/Object`,** but the cubes are
   `Cube_1`/`Cube_2`. The filtered pad→cube force would read zero even with contact (H11). S1 fixes the filter paths.

## Decisions taken cheaply / reversibly (logged per the brief)

- Work in `docs/arena_spike/q3/` only; no changes to shared code yet. If a shared file must change it is listed in the
  report as unreviewed.
- Read the W2a recipe from the `.pyc` rather than rebuilding the 6.1.0 stack: cheaper and exact.
- The audit's own `geometry.tcp_to_pad_mid` row (body origins) is kept next to the correct mesh-derived row so the
  discrepancy is visible, instead of silently editing the shared checker.
- S1 uses absolute-IK for the hold/lift so the arm pose is deterministic; this is a logged S1-only difference from
  the scripted pick's relative IK.
