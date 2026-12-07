# q4reads — CPU findings summary (one page)

Four headline findings, each labelled, plus what each changes in the ladder. Full evidence in the sibling files;
every number is traceable to a file:line or an artefact path.

## 1. The close is a closed-loop pose servo, not a zero-delta hold — MEASURED

`scripts/arena_mimic_go2_arx5.py:1248-1253` sends `machine.step(eef, rot_err)` in **every** phase
(`above_pick` … `lift`); the literal `hold` tensor (`:1181-1182`) is stepped only in the pre-settle loops
(`:1192-1193`, `:1205-1206`). `ScriptedPickPlace` returns `grasp − eef` clipped to 30 mm (`waypoints.py:151-157,
119-122`) and the DiffIK term multiplies by `ik_scale = 0.5` (`layout.py:108`, `go2_arx5_embodiment.py:106`) before
re-anchoring on the current pose (`differential_ik.py:167`, `task_space_actions.py:204-223`). In E4 the grasp target
z is 0.3240, the hand rises 0.3260 → 0.3497, so the command points **down** at up to 12.9 mm per control step.

**For the ladder:** `K0` (`zero_delta`) is a joint-space hold, not the current behaviour, and `K1`
(`closed_loop`) *is* the current behaviour. PLAN §4's "K1 is the fix" branch must be read as "K1 reproduces E4".

## 2. The arm is far softer than Lab's reference arm — MEASURED, with one gap

ARX5 stiffness 50/50/80/30/30/20 N·m/rad, damping 3/2/3/3/2.5/1, effort 20/20/20/7/5/5
(`go2_arx5_spec.py:153-160`; the built env agrees exactly — `physics_dump.json`). Lab's
`FRANKA_PANDA_HIGH_PD_CFG` is 400/80 with efforts 87/12 (`isaaclab_assets/robots/franka.py:116,161-162`). That is
**5–20× softer in stiffness, 27–80× softer in damping, 2.4–12.4× weaker in effort**. The gripper drive is an
explicitly *provisional* 1e3 N/m / 1e2 N·s/m / 50 N (`go2_arx5_spec.py:172-174`), and **no friction value exists in
any Q3 artefact** (cube collider `material: null`; pads have no material at all —
`artifact_audit_patched.json` rows `collider.link7/8.material`, both FAIL).

**For the ladder:** `K2`'s "arm gains ×3" still leaves the arm 1.7–6.7× softer than the Franka reference — if K2
helps but does not hold, go to ×10–×20. G3's friction read-back gate **cannot pass today**: nothing in
`q4_readback` samples `physicsMaterial`, so a requested friction would be a silent pass.

## 3. Neither "stack control" used our script — MEASURED, and one is thinner than reported

* Control (a) (`control_a_franka.py`) uses its own state machine and its own servo, but Arena's `franka_ik` at
  `release/0.4.0` (`franka.py:166-167` at commit `880f5c1`) is **relative pose IK at `scale=0.5` — the same 0.5 and
  the same `target − eef` shape as ours** — on a 400/80 arm with gravity off: 0/10, all `max_steps`.
* Lab's own lift (`lab_lift_check.py`, task `IsaacContrib-Lift-Cube-Franka-IK-Abs`, Lab's own state machine,
  **absolute** IK) held 1/10. But in 9 of those 10 runs the cube is already at z 0.021 m by step 5, so they are
  cube-not-in-hand failures, not grip failures.

**For the ladder:** Rung R stays the only clean stack test (and `lab_lift_check.py` *is* that test). The plan's
reason for distrusting these controls ("may have used our script") is wrong — neither did — but its conclusion
("not clean evidence") survives for a different reason. The W2a-pin control never ran (import errors, q11).

## 4. The pads end on the cube's top face, not under it — MEASURED, mechanism INFERRED

No pad↔cube contact normal exists on this laptop: 17 `contact_normals.jsonl` files are 0 bytes, every trace row says
`available: false`, and the only `"available": true` document in the tree is the CPU **fake** harness. What the trace
does show, per E4 attempt: rise +23.7/+26.0/+21.3 mm starting on the **first** close step; jaw stopping at
54.4/53.0/56.9 mm (pad inner faces 50.4/49.0/52.9 mm) against a 48 mm cube; pad mid-point ending **+1.9/+2.6/−0.2 mm
above the cube's top face** after starting 18.7–18.9 mm below it; finger effort 34–39 N (an upper bound, since the
fingers never stall). E0 (0.9 mm cube) rises only 1.4–2.4 mm under the same command.

The finger hull's inner face is a ramp (7.6 mm inboard over 15 mm → 26.9°; 6.6 mm/15 mm per report §9a → 23.7°), so a
34–39 N squeeze yields **30–47 N upward** — the same order as the 33.9 N arm weight. So the pads climb over the
cube's top corners instead of closing under them.

**For the ladder:** G2 (flat pad boxes) is the direct, cheap test of the whole mechanism and does not need normals.
G1 (slow close) and a 200-frame close are already known not to help (q5). And the trace schema needs `eef_xyz`,
`cube_xyz` and a finger `ContactSensor` before "when does the hull touch the corner" can be measured rather than
inferred.

## Files

| file | contents |
|---|---|
| `cpu_findings/c0_hold_audit.md` | item 0, the hold audit, with the K0/K1/K2/K3 reading |
| `cpu_findings/c3_gains.md` + `c3_gains.json` | item C3, every gain/limit/size with its source, Franka comparison |
| `cpu_findings/c4_provenance.md` | item C4, script/task/action/result for both controls |
| `cpu_findings/c6_contacts.md` + `c6_trace_metrics.json` | item C6, trace metrics, contact-data search, wedge estimate |
| `cpu_findings/figs/` | `c6_timeseries_E4_E0_PLOT_FROM_TRACES.png`, `c6_sideview_E4_att0_PLOT_FROM_TRACES.{gif,mp4}` |
| `analysis/` | `e4_close_rise.py`, `c3_gains.py`, `c6_traces.py` — regenerate every number above |

## NOT RUN

Isaac/Kit on the laptop (none exists); any cloud or GPU action; any new sim; friction measurement; contact normals
(no data exists); pad-face-vs-cube-face distance measured inside the sim; a Jacobian-based Cartesian stiffness; the
Franka link masses (not in the tree, so no gravity-load comparison); video review of the Q3 stills; the W2a-pin
controls (they died before any attempt).
