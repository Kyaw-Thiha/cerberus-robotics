# q4reads — status

Owns `Q4/cpu_findings/**`, `Q4/analysis/**`, `Q4/status/reads.md`. Read-only analysis of files already on the laptop;
no GPU, no box, no sim (there is none on the laptop), no network beyond two tiny GitHub source fetches.

## Done

* **Item 0 — hold audit** → `cpu_findings/c0_hold_audit.md` (+ `analysis/e4_close_rise.py`).
  The close/lift sends a closed-loop relative-IK **pose servo** (`target − eef`, `ik_scale` 0.5/step, 20 Hz), never
  `env.step(hold)`; in E4 the command is **downward** by 11.8–14.2 mm/step and the hand rises 21.3–26.0 mm.
  **`K0` is therefore not a reproduction of current behaviour; `K1` is.**
* **Item C3 — gains/config** → `cpu_findings/c3_gains.md`, `c3_gains.json` (+ `analysis/c3_gains.py`).
  ARX5 arm 50/50/80/30/30/20 N·m/rad, damping 3/2/3/3/2.5/1, effort 20/20/20/7/5/5; IK scale 0.5, pose_rel, DLS λ
  0.01; dt 0.01 / decimation 5 / control 0.05 s; gripper 1e3/1e2/50 (provisional), 0.044 m per finger; cube 0.048 m
  / 0.216 kg / material null; pad material none (audit FAIL). Franka HIGH_PD 400/80, effort 87/12 →
  ARX5 **5–20× softer in stiffness, 27–80× in damping, 2.4–12.4× weaker**.
* **Item C4 — provenance** → `cpu_findings/c4_provenance.md`. Control (a): `control_a_franka.py`, own state machine,
  Arena `franka_ik` = relative pose IK at **scale 0.5** (same shape as ours) on a 400/80 Franka, 10 attempts, 0
  successes, all `max_steps`. Lab's own lift: `lab_lift_check.py` + `IsaacContrib-Lift-Cube-Franka-IK-Abs` + Lab's
  own state machine, **absolute** IK, 1/10 (q8 baseline). **Neither used our pick script.**
* **Item C6 — contacts** → `cpu_findings/c6_contacts.md`, `c6_trace_metrics.json`, `figs/…`
  (+ `analysis/c6_traces.py`). Contact normals do **not exist** (0 bytes, `available: false`, the only
  `available: true` document in the tree is the CPU fake harness). The traces support: rise starting on the first
  close step, jaw 5–9 mm wider than the cube at close end, pad mid ending on the cube's **top face**. Wedge estimate
  30–47 N upward vs a 33.9 N arm weight (INFERRED).

## In progress

Nothing — brief items 0, C3, C4, C6 and the summary are delivered.

## Blocked

Nothing.

## Needs from others

* **`q4ctrl`** — checked after their commit `18905fc`: `q4_hold.py` implements `as_run` as the relative-IK law at
  gain `ik_scale` (0.5) and `closed_loop` at gain 1.0, which matches C0 — good, K0/K1 do **not** swap meanings.
  Consequence to expect from their own fixed-point model (`q4_hold.py:131-133`: `e* = d/g` for a per-step
  displacement `d`): K1 halves the 21–26 mm rise to ~11–13 mm, still above the 5 mm branch threshold, and K2
  (arm ×3) is what shrinks `d` itself. So "K1 helps but does not pass" must not be read as "the hold was not the
  bug" — under a *constant* force the steady-state error is `F/K_c` and gain alone cannot fix it at all
  (c0_hold_audit.md §5).
* **`q4ctrl` (trace schema)** — the Q3 trace has no `eef_x/eef_y` and no live cube pose (`pick_xy`/`pick_z` are the
  *planned* cube pose, constant per attempt). C0 could only use the z component of `target − eef`, and C6 could not
  measure cube displacement over time. Add `eef_xyz` and `cube_xyz` per row.
* **`q4phys`** — two gaps found while reading C3/C6:
  1. **No friction reader.** `q4_readback`/`q3_readback` never samples `physicsMaterial`, so G3's "verify with the
     read-back gate that it was applied" has nothing to read on either the pads or the cube. A requested friction
     would currently be an unverifiable pass.
  2. **Pad-face geometry is off by a few mm.** In E0 (cube 0.9 mm) the jaw stalls with the two pad **boxes** still
     4.2 mm apart and exactly `K·Δq` = 4.1 N of drive — i.e. some part of the finger mesh, not the pad box, bottoms
     out. Any pad-face-vs-cube distance computed from the pad box in `artifact_padboxes.json` is therefore a lower
     bound (by ~4 mm). The animation draws the pad boxes, not the hull.
* **Coordinator / `q4phys`** — the wedge-angle numbers disagree. `artifact_padboxes.json` gives inner-face
  |y| 0.0229 → 0.0153 over 15 mm (**26.9°**), `report.md` §9a says 6.6 mm over 15 mm (**23.7°**), and the audit's own
  note says "3.4 mm over 1.5 cm (~31°)" although 3.4/15 = **12.8°**. PLAN §1's "27 to 31 degrees" needs one
  re-derivation from the STL — the C6 force estimate is quoted over the whole 23.7–31° bracket for that reason.
* **`q4driver`** — the E4/Q3 traces carry `pad_w` as the finger **link origins**, which sit 0.0636 m behind the TCP
  along the approach axis and 0.024398 m outboard of the pad-box centres. Anything reading `pad_w` as "the pads"
  will be ~6 cm high and ~5 cm too wide; `q3_arena_driver.py:43,172-174` is the correction to reuse.

## Commit note (disclosed, repaired)

My C6 commit (`e1e980b0`) accidentally committed `DECISIONS.md`: the commit helper recorded my three appended
lines as mine and wrote them into a whole-file blob that also carried q4ctrl's two 23:05Z lines, while leaving out two
q4phys 22:32/22:33Z lines. `58b7403` removes my three lines from the file in HEAD; the worktree now holds every
agent's lines (23, uncommitted) and the only remaining difference from HEAD is +12 additions, no deletions. I did not
touch anyone's line content, but `DECISIONS.md` in HEAD still carries q4ctrl's two lines from my commit — nothing lost,
nothing altered; the coordinator's own commit will pick up the remaining 12 lines.

## How to verify

```bash
python3 docs/arena_spike/q4/analysis/e4_close_rise.py      # C0 table
python3 docs/arena_spike/q4/analysis/c3_gains.py           # C3 JSON (guards every Lab line it cites)
python3 docs/arena_spike/q4/analysis/c6_traces.py          # C6 metrics + both figures
ruff check docs/arena_spike/q4/analysis/*.py
wc -c ~/cerberus-results/q3_e/E4/contact_normals.jsonl      # 0
grep -c '"available": false' ~/cerberus-results/q3_e/E4/trace.jsonl   # 783
```
