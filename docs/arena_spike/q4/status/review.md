# q4review — status

Updated: 2026-12-08 (pass 1). Reviewer: independent, read-only. Owns `Q4/review/**`, this file.

## Done

- **Part `ctrlphys`** — `docs/arena_spike/q4/review/review_ctrlphys.md`. Read and cross-checked against Lab 3.0
  (`/home/kevin/cerberus-q-scratch/lab/source`) with file:line for every API call on the box path; PLAN C1/C2/C8
  checked sentence by sentence; silent-pass table; box-only hazard table; test-quality table; rung-1 geometry
  arithmetic recomputed with the reviewed modules; five mutations in a `/tmp` copy (all killed).
- **Tests run (no code or test edited by me):**
  the 8 ctrlphys test files → **129 passed** (57 ctrl + 72 phys);
  `python3 -m pytest docs/arena_spike/q4/tests docs/arena_spike/q3/tests common/cerberus_compat/tests policy/manipulation/go2_arx5_stack -q`
  → **473 passed, 2 skipped** (at `2d190d8`); `ruff check` on the 20 ctrlphys/shared files → clean.
  At the review commit `fb45c88` the Q4 directory is red only in `test_driver_gate.py` (21 failures from the driver
  owner's uncommitted edit); no ctrlphys test fails.
- No repo code or test was changed. Scratch copies only under `/tmp` (`/tmp/q4mut`, `/tmp/q4*.py`), the reviewed files
  were restored there after each mutation.

## Findings at a glance (full text and fixes in the review)

- **CRITICAL** C1 — rung 1 writes joint targets/state as Python lists into Lab APIs declared `torch.Tensor | wp.array`;
  the shape/dtype guard silently skips lists (unverified whether warp coerces). 6-line fix, owner `q4ctrl`.
- **HIGH** H1 — the solver gate reads `arts[0]` (likely the kitchen door), not the robot. Owner `q4phys`.
- **HIGH** H2 — rung 1 plans the grasp from the pre-settle spawn pose → pads ~6 mm high; not logged, not gated.
  Owner `q4ctrl`.
- **HIGH** H3 — the whole-robot contact-offset fallback (G6) passes the gate while moving the feet and base.
  Owner `q4phys`.
- **HIGH** H4 — a rigid crash after the trace file is created is counted as a successful launch with an empty trace.
  Owner `q4ctrl`.
- MEDIUM M1–M6, LOW L1–L7 as listed in the review.

## In progress

- Nothing for this part. The `driver` part of `briefs/review.md` has not been reviewed (second pass).

## Blocked

- The list-vs-tensor question (C1) cannot be settled on the laptop: no warp/torch installed (CONTRACT 1.4). It is
  cheap to remove the doubt in code; the box's `run.log` will confirm.

## Needs from others

- `q4ctrl` / `q4phys`: C1, H1, H2, H3, H4 are each a few lines. The coordinator will forward the list; I will re-run
  on the fixes.
- `q4driver`: H4 and M2 change what the driver sees (a "successful" launch with zero trials; a partial trace). Worth
  cross-checking in the `driver` review.

## How to verify

```bash
python3 -m pytest docs/arena_spike/q4/tests docs/arena_spike/q3/tests \
    common/cerberus_compat/tests policy/manipulation/go2_arx5_stack -q     # 473 passed, 2 skipped
ruff check docs/arena_spike/q4                                              # clean
# the arithmetic behind H2 and L1 (read-only):
python3 - <<'PY'
import sys, math, numpy as np
sys.path.insert(0,'docs/arena_spike/q4'); import q4_kin as kin
c=kin.load_chain()
q_yaw=kin.quat_from_angle_axis(math.radians(90),(0,0,1)); q_pitch=kin.quat_from_angle_axis(math.pi/2,(0,1,0))
qd=kin.quat_mul(kin.quat_mul(q_yaw,q_pitch),(0,0,0,1))
for y in (0.12,0.06,0.0,-0.06,-0.12):
    _,i=kin.solve_ik(c,(0.36,y,0.324-0.335),qd,q0=np.zeros(6))
    print(y, i["converged"], round(i["rot_err_rad"],3))
PY
```
