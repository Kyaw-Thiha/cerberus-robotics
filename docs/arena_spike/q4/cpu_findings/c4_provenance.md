# C4 — Provenance of the two "stack controls": the Franka control (0/10) and Lab's own lift (1/10)

PLAN item C4 asks: *which script ran each, and did it use OUR pick script and OUR hold logic?* Answer in §5.
All paths are repo-relative unless absolute. "CR2" is the Q3 rclone remote (`s17/q/…` namespaces); the local
laptop copies are under `~/cerberus-results/`, and **neither control left an artefact on this laptop**.

## 1. Control (a) — Arena's own Franka IK in the same kitchen

| item | value | evidence |
|---|---|---|
| script | `docs/arena_spike/control_a_franka.py` | file |
| how the env is built | an `ArenaEnvGraphSpec` dict → `build_arena_env_from_graph_spec` → `ArenaEnvBuilder.make_registered()` | `control_a_franka.py:8-12, 137-167` |
| env spec | embodiment `{"id": "franka", "registry_name": "franka_ik"}`, background `lightwheel_kitchen_one_wall_coastal`, objects `dex_cube` + `bowl_ycb_robolab` | `control_a_franka.py:35-70` |
| task id | `control_a_franka_cube_pick_place` (the graph-spec name) | `control_a_franka.py:36` |
| action config | **Arena's `franka_ik`**: `DifferentialInverseKinematicsActionCfg(pose, use_relative_mode=True, ik_method="dls", scale=0.5, body_offset z=0.107)` + `BinaryJointPositionActionCfg(open 0.04, close 0.0)` | Arena `release/0.4.0`, `isaaclab_arena/embodiments/franka/franka.py:159-176` at commit `880f5c1` (the q5 session's pin, `outputs/s17_status/q.md:104`) — fetched raw, 20 285 B, identical at the `release/0.4.0` branch head |
| robot cfg | `FRANKA_PANDA_HIGH_PD_CFG` (arm 400/80, gravity off) | same file `:148`; values `isaaclab_assets/robots/franka.py:159-162` |
| hold / close logic | a hand-written state machine **in the same script**: phases `approach → descend → close (25 steps) → lift → transfer → place → open (15) → retreat`; every step sends `delta = (target − eef).clamp(±0.02)` and `grip ∈ {+1, −1}` | `control_a_franka.py:69-72, 184-233` |
| is the close a zero hold? | **No.** During `close` the target is the cube centre (fixed) and the delta is recomputed from the current TCP every step, exactly like our pipeline. Commanded step is capped at 0.02 m raw × scale 0.5 = **10 mm/step** | `control_a_franka.py:195-199, 229-231` |
| attempts / result | **10 attempts, 0 successes, every attempt `max_steps`** | `outputs/s17_status/q.md:410-412` (q5 session, box `cerberus-s17-q5-gpu` 1194716, 2026-12-01, 0.70 h / 0.76 USD) |
| artefact | box-side report JSON only; **NOT FOUND on this laptop** (no `control_a*.json` under the repo or `~/cerberus-results`; the R2 copy is `CR2:s17/q/…`). The numbers above survive only in `q.md:410-412`. | `find` over repo + `~/cerberus-results` |

**Caveat that matters** (`q.md:992-997`): in the later Q3b session control (a) **did not run at all** — the
graph-spec build never completed inside the harness window ("No Franka attempt ever ran, so control (a) gave no
pick/no-pick answer"), after a `PositionLimitsBox.__init__() got an unexpected keyword argument 'x_limits'` spec
fix. So "0 of 10" is the **q5** number, and it is the only time control (a) produced physics.

**Also NOT RUN**: `docs/arena_spike/q8_kitchen_newton_off.sh` (control (a) with `use_newton_actuators=False`,
10 attempts) — no result appears in `q.md` and no file exists locally. `q11_w2a_runs.sh:26` ran control (a) on
the W2a image, but the run died on our import errors before any attempt (`q.md:781-785`: "franka" log saved,
no result), so the W2a-pin control is **NOT RUN** too.

## 2. Lab's own lift

| item | value | evidence |
|---|---|---|
| script | `docs/arena_spike/lab_lift_check.py` | file |
| task | **`IsaacContrib-Lift-Cube-Franka-IK-Abs`** (contrib, not the stock `Isaac-Lift-Cube-Franka-*`) | `lab_lift_check.py:9, 28` |
| controller | Lab's own `PickAndLiftSm` state machine, executed from `/workspace/isaaclab/scripts/environments/state_machine/lift_cube_sm.py` | `lab_lift_check.py:44-52` |
| action config | **absolute** pose IK: `DifferentialInverseKinematicsActionCfg(..., use_relative_mode=False)` with no `scale` argument (→ 1.0), `body_name="panda_hand"`, `body_offset z=0.107`; arm set to 400/80 with gravity disabled | Lab 3.0 `isaaclab_tasks/isaaclab_tasks/contrib/lift/config/franka/ik_abs_env_cfg.py:24-34` |
| hold/close | Lab's state machine: REST 0.2 s, APPROACH_ABOVE 0.5, APPROACH 0.6, **GRASP_OBJECT 0.3 s**, LIFT 1.0 s — a **timed** gripper close, no servo target and no contact feedback | `q.md:493-497` (diff of `bb0c8e1b9` → `e3f7d9ff`; timings unchanged) |
| attempts / result | q6: **1 run, 1 400 steps** — best rise **+0.078 m**, ends at z 0.021, sustained criterion never fires → `lifted: false`. q7 A/B: **1/3 held** (300 steps), raw log lost. q8 A/B: **baseline 1/10, no_newton 1/10** (300 steps). The PLAN's "1 of 10" is the **q8 baseline**. | `q.md:445-452` (q6), `q.md:515-516` (q8), `q.md:487-492` (q7) |
| artefact | q6 → `CR2:s17/q/box-q6`; q7 → **uploaded after teardown, does not exist** (`q.md:500-502`); q8 → `CR2:s17/q/box-q8`. **None on this laptop.** | `q.md`; `find` over `~/cerberus-results` |

**Why 1/10 is weaker evidence than it looks** (`q.md:560-575`): in the q8 per-frame forensics the cube is at
**z 0.021 m by step 5 in 9 of the 10 runs** — at or below its resting height on the table — while the one held run
(r0) took the cube from 0.055 m to 0.248 m. So **9 of 10 "failures" are the cube not being in the hand at the loss
frame at all** (either it fell before the grasp or was never picked; that table cannot separate the two), not a
grip that closed and then slipped. The env also differs from ours (its own table, cube, robot pose, absolute IK,
and 300 vs 1 400 steps across the two configs).

## 3. Our own pipeline controls, for contrast (same script, same hold)

* `docs/arena_spike/q5_close_hold.sh` → `arena_mimic_go2_arx5.py record … --close_pause_steps 200`, 4 attempts:
  3/4 close into a genuine stall (finger velocity 0.0, **−31.6 to −33.3 N** applied on finger 1, well under the
  50 N cap), cube stays at 0.324 → `q.md:392-406`. **This is our script and our servo.**
* `docs/arena_spike/q8_kitchen_newton_off.sh` → our `record` with `CERBERUS_NEWTON_ACTUATORS=off`, 10 attempts:
  **NOT RUN** (no result recorded anywhere).

## 4. What each control actually varied

| control | our pick script? | our hold logic? | our asset? | our env/scene? | absolute vs relative IK |
|---|---|---|---|---|---|
| E4/E0/Q3 ladder | **yes** | **yes** (the pose servo of C0) | **yes** | **yes** | relative, scale 0.5 |
| q5 close-200 | **yes** | **yes** | yes | yes | relative, 0.5 |
| Control (a) Franka | **no** (own state machine, own servo) | **same shape** (closed-loop `target−eef`, capped 10 mm/step) | no (Franka + Arena USD) | same kitchen + same `dex_cube`, different robot | **relative, scale 0.5** (same scale) |
| Lab's own lift | **no** | **no** (timed close 0.3 s, no servo) | no (Franka) | no (Lab's own lift scene) | **absolute**, scale 1.0 |
| W2a-pin controls (q11) | — | — | — | — | **NOT RUN** |

## 5. The answer to C4

**Neither control used our pick script (`ScriptedPickPlace`) or our hold logic.** MEASURED from the two scripts
and their env cfgs (§1, §2).

* **Lab's own lift is independent evidence about the stack** — different task, robot, scene, controller and
  action mode — with one big qualification: only 1 of its 10 recorded runs has the cube in the hand at all, so it
  supports "the GA stack *can* grasp and hold a cube once, with nothing of ours involved" and nothing stronger.
  The PLAN's framing ("not clean evidence about the stack" because it may have used our script) is **wrong about
  the reason** — it did not use our script — but **right about the conclusion**: 1/10 is too thin, and 9/10 of its
  failures are cube-in-hand failures, not grip failures.
* **Control (a) is NOT independent evidence that a relative-IK pose servo cannot pick.** It is a different script
  but the *same control shape*: a closed-loop `target − eef` position servo through Arena's `franka_ik`, which —
  measured at the exact commit it ran — uses `use_relative_mode=True` and **`scale=0.5`, the same 0.5 as ours**
  (`franka.py:166-167` vs `layout.py:108`). It differs in the arm (400/80, gravity off), the object scene and the
  commanded cap (10 vs 7.5 mm/step). So 0/10 there says "this servo shape fails on this stack even with a strong
  arm and a clean asset" — which is a real and useful statement — but it cannot separate "the servo shape" from
  "the stack", because both of its variants that would have (newton off, W2a pins) are **NOT RUN**.
* Consequence for the ladder: **Rung R is still the only clean stack test**, and it must use Lab's own task with
  our *nothing* — which is exactly what `lab_lift_check.py` does. Rung 2's K1-vs-K0 comparison is the only test of
  whether the servo shape matters for *our* arm, and C0 shows K1 is not a change from what E4 already did.

## Reproduce

```bash
sed -n '8,12p;35,72p;137,167p;184,233p' docs/arena_spike/control_a_franka.py
sed -n '9,60p' docs/arena_spike/lab_lift_check.py
sed -n '20,40p' /home/kevin/cerberus-q-scratch/lab/source/isaaclab_tasks/isaaclab_tasks/contrib/lift/config/franka/ik_abs_env_cfg.py
curl -sS https://raw.githubusercontent.com/isaac-sim/IsaacLab-Arena/880f5c1fe92c0ee0177d9fe05fa334ef4ee41704/isaaclab_arena/embodiments/franka/franka.py | sed -n '159,176p'
find . ~/cerberus-results -name 'control_a*' -o -name 'franka*.json' -o -name 'lab_lift*'
```
