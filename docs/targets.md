# Pre-registered targets and today's values

Scope: the S20 target table. All targets in the **Target** column are **pre-registered — do not move them**.
"Today" numbers are the S19/S20 measured record unless labelled NOT RUN; rates carry n and a Wilson 95%
interval. Sources: `outputs/s20_status/drawer/teacher_summary.md`,
`outputs/s20_status/il/status.md`, `outputs/s19_status/probes/summary.md`,
`outputs/s20_status/bridge/status.md`, `outputs/s18_status/box_c_run.md`.
A cell marked NOT RUN has no matching measured reference run; a config or script existing is not a result.

| cell | today (MEASURED unless NOT RUN) | target (pre-registered) | why |
|---|---|---|---|
| drawer RL teacher | **184/256 = 0.719** (Wilson 0.661-0.770), deterministic closed-start >=33% held 1 s; base pinned, single Lab cabinet, single seed, model_98; stopped at 110 of Lab's 400 reference iterations; camera harness 29/50 = 0.58 (0.442-0.706) | **>= 0.90** | The teacher is the distillation data source and the first ceiling: the drawer skill is not solved until the deterministic teacher clears 0.90. It passed the usable gate (0.50) early but stopped at ~27% of Lab's reference budget (INFERRED 110/400); 27% of P3 arm-motion episodes still fall (MEASURED 93/128 no-fall). Reference PPO drawer 0.87 anchors a near-0.9 ceiling. |
| drawer student (ACT vision) | **25/50 = 0.50** (Wilson 0.366-0.634; 75% secondary 6/50); 200 RL-teacher demos, 100k steps; **base pinned, single Lab cabinet, one seed**; teacher 0.719 so 0.9x teacher = 0.647 (INFERRED arithmetic) | **>= 0.85 and >= 0.9x teacher** | A student must both reach an absolute usable skill level and stay within 10% of its teacher (INFERRED 0.9 * 0.719 = 0.647). 0.50 is far below both; the student was trained and evaluated pinned on one cabinet and one seed, not randomized. ACT reference 86% sim cube transfer (scripted demos) and Diffusion Policy Can 0.64-0.98 bracket the 0.85 bar. |
| pick-and-place privileged J2 (state + pose, no images) | **22/50 = 0.44** (Wilson 0.312-0.577), weak; 100 scripted demos, 100k steps, single seed; failures dominated by `no_grasp` (27/50); learned eval path lacked the 10-step pre-settle hold at eval time | **>= 0.85** | Privileged pose+state should be the easy ceiling before vision can be judged. 0.44 is weak and 27/50 never grasp; the eval-pipeline gap (no pre-settle hold) is a suspect for understating it, not a reason to lower the bar. Diffusion Policy Square 0.42-0.94 and Can 0.64-0.98 cover the 0.85 band; ACT 86% sim cube transfer supports it as reachable. |
| pick-and-place vision J1 (wrist + global RGB + arm state) | **13/50 = 0.26** (Wilson 0.159-0.396), weak; 100 scripted demos, 100k steps, single seed; failures dominated by `no_grasp` (36/50); same pre-settle eval gap | **>= 0.80** | Vision should approach the privileged target once the pipeline and demos are fixed; today there is an 18-point gap at n=50 (0.26 vs 0.44). ACT 86% sim cube transfer with scripted demos is the anchor for a 0.80 bar, 0.05 below the privileged target. |
| randomized / held-out drawers | **NOT RUN** (only config + unit tests: `teacher_randomized_drawer.yaml`, cabinet/base jitter, four held-out GRScenes audited drawer assets; handle heights CPU-INFERRED; Lightwheel fixtures not audited/local) | **>= 0.75** | A policy that only works on one fixed Lab cabinet at one base pose is not support. 0.75 is the pre-registered transfer floor for randomized/held-out drawers, below the 0.85 in-distribution student target. ODYSSEY OpenCabinet 0.56 seen / 0.51 novel are the transfer anchors; current single-cabinet 0.50/0.719 is not a transfer result. |
| integrated base-free v2 legs | **NOT RUN** (config-only `eval_free_base.yaml`: `pin_base: false`, v2 legs, bridge fixes ON). Related measured: pinned v2 arm-stowed no-fall 0.9897 (4054/4096, Wilson 0.986-0.992); free-base with random arm P3 all-fixes 0.727 (93/128, 0.644-0.796); P4 0.742/0.719 | **within 0.10 of pinned, no-fall >= 0.95** | Freeing the base for integrated manipulation must not cost more than 0.10 of the pinned rate or drop no-fall below 0.95 (pinned v2 stowed is 0.9897). Today the config exists but has no eval; the free-base probes already show a much larger gap (P3 0.727, P4 0.72-0.74). |
| carry test (v2 legs, object held) | **NOT RUN** (scripts/box probes prepared: `scripts/carry_test.py`; v2.1 carry mode 0.20 weight; no box result) | **no-fall >= 0.95 and retained >= 0.90 per speed** | Carrying an object is a precondition for manipulation while walking. The three pre-registered speeds are capability min / midpoint / max (0.5 / 0.75 / 1.0 m/s; 64 envs/speed); the bar is per speed, so a single bad speed fails the cell. Current data is NONE for this test. |
| leg policy v2 under replayed skill motion (joint-target interface) | **0.72-0.74, NOT validated** — P4 no force 190/256 = 0.742 (Wilson 0.685-0.792), 20 N for 2 s 184/256 = 0.719 (0.661-0.770); 600-step (12 s) horizon; **n=256 each INFERRED from stored condition summaries** (per-episode records not stored); P3 all-fixes 0.727 (93/128, 0.644-0.796) | **>= 0.95** | v2 must survive the arm actually moving during manipulation; P4/P3 show it does not (0.72-0.74 vs 0.95) and both prior retrain thresholds (0.90 no-force / 0.80 with force) also fired. P2 v1 0.985 vs v2 0.979 overlapping intervals shows no measurable arm-awareness benefit on the flat random-arm metric. The joint-target interface result is NOT validated (per-episode data absent, interface/numerics still being validated). |
| Chain A | **NOT RUN** (no recorded multi-skill chain evaluation) | **>= 0.5 (n >= 50)** | Multi-skill chains multiply per-skill failure: 0.9^5 = 0.59 and 0.7 with one retry = 0.91 show why individual targets sit high and why even a chain bar of 0.5 needs n >= 50. ODYSSEY chain > 0.40 is the floor reference; 0.5 is the pre-registered Chain A bar. |
| Chain B | **NOT RUN** | **>= 0.5, stretch** | Stretch target at the same 0.5 bar for the harder chain; no result yet, recorded so it is not silently dropped. |

## References used (search extracts, not full papers)

These anchors come from **search extracts, not full papers** (not independently reproduced here; treat them as
rough context, not exact local targets):

- ACT: 86% sim cube transfer with scripted demos.
- Diffusion Policy robomimic: Can 0.64 / 0.86 / 0.93 / 0.98 and Square 0.42 / 0.52 / 0.78 / 0.94 at
  30 / 50 / 100 / 200 demos.
- PPO drawer: 0.87.
- ODYSSEY OpenCabinet: 0.56 seen / 0.51 novel.
- ODYSSEY chain: > 0.40.
- Arithmetic (INFERRED): 0.9^5 = 0.59; 0.7 with one retry = 0.91.

All targets above are pre-registered and are not to be moved when a measured value falls short.
