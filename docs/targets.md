# Pre-registered targets and today's values

Scope: the S20 target table. All targets in the **Target** column are **pre-registered — do not move them**.
"Today" numbers are the S19/S20 measured record unless labelled NOT RUN; rates carry n and a Wilson 95%
interval. Sources: `outputs/s20_status/drawer/teacher_summary.md`,
`outputs/s20_status/il/status.md`, `outputs/s19_status/probes/summary.md`,
`outputs/s20_status/bridge/status.md`, `outputs/s18_status/box_c_run.md`,
`outputs/s20_status/k_decision.md`, `outputs/s20_status/coordinator.md`.
A cell marked NOT RUN has no matching measured reference run; a config or script existing is not a result.

| cell | today (MEASURED unless NOT RUN) | target (pre-registered) | why |
|---|---|---|---|
| drawer RL teacher | **MEASURED** on Box K (single seed, 256-env deterministic, closed start, pinned base, seed 42, one Lab cabinet; Lab recipe + ARX5 0.3 rad/s limit, continued model_98 to 400 iterations): **it300 256/256 = 1.0 (Wilson 0.985-1.0; >=0.90 target MET)**, it200 256/256, it400 1/256 = 0.004 (0.001-0.022; late collapse, mean reward 36 at it350, -284 at it399); S19 model_98 184/256 = 0.719 (0.661-0.770), stopped at 110/400 iterations | **>= 0.90** | The teacher is the distillation data source and the first ceiling: the drawer skill is not solved until the deterministic teacher clears 0.90. It passed the usable gate (0.50) early but stopped at ~27% of Lab's reference budget (INFERRED 110/400); 27% of P3 arm-motion episodes still fall (MEASURED 93/128 no-fall). Reference PPO drawer 0.87 anchors a near-0.9 ceiling. |
| drawer student (ACT vision) | **MEASURED** on Box K/S19 (ACT vision, 100k steps, 200 teacher rollouts/demos, one seed each): S19 student from it98 teacher pinned 25/50 = 0.50 (0.366-0.634), **free base + v2 legs 42/50 = 0.84 (Wilson 0.715-0.917), no-fall 50/50**; NEW student from it300 teacher rollouts (200 eps, libx264 videos) pinned 14/50 = 0.28 (0.175-0.417), free 19/50 = 0.38 (0.259-0.518); high run-to-run variation; **0.85 target NOT met** (0.9x it300 teacher = 0.90 INFERRED); DAgger-style distillation next | **>= 0.85 and >= 0.9x teacher** | A student must both reach an absolute usable skill level and stay within 10% of its teacher (INFERRED 0.9 * 0.719 = 0.647). 0.50 is far below both; the student was trained and evaluated pinned on one cabinet and one seed, not randomized. ACT reference 86% sim cube transfer (scripted demos) and Diffusion Policy Can 0.64-0.98 bracket the 0.85 bar. |
| pick-and-place privileged J2 (state + pose, no images) | **MEASURED**: S19 22/50 = 0.44 (Wilson 0.312-0.577), Box K control rerun 22/50 equals S19; D2 replay parity 20/20 (0.839-1.0); D1 overfit (5 demos) 0/5 = 0.0 (0.0-0.434) at 5k steps; D1b J2 3/5 = 0.60 (0.231-0.882) at 20k steps; ACT temporal ensembling coeff 0.01 on J2 0/50 (0.0-0.071), worse and not adopted; learned eval path lacked the 10-step pre-settle hold; DART retrain pipeline in progress (no eval yet); >=0.85 target NOT met | **>= 0.85** | Privileged pose+state should be the easy ceiling before vision can be judged. 0.44 is weak and 27/50 never grasp; the eval-pipeline gap (no pre-settle hold) is a suspect for understating it, not a reason to lower the bar. Diffusion Policy Square 0.42-0.94 and Can 0.64-0.98 cover the 0.85 band; ACT 86% sim cube transfer supports it as reachable. |
| pick-and-place vision J1 (wrist + global RGB + arm state) | **MEASURED**: S19 13/50 = 0.26 (Wilson 0.159-0.396), weak; Box K D1 overfit (5 demos) 0/5 = 0.0 (0.0-0.434) at 5k steps; temporal-ensembling J1 eval not run (cut for GPU time); DART retrain J1 not run; >=0.80 target NOT met | **>= 0.80** | Vision should approach the privileged target once the pipeline and demos are fixed; today there is an 18-point gap at n=50 (0.26 vs 0.44). ACT 86% sim cube transfer with scripted demos is the anchor for a 0.80 bar, 0.05 below the privileged target. |
| randomized / held-out drawers | **NOT RUN** (only config + unit tests: `teacher_randomized_drawer.yaml`, cabinet/base jitter, four held-out GRScenes audited drawer assets; handle heights CPU-INFERRED; Lightwheel fixtures not audited/local) | **>= 0.75** | A policy that only works on one fixed Lab cabinet at one base pose is not support. 0.75 is the pre-registered transfer floor for randomized/held-out drawers, below the 0.85 in-distribution student target. ODYSSEY OpenCabinet 0.56 seen / 0.51 novel are the transfer anchors; current single-cabinet 0.50/0.719 is not a transfer result. |
| integrated base-free v2 legs | **MEASURED** on Box K (single seed): S19 drawer student free base + v2 legs 42/50 = 0.84 (0.715-0.917), no-fall 50/50 (0.929-1.0; tilt max 8.1 deg), pinned reference 25/50; NEW student free 19/50 = 0.38 (0.259-0.518), pinned 14/50; pinned-trained drawer teacher free base 3/256 = 0.012 (0.004-0.034) despite 0 falls/256 (tilt <=4.6 deg, base drift 3 mm); teacher base-velocity dims held at 0 (first run without hold walked away, 0/256); cause INFERRED: out-of-distribution leg/base observations; target NOT met for teacher (0.012 vs pinned 1.0), student free S19 meets no-fall 50/50 | **within 0.10 of pinned, no-fall >= 0.95** | Freeing the base for integrated manipulation must not cost more than 0.10 of the pinned rate or drop no-fall below 0.95 (pinned v2 stowed is 0.9897). Today the config exists but has no eval; the free-base probes already show a much larger gap (P3 0.727, P4 0.72-0.74). |
| carry test (v2 legs, object held) | **MEASURED** on Box K (attached_cube variant, base free, v2 legs, single seed, n=64/speed): no-fall 52/64 = 0.8125 (Wilson 0.700-0.889) at 0.5 m/s, 11/64 = 0.172 (0.099-0.282) at 0.75 m/s, 6/64 = 0.094 (0.044-0.190) at 1.0 m/s; retained metric INVALID (0/64; frame bug since fixed); strict-expert source failed (above_pick timeout 0/8); **target NOT met**, retrain rule fired, v2.1 training in progress | **no-fall >= 0.95 and retained >= 0.90 per speed** | Carrying an object is a precondition for manipulation while walking. The three pre-registered speeds are capability min / midpoint / max (0.5 / 0.75 / 1.0 m/s; 64 envs/speed); the bar is per speed, so a single bad speed fails the cell. Current data is NONE for this test. |
| leg policy v2 under replayed skill motion (joint-target interface) | **MEASURED** on Box K (single seed, n=256 each): Play-v2 training env on replayed scripted joint targets 189/256 = 0.738 (Wilson 0.681-0.788); random arm commands 0.582 (0.521-0.641); P4-IK 0.750 (0.694-0.799); prior P4 bridge no force 0.742 (190/256, 0.685-0.792) / 20 N 0.719 (184/256, 0.661-0.770; n=256 INFERRED from stored summaries) / P3 all-fixes 0.727 (93/128, 0.644-0.796); training env == bridge => policy OOD, not a bridge bug; **target >=0.95 NOT met / retrain rule fired**, v2.1 training in progress; P4 per-episode records absent, joint-target interface NOT validated | **>= 0.95** | v2 must survive the arm actually moving during manipulation; P4/P3 show it does not (0.72-0.74 vs 0.95) and both prior retrain thresholds (0.90 no-force / 0.80 with force) also fired. P2 v1 0.985 vs v2 0.979 overlapping intervals shows no measurable arm-awareness benefit on the flat random-arm metric. The joint-target interface result is NOT validated (per-episode data absent, interface/numerics still being validated). |
| Chain A | **NOT RUN** (no recorded multi-skill chain evaluation) | **>= 0.5 (n >= 50)** | Multi-skill chains multiply per-skill failure: 0.9^5 = 0.59 and 0.7 with one retry = 0.91 show why individual targets sit high and why even a chain bar of 0.5 needs n >= 50. ODYSSEY chain > 0.40 is the floor reference; 0.5 is the pre-registered Chain A bar. |
| Chain B | **NOT RUN** | **>= 0.5, stretch** | Stretch target at the same 0.5 bar for the harder chain; no result yet, recorded so it is not silently dropped. |

## S20 Box K measured (single seed, all MEASURED)

Sources: `outputs/s20_status/k_decision.md`, `outputs/s20_status/coordinator.md` (Box K, 2026-12-21/22).

- Drawer teacher continued from `model_98` to 400 iterations (Lab recipe + ARX5 0.3 rad/s limit): deterministic
  256-env, closed start, pinned base, seed 42: it200 256/256, it300 256/256 = 1.0 (Wilson 0.985-1.0), it400
  1/256 = 0.004 (0.001-0.022; mean reward 36 at it350, -284 at it399); **>=0.90 target MET at it300** on one
  cabinet, pinned base.
- Drawer student (ACT vision, 100k steps, 200 teacher rollouts): S19 student pinned 25/50 = 0.50 (0.366-0.634),
  free base v2 legs 42/50 = 0.84 (0.715-0.917; no-fall 50/50); NEW student from it300 rollouts (200 eps, libx264
  videos) pinned 14/50 = 0.28 (0.175-0.417), free 19/50 = 0.38 (0.259-0.518); one seed per run, large run-to-run
  variation; **0.85 target NOT met**; DAgger-style distillation is next.
- Pinned-trained drawer teacher with base FREE (v2 legs): 3/256 = 0.012 (0.004-0.034) though legs hold (0
  falls/256, tilt <=4.6 deg, base drift 3 mm); base-velocity action dims ungrounded (held at 0; first run without
  hold walked away, 0/256); cause INFERRED: out-of-distribution leg/base observations.
- Leg policy v2 (n=256): Play-v2 training env on replayed scripted joint targets 189/256 = 0.738 (0.681-0.788);
  random arm commands 0.582 (0.521-0.641); P4-IK 0.750 (0.694-0.799); earlier P4 bridge 0.742/0.719; training env
  equal to bridge => policy out-of-distribution, not a bridge bug; retrain rule fired, v2.1 training in progress.
- Carry test (`attached_cube`, base free, v2 legs, n=64/speed): no-fall 52/64 = 0.8125 (0.700-0.889) at 0.5 m/s,
  11/64 = 0.172 (0.099-0.282) at 0.75 m/s, 6/64 = 0.094 (0.044-0.190) at 1.0 m/s; retention metric INVALID (0/64;
  frame bug since fixed); strict-expert source failed (above_pick timeout 0/8); retrain rule fired.
- Pick-and-place: D2 replay parity 20/20 (0.839-1.0); D1 overfit (5 demos) 0/5 = 0.0 (0.0-0.434) for J2 and J1 at
  5k steps; D1b J2 3/5 = 0.60 (0.231-0.882) at 20k steps; J2 control rerun 22/50 equals S19; ACT temporal
  ensembling coeff 0.01 on J2 0/50 = 0.0 (0.0-0.071), worse and not adopted; J1 TE not run; DART retrain
  pipeline launched with noise 0.005 + layout jitter 0.03 m (100 demos, card 200; no final eval yet).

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
