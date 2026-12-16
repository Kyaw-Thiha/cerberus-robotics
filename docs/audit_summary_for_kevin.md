# Audit summary for Kevin

Source: `docs/articulation_audit.md`, `docs/articulation_audit_summary.json`, and the per-asset JSONs in
`outputs/s18_status/art_outputs/{models,scenes}` (read-only) plus the regenerated proxy audit in
`outputs/s18_status/art_outputs_v2/{models,scenes}` (`articulation_audit_summary_v2.json`,
`articulation_audit_v2.md`). All CPU rows are **INFERRED** (`usd-core` inspection, never a simulator);
nothing here is MEASURED in a simulator. No GRScenes data is copied here.

## Joint counts (CPU INFERRED)

| set | prismatic (drawer) | revolute (door) | other | total |
|---|---|---|---|---|
| GRScenes articulated model assets (470 USDs) | 434 | 487 | 0 | 921 |
| Composed interaction scenes (38 scenes) | 264 | 320 | 0 | 584 |

All 921 model joints are disabled (`joint_enabled=false`); all 584 scene joints are enabled.

## Joint limit ranges (CPU INFERRED)

- Prismatic: lower -0.400..0.000 m, upper 0.000..3.255 m.
- Revolute: lower -0.785..0.000 rad (-45..0°), upper 0.000..3.142 rad (0..180°) +-rounding;
  summary reports min -45°, max 180°.

## Handle size vs ARX5 gripper opening

- ARX5 max opening: **0.088 m** (two fingers × `GRIPPER_OPEN_M = 0.044 m` in
  `common/cerberus_description/go2_arx5_spec.py`), margin 0.005 m. **INFERRED** from the spec, not
  measured in sim.
- Name-token handle check: **NOT MEASURED** — `handle_matches = 0` and `handle_too_large = 0` in v1; no
  prim matched `handle/knob/pull`. Diagnosis on 10 sampled drawer (prismatic) and 10 door (revolute)
  model joints plus composed scenes: **H1 confirmed** — child prim names under the moving link are generic
  `SM_00..SM_NN` (retail scenes: `Component_N`), never handle tokens, but separate small sub-meshes
  exist (e.g. drawer bars 0.165×0.020×0.035 m and 0.116×0.014×0.013 m; door parts 0.0115×0.027×0.148 m
  and 0.146×0.175×0.117 m). **H2** (handle merged in the front-panel mesh) is false for the sampled
  joints; for the 341 candidate joints with no protruding sub-mesh it cannot be distinguished from a
  missing handle without semantics. Detailed child-prim listing is in the status file (outside git).
- **INFERRED proxy** (added in `usd_inspect.py`; config `handle_proxy`): per movable joint, small
  sub-meshes under the moving link that protrude beyond the union bbox of the large body parts along
  the pull direction (prismatic: world joint axis; revolute: thinnest moving-link axis), excluding parts
  within 0.05 m / 25 % of a hinge axis; grasp dimension = smallest bbox dimension; labelled
  `INFERRED proxy`. It does not change verdicts (candidate list stays 273 objects).
  - Composed scenes, ALL 584 movable joints: 213 protruding graspable (<= 0.088 - 0.005 m), 24 protruding
    too large, 347 no protruding part.
  - **Candidate joints (574 movable joints on the 273 `candidate_openable` objects): 209 have a
    protruding graspable part <= 0.088 m (measured proxy range 0.0–0.0644 m; median 0.013 m), 24 have a
    protruding part but too large, and 341 have none.** By type: prismatic 114 graspable / 144 none;
    revolute 95 graspable / 24 too large / 197 none. (By set: home 27 graspable / 5 too large / 88 none;
    restaurant 182 / 19 / 251; retail 0 / 0 / 2 — 120, 452, 2 candidate joints respectively.)
  - Model-only assets (921 movable joints, all model-only `not_openable`): 371 protruding graspable,
    43 too large, 507 none.
  - Proxy caveats: bbox-based (a two-sided door handle bbox can read too large), 6 near-zero planar
    slivers count as graspable, hinge filter is a heuristic. Re-run on GPU/contact test before relying
    on it as an openability gate.

## Top 5 composed scenes by `candidate_openable` objects (CPU INFERRED)

1. `0018_commercial__scenes__MWF4WLIKTIFZIAABAAAAABY8_usd__start_result_interaction.usd.json` — 78
   candidates (restaurant; 171 joints).
2. `0026_commercial__scenes__MWF4WLIKTIFZIAABAAAAAEA8_usd__start_result_interaction.usd.json` — 41
   candidates (restaurant; 123 joints).
3. `0000_home__scenes__MV7J6NIKTKJZ2AABAAAAADQ8_usd__start_result_interaction.usd.json` — 41
   candidates (home; 120 joints).
4. `0001_commercial__scenes__MV4AFHQKTKJZ2AABAAAAADY8_usd__start_result_interaction.usd.json` — 32
   candidates (restaurant; 46 joints).
5. `0003_commercial__scenes__MV4AFHQKTKJZ2AABAAAAAEI8_usd__start_result_interaction.usd.json` — 18
   candidates (restaurant; 18 joints).

Total across 38 scenes: 273 candidates.

## Opening direction toward the LOWER limit — NOT RUN

Every audited joint records only a local axis letter (X/Y/Z) and body prim paths; the CPU output has no
world-space axis, handle/outward direction or transform, so the sign of the opening direction cannot be
derived from it. **NOT RUN: needs the GPU drive test** (per-joint drive both ways in Isaac Lab). Note
the CPU range data alone shows only 5 of 921 model joints have a range extending below zero
(4 prismatic, 1 revolute); the rest are `0..positive` so "toward lower" would be non-positive motion.

## NOT RUN

- GPU stage of the audit (`gpu_status = not_checked_on_gpu` on every joint).
- Isaac Lab cabinet (`Isaac-Open-Drawer-Franka-v0`): asset not local.
- Arena Lightwheel kitchen fixtures (cabinet, drawer, fridge, microwave): asset not local.
- Opening-direction test above; handle size is only an INFERRED bbox proxy (no real handle
  measurement; GPU grasp/contact test NOT RUN); the proxy does not gate the CPU verdict.

Predicate unchanged: `articulated_open` stays >= 33% of joint range held 1 s (OpenHEART), 75% secondary.
