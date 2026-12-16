# Audit summary for Kevin

Source: `docs/articulation_audit.md`, `docs/articulation_audit_summary.json`, and the per-asset JSONs in
`outputs/s18_status/art_outputs/{models,scenes}` (read-only). All CPU rows are **INFERRED** (`usd-core`
inspection, never a simulator); nothing here is MEASURED in a simulator. No GRScenes data is copied here.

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
- Handle check: **NOT MEASURED** — `handle_matches = 0` and `handle_too_large = 0` in every set; no
  handle prim matched the `handle/knob/pull` name heuristics, so every joint's `handle` field is null.
  No handle-size comparison was possible.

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
- Opening-direction test above; handle-size comparison (no handles matched).

Predicate unchanged: `articulated_open` stays >= 33% of joint range held 1 s (OpenHEART), 75% secondary.
