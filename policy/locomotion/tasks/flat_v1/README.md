# flat_v1 — v1 (arm-stowed) leg policy recipe pointer

The v1 / Phase 0 recipe was **not moved**. It lives at:

- training entry: `policy/locomotion/train.py`
- platforms / task registration: `policy/locomotion/core/platforms/{go2,go2_arx5}/`
- push curriculum + config helpers: `policy/locomotion/core/{push_disturbance_cfg,curriculum}.py`
- evaluation: `policy/locomotion/eval/` (`push_recovery_eval.py`, `contract_check.py`)
- configs / presets: `policy/locomotion/core/configs/`, `configs/capabilities/`
- documentation: `policy/locomotion/README.md`, `policy/locomotion/REFERENCES.md`,
  `docs/locomotion_v2_recipe.md` §3, `docs/reports/phase0_ga_parity.md`

v2 (arm-aware) prep code is under `policy/locomotion/tasks/arm_aware_v2/`; its config is
`policy/locomotion/tasks/arm_aware_v2/configs/arm_aware_v2.yaml`. Navigation (arm-stowed v1) and
manipulation (v2) use DIFFERENT leg policies switched at skill boundaries with zero velocity
(decision logged in `docs/locomotion_v2_recipe.md` §4).
