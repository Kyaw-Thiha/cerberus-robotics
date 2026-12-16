# JEPLO Lab 3.0 plugin (GPL-3.0 derived, optional)

This directory contains code derived from JEPLO
(`third_party/jeplo`, GPL-3.0; Copyright (c) 2026 Qihao Yuan, University of Groningen; see the
upstream `LICENSE` and each file header). It is kept isolated under
`policy/locomotion/plugins/jeplo_lab3/` and is NEVER imported by `core/` or any other package
outside this plugin. The plugin may import non-GPL Cerberus modules (`common/`,
`policy/locomotion/tasks/arm_aware_v2/`, `policy/locomotion/core/`), not the reverse.

Sub-packages:
- `env/` — Isaac Lab 3.0 port of JEPLO's `go2_parkour` DirectRLEnv (LiDAR sensor, parkour terrains,
  Go2 actuators, tasks) plus the arm-aware extension (`ObservationLayout`, task registration,
  `README_box.md`). Simulator-facing code is UNTESTED IN SIMULATOR; pure numpy parts have CPU tests.
- `rl/` — JEPLO teacher-student CTS fork ported to rsl-rl-lib 5.5.1 (separate owner).
- `deploy/` — deployment adapters (separate owner).

Licence of this plugin: GPL-3.0 (inherited from JEPLO). Nothing here is copied into core modules.
