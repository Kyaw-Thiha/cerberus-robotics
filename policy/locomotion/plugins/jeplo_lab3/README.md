# jeplo_lab3 — optional GPL-3.0 derived plugin

This directory contains the Isaac Lab 3.0 / rsl-rl-lib 5.5.1 port of JEPLO
(`third_party/jeplo`, GPL-3.0). It is **GPL-3.0 derived** and **optional**:

- The repository core (`common/`, `policy/locomotion/core/`, `jeplo_layout/`, etc.) **never imports**
  anything from `policy/locomotion/plugins/jeplo_lab3/`.
- The plugin may import non-GPL helpers from `policy/locomotion/jeplo_layout/` (observation layout and
  weight expansion) and from `policy/locomotion/tasks/arm_aware_v2/` (throughput logging, kinematics).
- Subpackages: `rl/` (teacher-student CTS training port), `env/` (Lab 3.0 environment port, owned by the
  env track), `deploy/` (deployment helpers, owned by the deploy track), `configs/` (training YAML).

GPL notice: files in `rl/` that are ports of JEPLO's
`third_party/jeplo/training/rsl_rl/rsl_rl/` (and the lejepa dependency used by its estimator) carry the
JEPLO GPL-3.0 obligation. See `third_party/jeplo/LICENSE` and `docs/jeplo_lab3_port/breakage_rl.md`.

Everything simulator-facing here is **UNTESTED IN SIMULATOR** (CPU-only session); torch-dependent code is
**UNTESTED WITHOUT TORCH** on the laptop. Box checks are in `rl/README_box.md`.
