# jeplo_lab3 — optional GPL-3.0 derived JEPLO plugin for Isaac Lab 3.0

This directory is the Isaac Lab 3.0 / Isaac Sim 6.2 / Python 3.12 / rsl-rl-lib 5.5.1 port of JEPLO
(`third_party/jeplo`, GPL-3.0). It is **GPL-3.0 derived** and **optional**:

- The core (`common/`, `policy/locomotion/core/`, `planning/`, `policy/locomotion/jeplo_layout/`) **never imports**
  anything from `policy/locomotion/plugins/jeplo_lab3/`.
- The plugin may import non-GPL helpers from `policy/locomotion/jeplo_layout/` (observation layout and weight
  expansion) and from `policy/locomotion/tasks/arm_aware_v2/` (arm kinematics, DCPC, rewards, reachable pose set,
  throughput logging).

| subpackage | role |
|---|---|
| `deploy/` | run-time half: `quat.py` (Lab 3.0 XYZW helpers), `lidar_to_depth_image.py` (25x60 spherical depth image), `jepa_encoder_infer.py` (ONNX/numpy JEPA encoder + actor, `LegPolicyRunner`) |
| `env/` | training environment port of `go2_parkour` (sensor, terrain, motor, tasks) and the arm-aware layer; `env/layout.py` is the observation layout |
| `rl/` | teacher-student CTS training port (modules, algorithm, storage, runner, `checkpoint_io`, `train_jeplo_lab3.py`) |
| `configs/` | training YAML |

Box checklists: `env/README_box.md`, `rl/README_box.md`. Docs: `docs/jeplo_lab3_port/`, `docs/jeplo_deploy_half.md`.

Labels: CPU-executed parts (pure numpy; torch code under the CPU torch venv) are MEASURED on CPU only. Everything
that needs Isaac Sim / Isaac Lab is **UNTESTED IN SIMULATOR**.
