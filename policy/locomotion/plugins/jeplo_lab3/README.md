# jeplo_lab3 — optional JEPLO deployment plugin for Isaac Lab 3.0

This directory is **GPL-3.0-derived** (JEPLO is GPL-3.0; see the parent repository `LICENSE`/`third_party/jeplo`).
It is an **optional plugin**: the core (`common/`, `policy/locomotion/core/`, `planning/`) never imports it, and
none of its pure-numpy deployment modules import core simulator code.

Scope (task jdeploy): the deployment half needed to run a JEPLO-style perceptive leg policy (the existing adapted
v1 ONNX pair, v2 later) inside the Isaac Sim 6.2 / Isaac Lab 3.0 stack (Python 3.12, XYZW quaternions).

| file | role |
|---|---|
| `deploy/quat.py` | Lab 3.0 XYZW quaternion helpers (rotate inverse, projected gravity, WXYZ/XYZW conversion) |
| `deploy/lidar_to_depth_image.py` | pure-numpy port of JEPLO's 25x60 spherical depth image generator, plus Lab 3.0 raycaster-hit helpers |
| `deploy/jepa_encoder_infer.py` | lazy ONNX/onnxruntime JEPA encoder + actor wrapper and `LegPolicyRunner` (10-frame proprio history, 10 Hz estimator, 50 Hz actor, joint targets by name) |

All modules are CPU-tested under `deploy/tests/` with `pytest` (numpy only; torch/isaaclab/onnxruntime imported
lazily). Anything that touches Isaac Lab / Isaac Sim is labelled **UNTESTED IN SIMULATOR** in its docstring.
