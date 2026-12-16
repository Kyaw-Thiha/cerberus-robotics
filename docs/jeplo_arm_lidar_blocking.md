# Arm LiDAR blocking (INFERRED, CPU geometry; NOT simulated)

**Labels:** every number in this document is **INFERRED** from robot geometry computed on CPU (ray-capsule
intersection over sampled arm FK poses). None of it is MEASURED in Isaac Sim / Isaac Lab, and the GPU
contact stage is **NOT RUN**. Environment geometry is ignored, so these fractions are an *upper bound* on
what the arm can block in free space (a wall/floor closer than the arm would occlude the arm first).

Code: `policy/locomotion/analysis/arm_lidar_blocking/` (`blocking.py`, `config.yaml`,
`tests/test_blocking.py`). Heatmap: `docs/jeplo_arm_lidar_blocking_heatmap.png` (25 rows × 60 cols).

## Inputs and assumptions

- **Arm FK (reused):** `policy/locomotion/tasks/arm_aware_v2/arm_kinematics.py`, loaded by file path.
  Reuses its chain, joint names, limits and `forward_kinematics` (consistency asserted in tests).
- **Reachable arm poses (reused):** `policy/locomotion/tasks/arm_aware_v2/reachable_pose_set.py` with
  `configs/arm_aware_v2.yaml`: 4096 candidates → 1481 after workspace box → 1481 after contact (contact
  check **NOT RUN**, no hook) → 1399 after perturbation → 1024 after density cap. These are the 1024 poses
  sampled. The workspace box (x 0.10..0.60, y ±0.35, z 0.00..0.60 m in the Go2 base frame) includes
  poses where the arm passes through/near the LiDAR; no self-collision filtering was run.
- **Arm link geometry:** URDF present on this laptop at
  `data/assets/go2_arx5/urdf/go2_arx5.urdf`; mesh bounding boxes read from
  `third_party/arx-model/X5/X5A/meshes/{base_link,link1..link8}.STL`. Each link is approximated by a
  capsule in its link frame (radius is a stated assumption from the mesh cross-section: 0.030–0.055 m for
  links base_link..link5, 0.030/0.040 m for link6 + its wide y-crossbar, 0.020 m for each finger); exact
  numbers and provenance are in `config.yaml`. Gripper assumed open at 0.044 m per finger (stowed pose).
- **Sensor mount:** JEPLO 60×25 depth camera at `(0.275, 0.0, 0.148)` m in the Go2 base frame, rotated
  `(w,x,y,z) = (0,1,0,0)` (180° about x), from `plugins/jeplo/sensor.py`, `scripts/jeplo_nav.py`
  (`OFFSET_POS`, `OFFSET_QUAT_WXYZ`) and JEPLO's `go2_loco_env_cfg.py:234`. (The SLAM rig in
  `common/cerberus_description/sensors/sensor_configs.py` `LIDAR_CFG` is a different 100-channel
  360° LiDAR at `(0,0,0.05)`, not this policy input.)
- **Ray pattern:** JEPLO spherical slice, 25 vertical rays over -4.5..45.5°, 60 horizontal over
  -60..60°, 2.0 m max range, `x=cos(v)cos(h), y=cos(v)sin(h), z=sin(v)` then the 180° x rotation →
  base-frame rays point forward, from +4.5° above to -45.5° below the horizon. 1500 rays = 1500 pixels.
  A ray is blocked in a pose if the segment from the sensor to 2.0 m hits any arm capsule (can measure
  the closest distance between the ray segment and capsule axis).

## Results (INFERRED, CPU geometry, 1024 poses × 1500 rays)

Per-pose blocked fraction of rays/pixels:

| statistic | value |
|---|---|
| mean | 0.0475 (4.75 %) |
| median | 0.0 |
| p95 | 0.3119 (31.2 %) |
| max | 1.0 (100 %) |
| poses blocking ≥1 ray | 0.151 (15.1 %) |
| poses blocking >5 % of rays | 0.098 (9.8 %) |
| poses blocking >10 % | 0.086 (8.6 %) |
| poses blocking >50 % | 0.039 (3.9 %) |

Per-pixel blocking frequency (fraction of poses in which that pixel's ray hits an arm capsule):
min 0.0352, max 0.0723. **Every one of the 1500 pixels is blocked in at least 3.5 % of poses** — the arm
sweeps across the whole frustum in different poses, so no single pixel is always clear and no subset is
stably affected. The max = 1.0 poses are extreme reachable poses (no self-collision check was run) where
a capsule lies right at/across the sensor. Heatmap: `docs/jeplo_arm_lidar_blocking_heatmap.png`.

## Fixed pixel mask vs relocating the sensor

`blocked_pixel_mask(frequency, threshold)` (pure function, threshold in `config.yaml` = 0.05) returns
`frequency >= threshold`; tested on hand cases in `tests/test_blocking.py`. Pixel counts for thresholds
(INFERRED):

| threshold | pixels masked (of 1500) |
|---|---|
| 0.03 | 1500 |
| 0.04 | 1348 |
| 0.05 (YAML) | 513 |
| 0.06 | 59 |
| 0.07 | 7 |
| 0.08 | 0 |

A fixed mask is ineffective here: masking only the pixels blocked most often (threshold 0.05) blinds 34 %
of the image yet still leaves the ~3.9 % of poses where >50 % (up to 100 %) of rays are blocked; any
lower threshold masks essentially the whole image. The blocking is pose-dependent (mean 4.75 %, p95
31.2 %), not a fixed dead-pixel pattern.

Geometry-only relocation checks (same 60×25 pattern and orientation, same pose set; **INFERRED**, physical
bracket/camera feasibility NOT checked):

| sensor origin (base frame, m) | mean blocked | p95 | poses blocking >10 % | poses blocking any |
|---|---|---|---|---|
| (0.275, 0, 0.148) current | 0.0475 | 0.312 | 0.086 | 0.151 |
| (0.400, 0, 0.148) | 0.0200 | 0.002 | 0.025 | 0.053 |
| (0.450, 0, 0.148) | 0.0097 | 0.000 | 0.014 | 0.026 |
| (0.275, 0, 0.050) | 0.0140 | 0.030 | 0.023 | 0.077 |
| (0.275, 0, 0.250) | 0.0671 | 0.444 | 0.138 | 0.237 |
| (0.500, 0, 0.100) | 0.0022 | 0.000 | 0.002 | 0.008 |

Relocating the sensor forward (e.g. 0.40–0.50 m) or lower (0.05 m) reduces mean/p95 blocking by 2–20×
in this model (extreme poses still reach the sensor because the sampled workspace is not self-collision
filtered; a self-motion/contact filter would remove those as well).

## Decision (final)

**Coordinator decision (logged, reversible): keep the v2 training sensor at the v1 mount
`(0.275, 0, 0.148)`, and MASK the arm-occluded pixels dynamically per step; do not relocate the sensor.**
Rationale: keeping the v1 mount keeps the v1 warm start and the stowed-arm reproduction run comparable,
and a Lab `RayCaster` in training only hits the terrain mesh, so the arm never occludes training rays
there; a deployed physical-LiDAR sim does see the arm. Relocation stays a documented alternative only
(numbers above; its physical feasibility is NOT RUN).

The dynamic implementation is:

- `policy/locomotion/analysis/arm_lidar_blocking/dynamic_mask.py` (NOT JEPLO-derived, pure numpy):
  `arm_occlusion_pixel_mask(arm_joint_pos_by_name, ray_dirs_sensor, capsules_cfg, sensor_pose_in_base)`
  → boolean `(..., 25, 60)` mask (leading dims = environments) from the arm FK in
  `arm_aware_v2/arm_kinematics.py` and the capsule list in `config.yaml`; range is `pattern.max_range_m`.
- `torch_mask.py`: optional torch twin (imports torch lazily inside the function), same contract and same
  boolean answer, for the policy device.
- **What an occluded pixel takes:** the JEPLO no-hit value — `max_distance` (2.0 m from the config),
  normalised to **1.0** in the depth image. JEPLO fills unfilled bins with `self.max_distance`
  (`third_party/jeplo/.../sensor/spherical_depth_generator.py:231`, docstring `:199`) and normalises
  `clamp(0, max_distance) / max_distance` (`:302`); the bottom-row dropout also writes `1.0` (`:314`).
  Our `plugins/jeplo/sensor.py` publishes `range / MAX_RANGE_M` with `MAX_RANGE_M = 2.0`, so the dynamic
  mask marks pixels to overwrite with the no-hit value (2.0/2.0 = 1.0 after normalisation).
- **Per-step cost estimate (INFERRED, not measured on GPU):** `rays x capsules x envs` =
  `1500 x 10 x N_env` ray-capsule segment-distance tests per control step (15,000 per env;
  61,440,000 per step at 4096 envs), plus one arm FK + 10 capsule transforms per env. The numpy version
  loops envs/capsules on CPU; the torch twin vectorises the same maths on the device.
- The static-pixel-mask analysis (`blocked_pixel_mask(frequency, threshold)` with `mask.threshold: 0.05`)
  above is kept only as the rejected static alternative; the dynamic mask replaces it because static
  pixels cannot cover pose-dependent occlusion.

## Verification (CPU)

- `$PY -m pytest policy/locomotion/analysis/arm_lidar_blocking/tests/ -q` → **13 passed, 1 skipped**
  (the skipped test is the torch twin, `pytest.importorskip("torch")`; torch is not on this laptop).
  Covers `test_blocking.py` (7) and `test_dynamic_mask.py` (6 + torch skipped): known single-capsule
  geometry, stowed arm ≤5 blocked pixels (measured 0), mask shape/batch shape, batch vs individual
  consistency, input validation, torch module import without torch, torch-vs-numpy parity when torch is
  present.
- `ruff check policy/locomotion/analysis/arm_lidar_blocking/` → all checks passed.
