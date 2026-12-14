# Q5 report: cameras and place diagnosis (2026-12-14)

One L40 box, 1.40 h, 1.52 USD (see SPEND.md). Everything below is MEASURED on the box unless labelled. 1 attempt per
case: single-attempt results, not statistics. Scripted pick, not human demos.

## Cameras (config: arm_camera_config.py, composed in go2_arx5_embodiment.py, switch --camera_mode fixed|body|none)

- Fixed global + wrist RGB-D at 224x224 ran in the real record pipeline with enable_cameras (MEASURED). No RTX OOM at
  224 with one env and tiled cameras, so the 128 and --no-stills fallbacks never fired.
- Wrist RGB-D: cube visible at approach, grasp and lift; not blocked by the fingers (they sit at the lower edge); at
  `start` the arm is stowed and the wrist looks at the ceiling, cube not visible (expected). See proof_fixed_grid.png
  (rows: wrist rgb, global rgb, wrist depth; columns: start, approach, grasp, lift). Depth saved as raw metric
  float32 (.npy) plus a preview PNG.
- Body front camera as configured (0.32 m forward, 5 cm up) never sees the cube in any of the four poses: it shows
  wall and floor (proof_body_grid.png). Decision: default stays (a) fixed third-person camera. (b) remains selectable.
- Side-by-side clip: 247 frames, 10 fps, 452x224 (R2: s17/q5/cam_20261214/cam_fixed/proof/attempt_00/side_by_side.mp4).
- HDF5: the recorder DOES store camera observations: data/demo_0/camera_obs/{wrist_cam_rgb (T,H,W,3) uint8,
  wrist_cam_depth (T,H,W,1) float32, global_cam_rgb (T,H,W,3) uint8} next to obs/* (MEASURED, 504 steps at 128x128).
  Caveat: this came from the diagnostic --export_all flag on a FAILED episode, because no pick+place episode
  succeeds yet; the success path uses the same recorder, so it is expected to match (INFERRED).
- Mimic generate re-renders (INFERRED from code, NOT RUN): it re-simulates and writes the recorder's camera_obs, and
  needs cameras enabled; annotate and generate in the Lab subprocess get the camera flags (CPU-tested only).
- Deviation from the request: the wrist camera is NOT 10 cm proximal along the forearm. At that spot it sits inside
  the link5 housing and sees the housing (found in review, tested). It is mounted 10.75 cm from joint6, above the
  housing at (0,0,0.19) in link5, aimed at the pad midpoint. Randomization slot exists (off|light|full), unimplemented.
- Found on the box: the image's Arena has PreStepFlatCameraObservationsRecorderCfg in isaaclab_arena.terms.recorders,
  not in the repo's third_party path. One source of truth is pinned: image Arena `276d9731356e77e974173f6c47cf53d719a764a9`
  (Dockerfile ARG; code imports only `isaaclab_arena.terms.recorders`). The drift table vs third_party `311d0f0` is in
  `docs/arena_spike/q5/ARENA_PIN.md`.

## Place diagnosis (1 attempt each, cameras off, same pick config)

| case | cube z at descend_place start -> end | held at end | status |
|---|---|---|---|
| baseline | 0.4187 -> 0.3353 | no | script_failed |
| place_hold_steps 40 (stationary, gripper closed) | 0.4165 -> 0.3393 | no | max_episode_steps |
| descend_place_speed_scale 0.5 | 0.4203 -> 0.3446 | no | script_failed |
| grasp_forward_offset_m 0.0636 | 0.324 -> 0.324 | cube never lifted (grasp missed) | done_without_success |

Reading (INFERRED): the cube survives a 2 s stationary hold, so it is not released by a gripper-open event; it falls
once the downward descent starts, at either speed. That points at the grasp itself (pads on the cube's top corners,
as the code read predicted) rather than at the servo, and the 6.36 cm forward offset made the grasp miss entirely.
Next test: a grasp-geometry sweep (forward offset 0.02-0.05 m, pick_center_dz) with the wrist cam on, since the
wrist view shows the pad/cube geometry directly.

## Not done / NOT RUN
No successful pick-and-place episode, so no demos; HDF5 on the success path not seen; Mimic annotate/generate with
cameras not run; randomization not implemented.
