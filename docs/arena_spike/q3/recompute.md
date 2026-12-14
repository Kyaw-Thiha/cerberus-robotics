# Recomputation from existing traces with the correct convention (review item 1)

`common/cerberus_compat/contact_geometry.py` used to document and unpack `(w, x, y, z)`, while the recorder passes
the **Lab 3.0 `(x, y, z, w)`** values it reads from `body_quat_w` / `eef_quat`. Every per-axis number the recorder ever
wrote into `extra.pad_cube_geometry` was therefore the rotation of a different quaternion. Proof from the same report
that carried the old names: `pick_object_root_pose.root_quaternion_wxyz = [4.8e-6, -2.5e-6, -0.1460, 0.9893]`. Read as
xyzw it is a −16.8° yaw, matching the report's `object_yaw_deg = -17.19°`; read as wxyz it would be a 180° rotation.
Every trace and report value in this project is xyzw.

The fix also makes the decomposition *world -> eef* (`R(q)^T delta`); the old code rotated the world delta by `q`
itself (`R delta`), which is the wrong direction even for the right component order. A known-rotation test pins both:
`(0, 0, 0.7071, 0.7071)` is +90° about z, so a world +X offset is the eef frame's **−Y**
(`test_known_rotation_90_deg_about_z_reads_xyzw`).

## Recompute

Script: `recompute_geometry.py` (pure Python, no simulator). Traces: `evidence/arena/trace_V0.jsonl` (6 attempts) and
`evidence/stage_a/Z0p0/trace.jsonl` (3 attempts). JSON: `evidence/recomputed_geometry.json`; table:
`evidence/recomputed_geometry.md`.

Axes: `along` = eef +X (toward the tips / the approach axis in a top-down grasp), `across` = eef +Y (the finger-close
axis), `vertical` = eef +Z (horizontal in a top-down grasp). `along` is measured **body-origin midpoint -> cube
centre**; the pad *faces* are a further **63.6 mm** along +X (the measured pad-face offset), so subtract 63.6 mm to
compare with the pad-face numbers in `report.md` §3h.

| trace | attempt | along (finger/approach) start -> end | across (close axis) start -> end | vertical start -> end | old wxyz reading at end |
|---|---|---|---|---|---|
| trace_V0 | 0 | +68.7 -> +89.5 mm | +0.1 -> +0.3 mm | +5.0 -> +2.9 mm | -23.5 / -86.4 / +0.6 mm |
| trace_V0 | 1 | +68.9 -> +91.3 mm | +0.0 -> -1.9 mm | +4.0 -> +2.1 mm | -25.4 / -87.8 / +2.4 mm |
| trace_V0 | 2 | +68.7 -> +87.5 mm | -0.1 -> +0.2 mm | +4.2 -> +2.7 mm | -23.3 / -84.4 / +0.6 mm |
| Z0p0 | 0 | +68.6 -> +89.5 mm | +0.0 -> +0.2 mm | +5.1 -> +3.1 mm | -23.4 / -86.4 / +0.7 mm |
| Z0p0 | 1 | +68.9 -> +90.2 mm | -0.0 -> +1.3 mm | +4.1 -> +2.3 mm | -24.2 / -86.9 / -0.6 mm |
| Z0p0 | 2 | +68.6 -> +87.4 mm | -0.0 -> +0.2 mm | +4.2 -> +2.7 mm | -23.4 / -84.3 / +0.6 mm |

The repeated attempts 3-5 in `trace_V0` are the same three attempts of the recorder replayed; they match to 0.1 mm.

## Reading

* **Pad faces at close end**: along end 89.5 / 90.2 / 87.4 mm − 63.6 mm = **+25.9 / +26.6 / +23.8 mm above the cube
  centre**. That reproduces `report.md` §3h (Stage A) to 0.1 mm, which is the cross-check that the pad-face offset and
  the axis are right.
* **Lateral alignment at close start**: `across` is **0.0–0.1 mm** and `vertical` is 4.0–5.1 mm. The 0.25 mm
  "finger-close axis" figure in the report is the `across` component; the 4–5 mm is the *other* horizontal axis
  (`vertical` in the eef frame), i.e. the pads are well centred on the closing axis but sit 4–5 mm off along the
  horizontal perpendicular. The report's "0.25 mm lateral" was quoting the closing-axis component only.
* **The arm rises during the close**: `along` increases by 18.8–22.4 mm from the first to the last close frame
  (90.2 − 68.9 = 21.3 mm on Z0p0 attempt 1), matching the +21.4…+27.2 mm drift in `report.md` §3f. The recomputed
  rise is slightly smaller because it is measured between the first and last *close* frames in the eef frame, not
  against the cube's z at the last frame.
* **The old wxyz reading** put the cube 84–88 mm away on the *close* axis and −23…−25 mm on the approach axis. That is
  the scale of the error the traces carried; it is not a small sign flip.

## Callers of `pad_cube_geometry` (the file's whole public surface)

1. `scripts/arena_mimic_go2_arx5.py:1307` — the recorder's close-frame `extra.pad_cube_geometry` (box records and the
   Arena trace).
2. `common/cerberus_compat/tests/test_contact_geometry.py` — the known-rotation tests (rewritten this session).
3. `common/cerberus_compat/tests/test_trace_geometry_row.py` — three synthetic frames; asserts distances (rotation
   invariant) and `straddles` (unchanged by the fix for its inputs).
4. `common/cerberus_compat/tests/test_recorder_trace_row.py` — calls the **real** recorder `_trace_row` with a
   geometry row; asserts completeness and JSON serialisability (no value assertion).
5. `docs/arena_spike/q3/recompute_geometry.py` — this session's recompute (new, read-only).

No in-sim controller, planner or policy reads these fields; they are evidence only. Q2's archived traces on R2 were not
recomputed here (they are not on this laptop); the same script can be run on them unchanged.
