# Recomputation from existing traces with the correct convention (review item 3)

The recorder's field names said `*_wxyz` but Lab 3.0 stores **(x, y, z, w)**. Proof from the same report that carried
the name: `pick_object_root_pose.root_quaternion_wxyz = [4.8e-6, -2.5e-6, -0.1460, 0.9893]`. Read as xyzw it is a
−16.8° yaw, matching the report's `object_yaw_deg = -17.19°`; read as wxyz it would be a 180° rotation. Every trace and
report value in this project is xyzw.

## Q3 numbers — old vs new

| number | old (wrong order) | new (xyzw) | changed? | source |
|---|---|---|---|---|
| pad lateral offset at close end | 2.4 mm | **0.25 mm** | **CHANGED** | `evidence/arena/trace_V0.jsonl` |
| pad height above cube centre | 2.4 cm | **2.39 cm** | not materially (2.39 vs 2.4) | same |
| fingertip lowest z | 0.4658 / 0.4679 (bogus) | **0.3399 / 0.3411** | **CHANGED** | `tip_support.py` |
| tip above support | +9.3 / +9.6 cm (bogus) | **+4.2 / +4.3 cm** | **CHANGED** | same |
| lowest reachable z offset | −0.146 m (bogus) | **−0.019 m** | **CHANGED** | same |
| TCP vs pad faces | 3.15 mm | **3.15 mm** | unchanged (asset geometry, never used the trace quat) | `artifact_audit_*.json` |
| pad-to-cube yaw alignment | not previously computed | **0.05°** (commanded close-axis 162.81°, achieved 162.76°) | new | `trace_V0`, `control_report.json` |
| IK orientation error | 0.05 rad (Q2 report) | **0.0492 rad about +Y** — unchanged; it is a Lab-math residual on the Y axis, not yaw, and the convention fix does not touch it | unchanged | `control_report.json` diagnostics |

## Q2 numbers — old vs new

Recomputed from the Q2 traces still on R2 (`s17/q/box-q4/trace_q4_base.jsonl`, `box-q5/trace_q5_hold.jsonl`).

| number | Q2 reported | recomputed, body origins | recomputed, pad faces | reading |
|---|---|---|---|---|
| pad–cube lateral at close | 3 mm | 3.1–3.9 mm | 2.9–3.7 mm | consistent; unchanged |
| pad–cube lateral at first lift | grows to 15 mm | 2.9–8.7 mm | 2.6–7.2 mm | Q2's 15 mm is a later frame; direction unchanged |
| cube minus pad-mid z at close | −0.092 m | **−0.087 … −0.091 m** | **−0.024 … −0.028 m** | Q2's number is **body-origin-referenced**; against the pad faces it is −2.4 to −2.8 cm |
| cube minus pad-mid z at first lift | −0.171 m (end of lift) | −0.092 … −0.095 m | −0.028 … −0.031 m | the −0.171 comes from a later frame/older geometry path; not comparable |

The 6.36 cm gap between the two z columns is the pad-face offset. Q2's conclusion ("pads are 9 cm above the cube")
was therefore a body-origin artefact; the pad faces were 2.4–2.8 cm above the cube centre.

## Why Q2's per-axis decomposition is untrustworthy

`common/cerberus_compat/contact_geometry.py:38` documents `Quat = (w, x, y, z)` and `_quat_rotate` unpacks `w` first,
but the recorder passes Lab 3.0 **xyzw** values into it. So `along_finger_axis_m` / `across_m` / `vertical_m` in every
Q2/Q3 trace `extra` are mis-rotated. The raw `pad_mid_w` and `cube_minus_pad_mid_m` are unaffected. Listed in
`quat_audit.md` for review; **not edited** (instruction: recorder only).

## What cannot be recomputed

The full IK orientation error needs the recorder's internal `q_des`, which is not written to the trace; only the
report's `rotation_error_vector_rad` (0.0492 rad about Y at retreat) exists. The pad-to-cube yaw above is the
projected close-axis comparison, which is the part the trace can settle.
