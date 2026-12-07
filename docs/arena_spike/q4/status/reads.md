# q4reads — status

Owns `Q4/cpu_findings/**`, `Q4/analysis/**`, `Q4/status/reads.md`. Read-only analysis of files already on the laptop.

## Done

* **Item 0 — hold audit** → `cpu_findings/c0_hold_audit.md` (+ `analysis/e4_close_rise.py`).
  Verdict: the close/lift sends a closed-loop relative-IK **pose servo** (`target − eef`, `ik_scale` 0.5/step,
  20 Hz), never `env.step(hold)`; in E4 the command is **downward** by 11.8–14.2 mm/step and the hand rises
  21.3–26.0 mm. `K0` is therefore not a reproduction of current behaviour; `K1` is.
  **`q4ctrl` can implement against this now.**

## In progress

* Item C3 (gains/config table), then C4 (provenance), then C6 (contacts + figures).

## Blocked

Nothing.

## Needs from others

* `q4ctrl`: `hold="as_run"` in the spec means the C1/K1 servo at a fixed grasp pose, not a zero command.
  If `as_run` is implemented as `zero_delta`, K0 and K1 swap meanings.
* `q4ctrl` / trace schema: the Q3 trace does **not** log `eef_x/eef_y` or the live cube position
  (`pick_xy`/`pick_z` are the *planned* cube pose, constant per attempt). C0 could only use the z component of
  `target − eef`. The Q4 trace schema should add `eef_xyz` and `cube_xyz` per row, otherwise item 0 §4 cannot be
  repeated in full and C6's cube-displacement trace cannot be measured.
* `q4phys`: `pad_w` in `~/cerberus-results/q3_e/E4/trace.jsonl` gives a pad-origin separation of 0.1378 m when
  `finger_m` sums to 0.088 m, and the two pads touch each other (E0) at a 0.0580 m separation. The body origins
  are therefore ~14 mm behind the pad faces each (calibration consistent with the 0.048 m cube). Any geometry
  fitted from `pad_w` must use that offset, or the pads will look 28 mm too far apart.

## How to verify

```bash
python3 docs/arena_spike/q4/analysis/e4_close_rise.py
ruff check docs/arena_spike/q4/analysis/e4_close_rise.py
```
