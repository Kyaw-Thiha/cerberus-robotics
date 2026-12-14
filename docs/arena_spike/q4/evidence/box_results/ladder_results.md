# Q4 ladder results (real, scenario=default)

Generated 2026-12-08T03:48:01Z. Phase: `stopped`. Budget: 1.677 h / 2.500 h, $1.822 / $2.70 (67 % of the tighter cap).

| variant | trial | rise mm | HELD | tags | sep m | cube disp m | slip m | offset@close mm |
|---|---|---|---|---|---|---|---|---|
| ACCEPT10 | 0 | 1.3 | yes | HELD | 0.05194 | 0.000670820393249863 | 0.18792 | -0.9 |
| ACCEPT10 | 1 | 1.2 | yes | HELD | 0.05196 | 0.0006403124237433877 | 0.1804 | -0.88 |
| ACCEPT10 | 2 | 0.8 | yes | HELD | 0.051930000000000004 | 0.0007211102550927184 | 0.17343 | -0.95 |
| ACCEPT10 | 3 | 0.7 | yes | HELD | 0.05192 | 0.0007211102550929031 | 0.17799 | -0.89 |
| ACCEPT10 | 4 | 1.1 | yes | HELD | 0.05194 | 0.0006403124237433877 | 0.18588 | -0.88 |
| ACCEPT10 | 5 | 1.2 | yes | HELD | 0.051949999999999996 | 0.000640312423743041 | 0.2012 | -0.94 |
| ACCEPT10 | 6 | 1.2 | yes | HELD | 0.05194 | 0.000670820393249863 | 0.2058 | -0.85 |
| ACCEPT10 | 7 | 1.2 | yes | HELD | 0.05197 | 0.0006403124237433877 | 0.13892 | -0.89 |
| ACCEPT10 | 8 | 0.9 | yes | HELD | 0.05194 | 0.0007071067811867837 | 0.16871 | -0.94 |
| ACCEPT10 | 9 | 0.9 | yes | HELD | 0.05192 | 0.0007211102550929031 | 0.18782 | -0.91 |

## Decisions

* `ACCEPT_PASS` -> `post_acceptance` (adopt None): HELD 10/10 >= 5: acceptance passed

## Committed config

```json
{
  "drive_stiffness": 1000.0,
  "drive_damping": 100.0,
  "drive_effort": 50.0,
  "asset": "padboxes",
  "pad_box_thickness_mm": 5.0,
  "procedure": "pick_pipeline",
  "hold": "as_run"
}
```
