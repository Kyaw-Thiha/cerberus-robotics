# Track Q3 spend (cap 5.00 USD / 4.5 h box time)

Rate: `n3-L40x1-bigroot` on-demand, 1.086559 USD/h all-in. Times are UTC from the Hyperstack create/delete rows.

| box | id | created (UTC) | deleted (UTC) | hours | USD | cumulative h | cumulative USD |
|---|---|---|---|---|---|---|---|
| cerberus-s17-q3-gpu | 1198108 | 2026-12-04 06:07:43 | 2026-12-04 08:23:34 | 2.2642 | 2.4602 | 2.2642 | 2.4602 |
| cerberus-s17-q3b-gpu | 1198387 | 2026-12-04 09:41:15 | 2026-12-04 10:28:39 | 0.7900 | 0.8584 | 3.0542 | 3.3186 |
| cerberus-s17-q3c-gpu | 1199984 | 2026-12-05 06:43:40 | 2026-12-05 07:04:27 | 0.3464 | 0.3764 | **3.4006** | **3.6950** |

- This is the measured track total **before** the 2026-12-07 session (3.4006 h / 3.6950 USD of 4.5 h / 5.0 USD).
- The 2026-12-07 session is CPU-only so far (E-series preparation, no box). Its cap is 0.7 h / 0.8 USD; when the box
  runs, add its create/delete rows here and to `report.md` §6.
- Cap remaining before the box: **1.0994 h / 1.3050 USD** (the session cap is the tighter 0.7 h / 0.8 USD).
- Box 1199984 ran only the offset-0 control variant (rule D stopped the sweep) in 0.3464 h. The asset env var and the
  read-back gate caught a wrong env name before any attempt ran.
- No VM remains (`list-vms` returns `{"instances": []}`); firewall rules were removed with their boxes.
- The ledger's shared cumulative figure (about 176 USD / 160.5 h) is inflated by the stale open row
  `cerberus-s17-e-main` (id 1190265); it is not a live VM and is not part of this track's spend.
