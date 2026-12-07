# Track Q3 spend (cap 4.5 h / 5.00 USD box time)

Rate: `n3-L40x1-bigroot` on-demand, 1.086559 USD/h all-in. Times are UTC from the Hyperstack create/delete rows.

| box | id | created (UTC) | deleted (UTC) | hours | USD | cumulative h | cumulative USD |
|---|---|---|---|---|---|---|---|
| cerberus-s17-q3-gpu | 1198108 | 2026-12-04 06:07:43 | 2026-12-04 08:23:34 | 2.2642 | 2.4602 | 2.2642 | 2.4602 |
| cerberus-s17-q3b-gpu | 1198387 | 2026-12-04 09:41:15 | 2026-12-04 10:28:39 | 0.7900 | 0.8584 | 3.0542 | 3.3186 |
| cerberus-s17-q3c-gpu | 1199984 | 2026-12-05 06:43:40 | 2026-12-05 07:04:27 | 0.3464 | 0.3764 | 3.4006 | 3.6950 |
| q3d | 1203985 | 2026-12-07 17:41:40 | 2026-12-07 17:50:00 | 0.1390 | 0.1510 | 3.5396 | 3.8460 |
| cerberus-s17-q3e-gpu | 1204007 | 2026-12-07 17:51:26 | 2026-12-07 18:06:35 | 0.2525 | 0.2744 | 3.7921 | 4.1204 |
| cerberus-s17-q3f-gpu | 1204088 | 2026-12-07 18:33:12 | 2026-12-07 19:02:28 | 0.4878 | 0.5300 | **4.2799** | **4.6504** |

- **Track total: 4.2799 h / 4.6504 USD of the 4.5 h / 5.00 USD cap** — 95.1 % of hours, 93.0 % of dollars.
  **Headroom: 0.2201 h / 0.3496 USD.**
- **2026-12-07 day (q3d + q3e + q3f): 0.8793 h.** The rows sum to **0.9554 USD** (0.1510 + 0.2744 + 0.5300), which is
  also the track delta (4.6504 − 3.6950). The supplied session figure of 1.1110 USD is not the sum of the rows
  (it looks like q3d is double-counted: 0.9554 + 0.1510 ≈ 1.1064); this file uses the ledger rows.
- Caps as applied: q3d + q3e used 0.3915 h / 0.4254 USD of the 0.7 h / 0.8 USD cap; q3f used 0.4878 h / 0.5300 USD of
  the following 0.6 h / 0.65 USD cap. The combined day would exceed the earlier 0.7 h / 0.8 USD cap if both sessions
  were charged to it; neither individual session did.
- q3d failed provisioning with an SSH key mismatch (nothing ran). q3e ran prep and two crashed E4 launches (Kit
  SIGSEGV at startup). q3f produced E4/E0 measurements; E5/E5B/E1/E2/E3 did not run (read-back, sensor defect, CUDA).
- No VM remains (`list-vms` returns `{"instances": []}`); every firewall rule went with its box.
- The ledger's shared cumulative figure (about 176 USD / 160.5 h) is inflated by the stale open row
  `cerberus-s17-e-main` (id 1190265); it is not a live VM and is not part of this track's spend.
