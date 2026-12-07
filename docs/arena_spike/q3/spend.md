# Track Q3 spend (cap 4.5 h / 5.00 USD box time)

Rate: `n3-L40x1-bigroot` on-demand, 1.086559 USD/h all-in. Times are UTC from the Hyperstack create/delete rows.

| box | id | created (UTC) | deleted (UTC) | hours | USD | cumulative h | cumulative USD |
|---|---|---|---|---|---|---|---|
| cerberus-s17-q3-gpu | 1198108 | 2026-12-04 06:07:43 | 2026-12-04 08:23:34 | 2.2642 | 2.4602 | 2.2642 | 2.4602 |
| cerberus-s17-q3b-gpu | 1198387 | 2026-12-04 09:41:15 | 2026-12-04 10:28:39 | 0.7900 | 0.8584 | 3.0542 | 3.3186 |
| cerberus-s17-q3c-gpu | 1199984 | 2026-12-05 06:43:40 | 2026-12-05 07:04:27 | 0.3464 | 0.3764 | 3.4006 | 3.6950 |
| q3d | 1203985 | 2026-12-07 17:41:40 | 2026-12-07 17:50:00 | 0.1390 | 0.1510 | 3.5396 | 3.8460 |
| cerberus-s17-q3e-gpu | 1204007 | 2026-12-07 17:51:26 | 2026-12-07 18:06:35 | 0.2525 | 0.2744 | **3.7921** | **4.1204** |

- **2026-12-07 session: q3d + q3e = 0.3915 h / 0.4254 USD of the 0.7 h / 0.8 USD session cap** (driver was given
  `--session-budget-h 0.56`; the ledger measure is the one against the cap).
  - q3d (1203985) failed provisioning with an SSH key mismatch: nothing ran.
  - q3e (1204007) ran prep and two E4 launches; Isaac Kit crashed at startup with SIGSEGV in the OpenBLAS
    thread-shutdown/fork path. No measurement, no video.
- **Track total: 3.7921 h / 4.1204 USD of the 4.5 h / 5.0 USD cap** — 84.3 % of hours, 82.4 % of dollars, past the
  80 % line (3.6 h / 4.0 USD). Remaining: **0.7079 h / 0.8796 USD**.
- No VM remains (`list-vms` returns `{"instances": []}`); every firewall rule went with its box.
- The ledger's shared cumulative figure (about 176 USD / 160.5 h) is inflated by the stale open row
  `cerberus-s17-e-main` (id 1190265); it is not a live VM and is not part of this track's spend.
