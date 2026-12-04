# Track Q3 spend (cap 5.00 USD / 4.5 h box time)

Rate: `n3-L40x1-bigroot` on-demand, 1.086559 USD/h all-in. Times are UTC from the Hyperstack create/delete rows.

| box | id | created (UTC) | deleted (UTC) | hours | USD | cumulative h | cumulative USD |
|---|---|---|---|---|---|---|---|
| cerberus-s17-q3-gpu | 1198108 | 06:07:43 | 08:23:34 | 2.2642 | 2.4602 | 2.2642 | 2.4602 |

- Cap remaining: 2.2358 h / 2.5398 USD.
- Setup (driver install, reboot, image pull, CUDA gate) took about 20 min; the rest was the env-build defect hunt
  (D1-D7 in `verdict_S1.json`), with each cycle costing one Kit start (~40 s) plus one build (~60 s).
- No VM remains (`list-vms` returns `{"instances": []}`) and the SSH firewall rule was removed with the box.
- The ledger's shared cumulative figure (about 176 USD / 160.5 h) is inflated by the stale open row
  `cerberus-s17-e-main` (id 1190265); it is not a live VM and is not part of this track's spend.
