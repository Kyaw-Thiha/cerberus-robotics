# Q5 camera track: spend ledger (repo copy)

Approved by Kevin (coordinator handoff of 2026-12-13, repeated 2026-12-14):

- Camera session (one L40S, place-phase test folded in): cap 2.5 h / 2.8 USD. Box-side poweroff timer at cap + 10 min.
  At 2.0 h elapsed, stop and report before spending more.
- New track cap: 8.5 h / 9.3 USD (was 7.5 USD / 6.9 h in Q4 PLAN section 5).
- Rate used for arithmetic: 1.09 USD/h (n3-L40x1-bigroot, 1.086559 measured in Q4).

| row | opened | closed | hours | USD | note |
|---|---|---|---|---|---|
| cerberus-s17-q5-cam (id 1214594, L40) | 2026-12-14T12:10:01Z (after 3 "not enough stock" create failures, no cost) | 2026-12-14T13:34:13Z (deleted, VM list empty) | 1.40 | 1.52 (ledger delta 69.76 to 71.28; 1.40 h x 1.0866 = 1.52) | camera proof x2 (first attempt failed on an Arena import path, 0 data), body proof, 4 place tests, HDF5 diagnostic. Stopped at 1.4 h, under the 2.0 h report point |

Track total after this session: Q4 end plus 1.40 h / 1.52 USD. Remaining of the 2.5 h / 2.8 USD session cap: 1.10 h / 1.28 USD (unspent). Remaining track cap: depends on Q4 totals in the shared ledger (Kevin to reconcile; ledger shared figure is inflated by stale row 1190265).

## Place-debug session (2026-12-14, round 2)
Approved: cap 1.5 h / 1.7 USD, one L40, poweroff at cap + 10 min, new track cap 9.0 h / 9.8 USD. At 80% (1.2 h) stop
and report. The stale ledger row 1190265 was already corrected by the ledger row appended 2026-12-05 (reason
"correction"), so no new correcting row was written.

| row | opened | closed | hours | USD | note |
|---|---|---|---|---|---|
| cerberus-s17-q5-place (id 1215054, L40) | 2026-12-14T19:37:16Z | 2026-12-14T20:57:17Z (deleted; list-vms empty; /core/firewalls count 0) | 1.33 | 1.45 (ledger 71.28 -> 72.73) | place debug: run1 instrumented, armP 0.06, armR rot_tol; 0.35 h lost to a hung first launch (512 close-up) |

Q5 track so far: 1.40 h / 1.52 USD (cameras) + 1.33 h / 1.45 USD (place) = 2.73 h / 2.97 USD. Remaining of this session cap: 0.17 h / 0.25 USD (unspent).
