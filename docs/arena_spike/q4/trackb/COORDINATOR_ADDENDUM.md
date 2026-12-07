# Coordinator addendum to the Track B report (2026-12-07)

q4trackb could not list R2 (403 with the laptop's own `r2remote` credential). The coordinator regenerated the scoped R2-only
config the Q3 boxes use (`~/cerberus-results/q3_session/make_r2_conf.sh`, prints no values) and listed with
`rclone lsf --s3-no-check-bucket`. Listing only; nothing was read or downloaded. Output: `r2_listing_20261207.txt`.

MEASURED:
1. **No W2a demo file exists on R2.** Every `.hdf5`/`.h5` object in the whole bucket (17 files) is under `s17/q/...` and is 6,176 bytes
   (or 96 bytes): empty shells written by the failed Q2 record runs, not demos. There is no 3.37 MB, 20-demo file and no `w2a`-named
   prefix. This closes Track B item 3 and confirms its conclusion: **the W2a demos are not recoverable**. Track C therefore stops
   ("if no demos are recoverable, say so and stop"). Demos for imitation learning must be generated fresh after acceptance.
2. **Correction to Track B section 3 ("the W2a asset is gone"): it is NOT gone.** R2 holds
   `embodiment/go2_arx5/legacy/go2_arx5_assembler.usd` (31,556,740 B), `legacy/go2_arx5_sdkX5_assembler.usd` (38,203,534 B) and
   `legacy/go2_arx5_assembler.usd.compose.json` (1,479 B), next to `urdf/go2_arx5.urdf` and `go2_arx5.usd`. Whether the assembler
   file carries W2a's exact collision geometry (Track B and Q2 note the geometry lived in a session layer that may not have been
   saved: `docs/arena_integration_log.md:715,832`) is NOT CHECKED. It matters only if a stop rule sends us to the W2a revival (Track B item 4).
3. The two remaining open items of Track B (exact timestamp in `go2.log:62`, whether the recorder step ran in q11) are on R2 under
   `s17/q/box-q9` and `s17/q/box-q11`; they are not needed for the ladder and were not fetched.
