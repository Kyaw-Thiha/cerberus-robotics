# S18 wave-1 report (coordinator 2, Dec 17-18)

Done: Box A/A2 fixes verified on GPU; v2 (arm-aware, JEPLO, Lab 3.0, warm start) trained to iteration 18965 and evaluated; strict place SOLVED 10/10 (labelled); articulation audit runs on GPU.
Blocked: none. Next: wave 2 (Box D pick_place IL, Box E drawer teacher). Spend: see ledger (Box C ~2.8 h). Kevin: review v2 gate decision below, push main.

| Item | Result | Label |
|---|---|---|
| v1 inference in Sim 6.2 (fixed LiDAR code) | 200 steps, no fall, 0.6 m/s tracked at ~0.566 | MEASURED (Box A) |
| Ported-recipe reproduction (arm stowed, 20 min) | sanity pass, 196 iters, 14.6k env-steps/s | MEASURED (no Phase 0 logs to compare) |
| Arm-aware throughput | 9.2k env-steps/s (4096 envs) in smoke; 11.0k during training | MEASURED |
| v2 training (warm start from v1 16199, zero-init new columns) | iteration 16267 -> 18965 (2766 iters), rc 0, ~6.8 h | MEASURED; warm-start trick INFERRED |
| v2 gate a no-fall, random arm motion | 0.9790 over 4096 eps (>=0.95) PASS | MEASURED |
| v2 gate b velocity tracking | 0.3249 vs same-eval arm-stowed v1 0.3186 (ratio 1.02, limit 1.25) PASS; vs recorded Phase 0 0.1220 (different stack and protocol) ratio 2.66 FAIL | MEASURED; same-eval baseline obtained post hoc, both shown |
| v2 gate c push recovery (8 trials/cell, 144 envs) | mean 0.486 vs recorded Phase 0 0.744 (100 trials/cell, other stack) | MEASURED, small sample, not comparable 1:1 |
| v2 arm-stowed navigation case | no-fall 0.9897, vel err 0.3176 (4096 eps) | MEASURED |
| v1 arm-stowed, NO arm motion (the same-eval baseline; v1 under random arm motion is NOT RUN) | no-fall 0.9888, vel err 0.3186 | MEASURED |
| Joint-target interface (256 eps) | no-fall 0.8242, vel err 0.3828 | MEASURED; DCPC-from-FK stays INFERRED |
| Adversarial gate | NOT RUN | |
| Place strict n=10 | original recorder 0/10 (never released); with strict_place_flow 10/10, rest 2.05 s, trace-only, scripted, seed 1, yaw 0 | MEASURED (scripted expert, no camera) |
| Reachable-pose set | 1024 poses, GPU contact check RUN | MEASURED |
| Articulation audit GPU | reference cabinet 1/1 open; Lightwheel kitchen 17/17 open by drive (assigned drives); GRScenes interaction 0/41 (8 moved >1 mm, all stall) | MEASURED; drives/mass assigned |

Gate decision (Kevin may overrule): v2 is kept as `go2_arx5_locomotion_v2_candidate`, NOT frozen as `_final`. Gate as written (spec: baseline measured on the SAME eval) passes a and b; it fails against the recorded Phase 0 number, which was measured on another stack. Push recovery is clearly lower than Phase 0 but on a small sample. Every manipulation result is labelled "v2 candidate (gate: see wave1 report)". Adversarial NOT RUN.

Deviations: no worktrees; Box A2 and Box C added (fix verification, gate eval, place rerun) beyond the card's A/B/C; Box B overran its cap by ~1.7 h because the laptop slept and the laptop-side kill timer was lost (VM powered off by its own timer, deleted at 06:28 UTC); ledger gets a correction row (Box A) and two top-up rows (wave1-topup, topup2); ledger/guard baseline mismatch of ~1.9 USD noted. Place rerun used a recorder fix (flag strict_place_flow) and the T2 footprint acceptance in place of the 6 mm arrival tolerance (pre-registered values, no loosening). Hyperstack key was invalid until Kevin replaced it. Extra SSH /32 rules were added when the laptop IP changed (deleted with the VMs; firewalls count 0).
Pushes for Kevin: main (commits since a377801).
