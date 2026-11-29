# Fine-tune evidence (item 7, step 1)

The training logs (TensorBoard event files) from the resumed run were NOT kept: the run directory lived on
the session-12 training VM and only the checkpoints, the evaluation records and the reports were copied
out. What follows is therefore measured from the three evaluated checkpoints, not plotted from a learning
curve.

fall counts are ~Poisson over 6 cells with a mean of 33, so a difference of fewer than about 6 deaths is one cloud, not an ordering; 64 envs x 20 s per cell, one seed.

| checkpoint | arm | falls | falls/env-s | mean err (m/s) | p95 (m/s) | achieved (m/s) | >8 Hz front/rear | attitude p99 (rad/s) |
|---|---|---|---|---|---|---|---|---|
| released (model_15000) | arm off | 34 | 0.02658 | 0.1173 | 0.3155 | 0.783 | 1.0083 | 2.24 |
| released (model_15000) | arm on | 33 | 0.02579 | 0.1275 | 0.5107 | 0.7613 | 0.9634 | 2.20 |
| adapted @15750 | arm off | 30 | 0.02345 | 0.1268 | 0.4481 | 0.7787 | 1.0126 | 2.31 |
| adapted @15750 | arm on | 33 | 0.02579 | 0.1235 | 0.4146 | 0.7624 | 1.0449 | 2.24 |
| adapted @16199 | arm off | 31 | 0.02423 | 0.122 | 0.3574 | 0.7651 | 1.0101 | 2.38 |
| adapted @16199 | arm on | 35 | 0.02736 | 0.1248 | 0.4003 | 0.7724 | 0.9973 | 2.24 |

Plot: `outputs/videos/2026-11-27_s14/finetune_evidence.png`
