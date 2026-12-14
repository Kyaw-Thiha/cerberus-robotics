# BoxOps operator notes — Q3 E-series box 1204088 (cerberus-s17-q3f-gpu), 2026-12-07

Measured facts only. No key values appear here. Q3 owns the report; this is operator evidence.

## Box
- name cerberus-s17-q3f-gpu, id 1204088, flavor n3-L40x1-bigroot, price 1.086559 USD/h
- created 2026-12-07T18:33:12Z (ledger create row), deleted 2026-12-07T19:02:28Z
- lifetime 29 m 16 s = **0.4878 h = 0.5300 USD** (cap 0.6 h / 0.65 USD)
- driver 580.196.11 on NVIDIA L40; provision driver/gl/rclone/ffmpeg/docker/rsync/git/env all PASS, rc 0 after one reboot
- image kevinkyawthiha/cerberus-remote-v6:v6-ga (52.8 GB); GPU gate `docker run --rm --gpus all --entrypoint nvidia-smi IMG -L` -> `GPU 0: NVIDIA L40`
- assets md5-verified on the box (patched 44b8980a…, padboxes 54ff359d…, urdf 8a3480aa…); checkout from s17-q3 HEAD 68639ac, box commit 9e0afb3

## Session
- 18:33:12Z create; 18:44:03Z launch `box_session.sh cerberus-robotics s17/q3/e_series_20261207 1796668392 0.6`
- prep rc=0 at 18:44:06Z: assets OK, `torch cuda True NVIDIA L40`, `pxr.Usd/UsdPhysics import ok`, `WARN PhysxSchema absent in this bare interpreter`, `PREP_OK_WITH_WARNINGS`
- No Kit startup crash occurred this time (Q3 v2 retry never needed; every launch shows `crashes=0`).

## Results that are real (3 trials each, MEASURED)
- **E4** (patched asset, normal cube): rise **[23.7, 26.0, 21.3] mm**, mean 23.67, range 4.7, held **0/3**, all tags 0.
  R4 did not fire: E4 max 26.0 mm >= 10 mm, so **Stage A repeats** (matches Stage A's rise).
- **E0** (patched asset, no cube): rise **[2.4, 2.4, 1.4] mm**, mean 2.07, range 1.0, held 0/3, all tags 0.
  Read-back passed (readback.json + physics_dump.json present, 6953 / 9042 bytes), trace 690 KB.
- contact_normals.jsonl is 0 bytes for every variant, so the pad-cube contact normals are NOT RUN (not zero) — the probe never wrote rows.

## What did not run, and why
- **E5**: read-back gate rejected the resize: `cube_edge_m: requested 0.04, observed 0.03692307829856878` (35.3 s). Not a crash; the gate refused the override.
- **E5B** (procedural 4.0 cm box): `READ-BACK NOT OK: readback.json missing` (35.8 s). Per the coordinator this is a contact-sensor defect on the procedural box — do not chase it here.
- **E1, E2, E3**: each died in **~2.3 s** with `torch.cuda.init()` -> `torch._cuda_init()` -> **`RuntimeError: No CUDA GPUs are available`** (full traceback in `<VAR>/run.log`).
  Timeline: E4 succeeded 18:46:33, E0 succeeded 18:49:43; E1 at 18:49:51, E2 18:49:56, E3 18:50:02, all the same failure. A second run with `--only E2,E3` at 18:58:56 (after the video was killed) failed identically in 2.3 s, so it reproduces.

## GPU health at 18:58:33Z (captured in gpu_health.txt)
- `nvidia-smi`: 580.196.11, L40, 41 C, 79 W / 300 W, **926 MiB / 46068 MiB**, 1 % util, persistence On, ECC 0, no MIG
- `dmesg` for `Xid`, `fallen off the bus`, `NVRM`: **no Xid and no bus-drop lines**. The only NVRM line is the module load at 18:38:55 (`NVRM: loading NVIDIA UNIX x86_64 Kernel Module 580.196.11`).
- Interpretation: the GPU answered nvidia-smi and containers with `--gpus all` got a device, yet a fresh container's torch found no CUDA. There is no driver-level fault in the log to explain it. Exact wording of the failure is the `RuntimeError` above.

## Video
- The video step started 18:50:13Z for E4 and had produced **no mp4 and no png** after ~8 minutes; `video/E4/report.json` said `passed: false, incomplete (still running or killed)`.
- At the coordinator's instruction I killed the video and its parent `box_session.sh` at 18:58:4xZ (processes 18434/18475/18577, container 164b4efe33d1) so its retry could not start, then ran `--only E2,E3`.
- **No video and no stills exist for this box.** video_plan.json lists ['E4','E2'].

## Budget
- This box: 0.4878 h / 0.5300 USD of the 0.6 h / 0.65 USD session cap.
- Track after this box: 3.7921 + 0.4878 = **4.2799 h**; 4.1204 + 0.5300 = **4.6504 USD** of the 4.5 h / 5.0 USD cap.
- Session-history boxes for the report: q3 1198108 2.2642 h, q3b 1198387 0.7900 h, q3c 1199984 0.3464 h, q3d 1203985 17:41:40Z-17:50:00Z 0.139 h (SSH key mismatch, nothing ran), q3e 1204007 17:51:26Z-18:06:35Z 0.2525 h, q3f 1204088 18:33:12Z-19:02:28Z 0.4878 h.

## Paths
- R2: r2:cerberus-robotics/s17/q3/e_series_20261207 (95 objects; the driver also mirrors each variant under both `E/<VAR>/` and `<VAR>/`)
- laptop: /home/kevin/cerberus-results/q3_e — verdict_E.json first, then E4/ and E0/ (summary/readback/physics_dump/trace), E5/, E5B/, E1-3/ (failure logs), gpu_health.txt, session.log, experiments.log, prep.log
- earlier box's notes: OPERATOR_NOTES_box1204007.md here, and in git at docs/arena_spike/q3/evidence/box_1204007/
