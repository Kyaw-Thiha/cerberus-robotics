# BoxOps operator notes — Q3 E-series box 1204007 (2026-12-07)

Measured facts only. No key values appear here. This file is operator evidence; Q3's report is Q3's to write.

## Box
- name cerberus-s17-q3e-gpu, id 1204007, flavor n3-L40x1-bigroot, price 1.086559 USD/h
- created 2026-12-07T17:51:26Z, deleted 2026-12-07T18:06:35Z (ledger rows present), lifetime 15 m 09 s = 0.2525 h = 0.2744 USD
- ROM: driver 580.196.11 on NVIDIA L40 (provision: driver/gl/rclone/ffmpeg/docker/rsync/git/env all PASS, rc 0 after one reboot)
- image kevinkyawthiha/cerberus-remote-v6:v6-ga (52.8 GB, pulled twice: interrupted by the driver reboot, re-pulled)
- GPU gate `docker run --rm --gpus all ... nvidia-smi -L` -> "GPU 0: NVIDIA L40" (the image entrypoint is /start.sh, so the gate needs --entrypoint nvidia-smi; plain `docker run IMG nvidia-smi` hangs)
- assets shipped and md5-verified on the box: go2_arx5_patched.usd 44b8980a9fe63dfdbc1b4d41f3cf6e87, go2_arx5_padboxes.usd 54ff359dc7b03235abf98e22434606e8, go2_arx5.urdf 8a3480aa7aa9c3df7dc1376415bdf856
- checkout ~/cerberus-q3 from `git archive HEAD` of s17-q3 (4ac67f2), box-local commit 50f07d4

## Launch
- 18:04:09Z `bash docs/arena_spike/q3/box_session.sh cerberus-robotics s17/q3/e_series_20261207 1796665886 0.56`
- prep rc=0 at 18:04:12Z. prep log: three asset md5s OK, `torch cuda True NVIDIA L40`, **`pxr None`**, **`PhysxSchema absent: cannot import name 'PhysxSchema' from 'pxr' (unknown location)`**, PREP_OK. The pxr/PhysxSchema warning did not stop prep and is worth a look for the next box.

## What failed (exact)
- experiments 18:04:14Z -> 18:04:50Z, driver reported `E4 attempt 1 rc=1 without report/trace`, `E4 attempt 2 rc=1 without report/trace`, `E4 FAILED before writing results`, `E4 READ-BACK NOT OK: readback.json missing`, `no control, stopping`, `E-series done: STOPPED`
- E4/run.log: Isaac Kit started, then crashed about 12 s in with **exit code 139 (SIGSEGV)**. crashreporter backtrace top frames:
  `libscipy_openblas64_-fdde5778.so!blas_thread_shutdown_+0xdf` -> `__libc_fork+0x41` -> `libomni.platforminfo.plugin.so`
  Crash block also records graphicsApi=vulkan, buildVersion 110.4.0, RAM 53.93/56.98 GB.
- This is the known OpenBLAS-thread-shutdown/fork crash. The repo already carries the remedy for it in
  `scripts/host/kit_retry.py:218` and `scripts/host/s17d_queue.sh:27`:
  `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`.
  `docs/arena_spike/q3/box_session.sh` sets none of these in its `docker run -e` list, and offers no env passthrough,
  so the box could not be retried without editing the script (out of scope for BoxOps) — the box was stopped instead.

## Outcome
- E4: 3 attempts configured, 0 trials, no trace, readback_failed, readback_error "readback.json missing"
- missing: E5, E0, E1, E2, E3; not_run: E4; extras_run: none
- video_plan.json written; no video produced (driver skipped it: session stopped before the fixed series)
- No RISE numbers exist; nothing was measured.

## Paths
- R2: r2:cerberus-robotics/s17/q3/e_series_20261207 (note the driver uploaded E4 files under both `E/E4/` and `E4/`)
- laptop: /home/kevin/cerberus-results/q3_e (verdict_E.json, E/E4/{summary,report}.json, E/E4/run.log, logs)
