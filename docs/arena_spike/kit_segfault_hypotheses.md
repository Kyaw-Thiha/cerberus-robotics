# Kit startup segfaults: hypotheses and the first-minute tests

Observed 2026-12-01 (Q part 2), box `cerberus-s17-q`, image `cerberus-remote-v6:v6-ga`, driver 580.196.11:

| launch | time | result |
|---|---|---|
| `arena_spike_go2.py` (control, no cameras) | 18:33 | started, ran 4 envs × 100 steps |
| `arena_mimic_go2_arx5.py smoke` (no cameras) | 21:03 | started, reached `compose_env` |
| `arena_mimic_go2_arx5.py record` (no cameras) | 21:05 | started, ran 14 attempts |
| `arena_mimic_go2_arx5.py record` (no cameras) | 18:53, 18:59, 21:23 ×2 | **SIGSEGV** in `omniCoreStart` / `carb`, 1.2–18 s, dump in `/isaac-sim/kit/data/Kit/IsaacLab/3.0/*.dmp.zip` |
| `smoke_gpu_not_run.py` (`enable_cameras=True`) | 18:16 | never reached the app; killed after 15 min |

So it is roughly a coin flip, not a deterministic failure, and the one camera-on launch also hung (later the same box
failed RTX with `VkResult: ERROR_OUT_OF_DEVICE_MEMORY`). Clearing the host-mounted Kit/shader caches once did not
change it. `scripts/host/vm_container.sh` **was** used, so the Warp kernel cache was persisted
(`~/cerberus-data/cache/warp` → `/root/.cache/warp`, `WARP_CACHE_PATH` set): the 15-minute camera-on start was **not**
first-run compilation, and the later "hang" of the draft smoke was the app never coming up, not a slow one.

## Hypotheses, and the test that separates each (run in the first 5 minutes of a session)

The wrapper `docs/arena_spike/kit_launch.py` records `/dev/shm`, `vm.max_map_count`, `ulimit -a`, the driver and the
core dumps per attempt, so these answers come for free if a crash happens.

1. **Concurrent Kit instances** (two containers on one GPU, shared host-mounted kit/shader caches).
   *Test:* `docker ps` before each launch; run one container at a time; if a launch crashes, wait 10 s and retry
   with no other container alive. *Discriminator:* crashes stop when strictly serial. (On 2026-12-01 the first crash
   coincided with a second container; later crashes did not, so this is necessary but not sufficient.)
2. **`/dev/shm` too small** (Kit/PhysX shared memory; the default is 64 MB in Docker unless `--ipc host`).
   *Test:* `df -h /dev/shm` (recorded by the wrapper). `vm_container.sh` already uses `--ipc host`, so expect a
   large shm; if a hand-run `docker run` omits `--ipc host`, that is the bug.
3. **`vm.max_map_count` too low** for the number of mappings a Kit app creates.
   *Test:* `cat /proc/sys/vm/max_map_count`; if `< 1048576`, `sudo sysctl -w vm.max_map_count=1048576` and relaunch.
   *Discriminator:* crash goes away for the rest of the session.
4. **File-descriptor / core ulimits or a core-dump write failure during startup** (a crash that tries to write a
   core into a full or read-only path can compound into a worse crash).
   *Test:* `ulimit -a` (wrapper) and `df -h` on the dump path; set `ulimit -c 0` and relaunch to see whether the
   crash changes shape.
5. **Driver / image mismatch** (`omniCoreStart` dies early, before any of our code, with carb version-skew warnings:
   `carb::ujitso::IFactory v0.3 against v0.2` on the 18:22 crash).
   *Test:* `nvidia-smi --query-gpu=driver_version`, then run the smallest possible app:
   `isaaclab.sh -p -c "from isaaclab.app import AppLauncher; AppLauncher({'headless': True}); print('up')"` three
   times and count. *Discriminator:* if the bare app also crashes ~50 % of the time with the same signature, it is
   the image/driver, not our scripts, and the wrapper's retries are the right mitigation; if the bare app is
   stable, the trigger is in our launch arguments (cameras, `--enable_cameras`, our `AppLauncher` argument object).

**Mitigation already in place regardless of which is true:** `kit_launch.py` gives each launch 120 s to reach a
readiness marker, retries up to 3 times, keeps per-attempt logs and copies the newest Kit logs and core dumps into
the results folder, and distinguishes "never started" (retry) from "ran and failed" (do not retry, that is data).
