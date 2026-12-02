# Kit startup segfaults: the five hypotheses, ranked against the evidence we already have

Evidence base: the artefacts uploaded from the 2026-12-02 box (`R2 s17/q/box-session-q3/`), namely
`launch_convert/environment.json` (captured by the wrapper before the first launch) and the crash lines in
`convert.log`, `convert_1.log`, `record_fixed.log`, `video_test.log`.

## What the artefacts say

- `graphicsApi = 'vulkan'` is in the crash metadata of **every** segfault (03:51:45, 04:05:10, 04:05:11).
- The camera-on launch logs `carb.windowing-glfw.plugin … GLFW initialization failed` and then the same carb
  version-skew warning, i.e. the graphics stack, not our Python.
- `launch_convert/environment.json`: `/dev/shm` **30.6 GB** total (the container uses `--ipc host`),
  `vm.max_map_count` **1048576**, `ulimit -c unlimited`, `nproc` 28, driver **580.196.11**, GPU memory 3 MiB used.
- The driver swap on that box installed `nvidia-driver-580 libnvidia-gl-580` and purged
  `*nvidia-570*` + `libnvidia-extra-570` — but **never installed `libnvidia-extra-580`**.
- Track V independently hit the same failure and traced it to exactly that: the 570 purge leaves the GL/Vulkan
  bits inconsistent, no ICD is found, and Kit dies in `omniCoreStart`. Their fix is
  `dpkg -r --force-depends libnvidia-extra-570` then install `libnvidia-gl-580 libnvidia-extra-580`.

## Ranked

1. **Broken Vulkan/GL stack after the 570→580 swap (no usable ICD). — SUPPORTED, best explanation.**
   Every crash is at graphics init with `graphicsApi = vulkan`; GLFW cannot initialise; the install list omitted
   `libnvidia-extra-580`; an independent track reproduced and fixed it. The intermittency fits a partially-resolved
   ICD (the loader sometimes falls back).
2. **Concurrent Kit instances / shared Kit caches. — NOT SUPPORTED.** The 03:51:45 crash ran with no other
   container alive (checked `docker ps` at the time); crashes continued with the GPU idle.
3. **`/dev/shm` too small. — EXCLUDED.** 30.6 GB free at the time of the crash (`--ipc host` in `vm_container.sh`).
4. **`vm.max_map_count` too low. — EXCLUDED.** 1,048,576, the recommended value for Kit.
5. **ulimits / core-dump path / TMPDIR space. — EXCLUDED.** `ulimit -c` unlimited, 785 GB free on `/`, no write errors
   in the crash lines.

A sixth, weaker candidate: the image's own Vulkan/GL libraries versus driver 580.196.11 (a genuine version mismatch,
not a missing ICD). It shares the fix path (a clean 580 install) and is separated by T1/T3 below.

## Tests to run in the first minutes of the next session (and what each answer means)

| # | command | expected if hypothesis 1 is right |
|---|---|---|
| T1 | `ls -l /usr/share/vulkan/icd.d/ /etc/vulkan/icd.d/ 2>&1` | no `nvidia_icd.json` **before** the fix; present **after** |
| T2 | `dpkg -l \| grep -E 'nvidia-(extra\|gl\|driver\|dkms)'` | `libnvidia-extra-580` missing before; present after |
| T3 | `isaaclab.sh -p -c "from isaaclab.app import AppLauncher; AppLauncher({'headless': True}); print('up')"` ×3 | 3/3 up after the fix, ~50 % before |
| T4 | `ldconfig -p \| grep -c vulkan` and `vulkaninfo --summary` if installed | libvulkan present in both cases; the ICD loader reports **no** driver before |
| T5 | `docker ps -q \| wc -l` before each launch | 0 every time; rules out hypothesis 2 |

If T1 shows a valid ICD and T3 still crashes, hypothesis 6 (library mismatch) is the one to chase next; the
`kit_launch.py` wrapper keeps every attempt's log and core dump so that case is measurable rather than guessed.
