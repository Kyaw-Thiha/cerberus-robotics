# E's loader-fix check on D's GPU box (main11)

**What was run**: E's own queue, from E's tree at **`0e66835`** (parked `s17-e`, clean), copied to the VM at
`~/cerberus-e` and mounted as the container repo. `s17-e` itself was never edited or committed to.

```
env CERBERUS_HOST_REPO=$HOME/cerberus-e CERBERUS_HOST_DATA=$HOME/cerberus-data \
  bash scripts/host/s17e_round5.sh --minutes 35
```

Machine: `cerberus-s17-d-main11` (L40, driver 580.196.11, image `kevinkyawthiha/cerberus-remote-v6:v6-ga`).
Full log: `outputs/s17_status/e_round5_main11.log` here and `R2:s17/e/loader_check_main11.log`.

## Result: the loader does NOT load, and the reason is upstream of it

| step | outcome |
|---|---|
| environment gate | driver `580.196.11`, container CUDA gate **1**, python deps **ok**, docker image **1** |
| assets | materials 12 G, commercial scenes fetched to 14 G; two `ln` warnings (a `*` glob for `models`/`Materials`) |
| **compile** | **ok** — package `b017ec80ffb474f0` written for `MWF4WLIKTIFZIAABAAAAACY8_usd`, `report ok` |
| **still** (loader: physics = `collision_proxy`, visual collisions OFF) | **FAILED after 30 s, 0 PNGs**: `FileNotFoundError: compiled package collision proxy /workspace/cerberus-data/s17e5/compiled/grscenes/MWF4WLIKTIFZIAABAAAAACY8_usd/b017ec80ffb474f0/...collision_proxy.usd is missing; recompile the scene` |
| **smoke** (`compiler_smoke --package …`) | **not reached**: `compiler_smoke.py: error: unrecognized arguments: --scene grscenes:MWF4WLIKTIFZIAABAAAAACY8_usd` |
| `lidar_ok` | **not produced** |
| first-frame timing | **not measurable**: the still exited in the loader's own guard before any frame |
| same still on `MV5M25QKTKJZ2AABAAAAAAI8_usd` | identical: 30 s, 0 PNGs, same missing-collision-proxy guard |

**Reading**: the loader fix behaves exactly as designed — it refuses a package whose `collision_proxy.usd` is absent
instead of silently loading the render geometry with its own colliders. The defect is in the **compiler output**: the
compile step reports success and writes the package, but the package has no collision proxy, so "recompile the scene" is
the loader's correct advice and the compile is what needs fixing. Two independent problems in E's invocation were also
exposed: the `ln` glob for `models`/`Materials`, and `compiler_smoke.py` being called with `--scene`, which it does not
accept.

**Verdict on `b7f72bb`: NOT validated** under the coordinator's rule (a rendered frame plus a GPU `lidar_ok`). What *is*
validated is that the loader's guard fires on an incomplete package, which is the behaviour the fix was meant to add.

**Cost of this check**: ran inside the single main11 session, ~10 minutes of it (~0.18 USD).
