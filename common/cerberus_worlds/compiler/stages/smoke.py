"""Stage ``smoke`` (TIER 2, GPU): load the compiled package in the simulator, stand a robot in it, and look around.

A compiled package can be geometrically perfect and still be unusable, and every way that happens has been seen here: a
scene that spawns 100x too large, a robot that sinks through the floor, a depth camera that returns nothing because the
proxy is empty, a ray caster that OOM-kills the host. So the smoke test is a real run, and it records the four numbers
that catch those failures:

* **loaded** -- the package's scene USD loads through the compiled package (render layer + proxies), at metres;
* **standing** -- the robot's root height stays in the standing band for the whole run (session 6's "Gate A passes while
  the robot has sunk through the floor" is why this is a gate);
* **lidar** -- the policy's own 60x25 pattern returns a non-trivial depth image (hits on a real share of rays, not 0 and
  not all-2.0 m);
* **cost** -- peak RAM and peak VRAM of the run, measured, so "drives with slim proxies" is a number.

The work itself is a driver script (``scripts/host/compiler_smoke.py``) because it must run inside the Isaac app in its
own process: this stage launches it, enforces the time budget, and records the JSON it writes.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any

NAME = "smoke"
KIND = "gpu"
NEEDS: tuple[str, ...] = ("validate",)
#: Steps to stand still and settle before the measurement (200 Hz physics, 50 Hz policy).
SETTLE_STEPS = 200


def run(ctx) -> dict[str, Any]:
    from common.cerberus_worlds.compiler.stages.lighting import kit_available

    launcher = kit_available()
    driver = Path(__file__).resolve().parents[4] / "scripts" / "host" / "compiler_smoke.py"
    if launcher is None or not driver.is_file():
        return {"status": "skipped",
                "reason": ("no Isaac python launcher" if launcher is None
                           else f"driver {driver.name} is not in this checkout"),
                "tier": 2}
    out = ctx.stage_work_dir("smoke") / "smoke.json"
    cmd = [launcher, "-p", str(driver), "--package", str(ctx.package_dir), "--steps", str(SETTLE_STEPS),
           "--out", str(out)]
    ctx.guard.set_where("compiler_smoke")
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False,
                          env={**os.environ, "CERBERUS_ON_POD": "1"})
    log = ctx.stage_work_dir("smoke") / "smoke.log"
    log.write_text(proc.stdout[-20000:] + "\n--- stderr ---\n" + proc.stderr[-20000:], encoding="utf-8")
    if not out.is_file():
        raise RuntimeError(f"smoke driver wrote no report (exit {proc.returncode}); log: {log.name} "
                           f"{proc.stderr[-600:]}")
    data = json.loads(out.read_text(encoding="utf-8"))
    passed = bool(data.get("standing_ok") and data.get("lidar_ok") and data.get("loaded_ok"))
    ctx.log(f"smoke: loaded {data.get('loaded_ok')}, standing {data.get('standing_ok')}, lidar {data.get('lidar_ok')}, "
            f"peak RAM {data.get('peak_ram_mib')} MiB / VRAM {data.get('peak_vram_mib')} MiB")
    if not passed:
        raise RuntimeError("smoke test failed: " + json.dumps({k: data.get(k) for k in
                                                              ("loaded_ok", "standing_ok", "lidar_ok")}))
    return {**data, "passes": passed, "log": log.name}
