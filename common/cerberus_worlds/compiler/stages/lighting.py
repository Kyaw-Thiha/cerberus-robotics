"""Stage ``lighting`` (TIER 2, GPU): calibrate the exposure into the render gate's band, and shoot the stills.

GRScenes ships MDL materials with no light calibration, and the repo has already measured what that costs: session 14
found the house's white walls putting delivered frames past the 200 mean luminance ceiling at light scale 0.36, so the
materials layer moved to 0.30. Session 16 then rendered every scene at 0.30 without re-checking. This stage closes that
loop per scene: render a still, MEASURE the frame against the gate's own band (mean luminance in [60, 240], spread
>= 25 -- ``scripts/host/clip_qa.py``), and if it is outside, correct the RTX tonemapper exposure in stops and measure
again. The result is ``lighting.yaml``: the exposure used, the measured numbers, and which stills are evidence.

Why stops and not the light scale: the layer is built once by ``materials`` (a light scale change means rebuilding and
re-binding ~800 materials). The tonemapper's ``exposureCompensation`` is the per-render knob and it is what
``scripts/scene_stills.py --exposure-stops`` already exposes, so calibration does not touch the cached layer.

Tier 1 skips this stage (no Isaac app): the manifest records "tier 1: needs the Isaac app" rather than a fake pass.
"""

from __future__ import annotations

import math
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

NAME = "lighting"
KIND = "gpu"
NEEDS: tuple[str, ...] = ("materials", "occupancy")
MAX_ATTEMPTS = 3
#: Stills per scene: the top-down map plus two eye-level views (a "stills sheet" needs more than one wall).
VIEWS = 3


def kit_available() -> str | None:
    """The Isaac python launcher, or None with the reason the caller should report."""
    for candidate in (os.environ.get("ISAAC_PY"), "/workspace/isaaclab/isaaclab.sh"):
        if candidate:
            path = Path(candidate)
            if path.is_file():
                return str(path)
    if shutil.which("isaaclab.sh"):
        return shutil.which("isaaclab.sh")
    return None


def _luminance(png: Path) -> dict[str, float]:
    """Rec.601 mean and spread of a still, the same statistics ``scripts/host/clip_qa.py`` gates on."""
    import numpy as np

    try:
        import cv2

        img = cv2.imread(str(png), cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError(f"cannot read {png}")
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float64)
    except ImportError:  # pragma: no cover
        import matplotlib.image as mpimg

        rgb = (mpimg.imread(str(png))[..., :3] * 255.0).astype(np.float64)
    lum = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    return {"mean_luminance": round(float(lum.mean()), 2), "luminance_std": round(float(lum.std()), 2)}


def run(ctx) -> dict[str, Any]:
    import yaml

    exposure_cfg = ctx.profile.section("exposure")
    mean_lo, mean_hi = (float(v) for v in exposure_cfg["mean_luminance"])
    std_min = float(exposure_cfg["luminance_std_min"])
    launcher = kit_available()
    if launcher is None:
        return {"status": "skipped",
                "reason": "no Isaac python launcher (ISAAC_PY / isaaclab.sh): lighting needs Kit on a GPU host",
                "tier": 2}

    stills = ctx.path("stills")
    stills.mkdir(parents=True, exist_ok=True)
    spawn = ctx.detail("occupancy", "spawn_candidates") or []
    spawn_arg = f"{spawn[0]['x']:.2f},{spawn[0]['y']:.2f},0.0" if spawn else "0,0,0"
    script = Path(__file__).resolve().parents[4] / "scripts" / "scene_stills.py"

    attempts: list[dict[str, Any]] = []
    stops = 0.0
    chosen: dict[str, Any] | None = None
    for attempt in range(MAX_ATTEMPTS):
        out_dir = stills if attempt == 0 else ctx.stage_work_dir("lighting") / f"attempt{attempt}"
        out_dir.mkdir(parents=True, exist_ok=True)
        # "--spawn=<arg>", not "--spawn <arg>": a spawn with a negative coordinate ("-6.38,-0.76,0.0") is parsed as an
        # option by argparse and the renderer never starts (measured: every scene whose spawn x < 0 failed this way, and
        # the failure looked like a renderer problem in the stage's log).
        cmd = [launcher, "-p", str(script), "--scene", ctx.scene.label, f"--spawn={spawn_arg}",
               "--views", str(VIEWS), "--resolution", "1280x720", f"--out-dir={out_dir}", "--mdl",
               f"--exposure-stops={stops:.2f}"]
        ctx.guard.set_where(f"render attempt {attempt} at {stops:+.2f} stops")
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False,
                              env={**os.environ, "CERBERUS_ON_POD": "1"})
        pngs = sorted(out_dir.glob("*.png"))
        if not pngs:
            attempts.append({"stops": stops, "ok": False, "exit": proc.returncode,
                             "stderr_tail": proc.stderr[-800:]})
            break
        measured = [_luminance(p) for p in pngs]
        means = [m["mean_luminance"] for m in measured]
        stds = [m["luminance_std"] for m in measured]
        frame = {"stops": stops, "ok": bool(min(means) >= mean_lo and max(means) <= mean_hi and min(stds) >= std_min),
                 "mean_min": min(means), "mean_max": max(means), "std_min": min(stds), "stills": len(pngs)}
        attempts.append(frame)
        if frame["ok"]:
            chosen = frame
            break
        # one correction: exposure scales luminance linearly, so shift by log2(target / measured)
        target = 0.5 * (mean_lo + mean_hi)
        stops += -math.log2(max(min(means), 1.0) / target)
        stops = max(-4.0, min(4.0, stops))

    if chosen is None:
        # keep the first attempt's stills (they are the evidence of what the scene renders like) and report the failure
        stills.mkdir(parents=True, exist_ok=True)
        chosen = attempts[-1] if attempts else {"ok": False}
        chosen.setdefault("ok", False)

    doc = {
        "schema_version": 1,
        "scene_id": ctx.scene.label,
        "light_scale_in_layer": float(exposure_cfg.get("light_scale", 0.30)),
        "exposure_stops": round(stops, 3),
        "band": {"mean_luminance": [mean_lo, mean_hi], "luminance_std_min": std_min},
        "in_band": bool(chosen.get("ok")),
        "attempts": attempts,
        "stills": sorted(p.name for p in stills.glob("*.png")),
        "renderer": "Isaac Sim RTX (Kit), scripts/scene_stills.py",
    }
    ctx.path("lighting.yaml").write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    ctx.log(f"lighting: exposure {stops:+.2f} stops, in band {doc['in_band']} "
            f"({chosen.get('mean_min')}..{chosen.get('mean_max')} mean, std>={chosen.get('std_min')})")
    return {"in_band": doc["in_band"], "exposure_stops": doc["exposure_stops"], "attempts": attempts,
            "stills": doc["stills"], "why_not_in_band": None if doc["in_band"] else "exposure ladder exhausted"}
