#!/usr/bin/env python3
"""Turn the per-scene output of ``s17v_validate.sh`` into the pass/fail table the report quotes.

E's script emits a JSON line per scene but no verdict: it records the still statistics, ``lidar_ok`` and the hit count
and leaves the reader to compare them. This reads each scene directory, applies the gates that were agreed before the
run (from docs/scene_compiler.md), and writes ``validate_table.md`` + ``validate_table.json``.

Gates per scene, all of them required:

* the loader reached a rendered frame: the log holds ``[stills] <camera> frame`` and a guide PNG exists;
* exposure in band: mean luminance in [60, 240] on the guide stills;
* the room is visible, not a flat shell: grey-pixel share < 25 % on the guide stills;
* the depth proxy works: ``lidar_ok`` true and at least 1,300 of the pattern's 1,500 rays hit;
* the proxies are hidden from the camera but visible to the caster: the forced-``default`` stills' grey share is
  greater than the guide stills' (the A/B half; "measurably higher" = strictly greater by at least ``--min-grey-gain``).

Usage:
    python3 scripts/host/s17v_validate_report.py --root ~/s17v/validate --out ~/s17v/validate
    python3 scripts/host/s17v_validate_report.py --self-test
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

MEAN_RANGE = (60.0, 240.0)
GREY_MAX = 0.25
HITS_MIN = 1300
MIN_GREY_GAIN = 0.02
FRAME_RE = re.compile(r"\[stills\]\s+\S+\s+frame")
TOOK_RE = re.compile(r"guide still took (\d+) s")


def still_stats(path: Path) -> dict:
    import numpy as np
    from PIL import Image

    arr = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    lum = 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]
    grey = ((arr.max(axis=2) - arr.min(axis=2)) < 0.02)
    return {"png": path.name, "mean": round(float(lum.mean() * 255), 1),
            "std": round(float(lum.std() * 255), 1), "grey_share": round(float(grey.mean()), 3)}


def summarise_scene(scene_dir: Path, min_grey_gain: float = MIN_GREY_GAIN) -> dict:
    log = (scene_dir / "log.txt").read_text(encoding="utf-8", errors="replace") if (scene_dir / "log.txt").is_file() else ""
    summary_path = scene_dir / "summary.json"
    record: dict = {"scene": scene_dir.name}
    if summary_path.is_file():
        try:
            for line in summary_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line.startswith("{"):
                    continue
                row = json.loads(line)
                if row.get("scene") == scene_dir.name or "scene" not in row:
                    record.update(row)
        except json.JSONDecodeError:
            record["summary_parse"] = "invalid json"
    record["e_rc"] = (scene_dir / "e_rc.txt").read_text().strip() if (scene_dir / "e_rc.txt").is_file() else None
    took = TOOK_RE.findall(log)
    record["first_frame_s"] = int(took[-1]) if took else None
    record["frame_lines"] = len(FRAME_RE.findall(log))
    record["log_has_startup"] = "Simulation App Startup Complete" in log
    record["crash_bundles"] = sorted(str(p.relative_to(scene_dir)) for p in scene_dir.glob("crash*") if p.is_dir())

    guide = [still_stats(p) for p in sorted((scene_dir / "guide").glob("*.png"))]
    forced = [still_stats(p) for p in sorted((scene_dir / "forced").glob("*.png"))]
    if guide and "guide" not in record:
        record["guide"] = guide
    if forced and "forced" not in record:
        record["forced"] = forced
    guide = record.get("guide") or []
    forced = record.get("forced") or []

    checks: dict[str, bool | None] = {}
    checks["loader_reached_frame"] = bool(guide) and record["frame_lines"] > 0
    checks["exposure_in_band"] = bool(guide) and all(MEAN_RANGE[0] <= g["mean"] <= MEAN_RANGE[1] for g in guide)
    checks["not_a_flat_shell"] = bool(guide) and all(g["grey_share"] < GREY_MAX for g in guide)
    checks["lidar_ok"] = record.get("lidar_ok") is True
    checks["lidar_hits"] = (record.get("lidar_hits") or 0) >= HITS_MIN
    guide_grey = max((g["grey_share"] for g in guide), default=None)
    forced_grey = max((g["grey_share"] for g in forced), default=None)
    record["guide_grey_max"] = guide_grey
    record["forced_grey_max"] = forced_grey
    checks["proxy_hidden_from_camera"] = (guide_grey is not None and forced_grey is not None
                                         and forced_grey > guide_grey + min_grey_gain)
    record["checks"] = checks
    record["pass"] = all(v is True for v in checks.values())
    return record


def render_table(rows: list[dict]) -> str:
    lines = ["| scene | pass | first frame s | mean lum | grey share | forced grey | lidar_ok | hits | peak VRAM MiB |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        guide = r.get("guide") or [{}]
        mean = ", ".join(str(g.get("mean")) for g in guide[:2])
        grey = ", ".join(str(g.get("grey_share")) for g in guide[:2])
        lines.append(
            f"| `{r['scene']}` | {'PASS' if r.get('pass') else 'FAIL'} | {r.get('first_frame_s')} | {mean} | {grey} | "
            f"{r.get('forced_grey_max')} | {r.get('lidar_ok')} | {r.get('lidar_hits')} | {r.get('peak_vram_mib')} |")
    failed = [(r["scene"], [k for k, v in (r.get("checks") or {}).items() if v is not True]) for r in rows]
    for scene, missing in failed:
        if missing:
            lines.append(f"| `{scene}` failing checks | | {', '.join(missing)} | | | | | | |")
    return "\n".join(lines) + "\n"


def self_test() -> int:
    """Synthetic scene dirs: one that passes every gate, one that fails the proxy A/B."""
    import tempfile

    import numpy as np
    from PIL import Image

    def write_png(path: Path, rgb: tuple[int, int, int]) -> None:
        Image.fromarray(np.full((32, 32, 3), rgb, dtype=np.uint8)).save(path)

    failures = 0
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        good = root / "scene_ok"
        (good / "guide").mkdir(parents=True)
        (good / "forced").mkdir()
        write_png(good / "guide" / "a.png", (120, 110, 100))   # coloured, mid luminance
        write_png(good / "forced" / "a.png", (120, 120, 120))  # grey, same luminance
        (good / "log.txt").write_text("boot\n[stills] ego frame\nSimulation App Startup Complete\nguide still took 41 s\n")
        (good / "summary.json").write_text(json.dumps({"scene": "scene_ok", "lidar_ok": True, "lidar_hits": 1443,
                                                       "peak_vram_mib": 8000}) + "\n")
        (good / "e_rc.txt").write_text("0\n")
        row = summarise_scene(good)
        print("self-test pass-case:", row["pass"], row["checks"], "first_frame", row["first_frame_s"])
        failures += 0 if row["pass"] and row["first_frame_s"] == 41 else 1

        bad = root / "scene_bad"
        (bad / "guide").mkdir(parents=True)
        (bad / "forced").mkdir()
        write_png(bad / "guide" / "a.png", (120, 110, 100))
        write_png(bad / "forced" / "a.png", (120, 110, 100))   # identical: the proxy was never drawn
        (bad / "log.txt").write_text("[stills] ego frame\n")
        (bad / "summary.json").write_text(json.dumps({"scene": "scene_bad", "lidar_ok": True, "lidar_hits": 900}) + "\n")
        row = summarise_scene(bad)
        print("self-test fail-case:", row["pass"], row["checks"])
        failures += 0 if (row["pass"] is False and row["checks"]["proxy_hidden_from_camera"] is False
                          and row["checks"]["lidar_hits"] is False) else 1
        print(render_table([summarise_scene(good), row]))
    print("self-test:", "PASS" if failures == 0 else f"FAIL ({failures})")
    return 0 if failures == 0 else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--root", default=str(Path.home() / "s17v" / "validate"))
    parser.add_argument("--out", default=None, help="where the table is written (default: --root)")
    parser.add_argument("--min-grey-gain", type=float, default=MIN_GREY_GAIN)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)
    if args.self_test:
        return self_test()

    root = Path(args.root)
    out = Path(args.out) if args.out else root
    rows = [summarise_scene(d, args.min_grey_gain) for d in sorted(root.iterdir()) if d.is_dir()]
    if not rows:
        print(f"no scene directories under {root}", file=sys.stderr)
        return 2
    out.mkdir(parents=True, exist_ok=True)
    (out / "validate_table.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    table = render_table(rows)
    (out / "validate_table.md").write_text(table, encoding="utf-8")
    print(table)
    return 0 if all(r["pass"] for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
