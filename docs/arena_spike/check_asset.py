"""Print the grasp-relevant facts about a fused USD as JSON (CPU; usd-core). `--json` writes the same."""
import argparse
import json

from common.cerberus_description.usd_checks import verify_grasp_asset

ap = argparse.ArgumentParser()
ap.add_argument("--usd", required=True)
ap.add_argument("--json", default="")
a = ap.parse_args()
r = verify_grasp_asset(a.usd)
out = {
    "path": r["path"],
    "ok": r["ok"],
    "failures": r["failures"][:10],
    "bodies_without_colliders": [k for k, v in r["bodies"].items() if not v["has_collision"]],
    "collider_counts": {k: v["collider_count"] for k, v in r["bodies"].items()},
    "grasp": r["grasp"],
}
print(json.dumps(out, indent=1))
if a.json:
    from pathlib import Path

    Path(a.json).write_text(json.dumps(out, indent=1))
