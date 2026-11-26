#!/usr/bin/env bash
# Session 12 TRACK A: owner item 3 / session-11 item 1 — the separating test for the front-leg shaking.
#
# The same released JEPLO policy on open floor with a CONSTANT forward command:
#   {0.35, 0.8} m/s  x  {arm mass as in the runtime asset, arm mass scaled to ~0}, ~8 m each, fixed seed.
# Physics only, no camera. Writes one npz per run plus a thrash summary each (name-matched front/rear >8 Hz band,
# roll/pitch rate p99), which is exactly the metric Track B measured in the authors' env (1.008 arm off, 0.963 on)
# and on our fused body in the house (1.766).
#
# usage: s12a_floor.sh   (env: OUT, SCENE, DIST, SPEED_LOW, SPEED_HIGH, MODELS)
set -uo pipefail
P="${ISAAC_PY:-/workspace/isaaclab/isaaclab.sh -p}"
REPO="${REPO:-/workspace/cerberus}"
SCENE="${SCENE:-grscenes:MV7J6NIKTKJZ2AABAAAAADQ8_usd}"
OUT="${OUT:-/workspace/cerberus-data/s12a}"
MODELS="${MODELS:-third_party/jeplo/training/logs/rsl_rl/go2_loco/pretrained/exported}"
DIST="${DIST:-8}"
SPEED_LOW="${SPEED_LOW:-0.35}"
SPEED_HIGH="${SPEED_HIGH:-0.8}"
export CERBERUS_ON_POD=1 CERBERUS_SKIP_MDL_PATH=1
cd "$REPO" || exit 1
mkdir -p "$OUT/floor"
# Kit dies with the startup SIGSEGV on roughly one launch in five on this host class; kit_retry relaunches.
CERBERUS_MAX_LAUNCHES="${CERBERUS_MAX_LAUNCHES:-8}" bash scripts/host/kit_retry.sh -- \
    $P scripts/open_floor_mass_test.py --scene "$SCENE" --start=-3.75,0.73,0 --out "$OUT/floor" \
    --distance-m "$DIST" --models "$MODELS" --speed-low "$SPEED_LOW" --speed-high "$SPEED_HIGH"
for f in "$OUT"/floor/*.npz; do
    [ -e "$f" ] || continue
    $P scripts/host/thrash_analysis.py --tour "$f" --out "${f%.npz}.thrash.json" || true
done
$P - "$OUT/floor" <<'PY'
import glob, json, os, sys
d = sys.argv[1]
rows = []
for f in sorted(glob.glob(os.path.join(d, "*.thrash.json"))):
    r = json.load(open(f))
    rows.append((os.path.basename(f), r))
    keep = {k: r[k] for k in ("front_rear_band_ratio", "roll_pitch_rate_p99", "windows_flagged_fraction",
                              "peak_joint", "note") if k in r}
    print(f"[floor] {os.path.basename(f)} {json.dumps(keep)}")
json.dump([{"file": n, "report": r} for n, r in rows], open(os.path.join(d, "summary.json"), "w"), indent=2)
PY
