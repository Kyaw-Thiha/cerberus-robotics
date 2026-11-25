#!/usr/bin/env bash
# Session 9 GPU prep sequence (runs INSIDE the container): grid -> proxies -> footprint -> grid(radius) -> check.
set -uo pipefail
S=${S:-/workspace/cerberus-data/scenes/grscenes/home/scenes/MV7J6NIKTKJZ2AABAAAAADQ8_usd}
OUT=${OUT:-/workspace/cerberus-data/s9}
ID=${ID:-grscenes:MV7J6NIKTKJZ2AABAAAAADQ8_usd}
P="/workspace/isaaclab/isaaclab.sh -p"
export CERBERUS_ON_POD=1 CERBERUS_ALLOW_BAD_DRIVER_RENDER=1 CERBERUS_SKIP_MDL_PATH=1
mkdir -p "$OUT"
cd /workspace/cerberus

# 0. prep (materials, doors, wall colliders) -- skipped when the collider wrapper already exists
if [ ! -f "$S/scene_walls_colliders.usd" ]; then
  bash scripts/host/s9_scene_prep.sh
fi
export CERBERUS_SCENE_USD_OVERRIDE="$S/scene_walls_colliders.usd"

# 1. provisional occupancy (floor height estimated) so the proxies can be built
[ -f "$S/occupancy.npz" ] || $P scripts/build_occupancy.py --scene "$ID" --robot-radius 0.45 --out-dir "$OUT/occupancy"

# 2. proxies read the floor height from the grid
$P scripts/build_scan_proxy.py --scene "$ID" --force
$P scripts/build_floor_proxy.py --scene "$ID" --force

# 3. footprint of the fused body at its stowed pose
$P scripts/host/identity_probe.py --scene "$ID" --out "$OUT/identity.json" --footprint-out "$OUT/footprint.json"

# 4. occupancy grid with the REAL footprint radius (not the 0.25 m default)
RADIUS=$($P scripts/host/footprint_radius.py "$OUT/footprint.json")
echo "[s9] footprint radius $RADIUS m"
$P scripts/build_occupancy.py --scene "$ID" --robot-radius "$RADIUS" --out-dir "$OUT/occupancy"

# 5. does the route still fit, and do the planned paths keep the radius?
$P scripts/host/plan_clearance_check.py --grid "$S/occupancy.npz" --footprint "$OUT/footprint.json" \
    --route /workspace/cerberus-data/s9/route_s9.json --out "$OUT/plan_check.json" || true

echo "[s9] prep+grid done"
