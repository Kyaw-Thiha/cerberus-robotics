#!/usr/bin/env bash
# Session 11 scene prep, in the order the pipeline needs (all inside the Isaac container on the scene VM).
#
# Differences from session 9: the wall colliders are the session-10 CUBOIDS (372 static boxes from the non-inflated
# grid), not the triangle fence that ejected the robot at 315 m/s. The exposure light scale stays 0.36 (session 8
# calibration). Every derived asset is rebuilt because the collider layer changes what PhysX sees.
#
# usage: s11_scene_prep.sh [--skip-materials]
set -uo pipefail
S=${S:-/workspace/cerberus-data/scenes/grscenes/home/scenes/MV7J6NIKTKJZ2AABAAAAADQ8_usd}
SCENE=${SCENE:-grscenes:MV7J6NIKTKJZ2AABAAAAADQ8_usd}
OUT=${OUT:-/workspace/cerberus-data/s11}
REPO=${REPO:-/workspace/cerberus}
P="${ISAAC_PY:-/workspace/isaaclab/isaaclab.sh -p}"
SKIP_MATERIALS=0
[[ "${1:-}" == "--skip-materials" ]] && SKIP_MATERIALS=1
mkdir -p "$OUT"
cd "$REPO" || exit 1
export CERBERUS_ON_POD=1 CERBERUS_SKIP_MDL_PATH=1

step() { echo "[prep $(date -u +%H:%M:%S)] $*"; }

if [[ $SKIP_MATERIALS -eq 0 ]]; then
    step "materials preview (light scale 0.36)"
    $P scripts/scene_materials_to_preview.py --usd "$S/start_result_interaction.usd" \
        --light-scale 0.36 --json "$OUT/materials.json" || exit 1
fi

step "doors open"
$P scripts/host/open_doors.py --usd "$S/scene_preview_metric.usd" --apply || exit 1
export CERBERUS_SCENE_USD_OVERRIDE="$S/scene_doors_open.usd"

step "occupancy grid (planning radius 0.25 m, the largest that keeps every doorway)"
$P scripts/build_occupancy.py --scene "$SCENE" --robot-radius 0.25 --floor-z 0.0 \
    --out-dir "$OUT/occupancy" || exit 1

step "wall cuboids (static boxes, no rigid body, 0.10 m minimum thickness)"
$P scripts/host/build_wall_cuboids.py --grid "$S/occupancy.npz" --out-dir "$S" \
    --json "$OUT/wall_cuboids.json" || exit 1
$P scripts/host/build_wall_cuboids.py --check "$S/wall_cuboids.usd" || exit 1

step "scan proxy and floor-only proxy"
$P scripts/build_scan_proxy.py --scene "$SCENE" --floor-z 0.0 --force || exit 1
$P scripts/build_floor_proxy.py --scene "$SCENE" --floor-z 0.0 --force || exit 1

step "footprint (oriented body + stowed arm)"
$P scripts/host/footprint_from_usd.py --usd data/assets/go2_arx5/go2_arx5.usd --out "$OUT/footprint.json" || exit 1

step "done: materials, doors, occupancy, cuboids, proxies, footprint in $OUT"
step "tour override: CERBERUS_SCENE_USD_OVERRIDE=$S/scene_cuboids.usd"
