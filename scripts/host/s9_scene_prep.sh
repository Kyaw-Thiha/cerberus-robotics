#!/usr/bin/env bash
# Session 9 scene prep, in the order the pipeline needs (all inside the Isaac container).
# S = the scene folder; every derived asset is rebuilt because the collider layer and the footprint radius change
# what the planner, the sensors and PhysX see.
set -uo pipefail
S=${S:-/workspace/cerberus-data/scenes/grscenes/home/scenes/MV7J6NIKTKJZ2AABAAAAADQ8_usd}
SCENE=${SCENE:-grscenes:MV7J6NIKTKJZ2AABAAAAADQ8_usd}
OUT=${OUT:-/workspace/cerberus-data/s9}
mkdir -p "$OUT"
cd /workspace/cerberus
export CERBERUS_ON_POD=1

run() { echo "[prep] $*"; "$@"; }

# 1. materials preview (light scale 0.36: the measured exposure calibration from session 8)
run /workspace/isaaclab/isaaclab.sh -p scripts/scene_materials_to_preview.py \
    --usd "$S/start_result_interaction.usd" --light-scale 0.36 --json "$OUT/materials.json"

# 2. doors open (deactivates the door leaves in a stronger layer)
run /workspace/isaaclab/isaaclab.sh -p scripts/host/open_doors.py --usd "$S/scene_preview_metric.usd" --apply

# 3. triangle-mesh colliders on every wall visual mesh
run /workspace/isaaclab/isaaclab.sh -p scripts/host/author_wall_colliders.py \
    --usd "$S/scene_doors_open.usd" --apply --json "$OUT/wall_colliders.json"

export CERBERUS_SCENE_USD_OVERRIDE="$S/scene_walls_colliders.usd"

# 4. proxies (geometry only; independent of the footprint radius)
run /workspace/isaaclab/isaaclab.sh -p scripts/build_scan_proxy.py --scene "$SCENE" --force
run /workspace/isaaclab/isaaclab.sh -p scripts/build_floor_proxy.py --scene "$SCENE" --force

echo "[prep] done: materials, doors, wall colliders, scan proxy, floor proxy"
