#!/usr/bin/env bash
# One-shot provisioning for a fresh session-9 VM (inside the container): scene prep, grid, fence, proxies, footprint.
set -uo pipefail
S=/workspace/cerberus-data/scenes/grscenes/home/scenes/MV7J6NIKTKJZ2AABAAAAADQ8_usd
OUT=/workspace/cerberus-data/s9
ID=grscenes:MV7J6NIKTKJZ2AABAAAAADQ8_usd
P="/workspace/isaaclab/isaaclab.sh -p"
export CERBERUS_ON_POD=1 CERBERUS_SKIP_MDL_PATH=1
mkdir -p "$OUT"; cd /workspace/cerberus
$P scripts/scene_materials_to_preview.py --usd "$S/start_result_interaction.usd" --light-scale 0.36 --json "$OUT/materials.json"
$P scripts/host/open_doors.py --usd "$S/scene_preview_metric.usd" --apply
export CERBERUS_SCENE_USD_OVERRIDE="$S/scene_doors_open.usd"
$P scripts/build_occupancy.py --scene "$ID" --robot-radius 0.25 --floor-z 0.0 --out-dir "$OUT/occupancy"
$P scripts/host/build_wall_fence.py --grid "$S/occupancy.npz" --out-dir "$S" --height 1.2
export CERBERUS_SCENE_USD_OVERRIDE="$S/scene_fence.usd"
$P scripts/build_scan_proxy.py --scene "$ID" --floor-z 0.0 --force
$P scripts/build_floor_proxy.py --scene "$ID" --floor-z 0.0 --force
$P scripts/host/footprint_from_usd.py --usd data/assets/go2_arx5/go2_arx5.usd --out "$OUT/footprint.json"
echo "[provision] done"
