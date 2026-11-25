#!/usr/bin/env bash
# Footprint from the USD asset (no Kit), then grid at that radius, proxies and the route clearance check.
set -uo pipefail
S=/workspace/cerberus-data/scenes/grscenes/home/scenes/MV7J6NIKTKJZ2AABAAAAADQ8_usd
OUT=/workspace/cerberus-data/s9
ID=grscenes:MV7J6NIKTKJZ2AABAAAAADQ8_usd
P="/workspace/isaaclab/isaaclab.sh -p"
export CERBERUS_ON_POD=1 CERBERUS_SCENE_USD_OVERRIDE=$S/scene_walls_colliders.usd CERBERUS_SKIP_MDL_PATH=1
cd /workspace/cerberus
$P scripts/host/footprint_from_usd.py --usd data/assets/go2_arx5/go2_arx5.usd --out $OUT/footprint.json || exit 1
R=$($P scripts/host/footprint_radius.py $OUT/footprint.json | grep -E "^[0-9.]+$" | tail -1); echo "[s9] radius $R"
$P scripts/build_occupancy.py --scene $ID --robot-radius $R --out-dir $OUT/occupancy
$P scripts/build_scan_proxy.py --scene $ID --floor-z 0.0 --force
$P scripts/build_floor_proxy.py --scene $ID --floor-z 0.0 --force
$P scripts/host/plan_clearance_check.py --grid $S/occupancy.npz --footprint $OUT/footprint.json \
    --route /workspace/cerberus-data/s9/route_s9.json --out $OUT/plan_check.json || true
echo "[s9] step2 done"
