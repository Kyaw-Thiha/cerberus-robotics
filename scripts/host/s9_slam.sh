#!/usr/bin/env bash
# SLAM pass: record the tour streams (no video), then run KISS-ICP (LiDAR only) and score it against ground truth.
set -uo pipefail
S=/workspace/cerberus-data/scenes/grscenes/home/scenes/MV7J6NIKTKJZ2AABAAAAADQ8_usd
OUT=/workspace/cerberus-data/s9
ID=grscenes:MV7J6NIKTKJZ2AABAAAAADQ8_usd
P="/workspace/isaaclab/isaaclab.sh -p"
export CERBERUS_ON_POD=1 CERBERUS_SKIP_MDL_PATH=1
export CERBERUS_SCENE_USD_OVERRIDE=$S/scene_fence.usd
cd /workspace/cerberus
$P scripts/house_tour.py --scene "$ID" --start=-3.75,0.73 \
    --route /workspace/cerberus-data/s9/route_s9.json --embodiment go2_arx5 --policy jeplo \
    --models third_party/jeplo/training/logs/rsl_rl/go2_loco/pretrained/exported \
    --max-total-time 140 --min-net 6 --stop-s 1.0 --no-live-video \
    --footprint "$OUT/footprint.json" --planning-radius 0.25 --cost-weight 2.0 --safety-limiter \
    --out "$OUT/tour_streams_s9"
echo "[slam] streams recorded"
