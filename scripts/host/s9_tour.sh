#!/usr/bin/env bash
# Session 9 tours: preview (physics only, audited) then the full live-rendered JEPLO tour.
# Usage: s9_tour.sh preview|full
set -uo pipefail
S=/workspace/cerberus-data/scenes/grscenes/home/scenes/MV7J6NIKTKJZ2AABAAAAADQ8_usd
OUT=/workspace/cerberus-data/s9
ID=grscenes:MV7J6NIKTKJZ2AABAAAAADQ8_usd
P="/workspace/isaaclab/isaaclab.sh -p"
export CERBERUS_ON_POD=1 CERBERUS_ALLOW_BAD_DRIVER_RENDER=1 CERBERUS_SKIP_MDL_PATH=1
if [ -f "$S/scene_fence.usd" ]; then export CERBERUS_SCENE_USD_OVERRIDE="$S/scene_fence.usd"; else export CERBERUS_SCENE_USD_OVERRIDE="$S/scene_doors_open.usd"; fi
cd /workspace/cerberus
MODE=${1:-preview}
JEPLO=third_party/jeplo/training/logs/rsl_rl/go2_loco/pretrained/exported

if [ "$MODE" = short_nofence ]; then
  export CERBERUS_SCENE_USD_OVERRIDE="$S/scene_doors_open.usd"
  $P scripts/house_tour.py --scene "$ID" --start=-7.6,1.4 \
      --route /workspace/cerberus-data/s9/route_s9_short.json --embodiment go2_arx5 --policy jeplo \
      --models "$JEPLO" --max-total-time 90 --min-net 6 --stop-s 1.2 --max-vx 0.3 --no-streams \
      --footprint "$OUT/footprint.json" --planning-radius 0.25 --cost-weight 2.0 --safety-limiter \
      --video "$OUT/02_house_tour_jeplo.mp4" --video-fps 15 --video-resolution 960x1080 \
      --out "$OUT/tour_nofence_s9"
  exit 0
fi

if [ "$MODE" = short ]; then
  # short eastbound tour (West -> Living -> Kitchen, net 6.3 m): the 7-stop route falls at ~15 m even at 0.3 m/s
  $P scripts/house_tour.py --scene "$ID" --start=-7.6,1.4 \
      --route /workspace/cerberus-data/s9/route_s9_short.json --embodiment go2_arx5 --policy jeplo \
      --models "$JEPLO" --max-total-time 70 --min-net 6 --stop-s 1.2 --max-vx 0.35 --no-streams \
      --footprint "$OUT/footprint.json" --planning-radius 0.25 --cost-weight 2.0 --safety-limiter \
      --video "$OUT/02_house_tour_jeplo.mp4" --video-fps 15 --video-resolution 960x1080 \
      --out "$OUT/tour_short_s9"
  $P scripts/host/penetration_audit.py --tour "$OUT/tour_short_s9/tour.npz" \
      --footprint "$OUT/footprint.json" --out "$OUT/tour_short_s9/penetration_audit.json"
  $P scripts/host/arm_stowed_check.py --tour "$OUT/tour_short_s9/tour.npz" --out "$OUT/tour_short_s9/arm.json"
  $P scripts/host/thrash_analysis.py --tour "$OUT/tour_short_s9/tour.npz" \
      --audit "$OUT/tour_short_s9/penetration_audit.json" --out "$OUT/tour_short_s9/thrash.json"
  exit 0
fi

if [ "$MODE" = streams ]; then
  # same route/seed, physics only: the SLAM pass (200 Hz IMU callback, dense LiDAR, GT pose)
  $P scripts/house_tour.py --scene "$ID" --start=-3.75,0.73 \
      --route /workspace/cerberus-data/s9/route_s9.json --embodiment go2_arx5 --policy jeplo \
      --models "$JEPLO" --max-total-time 120 --min-net 6 --stop-s 1.8 \
      --footprint "$OUT/footprint.json" --planning-radius 0.25 --cost-weight 2.0 \
      --out "$OUT/tour_streams_s9"
  exit 0
fi

if [ "$MODE" = preview ]; then
  $P scripts/house_tour.py --scene "$ID" --start=-3.75,0.73 \
      --route /workspace/cerberus-data/s9/route_s9.json --embodiment go2_arx5 --policy jeplo \
      --models "$JEPLO" --max-total-time 40 --min-net 3 --stop-s 0.3 --no-streams \
      --footprint "$OUT/footprint.json" --planning-radius 0.25 --cost-weight 2.0 --out "$OUT/prev_jeplo"
  $P scripts/host/penetration_audit.py --tour "$OUT/prev_jeplo/tour.npz" \
      --footprint "$OUT/footprint.json" --out "$OUT/prev_jeplo/penetration_audit.json"
  $P scripts/host/arm_stowed_check.py --tour "$OUT/prev_jeplo/tour.npz" --out "$OUT/prev_jeplo/arm.json"
  exit 0
fi

$P scripts/house_tour.py --scene "$ID" --start=-3.75,0.73 \
    --route /workspace/cerberus-data/s9/route_s9.json --embodiment go2_arx5 --policy jeplo \
    --models "$JEPLO" --max-total-time 170 --min-net 6 --stop-s 1.6 --max-vx 0.45 --no-streams \
    --footprint "$OUT/footprint.json" --planning-radius 0.25 --cost-weight 2.0 --safety-limiter \
    --video "$OUT/02_house_tour_jeplo.mp4" --video-fps 15 --video-resolution 960x1080 \
    --out "$OUT/tour_jeplo_s9"
$P scripts/host/penetration_audit.py --tour "$OUT/tour_jeplo_s9/tour.npz" \
    --footprint "$OUT/footprint.json" --out "$OUT/tour_jeplo_s9/penetration_audit.json"
$P scripts/host/arm_stowed_check.py --tour "$OUT/tour_jeplo_s9/tour.npz" --out "$OUT/tour_jeplo_s9/arm.json"
$P scripts/host/thrash_analysis.py --tour "$OUT/tour_jeplo_s9/tour.npz" \
    --audit "$OUT/tour_jeplo_s9/penetration_audit.json" --out "$OUT/tour_jeplo_s9/thrash.json"
