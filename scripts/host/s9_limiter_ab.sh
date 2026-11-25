#!/usr/bin/env bash
# Item 1d A/B: the corner-heavy route, N seeds, with and without the LiDAR/grid safety limiter.
# Each run is a physics-only tour (no video) that writes tour.npz + tour.json; the audit and the thrash analysis
# run afterwards, offline. Usage: s9_limiter_ab.sh <N> <out dir>
set -uo pipefail
N=${1:-10}
OUT=${2:-/workspace/cerberus-data/s9/ab}
S=${S:?set S to the scene folder}
ID=${ID:-grscenes:MV7J6NIKTKJZ2AABAAAAADQ8_usd}
ROUTE=${ROUTE:-/workspace/cerberus-data/s9/route_corners_s9.json}
FP=${FP:-/workspace/cerberus-data/s9/footprint.json}
cd /workspace/cerberus
mkdir -p "$OUT"
for mode in off on; do
  extra=""
  [ "$mode" = on ] && extra="--safety-limiter"
  for seed in $(seq 0 $((N - 1))); do
    run="$OUT/${mode}_seed${seed}"
    [ -f "$run/tour.npz" ] && { echo "[ab] skip $run"; continue; }
    echo "[ab] $mode seed $seed"
    /workspace/isaaclab/isaaclab.sh -p scripts/house_tour.py --scene "$ID" \
      --start=-3.75,0.73 --route "$ROUTE" --embodiment go2_arx5 --policy jeplo \
      --models third_party/jeplo/training/logs/rsl_rl/go2_loco/pretrained/exported \
      --max-total-time 120 --min-net 6 --stop-s 0.3 --no-streams --no-live-video \
      --footprint "$FP" --cost-weight 2.0 $extra --seed "$seed" --out "$run" \
      > "$OUT/${mode}_seed${seed}.log" 2>&1
    echo "[ab] $mode seed $seed rc=$?"
  done
done
echo "[ab] done -> $OUT"
