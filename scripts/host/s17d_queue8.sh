#!/usr/bin/env bash
# The one remaining item, as one command: ten pick-and-place attempts with the HUD and one clip.
#
# It exists because the previous runs spent their whole budget on the build: the Warp CUDA kernel compile
# (build_cuda inside set_masses_indexed during load_managers) is minutes long on a cold cache, and every 300-2100 s
# timeout was consumed by it. The container now persists that cache ($DATA/cache/warp), so a box that keeps
# ~/cerberus-data pays it once; this script deliberately does the build ONCE and then runs the attempts.
#
# Budget to plan with: bring-up 14 min, first-build compile 3-8 min, ten attempts 10-12 min -> ~30 min of GPU.
# Usage (on the VM, with ~/cerberus-data already provisioned): systemd-run --user --unit s17d-q8 bash ~/s17d_queue8.sh
set -uo pipefail
cd "$HOME/cerberus-robotics" || exit 2
Q=$HOME/cerberus-data/s17/q; CD=/workspace/cerberus-data; mkdir -p "$Q"
SCENE=grscenes:MV7J6NIKTKJZ2AABAAAAADQ8_usd
set -a; . ./.env >/dev/null 2>&1; set +a
export RCLONE_CONFIG_R2_TYPE=s3 RCLONE_CONFIG_R2_PROVIDER=Cloudflare
export RCLONE_CONFIG_R2_ACCESS_KEY_ID="$R2_ACCESS_KEY_ID" RCLONE_CONFIG_R2_SECRET_ACCESS_KEY="$R2_SECRET_ACCESS_KEY"
export RCLONE_CONFIG_R2_ENDPOINT="https://${R2_ACCOUNT_ID}.r2.cloudflarestorage.com" RCLONE_CONFIG_R2_NO_CHECK_BUCKET=true
say(){ echo "[q8 $(date -u +%H:%M:%S)] $*"; }

# both proxies exist before the build, so a missing-file guard cannot be mistaken for a hang
docker kill $(docker ps -q) >/dev/null 2>&1; sleep 3
timeout --signal=KILL 600 scripts/host/vm_container.sh \
  "CERBERUS_ON_POD=1 /workspace/isaaclab/isaaclab.sh -p scripts/build_floor_proxy.py --scene $SCENE --floor-z 0.0 --plane --force" \
  > "$Q/q8_floor.log" 2>&1
say "floor rc=$? $(grep -ao 'triangles_out\": [0-9]*' "$Q/q8_floor.log" | tail -1)"
[ -s "$HOME/cerberus-data/scenes/grscenes/home/scenes/MV7J6NIKTKJZ2AABAAAAADQ8_usd/scan_proxy.usd" ] || {
  timeout --signal=KILL 900 scripts/host/vm_container.sh \
    "CERBERUS_ON_POD=1 /workspace/isaaclab/isaaclab.sh -p scripts/build_scan_proxy.py --scene $SCENE --floor-z 0.0" \
    > "$Q/q8_scan.log" 2>&1
  say "scan rc=$?"
}

# ONE build, then the attempts. --surface-xy skips the pxr scan; --hud gives the HUD and the clip.
docker kill $(docker ps -q) >/dev/null 2>&1; sleep 3
say "start pickplace 10 attempts + clip"
timeout --signal=KILL 2400 scripts/host/vm_container.sh \
  "OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /workspace/isaaclab/isaaclab.sh -p scripts/scene_pick_place.py \
     --scene $SCENE --surface-xy 1.00708,-2.46848,0.711 --attempts 10 --object box --hud --clip-attempt 1 \
     --out-dir $CD/s17/q/pickplace_final" > "$Q/pickplace_final.log" 2>&1
say "pickplace rc=$?"

rclone copy "$Q/pickplace_final" "R2:${R2_BUCKET}/s17/d/results/pickplace_final" >/dev/null 2>&1
rclone copyto "$Q/pickplace_final.log" "R2:${R2_BUCKET}/s17/d/logs/q8/pickplace_final.log" >/dev/null 2>&1
python3 scripts/summarize_pickplace.py --summary "$Q/pickplace_final/summary.json" 2>/dev/null \
  | tee "$Q/pickplace_final_table.txt"
rclone copyto "$Q/pickplace_final_table.txt" "R2:${R2_BUCKET}/s17/d/results/pickplace_final/table.txt" >/dev/null 2>&1
say Q8_DONE
