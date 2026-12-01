#!/usr/bin/env bash
# Session 17 D, run 4: the two items still open, in one window.
#   0 rebuild the height-floor proxy with --plane: 2 triangles instead of 2.95M, so PhysX has nothing to cook
#     (the >7 min stall that kept pick-and-place from reaching attempt 1), then
#   1 ten pick-and-place attempts with the HUD and one clip,
#   2 the JEPLO-slow sweep cells (0.5/0.6/0.8 straight, 0.6 with 0.6 rad/s yaw).
# Container paths only (a host path inside `docker run` was one of this run's silent failures).
# Uploads every result to R2 as it finishes, so a blind VM is not a lost run.
set -uo pipefail
cd "$HOME/cerberus-robotics" || exit 2
set -a; . ./.env >/dev/null 2>&1; set +a
export RCLONE_CONFIG_R2_TYPE=s3 RCLONE_CONFIG_R2_PROVIDER=Cloudflare
export RCLONE_CONFIG_R2_ACCESS_KEY_ID="$R2_ACCESS_KEY_ID" RCLONE_CONFIG_R2_SECRET_ACCESS_KEY="$R2_SECRET_ACCESS_KEY"
export RCLONE_CONFIG_R2_ENDPOINT="https://${R2_ACCOUNT_ID}.r2.cloudflarestorage.com" RCLONE_CONFIG_R2_NO_CHECK_BUCKET=true
Q=$HOME/cerberus-data/s17/q; CD=/workspace/cerberus-data; mkdir -p "$Q"
SCENE=grscenes:MV7J6NIKTKJZ2AABAAAAADQ8_usd
say(){ echo "[q5 $(date -u +%H:%M:%S)] $*"; }
up(){ rclone copy "$1" "R2:${R2_BUCKET}/s17/d/$2" >/dev/null 2>&1 && say "up $2" || say "UP FAIL $2"; }
run(){ n=$1; t=$2; shift 2; docker kill $(docker ps -q) >/dev/null 2>&1; sleep 4; say "start $n"; timeout --signal=KILL "$t" scripts/host/vm_container.sh "OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 $*" > "$Q/$n.log" 2>&1; say "$n rc=$?"; }

say "0 rebuild the floor proxy as a plane"
docker kill $(docker ps -q) >/dev/null 2>&1
timeout --signal=KILL 1200 scripts/host/vm_container.sh "CERBERUS_ON_POD=1 /workspace/isaaclab/isaaclab.sh -p scripts/build_floor_proxy.py --scene $SCENE --floor-z 0.0 --plane --force" > "$Q/proxy_plane.log" 2>&1
say "proxy rc=$?"
grep -a "triangles_out" "$Q/proxy_plane.log" | tail -1 || true
up "$Q/proxy_plane.log" logs/q5

run pickplace 2400 "/workspace/isaaclab/isaaclab.sh -p scripts/scene_pick_place.py --scene $SCENE --attempts 10 --object box --hud --clip-attempt 1 --out-dir $CD/s17/q/pickplace"
up "$Q/pickplace" results/pickplace5; up "$Q/pickplace.log" logs/q5

run sweep_slow 2400 "/workspace/isaaclab/isaaclab.sh -p scripts/s14_speed_sweep.py --scene $SCENE --start=-3.75,0.73,0 --policy slow --models $CD/s14b/jeplo_slow --speeds 0.5,0.6,0.8 --yaw-rates 0,0.6 --seeds 0 --seconds 12 --out-dir $CD/s17/q/sweep_slow5"
up "$Q/sweep_slow5" results/sweep_slow5; up "$Q/sweep_slow5.log" logs/q5
say QUEUE5_DONE
