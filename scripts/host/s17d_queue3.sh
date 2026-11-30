#!/usr/bin/env bash
# Session 17 D, the run that items 3b and 5 still need: ten pick-and-place attempts with the HUD and a clip, then
# JEPLO-slow on the same house route as the adapted tour. Paths are CONTAINER paths (/workspace/cerberus-data): passing
# the host path was one of the four silent failures of this session. Uploads each result to R2 as it finishes.
set -uo pipefail
cd "$HOME/cerberus-robotics" || exit 2
set -a; . ./.env >/dev/null 2>&1; set +a
export RCLONE_CONFIG_R2_TYPE=s3 RCLONE_CONFIG_R2_PROVIDER=Cloudflare
export RCLONE_CONFIG_R2_ACCESS_KEY_ID="$R2_ACCESS_KEY_ID" RCLONE_CONFIG_R2_SECRET_ACCESS_KEY="$R2_SECRET_ACCESS_KEY"
export RCLONE_CONFIG_R2_ENDPOINT="https://${R2_ACCOUNT_ID}.r2.cloudflarestorage.com" RCLONE_CONFIG_R2_NO_CHECK_BUCKET=true
Q=$HOME/cerberus-data/s17/q; CD=/workspace/cerberus-data; mkdir -p "$Q"
SCENE=grscenes:MV7J6NIKTKJZ2AABAAAAADQ8_usd
say(){ echo "[q3 $(date -u +%H:%M:%S)] $*"; }
up(){ rclone copy "$1" "R2:${R2_BUCKET}/s17/d/$2" >/dev/null 2>&1 && say "up $2" || say "UP FAIL $2"; }
run(){ n=$1; t=$2; shift 2; docker kill $(docker ps -q) >/dev/null 2>&1; sleep 5; say "start $n"; timeout --signal=KILL "$t" scripts/host/vm_container.sh "OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 $*" > "$Q/$n.log" 2>&1; say "$n rc=$?"; }
run pickplace 2400 "/workspace/isaaclab/isaaclab.sh -p scripts/scene_pick_place.py --scene $SCENE --attempts 10 --object box --hud --clip-attempt 1 --out-dir $CD/s17/q/pickplace"
up "$Q/pickplace" results/pickplace; up "$Q/pickplace.log" logs/q
mkdir -p $HOME/cerberus-data/s17/q/slowtour; run slowtour 1500 "/workspace/isaaclab/isaaclab.sh -p scripts/house_tour.py --scene $SCENE --start=-3.75,0.73,0 --policy jeplo --models $CD/s14b/jeplo_slow --capabilities jeplo_slow --embodiment go2 --out $CD/s17/q/slowtour/tour.json"
up "$Q/slowtour" results/slowtour; up "$Q/slowtour.log" logs/q
say QUEUE3_DONE
