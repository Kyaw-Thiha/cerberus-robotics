#!/usr/bin/env bash
# Session 17 D, the finishing run: everything left, in value order, on a 45-50 minute window.
#   1 pick-and-place METRIC path first (no --hud): the rig is optional now, so this must reach attempt 1
#   2 the same ten attempts WITH --hud for the clip, only after 1 proves the scene + policy run
#   3 drift cell C (flat control) with the LiDAR retargeted at the generated terrain
#   4 drift cell D re-run at 10 revs on the plane-floor scene (the D=0.0734 sample was on the mesh floor)
# Container paths only; each result uploaded as it finishes; the queue log tail goes to R2 after every job.
set -uo pipefail
cd "$HOME/cerberus-robotics" || exit 2
set -a; . ./.env >/dev/null 2>&1; set +a
export RCLONE_CONFIG_R2_TYPE=s3 RCLONE_CONFIG_R2_PROVIDER=Cloudflare
export RCLONE_CONFIG_R2_ACCESS_KEY_ID="$R2_ACCESS_KEY_ID" RCLONE_CONFIG_R2_SECRET_ACCESS_KEY="$R2_SECRET_ACCESS_KEY"
export RCLONE_CONFIG_R2_ENDPOINT="https://${R2_ACCOUNT_ID}.r2.cloudflarestorage.com" RCLONE_CONFIG_R2_NO_CHECK_BUCKET=true
Q=$HOME/cerberus-data/s17/q; CD=/workspace/cerberus-data; mkdir -p "$Q"
SCENE=grscenes:MV7J6NIKTKJZ2AABAAAAADQ8_usd
say(){ echo "[q7 $(date -u +%H:%M:%S)] $*"; }
up(){ rclone copyto "$Q/$1.log" "R2:${R2_BUCKET}/s17/d/logs/q7/$1.log" >/dev/null 2>&1; [ -d "$Q/$1" ] && rclone copy "$Q/$1" "R2:${R2_BUCKET}/s17/d/results/$1" >/dev/null 2>&1; say "up $1"; }
run(){ n=$1; t=$2; shift 2; docker kill $(docker ps -q) >/dev/null 2>&1; sleep 4; say "start $n"; timeout --signal=KILL "$t" scripts/host/vm_container.sh "OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 $*" > "$Q/$n.log" 2>&1; say "$n rc=$?"; up "$n"; }

# the floor proxy as a plane (2 triangles, no cook); the scan proxy is already the height-scanner's ray target
run proxy 600 "CERBERUS_ON_POD=1 /workspace/isaaclab/isaaclab.sh -p scripts/build_floor_proxy.py --scene $SCENE --floor-z 0.0 --plane --force"

run pickplace_nohud 2100 "/workspace/isaaclab/isaaclab.sh -p scripts/scene_pick_place.py --scene $SCENE --attempts 10 --object box --no-hud --out-dir $CD/s17/q/pickplace_nohud"
run pickplace_clip 2100 "/workspace/isaaclab/isaaclab.sh -p scripts/scene_pick_place.py --scene $SCENE --attempts 10 --object box --hud --clip-attempt 1 --out-dir $CD/s17/q/pickplace_clip"

run drift_flat 1200 "/workspace/isaaclab/isaaclab.sh -p scripts/s16_rotation_drift.py --scene $SCENE --env flat --start=0,0,0 --policy adapted --models $CD/s12b/jeplo/adapted_onnx --rates 1.0 --revs 10 --settle-steps 60 --seed 0 --out-dir $CD/s17/q/drift_flat"
run drift_house_plane 1200 "/workspace/isaaclab/isaaclab.sh -p scripts/s16_rotation_drift.py --scene $SCENE --start=-3.75,0.73,0 --policy adapted --models $CD/s12b/jeplo/adapted_onnx --rates 1.0 --revs 10 --settle-steps 60 --seed 0 --out-dir $CD/s17/q/drift_house_plane"
say QUEUE7_DONE
