#!/usr/bin/env bash
# Session 17 D queue: value order, one detached script, each result uploaded to R2 as it finishes.
set -uo pipefail
cd "$HOME/cerberus-robotics" || exit 2
set -a; . ./.env >/dev/null 2>&1; set +a
export RCLONE_CONFIG_R2_TYPE=s3 RCLONE_CONFIG_R2_PROVIDER=Cloudflare
export RCLONE_CONFIG_R2_ACCESS_KEY_ID="$R2_ACCESS_KEY_ID" RCLONE_CONFIG_R2_SECRET_ACCESS_KEY="$R2_SECRET_ACCESS_KEY"
export RCLONE_CONFIG_R2_ENDPOINT="https://${R2_ACCOUNT_ID}.r2.cloudflarestorage.com" RCLONE_CONFIG_R2_NO_CHECK_BUCKET=true
D=$HOME/cerberus-data; OUT=$D/s17/q; CD=/workspace/cerberus-data; mkdir -p "$OUT"
SCENE=grscenes:MV7J6NIKTKJZ2AABAAAAADQ8_usd
ONNX=$(ls "$D"/s12b/ppo/go2_ppo_payload_v1_candidate.onnx 2>/dev/null | head -1)
ADAPTED=$(ls -d "$D"/s12b/jeplo/adapted_onnx 2>/dev/null | head -1)
SLOW=$(ls -d "$D"/s14b/jeplo_slow 2>/dev/null | head -1)
if [ -z "$SLOW" ]; then  # the bring-up fetches adapted + PPO only; JEPLO-slow comes from s14/b
  mkdir -p "$D/s14b/jeplo_slow"
  rclone copy "R2:${R2_BUCKET}/s14/b/jeplo_slow" "$D/s14b/jeplo_slow" >/dev/null 2>&1 && SLOW="$D/s14b/jeplo_slow"
  say "slow fetch -> $SLOW"
fi
SPEC=$(ls "$D"/s12b/ppo/obs_spec.json 2>/dev/null | head -1)
[ -n "$SPEC" ] || SPEC=$(ls "$D"/s12b/ppo/*.json 2>/dev/null | head -1)
say(){ echo "[q $(date -u +%H:%M:%S)] $*"; }
up(){ rclone copy "$1" "R2:${R2_BUCKET}/s17/d/$2" >/dev/null 2>&1 && say "uploaded $2" || say "UPLOAD FAILED $2"; }
run(){  # run <name> <timeout_s> <cmd...>
  local name=$1 t=$2; shift 2
  docker kill $(docker ps -q) >/dev/null 2>&1 || true; sleep 5
  say "start $name"
  timeout --signal=KILL "$t" scripts/host/vm_container.sh "OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONFAULTHANDLER=1 $*" > "$OUT/$name.log" 2>&1
  say "$name rc=$? ($(grep -ac . "$OUT/$name.log") lines)"
}
say "onnx=$ONNX adapted=$ADAPTED slow=$SLOW"

# 1 item 1 gate: smoke on the adapted policy
run smoke 900 "/workspace/isaaclab/isaaclab.sh -p scripts/smoke_policy_path.py --scene $SCENE --start=-3.75,0.73,0 --policy adapted --models $CD/s12b/jeplo/adapted_onnx --episode-seconds 4 --out-dir $CD/s17/q/smoke"
up "$OUT/smoke" smoke2; up "$OUT/smoke.log" logs

# 2 item 1 acceptance: the dump through the new flatten
if [ -n "$ONNX" ]; then
  run ppo_dump 1800 "/workspace/isaaclab/isaaclab.sh -p scripts/s14_ppo_diag.py --scene $SCENE --start=-3.75,0.73,0 --onnx $CD/s12b/ppo/go2_ppo_payload_v1_candidate.onnx --mode dump --steps 200 --out-dir $CD/s17/q/ppo_diag --spec $CD/s12b/ppo/obs_spec.json"
  up "$OUT/ppo_diag" ppo; up "$OUT/ppo_dump.log" logs
fi

# 3 item 3b: ten pick-and-place attempts with the HUD and a clip
run pickplace 2400 "/workspace/isaaclab/isaaclab.sh -p scripts/scene_pick_place.py --scene $SCENE --attempts 10 --object box --hud --clip-attempt 1 --out-dir $CD/s17/q/pickplace"
up "$OUT/pickplace" pickplace; up "$OUT/pickplace.log" logs

# 4 item 5: adapted sweep cells (straight + yaw)
run sweep_adapted 2400 "/workspace/isaaclab/isaaclab.sh -p scripts/s14_speed_sweep.py --scene $SCENE --start=-3.75,0.73,0 --policy adapted --models $CD/s12b/jeplo/adapted_onnx --speeds 0.5,0.6,0.8,1.0 --yaw-rates 0,0.6 --seeds 0 --seconds 12 --out-dir $CD/s17/q/sweep_adapted"
up "$OUT/sweep_adapted" sweep; up "$OUT/sweep_adapted.log" logs

# 5 item 5: JEPLO-slow on the same house route and the same sweep cell
if [ -n "$SLOW" ]; then
  run sweep_slow 2400 "/workspace/isaaclab/isaaclab.sh -p scripts/s14_speed_sweep.py --scene $SCENE --start=-3.75,0.73,0 --policy slow --models $CD/s14b/jeplo_slow --speeds 0.5,0.6,0.8 --yaw-rates 0,0.6 --seeds 0 --seconds 12 --out-dir $CD/s17/q/sweep_slow"
  up "$OUT/sweep_slow" sweep; up "$OUT/sweep_slow.log" logs
fi

# 6 item 5: ten-rev rotation drift, adapted
run drift 1800 "/workspace/isaaclab/isaaclab.sh -p scripts/s16_rotation_drift.py --scene $SCENE --start=-3.75,0.73,0 --policy adapted --models $CD/s12b/jeplo/adapted_onnx --rates 0.5,1.0 --revs 10 --out-dir $CD/s17/q/drift"
up "$OUT/drift" data; up "$OUT/drift.log" logs

# 7 item 4: PPO in the deployment path and on flat, same command
if [ -n "$ONNX" ]; then
  run ppo_house 900 "/workspace/isaaclab/isaaclab.sh -p scripts/smoke_policy_path.py --scene $SCENE --start=-3.75,0.73,0 --policy ppo --policy-onnx $CD/s12b/ppo/go2_ppo_payload_v1_candidate.onnx --episode-seconds 20 --vx 0.6 --record $CD/s17/q/ppo_house.npz --out-dir $CD/s17/q/ppo_house"
  up "$OUT/ppo_house" ppo26; up "$OUT/ppo_house.npz" data
  run ppo_flat 900 "/workspace/isaaclab/isaaclab.sh -p scripts/smoke_policy_path.py --scene flat --start=0,0,0 --env flat --policy ppo --policy-onnx $CD/s12b/ppo/go2_ppo_payload_v1_candidate.onnx --episode-seconds 20 --vx 0.6 --record $CD/s17/q/ppo_flat.npz --out-dir $CD/s17/q/ppo_flat"
  up "$OUT/ppo_flat" ppo26; up "$OUT/ppo_flat.npz" data
fi
say "QUEUE DONE"
