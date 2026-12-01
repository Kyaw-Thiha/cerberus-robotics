#!/usr/bin/env bash
# One GPU session, one job: build the same pick-and-place environment twice — minimal scene, then the house — with a
# faulthandler dump every 120 s, a hard 300 s kill per build, and both logs uploaded to R2 whatever happens.
set -uo pipefail
cd "$HOME/cerberus-robotics" || exit 2
Q=$HOME/cerberus-data/s17/q; mkdir -p "$Q"
SCENE=grscenes:MV7J6NIKTKJZ2AABAAAAADQ8_usd
set -a; . ./.env >/dev/null 2>&1; set +a
export RCLONE_CONFIG_R2_TYPE=s3 RCLONE_CONFIG_R2_PROVIDER=Cloudflare RCLONE_CONFIG_R2_ACCESS_KEY_ID="$R2_ACCESS_KEY_ID" RCLONE_CONFIG_R2_SECRET_ACCESS_KEY="$R2_SECRET_ACCESS_KEY" RCLONE_CONFIG_R2_ENDPOINT="https://${R2_ACCOUNT_ID}.r2.cloudflarestorage.com" RCLONE_CONFIG_R2_NO_CHECK_BUCKET=true
say(){ echo "[hunt $(date -u +%H:%M:%S)] $*"; }
up(){ rclone copyto "$Q/$1.log" "R2:${R2_BUCKET}/s17/d/logs/hunt/$1.log" >/dev/null 2>&1 && say "up $1"; }

# py-spy gives an outside view of the same process; it is optional and must never block the run
docker kill $(docker ps -q) >/dev/null 2>&1; sleep 3
timeout 120 scripts/host/vm_container.sh "pip install --quiet py-spy >/dev/null 2>&1; command -v py-spy && py-spy --version" > "$Q/pyspy.log" 2>&1
say "py-spy: $(tail -1 "$Q/pyspy.log" 2>/dev/null | cut -c1-60)"

for mode in minimal house; do
  docker kill $(docker ps -q) >/dev/null 2>&1; sleep 4
  say "start $mode"
  timeout --signal=KILL 300 scripts/host/vm_container.sh \
    "OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /workspace/isaaclab/isaaclab.sh -p scripts/host/pp_build_probe.py --mode $mode --scene $SCENE" \
    > "$Q/probe_$mode.log" 2>&1 &
  runner=$!
  # outside view at 150 s, while the build is still stuck
  ( sleep 150; docker top $(docker ps -q | head -1) >/dev/null 2>&1 && \
      timeout 60 scripts/host/vm_container.sh "py-spy dump --pid \$(pgrep -f pp_build_probe.py | head -1)" \
      > "$Q/pyspy_$mode.log" 2>&1 ) &
  wait $runner; rc=$?
  say "$mode rc=$rc"
  up "probe_$mode"; up "pyspy_$mode"
done
say HUNT_DONE
