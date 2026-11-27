#!/usr/bin/env bash
# Session 13 heavy setup, run ON the scene VM (called by s13_vm_setup.sh, or chained into the queue with nohup).
#
#   1. docker pull the Isaac image (35 GB; skipped when present)
#   2. fetch the GRScenes home into ~/cerberus-data/scenes (resumes)
#   3. fetch session-12 artifacts from R2: the adapted JEPLO ONNX pair, the PPO payload checkpoint + obs spec
#   4. print the paths the queue needs; exit non-zero when one is missing
#
# R2_* come from the repo's .env in this process; nothing secret is printed.
set -uo pipefail
REPO="${REPO:-$HOME/cerberus-robotics}"
DATA="${DATA:-$HOME/cerberus-data}"
IMAGE="${CERBERUS_IMAGE:-kevinkyawthiha/cerberus-remote-v6:v6-ga}"
SCENE="${SCENE_ID:-MV7J6NIKTKJZ2AABAAAAADQ8_usd}"
LOG="${SETUP_LOG:-$DATA/setup.log}"
mkdir -p "$DATA" "$DATA/s13"
exec > >(tee -a "$LOG") 2>&1
say() { echo "[s13-setup $(date -u +%FT%TZ)] $*"; }
cd "$REPO" || { say "no repo at $REPO"; exit 2; }
export CERBERUS_STARTUP_WINDOW_S=1500
# fetch_grscenes_from_r2.py reads R2_* from the environment; source the repo's .env without echoing anything
if [[ -r "$REPO/.env" ]]; then
    set -a
    # shellcheck disable=SC1090
    . "$REPO/.env" >/dev/null 2>&1
    set +a
fi

say "docker pull $IMAGE"
if docker image inspect "$IMAGE" >/dev/null 2>&1; then
    say "image already present"
else
    for i in 1 2 3; do docker pull "$IMAGE" && break || sleep 20; done
fi

say "scene fetch ($SCENE)"
CERBERUS_ON_POD=1 python3 scripts/fetch_grscenes_from_r2.py --scene-id "$SCENE" --dest "$DATA/scenes/grscenes/home" \
    >> "$DATA/setup_scene.log" 2>&1 || say "scene fetch failed (resumes on a re-run; see setup_scene.log)"

mkdir -p "$DATA/s12b/jeplo" "$DATA/s12b/ppo"
say "adapted JEPLO pair from R2 s12/b"
S13_PREFIX=s12/b bash scripts/host/s13_r2.sh "$DATA/s12b/jeplo/adapted_onnx" jeplo/adapted_onnx --down \
    || say "adapted ONNX fetch failed"
say "PPO artifacts from R2 s12/b"
S13_PREFIX=s12/b bash scripts/host/s13_r2.sh "$DATA/s12b/ppo" ppo --down || say "PPO fetch failed"

say "SLAM venv (CPU; KISS-ICP/KISS-SLAM wheels)"
VENV="${SLAM_VENV:-$HOME/.venvs/s13slam}"
if [[ ! -x "$VENV/bin/python" ]]; then
    python3 -m venv "$VENV" >>"$LOG" 2>&1 || say "venv creation failed"
fi
"$VENV/bin/pip" install --quiet --upgrade pip >>"$LOG" 2>&1 || true
"$VENV/bin/pip" install --quiet kiss-icp kiss-slam numpy >>"$LOG" 2>&1 || say "kiss install failed (KISS-ICP alone is enough)"

missing=0
check() { if [[ -e "$1" ]]; then say "OK   $1"; else say "MISS $1"; missing=$((missing + 1)); fi; }
check "$DATA/scenes/grscenes/home/scenes/${SCENE}"
check "$DATA/s12b/jeplo/adapted_onnx"
check "$DATA/s12b/ppo"
check "$VENV/bin/python"
docker image inspect "$IMAGE" >/dev/null 2>&1 || missing=$((missing + 1))
say "setup done with $missing missing item(s)"
exit $(( missing > 0 ? 1 : 0 ))
