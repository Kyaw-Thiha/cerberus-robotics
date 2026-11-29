#!/usr/bin/env bash
# Session 13: read results back from the scene VM into outputs/scratch/s14/vm and the clip folder.
#
#   scripts/host/s14_pull.sh [--ip IP] [--key PATH] [--clips]
#
# Runs are pulled from the VM; published clips are copied into outputs/videos/<date>_s14/ (flat, numbered) and mirrored
# to R2 s14/a/clips/. Safe to run while the queue is still working: rsync copies what exists.
set -uo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
KEY="${SSH_KEY:-$HOME/.ssh/cerberus_s14_a}"
IP="${IP:-}"
CLIPS=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --ip) IP="$2"; shift 2 ;;
        --key) KEY="$2"; shift 2 ;;
        --clips) CLIPS=1; shift ;;
        *) echo "s14_pull: unknown argument $1" >&2; exit 2 ;;
    esac
done
[[ -n "$IP" ]] || { echo "s14_pull: pass --ip or set IP" >&2; exit 2; }
DEST="${DEST:-$REPO/outputs/scratch/s14/vm}"
VIDEO_DIR="${VIDEO_DIR:-$REPO/outputs/videos/$(date +%Y-%m-%d)_s14}"
mkdir -p "$DEST" "$VIDEO_DIR"
SSH_OPTS=(-e "ssh -i $KEY -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=20")

echo "[s14-pull] runs and logs"
rsync -az "${SSH_OPTS[@]}" "ubuntu@$IP:cerberus-data/s14/" "$DEST/" || echo "[s14-pull] nothing to pull yet"

if [[ $CLIPS -eq 1 ]]; then
    echo "[s14-pull] published clips -> $VIDEO_DIR"
    for name in 01_ppo_house_tour 02_adapted_chase_map 03_adapted_chase_lidar 04_ppo_vs_jeplo \
                06_slam_map_building 07_limiter_ab 08_adapted_tour 09_released_vs_adapted \
                10_pick_and_place_in_house; do
        for pattern in "$name.mp4" "$name*.qa.json" "$name*.poses.json" "$name*.assembly.json"; do
            rsync -az "${SSH_OPTS[@]}" --include "$pattern" --exclude '*' \
                "ubuntu@$IP:cerberus-data/s14/" "$VIDEO_DIR/" 2>/dev/null || true
        done
    done
    ls -la "$VIDEO_DIR" | head -20
fi
echo "[s14-pull] done: $DEST"
