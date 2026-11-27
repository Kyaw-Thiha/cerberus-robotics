#!/usr/bin/env bash
# Session 14: pull the clips from the scene VM, mirror them to R2, and rebuild both films from the s14 folder only.
#
#   scripts/host/s14_finalize.sh [--ip IP] [--key PATH] [--no-films]
set -uo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
KEY="${SSH_KEY:-$HOME/.ssh/cerberus_s14_a}"
IP="${IP:-}"
FOLDER="${VIDEO_DIR:-$REPO/outputs/videos/2026-11-27_s14}"
FILMS=1
while [[ $# -gt 0 ]]; do
    case "$1" in
        --ip) IP="$2"; shift 2 ;;
        --key) KEY="$2"; shift 2 ;;
        --no-films) FILMS=0; shift ;;
        *) echo "s14_finalize: unknown argument $1" >&2; exit 2 ;;
    esac
done
mkdir -p "$FOLDER"
if [[ -n "$IP" ]]; then
    echo "[finalize] clips from ubuntu@$IP"
    rsync -az -e "ssh -i $KEY -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new" \
        --include '*.mp4' --include '*.json' --include '*.png' --exclude '*' \
        "ubuntu@$IP:cerberus-data/s14/" "$FOLDER/" || echo "[finalize] pull failed (VM may be gone)"
    rsync -az -e "ssh -i $KEY -o IdentitiesOnly=yes" \
        "ubuntu@$IP:cerberus-data/s14/00_title_hero.mp4" "$FOLDER/00_title_hero.mp4" 2>/dev/null || true
    rsync -az -e "ssh -i $KEY -o IdentitiesOnly=yes" --include 'tour.npz' --include '*.json' --exclude '*' \
        "ubuntu@$IP:cerberus-data/s14/" "$REPO/outputs/scratch/s14/vm/" 2>/dev/null || true
fi
cd "$REPO" || exit 1
echo "[finalize] folder: $FOLDER"
ls -la "$FOLDER" | head -20
if [[ $FILMS == "1" ]]; then
    python3 scripts/host/s14_films.py --folder "$FOLDER" || echo "[finalize] film build failed"
fi
