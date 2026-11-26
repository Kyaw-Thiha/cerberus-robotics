#!/usr/bin/env bash
# TRACK A session-12 publish: pull one run's clip + gate artifacts from the VM into the shared clips folder,
# build a contact sheet, and mirror to R2 s12/a/.
#
#   scripts/host/s12a_publish.sh RUN_DIR_ON_VM NUMBER_SHORTNAME   e.g. s12a_publish.sh s12a/tour_a0 02_house_tour_jeplo
set -uo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
REMOTE_DIR="${1:?usage: s12a_publish.sh REMOTE_DIR_IN_CERBERUS_DATA NAME}"
NAME="${2:?usage: s12a_publish.sh REMOTE_DIR_IN_CERBERUS_DATA NAME}"
LOCAL_DIR="${LOCAL_DIR:-$REPO/outputs/videos/2026-11-26_s12}"
SSH_KEY="${SSH_KEY:-$HOME/.ssh/cerberus_s12_a}"
IP="${IP:-185.216.21.68}"
mkdir -p "$LOCAL_DIR"
SSH_OPTS=(-i "$SSH_KEY" -o IdentitiesOnly=yes -o ConnectTimeout=20)
rsync -az -e "ssh ${SSH_OPTS[*]}" --include '*/' --include "${NAME}.mp4" --include "${NAME}*.qa.json" \
    --include 'penetration_audit.*' --include 'arm.json' --include 'standing.json' --include 'thrash.json' \
    --include 'tour.json' --include 'tour.npz' --exclude '*' \
    "ubuntu@$IP:cerberus-data/${REMOTE_DIR}/" "$LOCAL_DIR/"
# contact sheet (12 frames) next to the clip
if [[ -f "$LOCAL_DIR/${NAME}.mp4" ]]; then
    PY="${PY:-python3}"
    "$PY" "$REPO/scripts/host/contact_sheet.py" --clip "$LOCAL_DIR/${NAME}.mp4" \
        --out "$LOCAL_DIR/${NAME}.contact.png" --frames 12 >/dev/null 2>&1 || \
        echo "s12a_publish: contact sheet failed (clip still published)"
fi
bash "$REPO/scripts/host/s12a_r2.sh" "$LOCAL_DIR/${NAME}.mp4" "clips/${NAME}.mp4"
for extra in "${NAME}.contact.png" "${NAME}.qa.json"; do
    [[ -f "$LOCAL_DIR/$extra" ]] && bash "$REPO/scripts/host/s12a_r2.sh" "$LOCAL_DIR/$extra" "clips/$extra"
done
ls -la "$LOCAL_DIR" | grep -E "$NAME" || true
