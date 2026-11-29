#!/usr/bin/env bash
# Session 13: put the repo, credentials and routes on a freshly provisioned scene VM.
#
#   scripts/host/s14_push.sh [--ip IP] [--key PATH]
#
# rsync (not git clone) so the branch under test reaches the VM without a push; .env goes last, mode 600, never
# printed. -L follows the local asset links (data/, third_party/) so the VM gets files, not dangling symlinks. Excludes the laptop-only trees (.git, .pixi, outputs, data) and third_party except the released JEPLO
# export the tour needs; everything else (the adapted ONNX) comes from R2 on the VM.
set -uo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
KEY="${SSH_KEY:-$HOME/.ssh/cerberus_s14_a}"
IP="${IP:-}"
while [[ $# -gt 0 ]]; do
    case "$1" in
        --ip) IP="$2"; shift 2 ;;
        --key) KEY="$2"; shift 2 ;;
        *) echo "s14_push: unknown argument $1" >&2; exit 2 ;;
    esac
done
[[ -n "$IP" ]] || { echo "s14_push: pass --ip or set IP" >&2; exit 2; }
[[ -r "$KEY" ]] || { echo "s14_push: key $KEY is not readable" >&2; exit 2; }
SSH_OPTS=(-e "ssh -i $KEY -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=20")
cd "$REPO" || exit 1

echo "[s14-push] repo -> ubuntu@$IP:cerberus-robotics (no .git, .pixi, outputs, data, third_party except JEPLO export)"
ssh -i "$KEY" -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new ubuntu@"$IP" 'mkdir -p ~/cerberus-robotics ~/cerberus-data/s14'
rsync -azL --checksum --delete "${SSH_OPTS[@]}" \
    --include 'third_party/jeplo/' --include 'third_party/jeplo/training/' \
    --include 'third_party/jeplo/training/logs/' --include 'third_party/jeplo/training/logs/rsl_rl/' \
    --include 'third_party/jeplo/training/logs/rsl_rl/go2_loco/' \
    --include 'third_party/jeplo/training/logs/rsl_rl/go2_loco/pretrained/' \
    --include 'third_party/jeplo/training/logs/rsl_rl/go2_loco/pretrained/exported/' \
    --include 'third_party/jeplo/training/logs/rsl_rl/go2_loco/pretrained/exported/**' \
    --exclude 'third_party/*' \
    --include 'data/' --include 'data/assets/' --include 'data/assets/go2_arx5/**' --exclude 'data/*' \
    --exclude '.git' --exclude '.pixi' --exclude 'outputs' \
    ./ "ubuntu@$IP:cerberus-robotics/"

echo "[s14-push] routes and the adapted-JEPLO location"
ssh -i "$KEY" -o IdentitiesOnly=yes ubuntu@"$IP" 'mkdir -p ~/cerberus-data/s14'
rsync -az "${SSH_OPTS[@]}" outputs/scratch/s12/a/route_s12a_a0.json "ubuntu@$IP:cerberus-data/s14/route.json"
if [[ -f outputs/scratch/s9/route_s9.json ]]; then
    rsync -az "${SSH_OPTS[@]}" outputs/scratch/s9/route_s9.json "ubuntu@$IP:cerberus-data/s14/route_ext.json"
fi

echo "[s14-push] credentials (mode 600, values never printed)"
scp -q -i "$KEY" -o IdentitiesOnly=yes .env "ubuntu@$IP:cerberus-robotics/.env"
ssh -i "$KEY" -o IdentitiesOnly=yes ubuntu@"$IP" 'chmod 600 ~/cerberus-robotics/.env && ls -l ~/cerberus-robotics/.env | cut -d" " -f1,5'
echo "[s14-push] done"
