#!/usr/bin/env bash
# TRACK A session-12 R2 downloader: r2://$R2_BUCKET/<REMOTE_KEY> -> LOCAL_DIR.
#
#   scripts/host/s12a_r2get.sh s12/b/ppo OUT_DIR
set -uo pipefail
KEY="${1:?usage: s12a_r2get.sh REMOTE_KEY LOCAL_DIR}"
DEST="${2:?usage: s12a_r2get.sh REMOTE_KEY LOCAL_DIR}"
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
set -a
# shellcheck disable=SC1091
source "$REPO/.env"
set +a
export RCLONE_CONFIG_R2_TYPE=s3 \
       RCLONE_CONFIG_R2_PROVIDER=Cloudflare \
       RCLONE_CONFIG_R2_ACCESS_KEY_ID="$R2_ACCESS_KEY_ID" \
       RCLONE_CONFIG_R2_SECRET_ACCESS_KEY="$R2_SECRET_ACCESS_KEY" \
       RCLONE_CONFIG_R2_ENDPOINT="https://${R2_ACCOUNT_ID}.r2.cloudflarestorage.com" \
       RCLONE_CONFIG_R2_NO_CHECK_BUCKET=true
mkdir -p "$DEST"
exec rclone copy --s3-no-check-bucket --stats-one-line --stats 10s "r2:${R2_BUCKET}/${KEY}" "$DEST"
