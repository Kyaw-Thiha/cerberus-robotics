#!/usr/bin/env bash
# TRACK B session-12 R2 helper: upload one file or tree to r2://$R2_BUCKET/s12/b/<key>.
#
#   scripts/host/s12b_r2.sh FILE_OR_DIR KEY [--dry-run]
#
# Reads R2_* from .env inside this process; nothing secret is printed. --s3-no-check-bucket is passed
# because the bucket's ListBuckets/HeadBucket answers 403 even though object reads/writes work (session 4).
set -uo pipefail
SRC="${1:?usage: s12b_r2.sh FILE_OR_DIR KEY [--dry-run]}"
KEY="${2:?usage: s12b_r2.sh FILE_OR_DIR KEY [--dry-run]}"
DRY=""
[[ "${3:-}" == "--dry-run" ]] && DRY="--dry-run"
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
set -a
# shellcheck disable=SC1091
source "$REPO/.env"
set +a
: "${R2_ACCOUNT_ID:?R2_ACCOUNT_ID missing}" "${R2_ACCESS_KEY_ID:?}" "${R2_SECRET_ACCESS_KEY:?}" "${R2_BUCKET:?}"
export RCLONE_CONFIG_R2_TYPE=s3 \
       RCLONE_CONFIG_R2_PROVIDER=Cloudflare \
       RCLONE_CONFIG_R2_ACCESS_KEY_ID="$R2_ACCESS_KEY_ID" \
       RCLONE_CONFIG_R2_SECRET_ACCESS_KEY="$R2_SECRET_ACCESS_KEY" \
       RCLONE_CONFIG_R2_ENDPOINT="https://${R2_ACCOUNT_ID}.r2.cloudflarestorage.com" \
       RCLONE_CONFIG_R2_NO_CHECK_BUCKET=true \
       RCLONE_CONFIG_R2_ACL=private
if [[ -d "$SRC" ]]; then
    rclone copy --s3-no-check-bucket --stats-one-line --stats 10s $DRY "$SRC" "r2:${R2_BUCKET}/s12/b/${KEY}"
else
    rclone copyto --s3-no-check-bucket $DRY "$SRC" "r2:${R2_BUCKET}/s12/b/${KEY}"
fi
