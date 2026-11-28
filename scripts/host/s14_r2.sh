#!/usr/bin/env bash
# Session 13: copy a file or tree to r2://$R2_BUCKET/s14/a/<KEY> (or --from to pull it down).
#
#   scripts/host/s14_r2.sh SRC_OR_DEST KEY [--down] [--max-transfer 3G] [--dry-run]
#
# R2_* come from the repo's .env inside this process (never printed). --s3-no-check-bucket is passed because the
# bucket's ListBuckets/HeadBucket answers 403 even though object reads/writes work.
# Used by the VM queue (after every job, every 10 minutes, and by the dead-man with --max-transfer 3G) and by the
# laptop to read results back.
set -uo pipefail
PATH_ARG="${1:?usage: s14_r2.sh SRC KEY [--down] [--max-transfer 3G] [--dry-run]}"
KEY="${2:?usage: s14_r2.sh SRC KEY [--down] [--max-transfer 3G] [--dry-run]}"
shift 2
DOWN=0
DRY=""
TRANSFER=()
EXTRA=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --down) DOWN=1; shift ;;
        --dry-run) DRY="--dry-run"; shift ;;
        --max-transfer) TRANSFER=(--max-transfer "$2"); shift 2 ;;
        --exclude) EXTRA+=(--exclude "$2"); shift 2 ;;
        *) echo "s14_r2: unknown argument $1" >&2; exit 2 ;;
    esac
done
REPO="${REPO:-$(cd "$(dirname "$0")/../.." && pwd)}"
ENV_FILE="${CERBERUS_ENV_FILE:-$REPO/.env}"
[[ -r "$ENV_FILE" ]] || { echo "s14_r2: no credentials file at $ENV_FILE" >&2; exit 2; }
set -a
# shellcheck disable=SC1090
source "$ENV_FILE" >/dev/null 2>&1
set +a
: "${R2_ACCOUNT_ID:?R2_ACCOUNT_ID missing}" "${R2_ACCESS_KEY_ID:?}" "${R2_SECRET_ACCESS_KEY:?}" "${R2_BUCKET:?}"
export RCLONE_CONFIG_R2_TYPE=s3 \
       RCLONE_CONFIG_R2_PROVIDER=Cloudflare \
       RCLONE_CONFIG_R2_ACCESS_KEY_ID="$R2_ACCESS_KEY_ID" \
       RCLONE_CONFIG_R2_SECRET_ACCESS_KEY="$R2_SECRET_ACCESS_KEY" \
       RCLONE_CONFIG_R2_ENDPOINT="https://${R2_ACCOUNT_ID}.r2.cloudflarestorage.com" \
       RCLONE_CONFIG_R2_NO_CHECK_BUCKET=true \
       RCLONE_CONFIG_R2_ACL=private

PREFIX="${S14_PREFIX:-s14/a}"
REMOTE="r2:${R2_BUCKET}/${PREFIX}/${KEY}"
if [[ $DOWN -eq 1 ]]; then
    mkdir -p "$PATH_ARG"
    # shellcheck disable=SC2086
    exec rclone copy --s3-no-check-bucket --stats-one-line --stats 30s $DRY "${TRANSFER[@]}" "${EXTRA[@]}" \
        "$REMOTE" "$PATH_ARG"
fi
if [[ -d "$PATH_ARG" ]]; then
    # shellcheck disable=SC2086
    exec rclone copy --s3-no-check-bucket --stats-one-line --stats 30s $DRY "${TRANSFER[@]}" "${EXTRA[@]}" \
        "$PATH_ARG" "$REMOTE"
fi
# shellcheck disable=SC2086
exec rclone copyto --s3-no-check-bucket $DRY "${TRANSFER[@]}" "${EXTRA[@]}" "$PATH_ARG" "$REMOTE"
