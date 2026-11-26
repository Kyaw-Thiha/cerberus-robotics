#!/usr/bin/env bash
# Ensure a keypair exists in the account for this run and VERIFY it through the API before a VM is created with it.
#
# Usage: scripts/host/s11_keypair.sh --name cerberus-s11-train-<ts> --key ~/.ssh/cerberus_s11_train
#
# Prints the key name, its id and MATCH/MISMATCH against the local .pub (key body only, never the full line).
# Exit 0 only on MATCH; a mismatch means the account holds a rotated-out key (the session-5/9 failure mode) and the
# caller must not create a VM with it.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$HERE/../.." && pwd)"
# shellcheck source=hyperstack_lib.sh
source "$HERE/hyperstack_lib.sh"

NAME=""; KEY=""; REGION="CANADA-1"
while [[ $# -gt 0 ]]; do
    case "$1" in
        --name) NAME="$2"; shift 2 ;;
        --key) KEY="$2"; shift 2 ;;
        --region) REGION="$2"; shift 2 ;;
        -h|--help) sed -n '2,10p' "$0"; exit 0 ;;
        *) echo "s11_keypair: unknown argument $1" >&2; exit 2 ;;
    esac
done
[[ -n "$NAME" && -n "$KEY" ]] || { echo "usage: s11_keypair.sh --name N --key PATH" >&2; exit 2; }
[[ -f "$KEY.pub" ]] || { echo "s11_keypair: $KEY.pub is missing" >&2; exit 2; }
hs_need_key || exit 2

CREATED="$(hs_api ensure-keypair --region "$REGION" --name "$NAME" --public-key-file "$KEY.pub")" || {
    echo "s11_keypair: ensure-keypair failed" >&2; exit 3; }
KEY_ID="$(printf '%s' "$CREATED" | hs_json_field id)"
echo "s11_keypair: ensured name=$NAME id=$KEY_ID created=$(printf '%s' "$CREATED" | hs_json_field created)"
python3 "$HERE/verify_keypair.py" --name "$NAME" --pub "$KEY.pub" --env-file "$HS_ENV_FILE"
