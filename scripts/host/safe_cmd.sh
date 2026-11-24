#!/usr/bin/env bash
# Run ONE command with only the .env variables it needs, and redact its output before printing.
#
# Session 5 leaked the R2, Hyperstack, Runpod and Vast keys by printing command output. This wrapper is the only
# sanctioned way to touch credentials from now on:
#
#   scripts/host/safe_cmd.sh --need HYPERSTACK_API_KEY -- ./scripts/host/hyperstack_api.py list-vms
#   scripts/host/safe_cmd.sh --need R2_ACCOUNT_ID,R2_ACCESS_KEY_ID,R2_SECRET_ACCESS_KEY -- rclone lsf r2:bucket
#
# It refuses to load RUNPOD_API_KEY or VAST_API_KEY (this session never uses them), never prints the file, and
# masks (a) the literal values it loaded, (b) secret-looking NAME=value assignments, (c) long hex, (d) cfat_/rpa_/
# hf_/sk_/ghp_/xoxb_ tokens and (e) UUIDs. The child's exit status is returned unchanged.
#
# Usage:
#   scripts/host/safe_cmd.sh [--env-file FILE] --need VAR[,VAR...] [--] CMD [ARG...]
#   scripts/host/safe_cmd.sh --need VAR --self-test
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$HERE/../.." && pwd)"
ENV_FILE="${SAFE_ENV_FILE:-$REPO_ROOT/.env}"
NEED=""
SELF_TEST=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --env-file) ENV_FILE="$2"; shift 2 ;;
        --need) NEED="$2"; shift 2 ;;
        --self-test) SELF_TEST=1; shift ;;
        --) shift; break ;;
        -h|--help) sed -n '2,18p' "$0"; exit 0 ;;
        *) break ;;
    esac
done

for forbidden in RUNPOD_API_KEY VAST_API_KEY; do
    case ",$NEED," in *",$forbidden,"*)
        echo "safe_cmd: $forbidden is never loaded in this session" >&2; exit 2 ;;
    esac
done

WORK="$(mktemp -d)"
cleanup() { rm -rf "$WORK"; }
trap cleanup EXIT
chmod 700 "$WORK"
PAIRS="$WORK/pairs"; OUT="$WORK/out"; : > "$PAIRS"; : > "$OUT"

if [[ -n "$NEED" ]]; then
    if ! python3 - "$ENV_FILE" "$NEED" "$PAIRS" <<'PY'
import sys
from pathlib import Path
env_file, need, out = Path(sys.argv[1]), sys.argv[2].split(","), Path(sys.argv[3])
wanted = {n.strip() for n in need if n.strip()}
if not env_file.is_file():
    raise SystemExit(f"safe_cmd: {env_file} not found")
found = {}
for raw in env_file.read_text().splitlines():
    line = raw.strip()
    if not line or line.startswith("#") or "=" not in line:
        continue
    name, value = line.split("=", 1)
    name = name.strip()
    if name.startswith("export "):
        name = name[len("export "):].strip()
    if name not in wanted:
        continue
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
        value = value[1:-1]
    found[name] = value
missing = wanted - set(found)
if missing:
    raise SystemExit("safe_cmd: missing from env file: " + ",".join(sorted(missing)))
out.write_bytes(b"".join(n.encode() + b"\x00" + v.encode() + b"\x00" for n, v in found.items()))
PY
    then exit 2; fi
    while IFS= read -r -d '' name && IFS= read -r -d '' value; do
        export "$name=$value"
    done < "$PAIRS"
fi

if [[ $SELF_TEST -eq 1 ]]; then
    echo "value=${SAFE_SELFTEST:-}"
    echo "token=cfat_abcdefghijklmnop"
    echo "hex=0123456789abcdef0123456789abcdef"
    echo "assignment R2_SECRET_ACCESS_KEY=supersecretvalue123"
    echo "env probe: ${SAFE_SELFTEST:-<unset>}"
    exit 0
fi

[[ $# -gt 0 ]] || { echo "safe_cmd: no command given" >&2; exit 2; }

set +e
( "$@" ) >"$OUT" 2>&1
RC=$?
set -e
REDACT_VALUES_FILE="$PAIRS" python3 "$REPO_ROOT/scripts/redact.py" < "$OUT"
exit "$RC"
