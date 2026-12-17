#!/usr/bin/env bash
# BOX SIDE (run on the fresh GPU VM): fetch the code package for a commit from R2 via
# scripts/box_a/r2_transfer.py (R2_* from the environment ONLY; never .env), verify the manifest,
# unpack into the repo dir and the data dir. Never receives any non-R2 key.
#
# Prerequisite on the box: export the four R2_* variables (e.g. from a mode-600 ~/.r2env written
# over ssh stdin) and keep scripts/box_a/{bootstrap_box.sh,r2_transfer.py} together in one dir.
#
# Usage:
#   scripts/box_a/bootstrap_box.sh --commit <full-sha> [--box a|b]
#                                  [--repo-dir "$HOME/cerberus-robotics"]
#                                  [--data-dir "$HOME/cerberus-data"]
#                                  [--helper PATH] [--dry-run]
# Box b also requires the reachable_pose_set.npz uploaded by Box A step 6
# (s18/leg/box_a/step6_reachable_pose_set.npz) and the step-7 projection JSON
# (s18/leg/box_a/step7_box_b_projection.json), and fails loudly when either is missing.
set -uo pipefail

COMMIT=""
BOX="a"
REPO_DIR="${HOME}/cerberus-robotics"
DATA_DIR="${HOME}/cerberus-data"
HELPER="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/r2_transfer.py"
DRY=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --commit) COMMIT="$2"; shift 2 ;;
        --box) BOX="$2"; shift 2 ;;
        --repo-dir) REPO_DIR="$2"; shift 2 ;;
        --data-dir) DATA_DIR="$2"; shift 2 ;;
        --helper) HELPER="$2"; shift 2 ;;
        --dry-run) DRY=1; shift ;;
        -h|--help) sed -n '2,14p' "$0"; exit 0 ;;
        *) echo "bootstrap_box: unknown argument $1" >&2; exit 2 ;;
    esac
done
[[ -n "$COMMIT" ]] || { echo "bootstrap_box: --commit <full-sha> is required" >&2; exit 2; }
[[ "$COMMIT" =~ ^[0-9a-f]{40}$ ]] || { echo "bootstrap_box: --commit must be a full 40-char sha" >&2; exit 2; }
[[ "$BOX" == "a" || "$BOX" == "b" ]] || { echo "bootstrap_box: --box must be a or b" >&2; exit 2; }
[[ -f "$HELPER" ]] || { echo "bootstrap_box: helper not found: $HELPER" >&2; exit 2; }

for var in R2_ACCOUNT_ID R2_ACCESS_KEY_ID R2_SECRET_ACCESS_KEY R2_BUCKET; do
    [[ -n "${!var:-}" ]] || { echo "bootstrap_box: missing environment variable $var (never read .env)" >&2; exit 2; }
done

if [[ $DRY -eq 1 ]]; then
    echo "[bootstrap_box] dry-run: fetch s18/code/$COMMIT -> unpack repo to $REPO_DIR and box_data to $DATA_DIR/s12b"
    [[ "$BOX" == "b" ]] && echo "[bootstrap_box] dry-run: also fetch required s18/leg/box_a/step6_reachable_pose_set.npz and s18/leg/box_a/step7_box_b_projection.json"
    exit 0
fi

command -v python3 >/dev/null 2>&1 || { echo "bootstrap_box: python3 not found" >&2; exit 2; }
python3 "$HELPER" smoke --track leg --dry-run >/dev/null || {
    echo "bootstrap_box: r2_transfer helper rejected its dry-run" >&2; exit 3; }

WORK="$(mktemp -d "${TMPDIR:-/tmp}/s18-bootstrap.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT
python3 "$HELPER" fetch "s18/code/$COMMIT" "$WORK/fetch" || {
    echo "bootstrap_box: failed to fetch s18/code/$COMMIT (R2 credentials/prefix?)" >&2; exit 4; }
TARBALL="$WORK/fetch/code.tar.gz"
[[ -s "$TARBALL" ]] || { echo "bootstrap_box: code.tar.gz missing after fetch" >&2; exit 4; }
mkdir -p "$WORK/unpack"
tar -xzf "$TARBALL" -C "$WORK/unpack" || { echo "bootstrap_box: cannot extract package" >&2; exit 4; }
[[ -f "$WORK/unpack/manifest.json" ]] || { echo "bootstrap_box: manifest.json missing" >&2; exit 4; }
found="$(python3 - "$WORK/unpack/manifest.json" <<'PY'
import json, sys
print(json.load(open(sys.argv[1], encoding="utf-8")).get("commit", ""))
PY
)"
[[ "$found" == "$COMMIT" ]] || {
    echo "bootstrap_box: manifest commit '$found' != requested '$COMMIT'" >&2; exit 4; }
if find "$WORK/unpack" \( -name '.env' -o -name '.env.*' \) ! -name '.env.example' | grep -q .; then
    echo "bootstrap_box: refusing: .env found in package" >&2; exit 4
fi

mkdir -p "$REPO_DIR" "$DATA_DIR/cache" "$DATA_DIR/scenes" "$REPO_DIR/outputs/s18_status/box_a"
if [[ ! -d "$WORK/unpack/repo" ]]; then echo "bootstrap_box: repo/ missing in package" >&2; exit 4; fi
tar -C "$WORK/unpack/repo" -cf - . | tar -C "$REPO_DIR" -xf - || { echo "bootstrap_box: unpack failed" >&2; exit 4; }
if [[ -d "$WORK/unpack/box_data/s12b" ]]; then
    mkdir -p "$DATA_DIR/s12b"
    tar -C "$WORK/unpack/box_data/s12b" -cf - . | tar -C "$DATA_DIR/s12b" -xf - || {
        echo "bootstrap_box: box_data unpack failed" >&2; exit 4; }
fi

echo "[bootstrap_box] unpacked commit $COMMIT -> $REPO_DIR (data $DATA_DIR/s12b/jeplo)"
if [[ "$BOX" == "b" ]]; then
    NPZ="$REPO_DIR/outputs/arm_aware_v2/reachable_pose_set/reachable_pose_set.npz"
    mkdir -p "$(dirname "$NPZ")"
    python3 "$HELPER" fetch s18/leg/box_a/step6_reachable_pose_set.npz "$NPZ" --file || {
        echo "bootstrap_box: REQUIRED reachable_pose_set.npz missing from R2 (s18/leg/box_a/step6_reachable_pose_set.npz); Box B training dies without it. STOP and report." >&2
        exit 5
    }
    [[ -s "$NPZ" ]] || { echo "bootstrap_box: fetched reachable_pose_set.npz is empty" >&2; exit 5; }
    echo "[bootstrap_box] fetched required reachable_pose_set.npz -> $NPZ"
    BASELINE="$REPO_DIR/outputs/s18_status/box_a/phase0_baseline.json"
    mkdir -p "$(dirname "$BASELINE")"
    if python3 "$HELPER" fetch s18/leg/box_a/phase0_baseline.json "$BASELINE" --file >/dev/null 2>&1 && [[ -s "$BASELINE" ]]; then
        echo "[bootstrap_box] fetched phase0_baseline.json"
    else
        python3 "$REPO_DIR/scripts/box_a/make_phase0_baseline.py" --out "$BASELINE"
    fi
    PROJ="$REPO_DIR/outputs/s18_status/box_a/step7_box_b_projection.json"
    mkdir -p "$(dirname "$PROJ")"
    python3 "$HELPER" fetch s18/leg/box_a/step7_box_b_projection.json "$PROJ" --file || {
        echo "bootstrap_box: REQUIRED step7_box_b_projection.json missing from R2 (s18/leg/box_a/step7_box_b_projection.json, uploaded by Box A step 7); run_box_b_train.sh refuses without it. STOP and report." >&2
        exit 5
    }
    [[ -s "$PROJ" ]] || { echo "bootstrap_box: fetched step7_box_b_projection.json is empty" >&2; exit 5; }
    echo "[bootstrap_box] fetched step7_box_b_projection.json -> $PROJ"
fi
echo "[bootstrap_box] next: export PYTHONPATH=/workspace/cerberus:/workspace/cerberus/third_party/jeplo/training/lejepa:/workspace/cerberus-data/pydeps in container commands"
