#!/usr/bin/env bash
# LAPTOP SIDE: package the exact code commit + the gitignored runtime assets needed by Box A/B
# and upload the tarball to R2 under s18/code/<full-commit>/ with the laptop's existing rclone
# remote (default r2remote:cerberus-robotics), verifying with `rclone check`.
#
# No git clone on the box, no .env ever shipped (the manifest/verify step refuses any .env in the
# package). R2 credentials are the laptop's normal rclone config; no key value is printed.
#
# Usage:
#   scripts/box_a/package_code.sh [--commit REF] [--remote r2remote:cerberus-robotics]
#                                 [--repo PATH] [--assets-root PATH] [--out TARBALL]
#                                 [--dry-run] [--skip-upload]
set -euo pipefail

REPO="${S18_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
COMMIT=""
REMOTE="${S18_CODE_REMOTE:-r2remote:cerberus-robotics}"
ASSETS_ROOT=""
OUT_TARBALL=""
DRY=0
SKIP_UPLOAD=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --commit) COMMIT="$2"; shift 2 ;;
        --remote) REMOTE="$2"; shift 2 ;;
        --repo) REPO="$2"; shift 2 ;;
        --assets-root) ASSETS_ROOT="$2"; shift 2 ;;
        --out) OUT_TARBALL="$2"; shift 2 ;;
        --dry-run) DRY=1; shift ;;
        --skip-upload) SKIP_UPLOAD=1; shift ;;
        -h|--help) sed -n '2,12p' "$0"; exit 0 ;;
        *) echo "package_code: unknown argument $1" >&2; exit 2 ;;
    esac
done

[[ -d "$REPO/.git" || -f "$REPO/.git" ]] || { echo "package_code: $REPO is not a git repo" >&2; exit 2; }
if [[ -z "$COMMIT" ]]; then
    if git -C "$REPO" rev-parse --verify -q integration >/dev/null; then COMMIT="integration"; else COMMIT="HEAD"; fi
fi
SHA="$(git -C "$REPO" rev-parse --verify "${COMMIT}^{commit}")" || {
    echo "package_code: cannot resolve commit $COMMIT" >&2; exit 2
}

if [[ -z "$ASSETS_ROOT" ]]; then
    if [[ -d "$REPO/data/assets/go2_arx5" && -d "$REPO/third_party/jeplo/training/lejepa" ]]; then
        ASSETS_ROOT="$REPO"
    else
        COMMON_DIR="$(git -C "$REPO" rev-parse --git-common-dir)"
        MAIN_ROOT="$(cd "$COMMON_DIR/.." && pwd)"
        ASSETS_ROOT="$MAIN_ROOT"
    fi
fi

GO2_USD="$ASSETS_ROOT/data/assets/go2_arx5"
SCAN_NPY="$ASSETS_ROOT/third_party/jeplo/training/go2_parkour/go2_parkour/sensor/scan_mode/mid360.npy"
LEJEPA="$ASSETS_ROOT/third_party/jeplo/training/lejepa"
GO2_PARKOUR="$ASSETS_ROOT/third_party/jeplo/training/go2_parkour"
RSL_RL="$ASSETS_ROOT/third_party/jeplo/training/rsl_rl"
JEPLO_LICENSE_DIR="$ASSETS_ROOT/third_party/jeplo"
CKPT="$ASSETS_ROOT/outputs/scratch/s12/b/jeplo/ckpt_model_16199.pt"
ONNX_DIR="$ASSETS_ROOT/outputs/scratch/s12/b/jeplo/adapted_onnx"

missing=0
for path in "$GO2_USD" "$SCAN_NPY" "$LEJEPA" "$GO2_PARKOUR/go2_parkour" "$RSL_RL" \
            "$JEPLO_LICENSE_DIR/LICENSE" "$CKPT" "$ONNX_DIR/policy.onnx" "$ONNX_DIR/sensor_estimator.onnx"; do
    if [[ ! -e "$path" ]]; then echo "package_code: missing asset: $path" >&2; missing=1; fi
done
[[ $missing -eq 0 ]] || { echo "package_code: refusing to upload an incomplete package (pass --assets-root)" >&2; exit 3; }

DEST="${REMOTE%/}/s18/code/$SHA"
if [[ $DRY -eq 1 ]]; then
    echo "[package_code] dry-run: commit $SHA ($COMMIT)"
    echo "[package_code] assets root: $ASSETS_ROOT"
    echo "[package_code] would package:"
    for path in "$GO2_USD" "$SCAN_NPY" "$LEJEPA" "$GO2_PARKOUR/go2_parkour" "$RSL_RL" \
                "$JEPLO_LICENSE_DIR/LICENSE" "$CKPT" "$ONNX_DIR"; do
        echo "  $path"
    done
    echo "[package_code] would upload code.tar.gz -> $DEST/code.tar.gz (verified with rclone check)"
    exit 0
fi

command -v rclone >/dev/null 2>&1 || { echo "package_code: rclone not found on PATH" >&2; exit 3; }
command -v tar >/dev/null 2>&1 || { echo "package_code: tar not found on PATH" >&2; exit 3; }
command -v python3 >/dev/null 2>&1 || { echo "package_code: python3 not found on PATH" >&2; exit 3; }

STAGE="$(mktemp -d "${TMPDIR:-/tmp}/s18-package.XXXXXX")"
trap 'rm -rf "$STAGE"' EXIT
PKG="$STAGE/pkg"
mkdir -p "$PKG/repo" "$PKG/box_data/s12b/jeplo"

copy_tree() {  # copy_tree SRC DEST
    local src="$1" dest="$2"
    mkdir -p "$dest"
    tar -C "$src" --exclude=.git --exclude=__pycache__ --exclude='*.pyc' --exclude='.venv' \
        -cf - . | tar -C "$dest" -xf -
}

git -C "$REPO" archive --format=tar "$SHA" | tar -x -C "$PKG/repo"
copy_tree "$GO2_USD" "$PKG/repo/data/assets/go2_arx5"
copy_tree "$LEJEPA" "$PKG/repo/third_party/jeplo/training/lejepa"
copy_tree "$GO2_PARKOUR/go2_parkour" "$PKG/repo/third_party/jeplo/training/go2_parkour/go2_parkour"
mkdir -p "$PKG/repo/third_party/jeplo/training/go2_parkour"
cp -f "$GO2_PARKOUR/pyproject.toml" "$PKG/repo/third_party/jeplo/training/go2_parkour/pyproject.toml"
copy_tree "$RSL_RL" "$PKG/repo/third_party/jeplo/training/rsl_rl"
mkdir -p "$PKG/repo/third_party/jeplo/training/go2_parkour/go2_parkour/sensor/scan_mode"
cp -f "$SCAN_NPY" "$PKG/repo/third_party/jeplo/training/go2_parkour/go2_parkour/sensor/scan_mode/mid360.npy"
for notice in LICENSE DISCLAIMER README.md; do
    [[ -f "$JEPLO_LICENSE_DIR/$notice" ]] && cp -f "$JEPLO_LICENSE_DIR/$notice" "$PKG/repo/third_party/jeplo/$notice"
done

cp -f "$CKPT" "$PKG/box_data/s12b/jeplo/ckpt_model_16199.pt"
copy_tree "$ONNX_DIR" "$PKG/box_data/s12b/jeplo/adapted_onnx"

if find "$PKG" \( -name '.env' -o -name '.env.*' \) ! -name '.env.example' | grep -q .; then
    echo "package_code: refusing: a .env file landed in the package" >&2
    exit 4
fi

python3 - "$PKG/manifest.json" "$SHA" "$COMMIT" <<'PY'
import json, sys
from pathlib import Path
out, sha, ref = sys.argv[1:4]
manifest = {
    "schema": "cerberus.s18.code_package/1",
    "commit": sha,
    "requested_ref": ref,
    "contents": {
        "repo/": "git archive of the commit (no .git)",
        "repo/data/assets/go2_arx5/": "gitignored fused robot USD/URDF assets",
        "repo/third_party/jeplo/": "lejepa source, go2_parkour package + scan_mode/mid360.npy, rsl_rl, licences",
        "box_data/s12b/jeplo/": "adapted v1 ONNX pair + ckpt_model_16199.pt (from outputs/scratch/s12/b/jeplo)",
    },
    "never_includes": [".env", "any non-R2 key", "data/scenes (CC BY-NC-SA scene fetched separately)"],
    "box_unpack": "scripts/box_a/bootstrap_box.sh --commit <sha>",
}
Path(out).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
PY

TARBALL="${OUT_TARBALL:-$STAGE/code.tar.gz}"
mkdir -p "$(dirname "$TARBALL")"
tar -C "$PKG" -czf "$TARBALL" .
SHA256="$(sha256sum "$TARBALL" | cut -d' ' -f1)"
SIZE="$(stat -c %s "$TARBALL")"
echo "[package_code] packaged $SHA -> $TARBALL ($SIZE bytes, sha256 $SHA256)"

if [[ $SKIP_UPLOAD -eq 1 ]]; then
    echo "[package_code] --skip-upload: not uploading"
    exit 0
fi

UPLOAD_DIR="$STAGE/upload"
mkdir -p "$UPLOAD_DIR"
cp -f "$TARBALL" "$UPLOAD_DIR/code.tar.gz"
rclone copy --s3-no-check-bucket "$UPLOAD_DIR" "$DEST"
rclone check --one-way --size-only "$UPLOAD_DIR" "$DEST"
echo "[package_code] uploaded and rclone-check verified: $DEST/code.tar.gz"
