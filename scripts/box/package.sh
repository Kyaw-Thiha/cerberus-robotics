#!/usr/bin/env bash
# Build the box package locally: committed code plus runtime assets git does not hold,
# with sizes and sha256 in a manifest. Refuses .env, keys, GRScenes files or files over 200 MB;
# never uploads and takes all inputs from arguments or environment variables.
#
# Usage: package.sh --scratch DIR [--commit REF] [--out TARBALL]
#                   [--v2-ckpt PATH] [--v21-ckpt PATH] [--v3-ckpt PATH] [--init-ckpt PATH] [--replay-arm PATH]
#                   [--reachable PATH] [--target-pool-v2 PATH] [--target-pool-v3 PATH]
#                   [--usd-dir DIR] [--box-file SRC=REL ...] [--session s25|s26|s27]
#                   [--s27-v5-ckpt PATH] [--s27-sep-ckpt PATH] [--dry-run]
#                   package.sh --check-tree DIR
# --box-file copies SRC to box_data/REL (repeatable; REL must be relative, no "..").
# The v2, v2.1 and v3 checkpoints are optional: pass them only when the session needs them.
# --session s26 fails at package time if any queue_s26 data: path or hard-coded S26 file is absent.
# --session s27 also requires the new finger USD and the v5/separate S26 checkpoints.
set -euo pipefail

REPO="${S24_REPO:-${S22_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}}"
SCRATCH_ROOT="${S24_SCRATCH:-${S22_SCRATCH:-}}"
COMMIT="HEAD"
OUT_TARBALL=""
OUT_DIR=""
CHECK_TREE=""
V21="${S24_V21_CKPT:-}"
V2="${S24_V2_CKPT:-}"
V3="${S25_V3_CKPT:-${S24_V3_CKPT:-}}"
INIT_CKPT="${S25_INIT_CKPT:-${S24_INIT_CKPT:-}}"
REACHABLE="${S24_REACHABLE:-$REPO/outputs/arm_aware_v2/reachable_pose_set/reachable_pose_set.npz}"
TARGET_POOL_V2="${S24_TARGET_POOL_V2:-$REPO/outputs/whole_body_v2/target_pool.npz}"
TARGET_POOL_V3="${S24_TARGET_POOL_V3:-$REPO/outputs/whole_body_v3/target_pool.npz}"
REPLAY_ARM="${S24_REPLAY_ARM:-}"
S27_V5="${S27_V5_CKPT:-}"
S27_SEP="${S27_SEP_CKPT:-}"
USD_DIR="${S24_USD_DIR:-$REPO/data/assets/go2_arx5}"
JEPLO_DIR="${S24_JEPLO_DIR:-$REPO/third_party/jeplo}"
DRY=0
SESSION=""
BOX_FILES=()

add_box_file() {
    local spec="$1"
    [[ "$spec" == *=* ]] || { echo "package: --box-file needs SRC=REL, got $spec" >&2; exit 2; }
    local src="${spec%%=*}" rel="${spec#*=}"
    [[ -n "$src" && -n "$rel" ]] || { echo "package: --box-file needs non-empty SRC and REL" >&2; exit 2; }
    [[ "$rel" != /* ]] || { echo "package: --box-file REL must be relative: $rel" >&2; exit 2; }
    case "/$rel/" in */../*) echo "package: --box-file REL must not contain ..: $rel" >&2; exit 2 ;; esac
    [[ -f "$src" ]] || { echo "package: --box-file SRC missing: $src" >&2; exit 2; }
    BOX_FILES+=("$src=$rel")
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --scratch) SCRATCH_ROOT="$2"; shift 2 ;;
        --commit) COMMIT="$2"; shift 2 ;;
        --out) OUT_TARBALL="$2"; shift 2 ;;
        --v21|--v21-ckpt) V21="$2"; shift 2 ;;
        --v2|--v2-ckpt) V2="$2"; shift 2 ;;
        --v3|--v3-ckpt) V3="$2"; shift 2 ;;
        --init-ckpt|--v1-init) INIT_CKPT="$2"; shift 2 ;;
        --reachable) REACHABLE="$2"; shift 2 ;;
        --target-pool-v2) TARGET_POOL_V2="$2"; shift 2 ;;
        --target-pool-v3) TARGET_POOL_V3="$2"; shift 2 ;;
        --replay-arm) REPLAY_ARM="$2"; shift 2 ;;
        --usd-dir) USD_DIR="$2"; shift 2 ;;
        --jeplo-dir) JEPLO_DIR="$2"; shift 2 ;;
        --box-file) add_box_file "$2"; shift 2 ;;
        --session) SESSION="$2"; shift 2 ;;
        --s27-v5-ckpt) S27_V5="$2"; shift 2 ;;
        --s27-sep-ckpt) S27_SEP="$2"; shift 2 ;;
        --check-tree) CHECK_TREE="$2"; shift 2 ;;
        --dry-run) DRY=1; shift ;;
        -h|--help) sed -n '2,13p' "$0"; exit 0 ;;
        *) echo "package: unknown argument $1" >&2; exit 2 ;;
    esac
done

# Single copy of the package refusal check (used for --check-tree and for the staged package).
refuse_check() {
    python3 - "$1" <<'PY'
import re, sys
from pathlib import Path
pkg = Path(sys.argv[1])
FORBIDDEN_NAME = re.compile(
    r"(^\.env($|\.)|\.key$|\.pem$|\.p12$|\.pfx$|^id_(rsa|dsa|ecdsa|ed25519)"
    r"|^credentials?\.(json|yaml|yml|txt|ini)$|^\.netrc$|^\.npmrc$|^\.pypirc$)", re.IGNORECASE)
PRIVATE_KEY = re.compile(
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----"
    r"|R2_SECRET_ACCESS_KEY\s*=\s*[\"']?[A-Za-z0-9+/=]{20,}"
    r"|R2_TOKEN_VALUE\s*=\s*[\"']?[A-Za-z0-9_+/=-]{20,}")
ASSET_SUFFIX = (".usd", ".usda", ".usdc", ".usdz", ".glb", ".gltf", ".fbx", ".obj", ".blend",
                ".exr", ".hdr", ".png", ".jpg", ".jpeg", ".npy", ".npz", ".dae", ".stl")
LIMIT = 200 * 1024 * 1024
problems = []
for path in sorted(pkg.rglob("*")):
    if not path.is_file():
        continue
    rel = path.relative_to(pkg).as_posix()
    low = rel.lower()
    size = path.stat().st_size
    if FORBIDDEN_NAME.search(path.name) and path.name != ".env.example":
        problems.append(f"forbidden name: {rel}")
    if "grscenes" in low and (
        path.suffix.lower() in ASSET_SUFFIX
        or "/grscenes/" in low
        or "/scenes/" in low
        or low.startswith(("grscenes/", "data/scenes/"))
    ):
        problems.append(f"GRScenes asset file: {rel}")
    if size > LIMIT:
        problems.append(f"file over 200 MB ({size} bytes): {rel}")
    if size <= 1024 * 1024 and path.name != ".env.example" and not rel.startswith("repo/data/ref/"):
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            text = ""
        if PRIVATE_KEY.search(text):
            problems.append(f"key/secret content: {rel}")
if problems:
    print("package: refusing: " + "; ".join(problems[:20]), file=sys.stderr)
    raise SystemExit(4)
print(f"package: tree ok ({sum(1 for p in pkg.rglob('*') if p.is_file())} files)")
PY
}

if [[ -n "$CHECK_TREE" ]]; then
    refuse_check "$CHECK_TREE" || exit $?
    exit 0
fi

[[ -d "$REPO/.git" || -f "$REPO/.git" ]] || { echo "package: $REPO is not a git repo" >&2; exit 2; }
SHA="$(git -C "$REPO" rev-parse --verify "${COMMIT}^{commit}")" || {
    echo "package: cannot resolve commit $COMMIT" >&2; exit 2; }

if [[ -n "$SCRATCH_ROOT" ]]; then
    OUT_DIR="${OUT_DIR:-$SCRATCH_ROOT/queue}"
    [[ -n "$V2" || ! -f "$SCRATCH_ROOT/r2/v2/checkpoint/model_5983.pt" ]] \
        || V2="$SCRATCH_ROOT/r2/v2/checkpoint/model_5983.pt"
    [[ -n "$V21" || ! -f "$SCRATCH_ROOT/r2/s22/checkpoints/v21_model_20513.pt" ]] \
        || V21="$SCRATCH_ROOT/r2/s22/checkpoints/v21_model_20513.pt"
    REPLAY_ARM="${REPLAY_ARM:-$SCRATCH_ROOT/r2/s22/body/replay_arm.npz}"
    if [[ -z "$V3" ]]; then
        for cand in \
            "$SCRATCH_ROOT/r2/s24/checkpoints/go2_arx5_joint_body_v3_partial/checkpoint/model_7731.pt" \
            "$SCRATCH_ROOT/data/v3_partial/checkpoint/model_7731.pt"; do
            [[ -f "$cand" ]] && { V3="$cand"; break; }
        done
    fi
    if [[ -z "$S27_V5" ]]; then
        for cand in \
            "$SCRATCH_ROOT/r2/s26/box_a/checkpoints/runs/J2/train/model_8977.pt" \
            "$SCRATCH_ROOT/boxcopy/queue/runs/J2/train/model_8977.pt" \
            "$SCRATCH_ROOT/data/s26/box_a/checkpoints/runs/J2/train/model_8977.pt"; do
            [[ -f "$cand" ]] && { S27_V5="$cand"; break; }
        done
    fi
    if [[ -z "$S27_SEP" ]]; then
        for cand in \
            "$SCRATCH_ROOT/r2/s26/box_a/checkpoints/runs/J2b/train/model_1000.pt" \
            "$SCRATCH_ROOT/boxcopy/queue/runs/J2b/train/model_1000.pt" \
            "$SCRATCH_ROOT/data/s26/box_a/checkpoints/runs/J2b/train/model_1000.pt"; do
            [[ -f "$cand" ]] && { S27_SEP="$cand"; break; }
        done
    fi
    if [[ -z "$INIT_CKPT" ]]; then
        for cand in \
            "$SCRATCH_ROOT/r2/s25/checkpoints/go2_arx5_joint_body_v1_init.pt" \
            "$SCRATCH_ROOT/data/init/go2_arx5_joint_body_v1_init.pt" \
            "$SCRATCH_ROOT/r2/s22/init/go2_arx5_joint_body_v1_init/go2_arx5_joint_body_v1_init.pt" \
            "$SCRATCH_ROOT/data/go2_arx5_joint_body_v1_init.pt" \
            "$SCRATCH_ROOT/data/s25/checkpoints/go2_arx5_joint_body_v1_init.pt"; do
            [[ -f "$cand" ]] && { INIT_CKPT="$cand"; break; }
        done
    fi
fi
if [[ -z "$OUT_DIR" && -n "$OUT_TARBALL" ]]; then OUT_DIR="$(dirname "$OUT_TARBALL")"; fi
[[ -n "$OUT_DIR" ]] || {
    echo "package: pass --scratch DIR or --out TARBALL (no default output path)" >&2; exit 2; }
TARBALL="${OUT_TARBALL:-$OUT_DIR/s24_code_${SHA:0:12}.tar.gz}"
[[ "$TARBALL" == "$OUT_DIR"/* ]] || {
    echo "package: refusing to write outside $OUT_DIR (got $TARBALL)" >&2; exit 2; }

LEJEPA="$JEPLO_DIR/training/lejepa"
GO2_PARKOUR="$JEPLO_DIR/training/go2_parkour"
RSL_RL="$JEPLO_DIR/training/rsl_rl"
SCAN_NPY="$GO2_PARKOUR/go2_parkour/sensor/scan_mode/mid360.npy"

missing=0
for f in "$REACHABLE" "$TARGET_POOL_V2" "$TARGET_POOL_V3" "$REPLAY_ARM" \
         "$USD_DIR/go2_arx5.usd" "$LEJEPA/pyproject.toml" "$GO2_PARKOUR/pyproject.toml" \
         "$GO2_PARKOUR/go2_parkour" "$SCAN_NPY" "$RSL_RL" "$JEPLO_DIR/LICENSE"; do
    [[ -e "$f" ]] || { echo "package: missing asset: $f" >&2; missing=1; }
done
# v2, v2.1, v3 and init checkpoints are optional unless a path was explicitly passed.
for opt in "$V21" "$V2" "$V3" "$INIT_CKPT" "$S27_V5" "$S27_SEP"; do
    [[ -z "$opt" || -e "$opt" ]] || { echo "package: missing asset: $opt" >&2; missing=1; }
done
[[ $missing -eq 0 ]] || exit 3

if [[ $DRY -eq 1 ]]; then
    echo "[package] dry-run: commit $SHA ($COMMIT) -> $TARBALL"
    echo "[package] code: git archive (committed files only, no .git)"
    for f in ${V21:+"$V21"} ${V2:+"$V2"} ${V3:+"$V3"} ${INIT_CKPT:+"$INIT_CKPT"} \
             ${S27_V5:+"$S27_V5"} ${S27_SEP:+"$S27_SEP"} \
             "$REACHABLE" "$TARGET_POOL_V2" "$TARGET_POOL_V3" "$REPLAY_ARM" \
             "$USD_DIR" "$LEJEPA" "$GO2_PARKOUR/go2_parkour" \
             "$GO2_PARKOUR/pyproject.toml" "$SCAN_NPY" "$RSL_RL" "$JEPLO_DIR/LICENSE"; do
        if [[ -d "$f" ]]; then
            echo "[package] asset dir: $f ($(find "$f" -type f | wc -l) files)"
        else
            echo "[package] asset: $f ($(stat -c %s "$f") bytes)"
        fi
    done
    for spec in ${BOX_FILES[@]+"${BOX_FILES[@]}"}; do
        echo "[package] box file: ${spec%%=*} -> box_data/${spec#*=}"
    done
    [[ -z "$SESSION" ]] || echo "[package] session: $SESSION"
    echo "[package] refuses: .env, key files (name or private-key content), GRScenes files, any file > 200 MB"
    exit 0
fi

command -v tar >/dev/null 2>&1 || { echo "package: tar not found" >&2; exit 3; }
mkdir -p "$OUT_DIR"
STAGE="$(mktemp -d "$OUT_DIR/stage.XXXXXX")"
trap 'rm -rf "$STAGE"' EXIT
PKG="$STAGE/pkg"
JEPLO_OUT="$PKG/repo/third_party/jeplo"
mkdir -p "$PKG/repo" "$PKG/box_data/s24/checkpoints" "$PKG/box_data/s24/body" \
    "$PKG/box_data/s24/checkpoints/go2_arx5_joint_body_v3_partial/checkpoint" \
    "$PKG/box_data/s25/checkpoints" \
    "$PKG/box_data/s26/box_a/checkpoints/runs/J2/train" \
    "$PKG/box_data/s26/box_a/checkpoints/runs/J2b/train" \
    "$JEPLO_OUT/training/lejepa" "$JEPLO_OUT/training/go2_parkour/go2_parkour" \
    "$JEPLO_OUT/training/rsl_rl" "$PKG/repo/data/assets/go2_arx5" \
    "$PKG/repo/outputs/arm_aware_v2/reachable_pose_set" \
    "$PKG/repo/outputs/whole_body_v2" "$PKG/repo/outputs/whole_body_v3"

git -C "$REPO" archive --format=tar "$SHA" | tar -x -C "$PKG/repo"
# Runtime assets git does not hold (mirrors what package_code.sh ships for the plugin).
copy_clean() {  # copy_clean SRC DEST
    tar -C "$1" --exclude=__pycache__ --exclude='*.pyc' -cf - . | tar -C "$2" -xf -
}
copy_clean "$LEJEPA" "$JEPLO_OUT/training/lejepa"
copy_clean "$GO2_PARKOUR/go2_parkour" "$JEPLO_OUT/training/go2_parkour/go2_parkour"
cp -f "$GO2_PARKOUR/pyproject.toml" "$JEPLO_OUT/training/go2_parkour/pyproject.toml"
copy_clean "$RSL_RL" "$JEPLO_OUT/training/rsl_rl"
for notice in LICENSE DISCLAIMER README.md; do
    [[ -f "$JEPLO_DIR/$notice" ]] && cp -f "$JEPLO_DIR/$notice" "$JEPLO_OUT/$notice"
done
copy_clean "$USD_DIR" "$PKG/repo/data/assets/go2_arx5"
cp -f "$REACHABLE" "$PKG/repo/outputs/arm_aware_v2/reachable_pose_set/reachable_pose_set.npz"
cp -f "$TARGET_POOL_V2" "$PKG/repo/outputs/whole_body_v2/target_pool.npz"
cp -f "$TARGET_POOL_V3" "$PKG/repo/outputs/whole_body_v3/target_pool.npz"
if [[ -n "$V21" ]]; then
    cp -f "$V21" "$PKG/box_data/s24/checkpoints/v21_model_20513.pt"
fi
if [[ -n "$V2" ]]; then
    cp -f "$V2" "$PKG/box_data/s24/checkpoints/model_5983.pt"
fi
if [[ -n "$V3" ]]; then
    cp -f "$V3" "$PKG/box_data/s24/checkpoints/go2_arx5_joint_body_v3_partial/checkpoint/model_7731.pt"
fi
if [[ -n "$INIT_CKPT" ]]; then
    cp -f "$INIT_CKPT" "$PKG/box_data/s25/checkpoints/go2_arx5_joint_body_v1_init.pt"
fi
if [[ -n "$S27_V5" ]]; then
    cp -f "$S27_V5" "$PKG/box_data/s26/box_a/checkpoints/runs/J2/train/model_8977.pt"
fi
if [[ -n "$S27_SEP" ]]; then
    cp -f "$S27_SEP" "$PKG/box_data/s26/box_a/checkpoints/runs/J2b/train/model_1000.pt"
fi
cp -f "$REPLAY_ARM" "$PKG/box_data/s24/body/replay_arm.npz"
for spec in ${BOX_FILES[@]+"${BOX_FILES[@]}"}; do
    src="${spec%%=*}"; rel="${spec#*=}"
    dest="$PKG/box_data/$rel"
    [[ ! -e "$dest" ]] || { echo "package: duplicate box_data/$rel (box-file vs existing file)" >&2; exit 2; }
    mkdir -p "$(dirname "$dest")"
    cp -f "$src" "$dest"
done

refuse_check "$PKG" || exit $?

if [[ "$SESSION" == "s26" ]]; then
    python3 - "$PKG" "$REPO" <<'PY'
import importlib.util
import re
import sys
from pathlib import Path
pkg, repo = Path(sys.argv[1]), Path(sys.argv[2])
spec = importlib.util.spec_from_file_location("_s26_rules", repo / "scripts/box/s26_rules.py")
rules = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rules)
queue_text = (repo / "scripts/box/queue_s26.yaml").read_text(encoding="utf-8")
required = set(re.findall(r"data:([^\s\"']+)", queue_text))
required.update(rules.S26_REQUIRED_DATA_FILES)
missing = sorted(rel for rel in required if not (pkg / "box_data" / rel).is_file())
if missing:
    print("package: session s26 missing required box_data files: " + ", ".join(missing),
          file=sys.stderr)
    raise SystemExit(3)
print(f"package: session s26 required data files present ({len(required)})")
PY
fi

if [[ "$SESSION" == "s27" ]]; then
    python3 - "$PKG" "$REPO" <<'PY'
import importlib.util, sys
from pathlib import Path
pkg, repo = Path(sys.argv[1]), Path(sys.argv[2])
spec = importlib.util.spec_from_file_location("_s26_rules", repo / "scripts/box/s26_rules.py")
rules = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rules)
required = set(rules.S26_REQUIRED_DATA_FILES)
required.update({
    "s26/box_a/checkpoints/runs/J2/train/model_8977.pt",
    "s26/box_a/checkpoints/runs/J2b/train/model_1000.pt",
})
missing = sorted(rel for rel in required if not (pkg / "box_data" / rel).is_file())
for usd in ("go2_arx5.usd", "go2_arx5_fingers.usd"):
    if not (pkg / "repo/data/assets/go2_arx5" / usd).is_file():
        missing.append(f"repo/data/assets/go2_arx5/{usd}")
if missing:
    print("package: session s27 missing required files: " + ", ".join(missing), file=sys.stderr)
    raise SystemExit(3)
print(f"package: session s27 required files present ({len(required) + 2})")
PY
fi

python3 - "$PKG" "$SHA" "$COMMIT" <<'PY'
import hashlib, json, sys
from pathlib import Path
pkg, sha, ref = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
files = []
for path in sorted(pkg.rglob("*")):
    if not path.is_file():
        continue
    rel = path.relative_to(pkg).as_posix()
    if rel == "manifest.json":
        continue
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    files.append({"path": rel, "size": path.stat().st_size, "sha256": h.hexdigest()})
manifest = {
    "schema": "cerberus.s24.code_package/1",
    "commit": sha,
    "requested_ref": ref,
    "files": files,
    "box_unpack": "scripts/box/provision.sh --commit <sha>",
    "layout": {
        "repo/": "git archive of the commit (no .git, no uncommitted files; includes policy_camera.yaml)",
        "box_data/s24/checkpoints/": "v2 model_5983.pt, v2.1 and v3 checkpoint (go2_arx5_joint_body_v3_partial/checkpoint/model_7731.pt)",
        "box_data/s24/body/": "replay_arm.npz",
        "box_data/s25/checkpoints/": "go2_arx5_joint_body_v1_init.pt (J8 separate-body init when provided)",
        "box_data/<path>": "files added with --box-file (or the --*-ckpt flags), each with size and sha256",
        "repo/third_party/jeplo/": "lejepa, go2_parkour + mid360.npy, rsl_rl, JEPLO LICENSE/README/DISCLAIMER",
        "repo/data/assets/go2_arx5/": "go2_arx5 USD/URDF assets",
        "repo/outputs/arm_aware_v2/reachable_pose_set/": "reachable_pose_set.npz",
        "repo/outputs/whole_body_v2/": "target_pool.npz",
        "repo/outputs/whole_body_v3/": "target_pool.npz",
    },
    "never_includes": [".env", "any key", "GRScenes asset files", "any file over 200 MB"],
}
(pkg / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n",
                                   encoding="utf-8")
print(f"[package] manifest: {len(files)} files, {sum(f['size'] for f in files)} bytes")
PY

tar -C "$PKG" -czf "$TARBALL" .
SHA256="$(sha256sum "$TARBALL" | cut -d' ' -f1)"
SIZE="$(stat -c %s "$TARBALL")"
echo "[package] built $TARBALL ($SIZE bytes, sha256 $SHA256)"
python3 - "$TARBALL" <<'PY'
import json, tarfile, sys
from pathlib import Path
tar = Path(sys.argv[1])
with tarfile.open(tar) as tf:
    members = {m.name.lstrip("./"): m for m in tf.getmembers() if m.isfile()}
    assert "manifest.json" in members, "manifest missing"
    manifest = json.load(tf.extractfile(members["manifest.json"]))
    names = set(members)
for entry in manifest["files"]:
    assert entry["path"] in names, f"manifest path missing: {entry['path']}"
    print(f"{entry['size']:>12}  {entry['sha256'][:16]}  {entry['path']}")
print(f"[package] verified {len(manifest['files'])} manifest entries")
PY
