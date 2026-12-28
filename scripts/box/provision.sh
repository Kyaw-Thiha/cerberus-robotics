#!/usr/bin/env bash
# Provision a fresh GPU box and start the queue detached (idempotent; safe to re-run after reboot):
# NVIDIA 580 driver, rclone, ffmpeg, docker image, rclone config and the checked package, then the queue.
# Exit 0 = ready and queue started (or already running), 42 = reboot required, 1 = failed check.
#
# S24 legacy: pass --queue scripts/box/queue_s24.yaml --r2-prefix s24/box_a for the old S24 queue
# (S24 uses s24/code/<commit>/code.tar.gz and outputs/s24_status/queue).
# Usage: provision.sh --commit <full-sha> [--session s25|s26|s27] [--box-created ISO]
#                     [--work-dir DIR] [--data-dir DIR] [--repo-dir DIR] [--r2-prefix PREFIX]
#                     [--queue FILE] [--package-remote REMOTE] [--dry-run] [--no-start]
# --session s26 sets package s26/code/<commit>/code.tar.gz, queue scripts/box/queue_s26.yaml,
# work dir outputs/s26_status/queue and R2 prefix s26/box_a. Explicit flags override.
# --session s27 sets package s27/code/<commit>/code.tar.gz, queue scripts/box/queue_s27.yaml,
# work dir outputs/s27_status/queue and R2 prefix s27/box_a; --no-start stops before the queue.
set -uo pipefail

COMMIT=""
BOX_CREATED="${BOX_CREATED:-}"
HOST_DATA="${CERBERUS_HOST_DATA:-$HOME/cerberus-data}"
REPO_DIR="${CERBERUS_HOST_REPO:-$HOME/cerberus-robotics}"
SESSION="s25"
WORK_DIR=""
R2_PREFIX=""
QUEUE_FILE=""
PACKAGE_REMOTE=""
DRY=0
NO_START=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --commit) COMMIT="$2"; shift 2 ;;
        --session) SESSION="$2"; shift 2 ;;
        --box-created) BOX_CREATED="$2"; shift 2 ;;
        --work-dir) WORK_DIR="$2"; shift 2 ;;
        --data-dir) HOST_DATA="$2"; shift 2 ;;
        --repo-dir) REPO_DIR="$2"; shift 2 ;;
        --r2-prefix) R2_PREFIX="$2"; shift 2 ;;
        --queue) QUEUE_FILE="$2"; shift 2 ;;
        --package-remote|--package) PACKAGE_REMOTE="$2"; shift 2 ;;
        --dry-run) DRY=1; shift ;;
        --no-start) NO_START=1; shift ;;
        -h|--help) sed -n '2,11p' "$0"; exit 0 ;;
        *) echo "provision: unknown argument $1" >&2; exit 2 ;;
    esac
done
[[ -n "$COMMIT" ]] || { echo "provision: --commit <full-sha> is required" >&2; exit 2; }
[[ "$COMMIT" =~ ^[0-9a-f]{40}$ ]] || { echo "provision: --commit must be a full 40-char sha" >&2; exit 2; }
case "$SESSION" in
    s25)
        R2_PREFIX="${R2_PREFIX:-s25/box_a}"
        WORK_DIR="${WORK_DIR:-$REPO_DIR/outputs/s25_status/queue}"
        QUEUE_FILE="${QUEUE_FILE:-$REPO_DIR/scripts/box/queue_s25.yaml}"
        PACKAGE_REMOTE="${PACKAGE_REMOTE:-s25/code/$COMMIT/code.tar.gz}"
        ;;
    s26)
        R2_PREFIX="${R2_PREFIX:-s26/box_a}"
        WORK_DIR="${WORK_DIR:-$REPO_DIR/outputs/s26_status/queue}"
        QUEUE_FILE="${QUEUE_FILE:-$REPO_DIR/scripts/box/queue_s26.yaml}"
        PACKAGE_REMOTE="${PACKAGE_REMOTE:-s26/code/$COMMIT/code.tar.gz}"
        ;;
    s27)
        R2_PREFIX="${R2_PREFIX:-s27/box_a}"
        WORK_DIR="${WORK_DIR:-$REPO_DIR/outputs/s27_status/queue}"
        QUEUE_FILE="${QUEUE_FILE:-$REPO_DIR/scripts/box/queue_s27.yaml}"
        PACKAGE_REMOTE="${PACKAGE_REMOTE:-s27/code/$COMMIT/code.tar.gz}"
        ;;
    *)
        echo "provision: unknown session $SESSION (known: s25, s26, s27)" >&2; exit 2 ;;
esac
STATE_DIR="$WORK_DIR/state"
REBOOT_MARKER="$STATE_DIR/reboot_required"
R2_CONFIG="${S25_R2_CONFIG:-${S24_R2_CONFIG:-$HOME/.config/cerberus/rclone.conf}}"
IMAGE="${CERBERUS_IMAGE:-kevinkyawthiha/cerberus-remote-v6:v6-ga}"
R2_BUCKET_ENV="${R2_BUCKET:-}"
REMOTE_NAME="cerberus_s25"

say() { echo "[s25-prov $(date -u +%H:%M:%S)] $*"; }
FAILS=0
record() { echo "$1 $2 $3"; [[ "$2" == PASS || "$2" == SKIP ]] || FAILS=$((FAILS + 1)); }
as_root() { if [[ "$(id -u)" == "0" ]]; then "$@"; else sudo -n "$@"; fi; }
apt_install() {
    as_root env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends -o Dpkg::Options::=--force-overwrite "$@"
}
driver_version() {
    nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | grep -E '^[0-9]+\.[0-9]+' | head -1 | tr -d ' '
}

if [[ $DRY -eq 1 ]]; then
    echo "[provision] dry-run session=$SESSION commit=$COMMIT box_created=${BOX_CREATED:-<now>} repo=$REPO_DIR data=$HOST_DATA work=$WORK_DIR"
    echo "[provision] driver 580 packages, reboot marker $REBOOT_MARKER, rclone, ffmpeg, docker pull $IMAGE"
    echo "[provision] R2 config $R2_CONFIG mode 600 outside repo, queue $QUEUE_FILE, r2 prefix $R2_PREFIX"
    echo "[provision] package rclone copyto $PACKAGE_REMOTE (sha256 checked)"
    echo "[provision] package unpack -> $REPO_DIR + $HOST_DATA/<every box_data dir> (s24, s25 and session files)"
    if [[ $NO_START -eq 1 ]]; then
        echo "[provision] --no-start: queue $QUEUE_FILE prepared, queue runner not started"
    else
        echo "[provision] start queue detached: python3 scripts/box/queue_runner.py --queue $QUEUE_FILE --work-dir $WORK_DIR --box-created ${BOX_CREATED:-<now>} --r2-prefix $R2_PREFIX"
    fi
    exit 0
fi

# Ubuntu's automatic updates restart services (NVIDIA daemon, Docker) under a running job.
as_root systemctl disable --now apt-daily.timer apt-daily-upgrade.timer unattended-upgrades >/dev/null 2>&1 || true
# Wait for update jobs already running before any apt work; stop unattended-upgrade politely.
for _ in $(seq 1 60); do
    pgrep -f '/usr/bin/unattended-upgrade$|/usr/lib/apt/apt.systemd.daily|/usr/bin/apt-get|/usr/bin/dpkg' >/dev/null || break
    as_root pkill -TERM -x unattended-upgr >/dev/null 2>&1 || true
    sleep 3
done

# The runner requires the shader cache folder; it is empty on a fresh box.
mkdir -p "$STATE_DIR" "$REPO_DIR" "$HOST_DATA/cache/shader"

# ---- driver 580 + matching GL; write a reboot marker and exit 42 when a reboot is needed -------
VERSION="$(driver_version)"
MAJOR="${VERSION%%.*}"
drop_old_pkgs() {
    as_root dpkg --configure -a >/dev/null 2>&1 || true
    local pkgs
    pkgs="$(dpkg-query -W -f='${Package}\n' 2>/dev/null | grep -E '^(nvidia|libnvidia)-.*-570(-|$)|^(nvidia|libnvidia)-570$|^nvidia-fabricmanager-570$' || true)"
    if [[ -n "$pkgs" ]]; then
        say "purging old 570 graphics packages: $(echo $pkgs)"
        # shellcheck disable=SC2086
        as_root apt-get purge -y -qq $pkgs || true
    fi
}
if [[ -z "$VERSION" ]]; then
    say "no NVIDIA driver loaded; installing 580 packages"
    as_root apt-get update -qq || true
    drop_old_pkgs
    apt_install nvidia-driver-580 libnvidia-gl-580 || true
    date -u +%FT%TZ >"$REBOOT_MARKER"
    say "REBOOT_REQUIRED (marker $REBOOT_MARKER)"
    exit 42
fi
if (( MAJOR < 580 )); then
    say "driver $VERSION older than 580; installing nvidia-driver-580"
    as_root apt-get update -qq || true
    drop_old_pkgs
    apt_install nvidia-driver-580 libnvidia-gl-580 || {
        apt_install software-properties-common || true
        as_root add-apt-repository -y ppa:graphics-drivers/ppa || true
        as_root apt-get update -qq || true
        apt_install nvidia-driver-580 libnvidia-gl-580 || true
    }
    date -u +%FT%TZ >"$REBOOT_MARKER"
    say "REBOOT_REQUIRED (driver 580 installed over $VERSION)"
    exit 42
fi
GL_LIB="/usr/lib/x86_64-linux-gnu/libGLX_nvidia.so.${VERSION}"
if [[ ! -e "$GL_LIB" ]]; then
    say "installing libnvidia-gl-$MAJOR"
    apt_install "libnvidia-gl-$MAJOR" || true
fi
rm -f "$REBOOT_MARKER"
record driver PASS "$VERSION"

# ---- rclone, ffmpeg, docker --------------------------------------------------------------------
command -v rclone >/dev/null 2>&1 || { say "installing rclone from apt"; as_root apt-get update -qq || true; apt_install rclone || true; }
command -v rclone >/dev/null 2>&1 && record rclone PASS "$(rclone version | head -1)" || record rclone FAIL missing
# Host scripts (variant lists, camera check) need these outside the container.
python3 -c "import numpy, h5py, yaml, PIL" >/dev/null 2>&1 || apt_install python3-numpy python3-h5py python3-yaml python3-pil || true
command -v ffmpeg >/dev/null 2>&1 || { say "installing ffmpeg"; apt_install ffmpeg || true; }
command -v ffmpeg >/dev/null 2>&1 && record ffmpeg PASS "$(ffmpeg -version | head -1)" || record ffmpeg FAIL missing
command -v docker >/dev/null 2>&1 && record docker PASS "$(docker --version)" || record docker FAIL missing

for var in R2_ACCOUNT_ID R2_ACCESS_KEY_ID R2_SECRET_ACCESS_KEY R2_BUCKET; do
    [[ -n "${!var:-}" ]] || { echo "provision: missing environment variable $var (never reads .env)" >&2; exit 2; }
done
R2_BUCKET_ENV="${R2_BUCKET}"

mkdir -p "$(dirname "$R2_CONFIG")"
umask 077
python3 - "$R2_CONFIG" <<'PY'
import os, sys
from pathlib import Path
path = Path(sys.argv[1])
path.parent.mkdir(parents=True, exist_ok=True)
content = (
    "[cerberus_s25]\n"
    "type = s3\n"
    "provider = Cloudflare\n"
    f"access_key_id = {os.environ['R2_ACCESS_KEY_ID']}\n"
    f"secret_access_key = {os.environ['R2_SECRET_ACCESS_KEY']}\n"
    f"endpoint = https://{os.environ['R2_ACCOUNT_ID']}.r2.cloudflarestorage.com\n"
    "acl = private\n"
    "no_check_bucket = true\n"
)
path.write_text(content, encoding="utf-8")
os.chmod(path, 0o600)
PY
chmod 600 "$R2_CONFIG"
[[ "$(stat -c %a "$R2_CONFIG")" == "600" ]] && record r2_config PASS "mode 600 $R2_CONFIG" || record r2_config FAIL "mode not 600"

# ---- docker image -------------------------------------------------------------------------------
if docker image inspect "$IMAGE" >/dev/null 2>&1; then
    record docker_image SKIP "present $IMAGE"
else
    say "pulling $IMAGE"
    docker pull "$IMAGE" && record docker_image PASS "$IMAGE" || record docker_image FAIL "pull failed"
fi

# ---- package download + sha256/manifest check --------------------------------------------------
TMP="$(mktemp -d "${TMPDIR:-/tmp}/s25-package.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT
REMOTE="${REMOTE_NAME}:${R2_BUCKET_ENV}"
say "downloading $PACKAGE_REMOTE"
if rclone --config "$R2_CONFIG" copyto "$REMOTE/$PACKAGE_REMOTE" "$TMP/code.tar.gz" >/dev/null 2>&1; then
    mkdir -p "$TMP/unpack"
    if tar -xzf "$TMP/code.tar.gz" -C "$TMP/unpack"; then
        if python3 - "$TMP/unpack" "$COMMIT" <<'PY'
import hashlib, json, re, sys
from pathlib import Path
pkg, commit = Path(sys.argv[1]), sys.argv[2]
manifest = json.loads((pkg / "manifest.json").read_text(encoding="utf-8"))
assert manifest.get("commit") == commit, f"manifest commit {manifest.get('commit')} != {commit}"
for entry in manifest["files"]:
    path = pkg / entry["path"]
    assert path.is_file(), f"missing {entry['path']}"
    assert path.stat().st_size == entry["size"], f"size mismatch {entry['path']}"
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    assert h.hexdigest() == entry["sha256"], f"sha256 mismatch {entry['path']}"
for path in pkg.rglob("*"):
    if path.is_file() and path.name != ".env.example" and (path.name == ".env" or path.name.startswith(".env.")
                           or re.search(r"\.(key|pem)$", path.name, re.I)):
        raise SystemExit(f"forbidden file in package: {path}")
print(f"[provision] package verified: {len(manifest['files'])} files")
PY
        then
            record package PASS "commit $COMMIT"
        else
            record package FAIL "manifest check failed"
            rm -rf "$TMP/unpack"
        fi
    else
        record package FAIL "cannot extract"
    fi
else
    record package FAIL "download failed for $PACKAGE_REMOTE"
fi

if [[ -d "$TMP/unpack/repo" ]]; then
    mkdir -p "$REPO_DIR"
    if command -v rsync >/dev/null 2>&1; then
        rsync -a --delete --exclude .git --exclude outputs --exclude .pixi "$TMP/unpack/repo/" "$REPO_DIR/"
        # rsync --delete excludes outputs; the package carries the pose set inside the repo tree.
        if [[ -d "$TMP/unpack/repo/outputs" ]]; then
            mkdir -p "$REPO_DIR/outputs"
            cp -a "$TMP/unpack/repo/outputs/." "$REPO_DIR/outputs/"
        fi
    else
        tar -C "$TMP/unpack/repo" -cf - . | tar -C "$REPO_DIR" -xf -
    fi
    say "code unpacked -> $REPO_DIR"
fi
if [[ -d "$TMP/unpack/box_data" ]]; then
    for box_dir in "$TMP/unpack/box_data"/*; do
        [[ -d "$box_dir" ]] || continue
        name="$(basename "$box_dir")"
        mkdir -p "$HOST_DATA/$name"
        cp -a "$box_dir/." "$HOST_DATA/$name/"
        say "assets unpacked -> $HOST_DATA/$name"
    done
fi
if [[ -d "$HOST_DATA/s24/assets/go2_arx5" ]]; then
    mkdir -p "$REPO_DIR/data/assets/go2_arx5"
    cp -a "$HOST_DATA/s24/assets/go2_arx5/." "$REPO_DIR/data/assets/go2_arx5/"
fi

[[ $FAILS -eq 0 ]] || { say "provision failed $FAILS check(s)"; exit 1; }
[[ $NO_START -eq 1 ]] && { say "provision ready (--no-start)"; exit 0; }

# ---- start the queue detached (survives ssh loss); idempotent --------------------------------
mkdir -p "$WORK_DIR" "$STATE_DIR"
if [[ -z "$BOX_CREATED" ]]; then
    if [[ -s "$STATE_DIR/box_created" ]]; then BOX_CREATED="$(cat "$STATE_DIR/box_created")"
    else BOX_CREATED="$(date -u +%Y-%m-%dT%H:%M:%SZ)"; fi
fi
printf '%s\n' "$BOX_CREATED" >"$STATE_DIR/box_created"
PID_FILE="$STATE_DIR/queue_runner.pid"
if [[ -s "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
    say "queue runner already running (pid $(cat "$PID_FILE"))"
else
    if [[ -s "$PID_FILE" ]]; then
        LOCK_PID="$(cat "$WORK_DIR/queue_runner.lock" 2>/dev/null || true)"
        if [[ -n "$LOCK_PID" ]] && kill -0 "$LOCK_PID" 2>/dev/null; then
            say "queue lock held by live pid $LOCK_PID"
            exit 0
        fi
    fi
    LOG="$WORK_DIR/logs/queue_runner.log"
    mkdir -p "$(dirname "$LOG")"
    # R2_* stay in the inherited environment only; nothing secret is placed on a command line.
    export CERBERUS_GO2_ARX5_USD="${CERBERUS_GO2_ARX5_USD:-$REPO_DIR/data/assets/go2_arx5/go2_arx5_fingers.usd}"
    nohup setsid python3 "$REPO_DIR/scripts/box/queue_runner.py" \
        --queue "$QUEUE_FILE" \
        --work-dir "$WORK_DIR" --box-created "$BOX_CREATED" --r2-prefix "$R2_PREFIX" \
        --docker-bin docker --ps-bin ps --nvidia-smi nvidia-smi \
        >>"$LOG" 2>&1 </dev/null &
    echo $! >"$PID_FILE"
    say "queue runner started detached pid $(cat "$PID_FILE") log $LOG"
fi
exit 0
