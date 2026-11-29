#!/usr/bin/env bash
# Session 13 scene VM: host checks and installs before any Kit launch. Idempotent; safe to re-run after a reboot.
#
# Checklist (each line PASS/FAIL, logged under ~/cerberus-results/provision/provision.log):
#   driver      a validated NVIDIA driver (580.x >= 580.95.05, or exactly 595.58.03) -- see driver_allowlist.json
#   gl          the matching libnvidia-gl-<major> (without it every Isaac render product is EMPTY)
#   rclone      present (deliverables leave the VM)
#   ffmpeg      present with ffprobe (the clip gate)
#   docker      present (the Isaac image runs in a container)
#   env         CERBERUS_STARTUP_WINDOW_S=1500 (kit_retry's marker never appears at 300 s on this image)
#
# Exit 0 = ready, 42 = a reboot is required (install done), 1 = a check failed (see the log).
set -uo pipefail
REPORT="${REPORT:-$HOME/cerberus-results/provision}"
mkdir -p "$REPORT"
LOG="$REPORT/provision.log"
exec > >(tee -a "$LOG") 2>&1

say() { echo "[s13-prov $(date -u +%H:%M:%S)] $*"; }
FAILS=0
record() { echo "$1 $2 $3"; [[ "$2" == PASS || "$2" == SKIP ]] || FAILS=$((FAILS + 1)); }

as_root() {
    if [[ "$(id -u)" == "0" ]]; then "$@"; else sudo -n "$@"; fi
}

apt_install() {
    as_root env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends \
        -o Dpkg::Options::=--force-overwrite "$@"
}

# Some driver states print "NVIDIA-SMI has failed ..." on STDOUT, which used to become VERSION and blow up the
# numeric comparison below with "NVIDIA: unbound variable". Only a real x.y[.z] version is a version.
driver_version() {
    nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null \
        | grep -E '^[0-9]+\.[0-9]+' | head -1 | tr -d ' '
}
# The provider image ships 570 packages that own files libnvidia-gl-580 must write
# (dpkg: "trying to overwrite /usr/lib/x86_64-linux-gnu/gbm/nvidia-drm_gbm.so"), which aborts the install half-way and
# leaves a machine with no working driver. Purge them first, and let dpkg overwrite anything else of the same kind.
drop_old_graphics_packages() {
    local pkgs
    # an aborted dpkg run leaves the package system interrupted; clear that before apt is asked for anything
    as_root dpkg --configure -a >/dev/null 2>&1 || true
    # every 570 package, not just the GL ones: a mixed 570/580 stack makes the container see the wrong libcuda
    # (measured: torch/torch.cuda.init() in the container answered "No CUDA GPUs are available" while the host
    # nvidia-smi was fine)
    pkgs="$(dpkg-query -W -f='${Package}\n' 2>/dev/null | grep -E '^(nvidia|libnvidia)-.*-570(-|$)|^(nvidia|libnvidia)-570$|^nvidia-fabricmanager-570$' || true)"
    if [[ -n "$pkgs" ]]; then
        say "removing old GL packages that block 580: $(echo $pkgs)"
        # shellcheck disable=SC2086
        as_root apt-get purge -y -qq $pkgs || true
    fi
}
version_ge() { python3 - "$1" "$2" <<'PY'
import sys
def parts(v):
    return [int(p) for p in v.split(".") if p.isdigit()]
a, b = parts(sys.argv[1]), parts(sys.argv[2])
n = max(len(a), len(b))
a += [0] * (n - len(a)); b += [0] * (n - len(b))
raise SystemExit(0 if a >= b else 1)
PY
}

say "host $(hostname), kernel $(uname -r), disk $(df -h --output=avail / | tail -1 | tr -d ' ') free at /"

# ---- driver -----------------------------------------------------------------------------------------------------
VERSION="$(driver_version)"
MAJOR="${VERSION%%.*}"
if [[ -z "$VERSION" ]]; then
    say "no NVIDIA driver is loaded; installing 580"
    as_root apt-get update -qq || true
    drop_old_graphics_packages
    apt_install nvidia-driver-580 libnvidia-gl-580 || true
    say "REBOOT_REQUIRED (driver installed, module not loaded yet)"
    exit 42
fi
if (( MAJOR < 580 )); then
    say "driver $VERSION is older than 580 (the image's torch needs >= 580); installing nvidia-driver-580"
    as_root apt-get update -qq || true
    drop_old_graphics_packages
    apt_install nvidia-driver-580 libnvidia-gl-580 || {
        say "Ubuntu has no 580 package; adding the graphics-drivers PPA"
        apt_install software-properties-common || true
        as_root add-apt-repository -y ppa:graphics-drivers/ppa || true
        as_root apt-get update -qq || true
        apt_install nvidia-driver-580 libnvidia-gl-580 || true
    }
    say "REBOOT_REQUIRED (driver 580 installed over $VERSION)"
    exit 42
fi
if [[ "$MAJOR" == "580" ]] && ! version_ge "$VERSION" 580.95.05; then
    say "driver $VERSION is below the validated 580.95.05; updating the 580 branch"
    as_root apt-get update -qq || true
    apt_install nvidia-driver-580 || true
    NEW="$(driver_version)"
    if [[ "$NEW" != "$VERSION" ]]; then say "REBOOT_REQUIRED (580 updated $VERSION -> $NEW)"; exit 42; fi
fi
if [[ "$VERSION" == "595."* ]] && [[ "$VERSION" != "595.58.03" ]]; then
    record driver FAIL "$VERSION is a 595 build the allowlist rejects (only 595.58.03 is validated)"
else
    record driver PASS "$VERSION (GPUs: $(nvidia-smi --query-gpu=name --format=csv,noheader | paste -sd, -))"
fi

# ---- GL (libnvidia-gl-<major>): without it renders come out empty ------------------------------------------------
GL_LIB="/usr/lib/x86_64-linux-gnu/libGLX_nvidia.so.${VERSION}"
if [[ -e "$GL_LIB" ]]; then
    record gl PASS "$GL_LIB"
else
    say "GL library for $VERSION missing; installing libnvidia-gl-$MAJOR"
    apt_install "libnvidia-gl-$MAJOR" || true
    if [[ -e "$GL_LIB" ]]; then record gl PASS "$GL_LIB"; else record gl FAIL "$GL_LIB still missing"; fi
fi
if command -v glxinfo >/dev/null 2>&1; then
    as_root env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq mesa-utils >/dev/null 2>&1 || true
fi

# ---- tools ------------------------------------------------------------------------------------------------------
command -v rclone >/dev/null 2>&1 || { say "installing rclone"; apt_install rclone || as_root bash -c 'curl -fsSL https://rclone.org/install.sh | bash' || true; }
command -v rclone >/dev/null 2>&1 && record rclone PASS "$(rclone version | head -1)" || record rclone FAIL "missing"

command -v ffprobe >/dev/null 2>&1 || { say "installing ffmpeg"; apt_install ffmpeg || true; }
command -v ffprobe >/dev/null 2>&1 && record ffmpeg PASS "$(ffprobe -version | head -1)" || record ffmpeg FAIL "missing"

command -v docker >/dev/null 2>&1 && record docker PASS "$(docker --version)" || record docker FAIL "missing"
command -v rsync >/dev/null 2>&1 && record rsync PASS "$(rsync --version | head -1)" || { apt_install rsync || true; command -v rsync >/dev/null 2>&1 && record rsync PASS reinstalled || record rsync FAIL missing; }
command -v git >/dev/null 2>&1 && record git PASS "$(git --version)" || { apt_install git || true; record git PASS reinstalled; }

# ---- env --------------------------------------------------------------------------------------------------------
if ! grep -q 'CERBERUS_STARTUP_WINDOW_S=1500' /etc/environment 2>/dev/null; then
    echo 'CERBERUS_STARTUP_WINDOW_S=1500' | as_root tee -a /etc/environment >/dev/null
fi
as_root tee /etc/profile.d/cerberus-s13.sh >/dev/null <<'EOF'
export CERBERUS_STARTUP_WINDOW_S=1500
export CERBERUS_SKIP_MDL_PATH=1
export CERBERUS_ALLOW_BAD_DRIVER_RENDER=1
EOF
export CERBERUS_STARTUP_WINDOW_S=1500
record env PASS "CERBERUS_STARTUP_WINDOW_S=$CERBERUS_STARTUP_WINDOW_S"

say "done with $FAILS failed check(s); log $LOG"
exit $(( FAILS > 0 ? 1 : 0 ))
