#!/usr/bin/env bash
# LAST-RESORT FALLBACK ONLY: build the authors' pinned JEPLO environment from one command on a GPU box.
#
# Primary route is the Isaac Lab 3.0 port (Sim 6.2 / Python 3.12 / rsl-rl 5.5.1). Use this only if that
# route is blocked and the authors' original stack is needed (Python 3.11, Isaac Lab 2.3.2.post1 with
# Isaac Sim 5.1, torch 2.7.0 + torchvision 0.22.0). Pins are copied verbatim from
# scripts/host/s12b_jeplo_env.sh and third_party/jeplo/README.md.
#
# Idempotent: an existing venv that imports isaaclab + go2_parkour.tasks + rsl_rl + lejepa + torch is left
# alone. Self-wraps in a 60-minute time box (`timeout 3600`).
#
# Usage (inside the GPU container, same container contract as s12b):
#   CERBERUS_GPUS=device=1 bash scripts/host/vm_container.sh 'bash scripts/host/jeplo_pinned_env_build.sh'
# Overrides: JEPLO_VENV, JEPLO_PY_INSTALL, JEPLO_TRAINING, JEPLO_BOOTSTRAP_PY, JEPLO_BUILD_LOG.
# NEVER run this on the CPU laptop (Isaac Sim / GPU required).
set -uo pipefail

# 60-minute time box for the whole build; exit code 124 means it was killed by the time limit.
if [[ "${JEPLO_PINNED_INNER:-0}" != "1" ]]; then
    export JEPLO_PINNED_INNER=1
    exec timeout 3600 bash "$0" "$@"
fi

VENV="${JEPLO_VENV:-/workspace/cerberus-data/venv-jeplo}"
PYPATH="${JEPLO_PY_INSTALL:-/workspace/cerberus-data/uv-python}"
TRAINING="${JEPLO_TRAINING:-/workspace/cerberus/third_party/jeplo/training}"
BOOTSTRAP_PY="${JEPLO_BOOTSTRAP_PY:-/workspace/isaaclab/_isaac_sim/python.sh}"
LOG="${JEPLO_BUILD_LOG:-/workspace/cerberus-data/jeplo_pinned_env_build.log}"
START_EPOCH="$(date +%s)"

mkdir -p "$(dirname "$LOG")" || exit 1
touch "$LOG" || exit 1
say() { printf '[jeplo-pinned-env %s] %s\n' "$(date -u +%H:%M:%S)" "$*" | tee -a "$LOG"; }
log_sizes() {
    local label="$1"
    {
        echo "[jeplo-pinned-env $label] venv=$(du -sh "$VENV" 2>/dev/null | cut -f1 || echo absent)" \
             "pip_cache=$(du -sh "${PIP_CACHE_DIR:-$HOME/.cache/pip}" 2>/dev/null | cut -f1 || echo absent)"
    } | tee -a "$LOG"
}

# The isaacsim pip package prompts for the Omniverse EULA on first use and dies on EOF in a non-tty job.
export OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y
export PYTHONUNBUFFERED=1
PIP=("$VENV/bin/python" -m pip install --no-input --progress-bar off)

# Idempotent fast path: a venv that already imports the pinned stack is left alone.
if [[ -x "$VENV/bin/python" ]] && "$VENV/bin/python" -c \
    "import isaaclab, go2_parkour.tasks, rsl_rl, lejepa, torch, torchvision" >/dev/null 2>&1; then
    say "venv already imports isaaclab + go2_parkour.tasks + rsl_rl + lejepa + torch + torchvision; nothing to do"
    exit 0
fi

say "starting pinned JEPLO env build: venv=$VENV training=$TRAINING log=$LOG"
say "pins: python 3.11; isaaclab[isaacsim,all]==2.3.2.post1 (Isaac Sim 5.1); torch==2.7.0 torchvision==0.22.0 cu128; rsl_rl/lejepa/go2_parkour editable"

# Persistent interpreter + uv, exactly as s12b_jeplo_env.sh does (uv installs Python 3.11; pip from the
# venv installs packages so sdist builds never pick up the container's Python 3.12 environment).
if ! "$BOOTSTRAP_PY" -m uv --version >/dev/null 2>&1; then
    say "installing uv with $BOOTSTRAP_PY"
    "$BOOTSTRAP_PY" -m pip install -q uv || { say "uv install failed"; exit 1; }
fi

# A half-built venv (uv made one without pip) or a non-3.11 venv is removed and rebuilt.
if [[ -d "$VENV" && ! -x "$VENV/bin/pip" ]]; then
    say "removing the half-built venv at $VENV"
    rm -rf "$VENV"
fi
if [[ -x "$VENV/bin/python" ]] && ! "$VENV/bin/python" -c \
    "import sys; raise SystemExit(0 if sys.version_info[:2] == (3, 11) else 1)"; then
    say "existing venv is not Python 3.11; removing $VENV"
    rm -rf "$VENV"
fi

if [[ ! -x "$VENV/bin/python" ]]; then
    PY311="$(find "$PYPATH" -maxdepth 3 -name 'python3.11' -type f 2>/dev/null | head -1)"
    if [[ -z "$PY311" || ! -x "$PY311" ]]; then
        say "installing a persistent Python 3.11 under $PYPATH with uv"
        "$BOOTSTRAP_PY" -m uv python install --install-dir "$PYPATH" 3.11 || exit 1
        PY311="$(find "$PYPATH" -maxdepth 3 -name 'python3.11' -type f 2>/dev/null | head -1)"
    fi
    [[ -x "$PY311" ]] || { say "no python3.11 under $PYPATH"; exit 1; }
    say "creating venv at $VENV with $PY311 (seeded with pip, so builds use the venv's own interpreter)"
    "$PY311" -m venv "$VENV" || exit 1
fi
VPY="$VENV/bin/python"
PIP=("$VPY" -m pip install --no-input --progress-bar off)
[[ -x "$VPY" ]] || { say "no venv python at $VPY"; exit 1; }

log_sizes "disk before installs"

# Runs pip through tee so per-file download sizes are in the log; returns pip's own exit code.
pip_install() {
    "${PIP[@]}" "$@" 2>&1 | tee -a "$LOG"
    rc=${PIPESTATUS[0]}
    if [[ "$rc" -ne 0 ]]; then
        say "pip failed (rc=$rc): $*"
        exit "$rc"
    fi
}

say "installing isaaclab[isaacsim,all]==2.3.2.post1 (long step, pulls Isaac Sim 5.1; several GB)"
pip_install --extra-index-url https://pypi.nvidia.com "isaaclab[isaacsim,all]==2.3.2.post1"
log_sizes "disk after isaaclab"

say "pinning torch 2.7.0 + torchvision 0.22.0 (cu128), as the authors' README specifies"
pip_install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
log_sizes "disk after torch"

say "installing wandb + the authors' packages editable (rsl_rl, lejepa, go2_parkour)"
pip_install wandb
pip_install -e "$TRAINING/rsl_rl" -e "$TRAINING/lejepa" -e "$TRAINING/go2_parkour"
log_sizes "disk after editable installs"

say "verifying the import chain (pins + editable authors' packages)"
export JEPLO_TRAINING="$TRAINING"
cd "$TRAINING" || exit 1
"$VPY" - <<'PY' || exit 1
import importlib.metadata as md
import os
import sys
from pathlib import Path

if sys.version_info[:2] != (3, 11):
    raise SystemExit(f"expected Python 3.11, got {sys.version}")

import torch
import torchvision

if torch.__version__.split("+")[0] != "2.7.0":
    raise SystemExit(f"expected torch 2.7.0, got {torch.__version__}")
if torchvision.__version__.split("+")[0] != "0.22.0":
    raise SystemExit(f"expected torchvision 0.22.0, got {torchvision.__version__}")

import go2_parkour
import go2_parkour.tasks  # noqa: F401  registers Unitree-Go2-Locomotion
import isaaclab
import lejepa
import rsl_rl

lab_ver = md.version("isaaclab")
if lab_ver != "2.3.2.post1":
    raise SystemExit(f"expected isaaclab 2.3.2.post1, got {lab_ver}")
sim_ver = None
for dist in ("isaacsim", "isaacsim-core"):
    try:
        sim_ver = md.version(dist)
        break
    except md.PackageNotFoundError:
        continue
sim_dir = Path(isaaclab.__file__).resolve().parent.parent / "isaacsim"
if sim_ver is not None and not sim_ver.startswith("5.1"):
    raise SystemExit(f"expected Isaac Sim 5.1, got {sim_ver}")
if sim_ver is None and not (sim_dir / "kit/data/Kit/Isaac-Sim/5.1").exists():
    raise SystemExit(f"Isaac Sim 5.1 directory not found under {sim_dir}")
training_root = Path(os.environ["JEPLO_TRAINING"]).resolve()
for module in (rsl_rl, lejepa, go2_parkour):
    mod_path = Path(module.__file__).resolve()
    if not mod_path.is_relative_to(training_root):
        raise SystemExit(f"{module.__name__} not imported from editable checkout {training_root}: {mod_path}")
print(
    f"[jeplo-pinned-env] python {sys.version.split()[0]}, isaaclab {lab_ver}, "
    f"isaacsim {sim_ver or sim_dir}, torch {torch.__version__}, torchvision {torchvision.__version__}"
)
print(f"[jeplo-pinned-env] rsl_rl={rsl_rl.__file__} lejepa={lejepa.__file__} go2_parkour={go2_parkour.__file__}")
print("[jeplo-pinned-env] go2_parkour.tasks imports OK")
PY

say "done in $(( $(date +%s) - START_EPOCH )) s"
