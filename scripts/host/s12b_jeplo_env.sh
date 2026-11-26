#!/usr/bin/env bash
# TRACK B, session 12 — B2 environment: the AUTHORS' own stack, unmodified.
#
# The image ships Isaac Lab 3.0 (Python 3.12), which refuses the authors' out-of-package RayCaster subclass
# ("Factory class Mid360RayCaster must be defined within the 'isaaclab' package") and which go2_parkour's own
# metadata excludes (requires-python <3.12). So the authors' env gets the stack their README asks for:
# Python 3.11, isaaclab[isaacsim,all]==2.3.2.post1, torch 2.7.0+cu128 — in a PERSISTENT venv under
# /workspace/cerberus-data (a bind mount), so it survives the container and every later job reuses it.
#
# Runs INSIDE vm_container.sh. Idempotent: an existing venv with a working import is left alone.
#   CERBERUS_GPUS=device=1 bash scripts/host/vm_container.sh 'bash scripts/host/s12b_jeplo_env.sh'
set -uo pipefail
VENV="${JEPLO_VENV:-/workspace/cerberus-data/venv-jeplo}"
# The interpreter must live under a PERSISTENT path too (the container is --rm, so /root/.local is gone on the
# next run and a venv pointing at it is dead).
PYPATH="${JEPLO_PY_INSTALL:-/workspace/cerberus-data/uv-python}"
TRAINING=/workspace/cerberus/third_party/jeplo/training
BOOTSTRAP_PY=/workspace/isaaclab/_isaac_sim/python.sh   # only used to provide uv and to host the venv

say() { echo "[jeplo-env $(date -u +%H:%M:%S)] $*"; }

# The isaacsim pip package prompts for the Omniverse EULA on first use and dies on EOF in a non-tty job
# ("Unable to bootstrap inner kit kernel: EOF when reading a line"). Same for every later Kit run.
export OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y OMNI_KIT_ACCEPT_EULA=YES

if [[ -x "$VENV/bin/python" ]] && "$VENV/bin/python" -c "import isaaclab, go2_parkour.tasks" >/dev/null 2>&1; then
    say "venv already imports isaaclab + go2_parkour; nothing to do"
    exit 0
fi

say "installing uv with $BOOTSTRAP_PY"
"$BOOTSTRAP_PY" -m pip install -q uv || exit 1

# A half-built venv from a failed run (uv made one without pip) is removed and rebuilt.
if [[ -d "$VENV" && ! -x "$VENV/bin/pip" ]]; then
    say "removing the half-built venv at $VENV"
    rm -rf "$VENV"
fi

if [[ ! -x "$VENV/bin/python" ]]; then
    say "installing a persistent Python 3.11 under $PYPATH"
    "$BOOTSTRAP_PY" -m uv python install --install-dir "$PYPATH" 3.11 || exit 1
    PY311="$(find "$PYPATH" -maxdepth 3 -name 'python3.11' -type f | head -1)"
    [[ -x "$PY311" ]] || { say "no python3.11 under $PYPATH"; exit 1; }
    say "creating venv at $VENV with $PY311 (seeded with pip, so builds use the venv's own interpreter)"
    "$PY311" -m venv "$VENV" || exit 1
fi
VPY="$VENV/bin/python"
# pip from the venv itself: an sdist build (flatdict) must not pick up the 3.12 build environment, which is what
# `uv pip install --python` did (setuptools imported /workspace/isaaclab's 3.12 typing.py -> SyntaxError).
PIP=("$VPY" -m pip install --no-input)

say "installing isaaclab[isaacsim,all]==2.3.2.post1 (this is the long step, several GB)"
"${PIP[@]}" --extra-index-url https://pypi.nvidia.com "isaaclab[isaacsim,all]==2.3.2.post1" || exit 1

say "pinning torch 2.7.0 + torchvision 0.22.0 (cu128), as the authors' README specifies"
"${PIP[@]}" torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128 || exit 1

say "installing the authors' packages (editable) + wandb"
"${PIP[@]}" wandb || exit 1
"${PIP[@]}" -e "$TRAINING/rsl_rl" -e "$TRAINING/lejepa" -e "$TRAINING/go2_parkour" || exit 1

say "verifying the import chain"
cd "$TRAINING" || exit 1
"$VPY" - <<'PY' || exit 1
import importlib.metadata as md
import isaaclab, rsl_rl, torch  # noqa: F401
lab = md.version("isaaclab")
print(f"[jeplo-env] isaaclab {lab}, rsl_rl {rsl_rl.__file__}, torch {torch.__version__}")
import go2_parkour.tasks  # noqa: F401  registers Unitree-Go2-Locomotion
print("[jeplo-env] go2_parkour.tasks imports OK")
PY
say "done"
