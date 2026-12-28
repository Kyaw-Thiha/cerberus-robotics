#!/usr/bin/env bash
# Run one command inside the cerberus GPU image on the Hyperstack VM (repo, data and caches mounted).
#
# The image's own entrypoint starts a service; every job here overrides it with bash so the command's stdout and
# exit status come straight back. GPU access needs the host driver (595.58.03) and `nvidia-smi` inside proves it.
#
# Usage (on the VM): scripts/host/vm_container.sh 'CMD ...'
#   CMD runs with cwd /workspace/cerberus, PYTHONPATH=/workspace/cerberus, and the Isaac Lab launcher at
#   /workspace/isaaclab/isaaclab.sh -p available.
set -uo pipefail
IMAGE="${CERBERUS_IMAGE:-kevinkyawthiha/cerberus-remote-v6:v6-ga}"
REPO="${CERBERUS_HOST_REPO:-$HOME/cerberus-robotics}"
DATA="${CERBERUS_HOST_DATA:-$HOME/cerberus-data}"
[[ $# -ge 1 ]] || { echo "usage: vm_container.sh 'CMD ...'" >&2; exit 2; }
# Two containers on one host must not share the Kit/shader caches (they write them at launch):
# set CERBERUS_CACHE_SUFFIX=-a / -b per job.
CACHE_SUFFIX="${CERBERUS_CACHE_SUFFIX:-}"
LIGHTWHEEL_CACHE="${CERBERUS_LIGHTWHEEL_CACHE:-$HOME/.cache/lightwheel_sdk}"
mkdir -p "$DATA/cache/kit$CACHE_SUFFIX" "$DATA/cache/shader$CACHE_SUFFIX" "$DATA/cache/pip" "$DATA/cache/hf" \
    "$DATA/cache/warp" "$LIGHTWHEEL_CACHE"
# Warp (Isaac Lab's CUDA kernel JIT) recompiles its kernels unless WARP_CACHE_PATH survives the container. Session 17 D
# measured that compile as the "hang": build_cuda inside set_masses_indexed during load_managers parked the process at
# CPU 0.0 % with the GPU context held for minutes. Persisting the cache makes it a one-off per image instead of per run.

# CERBERUS_GPUS lets one host run two jobs, one per GPU ("device=0" / "device=1"); default keeps "all".
GPUS="${CERBERUS_GPUS:-all}"
# A queue job names its container so the runner can docker kill it on timeout/crash.
NAME_ARGS=()
if [[ -n "${CERBERUS_CONTAINER_NAME:-}" ]]; then NAME_ARGS=(--name "$CERBERUS_CONTAINER_NAME"); fi
# Own shared memory per container: the simulator names its block after its process number, which is often the
# same in two containers. With --ipc host they then share one block and one of them gets no camera pictures.
exec docker run --rm "${NAME_ARGS[@]}" --gpus "$GPUS" --shm-size 16g --network host \
    -v "$REPO":/workspace/cerberus \
    -v "$DATA":/workspace/cerberus-data \
    -v "$DATA/cache/kit$CACHE_SUFFIX":/isaac-sim/kit/cache \
    -v "$DATA/cache/shader$CACHE_SUFFIX":/isaac-sim/.cache \
    -v "$DATA/cache/pip":/root/.cache/pip \
    -v "$DATA/cache/hf":/root/.cache/huggingface \
    -v "$DATA/cache/warp":/root/.cache/warp \
    -v "$LIGHTWHEEL_CACHE":/root/.cache/lightwheel_sdk \
    -e WARP_CACHE_PATH=/root/.cache/warp \
    -e CERBERUS_DATA_DIR=/workspace/cerberus-data \
    -e CERBERUS_SCENES_DIR=/workspace/cerberus-data/scenes \
    -e PYTHONPATH=/workspace/cerberus \
    -w /workspace/cerberus \
    --entrypoint bash "$IMAGE" -lc "$*"
