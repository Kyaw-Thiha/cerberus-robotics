#!/usr/bin/env bash
# Session 13: heavy one-time setup on the scene VM after s14_push.sh, before the queue starts.
#
#   scripts/host/s14_vm_setup.sh [--ip IP] [--key PATH]
#
#   1. docker pull the Isaac image (35 GB; skipped when present)
#   2. fetch the GRScenes home into ~/cerberus-data/scenes (resumes)
#   3. fetch session-12 artifacts from R2: the adapted JEPLO ONNX pair and the PPO payload checkpoint + obs spec
#   4. report every path the queue needs
#
# Nothing secret is printed; R2_* comes from the repo's .env on the VM.
set -uo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
KEY="${SSH_KEY:-$HOME/.ssh/cerberus_s14_a}"
IP="${IP:-}"
IMAGE="${CERBERUS_IMAGE:-kevinkyawthiha/cerberus-remote-v6:v6-ga}"
while [[ $# -gt 0 ]]; do
    case "$1" in
        --ip) IP="$2"; shift 2 ;;
        --key) KEY="$2"; shift 2 ;;
        *) echo "s14_vm_setup: unknown argument $1" >&2; exit 2 ;;
    esac
done
[[ -n "$IP" ]] || { echo "s14_vm_setup: pass --ip or set IP" >&2; exit 2; }
SSH=(ssh -i "$KEY" -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30)

"${SSH[@]}" ubuntu@"$IP" 'cd ~/cerberus-robotics && bash scripts/host/s14_vm_local_setup.sh'
