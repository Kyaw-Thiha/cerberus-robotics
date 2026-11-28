#!/usr/bin/env bash
# Session 15 scene VM bring-up, called from the laptop once the VM answers SSH.
#
#   scripts/host/s15_vm_bringup.sh [--ip IP] [--key PATH]
#
# Steps, each idempotent (a re-run resumes):
#   1. s13_vm_provision.sh  the non-negotiable checklist: driver 580 + libnvidia-gl-580, rclone, ffmpeg/ffprobe,
#                           docker, CERBERUS_STARTUP_WINDOW_S=1500 (exit 42 = reboot required)
#   2. reboot when step 1 asks for it, then wait for SSH and re-run step 1
#   3. s14_vm_local_setup.sh  Isaac image pull (35 GB, skipped when present), the GRScenes home, the adapted-JEPLO
#                           and PPO artifacts from R2, the SLAM venv
#   4. print the checklist result (the queue still does its own one-frame render probe before any long job)
#
# Nothing secret is printed: R2_* is read from the repo's .env on the VM.
set -uo pipefail
KEY="${SSH_KEY:-$HOME/.ssh/cerberus_s15_a}"
IP="${IP:-}"
while [[ $# -gt 0 ]]; do
    case "$1" in
        --ip) IP="$2"; shift 2 ;;
        --key) KEY="$2"; shift 2 ;;
        *) echo "s15_vm_bringup: unknown argument $1" >&2; exit 2 ;;
    esac
done
[[ -n "$IP" ]] || { echo "s15_vm_bringup: pass --ip or set IP" >&2; exit 2; }
[[ -r "$KEY" ]] || { echo "s15_vm_bringup: key $KEY is not readable" >&2; exit 2; }
SSH=(ssh -i "$KEY" -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=20
     -o ServerAliveInterval=30)
say() { echo "[s15-bringup $(date -u +%H:%M:%S)] $*"; }

wait_ssh() {  # wait_ssh <tries> <sleep_s>
    local tries="$1" pause="$2" i
    for ((i = 0; i < tries; i++)); do
        if "${SSH[@]}" -o BatchMode=yes ubuntu@"$IP" true 2>/dev/null; then
            return 0
        fi
        sleep "$pause"
    done
    return 1
}

say "waiting for SSH on $IP"
wait_ssh 40 15 || { say "SSH never came up"; exit 1; }

say "step 1: provisioning checklist"
"${SSH[@]}" ubuntu@"$IP" 'cd ~/cerberus-robotics && bash scripts/host/s13_vm_provision.sh' 2>&1 | tail -25
rc=${PIPESTATUS[0]}
say "provision rc=$rc"

if [[ $rc -eq 42 ]]; then
    say "reboot required (driver installed); rebooting"
    "${SSH[@]}" ubuntu@"$IP" 'sudo -n systemctl reboot' >/dev/null 2>&1 || true
    sleep 20
    wait_ssh 60 10 || { say "SSH did not come back after the reboot"; exit 1; }
    say "re-running the checklist after the reboot"
    "${SSH[@]}" ubuntu@"$IP" 'cd ~/cerberus-robotics && bash scripts/host/s13_vm_provision.sh' 2>&1 | tail -25
    rc=${PIPESTATUS[0]}
    say "provision after reboot rc=$rc"
fi
[[ $rc -eq 0 ]] || { say "the checklist still fails (rc=$rc): read ~/cerberus-results/provision/provision.log"; exit 1; }

say "step 3: image pull, scene fetch, R2 artifacts, SLAM venv (this is the long one)"
"${SSH[@]}" ubuntu@"$IP" 'cd ~/cerberus-robotics && bash scripts/host/s14_vm_local_setup.sh' 2>&1 | tail -30
rc=${PIPESTATUS[0]}
say "setup rc=$rc (log ~/cerberus-data/setup.log)"
[[ $rc -eq 0 ]] || exit 1
say "ready: $IP"
