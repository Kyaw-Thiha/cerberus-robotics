#!/usr/bin/env bash
# TRACK B, session 12 — pull the run artifacts off the VM and publish them under r2://$R2_BUCKET/s12/b/.
#
#   scripts/host/s12b_publish.sh            # pull + upload everything that exists
#
# Pulled locally into outputs/scratch/s12/b/ppo and .../jeplo (gitignored), then mirrored. The PPO run tree
# carries model_*.pt (large), so the tensoboard events and params go too: they are the evidence for the report.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
# shellcheck source=/dev/null
source "$REPO/outputs/scratch/s12/b/env.sh"
cd "$REPO" || exit 1
SSH_OPTS=(-e "ssh -i $HYPERSTACK_SSH_KEY -o IdentitiesOnly=yes")
mkdir -p outputs/scratch/s12/b/ppo outputs/scratch/s12/b/jeplo

IP="$(bash scripts/host/hyperstack_ssh.sh cerberus-s12-b true 2>/dev/null && bash -c 'source scripts/host/hyperstack_lib.sh; hs_resolve_vm cerberus-s12-b' | python3 -c 'import json,sys; print(json.load(sys.stdin).get("floating_ip",""))' 2>/dev/null)"
: "${IP:?cannot resolve the VM IP}"
echo "[publish] vm $IP"

rsync -az "${SSH_OPTS[@]}" "ubuntu@$IP:~/cerberus-data/s12b/ppo/" outputs/scratch/s12/b/ppo/ || true
rsync -az "${SSH_OPTS[@]}" "ubuntu@$IP:~/cerberus-data/s12b/jeplo/" outputs/scratch/s12/b/jeplo/ || true

bash scripts/host/s12b_r2.sh outputs/scratch/s12/b/ppo ppo
bash scripts/host/s12b_r2.sh outputs/scratch/s12/b/jeplo jeplo
bash scripts/host/s12b_r2.sh outputs/s12_status/b.md status/b.md
echo "[publish] done"
