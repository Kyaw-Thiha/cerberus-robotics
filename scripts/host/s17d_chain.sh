#!/usr/bin/env bash
# Laptop-side chain: wait for the VM, clone the repo, bring it up, then start the queue detached on the VM.
set -uo pipefail
IP_FILE=/tmp/s17d_ip.txt
KEY=$HOME/.ssh/cerberus_s17_d
SSH=(ssh -i "$KEY" -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=15 -o ServerAliveInterval=30)
say(){ echo "[chain $(date -u +%H:%M:%S)] $*"; }
IP=""
for i in $(seq 1 120); do
  IP=$(cat "$IP_FILE" 2>/dev/null)
  [ -n "$IP" ] && "${SSH[@]}" -o BatchMode=yes ubuntu@"$IP" true 2>/dev/null && break
  sleep 15
done
[ -n "$IP" ] || { say "no IP"; exit 1; }
say "ssh up on $IP"
"${SSH[@]}" ubuntu@"$IP" 'test -d ~/cerberus-robotics || git clone -q -b s17-d https://github.com/Kyaw-Thiha/cerberus-robotics.git ~/cerberus-robotics; cd ~/cerberus-robotics && git fetch -q origin s17-d && git checkout -q s17-d && git reset -q --hard origin/s17-d && git log --oneline -1' 2>&1 | tail -2
scp -q -i "$KEY" -o IdentitiesOnly=yes /home/kevin/Documents/Projects/cerberus-d/.env ubuntu@"$IP":~/cerberus-robotics/.env && say "env copied"
scp -q -i "$KEY" -o IdentitiesOnly=yes scripts/host/s17d_queue.sh ubuntu@"$IP":~/s17d_queue.sh && say "queue copied"
cd /home/kevin/Documents/Projects/cerberus-d
bash scripts/host/s15_vm_bringup.sh --ip "$IP" --key "$KEY" 2>&1 | tail -25
say "bringup finished"
"${SSH[@]}" ubuntu@"$IP" 'chmod +x ~/s17d_queue.sh; systemctl --user stop s17d-queue 2>/dev/null; systemd-run --user --unit s17d-queue --collect bash -lc "timeout --signal=KILL 9000 bash $HOME/s17d_queue.sh" 2>&1 | tail -1' 2>&1 | tail -3
say "queue launched"
