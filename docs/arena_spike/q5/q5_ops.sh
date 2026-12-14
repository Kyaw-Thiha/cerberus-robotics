#!/usr/bin/env bash
# Coordinator-only operator helper for the Q5 camera+place box. NOT for agents: no subagent creates or touches a box.
# Prints no secret value (the Hyperstack key is read from .env inside hyperstack_lib.sh subshells; the scoped R2 config is
# only piped to the box, never printed). One box at a time. Subcommands:
#
#   precheck            list VMs (must be empty), laptop IPv4, caps for the wrapper, scoped R2 config present
#   inhibit on|off      sleep inhibitor while a box runs
#   create              budget row + hyperstack_up.sh (key-name s17q-key, /32 from IPv4), records the create epoch
#   sh <cmd...>         run a command on the box (hyperstack_ssh.sh)
#   provision           driver provisioning (reboot loop), then docker pull AFTER the reboot, GPU gate, rclone conf, poweroff timer
#   ship                git archive HEAD of the s17-q3 worktree + the gitignored assets (md5 checked) into ~/cerberus-q5 on the box
#   launch              start cam_box_session.sh under nohup on the box (the session script resumes by itself when ladder_state.json exists)
#   clock               compare the box clock with the laptop clock (budget is measured from the create epoch)
#   status              tail the session log and the budget line
#   pull                copy results from R2 to ~/cerberus-results/q5_cam (laptop)
#   down                delete the box and its firewall rule (hyperstack_down.sh), FAIL unless the VM list is empty, inhibitor off
#
# State files live in ~/cerberus-results/q5_session (outside git): start_epoch, bucket via secrets/rclone.conf.bucket.
set -uo pipefail

Q2=/home/kevin/Documents/Projects/cerberus-q2   # gitignored assets only (padboxes/patched usd, urdf)
MAIN=/home/kevin/Documents/Projects/cerberus-robotics
SESS=$HOME/cerberus-results/q5_session
NAME=${Q5_BOX_NAME:-cerberus-s17-q5-cam}
FLAVOR=n3-L40x1-bigroot
CAP_H=${Q5_CAP_H:-2.5}
CAP_USD=${Q5_CAP_USD:-2.8}
RATE=1.086559
PREFIX=${Q5_PREFIX:-s17/q5/cam_$(date -u +%Y%m%d)}
export HYPERSTACK_ENV_FILE=$MAIN/.env
HS=$MAIN/scripts/host
SCOPED=$SESS/secrets/rclone.conf
ASSETS=(go2_arx5_patched.usd go2_arx5_padboxes.usd go2_arx5_padboxes10.usd go2_arx5.urdf)

say() { echo "[q5ops $(date -u +%H:%M:%S)] $*"; }
need_scoped() { [[ -s $SCOPED && -s $SCOPED.bucket ]] || { say "scoped R2 config missing: run make_r2_conf.sh $SCOPED"; exit 2; }; }
bucket() { cat "$SCOPED.bucket"; }
epoch() { cat "$SESS/start_epoch" 2>/dev/null || { say "no start epoch (create first)"; exit 2; }; }
box() { bash "$HS/hyperstack_ssh.sh" "$NAME" "$@"; }

status_json() { bash "$HS/hyperstack_status.sh" --json 2>/dev/null || { say "status failed"; exit 3; }; }

baseline_init() {  # first create of this session: remember what the default ledger already showed
    [[ -s $SESS/baseline.json ]] && return 0
    status_json | python3 -c "import json,sys; d=json.load(sys.stdin); print(json.dumps({'spend_usd': d['spend_usd'], 'hours_used': d['hours_used']}))" > "$SESS/baseline.json"
}

session_remaining() {  # prints "<rem_h> <rem_usd>" = session cap minus (ledger now - baseline); a second box can never re-grant the cap
    baseline_init
    python3 - "$(status_json)" "$SESS/baseline.json" "$CAP_H" "$CAP_USD" <<'PY'
import json, sys
d = json.loads(sys.argv[1]); b = json.load(open(sys.argv[2])); h = float(sys.argv[3]); u = float(sys.argv[4])
print(f"{h - (d['hours_used'] - b['hours_used']):.4f} {u - (d['spend_usd'] - b['spend_usd']):.4f}")
PY
}

caps_env() {  # HYPERSTACK_TOTAL_* = baseline + this session's caps (absolute, not 'now + cap')
    baseline_init
    python3 - "$SESS/baseline.json" "$CAP_H" "$CAP_USD" <<'PY'
import json, sys
b = json.load(open(sys.argv[1])); h = float(sys.argv[2]); u = float(sys.argv[3])
print(f"export HYPERSTACK_TOTAL_SPEND={b['spend_usd'] + u:.2f} HYPERSTACK_TOTAL_HOURS={b['hours_used'] + h:.2f}")
PY
}

wait_image() {  # the pull is started in the background by provision; never launch on a half-pulled image
    local img=kevinkyawthiha/cerberus-remote-v6:v6-ga
    for i in $(seq 1 120); do
        box "docker image inspect $img >/dev/null 2>&1" && { say "image present"; return 0; }
        (( i % 6 == 0 )) && say "waiting for docker pull ($(box 'tail -c 200 ~/pull.log 2>/dev/null | tr "\r\n" "  "'))"
        sleep 10
    done
    say "image still missing after 20 min"; return 1
}

cmd=${1:-}; shift || true
case "$cmd" in
precheck)
    j=$(bash "$HS/hyperstack_status.sh" --json 2>/dev/null) || { say "status failed"; exit 3; }
    python3 - "$j" <<'PY'
import json, sys
d = json.loads(sys.argv[1])
print(f"live VMs: {len(d['vms'])}   ledger spend ${d['spend_usd']:.2f}   hours {d['hours_used']:.2f}   armed timers {d['armed_timers']}")
sys.exit(1 if d["vms"] else 0)
PY
    rc=$?; [[ $rc -eq 0 ]] || { say "a VM is live: do not create another box"; exit 4; }
    a=$(curl -4 -s --max-time 10 https://ifconfig.me); b=$(curl -4 -s --max-time 10 https://api.ipify.org)
    [[ -n $a && $a == "$b" ]] && say "laptop IPv4 /32 = $a/32 (two services agree)" || { say "IPv4 disagrees or missing: '$a' vs '$b'"; exit 5; }
    need_scoped && say "scoped R2 config present (bucket $(bucket))"
    say "caps: $CAP_H h / $CAP_USD USD ($(python3 -c "print(round($CAP_USD/$RATE,3))") h at $RATE USD/h: the USD cap binds first)"
    echo "$(caps_env)" | sed 's/^export /wrapper env: /'
    read -r rh ru <<< "$(session_remaining)"; say "session remaining: $rh h / $ru USD (baseline file $SESS/baseline.json)"
    eval "$(caps_env)"; (cd "$MAIN" && bash "$HS/hyperstack_up.sh" --name "$NAME" --flavor "$FLAVOR" --dry-run --cidr "$a/32" --key-name s17q-key --hours 1 2>&1 | grep -i -E 'all-in|price|refus' | head -3) || true
    ;;
inhibit)
    case "${1:-}" in
    on) systemctl --user is-active q5-sleep-inhibit.service >/dev/null 2>&1 && say "inhibitor already on" ||
        systemd-run --user --unit=q5-sleep-inhibit systemd-inhibit --what=sleep:idle --who=q5-gpu-session --why="Q5 GPU session box running" sleep infinity ;;
    off) systemctl --user stop q5-sleep-inhibit.service 2>&1 | head -2; systemctl --user is-active q5-sleep-inhibit.service || true ;;
    *) echo "inhibit on|off"; exit 2 ;;
    esac ;;
create)
    need_scoped
    ip=$(curl -4 -s --max-time 10 https://ifconfig.me); [[ $ip == "$(curl -4 -s --max-time 10 https://api.ipify.org)" && -n $ip ]] || { say "IPv4 check failed"; exit 5; }
    j=$(status_json); python3 -c "import json,sys; sys.exit(1 if json.loads(sys.argv[1])['vms'] else 0)" "$j" || { say "a VM is live: one box at a time"; exit 4; }
    read -r rh ru <<< "$(session_remaining)"
    hrs=$(python3 -c "print(round(min($rh, $ru/$RATE)-0.03, 2))")
    python3 -c "import sys; sys.exit(0 if $hrs >= 0.25 else 1)" || { say "session cap nearly spent ($rh h / $ru USD left): refusing to create"; exit 10; }
    eval "$(caps_env)"
    ledger=$HOME/cerberus-results/hyperstack/ledger.jsonl
    t0=$(date -u +%Y-%m-%dT%H:%M:%SZ)
    printf '{"ts":"%s","action":"budget","name":"%s","session":"%s","cap_usd":%s,"hours_cap":%s,"note":"%s; session remaining at create %s h / %s USD"}\n' \
        "$t0" "$NAME" "${Q5_SESSION_LABEL:-Q5 camera+place}" "$CAP_USD" "$CAP_H" "${Q5_BUDGET_NOTE:-Kevin 2026-12-14: camera session cap 2.5 h / 2.8 USD, new track cap 8.5 h / 9.3 USD}" "$rh" "$ru" >> "$ledger"
    cd "$MAIN" && bash "$HS/hyperstack_up.sh" --name "$NAME" --flavor "$FLAVOR" --hours "$hrs" \
        --cidr "$ip/32" --key-name s17q-key --ssh-key "$HOME/.ssh/cerberus_hyperstack"
    rc=$?; [[ $rc -eq 0 ]] || { say "hyperstack_up failed rc=$rc"; exit $rc; }
    ts=$(python3 - "$ledger" "$NAME" "$t0" <<'PY'
import json, sys
last = None
for line in open(sys.argv[1]):
    try: r = json.loads(line)
    except ValueError: continue
    if r.get("action") == "create" and r.get("name") == sys.argv[2] and r.get("ts", "") >= sys.argv[3]: last = r["ts"]
print(last or "")
PY
)
    [[ -n $ts ]] || { say "no create row from this call in the ledger"; exit 6; }
    date -u -d "$ts" +%s > "$SESS/start_epoch"; say "create row $ts -> start epoch $(cat "$SESS/start_epoch"); wrapper kill timer ${hrs} h" ;;
sh) box "$@" ;;
provision)
    need_scoped
    say "provision (driver, gl, rclone, ffmpeg, docker); exit 42 means reboot"
    cat "$HS/s13_vm_provision.sh" | box 'cat > ~/s13_vm_provision.sh'
    rc=99
    for i in 1 2 3 4; do
        box 'bash ~/s13_vm_provision.sh'; rc=$?
        [[ $rc -eq 0 ]] && break
        if [[ $rc -eq 42 ]]; then say "rebooting"; box 'sudo systemctl reboot' >/dev/null 2>&1; sleep 45
            for t in $(seq 1 30); do box true >/dev/null 2>&1 && break; sleep 10; done; continue; fi
        say "provision failed rc=$rc"; exit 7
    done
    [[ $rc -eq 0 ]] || { say "provisioning did not finish (last rc=$rc)"; exit 7; }
    box 'nvidia-smi -L && docker --version' || { say "driver or docker not ready after provisioning"; exit 7; }
    say "driver ready; docker pull AFTER the reboot"
    box 'nohup docker pull kevinkyawthiha/cerberus-remote-v6:v6-ga > ~/pull.log 2>&1 &' ;
    say "scoped rclone config -> box (never printed)"
    cat "$SCOPED" | box 'mkdir -p ~/.config/rclone && chmod 700 ~/.config/rclone && cat > ~/.config/rclone/rclone.conf && chmod 600 ~/.config/rclone/rclone.conf'
    secs=$(python3 -c "import time;print(int($(epoch) + ($CAP_H)*3600 + 600 - time.time()))")
    bash "$0" clock || exit 9
    box "sudo systemd-run --unit=q5-poweroff --on-active=${secs}s /usr/bin/systemctl poweroff" && say "box poweroff armed in ${secs}s (cap + 10 min)" ;;
ship)
    say "git archive HEAD ($(git -C "$MAIN" rev-parse --short HEAD), branch $(git -C "$MAIN" branch --show-current)) -> ~/cerberus-q5"
    box 'rm -rf ~/cerberus-q5'
    git -C "$MAIN" archive --prefix=cerberus-q5/ HEAD | box 'tar -x -C ~'
    box 'mkdir -p ~/cerberus-q5/data/assets/go2_arx5'
    for f in "${ASSETS[@]}"; do cat "$Q2/data/assets/go2_arx5/$f" | box "cat > ~/cerberus-q5/data/assets/go2_arx5/$f"; done
    say "md5 (laptop vs box):"
    for f in "${ASSETS[@]}"; do l=$(md5sum "$Q2/data/assets/go2_arx5/$f" | cut -d' ' -f1); b=$(box "md5sum ~/cerberus-q5/data/assets/go2_arx5/$f" | cut -d' ' -f1)
        [[ $l == "$b" ]] && echo "  ok  $f $l" || { echo "  MISMATCH $f $l $b"; exit 8; }; done
    printf '%s\n' "$(git -C "$MAIN" rev-parse HEAD)" | box 'cat > ~/cerberus-q5/SOURCE_COMMIT'
    box 'cd ~/cerberus-q5 && git init -q && git add -A >/dev/null && git -c user.email=a@b -c user.name=q5 commit -qm box && git rev-parse --short HEAD' ;;
clock)
    b=$(box 'date -u +%s'); l=$(date -u +%s); d=$(( b - l ))
    say "box clock - laptop clock = ${d}s"; [[ ${d#-} -le 20 ]] || { say "CLOCK SKEW over 20 s: fix before launching (budget uses the create epoch)"; exit 9; } ;;
launch)
    wait_image || exit 11
    if box 'test -s ~/cerberus-data/s17/q5/cam_verdict.json && grep -q "\"stopped\": true" ~/cerberus-data/s17/q5/ladder_verdict.json' 2>/dev/null && [[ ${FORCE:-0} != 1 ]]; then
        say "the ladder already finished on this box (ladder_verdict.json stopped=true); FORCE=1 to relaunch"; exit 12; fi
    box "cd ~/cerberus-q5 && mkdir -p ~/cerberus-data/s17/q5 && nohup bash docs/arena_spike/q5/${Q5_SESSION_SCRIPT:-cam_box_session.sh} '$(bucket)' '$PREFIX' '$(epoch)' '$CAP_H' '$CAP_USD' > ~/box_session.out 2>&1 &" &&
        say "launched; prefix $PREFIX, start epoch $(epoch)" ;;
status)
    box 'tail -n 25 ~/cerberus-data/s17/q5/session.log 2>/dev/null; echo ---; tail -n 5 ~/box_session.out 2>/dev/null; echo ---; nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv,noheader'
    python3 -c "import time;e=$(epoch);h=(time.time()-e)/3600;print(f'elapsed {h:.3f} h of $CAP_H h; \${h*$RATE:.3f} of \$$CAP_USD')" ;;
pull)
    need_scoped; mkdir -p "$HOME/cerberus-results/q5_cam"
    rclone --config "$SCOPED" copy "r2:$(bucket)/$PREFIX" "$HOME/cerberus-results/q5_cam" --s3-no-check-bucket && say "copied to ~/cerberus-results/q5_cam" ;;
down)
    eval "$(caps_env)"
    cd "$MAIN" && bash "$HS/hyperstack_down.sh" "$NAME"; rc=$?
    j=$(bash "$HS/hyperstack_status.sh" --json 2>/dev/null) || j='{"vms":[{"unknown":true}]}'
    left=$(python3 -c "import json,sys; print(len(json.loads(sys.argv[1])['vms']))" "$j")
    if [[ $rc -ne 0 || $left -ne 0 ]]; then say "DELETE NOT CONFIRMED (down rc=$rc, live VMs=$left): retry down, and check the provider console"; exit 13; fi
    say "VM list is empty; box deleted"
    systemctl --user stop q5-sleep-inhibitor.service q5-sleep-inhibit.service >/dev/null 2>&1 || true; say "sleep inhibitor off" ;;
*) sed -n '2,19p' "$0"; exit 2 ;;
esac
