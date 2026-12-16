# JEPLO / Isaac Lab 3.0 box runbook (Box A smoke, Box B train/eval)

**Status: UNTESTED IN SIMULATOR; NOT RUN.** This is the R2 route (JEPLO perceptive policy ported to Isaac Sim
6.2 / Isaac Lab 3.0 / rsl-rl-lib 5.5.1). Every command below is written for an unattended agent on a fresh
Hyperstack GPU box; nothing in this file was executed on a GPU in this CPU session. The withdrawn blind-PPO
route is replaced by this file; `docs/locomotion_v2_box_runbook.md` is a pointer only.

Labels: **MEASURED** = observed in a run; **INFERRED** = derived from source/CPU analysis; **NOT RUN** = never
executed on a GPU. CPU-only tests are in `policy/locomotion/plugins/jeplo_lab3/**/tests`, `scripts/box_a/tests`
and `policy/locomotion/plugins/jeplo_lab3/deploy/tests/test_v1_inference_check.py`.

## 0. Fixed route, caps and decision rules

- Route: **R2** = one stack (Isaac Sim 6.2 / Lab 3.0 / Python 3.12 / rsl-rl-lib 5.5.1), XYZW quaternions.
  Fallback **R1** is only for a repeated failure of the Box A reproduction check (section 4, end).
- Box A cap: **3.0 h** from box start (steps 1–7 below + 3b/3c below). Track elapsed time; write step JSONs even on failure.
- Box B cap: **10 h if warm start** (v1 checkpoint loads through `rl/checkpoint_io` + `expand_first_layer` and
  the Box A reproduction run is sane), else **16 h scratch**. The rule is fixed in the projection JSON/MD.
- Budget stop: at **80% of the active cap**, stop new experiments and report the current state. A box-side
  poweroff timer is armed at **cap + 10 min** (section 3). A box-side timer does NOT guarantee deletion/billing
  stop (INFERRED); the Hyperstack `--hours` kill timer is the deleter and the laptop must stay up for it.
- Cloud flow: same provider as the last GPU sessions; flavour **`n3-L40x1-bigroot`**; **H100 refused**; SSH
  ingress from the operator's current IPv4 `/32` only; dedicated keypair **`s18q-key`**.
- Ledger: **ONE `budget` row per wave is appended by the coordinator** (wave 1: **16.4 USD, 15 h = Box A 3 +
  Box B 10 + Box C 2**). The agent **READS** that row and **never appends per-box or budget rows**. Before EVERY
  create derive the wrapper caps from the ledger (refuses if the requested box would overshoot the wave's USD or
  hour ceiling):

  ```bash
  cd "$HOME/cerberus-robotics"      # laptop checkout (same script in the worktree)
  eval "$(python3 scripts/box_a/budget_guard.py plan \
      --ledger ~/cerberus-results/hyperstack/ledger.jsonl --box-hours <BOX_HOURS> --track s18)"
  # exports the three guard env vars read by scripts/host/hyperstack_lib.sh:
  #   HYPERSTACK_MAX_HOURS=<BOX_HOURS>        per-VM cap
  #   HYPERSTACK_TOTAL_HOURS=<wave ceiling>   absolute ledger hours ceiling (baseline + wave hours)
  #   HYPERSTACK_TOTAL_SPEND=<wave ceiling>   absolute ledger USD ceiling (baseline + wave USD)
  ```

  If `budget_guard.py` exits non-zero it has REFUSED: **STOP and write the request in the status file**; do not
  create a box and do not append any ledger row. `box_b_projection.py` marks `route == scratch` with
  `requires_coordinator_approval: true` / `stop_and_report: true`: **STOP** and request an explicit top-up row
  from the coordinator (do not auto-provision the 16 h box on the wave-1 row, which only covers 15 h total).
- Dedicated SSH key: `export HYPERSTACK_SSH_KEY="$HOME/.ssh/s18q-key"` for the whole session (before
  `hyperstack_up.sh` **and** every `hyperstack_ssh.sh`); the shared lib reads that env var. Do not rely on the
  default `~/.ssh/cerberus_hyperstack`.
- SSH ingress: **never pass `--cidr`**. `hyperstack_up.sh` creates TCP 22 from the current public IPv4 `/32`
  only and refuses `0.0.0.0/0` or any wider/invalid CIDR (exit 3). Confirm the wrapper's `creating <name>
  (... SSH from <YOUR-IP>/32)` line matches your own IPv4 from two services (`curl -4 -s https://ifconfig.me`
  and `curl -4 -s https://api.ipify.org`); the last stdout line is the VM's floating IP, not your address.
- R2 uploads are **small** step files only; large checkpoints stay local until the final upload. Never print
  R2 values; the helper builds a temporary `0600` rclone config outside any repo from `R2_*` env vars only.
  Boxes get **only** the scoped R2 token (`s18/*` prefix, written to a mode-600 `~/.r2env` over ssh stdin) and
  never `.env` or any non-R2 key. The GRScenes scene pull additionally needs the scoped token to be able to read
  `worlds/grscenes/home/**` (or the operator preloads the scene); the scene is CC BY-NC-SA and never committed.

## 1. Provisioning checklist (operator laptop → fresh GPU VM)

```bash
# On the operator laptop, from the repo root (the private key never leaves the laptop):
[[ -f ~/.ssh/s18q-key ]] || ssh-keygen -t ed25519 -f ~/.ssh/s18q-key -N '' -C s18q-key
export HYPERSTACK_SSH_KEY="$HOME/.ssh/s18q-key"       # keep exported for the whole session

# Share the exact integration commit + gitignored runtime assets to R2 (no git clone on the box, no .env):
# package -> r2remote:cerberus-robotics/s18/code/<full-commit>/code.tar.gz, verified with rclone check.
scripts/box_a/package_code.sh --commit integration

# Ledger-derived caps for Box A (3 h allocation); refused => STOP, do not create.
eval "$(python3 scripts/box_a/budget_guard.py plan \
    --ledger ~/cerberus-results/hyperstack/ledger.jsonl --box-hours 3 --track s18)"

# Same provider/flavour flow as docs/dev_machine.md §3; n3-L40x1-bigroot only; H100 refused.
# Never pass --cidr: the wrapper's CIDR check refuses 0.0.0.0/0 and any non-/32 rule.
scripts/host/hyperstack_up.sh --name cerberus-s18-box-a --flavor n3-L40x1-bigroot \
  --hours 3 --key-name s18q-key --ssh-key "$HYPERSTACK_SSH_KEY"
# Confirm: "key pair s18q-key", "creating cerberus-s18-box-a (... SSH from <your ip>/32)".
scripts/host/hyperstack_status.sh cerberus-s18-box-a
# The floating IP is the wrapper's last stdout line (or read it from hyperstack_status.sh --json).
```

Copy the two small code-less bootstrap helpers over the dedicated key and write ONLY the four R2 variables to
a mode-600 `~/.r2env` via ssh stdin (never argv, never `.env`, never a non-R2 key):

```bash
VM_IP=<floating IP printed by hyperstack_up.sh>
scp -i "$HYPERSTACK_SSH_KEY" -o IdentitiesOnly=yes scripts/box_a/r2_transfer.py scripts/box_a/bootstrap_box.sh \
  "ubuntu@$VM_IP:cerberus-tools/"
umask 077
ssh -i "$HYPERSTACK_SSH_KEY" -o IdentitiesOnly=yes "ubuntu@$VM_IP" 'umask 077; cat > ~/.r2env' \
  < <(grep -E '^R2_(ACCOUNT_ID|ACCESS_KEY_ID|SECRET_ACCESS_KEY|BUCKET)=' .env)
```

On the VM (fresh Ubuntu image; the commands below are host-side):

```bash
# 1. Driver: session-17 MEASURED recipe on the provider's R570 image (docs/gpu_validation_s17.md provisioning
#    note, outputs/s17_status/v.md:315-324; scripts/host/install_driver.sh is the generic runfile fallback for a
#    non-R570 image, do not substitute it here). Remove nvidia-persistenced with dpkg (apt purge hangs on this
#    image), force-purge every remaining 570 nvidia package except libnvidia-container, install 580 + extra,
#    ldconfig, reboot.
sudo nvidia-smi --query-gpu=name,driver_version --format=csv,noheader || true
sudo dpkg -r --force-depends nvidia-persistenced || true
PURGE="$(dpkg-query -W -f='${Package}\n' 2>/dev/null | grep -E '^(nvidia|libnvidia).*570' | grep -v '^libnvidia-container' || true)"
if [[ -n "$PURGE" ]]; then sudo dpkg -P --force-depends $PURGE || true; fi
sudo apt-get update -qq
sudo apt-get install -y --fix-broken nvidia-driver-580 libnvidia-extra-580
sudo ldconfig
sudo reboot
```

After the reboot (wait ~30 s for ssh; re-check the floating IP):

```bash
# Expected: NVIDIA L40, 580.196.11 (not 570.x); H100 must not be used.
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
ldconfig -p | grep -c libcuda                 # expect > 0 (box 3 had 0)
test -f /usr/share/vulkan/icd.d/nvidia_icd.json && echo vulkan-icd-ok
# Explicit image pull (35 GB): start it right after the driver gate/reboot (budget it inside 3.0 h):
nohup docker pull kevinkyawthiha/cerberus-remote-v6:v6-ga > ~/docker_pull.log 2>&1 &
while ! docker image inspect kevinkyawthiha/cerberus-remote-v6:v6-ga >/dev/null 2>&1; do sleep 30; done
# Container GPU gate (the image's default entrypoint is a service; override it):
docker run --rm --gpus all --entrypoint /isaac-sim/python.sh \
  kevinkyawthiha/cerberus-remote-v6:v6-ga -c \
  'import torch; print("GATE", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")'
# Expected: GATE True NVIDIA L40. Do not launch Kit before this prints True.

# 2. Tools: rclone >= 1.59 (must know provider Cloudflare) and ffmpeg.
sudo apt-get install -y ffmpeg curl unzip
if ! rclone version 2>/dev/null | grep -Eq '^rclone v1\.(5[9]|[6-9][0-9])'; then
  curl -fsSL https://rclone.org/install.sh | sudo bash
fi
rclone version | head -1
ffmpeg -version | head -1

# 3. Persistent startup window + code/bootstrap from R2 (R2_* from ~/.r2env only; no git clone, no .env).
echo 'CERBERUS_STARTUP_WINDOW_S=1500' | sudo tee -a /etc/environment >/dev/null
export CERBERUS_STARTUP_WINDOW_S=1500
cd ~/cerberus-tools
set -a; . ~/.r2env; set +a
python3 r2_transfer.py smoke --track leg
python3 bootstrap_box.sh --commit <FULL_INTEGRATION_SHA> --box a
unset R2_ACCESS_KEY_ID R2_SECRET_ACCESS_KEY || true
set +a
cd "$HOME/cerberus-robotics"
# Python deps that survive the --rm container: scipy into the mounted data dir; lejepa is pure python and is
# imported from the repo source via PYTHONPATH (no editable install needed). Never pip-install go2_parkour.
CERBERUS_GPUS=device=0 CERBERUS_CACHE_SUFFIX=-a CERBERUS_HOST_REPO="$HOME/cerberus-robotics" \
  CERBERUS_HOST_DATA="$HOME/cerberus-data" bash scripts/host/vm_container.sh \
  'cd /workspace/cerberus && /isaac-sim/python.sh -m pip install -q --target /workspace/cerberus-data/pydeps scipy'
# Expected: third_party/jeplo/training/lejepa + mid360.npy + data/assets/go2_arx5 present; pydeps/scipy present.
test -f data/assets/go2_arx5/go2_arx5.usd
test -f third_party/jeplo/training/go2_parkour/go2_parkour/sensor/scan_mode/mid360.npy
test -d "$HOME/cerberus-data/pydeps/scipy"

# 4. Scene assets on the box (CC BY-NC-SA, never committed; scoped R2 token needs worlds/grscenes/home read):
set -a; . ~/.r2env; set +a
CERBERUS_ON_POD=1 python3 scripts/fetch_grscenes_from_r2.py \
  --scene-id MV7J6NIKTKJZ2AABAAAAADQ8_usd --dest "$HOME/cerberus-data/scenes/grscenes/home"
unset R2_ACCESS_KEY_ID R2_SECRET_ACCESS_KEY || true
set +a
# If the closure reports unresolved assets, the operator fills them from the same bucket with the dedicated
# RCLONE_CONFIG_CR2_* env (built from the scoped token, never printed):
#   python3 scripts/host/fetch_scene_assets_r2.py --scene grscenes:MV7J6NIKTKJZ2AABAAAAADQ8_usd \
#     --category home --remote "CR2:<bucket>/worlds/grscenes" --dest "$HOME/cerberus-data/scenes/grscenes/home"

# 5. Scene asset check (needs pxr => container's Isaac interpreter, never the host python3):
CERBERUS_GPUS=device=0 CERBERUS_CACHE_SUFFIX=-a CERBERUS_HOST_REPO="$HOME/cerberus-robotics" \
  CERBERUS_HOST_DATA="$HOME/cerberus-data" bash scripts/host/vm_container.sh \
  'cd /workspace/cerberus && export TERM=xterm PYTHONPATH=/workspace/cerberus:/workspace/cerberus/third_party/jeplo/training/lejepa:/workspace/cerberus-data/pydeps && /workspace/isaaclab/isaaclab.sh -p scripts/check_scene_assets.py --scene grscenes:MV7J6NIKTKJZ2AABAAAAADQ8_usd --scenes-root /workspace/cerberus-data/scenes --out outputs/s18_status/box_a/scene_assets.json'
# expected exit 0, JSON {"passed": true, "problems": []}. If models/Materials are empty, re-fetch the scene
# before spending GPU minutes (docs/scene_catalogue.md / docs/scene_compiler.md).

# 6. Vulkan ERROR_INITIALIZATION_FAILED fallback: reboot and clear the Kit/shader caches, then retry.
#    sudo reboot
#    rm -rf "$HOME/cerberus-data/cache/shader"* "$HOME/cerberus-data/cache/kit"* "$HOME/.cache/nvidia" "$HOME/.nv"

# 7. Box-side poweroff timer (proven form from scripts/host/deadman_*): transient systemd-run --on-active,
#    armed AFTER the driver reboot (transient timers do not survive a reboot). It is a backup, not the deleter.
#    Compute remaining minutes to cap+10 min = (3.0 h + 10 min) from VM create time.
CAP_MIN=190; ELAPSED_MIN=$(( ( $(date +%s) - <VM_CREATE_EPOCH> ) / 60 )); REMAIN_S=$(( (CAP_MIN - ELAPSED_MIN) * 60 ))
[[ $REMAIN_S -gt 60 ]] || { echo "near cap: skip new work"; exit 1; }
sudo systemd-run --unit=s18-poweroff --on-active="${REMAIN_S}s" /usr/bin/systemctl poweroff
systemctl list-timers 's18-poweroff*' --no-pager      # must list NEXT time
# For a 10-16 h unattended Box B, also start the laptop heartbeat / VM dead-man if using it
# (scripts/host/hyperstack_heartbeat.sh, deadman_setup.sh, deadman_vm.sh); the laptop kill timer only fires
# while the laptop is up.

# 8. Also verify the container stack once before Box A (existing pattern; no training):
CERBERUS_GPUS=device=0 CERBERUS_CACHE_SUFFIX=-a bash scripts/host/vm_container.sh \
  'cd /workspace/cerberus && export TERM=xterm PYTHONPATH=/workspace/cerberus:/workspace/cerberus/third_party/jeplo/training/lejepa:/workspace/cerberus-data/pydeps ISAACLAB_PATH=/workspace/isaaclab && /workspace/isaaclab/isaaclab.sh -p scripts/env_report.py --output outputs/s18_status/box_a/stack_probe.json'
# expected: JSON written, pinned Sim 6.2 / Lab 3.0 / rsl-rl 5.5.1 / torch with CUDA; read the file, do not print secrets.
```

## 2. R2 box-side helper (credentials from environment only)

The helper `scripts/box_a/r2_transfer.py` reads `R2_ACCOUNT_ID`, `R2_ACCESS_KEY_ID`, `R2_SECRET_ACCESS_KEY`,
`R2_BUCKET` from the environment **only**, creates a mode-600 rclone config in a temp dir outside the repo, and
never prints those values. Put the four variables in the interactive VM shell / `~/.r2env` (mode 600, written
over ssh stdin; never `.env` in git). Uploads go under `s18/leg/` for this track.

```bash
cd "$HOME/cerberus-robotics"
set -a; . ~/.r2env; set +a
python3 scripts/box_a/r2_transfer.py smoke --track leg
# expected JSON: {"ok": true, "operation": "upload", "check": true, "track": "leg", "prefix": "s18/leg/box_a/smoke/"}
# This uploads one small JSON, verifies it with `rclone check`, removes the temporary config, and prints no values.
```

Use helper after every Box A/B step; small JSON/MD only (never source `.env` into a log or commit):

```bash
python3 scripts/box_a/r2_transfer.py upload outputs/s18_status/box_a/stepN.json s18/leg/box_a/stepN.json
# Documented existing-object keys on R2 (checked against s12b_publish.sh / s12b_r2.sh):
#   s12/b/jeplo/adapted_onnx/{policy,sensor_estimator}.onnx  (flat: no checkpoints/ subfolder)
#   s12/b/jeplo/ckpt_model_16199.pt and ckpt_model_15750.pt (also flat, NOT under checkpoints/)
# A prefix-scoped token (s18/*) cannot read s12/*: the code package puts both under
# s18/code/<commit>/ and bootstrap_box.sh unpacks them to $HOME/cerberus-data/s12b/jeplo/.
python3 scripts/box_a/r2_transfer.py fetch s12/b/jeplo/adapted_onnx "$HOME/cerberus-data/s12b/jeplo/adapted_onnx"
python3 scripts/box_a/r2_transfer.py fetch s12/b/jeplo/ckpt_model_16199.pt "$HOME/cerberus-data/s12b/jeplo/ckpt_model_16199.pt" --file
```

## 3. Box A — JEPLO Lab 3.0 smoke (cap 3.0 h)

Run all commands from `$HOME/cerberus-robotics` on the VM unless marked container. In container commands use the
repo mount `/workspace/cerberus` and data mount `/workspace/cerberus-data`. Every simulator command goes through
`scripts/host/vm_container.sh` and, inside it, `scripts/host/kit_retry.sh -- /workspace/isaaclab/isaaclab.sh -p`
(the wrapper retries the ~1/3 Kit startup SIGSEGV; `CERBERUS_STARTUP_WINDOW_S=1500` must be exported). Always
create the result directory and upload the step result after the step even if it fails.

The seven steps below can also be run in order by the thin orchestrator `scripts/box_a/run_box_a.sh`
(`bash scripts/box_a/run_box_a.sh --dry-run` prints the plan without executing; the real run writes each step
result under `outputs/s18_status/box_a/` and uploads small files after every step through
`scripts/box_a/r2_transfer.py`). The individual commands are kept here so the unattended agent can rerun a failed
step and inspect its exact log/JSON.

### Step 1 — launch wrapper + R2 upload smoke (time box 25 min)

```bash
cd "$HOME/cerberus-robotics"
export CERBERUS_STARTUP_WINDOW_S=1500
mkdir -p outputs/s18_status/box_a
python3 scripts/box_a/r2_transfer.py smoke --track leg
CERBERUS_GPUS=device=0 CERBERUS_CACHE_SUFFIX=-a bash scripts/host/vm_container.sh \
  'cd /workspace/cerberus && export TERM=xterm PYTHONPATH=/workspace/cerberus ISAACLAB_PATH=/workspace/isaaclab CERBERUS_STARTUP_WINDOW_S=1500 CERBERUS_ALLOW_BAD_DRIVER_RENDER=1 && python3 scripts/host/launch_probe.py --window 1500 --max-launches 10'
```

- **Expected:** R2 JSON has `"ok": true, "check": true`; launch log prints `LAUNCH PROBE: OK ...` and a
  timeline under `outputs/kit_logs/...`; no `LAUNCH_FAIL`. Save `outputs/launch_probe.csv` and the probe JSON.
- **Pass/fail:** pass = R2 smoke check exits 0 **and** launch probe exits 0 with `PROBE_OK`/`OK`.
- **Failure:** missing R2 vars → fix the VM shell variables (never print values); R2 403/provider error → use
  rclone >= 1.59; Kit crash → check `nvidia-smi` driver 580.x, Vulkan command in section 1 (reboot + clear
  shader cache), rerun the launch probe up to the 25 min box; if it never starts record failure and do not spend
  the rest of the cap.

### Step 2 — adapted v1 inference check (time box 20 min; information, not a gate)

```bash
cd "$HOME/cerberus-robotics"
python3 scripts/box_a/r2_transfer.py fetch s12/b/jeplo/adapted_onnx "$HOME/cerberus-data/s12b/jeplo/adapted_onnx"
CERBERUS_GPUS=device=0 CERBERUS_CACHE_SUFFIX=-a CERBERUS_STARTUP_WINDOW_S=1500 bash scripts/host/vm_container.sh \
  'cd /workspace/cerberus && export TERM=xterm PYTHONPATH=/workspace/cerberus ISAACLAB_PATH=/workspace/isaaclab CERBERUS_STARTUP_WINDOW_S=1500 && timeout 1200 bash scripts/host/kit_retry.sh -- /workspace/isaaclab/isaaclab.sh -p policy/locomotion/plugins/jeplo_lab3/deploy/v1_inference_check.py --headless --models /workspace/cerberus-data/s12b/jeplo/adapted_onnx --out outputs/s18_status/box_a/step2_v1_check.json --stand-steps 50 --walk-steps 150 --vx 0.6'
python3 scripts/box_a/r2_transfer.py upload outputs/s18_status/box_a/step2_v1_check.json s18/leg/box_a/step2_v1_check.json
```

- **Expected:** valid JSON with `"run_label": "MEASURED ..."`, `completed_steps == 200` (50 stand + 150 walk),
  `stand`/`walk` velocity summaries, `fell` false/true, and `observation_dump_step0` pieces.
- **Pass/fail:** information only (do not stop Box A if the robot falls). Record `fell`, walk velocity, and
  `dt_matches_env`.
- **If it fails, <= 30 min diagnosis:** run the diff switches one at a time against the Phase 0 pipeline:
  `--quat-order wxyz` (wrong-order detector), `--lidar-pattern fov_endpoints|bin_centres`,
  `--lidar-offset-quat legacy` (the old wrong WXYZ `(0,1,0,0)` vs the Lab 3.0 XYZW `(1,0,0,0)` fixed by
  `policy/locomotion/plugins/jeplo_lab3/deploy/v1_inference_check.py`; default `x180` is correct),
  `--lidar-projection spherical|ray_order` (spherical is unreliable with the `authors` half-bin pattern; use default `ray_order` or `--lidar-pattern bin_centres`),
  `--normalisation none`, `--joint-order runtime_slice` (wrong-order detector), `--action-scale 1.0`,
  `--action-offset zero`, `--dt 0.01`, and `--depth-delay-frames 1` (INFERRED-risk: training feeds the oldest two of
  three depth frames = one estimator-frame/100 ms delay, while the deployment default and `LegPolicyRunner` default
  use no delay; try 1 only as diagnosis). Stop at 30 min, record findings, continue.

### Step 3 — reproduction run, arm stowed, <= 30 min (time box 30 min)

The reproduction command comes from `policy/locomotion/plugins/jeplo_lab3/rl/README_box.md` and
`policy/locomotion/plugins/jeplo_lab3/rl/train_jeplo_lab3.py`; `--reproduction-mode` selects the stowed task id
`Isaac-Go2-Arx5-JeploLab3-v1`, v1 845-D observation and no arm payload events.

```bash
cd "$HOME/cerberus-robotics"
mkdir -p outputs/s18_status/box_a
CERBERUS_GPUS=device=0 CERBERUS_CACHE_SUFFIX=-a CERBERUS_STARTUP_WINDOW_S=1500 bash scripts/host/vm_container.sh \
  'cd /workspace/cerberus && export TERM=xterm PYTHONPATH=/workspace/cerberus ISAACLAB_PATH=/workspace/isaaclab CERBERUS_STARTUP_WINDOW_S=1500 CERBERUS_STARTED_MARKER="[train_jeplo_lab3]" && timeout 1800 bash scripts/host/kit_retry.sh -- /workspace/isaaclab/isaaclab.sh -p policy/locomotion/plugins/jeplo_lab3/rl/train_jeplo_lab3.py --task Isaac-Go2-Arx5-JeploLab3-v1 --reproduction-mode --num-envs 4096 --max-minutes 25 --seed 42 --run-name box_a_repro --throughput-json outputs/s18_status/box_a/step3_repro_throughput.json --headless' 2>&1 | tee outputs/s18_status/box_a/step3_train.log
```

Then compare the training curve with any Phase 0/adapted reference logs found in `outputs/scratch/s12/b/jeplo/`
and `docs/reports/` (TensorBoard `events.out.tfevents*` or exported JSON/CSV; if absent use sanity only):

```bash
# inside the container (python is the stack interpreter with torch/tensorboard; run from /workspace/cerberus)
python - <<'PY'
import glob, json, subprocess, os
ev = sorted(glob.glob("policy/locomotion/checkpoints/jeplo_lab3/**/events.out.tfevents*", recursive=True), key=os.path.getmtime)
if not ev:
    raise SystemExit("no tfevents found under checkpoints/jeplo_lab3")
cur = ev[-1]
refs = []
for pat in ("outputs/scratch/s12/b/jeplo/**/events.out.tfevents*", "docs/reports/**/events.out.tfevents*"):
    refs += glob.glob(pat, recursive=True)
cmd = ["python", "scripts/box_a/repro_compare.py", "--current", cur,
       "--out", "outputs/s18_status/box_a/step3_repro_compare.json"]
if refs:
    cmd += ["--reference", sorted(refs, key=os.path.getmtime)[-1], "--iteration", "50"]
subprocess.run(cmd, check=False)
print("curve:", cur, "reference:", refs[-1] if refs else None)
PY
python3 scripts/box_a/r2_transfer.py upload outputs/s18_status/box_a/step3_repro_compare.json s18/leg/box_a/step3_repro_compare.json
python3 scripts/box_a/r2_transfer.py upload outputs/s18_status/box_a/step3_repro_throughput.json s18/leg/box_a/step3_repro_throughput.json
```

- **Expected:** log prints `task=Isaac-Go2-Arx5-JeploLab3-v1 layout_arm_aware=False`, no arm-payload warning,
  finite losses (`surrogate`/`value`/`jepa_*`), no NaN/assert/traceback; `step3_repro_compare.json` has
  `sanity.checks.no_nans.pass == true`, `reward_rising.pass == true`, `episode_length_rising.pass == true`, and
  (if a tracking scalar exists) `tracking_error_falling.pass == true`; a throughput JSON appears after >=5 min.
- **Pass/fail:** pass = process exits 0, checkpoint written, `repro_compare.json` `sanity.pass == true` (reference
  comparison present if a Phase 0 log was found). This result is the reproduction sanity input to step 7.
- **Failure:** if the command fails or sanity is false, save log/JSON, diagnose for no more than 30 min total
  (layout/task/depth keys, epochs finite losses), then mark **scratch** for the step 7 decision and continue.
  If this 30-minute check fails a second time, use the R1 fallback only (section 4).

### Step 4 — untrained v2 export loaded as frozen leg policy in the hierarchical skill env (time box 20 min)

First generate the untrained v2 ONNX pair with the other track's script
`policy/locomotion/plugins/jeplo_lab3/rl/export_untrained_v2.py` (it is present after the integration merge; if
its flag spelling differs, use its `--help` and keep the pair in the same output directory):

```bash
cd "$HOME/cerberus-robotics"
CERBERUS_GPUS=device=0 CERBERUS_CACHE_SUFFIX=-a CERBERUS_STARTUP_WINDOW_S=1500 bash scripts/host/vm_container.sh \
  'cd /workspace/cerberus && export TERM=xterm PYTHONPATH=/workspace/cerberus ISAACLAB_PATH=/workspace/isaaclab CERBERUS_STARTUP_WINDOW_S=1500 && timeout 1200 bash scripts/host/kit_retry.sh -- /workspace/isaaclab/isaaclab.sh -p policy/locomotion/plugins/jeplo_lab3/rl/export_untrained_v2.py --out-dir outputs/s18_status/box_a/untrained_v2_onnx'
```

The skill env is `Cerberus-Go2Arx5-ArticulatedOpen-v0` in `policy/manipulation/skills/articulated_open/env_cfg.py`
(the box wrapper adds the Mid360 LiDAR and the leg bridge; `go2_arx5_stack/env_cfg.py` is the fixed-base pick/place
stack and is not used for walking). The frozen wrapper is `scripts/box_a/frozen_policy_in_skill_env.py`:

```bash
CERBERUS_GPUS=device=0 CERBERUS_CACHE_SUFFIX=-a CERBERUS_STARTUP_WINDOW_S=1500 bash scripts/host/vm_container.sh \
  'cd /workspace/cerberus && export TERM=xterm PYTHONPATH=/workspace/cerberus ISAACLAB_PATH=/workspace/isaaclab CERBERUS_STARTUP_WINDOW_S=1500 CERBERUS_STARTED_MARKER="[frozen-skill] stage=imports" && timeout 1200 bash scripts/host/kit_retry.sh -- /workspace/isaaclab/isaaclab.sh -p scripts/box_a/frozen_policy_in_skill_env.py --headless --models outputs/s18_status/box_a/untrained_v2_onnx --steps 100 --timeout-s 600 --out outputs/s18_status/box_a/step4_frozen_policy.json'
python3 scripts/box_a/r2_transfer.py upload outputs/s18_status/box_a/step4_frozen_policy.json s18/leg/box_a/step4_frozen_policy.json
```

- **Expected:** JSON `"status": "ok"`, `"ok": true`, `"steps_completed": 100`, `"last_stage_reached": "run_steps"`,
  `"actor_calls": 100`, `"estimator_calls": 20`, finite `last_action`; logs show every stage
  (`imports` → `launch_app` → `register_and_cfg` → `augment_env_cfg` → `load_models` → `make_env` → `reset` →
  `run_steps`). The watchdog writes JSON with `status: timeout` and the last reached stage.
- **Pass/fail:** pass = JSON ok and >= 100 steps completed (not just env construction). If failed/timeout, read
  `last_stage_reached`/`stages` in the uploaded JSON and the container log; do not retry blindly. Time box 20 min.

### Step 5 — articulation audit GPU stage (reference, do not rewrite; time box 20 min)

Follow `docs/articulation_audit_runbook.md` §2 exactly (CPU audit/overlay plan first, then the GPU stage command
using `scripts/host/articulation_gpu_audit.py --usd <scene>/start_result_interaction.usd --audit <audit.json>
--out-dir outputs/s18_status/box_a/articulation_gpu_results --headless` inside the same `vm_container.sh` +
`kit_retry.sh` wrapper). Use one interaction scene already checked in provisioning. Expected output: per-object
JSONs under the out-dir, available FP/contact fields as described in that runbook; record **GPU MEASURED** or
**NOT RUN** honestly (the contact bound is provisional per that doc). Time box 20 min; on failure upload the
error JSON/log and record NOT RUN; do not rewrite or debug the audit track's package here.

### Step 6 — reachable-pose set on the GPU (time box 15 min)

```bash
cd "$HOME/cerberus-robotics"
CERBERUS_GPUS=device=0 CERBERUS_CACHE_SUFFIX=-a CERBERUS_STARTUP_WINDOW_S=1500 bash scripts/host/vm_container.sh \
  'cd /workspace/cerberus && export TERM=xterm PYTHONPATH=/workspace/cerberus ISAACLAB_PATH=/workspace/isaaclab CERBERUS_STARTUP_WINDOW_S=1500 && timeout 900 bash scripts/host/kit_retry.sh -- /workspace/isaaclab/isaaclab.sh -p policy/locomotion/tasks/arm_aware_v2/gpu_contact_check.py --headless --config policy/locomotion/tasks/arm_aware_v2/configs/arm_aware_v2.yaml --out-dir outputs/arm_aware_v2/reachable_pose_set'
```

- **Expected:** `outputs/arm_aware_v2/reachable_pose_set/reachable_pose_set.npz` and manifest JSON with
  `"contact_check": "RUN"` and kept counts; file non-empty. Upload the manifest and small summary (not the npz
  unless small; large artifacts may stay local until final).
- **Pass/fail:** pass = npz + manifest exist and `contact_check == "RUN"`; failure = record log and mark NOT RUN.

### Step 7 — throughput projection and Box B route decision (time box 5 min)

Fetch the v1 checkpoint for the warm-start check (skip only if step 3's run already used one):

```bash
cd "$HOME/cerberus-robotics"
python3 scripts/box_a/r2_transfer.py fetch s12/b/jeplo/checkpoints "$HOME/cerberus-data/s12b/jeplo/checkpoints"
# run the shape/load check inside the container (CPU torch; pick the adapted checkpoint actually present):
CERBERUS_GPUS=device=0 CERBERUS_CACHE_SUFFIX=-a bash scripts/host/vm_container.sh \
  'cd /workspace/cerberus && export TERM=xterm PYTHONPATH=/workspace/cerberus && python3 scripts/box_a/check_warm_start.py --checkpoint /workspace/cerberus-data/s12b/jeplo/checkpoints/ckpt_model_16199.pt --out outputs/s18_status/box_a/step7_warm_start_check.json'
# projection (host python; reads the throughput JSON written by step 3):
python3 scripts/box_a/box_b_projection.py \
  --throughput-json outputs/s18_status/box_a/step3_repro_throughput.json \
  --warm-start-json outputs/s18_status/box_a/step7_warm_start_check.json \
  --repro-compare-json outputs/s18_status/box_a/step3_repro_compare.json \
  --out-json outputs/s18_status/box_a/step7_box_b_projection.json \
  --out-md outputs/s18_status/box_a/step7_box_b_projection.md
cp outputs/s18_status/box_a/step7_box_b_projection.json outputs/s18_status/box_a_box_b_projection.json
cp outputs/s18_status/box_a/step7_box_b_projection.md outputs/s18_status/box_a_box_b_projection.md
python3 scripts/box_a/r2_transfer.py upload outputs/s18_status/box_a/step7_box_b_projection.json s18/leg/box_a/step7_box_b_projection.json
python3 scripts/box_a/r2_transfer.py upload outputs/s18_status/box_a/step7_box_b_projection.md s18/leg/box_a/step7_box_b_projection.md
```

- **Expected:** JSON has `decision.route` `warm_start` or `scratch`, `decision.cap_hours` 10.0 or 16.0,
  `box_b.train_max_minutes` (cap minus 20 min eval reserve and setup), `steps_that_fit`, `updates_that_fit`, and
  the MD mirrors it. The agent fills the small files under `outputs/s18_status/` (JSON + MD).
- **Pass/fail:** pass = both files written and uploaded; decision rule is fixed: warm start **iff**
  `check_warm_start.json.loads == true` **and** `step3_repro_compare.json.sanity.pass == true`.

## 4. Box B — train/eval the arm-aware v2 candidate

Before any Box B step verify the Box A decision/cap and arm the budget controls. Never run `train_v2.py` (the
withdrawn blind-PPO fallback) for this route.

### 4.1 Budget / lifecycle rules

- Budget row: READ the coordinator's ONE wave `budget` row (never append per-box or budget rows). Before every
  create run `budget_guard.py plan --box-hours <BOX_HOURS> --track s18` and `eval` its output; a refusal is a
  STOP. Box B warm start (10 h) needs the remaining wave hours/USD; the `scratch` projection marks
  `requires_coordinator_approval: true` and `stop_and_report: true` — STOP and request an explicit top-up row,
  never create the 16 h box on the wave-1 row.
- Stop experiments at **80% of the active cap** (8 h for 10 h warm-start; 12.8 h for 16 h scratch); report
  current metrics/artifacts to R2 and stop starting new work.
- Schedule poweroff at **cap + 10 min** from box start with the proven transient form (re-armed AFTER any
  reboot, e.g. the driver reboot; transient timers do not survive reboots):
  `sudo systemd-run --unit=s18-poweroff --on-active=$(( (CAP_MINUTES + 10 - ELAPSED_MIN) * 60 ))s /usr/bin/systemctl poweroff`
  then verify with `systemctl list-timers 's18-poweroff*' --no-pager`. Never use `shutdown -h 610` (invalid
  format). The box-side poweroff is a backup, not a deleter; the Hyperstack `--hours <BOX_HOURS>` kill timer
  armed by `hyperstack_up.sh` is the deleter (it calls `hyperstack_kill.sh`, canceling timers on the laptop).
- Keep the laptop awake/unattended: the laptop kill timer only fires while the laptop is up; for a 10–16 h
  Box B use the existing heartbeat/dead-man (`scripts/host/hyperstack_heartbeat.sh`, `deadman_setup.sh`,
  `deadman_vm.sh`) or a sleep inhibitor as documented there.
- Record small per-step/box status under `outputs/s18_status/box_a/` and upload to `s18/leg/box_b/`; no
  per-box ledger row.
- **Box A -> Box B lifecycle (one live VM at a time allowed by the wrapper):** after Box A step 7 (and the new
  3b/3c steps) uploads are verified, delete Box A (`scripts/host/hyperstack_down.sh cerberus-s18-box-a`),
  verify it is gone (`hyperstack_kill.sh --check cerberus-s18-box-a` -> "already gone", `hyperstack_status.sh
  --json` -> `"vms": []`), THEN create Box B as a fresh box with the same flow (`budget_guard.py --box-hours 10`
  for warm start, `hyperstack_up.sh --name cerberus-s18-box-b --flavor n3-L40x1-bigroot --hours 10 --key-name
  s18q-key --ssh-key "$HYPERSTACK_SSH_KEY"`, same driver recipe/reboot/gate/poweroff). Box B gets its own
  driver + reboot + `bootstrap_box.sh --box b` (fetches the same `s18/code/<commit>/` package + the required
  `reachable_pose_set.npz` from `s18/leg/box_a/step6_reachable_pose_set.npz`; `--box b` fails loudly if the npz
  is missing), plus the scene fetch + pydeps step from section 1. Do NOT reuse Box A's box for training (its
  3 h kill timer would delete it 1 h into Box B).
- At the end of each box: upload final artifacts; delete via `scripts/host/hyperstack_down.sh <name>`; verify
  with `scripts/host/hyperstack_kill.sh --check <name>` (expect "already gone"), `scripts/host/hyperstack_status.sh
  --json` (expect `"vms": []`), and list the firewall rules (the SSH rule is part of the VM payload and is
  deleted with the VM; confirm zero):
  `( set -a; . ./.env; set +a; python3 scripts/host/hyperstack_api.py get /core/firewalls )` — run inside a
  subshell so no secret enters the shell; `hyperstack_api.py` redacts the output. Record the deleted VM
  id/name and "firewall rules: 0" in the final status/report.

### 4.2 Train command (`rl/train_jeplo_lab3.py`, cap sized with 20 min eval reserve)

Use the route from step 7. For **warm start** (10 h cap), resume from the adapted v1 checkpoint; for scratch
(16 h cap), omit `--resume-checkpoint`. Set `--max-minutes` from `box_b_projection.json` (cap minus 20 min eval
reserve and 0.3 h setup) and `--max-iterations` to the total target (JEPLO semantics: total target; a real run
from scratch needs e.g. 17000, warm-start target = 16200 + extra iterations; do not use a small number after a
warm start unless you intend to stop there). Export ONNX on save: copy the YAML config and set
`training.export_onnx_on_save: true` and a run-specific `training.max_total_iterations` (keep all other values).

```bash
cd "$HOME/cerberus-robotics"
mkdir -p outputs/s18_status/box_a
cp policy/locomotion/plugins/jeplo_lab3/configs/jeplo_lab3_cts.yaml outputs/s18_status/box_a/jeplo_box_b.yaml
# edit only export_onnx_on_save: true (and max_total_iterations to the planned total) in that copied YAML
python3 - <<'PY'
import json
from pathlib import Path
p = json.loads(Path("outputs/s18_status/box_a/step7_box_b_projection.json").read_text())
print("route", p["decision"]["route"], "cap", p["decision"]["cap_hours"], "max_minutes", p["box_b"]["train_max_minutes"], "updates_fit", p["box_b"]["updates_that_fit"])
PY
# WARM START (use only if route == warm_start; cap 10 h):
RESUME="--resume-checkpoint /workspace/cerberus-data/s12b/jeplo/checkpoints/ckpt_model_16199.pt"
# SCRATCH (cap 16 h): unset RESUME -> omit the flag.
CERBERUS_GPUS=device=0 CERBERUS_CACHE_SUFFIX=-a CERBERUS_STARTUP_WINDOW_S=1500 bash scripts/host/vm_container.sh \
  'cd /workspace/cerberus && export TERM=xterm PYTHONPATH=/workspace/cerberus ISAACLAB_PATH=/workspace/isaaclab CERBERUS_STARTUP_WINDOW_S=1500 CERBERUS_STARTED_MARKER="[train_jeplo_lab3]" && bash scripts/host/kit_retry.sh -- /workspace/isaaclab/isaaclab.sh -p policy/locomotion/plugins/jeplo_lab3/rl/train_jeplo_lab3.py --task Isaac-Go2-Arx5-JeploLab3-ArmAware-v2 --config outputs/s18_status/box_a/jeplo_box_b.yaml --num-envs 4096 --max-minutes <MAX_MINUTES_FROM_PROJECTION> --seed 42 --run-name s18_box_b_v2 --throughput-json outputs/s18_status/box_a/box_b_throughput.json --headless <RESUME_OR_EMPTY>'
```

`<MAX_MINUTES_FROM_PROJECTION>` is `box_b.train_max_minutes` from step 7 (warm 10 h: 550 min; scratch 16 h:
910 min). Log the run under `outputs/s18_status/box_a/box_b_train.log`; after each checkpoint/window upload small
params/throughput/status JSONs via `r2_transfer.py` to `s18/leg/box_b/`. Expected warm-start log includes
`[warm-start] ... expanded_policy_keys ... optimizer_state_loaded: False`; scratch starts at iteration 0.

### 4.3 Baselines BEFORE v2 eval (required baseline JSON)

Write the Phase 0 arm-stowed numbers beside the gate thresholds **before** evaluating v2; the fixed gate spec is
`policy/locomotion/eval/arm_motion_stability_spec.yaml` and `verdict()` refuses without this baseline. The
required schema (from that spec):

```json
{
  "eval_protocol": "arm_motion_stability_v2",
  "velocity_tracking_error": "<PHASE0_ARM_STOWED_VELOCITY_ERROR>",
  "push_recovery_curve": {"0N@levelflat": "<value>", "...": "<value>"},
  "arm_stowed_v1": {"no_fall_rate": "<value>", "velocity_tracking_error": "<value>", "env_episodes": 4096}
}
```

Produce the Phase 0 push-recovery CSV with the existing sweep (same grid as the gate docs; never rewrite it):

```bash
P="/workspace/isaaclab/isaaclab.sh -p"
$P policy/locomotion/eval/push_recovery_eval.py --task Isaac-Velocity-Flat-Unitree-Go2-Arx5-ArmAware-Cerberus-Play-v2 \
  --checkpoint <V1_ARM_STOWED_CKPT.pt> --headless --magnitudes 0,40,80,120,160,200 --trials_per_cell 100 \
  --output outputs/s18_status/box_a/phase0_push_recovery.csv
# Evaluate the Phase 0 arm-stowed v1 baseline through the same arm-motion eval protocol and write
# outputs/s18_status/box_a/phase0_baseline.json with the schema above (run after Box A/eval script exists;
# the required baseline fields are enforced by arm_motion_stability_eval.py).
```

### 4.4 Eval commands (paths of the other track's scripts)

- Acceptance eval: `policy/locomotion/plugins/jeplo_lab3/rl/eval/eval_jeplo_lab3.py` (written by the jrl track;
  args mirror the spec: `--checkpoint <V2_CKPT.pt> --baseline-json outputs/s18_status/box_a/phase0_baseline.json
  --arm-stowed --arm-interface joint_targets --num-envs/episodes >= 4096 --output outputs/s18_status/box_a/eval_v2.json`
  — inspect `--help` for exact flag spellings; it reuses `arm_motion_stability_spec`/`arm_eval_core`, refuses
  without baseline, and wires the push-recovery CSV). Run both the v2 main eval and the arm-stowed v1 comparison.
- Capability sweep: `policy/locomotion/plugins/jeplo_lab3/rl/eval/measure_capability.py` (other track; same
  schema as `configs/capabilities/jeplo_adapted.yaml`, writes a new `configs/capabilities/...` or output YAML;
  measure, do not assume the old 0.5 m/s minimum).
- Joint-target variant: eval with `--arm-interface joint_targets` / `--joint-target-interface`, >=256
  env-episodes; push the output JSON as `--joint-target-json` into the main eval.
- Push recovery: the existing `policy/locomotion/eval/push_recovery_eval.py` command in 4.3 (reuse, do not
  rewrite); pass its CSV to `--push-recovery-csv` in the main v2 eval.
- After every eval, upload the small JSON/CSV to R2 under `s18/leg/box_b/eval/` and record the label
  MEASURED (sim) in the ledger/status.

### 4.5 Freeze/export as `go2_arx5_locomotion_v2_candidate`

With `training.export_onnx_on_save: true`, the runner writes `exported/policy.onnx` and
`exported/sensor_estimator.onnx` beside each checkpoint (or run the runner's ONNX export for the final
checkpoint). Freeze the final pair as the named candidate:

```bash
RUN_DIR="$(ls -dt policy/locomotion/checkpoints/jeplo_lab3/*/* | head -1)"
mkdir -p outputs/candidates/go2_arx5_locomotion_v2_candidate
cp "$RUN_DIR"/exported/policy.onnx "$RUN_DIR"/exported/sensor_estimator.onnx outputs/candidates/go2_arx5_locomotion_v2_candidate/
cp "$RUN_DIR"/model_*.pt outputs/candidates/go2_arx5_locomotion_v2_candidate/ 2>/dev/null || true
python3 scripts/box_a/r2_transfer.py upload outputs/candidates/go2_arx5_locomotion_v2_candidate s18/leg/box_b/candidate/go2_arx5_locomotion_v2_candidate/
```

Upload the frozen candidate and final eval/baseline JSONs; never label it "learned arm-aware v2 passed the gate"
unless the fixed gate verdict is `pass` and the adversarial gate remains labelled **NOT RUN**.

### 4.6 One-retry and FAIL BRANCH

After a failed gate exactly one retry is allowed with one documented change (longer schedule within the cap, or
enable `base_tilt_tolerance` in `policy/locomotion/tasks/arm_aware_v2/configs/arm_aware_v2.yaml`). If it still
fails, ship/report the arm-stowed v1 as **"arm-blind base"** and do not claim a learned arm-aware v2 passed.

### 4.7 R1 fallback (only after a repeat 30-minute reproduction check fails)

`scripts/host/jeplo_pinned_env_build.sh` (60-minute time box, logged, idempotent; pins Python 3.11 +
Isaac Lab 2.3.2.post1/Sim 5.1/torch 2.7.0 + authors' editable packages). Run only if the R2 route's 30-minute
check fails a second time; run inside `vm_container.sh` as in `docs/jeplo_pinned_env_fallback.md`, then use the
exported ONNX pair only (checkpoints are cross-version and not portable). Record the R1 fallback and its
NOT RUN/MEASURED state.

## 5. UNTESTED IN SIMULATOR / NOT RUN

- All simulator commands in this runbook (steps 1–6 and Box B training/eval/freeze) are **NOT RUN** here.
- CPU-MEASURED helpers: `scripts/box_a/repro_compare.py`, `scripts/box_a/box_b_projection.py`,
  `scripts/box_a/r2_transfer.py`, `scripts/box_a/check_warm_start.py` (fake/CPU tests only; check_warm_start
  CPU torch tests need torch on the box), `scripts/box_a/frozen_policy_in_skill_env.py` parser/pure helpers.
- `scripts/box_a/frozen_policy_in_skill_env.py` simulator path and the skill-env leg bridge are
  **UNTESTED IN SIMULATOR**.
- `scripts/box_a/run_box_a.sh` orchestration is dry-run tested on CPU only; the real run is **NOT RUN**.
