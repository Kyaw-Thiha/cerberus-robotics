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
- Box A cap: **3.0 h** from box start (steps in order 1, 2, 3, 6, 3b, 3c, 4, 5, 7 below). Track elapsed time; write step JSONs even on failure.
- Box B cap: **10 h if warm start** (v1 checkpoint loads through `rl/checkpoint_io` + `expand_first_layer` and
  the Box A reproduction run is sane), else **16 h scratch**. The rule is fixed in the projection JSON/MD.
- Budget stop: at **80% of the active cap**, stop new experiments and report the current state. A box-side
  poweroff timer is armed at **cap + 10 min** (section 3). A box-side timer does NOT guarantee deletion/billing
  stop (INFERRED); the Hyperstack `--hours` kill timer is the deleter and the laptop must stay up for it.
- Cloud flow: same provider as the last GPU sessions; flavour **`n3-L40x1-bigroot`**; **H100 refused**; SSH
  ingress from the operator's current IPv4 `/32` only; dedicated keypair **`s18q-key`**.
- Ledger: the coordinator runs this ONE-TIME command before Box A (the agent never appends ledger rows):

  ```bash
  printf '%s\n' '{"ts":"<UTC_TS>","action":"budget","name":"cerberus-s18-wave1","track":"s18","cap_usd":16.4,"hours_cap":15.0}' >> ~/cerberus-results/hyperstack/ledger.jsonl
  ```

  Wave 1 is 16.4 USD / 15 h (Box A 3 + Box B 10 + Box C 2). `budget_guard.py plan` prints exactly three export
  lines on success (rc 0):
  `export HYPERSTACK_MAX_HOURS=<BOX_HOURS>`,
  `export HYPERSTACK_TOTAL_HOURS=<baseline_hours+15.0>`,
  `export HYPERSTACK_TOTAL_SPEND=<baseline_usd+16.40>`
  (on the 2026-12-16 ledger with `--box-hours 3`: `export HYPERSTACK_MAX_HOURS=3`,
  `export HYPERSTACK_TOTAL_HOURS=80.346667`, `export HYPERSTACK_TOTAL_SPEND=89.13`). Without that row it exits 3
  and prints to stderr exactly:
  `[budget-guard] REFUSED: no budget row in the ledger (track='s18', wave=None); STOP and ask the coordinator to append ONE wave budget row (do not append per-box rows)`.
  The agent only reads the row; before every create: `eval "$(python3 scripts/box_a/budget_guard.py plan --ledger ~/cerberus-results/hyperstack/ledger.jsonl --box-hours <BOX_HOURS> --track s18)"`; non-zero => STOP.
- `box_b_projection.py` marks `route == scratch` with `requires_coordinator_approval: true` /
  `stop_and_report: true`: **STOP** and request an explicit top-up row from the coordinator (do not
  auto-provision the 16 h box on the wave-1 row, which only covers 15 h total).
- Deploy-side occlusion parity (CPU-tested, **UNTESTED IN SIMULATOR**): training blanks arm-occluded depth pixels
  to the JEPLO no-hit value (1.0); deployment now applies the same optional `arm_occlusion_mask_fn` in
  `LegPolicyRunner` (`policy/locomotion/plugins/jeplo_lab3/deploy/jepa_encoder_infer.py`), built from
  `policy/locomotion/analysis/arm_lidar_blocking/dynamic_mask.py` and fed the measured arm joint positions
  **by name**. Default **OFF** for v1 (arm stowed) and **ON** for v2; pass `arm_occlusion=False` to disable or a
  custom callable to override. Tested on CPU with a synthetic pose; no simulator run.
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
  'cd /workspace/cerberus && /isaac-sim/python.sh -m pip install -q --no-deps --target /workspace/cerberus-data/pydeps scipy'
# Expected: third_party/jeplo/training/lejepa + mid360.npy + data/assets/go2_arx5 present; pydeps/scipy present.
# Verify the container numpy is NOT shadowed by pydeps (must print the image numpy path, not pydeps/numpy):
CERBERUS_GPUS=device=0 CERBERUS_CACHE_SUFFIX=-a CERBERUS_HOST_REPO="$HOME/cerberus-robotics" \
  CERBERUS_HOST_DATA="$HOME/cerberus-data" bash scripts/host/vm_container.sh \
  'cd /workspace/cerberus && PYTHONPATH=/workspace/cerberus:/workspace/cerberus/third_party/jeplo/training/lejepa:/workspace/cerberus-data/pydeps /isaac-sim/python.sh -c "import numpy, scipy; print(numpy.__file__); print(scipy.__file__); assert \"pydeps/numpy\" not in numpy.__file__"'
test -f data/assets/go2_arx5/go2_arx5.usd
test -f third_party/jeplo/training/go2_parkour/go2_parkour/sensor/scan_mode/mid360.npy
test -d "$HOME/cerberus-data/pydeps/scipy"

# 4. Scene assets on the box (CC BY-NC-SA, never committed; scoped R2 token needs worlds/grscenes/home read).
#    Scene env.sh from fetch_grscenes_from_r2.py contains the HOST path; inside the container the material
#    path is /workspace/cerberus-data/scenes/grscenes/home/Materials -> every container command exports
#    MDL_SYSTEM_PATH=/workspace/cerberus-data/scenes/grscenes/home/Materials (do NOT source the host env.sh).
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
  'cd /workspace/cerberus && export TERM=xterm MDL_SYSTEM_PATH=/workspace/cerberus-data/scenes/grscenes/home/Materials PYTHONPATH=/workspace/cerberus:/workspace/cerberus/third_party/jeplo/training/lejepa:/workspace/cerberus-data/pydeps && /workspace/isaaclab/isaaclab.sh -p scripts/check_scene_assets.py --scene grscenes:MV7J6NIKTKJZ2AABAAAAADQ8_usd --scenes-root /workspace/cerberus-data/scenes --out outputs/s18_status/box_a/scene_assets.json'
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

# 8. Also verify the container stack once before Box A (existing pattern; no training). The orchestrator
#    runs this as a recorded result JSON (stack_probe.json) inside step 1:
CERBERUS_GPUS=device=0 CERBERUS_CACHE_SUFFIX=-a bash scripts/host/vm_container.sh \
  'cd /workspace/cerberus && export TERM=xterm MDL_SYSTEM_PATH=/workspace/cerberus-data/scenes/grscenes/home/Materials PYTHONPATH=/workspace/cerberus:/workspace/cerberus/third_party/jeplo/training/lejepa:/workspace/cerberus-data/pydeps ISAACLAB_PATH=/workspace/isaaclab && /workspace/isaaclab/isaaclab.sh -p scripts/env_report.py --output outputs/s18_status/box_a/stack_probe.json'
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

Run all commands from `$HOME/cerberus-robotics` on the VM unless marked host/container. In container commands
use the repo mount `/workspace/cerberus` and data mount `/workspace/cerberus-data`; export
`PYTHONPATH=/workspace/cerberus:/workspace/cerberus/third_party/jeplo/training/lejepa:/workspace/cerberus-data/pydeps`
(lejepa source + persistent scipy) and `MDL_SYSTEM_PATH=/workspace/cerberus-data/scenes/grscenes/home/Materials`
(container path, not the host path written into scene `env.sh`). **Interpreter rule:** every simulator-side Python command goes through
`/workspace/isaaclab/isaaclab.sh -p` inside the container (`scripts/host/vm_container.sh`), wrapped in
`scripts/host/kit_retry.sh --` only for Kit-launching steps (1–3, frozen skill in 4, GPU audit in 5, 6, 3b);
CPU-only helpers (untrained export, `repro_compare.py`, `check_warm_start.py`, CPU audit CLI) still run with
`/workspace/isaaclab/isaaclab.sh -p` inside the container (it has numpy/torch/yaml/pxr) but NOT through
`kit_retry` (a deterministic flag/shape error must not be retried as a launch crash). Host-side pure Python
(`run_box_a.sh`, `box_b_projection.py`, `r2_transfer.py`) uses the VM's `python3`. `launch_probe.py` is the
launch wrapper itself: run it plainly inside the container with `python3` (it invokes
`kit_retry.sh -- /workspace/isaaclab/isaaclab.sh -p` internally; never double-wrap it).

Always `set -a; . ~/.r2env; set +a` in shells that call R2, create the result directory and upload the step
result after every step even if it fails. The thin orchestrator `scripts/box_a/run_box_a.sh` runs steps in the
order **1, 2, 3, 6, 3b, 3c, 4, 5, 7** (step 6 generates the required `reachable_pose_set.npz` before step 3b
constructs any arm-aware env) with these rules, enforces the 80% wall-clock stop (`BOX_A_CAP_MINUTES=180`), writes every step JSON,
checks artifacts/tracebacks, and exits non-zero on any failure (including a `scratch` route needing approval).
`bash scripts/box_a/run_box_a.sh --dry-run` prints the plan without executing anything.

### Step 1 — launch wrapper + R2 upload smoke (time box 25 min)

```bash
cd "$HOME/cerberus-robotics"
export CERBERUS_STARTUP_WINDOW_S=1500
mkdir -p outputs/s18_status/box_a
python3 scripts/box_a/r2_transfer.py smoke --track leg
CERBERUS_GPUS=device=0 CERBERUS_CACHE_SUFFIX=-a bash scripts/host/vm_container.sh \
  'cd /workspace/cerberus && export TERM=xterm MDL_SYSTEM_PATH=/workspace/cerberus-data/scenes/grscenes/home/Materials PYTHONPATH=/workspace/cerberus:/workspace/cerberus/third_party/jeplo/training/lejepa:/workspace/cerberus-data/pydeps ISAACLAB_PATH=/workspace/isaaclab CERBERUS_STARTUP_WINDOW_S=1500 CERBERUS_ALLOW_BAD_DRIVER_RENDER=1 && python3 scripts/host/launch_probe.py --window 1500 --max-launches 10'
```

- **Expected:** R2 JSON has `"ok": true, "check": true`; log prints `LAUNCH PROBE: OK ...` and a timeline
  under `outputs/kit_logs/...`; no `LAUNCH_FAIL`. Save `outputs/launch_probe.csv` and the probe JSON.
- **Pass/fail:** pass = R2 smoke check exits 0 **and** launch probe exits 0 with `PROBE_OK`/`OK`.
- **Failure:** missing R2 vars → fix the VM shell variables (never print values); R2 403/provider error → scoped
  token cannot read that prefix (use the code package in `s18/code/<commit>/` or request scope); Kit crash →
  check `nvidia-smi` driver 580.x and Vulkan (section 1 reboot + clear shader cache), rerun the probe up to the
  25 min box; if it never starts record failure and do not spend the rest of the cap.

### Step 2 — adapted v1 inference check (time box 20 min; information, not a gate)

```bash
cd "$HOME/cerberus-robotics"
# Packaged by bootstrap_box.sh from s18/code/<commit>/ at $HOME/cerberus-data/s12b/jeplo/adapted_onnx.
# If missing, fallback fetch (documented flat key; scoped tokens may 403 -> use the package):
python3 scripts/box_a/r2_transfer.py fetch s12/b/jeplo/adapted_onnx "$HOME/cerberus-data/s12b/jeplo/adapted_onnx"
CERBERUS_GPUS=device=0 CERBERUS_CACHE_SUFFIX=-a CERBERUS_STARTUP_WINDOW_S=1500 bash scripts/host/vm_container.sh \
  'cd /workspace/cerberus && export TERM=xterm MDL_SYSTEM_PATH=/workspace/cerberus-data/scenes/grscenes/home/Materials PYTHONPATH=/workspace/cerberus:/workspace/cerberus/third_party/jeplo/training/lejepa:/workspace/cerberus-data/pydeps ISAACLAB_PATH=/workspace/isaaclab CERBERUS_STARTUP_WINDOW_S=1500 && timeout 1200 bash scripts/host/kit_retry.sh -- /workspace/isaaclab/isaaclab.sh -p policy/locomotion/plugins/jeplo_lab3/deploy/v1_inference_check.py --headless --models /workspace/cerberus-data/s12b/jeplo/adapted_onnx --out outputs/s18_status/box_a/step2_v1_check.json --stand-steps 50 --walk-steps 150 --vx 0.6'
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
  three depth frames = one estimator-frame/100 ms delay, while deployment default and `LegPolicyRunner` default
  use no delay; try 1 only as diagnosis). Stop at 30 min, record findings, continue.

### Step 3 — reproduction run, arm stowed, <= 35 min (time box 35 min)

The reproduction command comes from `policy/locomotion/plugins/jeplo_lab3/rl/README_box.md` and
`policy/locomotion/plugins/jeplo_lab3/rl/train_jeplo_lab3.py`; `--reproduction-mode` selects the stowed task id
`Isaac-Go2-Arx5-JeploLab3-v1`, v1 845-D observation and no arm payload events. `--max-minutes` starts after Kit
boot + env creation, so the outer timeout is 2400 s (not 1800 s) and `--max-minutes 20` fits the box.

```bash
cd "$HOME/cerberus-robotics"
mkdir -p outputs/s18_status/box_a
CERBERUS_GPUS=device=0 CERBERUS_CACHE_SUFFIX=-a CERBERUS_STARTUP_WINDOW_S=1500 bash scripts/host/vm_container.sh \
  'cd /workspace/cerberus && export TERM=xterm MDL_SYSTEM_PATH=/workspace/cerberus-data/scenes/grscenes/home/Materials PYTHONPATH=/workspace/cerberus:/workspace/cerberus/third_party/jeplo/training/lejepa:/workspace/cerberus-data/pydeps ISAACLAB_PATH=/workspace/isaaclab CERBERUS_STARTUP_WINDOW_S=1500 CERBERUS_STARTED_MARKER="[train_jeplo_lab3]" PYTHONUNBUFFERED=1 && timeout --kill-after=30s 2400 bash scripts/host/kit_retry.sh -- /workspace/isaaclab/isaaclab.sh -p policy/locomotion/plugins/jeplo_lab3/rl/train_jeplo_lab3.py --task Isaac-Go2-Arx5-JeploLab3-v1 --reproduction-mode --num-envs 4096 --max-minutes 20 --seed 42 --run-name box_a_repro --throughput-json outputs/s18_status/box_a/step3_repro_throughput.json --headless' 2>&1 | tee outputs/s18_status/box_a/step3_train.log
```

Then compare the training curve with any reference tfevents present (a fresh box's code package contains no
reference logs -> `outputs/scratch` and `docs/reports` have none, so this is sanity-only; the script reports
whether a reference was found):

```bash
CERBERUS_GPUS=device=0 CERBERUS_CACHE_SUFFIX=-a bash scripts/host/vm_container.sh \
  'cd /workspace/cerberus && export TERM=xterm MDL_SYSTEM_PATH=/workspace/cerberus-data/scenes/grscenes/home/Materials PYTHONPATH=/workspace/cerberus:/workspace/cerberus/third_party/jeplo/training/lejepa:/workspace/cerberus-data/pydeps ISAACLAB_PATH=/workspace/isaaclab && CUR=$(ls -t policy/locomotion/checkpoints/jeplo_lab3/*/*/events.out.tfevents* 2>/dev/null | head -1); [[ -n "$CUR" ]] || { echo "no tfevents found under checkpoints/jeplo_lab3"; exit 1; }; REF=$(find outputs/scratch docs/reports -name "events.out.tfevents*" 2>/dev/null | head -1 || true); ARGS=(--current "$CUR" --out outputs/s18_status/box_a/step3_repro_compare.json); [[ -n "$REF" ]] && ARGS+=(--reference "$REF" --iteration 50); /workspace/isaaclab/isaaclab.sh -p scripts/box_a/repro_compare.py "${ARGS[@]}"'
python3 scripts/box_a/r2_transfer.py upload outputs/s18_status/box_a/step3_repro_compare.json s18/leg/box_a/step3_repro_compare.json
python3 scripts/box_a/r2_transfer.py upload outputs/s18_status/box_a/step3_repro_throughput.json s18/leg/box_a/step3_repro_throughput.json
```

- **Expected:** log prints `task=Isaac-Go2-Arx5-JeploLab3-v1 layout_arm_aware=False`, no arm-payload warning,
  finite losses (`surrogate`/`value`/`jepa_*`), no NaN/assert/traceback; `step3_repro_compare.json` has
  `sanity.checks.no_nans.pass == true`, `reward_rising.pass == true`, `episode_length_rising.pass == true`, and
  (if a tracking scalar exists) `tracking_error_falling.pass == true`; a throughput JSON appears after >=5 min.
  `repro_compare.py` reads real tfevents values per tag (rsl-rl 5.5.1 writes ragged tags and `*/time` scalars;
  padding NaNs and `/time` tags are NOT counted as non-finite losses).
- **Pass/fail:** pass = process exits 0, checkpoint written, `repro_compare.json` `sanity.pass == true` (reference
  comparison present if a Phase 0 log was found). This result is the reproduction sanity input to step 7.
- **Failure:** if the command fails or sanity is false, save log/JSON, diagnose for no more than 30 min total
  (layout/task/depth keys, epochs finite losses), then record the failure; route `scratch` needs a coordinator
  top-up (section 4.1) — STOP and report rather than provisioning a 16 h box. If this 30-minute check fails a
  second time, use the R1 fallback only (section 4).

### Step 6 — reachable-pose set on the GPU (time box 15 min; REQUIRED for Box B)

```bash
cd "$HOME/cerberus-robotics"
CERBERUS_GPUS=device=0 CERBERUS_CACHE_SUFFIX=-a CERBERUS_STARTUP_WINDOW_S=1500 bash scripts/host/vm_container.sh \
  'cd /workspace/cerberus && export TERM=xterm MDL_SYSTEM_PATH=/workspace/cerberus-data/scenes/grscenes/home/Materials PYTHONPATH=/workspace/cerberus:/workspace/cerberus/third_party/jeplo/training/lejepa:/workspace/cerberus-data/pydeps ISAACLAB_PATH=/workspace/isaaclab CERBERUS_STARTUP_WINDOW_S=1500 && timeout --kill-after=30s 1200 bash scripts/host/kit_retry.sh -- /workspace/isaaclab/isaaclab.sh -p policy/locomotion/tasks/arm_aware_v2/gpu_contact_check.py --headless --config policy/locomotion/tasks/arm_aware_v2/configs/arm_aware_v2.yaml --out-dir outputs/arm_aware_v2/reachable_pose_set'
```

- **Expected:** `outputs/arm_aware_v2/reachable_pose_set/reachable_pose_set.npz` and manifest JSON with
  `"contact_check": "RUN"` and kept counts; file non-empty (~82 KB, 1024 poses; small enough to upload).
- **Pass/fail:** pass = npz + manifest exist and `contact_check == "RUN"`; failure = record log and mark NOT RUN.
  **This step is mandatory:** the arm-aware env raises `FileNotFoundError` at construction without the npz; Box B
  will not train. Upload the npz to `s18/leg/box_a/step6_reachable_pose_set.npz` (and the manifest JSON), and
  Box B `bootstrap_box.sh --box b` re-fetches it to the same repo path. CPU fallback if the GPU hook cannot run:
  `PYTHONPATH=. python3 policy/locomotion/tasks/arm_aware_v2/reachable_pose_set.py --out-dir outputs/arm_aware_v2/reachable_pose_set`
  (label `contact_check: NOT RUN`; the npz is still produced and required).

### Step 3b — build the arm-aware JEPLO envs + step-time smoke (time box 30 min total; per-task 5/5/5/15 min)

Preflight: step 6 must have produced `outputs/arm_aware_v2/reachable_pose_set/reachable_pose_set.npz`
(`test -f ...`; `ArmAwareEnvCfg` raises `FileNotFoundError` at construction without it). Runs the env track's
`policy/locomotion/plugins/jeplo_lab3/env/smoke_arm_aware.py` (CLI `--task --num-envs
--steps --out --headless`; imported after `AppLauncher`, UNTESTED IN SIMULATOR) for flat v1 (step-time baseline),
`Isaac-Go2-Arx5-JeploLab3-ArmAware-v2`, `Isaac-Go2-Arx5-JeploLab3-ArmAware-v2-JointTargets` at 16 envs x 200
random-action steps, then `...-ArmAware-v2` at 256 envs. It logs construct OK, obs shapes (1051 / `(2,25,60)`;
flat 845), first reset OK, finite checks and per-step wall time (warm-up excluded), and writes a JSON
(`cerberus.jeplo_lab3_env_smoke/1`) even on failure, written + flushed/fsynced **before** `simulation_app.close()`
(a clean run reports the JSON with `"ok": true`). The orchestrator runs all four under
`kit_retry.sh -- isaaclab.sh -p`. Per-task time boxes sum to 30 min (300/300/300/900 s = 5/5/5/15 min, <= 30 min
total in the orchestrator), and a Kit failure in one task is recorded and does not skip the remaining tasks.

```bash
cd "$HOME/cerberus-robotics"
SMOKE="policy/locomotion/plugins/jeplo_lab3/env/smoke_arm_aware.py"
for spec in \
  "Isaac-Go2-Arx5-JeploLab3-v1|16|step3b_flat_v1.json" \
  "Isaac-Go2-Arx5-JeploLab3-ArmAware-v2|16|step3b_arm_aware_v2.json" \
  "Isaac-Go2-Arx5-JeploLab3-ArmAware-v2-JointTargets|16|step3b_joint_targets.json" \
  "Isaac-Go2-Arx5-JeploLab3-ArmAware-v2|256|step3b_arm_aware_v2_256.json"; do
  IFS='|' read -r TASK NENV OUTNAME <<< "$spec"
  CERBERUS_GPUS=device=0 CERBERUS_CACHE_SUFFIX=-a CERBERUS_STARTUP_WINDOW_S=1500 bash scripts/host/vm_container.sh \
    "cd /workspace/cerberus && export TERM=xterm MDL_SYSTEM_PATH=/workspace/cerberus-data/scenes/grscenes/home/Materials PYTHONPATH=/workspace/cerberus:/workspace/cerberus/third_party/jeplo/training/lejepa:/workspace/cerberus-data/pydeps ISAACLAB_PATH=/workspace/isaaclab CERBERUS_STARTUP_WINDOW_S=1500 && timeout --kill-after=30s 900 bash scripts/host/kit_retry.sh -- /workspace/isaaclab/isaaclab.sh -p $SMOKE --headless --task $TASK --num-envs $NENV --steps 200 --out outputs/s18_status/box_a/$OUTNAME"
done
```

- **Pass/fail:** pass = all four commands exit 0, every JSON has `"ok": true`, `checks.policy_obs_shape` with
  width 1051 (arm-aware/joint_targets) or 845 (flat), depth shape `[N,2,25,60]`, `checks.obs_finite_all_steps`
  and `checks.obs_shape_all_steps` true, and `step_time_s.mean` finite. Failure = read `failures`/`error` in the
  JSON + log, record NOT RUN/failed and stop before Box B (the env track fixes env defects; do not patch the
  env from this track). The flat vs arm-aware overhead feeds step 7's projection.

### Step 3c — env sanity prints (joint stiffness / contact slots / delta mass) + overhead

Checks the sanity values required by `docs/jeplo_lab3_port/env_port_map.md` and `env/README_box.md` against the
3b reports and writes `step3c_env_sanity.json` plus `step3b_env_overhead.json` (consumed by
`box_b_projection.py --env-overhead-json`). Pure host python (stdlib only):

```bash
cd "$HOME/cerberus-robotics"
python3 scripts/box_a/check_env_sanity.py \
  --flat outputs/s18_status/box_a/step3b_flat_v1.json \
  --arm-aware outputs/s18_status/box_a/step3b_arm_aware_v2.json \
  --joint-targets outputs/s18_status/box_a/step3b_joint_targets.json \
  --arm-aware-256 outputs/s18_status/box_a/step3b_arm_aware_v2_256.json \
  --out outputs/s18_status/box_a/step3c_env_sanity.json \
  --overhead-out outputs/s18_status/box_a/step3b_env_overhead.json
python3 scripts/box_a/r2_transfer.py upload outputs/s18_status/box_a/step3c_env_sanity.json s18/leg/box_a/step3c_env_sanity.json
python3 scripts/box_a/r2_transfer.py upload outputs/s18_status/box_a/step3b_env_overhead.json s18/leg/box_a/step3b_env_overhead.json
```

- **Pass/fail:** pass = `step3c_env_sanity.json.pass == true`: for arm-aware/joint-targets
  `joint_stiffness_max_after_reset == 0.0` (gains written ONLY to explicit actuator tensors; never through sim
  writers), `contact_slots == 19` and `arm_contact_slots == 2` (plus valid counts), `delta_mass_nonzero == true`
  on non-Play tasks, `priv_width == 69` / policy obs 1051, `arm_occlusion_mask == true`; flat v1: priv 50 /
  obs 845 / occlusion mask false / stiffness 0 / delta mass nonzero. Any mismatch is printed per role and fails
  step 3c (record values, diagnose before Box B; do not continue claiming env sanity passed).

### Step 4 — untrained v2 export loaded as frozen leg policy in the hierarchical skill env (time box 20 min)

Generate the untrained v2 ONNX pair with the other track's script
`policy/locomotion/plugins/jeplo_lab3/rl/export_untrained_v2.py` (accepts both `--output-dir` and `--out-dir`).
Run it as ONE plain `/workspace/isaaclab/isaaclab.sh -p` invocation (CPU/torch only, no Kit boot, NO kit_retry):

```bash
cd "$HOME/cerberus-robotics"
CERBERUS_GPUS=device=0 CERBERUS_CACHE_SUFFIX=-a CERBERUS_STARTUP_WINDOW_S=1500 bash scripts/host/vm_container.sh \
  'cd /workspace/cerberus && export TERM=xterm MDL_SYSTEM_PATH=/workspace/cerberus-data/scenes/grscenes/home/Materials PYTHONPATH=/workspace/cerberus:/workspace/cerberus/third_party/jeplo/training/lejepa:/workspace/cerberus-data/pydeps ISAACLAB_PATH=/workspace/isaaclab && timeout --kill-after=30s 1200 /workspace/isaaclab/isaaclab.sh -p policy/locomotion/plugins/jeplo_lab3/rl/export_untrained_v2.py --output-dir outputs/s18_status/box_a/untrained_v2_onnx'
```

The skill env is `Cerberus-Go2Arx5-ArticulatedOpen-v0` in `policy/manipulation/skills/articulated_open/env_cfg.py`
(the box wrapper adds the Mid360 LiDAR and the leg bridge; `go2_arx5_stack/env_cfg.py` is the fixed-base pick/place
stack and is not used for walking). The frozen wrapper is `scripts/box_a/frozen_policy_in_skill_env.py`. Its
retry marker is `[frozen-skill] stage=register_and_cfg` (printed after `AppLauncher` returns; the old
`stage=imports` marker fired before Kit and defeated kit_retry):

```bash
CERBERUS_GPUS=device=0 CERBERUS_CACHE_SUFFIX=-a CERBERUS_STARTUP_WINDOW_S=1500 bash scripts/host/vm_container.sh \
  'cd /workspace/cerberus && export TERM=xterm MDL_SYSTEM_PATH=/workspace/cerberus-data/scenes/grscenes/home/Materials PYTHONPATH=/workspace/cerberus:/workspace/cerberus/third_party/jeplo/training/lejepa:/workspace/cerberus-data/pydeps ISAACLAB_PATH=/workspace/isaaclab CERBERUS_STARTUP_WINDOW_S=1500 CERBERUS_STARTED_MARKER="[frozen-skill] stage=register_and_cfg" PYTHONUNBUFFERED=1 && timeout 1200 bash scripts/host/kit_retry.sh -- /workspace/isaaclab/isaaclab.sh -p scripts/box_a/frozen_policy_in_skill_env.py --headless --models outputs/s18_status/box_a/untrained_v2_onnx --steps 100 --timeout-s 600 --out outputs/s18_status/box_a/step4_frozen_policy.json'
python3 scripts/box_a/r2_transfer.py upload outputs/s18_status/box_a/step4_frozen_policy.json s18/leg/box_a/step4_frozen_policy.json
python3 scripts/box_a/r2_transfer.py upload outputs/s18_status/box_a/untrained_v2_onnx/policy.onnx s18/leg/box_a/untrained_v2_onnx/policy.onnx
python3 scripts/box_a/r2_transfer.py upload outputs/s18_status/box_a/untrained_v2_onnx/sensor_estimator.onnx s18/leg/box_a/untrained_v2_onnx/sensor_estimator.onnx
```

- **Expected:** JSON `"status": "ok"`, `"ok": true`, `"steps_completed": 100`, `"last_stage_reached": "run_steps"`,
  `"actor_calls": 100`, `"estimator_calls": 20`, finite `last_action`; logs show every stage
  (`imports` → `launch_app` → `register_and_cfg` → `augment_env_cfg` → `load_models` → `make_env` → `reset` →
  `run_steps`). The wrapper inserts `policy/locomotion/plugins/jeplo_lab3` on `sys.path` so `from deploy import ...`
  works, and imports `policy.*` only after `AppLauncher`. The watchdog writes JSON with `status: timeout` and the
  last reached stage. The result JSON is written + flushed/fsynced **before** `simulation_app.close()` (close is
  last; a clean run reports `"status": "ok"`). `dcpc_channels_note` labels the frozen smoke's DCPC channels
  **zero-goal by construction** (goal == current EE): the 3 displacement channels are 0; do not read action
  quality from them. The wrapper attaches `mid360` via `env_cfg.scene.mid360` with a `__dict__` fallback
  (SF-8(a): declaring it on the skill env's scene cfg is a request to that track; see status REQUESTS).
- **Pass/fail:** pass = JSON ok and >= 100 steps completed (not just env construction). If failed/timeout, read
  `last_stage_reached`/`stages` in the uploaded JSON and the container log; do not retry blindly. Time box 20 min.

### Step 5 — articulation audit GPU stage (reference, do not rewrite; time box 20 min)

Follow `docs/articulation_audit_runbook.md` §2 exactly. The CPU audit/overlay plan needs yaml/pxr, so run it with
the Isaac interpreter (not host `python3`), then the GPU stage under the same `vm_container.sh` + `kit_retry.sh`
wrapper. The scene path is `.../scenes/${SCENE_ID}/start_result_interaction.usd` where `SCENE_ID` already ends in
`_usd` (no extra `_usd` suffix):

```bash
SCENE_ID=${BOX_A_SCENE_ID:-MV7J6NIKTKJZ2AABAAAAADQ8_usd}
SCENE_USD="/workspace/cerberus-data/scenes/grscenes/home/scenes/${SCENE_ID}/start_result_interaction.usd"
CERBERUS_GPUS=device=0 CERBERUS_CACHE_SUFFIX=-a bash scripts/host/vm_container.sh \
  "cd /workspace/cerberus && export TERM=xterm MDL_SYSTEM_PATH=/workspace/cerberus-data/scenes/grscenes/home/Materials PYTHONPATH=/workspace/cerberus:/workspace/cerberus/third_party/jeplo/training/lejepa:/workspace/cerberus-data/pydeps ISAACLAB_PATH=/workspace/isaaclab && timeout --kill-after=30s 600 /workspace/isaaclab/isaaclab.sh -p -m common.cerberus_worlds.compiler.articulation_audit.cli --usd '$SCENE_USD' --set-label 'GRScenes interaction $SCENE_ID' --out outputs/s18_status/box_a/step5_audit.json --overlay-out outputs/s18_status/box_a/step5_overlay_plan.json && timeout --kill-after=30s 900 bash scripts/host/kit_retry.sh -- /workspace/isaaclab/isaaclab.sh -p scripts/host/articulation_gpu_audit.py --usd '$SCENE_USD' --audit outputs/s18_status/box_a/step5_audit.json --out-dir outputs/s18_status/box_a/articulation_gpu_results --headless"
python3 scripts/box_a/r2_transfer.py upload outputs/s18_status/box_a/step5_audit.json s18/leg/box_a/step5_audit.json
```

- **Expected:** per-object JSONs under the out-dir, available FP/contact fields as described in that runbook;
  record **GPU MEASURED** or **NOT RUN** honestly (the contact bound is provisional per that doc). Time box 20 min;
  on failure upload the error JSON/log and record NOT RUN; do not rewrite or debug the audit track's package here.

### Step 7 — throughput projection and Box B route decision (time box 5 min)

The v1 warm-start checkpoint ships in the code package at `$HOME/cerberus-data/s12b/jeplo/ckpt_model_16199.pt`
(the flat key `s12/b/jeplo/ckpt_model_16199.pt` is what `s12b_publish.sh` actually published; there is no
`checkpoints/` folder). If the packaged file is missing, try the documented keys in order and fail loudly listing
them:

```bash
cd "$HOME/cerberus-robotics"
WARM="$HOME/cerberus-data/s12b/jeplo/ckpt_model_16199.pt"
if [[ ! -s "$WARM" ]]; then
  mkdir -p "$(dirname "$WARM")"
  for key in s12/b/jeplo/ckpt_model_16199.pt s12/b/jeplo/checkpoints/ckpt_model_16199.pt; do
    echo "trying R2 key $key"
    python3 scripts/box_a/r2_transfer.py fetch "$key" "$WARM" --file && [[ -s "$WARM" ]] && break
  done
  [[ -s "$WARM" ]] || { echo "ERROR: no v1 checkpoint; tried s12/b/jeplo/ckpt_model_16199.pt, s12/b/jeplo/checkpoints/ckpt_model_16199.pt"; exit 1; }
fi
# Shape/load check: CPU torch through the container's Isaac python (no Kit launch, no policy.locomotion import):
CERBERUS_GPUS=device=0 CERBERUS_CACHE_SUFFIX=-a bash scripts/host/vm_container.sh \
  'cd /workspace/cerberus && export TERM=xterm MDL_SYSTEM_PATH=/workspace/cerberus-data/scenes/grscenes/home/Materials PYTHONPATH=/workspace/cerberus:/workspace/cerberus/third_party/jeplo/training/lejepa:/workspace/cerberus-data/pydeps ISAACLAB_PATH=/workspace/isaaclab && timeout --kill-after=30s 300 /workspace/isaaclab/isaaclab.sh -p scripts/box_a/check_warm_start.py --checkpoint /workspace/cerberus-data/s12b/jeplo/ckpt_model_16199.pt --out outputs/s18_status/box_a/step7_warm_start_check.json'
# projection (host pure python; reads the throughput JSON written by step 3):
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
  `decision.setup_hours` 0.75, `decision.eval_reserve_minutes` 60.0, `throughput.arm_aware_overhead_ratio`
  (from step 3b/3c; 1.0 with `env_overhead_available: false` if 3b failed), `box_b.train_max_minutes`,
  `steps_that_fit`, `updates_that_fit`, and the MD mirrors it. A missing/false warm-start check is an **ERROR**
  in step 7 (not a silent `scratch`): STOP and inspect. If `decision.route == scratch`,
  `decision.stop_and_report` is true: STOP and request a coordinator top-up row before creating Box B.
- **Pass/fail:** pass = both files written and uploaded, `phase0_baseline.json` generated and uploaded inside
  step 7 (the orchestrator records it; a non-zero generator/upload fails step 7), the warm-start check exits 0,
  and the decision rule is fixed: warm start **iff** `check_warm_start.json.loads == true` **and**
  `step3_repro_compare.json.sanity.pass == true`.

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
- **Laptop-only budget + create command for Box B** (never run on Box B; the ledger path exists only on the
  operator laptop):
  ```bash
  eval "$(python3 scripts/box_a/budget_guard.py plan \
      --ledger ~/cerberus-results/hyperstack/ledger.jsonl --box-hours 10 --track s18)"
  scripts/host/hyperstack_up.sh --name cerberus-s18-box-b --flavor n3-L40x1-bigroot \
    --hours 10 --key-name s18q-key --ssh-key "$HYPERSTACK_SSH_KEY"
  ```
  (Use `--box-hours 16` only after the coordinator appends an explicit scratch top-up row.)
- **Box A -> Box B lifecycle (one live VM at a time allowed by the wrapper):** after Box A step 7 (and the new
  3b/3c steps) uploads are verified, delete Box A (`scripts/host/hyperstack_down.sh cerberus-s18-box-a`),
  verify it is gone (`hyperstack_kill.sh --check cerberus-s18-box-a` -> "already gone", `hyperstack_status.sh
  --json` -> `"vms": []`), THEN create Box B as a fresh box with the same flow (`budget_guard.py --box-hours 10`
  for warm start, `hyperstack_up.sh --name cerberus-s18-box-b --flavor n3-L40x1-bigroot --hours 10 --key-name
  s18q-key --ssh-key "$HYPERSTACK_SSH_KEY"`, same driver recipe/reboot/gate/poweroff). Box B gets its own
  driver + reboot + `bootstrap_box.sh --box b` (fetches the same `s18/code/<commit>/` package + the required
  `reachable_pose_set.npz` from `s18/leg/box_a/step6_reachable_pose_set.npz` + the step-7 projection
  `step7_box_b_projection.json` from `s18/leg/box_a/step7_box_b_projection.json`; `--box b` fails loudly if
  either is missing), plus the scene fetch + pydeps step from section 1. Do NOT reuse Box A's box for training (its
  3 h kill timer would delete it 1 h into Box B).
- At the end of each box: upload final artifacts; delete via `scripts/host/hyperstack_down.sh <name>`; verify
  with `scripts/host/hyperstack_kill.sh --check <name>` (expect "already gone"), `scripts/host/hyperstack_status.sh
  --json` (expect `"vms": []`), and list the firewall rules (the SSH rule is part of the VM payload and is
  deleted with the VM; confirm zero):
  `( set -a; . ./.env; set +a; python3 scripts/host/hyperstack_api.py get /core/firewalls )` — run inside a
  subshell so no secret enters the shell; `hyperstack_api.py` redacts the output. Record the deleted VM
  id/name and "firewall rules: 0" in the final status/report.

### 4.2 Train command (`scripts/box_a/run_box_b_train.sh` -> `rl/train_jeplo_lab3.py`)

Use the route from step 7. `scripts/box_a/run_box_b_train.sh` resolves every placeholder from
`outputs/s18_status/box_a/step7_box_b_projection.json` (uploaded by Box A step 7 to
`s18/leg/box_a/step7_box_b_projection.json`; a fresh Box B fetches it via `bootstrap_box.sh --box b`, and the
launcher's missing-file error names that R2 key and the fallback `r2_transfer.py fetch ... --file`):
- `--iterations <box_b.updates_that_fit>` uses the **NEW-iteration semantics** of `train_jeplo_lab3.py`
  (`--iterations N` = N iterations this run after a warm start; it ignores the completed counter). Do **not**
  pass `--max-iterations 17000`: with the real v1 warm start (`completed_iterations=16200`) that runs only 800
  iterations. For the scratch route it runs `updates_that_fit` new iterations from iteration 0.
- `--max-minutes <box_b.train_max_minutes>` = cap minus setup 0.75 h and the 60 min eval reserve.
- Warm start (`route == warm_start`): adds `--resume-checkpoint /workspace/cerberus-data/s12b/jeplo/ckpt_model_16199.pt`.
  Scratch (`route == scratch`): omits it and is REFUSED unless `--approved-scratch` is passed after the
  coordinator appends a top-up budget row.
- Base config `policy/locomotion/plugins/jeplo_lab3/configs/jeplo_lab3_cts.yaml` already has
  `export_onnx_on_save: true`; no YAML edit is required (if you copy it, keep every other value).

The launcher backgrounds the container command with `nohup`, writes `outputs/s18_status/box_b/box_b_train.log`
(wrapper/kit_retry stdout after exit), and updates a tail-able heartbeat file
`outputs/s18_status/box_b/box_b_train.heartbeat` every 60 s. While running, `kit_retry.py` writes the child's live
stdout to `outputs/kit_launches/attempt_NN.log` (replayed into the log only after exit), so tail that file and read
the run's tfevents for progress:

Box-side only (the ledger and `budget_guard.py plan` are **laptop-only** and are already run before Box B is
created; Box B never touches `~/cerberus-results/`):

```bash
cd "$HOME/cerberus-robotics"
mkdir -p outputs/s18_status/box_b
bash scripts/box_a/run_box_b_train.sh --dry-run        # inspect the exact resolved command
bash scripts/box_a/run_box_b_train.sh --background    # nohup; pid in outputs/s18_status/box_b/box_b_train.pid
# live views:
tail -f outputs/kit_launches/attempt_*.log
cat outputs/s18_status/box_b/box_b_train.heartbeat
ls -t policy/locomotion/checkpoints/jeplo_lab3/*/*/events.out.tfevents* | head -1
```

Expected warm-start log includes `[warm-start]` (`expanded_policy_keys ... optimizer_state_loaded: False`) and
`ITERATION PLAN ... NEW iterations this run = <updates_that_fit>`; scratch starts at iteration 0. After each
checkpoint/window upload small params/throughput/status JSONs via `r2_transfer.py` to `s18/leg/box_b/`.

### 4.3 Baselines BEFORE v2 eval (required baseline JSON)

Write the Phase 0 arm-stowed baseline JSON **before** evaluating v2; `eval_jeplo_lab3.py --baseline-json`
refuses without it and the fixed gate (`policy/locomotion/eval/arm_motion_stability_spec.yaml`) enforces the
required fields. Do not hand-type numbers and do not edit the thresholds. Generate the JSON from the recorded
Phase 0 numbers with the pure helper (label is **MEASURED-on-earlier-version**, not a measurement on this box):

```bash
cd "$HOME/cerberus-robotics"       # works on Box A or Box B (script is in the code package)
python3 scripts/box_a/make_phase0_baseline.py --out outputs/s18_status/box_a/phase0_baseline.json --print
python3 scripts/box_a/r2_transfer.py upload outputs/s18_status/box_a/phase0_baseline.json s18/leg/box_a/phase0_baseline.json
```

Required schema (validated by the eval runner; `arm_stowed_v1` is optional extra context):

```json
{
  "eval_protocol": "jeplo_lab3_acceptance_v1",
  "velocity_tracking_error": 0.1220,
  "push_recovery_curve": {"0.0N@level0": 0.88, "...": "18 cells (6 magnitudes x 3 levels) from GA retrain column"},
  "arm_stowed_v1": {"velocity_tracking_error": 0.1220, "env_episodes": 64, "no_fall_rate": null}
}
```

Recorded sources (all cited inside the JSON `sources` block):
- `velocity_tracking_error` **0.1220 m/s** - `outputs/scratch/s12/b/jeplo/report.md` "adapted@16200, arm off"
  (mean body-velocity error, 64 envs x 20 s, seed 1; JEPLO authors' Sim 5.1 stack).
- `push_recovery_curve` - `docs/reports/phase0_ga_parity.md` GA-retrain column: 0/40/80/120/160/200 N x
  terrain levels 0/4/8 (100 trials/cell), stored as success fractions with keys `"0.0N@level0"` ...
  `"200.0N@level8"` (the key format `load_push_recovery_curve_csv` builds).
- Capability envelope context - `configs/capabilities/jeplo_adapted.yaml` (0.5 m/s per-axis minimum etc.).
- Which Phase 0: the recorded earlier-version arm-stowed baseline (`ckpt_model_16199.pt` velocity error +
  GA-retrain push-recovery curve). If a later re-run on this box disagrees, report both; do not overwrite the
  recorded baseline to make a gate pass.

Re-running the push-recovery sweep on this box (existing `policy/locomotion/eval/push_recovery_eval.py`,
never rewritten) - container-wrapped with all placeholders defined:

```bash
cd "$HOME/cerberus-robotics"
V1_CKPT="/workspace/cerberus-data/s12b/jeplo/ckpt_model_16199.pt"       # packaged v1 arm-stowed checkpoint
CTR="cd /workspace/cerberus && export TERM=xterm MDL_SYSTEM_PATH=/workspace/cerberus-data/scenes/grscenes/home/Materials PYTHONPATH=/workspace/cerberus:/workspace/cerberus/third_party/jeplo/training/lejepa:/workspace/cerberus-data/pydeps ISAACLAB_PATH=/workspace/isaaclab CERBERUS_STARTUP_WINDOW_S=1500 CERBERUS_STARTED_MARKER='[push_recovery_eval]' PYTHONUNBUFFERED=1"
CERBERUS_GPUS=device=0 CERBERUS_CACHE_SUFFIX=-a bash scripts/host/vm_container.sh \
  "$CTR && timeout --kill-after=30s 3600 bash scripts/host/kit_retry.sh -- /workspace/isaaclab/isaaclab.sh -p policy/locomotion/eval/push_recovery_eval.py --task 'Isaac-Go2-Arx5-JeploLab3-Play-v1' --checkpoint '$V1_CKPT' --headless --magnitudes 0,40,80,120,160,200 --terrain_levels 0,4,8 --trials_per_cell 100 --output outputs/s18_status/box_b/phase0_push_recovery.csv"
python3 scripts/box_a/r2_transfer.py upload outputs/s18_status/box_b/phase0_push_recovery.csv s18/leg/box_b/phase0_push_recovery.csv
# If push_recovery_eval.py cannot load the JEPLO CTS checkpoint on this box (its documented rsl-rl/ONNX loader
# predates the CTS format), record NOT RUN with the exact error; do NOT substitute the withdrawn blind-PPO
# task and do NOT fabricate a curve - the recorded baseline above remains the Phase 0 reference.
```

The acceptance eval's push-recovery hook (`eval_jeplo_lab3.py` prints it, and the command can be run the same
container-wrapped way) reuses the same script; supply its CSV via `--push-recovery-csv` to the main v2 eval.

### 4.4 Eval commands (exact spellings from `eval_jeplo_lab3.py` / `measure_capability.py`)

Run inside the same `vm_container.sh` with `PYTHONPATH` and `/workspace/isaaclab/isaaclab.sh -p` (all are
Kit-launching -> wrap with `scripts/host/kit_retry.sh --`). `--num-episodes` (there is no `--num-envs`), and
`--arm-interface joint_targets` (there is no `--joint-target-interface`). The baseline JSON is REQUIRED
(section 4.3); the runner refuses without it. Upload each small JSON/CSV to `s18/leg/box_b/eval/`.

```bash
P="/workspace/isaaclab/isaaclab.sh -p"
CTR="cd /workspace/cerberus && export TERM=xterm MDL_SYSTEM_PATH=/workspace/cerberus-data/scenes/grscenes/home/Materials PYTHONPATH=/workspace/cerberus:/workspace/cerberus/third_party/jeplo/training/lejepa:/workspace/cerberus-data/pydeps ISAACLAB_PATH=/workspace/isaaclab CERBERUS_STARTUP_WINDOW_S=1500 CERBERUS_STARTED_MARKER='[eval_jeplo_lab3]' PYTHONUNBUFFERED=1"

# 1) v2 main acceptance eval (default arm interface ee_ik; 4096 env-episodes, capabilities envelope)
CERBERUS_GPUS=device=0 CERBERUS_CACHE_SUFFIX=-a bash scripts/host/vm_container.sh \
  "$CTR && timeout 3600 bash scripts/host/kit_retry.sh -- $P policy/locomotion/plugins/jeplo_lab3/rl/eval/eval_jeplo_lab3.py --checkpoint <V2_CKPT.pt> --baseline-json outputs/s18_status/box_a/phase0_baseline.json --num-episodes 4096 --seed 42 --output outputs/s18_status/box_b/eval_v2.json --headless"

# 2) arm-stowed v1 comparison on the same protocol (845-D flat arm-stowed task)
CERBERUS_GPUS=device=0 CERBERUS_CACHE_SUFFIX=-a bash scripts/host/vm_container.sh \
  "$CTR && timeout 3600 bash scripts/host/kit_retry.sh -- $P policy/locomotion/plugins/jeplo_lab3/rl/eval/eval_jeplo_lab3.py --checkpoint <V1_CKPT.pt> --arm-stowed --baseline-json outputs/s18_status/box_a/phase0_baseline.json --num-episodes 4096 --seed 42 --output outputs/s18_status/box_b/eval_v1_arm_stowed.json --headless"

# 3) joint-target variant (>= 256 env-episodes)
CERBERUS_GPUS=device=0 CERBERUS_CACHE_SUFFIX=-a bash scripts/host/vm_container.sh \
  "$CTR && timeout 2400 bash scripts/host/kit_retry.sh -- $P policy/locomotion/plugins/jeplo_lab3/rl/eval/eval_jeplo_lab3.py --checkpoint <V2_CKPT.pt> --arm-interface joint_targets --num-episodes 256 --seed 42 --baseline-json outputs/s18_status/box_a/phase0_baseline.json --output outputs/s18_status/box_b/eval_v2_joint_targets.json --headless"

# 4) re-run main v2 with the comparison pieces wired into the verdict
#    (--push-recovery-csv from the arm-stowed/v2 push-recovery sweep, --arm-stowed-json from (2),
#     --joint-target-json from (3)): same command as (1) plus those three flags.
CERBERUS_GPUS=device=0 CERBERUS_CACHE_SUFFIX=-a bash scripts/host/vm_container.sh \
  "$CTR && timeout 3600 bash scripts/host/kit_retry.sh -- $P policy/locomotion/plugins/jeplo_lab3/rl/eval/eval_jeplo_lab3.py --checkpoint <V2_CKPT.pt> --baseline-json outputs/s18_status/box_a/phase0_baseline.json --num-episodes 4096 --seed 42 --push-recovery-csv outputs/s18_status/box_b/push_recovery_v2.csv --arm-stowed-json outputs/s18_status/box_b/eval_v1_arm_stowed.json --joint-target-json outputs/s18_status/box_b/eval_v2_joint_targets.json --output outputs/s18_status/box_b/eval_v2_full.json --headless"

# 5) capability sweep (writes a YAML in configs/capabilities schema + optional report JSON)
CERBERUS_GPUS=device=0 CERBERUS_CACHE_SUFFIX=-a bash scripts/host/vm_container.sh \
  "$CTR && timeout 3600 bash scripts/host/kit_retry.sh -- $P policy/locomotion/plugins/jeplo_lab3/rl/eval/measure_capability.py --checkpoint <V2_CKPT.pt> --name go2_arx5_locomotion_v2_candidate --output outputs/s18_status/box_b/capabilities/go2_arx5_locomotion_v2_candidate.yaml --report-json outputs/s18_status/box_b/capabilities/measure_capability_report.json --trials-per-cell 32 --headless"
```

- **Push recovery:** the existing `policy/locomotion/eval/push_recovery_eval.py` command in section 4.3 is reused
  (do not rewrite it); pass its CSV to `--push-recovery-csv`.
- **After every eval,** upload the small JSON/CSV/YAML to `s18/leg/box_b/eval/` and record the label MEASURED
  (sim) in the status file. A missing `verdict`/refused command is a failed step, never "passed".
- The adversarial gate remains **NOT RUN** and is reported as such; do not label the v2 candidate passed unless the
  `verdict.pass` is true and record that limitation.

### 4.5 Freeze/export as `go2_arx5_locomotion_v2_candidate`

With `training.export_onnx_on_save: true`, the runner writes `exported/policy.onnx` and
`exported/sensor_estimator.onnx` beside each checkpoint (and `run_training_and_final_export` writes the final
pair even on early `--max-minutes` stop). Freeze the ONNX pair + ONLY the final checkpoint (do not copy every
`model_*.pt` — save_interval 250 makes dozens of ~65 MB files):

```bash
cd "$HOME/cerberus-robotics"
RUN_DIR="$(ls -dt policy/locomotion/checkpoints/jeplo_lab3/*/* | head -1)"
FINAL_CKPT="$(ls -v "$RUN_DIR"/model_*.pt | tail -1)"
mkdir -p outputs/candidates/go2_arx5_locomotion_v2_candidate
cp "$FINAL_CKPT" outputs/candidates/go2_arx5_locomotion_v2_candidate/
cp "$RUN_DIR"/exported/policy.onnx "$RUN_DIR"/exported/sensor_estimator.onnx outputs/candidates/go2_arx5_locomotion_v2_candidate/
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
