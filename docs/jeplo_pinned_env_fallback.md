# JEPLO pinned-environment build fallback (LAST RESORT)

**Status: LAST-RESORT fallback only.** The primary route is the Isaac Lab 3.0 port (Isaac Sim 6.2,
Python 3.12, rsl-rl 5.5.1, one stack — `COMMON2.md`). Use
`scripts/host/jeplo_pinned_env_build.sh` only if the Lab 3.0 port is blocked and the authors' original
JEPLO stack is needed. **The script was NEVER run here (NOT RUN)**; it was syntax-checked only (below).

## Exact pins (from `scripts/host/s12b_jeplo_env.sh` and `third_party/jeplo/README.md`)

- Python **3.11** (the authors' README: `conda create -n env_jeplo python=3.11`; s12b installs a
  persistent uv Python 3.11 under `/workspace/cerberus-data/uv-python`).
- `isaaclab[isaacsim,all]==2.3.2.post1` with `--extra-index-url https://pypi.nvidia.com` (this pulls
  **Isaac Sim 5.1**; s12b `s12b_jeplo_env.sh:42-44`, README "Environment Setup").
- `torch==2.7.0` + `torchvision==0.22.0` from `--index-url https://download.pytorch.org/whl/cu128`
  (README uses `pip install -U torch==2.7.0 torchvision==0.22.0 ...`; s12b pins the same two wheels).
- Authors' packages editable: `rsl_rl`, `lejepa`, `go2_parkour` from
  `third_party/jeplo/training/` (README `pip install -e go2_parkour`, `-e lejepa`, `-e rsl_rl`; s12b
  `:50-52`), plus `wandb` (README dependency install; s12b `:49-50`).
- `uv` is used exactly as in s12b: installed via the bootstrap Isaac Sim Python
  (`/workspace/isaaclab/_isaac_sim/python.sh`) and used to install the persistent Python 3.11; packages
  are installed with the venv's own `pip` (s12b notes an sdist build, `flatdict`, needs the venv
  interpreter rather than `uv pip install --python`; `s12b_jeplo_env.sh:34-38`).

## One-command usage on a GPU box

Inside the GPU container (same persistent-path contract as s12b):

```bash
CERBERUS_GPUS=device=1 bash scripts/host/vm_container.sh 'bash scripts/host/jeplo_pinned_env_build.sh'
```

Environment overrides: `JEPLO_VENV` (default `/workspace/cerberus-data/venv-jeplo`), `JEPLO_PY_INSTALL`
(`/workspace/cerberus-data/uv-python`), `JEPLO_TRAINING` (`/workspace/cerberus/third_party/jeplo/training`),
`JEPLO_BOOTSTRAP_PY` (`/workspace/isaaclab/_isaac_sim/python.sh`), `JEPLO_BUILD_LOG`
(`/workspace/cerberus-data/jeplo_pinned_env_build.log`).

- **Idempotent:** an existing venv that imports `isaaclab`, `go2_parkour.tasks`, `rsl_rl`, `lejepa`,
  `torch` and `torchvision` exits 0 immediately. A half-built venv without `pip` or a non-3.11 venv is
  removed and rebuilt; otherwise the pip installs are re-run over the existing venv.
- **60-minute time box:** the script re-execs itself under literal `timeout 3600`; exit code 124 means the
  time box killed it. A killed build leaves the log and partial venv; rerunning is safe.
- **Download-size logging:** pip output (including its per-wheel `Downloading ... (size)` lines) is tee'd
  to the log, and `du -sh` of the venv and pip cache is logged before/after the isaaclab install, after
  torch, and after the editable installs. The log also records the elapsed seconds.
- **Final import self-test:** asserts Python 3.11, `torch==2.7.0`, `torchvision==0.22.0`,
  `isaaclab==2.3.2.post1`, Isaac Sim 5.1 (metadata/distribution or installed `isaacsim/kit/data/Kit/Isaac-Sim/5.1`
  directory), and that `rsl_rl`, `lejepa`, `go2_parkour` import from the editable checkout; then imports
  `go2_parkour.tasks` (registers `Unitree-Go2-Locomotion`).

## Estimated download size and install time

**NOT MEASURED.** No s12b environment-build log with download sizes or build duration is present in
`docs/reports/` or `outputs/`: `docs/reports/jeplo_spike.md` has no build size/time, and the only record
found is `outputs/s12_status/b.md:101-104` ("…is being installed into a persistent venv at
`/workspace/cerberus-data/venv-jeplo` … Downloading Isaac Sim 5.1 now"), with no completion time or
size. The new script logs pip's per-download sizes and `du` totals so the next run on a GPU box measures
them. (Isaac Sim wheels are multi-GB; no number is claimed here.)

## Export of a policy trained in the pinned environment (cross-version)

A policy trained there is exported with the authors' own runner, not a new exporter:
`bash scripts/host/s12b_jeplo_export.sh <run-dir-name> <checkpoint-file>` runs
`scripts/play.py --student --num_envs 8 --load_run RUN --checkpoint CKPT --onnx_test_samples 10` from
`third_party/jeplo/training` and copies `policy.onnx`, `sensor_estimator.onnx` and `test_cases/` from
`logs/rsl_rl/go2_loco/<run>/exported/` (also written by the CTS runner's
`_save_checkpoint_and_export`; see `docs/locomotion_v2_recipe.md` §2.1, §2.5). The deployed pair matches
our `plugins/jeplo/backend.py` contract: `policy.onnx` takes `proprio_hist[1,450] + high_feat[1,512]` and
returns `actions[1,12]`; `sensor_estimator.onnx` takes `prop_hist[1,450] + depth_stack[1,2,25,60] +
hidden_in[1,512]` and returns `feature[1,512], hidden_out[1,512]` (+ latents). The 60x25, 2.0 m Mid-360
depth image and the 45-dim proprio layout are the fixed interface.

**Cross-version label:** any policy trained in this pinned environment is **cross-version** relative to
the main stack (pinned: Isaac Sim 5.1, Isaac Lab 2.3.2.post1, Python 3.11, torch 2.7.0, wxyz quaternions;
main: Isaac Sim 6.2, Isaac Lab 3.0, Python 3.12, rsl-rl 5.5.1, xyzw quaternions). Only the exported
`policy.onnx` / `sensor_estimator.onnx` pair crosses into our runtime (`plugins/jeplo/backend.py`);
`.pt` checkpoints are **not** portable across the two stacks.

## Verification performed here (CPU only)

- `bash -n scripts/host/jeplo_pinned_env_build.sh` → **OK** (exit 0).
- `shellcheck scripts/host/jeplo_pinned_env_build.sh` → **NOT RUN** (shellcheck is not installed on this
  laptop).
- The script itself was **NOT RUN** (needs a GPU box/Isaac Sim; prohibited on the laptop).
