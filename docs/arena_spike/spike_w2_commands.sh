#!/usr/bin/env bash
# W2 spike: fixed-base Go2 + ARX5 in one Lightwheel kitchen, on Arena release/0.4.0.
#
# Runs ON THE BOX, from /workspace/cerberus inside the image (scripts/host/vm_container.sh), or from the repo
# root when the repo is mounted there. Laptop-side provisioning stays in scripts/host/* and
# docs/arena_spike/README.md.
#
# Order matters (W2 brief, part 2): step 7 (seed demos) runs immediately after step 6, before anything
# expensive, and is time-boxed. Steps 8-10 are only attempted if step 7 produced a successful pick.
#
# Stack under test:
#   image  kevinkyawthiha/cerberus-remote-v6:v6-ga   (Isaac Sim 6.2.0, Lab v3.0.0 GA e3f7d9ff)
#   Arena  release/0.4.0 = 880f5c1  (its submodules/IsaacLab pin IS e3f7d9ff)
#
# Usage: bash docs/arena_spike/spike_w2_commands.sh [step ...]
#   steps: env arena kitchen control draft record annotate generate lerobot teardown
#   default: env arena kitchen control draft record   (stop there; the rest needs a successful pick)
set -uo pipefail

REPO="${REPO:-/workspace/cerberus}"
OUT="${OUT:-/workspace/cerberus-data/s17/q}"
ARENA_DIR="${ARENA_DIR:-/workspace/IsaacLab-Arena}"
ARENA_REF="${ARENA_REF:-release/0.4.0}"
ARENA_SHA_EXPECTED="${ARENA_SHA_EXPECTED:-880f5c1}"
LW_ENDPOINT="${LW_ENDPOINT:-https://api-dev.lightwheel.net}"   # what Arena's own Dockerfile sets
KITCHEN_CACHE="${KITCHEN_CACHE:-/root/.cache/lightwheel_sdk}"
ISAACLAB="${ISAACLAB:-/workspace/isaaclab}"
PY="$ISAACLAB/isaaclab.sh -p"
# Arena 0.4.0's builder imports isaaclab_arena_curobo at module level, which imports `curobo`. The image was built
# against Arena 276d973 (no cuRobo); this box has no nvcc to build the real one, so a labelled import-only stub in
# the mounted data dir satisfies the import and raises on any use. Prepended, so it never shadows anything else.
PYLIBS="${PYLIBS:-/workspace/cerberus-data/pylibs}"
[[ -d "$PYLIBS" ]] && export PYTHONPATH="$PYLIBS${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$OUT" 2>/dev/null || true
cd "$REPO" || { echo "no repo at $REPO" >&2; exit 2; }

say() { echo "[q2 $(date -u +%H:%M:%S)] $*"; }

_rclone_ready=0
ensure_rclone() {
  # vm_container.sh forwards only a fixed -e list, so the R2 variables cannot come from the host shell:
  # read them from the mounted repo .env here. Values are exported, never printed.
  (( _rclone_ready )) && return 0
  _rclone_ready=1
  if [[ -z "${RCLONE_CONFIG_CR2_ACCESS_KEY_ID:-}" && -r /workspace/cerberus/.env ]]; then
    set -a; . /workspace/cerberus/.env >/dev/null 2>&1; set +a
    export RCLONE_CONFIG_CR2_TYPE=s3 RCLONE_CONFIG_CR2_PROVIDER=Cloudflare \
           RCLONE_CONFIG_CR2_ACCESS_KEY_ID="$R2_ACCESS_KEY_ID" \
           RCLONE_CONFIG_CR2_SECRET_ACCESS_KEY="$R2_SECRET_ACCESS_KEY" \
           RCLONE_CONFIG_CR2_ENDPOINT="https://${R2_ACCOUNT_ID}.r2.cloudflarestorage.com"
    R2_REMOTE="CR2:${R2_BUCKET:-}"
  fi
}

push() {  # upload one report/log as soon as the step finishes
  local f="$1"
  [[ -e "$f" ]] || return 0
  ensure_rclone
  [[ -n "${R2_REMOTE:-}" ]] || { say "R2_REMOTE unset: not uploading $f"; return 0; }
  rclone copy "$f" "${R2_REMOTE}/s17/q/$2/" --s3-no-check-bucket -q || say "rclone failed for $f"
}

pin_arena() {
  # Every step runs in a fresh --rm container, so the Arena checkout has to be re-pinned per step. The image
  # carries the repo (installed editable), so this is a shallow fetch + checkout: ~10 s, no build.
  if ! grep -q "$ARENA_SHA_EXPECTED" <(git -C "$ARENA_DIR" rev-parse HEAD 2>/dev/null); then
    git -C "$ARENA_DIR" fetch -q --depth 1 origin "refs/heads/$ARENA_REF:refs/remotes/origin/$ARENA_REF" 2>/dev/null \
      || git -C "$ARENA_DIR" fetch -q --depth 1 origin "$ARENA_REF"
    git -C "$ARENA_DIR" checkout -q --detach "origin/$ARENA_REF" || git -C "$ARENA_DIR" checkout -q --detach FETCH_HEAD
  fi
  git -C "$ARENA_DIR" rev-parse HEAD
}

# ---------------------------------------------------------------------------------------------------------
step_env() {
  say "0. stack: what is actually installed"
  pin_arena | tee "$OUT/arena_sha.txt"
  git -C "$ISAACLAB" rev-parse HEAD | tee "$OUT/lab_sha.txt"
  git -C "$ARENA_DIR" ls-tree HEAD submodules/IsaacLab | tee "$OUT/arena_lab_pin.txt"
  $PY - <<'PY' | tee "$OUT/versions.txt"
import importlib.metadata as m
for n in ("isaaclab", "isaaclab_mimic", "isaaclab_arena", "isaacsim", "lightwheel-sdk", "lerobot", "torch", "rsl-rl-lib"):
    try:
        print(f"{n}=={m.version(n)}")
    except m.PackageNotFoundError:
        print(f"{n}=<absent>")
PY
  grep -q "$ARENA_SHA_EXPECTED" "$OUT/arena_sha.txt" || { echo "FAIL: Arena not at $ARENA_SHA_EXPECTED" >&2; return 1; }
  say "PASS stack recorded"
  push "$OUT/arena_sha.txt" status; push "$OUT/lab_sha.txt" status; push "$OUT/versions.txt" status
}

step_arena() {
  say "1. pin Arena to $ARENA_REF"
  pin_arena | tee "$OUT/arena_sha.txt"
  # Arena is installed editable; a checkout in place changes the code. If an import now fails on a missing
  # dependency (0.4.0 bundles cuRobo), rebuild with ARENA_REF=release/0.4.0 TAG=v6-ga-arena040.
  $PY -c "import isaaclab_arena, isaaclab_arena.environments.isaaclab_interop; print('arena imports OK')" \
    2>&1 | tee "$OUT/arena_import.txt"
  push "$OUT/arena_import.txt" status
}

step_kitchen() {
  say "2. three kitchens: cache first, dev endpoint, sizes"
  # The SDK caches under $HOME/.cache/lightwheel_sdk, and the container is --rm: without this the 400 MB
  # re-downloads on every step. The data dir is a host mount, so the cache survives.
  export HOME="/workspace/cerberus-data/home"
  mkdir -p "$HOME/.cache"
  export LW_API_ENDPOINT="$LW_ENDPOINT"
  if ! curl -4 -s -o /dev/null -w '%{http_code}' --max-time 20 "$LW_ENDPOINT/" | grep -qE '^[0-9]'; then
    say "WARNING: $LW_ENDPOINT unreachable from here"
  fi
  $PY - <<'PY' | tee "$OUT/kitchens.txt"
import json, os
from lightwheel_sdk.loader import floorplan_loader
want = [(1, 1, "one_wall_coastal"), (7, 10, "u_shaped_with_island_farmhouse2"), (9, 8, "g_shaped_large_scandinavian")]
out = {}
for lid, sid, tag in want:
    path = floorplan_loader.get_usd(scene="robocasakitchen", layout_id=lid, style_id=sid, backend="robocasa")[0]
    out[tag] = {"layout_id": lid, "style_id": sid, "scene_usd": str(path), "bytes": os.path.getsize(path)}
    print(tag, out[tag]["bytes"], flush=True)
print(json.dumps(out, indent=2))
print("cache_bytes", sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(os.path.expanduser("~/.cache/lightwheel_sdk")) for f in fs))
PY
  push "$OUT/kitchens.txt" reports
}

step_control() {
  pin_arena >/dev/null
  say "3. control: committed go2 embodiment, kitchen 1:1, PhysX asserted"
  $PY scripts/arena_spike_go2.py --backend arena --scene lightwheel:1:1 --embodiment go2 \
    --num_envs 4 --steps 100 --headless --report "$OUT/control_go2_kitchen.json" 2>&1 | tail -30
  push "$OUT/control_go2_kitchen.json" reports
}

step_draft() {
  pin_arena >/dev/null
  say "4. draft embodiment: import, build, step, render one frame, Mimic annotation preconditions"
  $PY docs/arena_spike/smoke_gpu_not_run.py --report "$OUT/draft_smoke.json" --kitchen lightwheel:1:1 \
    --num_envs 1 --steps 50 2>&1 | tail -40
  push "$OUT/draft_smoke.json" reports
}

step_record() {
  # KIND=box (default) is the procedural cube W2a proved graspable; KIND=sdk repeats W2b's Lightwheel object.
  pin_arena >/dev/null
  local KIND="${PICK_KIND:-box}" SZ="${PICK_BOX_SIZE_M:-0.05}"
  # CAPTURE=0 drops the camera: on this box enable_cameras=True dies with RTX VkResult ERROR_OUT_OF_DEVICE_MEMORY
  # (2026-12-01 18:41), and a seed demo does not need pixels. Attempts are logged either way.
  local CAP=()
  if [[ "${CAPTURE:-1}" == "1" ]]; then
    CAP=(--capture-dir "/workspace/cerberus-data/s17/q/videos/attempts_${KIND}" --capture-attempts 5 --capture-every 5)
  fi
  say "5. SEED DEMOS (time-boxed): scripted pick-and-place, pick_kind=$KIND, every attempt logged, first 5 filmed"
  local t0; t0=$(date +%s)
  # 60-minute box. A slow first build is the Warp kernel JIT compile, not a hang (session 17 D measured it).
  timeout --signal=KILL "${RECORD_TIMEOUT:-3600}" $PY scripts/arena_mimic_go2_arx5.py record \
    --num_demos "${NUM_DEMOS:-10}" --max_attempts "${MAX_ATTEMPTS:-40}" \
    --max_episode_steps "${MAX_EPISODE_STEPS:-600}" --headless --seed 1 \
    --pick_kind "$KIND" --pick_box_size_m "$SZ" --object_height_m "$SZ" --pick_object "${PICK_OBJECT:-sweet_potato}" \
    --output "/workspace/cerberus-data/s17/q/demos/s17q_kitchen_${KIND}_scripted.hdf5" \
    "${CAP[@]}" --trace "/workspace/cerberus-data/s17/q/trace_${KIND}.jsonl" --trace-attempts 2 \
    --report "$OUT/record_${KIND}.json" 2>&1 | tee "$OUT/record_${KIND}.log" | tail -40
  local rc=$? elapsed=$(( $(date +%s) - t0 ))
  say "record kind=$KIND rc=$rc elapsed=${elapsed}s"
  echo "$KIND" > "$OUT/kind.txt"
  push "$OUT/record_${KIND}.json" reports; push "$OUT/record_${KIND}.log" logs
  for f in /workspace/cerberus-data/s17/q/videos/attempts_"${KIND}"/*.mp4; do [[ -e "$f" ]] && push "$f" videos; done
  return $rc
}

step_annotate() {
  say "6. annotate (in-process: Lab's annotate_demos.py still reads args_cli.headless, gone on Lab 3.0)"
  $PY scripts/arena_mimic_go2_arx5.py annotate --engine inprocess --headless \
    --input_file "/workspace/cerberus-data/s17/q/demos/s17q_kitchen_$(cat "$OUT/kind.txt")_scripted.hdf5" \
    --output_file "/workspace/cerberus-data/s17/q/demos/s17q_kitchen_$(cat "$OUT/kind.txt")_annotated.hdf5" \
    --report "$OUT/annotate.json" 2>&1 | tee "$OUT/annotate.log" | tail -30
  local rc=$?
  push "$OUT/annotate.json" reports
  return $rc
}

step_generate() {
  say "7. generate 200 demos (only after a successful pick)"
  $PY scripts/arena_mimic_go2_arx5.py generate \
    --input_file "/workspace/cerberus-data/s17/q/demos/s17q_kitchen_$(cat "$OUT/kind.txt")_annotated.hdf5" \
    --output_file "/workspace/cerberus-data/s17/q/demos/s17q_kitchen_$(cat "$OUT/kind.txt")_generated_200.hdf5" \
    --generation_num_trials 200 --min_generated 20 --num_envs 4 \
    --report "$OUT/generate.json" 2>&1 | tee "$OUT/generate.log" | tail -30
  local rc=$?
  push "$OUT/generate.json" reports
  return $rc
}

step_lerobot() {
  say "8. HDF5 -> LeRobot: Arena's converter writes v2.1; current LeRobot (v3.0) refuses v2.1"
  $PY - <<'PY' | tee "$OUT/lerobot_version.txt"
import importlib.metadata as m
try:
    print("lerobot", m.version("lerobot"))
except m.PackageNotFoundError:
    print("lerobot absent")
try:
    from lerobot.datasets.dataset_metadata import CODEBASE_VERSION
    print("lerobot CODEBASE_VERSION", CODEBASE_VERSION)
except Exception as exc:
    print("lerobot version probe failed:", type(exc).__name__, exc)
PY
  # The conversion test is written once a generated HDF5 exists; see docs/arena_spike/lerobot_check.py.
  GEN="/workspace/cerberus-data/s17/q/demos/s17q_kitchen_$(cat "$OUT/kind.txt" 2>/dev/null || echo box)_generated_200.hdf5"
  if [[ -f "$GEN" ]]; then
    $PY docs/arena_spike/lerobot_check.py \
      --hdf5 "$GEN" \
      --out-dir /workspace/cerberus-data/s17/q/datasets \
      --report "$OUT/lerobot.json" 2>&1 | tee "$OUT/lerobot.log" | tail -30
  else
    say "no generated HDF5: conversion test NOT RUN"
  fi
  push "$OUT/lerobot_version.txt" reports; push "$OUT/lerobot.json" reports
}

step_teardown() {
  say "9. upload everything, then the laptop deletes the box"
  rclone copy /workspace/cerberus-data/s17/q "${R2_REMOTE:?}/s17/q" --s3-no-check-bucket
  rclone check /workspace/cerberus-data/s17/q "${R2_REMOTE:?}/s17/q" --s3-no-check-bucket
}

main() {
  local steps=("$@")
  [[ ${#steps[@]} -eq 0 ]] && steps=(env arena kitchen control draft record)
  for s in "${steps[@]}"; do
    echo "=== $s ==="
    "step_$s" || echo "=== $s FAILED (rc=$?) ==="
  done
}
main "$@"
