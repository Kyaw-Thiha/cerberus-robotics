#!/usr/bin/env bash
# W2 spike: fixed-base Go2 + ARX5 in one Lightwheel kitchen, on Arena release/0.4.0.
#
# STATUS: NOT RUN. Session 17's shared ledger had no line for Track Q (and no cap field), so no VM
# was rented and none of these commands has been executed. They are the exact commands to run,
# with the success criterion for each step. Written 2026-12-01 against:
#   image   kevinkyawthiha/cerberus-remote-v6:v6-ga   (Isaac Sim 6.2.0, Lab v3.0.0 GA e3f7d9ff)
#   Arena   release/0.4.0  = 880f5c1  (its submodules/IsaacLab pin IS e3f7d9ff)
#   repo    branch s17-q
# Every step writes a JSON report under data/reports/ and the run is priced in
# docs/arena_mimic_check.md, Q6.
#
# Usage: bash docs/arena_spike/spike_w2_commands.sh [step ...]   # steps: env arena kitchen control draft record annotate generate lerobot teardown
# Run it from /workspace/cerberus on the pod (the container entrypoint syncs the repo there).
set -euo pipefail

REPO="${REPO:-/workspace/cerberus}"
OUT="${OUT:-data/reports/s17q}"
ARENA_DIR="${ARENA_DIR:-/workspace/IsaacLab-Arena}"
ARENA_REF="${ARENA_REF:-release/0.4.0}"
ARENA_SHA_EXPECTED="${ARENA_SHA_EXPECTED:-880f5c1}"
LW_ENDPOINT="${LW_ENDPOINT:-https://api-dev.lightwheel.net}"   # Arena's own Dockerfile sets this.

step_env() {
  cd "$REPO"
  mkdir -p "$OUT"
  # 0. What is actually installed. Fail loudly rather than measure a stack we did not intend.
  python -c '
import importlib.metadata as m, json, sys
want = ["isaaclab", "isaaclab_mimic", "isaaclab_arena", "isaacsim", "lightwheel-sdk", "torch", "rsl-rl-lib"]
print(json.dumps({k: (m.version(k) if _has(k) else None) for k in want}, indent=2))
' > "$OUT/versions.json" || true
  # pip metadata names differ from module names; the authoritative check is the two git HEADs:
  git -C "$ARENA_DIR" rev-parse HEAD | tee "$OUT/arena_sha.txt"
  git -C /workspace/isaaclab rev-parse HEAD | tee "$OUT/lab_sha.txt"
  grep -q "$ARENA_SHA_EXPECTED" "$OUT/arena_sha.txt" || {
    echo "FAIL: Arena is not at $ARENA_SHA_EXPECTED; do step 'arena'" >&2; return 1; }
  git -C /workspace/isaaclab rev-parse HEAD | grep -q e3f7d9ff || {
    echo "WARN: Lab is not v3.0.0 GA (e3f7d9ff)" >&2; }
  echo "PASS: stack recorded in $OUT"
}

step_arena() {
  # Switch the pod's editable Arena install to release/0.4.0 and re-resolve its dependencies.
  # The image installs Arena editable (`pip install -e`), so a checkout in place is enough; if an
  # import then fails on a missing dependency, rebuild with
  #   ARENA_REF=release/0.4.0 TAG=v6-ga-arena040 ./docker/remote_v6/build.sh
  # instead of pip-installing into the Isaac interpreter by hand.
  cd "$ARENA_DIR"
  git fetch --depth 1 origin "refs/heads/$ARENA_REF:refs/remotes/origin/$ARENA_REF"
  git checkout -q --detach "origin/$ARENA_REF"
  git rev-parse HEAD | tee "${REPO}/${OUT}/arena_sha.txt"
  git ls-tree HEAD submodules/IsaacLab | tee "${REPO}/${OUT}/arena_lab_pin.txt"
  python -c "import isaaclab_arena, isaaclab_arena.environments.isaaclab_interop; print('arena imports OK')"
}

step_kitchen() {
  cd "$REPO"; mkdir -p "$OUT"
  # Three kitchens. Sizes below were measured off-pod on 2026-12-01 (scene.usd bytes, and the SDK's
  # own compressed package total for all three was 407 MB in the cache):
  #   1/1   one_wall_coastal                  19,184,431 B
  #   7/10  u_shaped_with_island_farmhouse2   55,187,130 B
  #   9/8   g_shaped_large_scandinavian       27,069,299 B
  export LW_API_ENDPOINT="$LW_ENDPOINT"
  python - <<'PY' | tee "$OUT/kitchens.json"
import json, os
from lightwheel_sdk.loader import floorplan_loader
out = {}
for lid, sid, tag in [(1, 1, "one_wall_coastal"), (7, 10, "u_shaped_with_island_farmhouse2"), (9, 8, "g_shaped_large_scandinavian")]:
    path = floorplan_loader.get_usd(scene="robocasakitchen", layout_id=lid, style_id=sid, backend="robocasa")[0]
    out[tag] = {"layout_id": lid, "style_id": sid, "scene_usd": path, "bytes": os.path.getsize(path)}
    print(tag, out[tag]["bytes"], flush=True)
print(json.dumps(out, indent=2))
PY
  # Success: 3 entries, each scene.usd present and >10 MB.
}

step_control() {
  # Control: an embodiment Arena ships (franka) and our existing committed Go2 embodiment, on the
  # same kitchen, so a draft-embodiment failure is attributable to the draft.
  cd "$REPO"
  python scripts/arena_spike_go2.py --backend arena --scene lightwheel:1:1 --embodiment go2 \
    --num_envs 4 --steps 100 --headless --report "$OUT/control_go2_kitchen.json"
  # Success: exit 0 and report.passed true (standing check included).
}

step_draft() {
  # Draft embodiment: import, build, step, render one frame, and start a Mimic annotation.
  # This is docs/arena_spike/smoke_gpu_not_run.py; it prints its own per-step verdicts.
  cd "$REPO"
  python docs/arena_spike/smoke_gpu_not_run.py --report "$OUT/draft_smoke.json" \
    --kitchen lightwheel:1:1 --num_envs 1 --steps 50
  # Success: all of {import, build, step, render, mimic_annotate_start} true in the report.
}

step_record() {
  cd "$REPO"
  # 10 successful scripted demos. No teleoperation hardware exists; the recorder drives the same
  # differential-IK action space a policy would, and Mimic does not care where a demo came from.
  python scripts/arena_mimic_go2_arx5.py record --num_demos 10 --headless \
    --output "data/demos/s17q_kitchen_scripted.hdf5" --report "$OUT/record.json"
  # Success: report says 10 successful episodes written. Expect ~21-60 attempts (W2a: 10 in 21 on a
  # table; a kitchen with an anchored cube is unmeasured).
}

step_annotate() {
  cd "$REPO"
  python scripts/arena_mimic_go2_arx5.py annotate --engine inprocess \
    --input_file data/demos/s17q_kitchen_scripted.hdf5 \
    --output_file data/demos/s17q_kitchen_annotated.hdf5 \
    --report "$OUT/annotate.json"
  # Success: >= 7/10 demos annotated (W2a measured 7/10; 3 were skipped because the replay did not
  # complete the task). The in-process engine is required: Lab's annotate_demos.py reads
  # args_cli.headless, which no longer exists on Lab 3.0.
}

step_generate() {
  cd "$REPO"
  python scripts/arena_mimic_go2_arx5.py generate \
    --input_file data/demos/s17q_kitchen_annotated.hdf5 \
    --output_file data/demos/s17q_kitchen_generated_200.hdf5 \
    --generation_num_trials 200 --min_generated 20 \
    --report "$OUT/generate.json"
  # Success: >= 20 generated demos (a 10% floor, well under the 40% documented and the 12.9% we
  # measured on a table). Record trials/successes: that ratio IS the sizing answer.
}

step_lerobot() {
  cd "$REPO"
  # Arena writes LeRobot v2.1 (codebase_version v2.1). LeRobot >= 0.4 refuses to load v2.1
  # (BackwardCompatibilityError), so convert before anything reads it.
  python -m lerobot.scripts.convert_dataset_v21_to_v30 \
    --repo-id cerberus/s17q_kitchen_go2_arx5 \
    --root data/datasets/s17q_kitchen_v21 \
    --push-to-hub false
  python - <<'PY'
from lerobot.datasets.lerobot_dataset import LeRobotDataset
ds = LeRobotDataset("cerberus/s17q_kitchen_go2_arx5", root="data/datasets/s17q_kitchen")
print("episodes", len(ds.episodes), "frames", len(ds))
PY
  # Success: LeRobotDataset constructs, episode count == generated demo count.
}

step_teardown() {
  cd "$REPO"
  # Everything off the VM before it is deleted, then delete it ourselves and confirm it is gone.
  rclone copy data/reports/s17q "$R2_REMOTE/s17/q/reports" --s3-no-check-bucket
  rclone copy data/demos "$R2_REMOTE/s17/q/demos" --s3-no-check-bucket
  rclone check data/reports/s17q "$R2_REMOTE/s17/q/reports" --s3-no-check-bucket
  scripts/host/hyperstack_down.sh --name "${VM_NAME:?set VM_NAME}"
  scripts/host/hyperstack_status.sh
}

main() {
  local steps=("$@")
  [[ ${#steps[@]} -eq 0 ]] && steps=(env arena kitchen control draft record annotate generate lerobot teardown)
  for s in "${steps[@]}"; do
    echo "=== $s ==="
    "step_$s"
  done
}
main "$@"
