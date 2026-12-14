# GPU session controls (Part 2 of job-q3)

Question: is the "closes past the cube, never lifts" failure in **our asset**, in **physics/stack**, or in the
**controller**? Three controls, same kitchen (`lightwheel:1:1`), same object (`dex_cube`), same seed, 10 traced
attempts each, in this order.

## (a) Arena-native robot, same cube, same kitchen

`scripts/arena_spike_go2.py` cannot pick; the pick comes from the scripted controller in
`scripts/arena_mimic_go2_arx5.py`, which is written around *our* 7-D action space. The cheapest Arena-native control
is Arena's own pick-and-place environment with one of its shipped embodiments:

    # inside the container, Arena release/0.4.0
    python scripts/arena_mimic_go2_arx5.py record --pick_kind arena --pick_object dex_cube \
        --embodiment franka_ik ...        # UNVERIFIED: the flag does not exist yet

The environment factory currently hard-codes our embodiment, so this control needs one small change: an
`--embodiment` switch on the kitchen factory that builds `isaaclab_arena.embodiments.franka.FrankaIKEmbodiment`
(which has a working gripper, used by Arena's own KitchenBench tasks) instead of `go2_arx5`, with the same
`PickAndPlaceTask`. **Plan:** run Arena's shipped task instead of ours if wiring the switch costs more than 15 minutes:

    python -m isaaclab_arena_environments.cli ...   # Arena's own runner on kitchen_bench_lightwheel_pick_and_place

Either way the pass criterion is the same: **≥ 1 successful pick in 10 attempts** proves the kitchen, the cube, the
contact sensor and the physics settings can produce a success at all. If (a) fails, the defect is physics/stack, not
the asset, and the remaining budget goes to solver/friction/contact-offset checks, not to more robot runs.

## (b) The assembler-built asset (W2a) — CANNOT BE RUN, and why

`data/assets/go2_arx5/legacy/go2_arx5_assembler.usd` (31.5 MB, 20 joints, the file W2a used) has **no resolved
geometry**: its `link*/visuals` and `link*/collisions` scopes are empty in the saved layer, and the only other layer
in the stage is an anonymous *session* layer (`anon:…-go2_arx5_assembler-session.usda`) that was never exported. The
assembler wrote its prims into that session layer; the file on disk therefore contains joints, masses and prim paths
but no meshes and no colliders. W2a's successes happened in the process that built it, where that layer was live.
**Consequence:** the W2a asset is not reproducible from what we saved, and it cannot be used as a control. Its
`collisions` scopes being empty is also independent evidence that "no collider on the arm" is not a property of the
converted asset alone — it is what the files we kept look like.

## (c) The current URDF-converted asset, as shipped

Already known to fail (Q part 2: 0/16) and now explained on CPU: **all eight arm bodies have zero colliders** and the
TCP prim is **0.0636 m** beyond the pad mid-point (see `docs/arena_mimic_check.md`, part 3). Run it once more only as
the "before" leg of the A/B: 10 traced attempts, expect 0 successes, no videos needed beyond the fixed camera check.

## (c2) The fixed asset — the actual experiment

Re-convert on the box with the arm meshes present (`third_party/arx-model` rsynced), which the new pre-conversion
check now requires; then the new post-conversion gate must report `arm_bodies_without_colliders: []` and the TCP
offset fix (`TCP_TO_PAD_MID_OFFSET_XYZ_M`) must place the pads on the object. 10 traced attempts.

    # conversion (pod, needs the meshes)
    python scripts/build_go2_arx5_urdf.py --out data/assets/go2_arx5/urdf/go2_arx5.urdf
    python scripts/convert_go2_arx5_urdf_to_usd.py --urdf ... --out data/assets/go2_arx5/go2_arx5_fixed.usd --force
    # gate (CPU, usd-core)
    python -c "from common.cerberus_description.usd_checks import verify_grasp_asset as v; import json; \
        print(json.dumps(v('data/assets/go2_arx5/go2_arx5_fixed.usd'), indent=2))"

## Video: one viewport camera at reduced resolution

The box failed with `VkResult: ERROR_OUT_OF_DEVICE_MEMORY` when `enable_cameras=True` raised RTX at 1280×720 with two
camera rigs. For this session: **one** camera, **640×360**, `--capture-every 5`, at most 600 MB of frames, and the
camera built only after the env has stepped once (so the renderer is initialised by physics first). If RTX still
fails, drop to 320×180 and record 1 in 10 attempts rather than none; the attempt trace is the primary evidence and
the video is corroboration.

## Pass criteria and what each outcome means

| (a) | (c2) | reading |
|---|---|---|
| ≥ 1 pick | ≥ 5/10 picks | the asset fix is right; proceed to Mimic (200 trials) and LeRobot |
| ≥ 1 pick | 0/10 | asset or controller still wrong; the trace separates "pads miss" (TCP offset) from "pads touch and slip" (friction/closing) |
| 0 picks | — | physics or stack (kitchen colliders, cube friction, contact offsets, GPU physics flags) — stop, keep the budget |
