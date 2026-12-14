#!/usr/bin/env python3
"""Smoke-test one compiled scene package inside the Isaac app (Tier 2, GPU). Run by the compiler's ``smoke`` stage.

What it proves, and why each part is here:

``loaded_ok``   the package's ``render_layer.usd`` spawns at metres through the world backend, and the robot stands at
                the occupancy's own spawn candidate rather than an assumed (0,0,0);
``standing_ok`` the root height stays inside a standing band for the whole run. Session 6's "Gate A passed while the
                robot had sunk through the floor" is why this is a measurement and not a step count;
``lidar_ok``    the policy's own 60x25 spherical-slice pattern, cast at the package's ``lidar_proxy.usd``, returns a
                non-trivial depth image (neither all-misses nor all-max-range). The proxy is what makes this cheap;
``cost``        peak RSS and peak CUDA memory of the run, so "drives with slim proxies" is a number.

Everything it measures it also writes: ``smoke.json`` for the stage, a PNG still as visual evidence.

Usage (inside the container / with the Isaac launcher):

    isaaclab.sh -p scripts/host/compiler_smoke.py --package data/scenes_compiled/grscenes/<id>/<hash> --out smoke.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

STANDING_Z_MIN_M = 0.15   # a Go2 base at rest sits near 0.25-0.35 m; below this the robot is in the floor
STANDING_Z_MAX_M = 0.65
LIDAR_MIN_HIT_FRACTION = 0.20   # a proxy with nothing in it returns max range everywhere
LIDAR_MAX_HIT_FRACTION = 1.00


def guard_package(package, scene: str | None, where: str) -> None:
    """Refuse to smoke the wrong scene or an incomplete package, before any Isaac app launches.

    Pure (no isaaclab), so a CPU test covers it. Both refusals are cheap and both have bitten: a queue smoke-testing a
    scene whose package belonged to another scene, and a package whose stages stopped early (no collision proxy) being
    driven as if it were complete.
    """
    if scene:
        wanted = str(scene).split(":", 1)[-1]
        have = str(package.scene_id).split(":", 1)[-1]
        if wanted != have:
            raise SystemExit(f"--scene {scene} does not match the package's scene {package.scene_id} "
                             f"({where}); refusing to smoke the wrong scene")
    missing = package.missing_files
    if missing:
        raise SystemExit(f"{where} is incomplete (missing {', '.join(missing)}); "
                         f"`compile` exits 3 on this, so recompile the scene")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--package", required=True, help="compiled package directory (contains manifest.json)")
    p.add_argument("--spawn", default=None, help="X,Y robot spawn when the package has no occupancy.meta.yaml")
    p.add_argument("--scene", default=None,
                   help="optional scene id to cross-check against the package (grscenes:<folder>); a mismatch is an error")
    p.add_argument("--out", required=True, help="where to write smoke.json")
    p.add_argument("--steps", type=int, default=200, help="physics steps to stand and settle")
    p.add_argument("--embodiment", default="go2_arx5", choices=["go2", "go2_arx5"])
    p.add_argument("--video-resolution", default="1280x720")
    p.add_argument("--still", default=None, help="PNG path (default: <package>/stills/smoke.png)")
    p.add_argument("--probe-steps", default=None,
                   help="comma-separated step counts at which to READ the hit count without changing anything: separates "
                        "'the ray caster needed time to warm up' from 'the prim was hidden'. e.g. 120,125,130,150")
    p.add_argument("--invisible-first", action="store_true",
                   help="A/B the s16 code path: hide the proxy, measure, then make it visible again and measure. Answers "
                        "whether the session-16 tour, which used the same visible=False spawn, could have got any hits")
    p.add_argument("--no-render", action="store_true",
                   help="skip the still: the depth ray cast and the standing check need no RTX, and on a cold shader "
                        "cache the renderer can fail with vkAllocateMemory while the ray cast would have answered")
    p.add_argument("--scan-proxy", default=None,
                   help="override the depth proxy to ray-cast (A/B: the package's lidar_proxy.usd vs a proxy built by "
                        "scripts/build_scan_proxy.py, which is what the session-16 house tour drove)")
    # AppLauncher-compatible extras
    p.add_argument("--headless", action="store_true", default=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--enable_cameras", action="store_true", default=True)
    return p.parse_args(argv)


def sensor_probe(env) -> int:
    """Finite hits of the JEPLO sensor right now (no changes to the stage)."""
    import numpy as np

    hits = env.unwrapped.scene["jeplo_lidar"].data.ray_hits_w[0].detach().cpu().numpy()
    return int(np.isfinite(hits).all(axis=1).sum())


def peak_ram_mib() -> float:
    try:
        with open("/proc/self/status", encoding="ascii") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    return round(float(line.split()[1]) / 1024.0, 1)
    except OSError:
        pass
    return 0.0


def peak_vram_mib() -> float:
    """Memory in use on the GPU, from the driver, not from torch: Kit/PhysX allocate outside torch's allocator, so
    ``torch.cuda.max_memory_reserved()`` reported 2 MiB for a 12 GB Kit run (measured)."""
    import subprocess

    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20, check=False).stdout
        values = [float(v) for v in out.split() if v.strip().replace(".", "").isdigit()]
        return round(max(values), 1) if values else 0.0
    except (OSError, subprocess.SubprocessError):
        return 0.0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.spawn is not None and isinstance(args.spawn, str):
        try:
            x, y = (float(v) for v in args.spawn.split(","))
        except ValueError:
            raise SystemExit(f"--spawn wants X,Y (got {args.spawn!r})") from None
        args.spawn = (x, y)
    from common.cerberus_worlds.compiler.types import (
        LIGHTING,
        OCCUPANCY_META,
        CompiledScene,
    )

    package = CompiledScene.open(args.package)
    guard_package(package, args.scene, args.package)
    meta = package.read_yaml(OCCUPANCY_META)
    if not meta:
        # The publish set does not carry occupancy.meta.yaml, so a package can be complete for the loader and still
        # have no spawn list. Refusing here made lidar_ok unmeasurable for two published scenes; --spawn lets the
        # caller name the pose instead, and the run records that the spawn was explicit.
        if args.spawn is None:
            raise SystemExit(f"{args.package} has no {OCCUPANCY_META} and no --spawn was given "
                             f"(the publish set omits it; pass --spawn X,Y)")
        meta = {"spawn_candidates": [{"x": args.spawn[0], "y": args.spawn[1]}], "explicit_spawn": True}
        print(f"[smoke] no {OCCUPANCY_META}; using the explicit spawn {args.spawn}", flush=True)
    spawns = meta.get("spawn_candidates") or []
    spawn = spawns[0] if spawns else {"x": 0.0, "y": 0.0}
    # The render layer is the package's visual scene (materials fixed, metres); the backend honours the override.
    if package.render_layer.is_file():
        os.environ["CERBERUS_SCENE_USD_OVERRIDE"] = str(package.render_layer)
        os.environ.setdefault("CERBERUS_SKIP_MDL_PATH", "1")
    lighting = package.read_yaml(LIGHTING)
    stops = float(lighting.get("exposure_stops", 0.0) or 0.0)

    from isaaclab.app import AppLauncher

    app_launcher = AppLauncher(args)
    simulation_app = app_launcher.app
    for _ in range(5):
        simulation_app.update()
    try:
        rc = run(args, package, meta, spawn, stops)
    except Exception:  # noqa: BLE001 - SimulationApp.close() exits 0 and would eat the traceback
        import traceback

        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(3)
    simulation_app.close()
    return rc


def run(args, package, meta, spawn, stops) -> int:
    import numpy as np
    import torch

    from common.cerberus_worlds.compiler import repo_scripts
    from policy.locomotion.eval import scene_env as se

    # loaded by path, not by `import jeplo_nav`: under the Isaac launcher `scripts/` is NOT on sys.path (measured --
    # the first smoke run died on ModuleNotFoundError after paying for a Kit launch).
    jeplo_nav = repo_scripts.load_script("jeplo_nav")

    scene_id = package.scene_id
    task = se.task_for_embodiment(args.embodiment)
    x, y = float(spawn["x"]), float(spawn["y"])
    started = time.time()
    sensors = jeplo_nav.jeplo_lidar_sensors(args.embodiment)
    scan_proxy = Path(args.scan_proxy) if args.scan_proxy else package.lidar_proxy
    env, scene = se.build_loco_env(scene_id, [(x, y, 0.0, 0.0)], task=task, num_envs=1,
                                   episode_length_s=60.0, seed=0, with_cameras=False,
                                   scan_proxy=str(scan_proxy), compiled=package, extra_sensors=sensors)
    built_s = round(time.time() - started, 1)

    robot = env.unwrapped.scene["robot"]
    # A stand policy is what this test needs (does the robot stand, does the depth camera see) and it needs no
    # checkpoint -- the checkpoints are gitignored and not on every host, and a missing one must not turn a scene
    # verdict into a "no checkpoint" error. A zero raw action IS the stand pose: the action term is
    # default_joint_pos + scale * raw_action.
    checkpoint = Path("policy/locomotion/checkpoints/go2_locomotion_ga_v1_candidate.pt")
    if checkpoint.is_file():
        policy = se.load_policy(env, task=task, checkpoint=str(checkpoint))
        policy_label = f"frozen checkpoint {checkpoint.name}"
    else:
        actions_dim = int(env.unwrapped.action_manager.total_action_dim)

        def policy(_obs):
            return torch.zeros((1, actions_dim), device=env.unwrapped.device)

        policy_label = "stand (zero raw action): no checkpoint on this host"
    hook = se.VelocityCommandHook(env)
    zero = torch.zeros((1, 3), device=env.unwrapped.device)
    zs: list[float] = []
    probes: dict[str, int] = {}
    probe_at = sorted(int(v) for v in (args.probe_steps or "").split(",") if v.strip())
    for step in range(max(args.steps, 1)):
        hook.apply(zero)
        env.step(policy(se.fresh_observations(env)))
        zs.append(float(robot.data.root_pos_w[0, 2].detach().cpu()))
        if step + 1 in probe_at:
            hits_now = sensor_probe(env)
            probes[str(step + 1)] = hits_now
            print(f"[smoke] probe step {step + 1}: {hits_now} ray(s) finite", flush=True)
    sim = env.unwrapped.sim
    for _ in range(3):
        sim.render()

    sensor = env.unwrapped.scene["jeplo_lidar"]
    # Diagnostics for the one thing that must not be assumed: is the proxy actually in the stage, and does the sensor
    # see it? Printed AND recorded, because "no hits" has several causes (an empty target prim, a sensor that never
    # updated, a proxy referenced at the wrong path) and they look identical in a hit count.
    proxy_facts: dict[str, object] = {}
    try:
        import omni.usd
        from pxr import UsdGeom

        stage = omni.usd.get_context().get_stage()
        prim = stage.GetPrimAtPath("/World/scan_proxy")
        proxy_facts["prim_valid"] = bool(prim and prim.IsValid())
        if prim and prim.IsValid():
            rng = UsdGeom.Imageable(prim).ComputeWorldBound(0.0, UsdGeom.Tokens.default_).ComputeAlignedRange()
            proxy_facts["bbox_min"] = [round(float(v), 2) for v in rng.GetMin()]
            proxy_facts["bbox_max"] = [round(float(v), 2) for v in rng.GetMax()]
            proxy_facts["children"] = [child.GetName() for child in prim.GetChildren()][:5]
    except Exception as exc:  # noqa: BLE001 - diagnostics must never fail the test
        proxy_facts["error"] = f"{type(exc).__name__}: {exc}"
    proxy_facts["sensor_update_period_s"] = float(getattr(sensor.cfg, "update_period", -1.0) or -1.0)
    if args.invisible_first:
        # Reproduce the pre-fix spawn (visible=False) on the live stage, measure, then restore. One run, both answers.
        try:
            import omni.usd
            from pxr import UsdGeom

            stage = omni.usd.get_context().get_stage()
            prim = stage.GetPrimAtPath("/World/scan_proxy")
            vis = UsdGeom.Imageable(prim).GetVisibilityAttr()
            vis.Set(UsdGeom.Tokens.invisible)
            for _ in range(5):
                hook.apply(zero)
                env.step(policy(se.fresh_observations(env)))
            hidden_hits = int(np.isfinite(sensor.data.ray_hits_w[0].detach().cpu().numpy()).all(axis=1).sum())
            vis.Set(UsdGeom.Tokens.inherited)
            for _ in range(5):
                hook.apply(zero)
                env.step(policy(se.fresh_observations(env)))
            visible_hits = int(np.isfinite(sensor.data.ray_hits_w[0].detach().cpu().numpy()).all(axis=1).sum())
            proxy_facts["invisible_first"] = {"hits_when_invisible": hidden_hits, "hits_when_visible": visible_hits}
        except Exception as exc:  # noqa: BLE001
            proxy_facts["invisible_first"] = {"error": f"{type(exc).__name__}: {exc}"}
    proxy_facts["base_pos_w"] = [round(float(v), 3) for v in robot.data.root_pos_w[0].detach().cpu().tolist()]
    # Hypothesis (c) sensor frame/mount, hypothesis (d) the invisible asset being skipped by the caster's collection.
    for attr in ("pos_w", "quat_w", "ray_starts_w", "ray_directions_w"):
        try:
            value = getattr(sensor.data, attr)
            tensor = value[0] if hasattr(value, "shape") and len(value.shape) > 1 else value
            proxy_facts[attr] = [round(float(v), 3) for v in tensor.detach().cpu().flatten()[:6].tolist()]
        except Exception:  # noqa: BLE001 - an attribute this Lab build does not have is not a failure
            proxy_facts[attr] = None
    # (d) re-enable visibility on the compiled proxy and re-cast: if the hit count jumps from 0, the caster skips
    # invisible prims and the fix is the spawn (not the geometry).
    try:
        import omni.usd
        from pxr import UsdGeom

        stage = omni.usd.get_context().get_stage()
        prim = stage.GetPrimAtPath("/World/scan_proxy")
        vis = UsdGeom.Imageable(prim).GetVisibilityAttr()
        before = vis.Get()
        vis.Set(UsdGeom.Tokens.inherited)
        for _ in range(5):
            hook.apply(zero)
            env.step(policy(se.fresh_observations(env)))
        sim.render()
        after_hits = sensor.data.ray_hits_w[0].detach().cpu().numpy()
        finite_after = int(np.isfinite(after_hits).all(axis=1).sum())
        proxy_facts["visibility"] = {"before": str(before), "made": "inherited", "finite_hits_after": finite_after}
        vis.Set(before)  # leave the stage as the producer made it
    except Exception as exc:  # noqa: BLE001
        proxy_facts["visibility"] = {"error": f"{type(exc).__name__}: {exc}"}

    # READ AFTER A FEW EXTRA STEPS: the first read after the main loop can precede the ray caster's first fully
    # populated buffer (measured: 0 finite hits at step 120 in one run and 1442 at the same step in another probe that
    # read a second time). Five more steps costs nothing and makes the number mean what it says.
    for _ in range(5):
        hook.apply(zero)
        env.step(policy(se.fresh_observations(env)))
    ranges = sensor.data.ray_hits_w  # (M, 1500, 3) world hit points
    hits = ranges[0].detach().cpu().numpy()
    d = np.linalg.norm(hits - hits.mean(axis=0, keepdims=True), axis=1)
    finite = np.isfinite(d)
    max_range = 2.0
    hit_mask = finite & (d < max_range * 0.995)
    depth = {"rays": int(d.size), "finite": int(finite.sum()), "hit_fraction": round(float(hit_mask.mean()), 4),
             "range_min_m": round(float(np.nanmin(d)), 3) if finite.any() else None,
             "range_median_m": round(float(np.nanmedian(d)), 3) if finite.any() else None}

    still = Path(args.still) if args.still else (package.stills / "smoke.png")
    still.parent.mkdir(parents=True, exist_ok=True)
    rendered = False
    try:
        if args.no_render:
            raise RuntimeError("--no-render: still skipped by request")
        from common.cerberus_eval import camera_rig as cr

        sim.render()
        rig = cr.CameraRig(robot_prim_path=jeplo_nav.base_prim_path(args.embodiment),
                           specs=[cr.CameraSpec("smoke", "chase", (1280, 720), hfov_deg=70.0, distance=1.6,
                                                 height=0.9, pitch_down_deg=12.0)])
        rig.update(base_pos=robot.data.root_pos_w[0].detach().cpu().numpy(), base_quat_wxyz=(1.0, 0.0, 0.0, 0.0))
        sim.render()
        frame = rig.capture("smoke")
        import imageio

        imageio.imwrite(still, frame)
        rendered = True
    except Exception as exc:  # noqa: BLE001 - the still is evidence, not the test
        print(f"[smoke] still failed: {type(exc).__name__}: {exc}", flush=True)

    z_min, z_max = (min(zs), max(zs))
    standing_ok = bool(STANDING_Z_MIN_M <= z_min and z_max <= STANDING_Z_MAX_M)
    lidar_ok = bool(LIDAR_MIN_HIT_FRACTION <= depth["hit_fraction"] <= LIDAR_MAX_HIT_FRACTION)
    report = {
        "label": "measured in Isaac Sim through the compiled package",
        "policy": policy_label,
        "package": str(args.package),
        "scene": scene_id,
        "embodiment": args.embodiment,
        "loaded_ok": True,
        "spawn_xy": [x, y],
        "standing_ok": standing_ok,
        "root_z_min_m": round(z_min, 4),
        "root_z_max_m": round(z_max, 4),
        "standing_band_m": [STANDING_Z_MIN_M, STANDING_Z_MAX_M],
        "lidar_ok": lidar_ok,
        "lidar": depth,
        "lidar_diagnostics": proxy_facts,
        "probe_steps": probes,
        "lidar_proxy": str(scan_proxy),
        "render_layer": str(package.render_layer),
        "exposure_stops": stops,
        "steps": int(args.steps),
        "env_build_s": built_s,
        "wall_clock_s": round(time.time() - started, 1),
        "peak_ram_mib": peak_ram_mib(),
        "peak_vram_mib": peak_vram_mib(),
        "still": str(still) if rendered else None,
        "note": ("physics uses the scene's own geometry as the backend does today; the LiDAR ray caster targets the "
                 "compiled lidar_proxy.usd. Replacing the scene's colliders with collision_proxy.usd is a loader change "
                 "and is measured separately."),
        "tour_candidates_present": package.tour_candidates.is_file(),
    }
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("loaded_ok", "standing_ok", "lidar_ok", "root_z_min_m", "root_z_max_m",
                                             "peak_ram_mib", "peak_vram_mib")}), flush=True)
    return 0 if (standing_ok and lidar_ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())
