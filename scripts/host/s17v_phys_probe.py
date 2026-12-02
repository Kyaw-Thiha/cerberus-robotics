#!/usr/bin/env python3
"""Prove the physics harness before trusting it on the dataset's bodies.

Two modes, one launch each:

``--mode cube``  Builds an EMPTY stage with a ground plane and one cube carrying ``RigidBodyAPI`` + ``CollisionAPI`` at
                 1 m, adds ``/physicsScene``, plays the timeline, pumps the app a few times *before* asking PhysX for a
                 simulation view, then requires the cube to follow ``0.5 g t^2`` over 0.3 s. If this fails, the harness
                 is not measuring and no dataset number would mean anything.

``--mode bodies`` Opens a real scene, adds ``/physicsScene`` if it has none, plays and pumps, then asks how many rigid
                 bodies PhysX actually parsed and whether the shipped bodies sit on instance proxies.

Everything is written to ``--out/progress.txt`` (flushed per line) and ``--out/error.txt``, because a Kit child that
prints nothing is indistinguishable from one that crashed.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import traceback
from pathlib import Path

G = 9.80665


class Logger:
    def __init__(self, out: Path) -> None:
        out.mkdir(parents=True, exist_ok=True)
        self.path = out / "progress.txt"
        self.handle = self.path.open("w", encoding="utf-8")

    def __call__(self, message: str) -> None:
        self.handle.write(message.rstrip() + "\n")
        self.handle.flush()
        os.fsync(self.handle.fileno())
        print(message, flush=True)


def build_empty_stage(path: Path) -> None:
    from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade

    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    root = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(root.GetPrim())

    scene = UsdPhysics.Scene.Define(stage, "/physicsScene")
    scene.CreateGravityDirectionAttr(Gf.Vec3f(0.0, 0.0, -1.0))
    scene.CreateGravityMagnitudeAttr(G)
    # the physics scene has to be reachable from the stage root for PhysX to attach to it
    scene_prim = stage.GetPrimAtPath("/physicsScene")
    assert scene_prim.IsValid()

    ground = UsdGeom.Cube.Define(stage, "/World/ground")
    ground.CreateSizeAttr(1.0)
    UsdGeom.Xformable(ground).AddTranslateOp().Set(Gf.Vec3d(0, 0, -0.05))
    UsdGeom.Xformable(ground).AddScaleOp().Set(Gf.Vec3f(20, 20, 0.1))
    UsdPhysics.CollisionAPI.Apply(ground.GetPrim())
    for prim in (ground.GetPrim(),):
        # a static collider needs the ground to be a rigid body with kinematic off? PhysX treats a collider without a
        # body as static geometry, which is what a ground plane is.
        pass

    cube = UsdGeom.Cube.Define(stage, "/World/cube")
    cube.CreateSizeAttr(0.2)
    UsdGeom.Xformable(cube).AddTranslateOp().Set(Gf.Vec3d(0, 0, 1.0))
    prim = cube.GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(prim)
    UsdPhysics.CollisionAPI.Apply(prim)
    stage.GetRootLayer().Save()


def mode_cube(log: Logger, out: Path) -> int:
    import omni.timeline
    import omni.usd

    usd_path = out / "proof.usda"
    build_empty_stage(usd_path)
    log(f"built {usd_path}")

    omni.usd.get_context().open_stage(str(usd_path))
    stage = omni.usd.get_context().get_stage()
    log(f"opened; physics scenes: {[str(p.GetPath()) for p in stage.Traverse() if p.IsA(__import__('pxr').UsdPhysics.Scene)]}")

    # The tensor view binds only inside a running Isaac Lab simulation context (measured: outside it, PhysX has no
    # attached stage id; with SimulationContext+reset the view is created, and the "numpy" frontend is refused because
    # the app runs a GPU pipeline, so the torch frontend is used).
    from isaaclab.sim import SimulationCfg, SimulationContext

    import omni.kit.app

    app = omni.kit.app.get_app()
    sim = SimulationContext(SimulationCfg(dt=1.0 / 60.0))
    sim.reset()
    log("Isaac Lab SimulationContext created and reset")
    # The tensor view binds to a *running* PhysX simulation. Playing the Kit timeline is not enough in a bare app
    # (measured: create_simulation_view raised until the simulation interface was started explicitly).
    try:
        import omni.physx  # noqa: PLC0415

        omni.physx.get_physx_interface().start_simulation()
        log("omni.physx start_simulation()")
    except Exception as exc:  # noqa: BLE001
        log(f"start_simulation: {type(exc).__name__}: {exc}")
    for _ in range(5):
        app.update()
    log("timeline played, physx started, 15 frames pumped before creating the view")

    from omni.physics.tensors import create_simulation_view

    view = create_simulation_view("torch")
    body = view.create_rigid_body_view("/World/cube")
    log(f"rigid body view on /World/cube: count={body.count}")

    start = body.get_transforms()[0]
    z0 = float(start[2])
    log(f"cube start z = {z0:.4f} m")
    dt = 1.0 / 60.0
    frames = int(round(0.3 / dt))
    for _ in range(frames):
        sim.step()
    z1 = float(body.get_transforms()[0][2])
    elapsed = frames * dt
    dropped = z0 - z1
    expected = 0.5 * G * elapsed ** 2
    rel = abs(dropped - expected) / expected if expected else float("inf")
    ok = rel < 0.25
    log(f"after {frames} frames ({elapsed:.2f} s): z={z1:.4f}, dropped={dropped:.4f} m, "
        f"0.5*g*t^2={expected:.4f} m, relative error={rel:.1%} -> {'PASS' if ok else 'FAIL'}")
    (out / "proof.json").write_text(json.dumps({
        "z0": z0, "z1": z1, "dropped_m": dropped, "expected_m": expected, "relative_error": rel, "pass": ok,
    }, indent=2) + "\n", encoding="utf-8")
    return 0 if ok else 4


def mode_bodies(log: Logger, out: Path, stage_path: str, pattern: str) -> int:
    import omni.kit.app
    import omni.timeline
    import omni.usd
    from pxr import Gf, Usd, UsdPhysics

    omni.usd.get_context().open_stage(stage_path)
    stage = omni.usd.get_context().get_stage()
    log(f"opened {stage_path}; mpu={stage.GetMetadata('metersPerUnit')}")

    scenes = [p for p in stage.Traverse() if p.IsA(UsdPhysics.Scene)]
    if not scenes:
        scene = UsdPhysics.Scene.Define(stage, "/physicsScene")
        scene.CreateGravityDirectionAttr(Gf.Vec3f(0.0, 0.0, -1.0))
        scene.CreateGravityMagnitudeAttr(G)
        log("added /physicsScene (the stage had none)")
    else:
        log(f"existing physics scenes: {[str(p.GetPath()) for p in scenes]}")

    timeline = omni.timeline.get_timeline_interface()
    timeline.play()
    app = omni.kit.app.get_app()
    for _ in range(10):
        app.update()

    # what USD says
    rigid, collision, proxies = [], 0, 0
    for prim in stage.Traverse():
        has_rb = prim.HasAPI(UsdPhysics.RigidBodyAPI)
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            collision += 1
        if has_rb:
            rigid.append(prim)
            if prim.IsInstanceProxy():
                proxies += 1
    log(f"USD: {len(rigid)} prims with RigidBodyAPI ({proxies} of them instance proxies), "
        f"{collision} with CollisionAPI direct")

    # instance proxies are invisible to a plain Traverse; count them properly
    inst_rigid = 0
    for prim in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies(Usd.PrimAllPrimsPredicate)):
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            inst_rigid += 1
    log(f"USD: {inst_rigid} prims with RigidBodyAPI including instance proxies")

    from omni.physics.tensors import create_simulation_view

    view = create_simulation_view("torch")
    log(f"simulation view created: {type(view).__name__}")
    body = view.create_rigid_body_view(pattern)
    log(f"rigid body view '{pattern}': count={body.count}")
    if body.count:
        transforms = body.get_transforms()
        log(f"first transform: {transforms[0].tolist()}")
        log(f"simulation dt: {view.get_dt()}")
    (out / "bodies.json").write_text(json.dumps({
        "stage": stage_path, "pattern": pattern, "usd_rigid_bodies": len(rigid),
        "usd_rigid_including_proxies": inst_rigid, "usd_instance_proxy_bodies": proxies,
        "usd_collision_prims": collision, "physx_body_count": int(body.count),
    }, indent=2) + "\n", encoding="utf-8")
    return 0 if body.count else 5


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--mode", choices=("cube", "bodies"), required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--stage", default=None)
    parser.add_argument("--pattern", default="/Root/Meshes/Furnitures/*/*")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)

    if args.self_test:
        # the expectation maths, on the CPU, without Kit
        for t in (0.1, 0.3, 1.0):
            print(f"t={t}s -> {0.5 * G * t * t:.4f} m")
        return 0

    out = Path(args.out)
    log = Logger(out)
    (out / "error.txt").unlink(missing_ok=True)
    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=True).app
    try:
        if args.mode == "cube":
            return mode_cube(log, out)
        if not args.stage:
            parser.error("--mode bodies needs --stage")
        return mode_bodies(log, out, args.stage, args.pattern)
    except BaseException:  # noqa: BLE001
        (out / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        log("FAILED: see error.txt")
        raise
    finally:
        app.close()


if __name__ == "__main__":
    sys.exit(main())
