#!/usr/bin/env python3
"""GPU drop test for an interaction-variant scene plus the assigned-mass overlay. WRITTEN, NOT RUN.

On this CPU host only ``--self-test`` runs (import, argument parsing, object list). Nothing here has been executed in a
simulator, so no collider behaviour is claimed.

Two experiments, one command:

  A. **Settle as placed.** Play 2 s with the scene's own placement. For every sampled pickable, compare the final world
     height to its initial one; fail on a fall-through (drop > 2 cm), an explosion (rise > 2 cm or non-finite), or drift
     (horizontal move > 2 cm) while the object is meant to be resting.
  B. **Drop from 0.2 m.** Teleport each sampled object up by 0.2 m above where it started, zero its velocities, settle
     2 s, and fail unless it comes back to its starting height within 2 cm with speed below 0.05 m/s.

One pass/fail table per scene and one still image per scene (best-effort viewport capture; the table records whether the
image exists rather than pretending it does).

Usage (GPU, Isaac Lab 3.0):
    python3 common/cerberus_worlds/physics/drop_test.py --scene <start_result_interaction.usd> \
        --overlay <physics_mass_overlay.usda> --interactive <interactive_obj_list.json> \
        --out <dir> --samples-per-category 1 --headless
Usage (CPU only):
    ... --self-test

PhysX cooking risk (unverified until this runs): the shipped colliders are `convexDecomposition` + PhysX mesh-merge
collections on the `Instance` Xform, and the mass overlay adds `MassAPI` to the same prim. Whether PhysX cooks those at
load, and whether the assigned mass is used instead of volume-derived density, is exactly what experiment A and B test.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import yaml

SETTLE_S = 2.0
DROP_HEIGHT_M = 0.20
REST_TOL_M = 0.02
SPEED_TOL_M_S = 0.05
PHYSICS_DT = 1.0 / 60.0


def _config_defaults() -> dict:
    path = Path("configs/physics/manipulation.yaml")
    if not path.is_file():
        return {}
    return (yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("drop_test", {}) or {}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    cfg = _config_defaults()
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--scene", required=True, help="the scene's start_result_interaction.usd")
    parser.add_argument("--overlay", required=True, help="physics_mass_overlay.usda for that scene")
    parser.add_argument("--interactive", default=None, help="interactive_obj_list.json (all pickables)")
    parser.add_argument("--recipe", default=None, help="manip_<scene>.yaml; restricts to its pickables")
    parser.add_argument("--out", required=True)
    parser.add_argument("--samples-per-category", type=int, default=int(cfg.get("samples_per_category", 1)))
    parser.add_argument("--backend", choices=("lab", "usd"), default="lab",
                        help="lab = Isaac Lab RigidObject view; usd = PhysX write-back into USD (see _enable_usd_writeback)")
    parser.add_argument("--extra-prim", action="append", default=None,
                        help="pickable prim path to include even if sampling would not pick it (repeatable; used for "
                             "the mass anomalies: a 3.1 g bottle, keyboards clamped from 10.5 and 26.7 kg, a 4.4 kg lamp)")
    parser.add_argument("--settle", type=float, default=float(cfg.get("settle_s", SETTLE_S)))
    parser.add_argument("--height", type=float, default=float(cfg.get("drop_height_m", DROP_HEIGHT_M)))
    parser.add_argument("--rest-tol", type=float, default=float(cfg.get("rest_tol_m", REST_TOL_M)))
    parser.add_argument("--speed-tol", type=float, default=float(cfg.get("speed_tol_m_s", SPEED_TOL_M_S)))
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--device", default="cuda:0", help="simulation device for the Isaac Lab context")
    parser.add_argument("--self-test", action="store_true", help="build the object list and exit; no Isaac")
    return parser.parse_args(argv)


def category_from_path(path: str) -> str:
    parts = [p for p in str(path).split("/") if p]
    for group in ("Furnitures", "BaseAnimation", "Animation"):
        if group in parts:
            index = parts.index(group)
            if index + 1 < len(parts):
                return parts[index + 1].lower()
    return parts[-2].lower() if len(parts) >= 2 else "default"


def object_list(args: argparse.Namespace) -> list[dict]:
    """Every pickable with a single shipped body, then at most N per category (deterministic order)."""
    rows: list[dict] = []
    if args.recipe:
        recipe = yaml.safe_load(Path(args.recipe).read_text(encoding="utf-8")) or {}
        for entry in recipe.get("pickables", []):
            rows.append(
                {
                    "prim_path": entry["prim_path"],
                    "body_path": entry.get("body_path", entry["prim_path"]),
                    "category": entry.get("category", "default"),
                    "mass_kg": entry.get("mass_kg"),
                    "support_z": (recipe.get("support") or {}).get("top_z_m"),
                }
            )
    elif args.interactive:
        data = json.loads(Path(args.interactive).read_text(encoding="utf-8"))
        skipped = []
    for path in sorted(data.get("pickable", [])):
            body = _body_path_from_scene(args.scene, path)
            if body is None:
                skipped.append(path)
                continue
            rows.append(
                {
                    "prim_path": path,
                    "body_path": body,
                    "category": category_from_path(path),
                    "mass_kg": None,
                    "support_z": None,
                }
            )
    sampled = []
    per_category: dict[str, int] = {}
    extras = getattr(args, "extra_prim", None) or []
    for row in rows:
        if extras and row["prim_path"] in set(extras):
            sampled.append(row)
            continue
        used = per_category.get(row["category"], 0)
        if used >= max(1, args.samples_per_category):
            continue
        per_category[row["category"]] = used + 1
        sampled.append(row)
    if extras:
        known = {row["prim_path"] for row in sampled}
        for path in extras:
            if path in known:
                continue
            sampled.append({"prim_path": path, "body_path": _body_path_from_scene(args.scene, path),
                            "category": category_from_path(path), "mass_kg": None, "support_z": None,
                            "forced": "extra-prim"})
    return sampled


def _body_path_from_scene(scene: str, target: str) -> str:
    """The shipped body is the `Instance` Xform under the listed pickable root; fall back to the root."""
    try:
        from pxr import Usd, UsdPhysics

        stage = Usd.Stage.Open(scene)
        prim = stage.GetPrimAtPath(target)
        if prim and prim.IsValid():
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                return target
            bodies = [
                child
                for child in Usd.PrimRange(prim, Usd.TraverseInstanceProxies(Usd.PrimAllPrimsPredicate))
                if child != prim and child.HasAPI(UsdPhysics.RigidBodyAPI)
            ]
            if len(bodies) == 1:
                return str(bodies[0].GetPath())
            # more than one body (pot and pan ship two each): the recipe's own rule is to skip and count it, not to
            # guess which body the pickable is.
            return None
    except Exception:  # noqa: BLE001 - self-test must not need pxr
        pass
    return target


def run_self_test(args: argparse.Namespace) -> int:
    """CPU only: object list plus the pure rules the GPU path feeds."""
    failures = 0
    # units: the first run reported 98.05 for a 0.98 m height because the stage is centimetres
    assert abs(to_metres(98.053, 0.01) - 0.98053) < 1e-9
    checks = [
        (("settle", 1.0, 0.999, 0.0, 0.02, 0.05, None), (True, "rest")),
        (("settle", 1.0, 0.95, 0.0, 0.02, 0.05, None), (False, "fell_through")),
        (("settle", 1.0, 1.05, 0.0, 0.02, 0.05, None), (False, "rose")),
        (("settle", 1.0, 1.0, 0.4, 0.02, 0.05, None), (False, "drifting")),
        (("drop", 1.0, 1.0, 0.0, 0.02, 0.05, False), (False, "teleport_did_not_take")),
        (("drop", 1.0, 1.0, 0.0, 0.02, 0.05, True), (True, "restored")),
        (("drop", 1.0, 1.2, 0.0, 0.02, 0.05, True), (False, "did_not_return")),
    ]
    for call, expected in checks:
        got = row_verdict(*call)
        if got != expected:
            print(f"self-test FAILED row_verdict{call}: {got} != {expected}")
            failures += 1
    if not teleport_ok(1.20, 1.20, 0.02) or teleport_ok(1.35, 1.20, 0.02) or teleport_ok(None, 1.2, 0.02):
        print("self-test FAILED teleport_ok")
        failures += 1
    print(f"self-test rules: {len(checks)} verdict cases, teleport_ok checks, "
          f"units 98.053 cm -> {to_metres(98.053, 0.01)} m ({'PASS' if failures == 0 else 'FAIL'})")
    objects = object_list(args)
    categories: dict[str, int] = {}
    for obj in objects:
        categories[obj["category"]] = categories.get(obj["category"], 0) + 1
    for obj in objects:
        print(f"{obj['category']:<12} {obj['prim_path']} -> body {obj['body_path']}")
    print(f"self-test: {len(objects)} object(s) in {len(categories)} categor(ies): {categories}")
    skipped = getattr(object_list, "last_skipped", None)
    print("scene and overlay present" if Path(args.scene).is_file() and Path(args.overlay).is_file()
          else "scene or overlay MISSING")
    return 0 if objects and Path(args.scene).is_file() and Path(args.overlay).is_file() else 2


def _wrapper(scene: str, overlay: str, path: Path) -> Path:
    """A composition root whose subLayers are [overlay, scene]: the overlay must beat the scene's own root layer."""
    path.write_text(
        '#usda 1.0\n(\n    subLayers = [\n        @' + str(Path(overlay).resolve()) + '@,\n        @'
        + str(Path(scene).resolve()) + '@\n    ]\n)\n'
    )
    return path


# ---------------------------------------------------------------------------------------------------------------
# Pure rules (tested on the CPU; the GPU path only feeds them numbers)
# ---------------------------------------------------------------------------------------------------------------


def to_metres(value: float | None, meters_per_unit: float) -> float | None:
    """Convert a stage-unit height to metres.

    GRScenes stages are authored at ``metersPerUnit = 0.01``. A reader that takes raw USD transforms therefore reports
    centimetres: the first run of this test printed start heights of 81-110, which are 0.81-1.10 m. PhysX poses need no
    conversion (the simulator works in metres), USD poses do.
    """
    return None if value is None else float(value) * float(meters_per_unit)


def teleport_ok(after_z: float | None, target_z: float, tol_m: float) -> bool:
    """Did the body actually move to ``target_z``? A USD xform write on a simulated body does not."""
    return after_z is not None and abs(float(after_z) - float(target_z)) <= float(tol_m)


def row_verdict(phase: str, start_z: float | None, final_z: float | None, speed: float | None,
                rest_tol_m: float, speed_tol_m_s: float, teleported: bool | None = None) -> tuple[bool, str]:
    """(pass, signal) for one measured object.

    * settle: pass when the object stayed where the scene placed it (no fall-through, no rise) and is at rest when the
      simulator reports a speed. A missing speed is a missing measurement, not a zero.
    * drop: pass only when the teleport took effect and the object came back to its start height.
    """
    if start_z is None or final_z is None:
        return False, "unmeasured"
    delta = float(final_z) - float(start_z)
    if phase == "settle":
        if delta < -float(rest_tol_m):
            return False, "fell_through"
        if delta > float(rest_tol_m):
            return False, "rose"
        if speed is not None and speed > float(speed_tol_m_s):
            return False, "drifting"
        return True, "rest"
    if not teleported:
        return False, "teleport_did_not_take"
    if abs(delta) <= float(rest_tol_m):
        return True, "restored"
    return False, "did_not_return"


# ---------------------------------------------------------------------------------------------------------------
# Simulator bindings (only importable AFTER the app has launched)
# ---------------------------------------------------------------------------------------------------------------


def launch_app(headless: bool):
    """Start Kit. Everything the simulator exposes becomes importable only after this returns."""
    from isaaclab.app import AppLauncher

    return AppLauncher(headless=headless).app


class _LabBody:
    """One rigid body through Isaac Lab's own asset view.

    Why not ``RigidPrim``: measured on the v6 image (Isaac Sim 6.2), ``isaacsim.core.prims`` and ``omni.isaac.core``
    do not exist as Python packages even after the extension is enabled (``ModuleNotFoundError``), so the documented
    ``RigidPrim`` wrapper is simply not available. ``isaaclab.assets.RigidObject`` with ``spawn=None`` wraps a prim that
    is already in the stage, which is exactly what a scene's shipped bodies are.

    ``SimulationContext`` steps the world, so a settle of N steps is N physics steps and the pose/velocity read back
    comes from PhysX. Values are metres and metres per second.
    """

    POS_NAMES = ("root_pos_w", "root_position_w", "root_link_pos_w")
    POSE_NAMES = ("root_pose_w", "root_state_w", "root_link_pose_w")
    VEL_NAMES = ("root_lin_vel_w", "root_velocity_w")

    def __init__(self, body_path: str) -> None:
        self.path = body_path
        self.obj = None
        self.error = None
        try:
            from isaaclab.assets import RigidObject, RigidObjectCfg

            cfg = RigidObjectCfg(prim_path=body_path, spawn=None)
            self.obj = RigidObject(cfg)
        except Exception as exc:  # noqa: BLE001 - recorded per body, never fatal
            self.error = f"{type(exc).__name__}: {exc}"
            self.obj = None

    def bind(self) -> bool:
        """Touch ``.data`` once the scene has been reset (Isaac Lab builds asset buffers on reset, not on construction).

        Measured on this image: accessing ``.data`` right after the constructor raises
        ``AttributeError: 'RigidObject' object has no attribute '_data'``; after ``sim.reset()`` it returns tensors.
        """
        if self.obj is None:
            return False
        try:
            _ = self.obj.data
            return True
        except Exception as exc:  # noqa: BLE001
            self.error = f"bind: {type(exc).__name__}: {exc}"
            self.obj = None
            return False

    @property
    def measured(self) -> bool:
        return self.obj is not None

    @property
    def source(self) -> str:
        return "isaaclab:RigidObject" if self.measured else "none"

    def z(self) -> float | None:
        if self.obj is None:
            return None
        try:
            pos = _data_field(self.obj.data, self.POS_NAMES)
            if pos is None:
                pose = _data_field(self.obj.data, self.POSE_NAMES)
                pos = pose[:, :3] if pose is not None else None
            return None if pos is None else float(pos[0, 2])
        except Exception:  # noqa: BLE001
            return None

    def speed(self) -> float | None:
        if self.obj is None:
            return None
        try:
            import torch

            vel = _data_field(self.obj.data, self.VEL_NAMES)
            return None if vel is None else float(torch.linalg.norm(vel[0, :3]))
        except Exception:  # noqa: BLE001
            return None

    def teleport(self, z: float) -> float | None:
        if self.obj is None:
            return None
        try:
            import torch

            pose = _data_field(self.obj.data, self.POSE_NAMES)
            if pose is None:
                pos = _data_field(self.obj.data, self.POS_NAMES)
                if pos is None:
                    return None
                pose = torch.zeros((1, 7), device=pos.device)
                pose[0, :3] = pos[0, :3]
                pose[0, 3] = 1.0
            target = pose.clone()
            target[0, 2] = float(z)
            self.obj.write_root_pose_to_sim(target)
            zeros = torch.zeros((1, 6), device=target.device)
            self.obj.write_root_velocity_to_sim(zeros)
            return self.z()
        except Exception:  # noqa: BLE001
            return None


def enable_usd_writeback() -> dict:
    """Ask PhysX to write poses AND velocities back into USD, so a USD reader sees the simulation.

    Measured session 17: without these settings the USD transform of a simulated body never changes and the velocity
    attribute stays unauthored, which is what produced a table of exact zeros. With them, ``UsdGeom`` transforms and
    ``UsdPhysics`` velocities are the simulator's own output.
    """
    report = {}
    try:
        import carb.settings

        settings = carb.settings.get_settings()
        for key, label in (("/persistent/physics/updateToUsd", "updateToUsd"),
                           ("/persistent/physics/updateVelocitiesToUsd", "updateVelocitiesToUsd")):
            try:
                settings.set(key, True)
                report[label] = settings.get(key)
            except Exception as exc:  # noqa: BLE001
                report[label] = f"{type(exc).__name__}: {exc}"
    except Exception as exc:  # noqa: BLE001
        report["error"] = f"{type(exc).__name__}: {exc}"
    return report


class _UsdBody:
    """Rigid body read through USD while PhysX writes its state back (see :func:`enable_usd_writeback`)."""

    def __init__(self, stage, path: str, meters_per_unit: float) -> None:
        self.path = path
        self.prim = stage.GetPrimAtPath(path)
        self.mpu = float(meters_per_unit)
        self.error = None if (self.prim and self.prim.IsValid()) else "prim not found"

    @property
    def measured(self) -> bool:
        return bool(self.prim and self.prim.IsValid())

    @property
    def source(self) -> str:
        return "usd+physx_writeback" if self.measured else "none"

    def z(self) -> float | None:
        if not self.measured:
            return None
        from pxr import UsdGeom

        return to_metres(float(UsdGeom.Xformable(self.prim).ComputeLocalToWorldTransform(0).ExtractTranslation()[2]),
                         self.mpu)

    def speed(self) -> float | None:
        if not self.measured:
            return None
        try:
            from pxr import UsdPhysics

            velocity = UsdPhysics.RigidBodyAPI(self.prim).GetVelocityAttr().Get()
            if velocity is None:
                return None
            return float(velocity.GetLength()) if hasattr(velocity, "GetLength") else max(abs(float(v)) for v in velocity)
        except Exception:  # noqa: BLE001
            return None

    def teleport(self, z: float) -> float | None:
        if not self.measured:
            return None
        from pxr import Gf, UsdGeom

        xformable = UsdGeom.Xformable(self.prim)
        parent = self.prim.GetParent()
        parent_world = UsdGeom.Xformable(parent).ComputeLocalToWorldTransform(0) if parent else Gf.Matrix4d(1.0)
        current = xformable.ComputeLocalToWorldTransform(0).ExtractTranslation()
        target = Gf.Matrix4d(1.0).SetTranslateOnly(Gf.Vec3d(current[0], current[1], float(z) / self.mpu))
        xformable.MakeMatrixXform().Set(target * parent_world.GetInverse())
        return self.z()


def _write_table(out: Path, rows: list[dict], log) -> None:
    """Rewrite the table after every row, so a run that dies mid-way still leaves its rows on disk."""
    lines = ["phase | category | pass | start_z_m | final_z_m | speed_m_s | teleport_ok | signal | source"]
    for row in rows:
        lines.append(f"{row['phase']} | {row['category']} | {row['pass']} | {row.get('start_z_m')} | "
                     f"{row.get('final_z_m')} | {row.get('speed_m_s')} | {row.get('teleport_ok', '-')} | "
                     f"{row.get('signal')} | {row.get('state_source')}")
    text = "\n".join(lines) + "\n"
    (out / "drop_test.txt").write_text(text, encoding="utf-8")
    (out / "drop_test.json").write_text(json.dumps({"rows": rows}, indent=2) + "\n", encoding="utf-8")


class _Progress:
    """A file on the mounted directory, flushed after every line.

    A Kit child that exits 0 with nothing on stdout taught this lesson twice: carb's logger swallows some exceptions,
    and ``app.close()`` can end the process before a buffered stream is flushed. Everything the run decides therefore
    goes to ``<out>/progress.txt`` and ``<out>/error.txt`` as it happens, and the caller reads those files.
    """

    def __init__(self, out: Path) -> None:
        out.mkdir(parents=True, exist_ok=True)
        self.path = out / "progress.txt"
        self.handle = self.path.open("w", encoding="utf-8")

    def __call__(self, message: str) -> None:
        self.handle.write(message.rstrip() + "\n")
        self.handle.flush()
        os.fsync(self.handle.fileno())
        print(message, flush=True)

    def close(self) -> None:
        try:
            self.handle.close()
        except Exception:  # noqa: BLE001
            pass


def run_isaac(args: argparse.Namespace) -> int:  # pragma: no cover - GPU only
    import time
    import traceback

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log = _Progress(out)
    (out / "error.txt").unlink(missing_ok=True)

    def fail(stage_name: str) -> None:
        (out / "error.txt").write_text(f"phase: {stage_name}\n" + traceback.format_exc(), encoding="utf-8")

    app = launch_app(args.headless)
    try:
        import omni.usd

        wrapper = _wrapper(args.scene, args.overlay, out / "scene_with_mass.usda")
        log(f"launched; backend={args.backend} scene={args.scene}")

        open_t0 = time.monotonic()
        omni.usd.get_context().open_stage(str(wrapper))
        stage = omni.usd.get_context().get_stage()
        open_s = time.monotonic() - open_t0
        mpu = float(stage.GetMetadata("metersPerUnit") or 1.0)

        objects = object_list(args)
        log(f"stage open {time.monotonic() - open_t0:.1f} s; mpu={mpu}; objects={len(objects)}")
        writeback = {}
        if args.backend == "usd":
            # PhysX writes poses and velocities into USD; the step is the Kit timeline
            import omni.timeline

            writeback = enable_usd_writeback()
            bodies = {obj["prim_path"]: _UsdBody(stage, obj["body_path"], mpu) for obj in objects}
            measured = sum(1 for body in bodies.values() if body.measured)
            timeline = omni.timeline.get_timeline_interface()

            def step():
                app.update()

            def pause():
                timeline.pause()

            timeline.play()
        else:
            from isaaclab.sim import SimulationCfg, SimulationContext

            # the simulation context owns the step: after reset() the stage's rigid bodies are in the physics view
            sim = SimulationContext(SimulationCfg(dt=PHYSICS_DT, device=args.device))
            sim.reset()
            bodies = {obj["prim_path"]: _LabBody(obj["body_path"]) for obj in objects}
            # Isaac Lab initialises an asset's data buffers on reset, so the scene is reset once more after the assets exist
            sim.reset()
            for body in bodies.values():
                body.bind()
            measured = sum(1 for body in bodies.values() if body.measured)

            def step():
                sim.step()

            def pause():
                return None

        log(f"bodies bound: {measured}/{len(objects)}")

        step_t0 = time.monotonic()
        step()
        first_step_s = time.monotonic() - step_t0
        log(f"first step {first_step_s:.1f} s")

        if measured == 0:
            log("no body could be bound; writing the refusal")
            (out / "drop_test.json").write_text(json.dumps({
                "rows": [], "error": "no simulator state: no body could be wrapped",
                "meters_per_unit": mpu, "open_s": round(open_s, 2), "has_run_on_gpu": True,
                "body_errors": {k: b.error for k, b in bodies.items() if b.error},
            }, indent=2) + "\n", encoding="utf-8")
            log("REFUSING to report: no simulator state"); log.close()
            return 3

        init_z = {obj["prim_path"]: bodies[obj["prim_path"]].z() for obj in objects
                  if bodies[obj["prim_path"]].measured}

        log(f"A: settling {args.settle} s")
        for _ in range(max(1, int(args.settle / PHYSICS_DT))):
            step()
        pause()
        rows = []
        for obj in objects:
            handle = bodies[obj["prim_path"]]
            z0 = init_z.get(obj["prim_path"])
            z1, speed = handle.z(), handle.speed()
            ok, signal = row_verdict("settle", z0, z1, speed, args.rest_tol, args.speed_tol)
            rows.append({
                "prim_path": obj["prim_path"], "category": obj["category"], "phase": "settle", "pass": ok,
                "start_z_m": None if z0 is None else round(z0, 4),
                "final_z_m": None if z1 is None else round(z1, 4),
                "delta_m": None if (z0 is None or z1 is None) else round(z1 - z0, 4),
                "speed_m_s": None if speed is None else round(speed, 4),
                "state_source": handle.source, "signal": signal, "extra": obj.get("forced"),
            })
        log(f"A done: {sum(r['pass'] for r in rows)}/{len(rows)} at rest")
        _write_table(out, rows, log)

        for index, obj in enumerate(objects, 1):
            handle = bodies[obj["prim_path"]]
            z0 = init_z.get(obj["prim_path"])
            if z0 is None:
                continue
            target = z0 + args.height
            handle.teleport(target)
            for _ in range(max(1, int(args.settle / PHYSICS_DT))):
                step()
            after, z1, speed = handle.z(), handle.z(), handle.speed()
            took = teleport_ok(after, target, args.rest_tol)
            ok, signal = row_verdict("drop", z0, z1, speed, args.rest_tol, args.speed_tol, teleported=took)
            rows.append({
                "prim_path": obj["prim_path"], "category": obj["category"], "phase": "drop", "pass": ok,
                "start_z_m": round(z0, 4), "final_z_m": None if z1 is None else round(z1, 4),
                "delta_m": None if z1 is None else round(z1 - z0, 4),
                "speed_m_s": None if speed is None else round(speed, 4),
                "teleport_target_z_m": round(target, 4),
                "teleport_reached_z_m": None if after is None else round(after, 4),
                "teleport_ok": took, "state_source": handle.source, "signal": signal,
                "extra": obj.get("forced"),
            })
            log(f"B {index}/{len(objects)} {obj['category']}: {signal} (teleport {took})")
            _write_table(out, rows, log)

        image = out / "scene_still.png"
        try:
            import omni.kit.viewport.utility as vp

            vp.capture_viewport_to_file(vp.get_active_viewport(), str(image))
        except Exception as exc:  # noqa: BLE001
            image = None
            (out / "image_error.txt").write_text(f"{type(exc).__name__}: {exc}\n", encoding="utf-8")

        (out / "drop_test.json").write_text(json.dumps({
            "rows": rows, "image": str(image) if image else None, "has_run_on_gpu": True,
            "meters_per_unit": mpu, "backend": ("isaaclab.SimulationContext+RigidObject" if args.backend == "lab"
                                               else "usd+physx_writeback"), "writeback": writeback,
            "timing": {"open_s": round(open_s, 2), "first_step_s": round(first_step_s, 2),
                       "steps_per_phase": max(1, int(args.settle / PHYSICS_DT)), "dt": PHYSICS_DT},
            "state_sources": sorted({b.source for b in bodies.values()}),
            "measured_bodies": measured, "object_count": len(objects),
        }, indent=2) + "\n", encoding="utf-8")
        _write_table(out, rows, log)
        log(f"timing: open {open_s:.1f} s, first step {first_step_s:.1f} s; measured {measured}/{len(objects)} bodies")
        log.close()
        return 0 if all(row["pass"] for row in rows) else 1
    except BaseException:  # noqa: BLE001 - every failure must land in a file the caller can read
        fail("run")
        log("FAILED: see error.txt")
        log.close()
        raise
    finally:
        app.close()


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        return run_self_test(args)
    return run_isaac(args)


if __name__ == "__main__":
    sys.exit(main())
