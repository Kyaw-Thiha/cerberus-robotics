"""Corrected body test on the restaurant's interactive stage.

The earlier run passed `/Root/Meshes/Furnitures/*/*`, which matches the pickable's ROOT prim; PhysX logged
"did not match any rigid bodies" because the bodies sit one level deeper, on `.../Instance`. This script asks three ways:

1. `/Root/Meshes/**/Instance` — the corrected wildcard;
2. one explicit path, printed, taken from the scene's own `interactive_obj_list.json` plus `/Instance`;
3. whatever the PhysX interface can report independently of the tensor view (printed as available or not).

A non-zero count from (2) means the bodies are simulated and the earlier empty view was purely my pattern.
"""

from __future__ import annotations

import json
import os
import sys
import traceback
from pathlib import Path

OUT = Path("/workspace/cerberus-data/body6")
SCENE = ("/workspace/cerberus-data/scenes/grscenes/commercial/scenes/"
         "MWF4WLIKTIFZIAABAAAAAEI8_usd/start_result_interaction.usd")
INTERACTIVE = SCENE.replace("start_result_interaction.usd", "interactive_obj_list.json")


def log(message: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "body6.txt").open("a", encoding="utf-8") as handle:
        handle.write(message.rstrip() + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    print(message, flush=True)


def main() -> int:
    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=True).app
    try:
        import omni.usd
        from pxr import Usd, UsdPhysics

        (OUT / "body6.txt").unlink(missing_ok=True)
        omni.usd.get_context().open_stage(SCENE)
        stage = omni.usd.get_context().get_stage()
        log(f"opened {SCENE}")

        # explicit body path from the scene's own list
        listed = json.loads(Path(INTERACTIVE).read_text(encoding="utf-8")).get("pickable", [])
        explicit = sorted(listed)[0] + "/Instance" if listed else None
        log(f"explicit candidate: {explicit}")

        from isaaclab.sim import SimulationCfg, SimulationContext

        sim = SimulationContext(SimulationCfg(dt=1.0 / 60.0))
        sim.reset()
        log("Isaac Lab SimulationContext reset (this is what attaches PhysX to the stage)")

        # independent count from USD, for reference
        plain = sum(1 for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI))
        with_proxies = sum(1 for p in Usd.PrimRange(stage.GetPseudoRoot(),
                                                    Usd.TraverseInstanceProxies(Usd.PrimAllPrimsPredicate))
                           if p.HasAPI(UsdPhysics.RigidBodyAPI))
        log(f"USD rigid bodies plain={plain} with_instance_proxies={with_proxies}")

        from omni.physics.tensors import create_simulation_view

        view = create_simulation_view("torch")
        for pattern in ("/Root/Meshes/**/Instance", explicit):
            if pattern is None:
                continue
            rb = view.create_rigid_body_view(pattern)
            count = None
            if rb is not None:
                try:
                    raw = rb.count
                    count = raw() if callable(raw) else raw
                except Exception as exc:  # noqa: BLE001
                    count = f"error: {type(exc).__name__}: {exc}"
            log(f"pattern {pattern!r} -> {type(rb).__name__ if rb is not None else 'None'} count={count}")
            if isinstance(count, int) and count > 0:
                t = rb.get_transforms()
                v = rb.get_velocities()
                log(f"  first body pos={[round(float(x), 4) for x in t[0].tolist()]} "
                    f"vel={[round(float(x), 4) for x in v[0].tolist()]}")
                for _ in range(120):
                    sim.step()
                t1 = rb.get_transforms()
                log(f"  after 120 steps pos={[round(float(x), 4) for x in t1[0].tolist()]}")

        # independent of the tensor view
        try:
            import omni.physx

            iface = omni.physx.get_physx_interface()
            names = [n for n in dir(iface) if "count" in n.lower() or "rigid" in n.lower()][:8]
            log(f"omni.physx interface: methods={names}")
            try:
                stats = omni.physx.get_physx_statistics_interface()
                data = stats.get_stats() if hasattr(stats, "get_stats") else None
                log(f"physx statistics: {str(data)[:300]}")
            except Exception as exc:  # noqa: BLE001
                log(f"physx statistics unavailable: {type(exc).__name__}: {exc}")
        except Exception as exc:  # noqa: BLE001
            log(f"omni.physx unavailable: {type(exc).__name__}: {exc}")
        return 0
    except BaseException:  # noqa: BLE001
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        log("FAILED: see error.txt")
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(3)  # SimulationApp.close() would swallow the traceback and exit 0
    finally:
        app.close()


if __name__ == "__main__":
    raise SystemExit(main())
