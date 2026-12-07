"""Raw PhysX contact normals between each pad and the cube, for the Arena path (no pad sensor).

H11: Q2's Arena path has a contact sensor on the *cube* (`contact_sensor_dex_cube`), not on the pads, so no
pad→cube force was ever recorded. The task sensor proves the cube prim carries `PhysxContactReportAPI`, which is
exactly the precondition the PhysX tensor API needs. This module therefore creates its own
`RigidContactView` with the cube as the sensor body and the two pad bodies as filters, and reads
`get_contact_data`, whose third return value is the per-contact-point world normal.

Every failure is captured, never raised: a run without the view records `available: false` with the reason and
falls back to the cube's net contact force (direction only) in the recorder trace.
"""

from __future__ import annotations


def _to_list(value):
    """torch / warp / numpy / list alike -> nested python list."""
    try:
        import warp as wp

        return wp.to_torch(value).detach().cpu().tolist()
    except Exception:  # noqa: BLE001
        pass
    try:
        if hasattr(value, "detach"):
            return value.detach().cpu().tolist()
        if hasattr(value, "numpy"):
            return value.numpy().tolist()
    except Exception:  # noqa: BLE001
        pass
    return value


def _physx_manager():
    try:
        from isaaclab_physx.physics import PhysxManager

        return PhysxManager
    except Exception:  # noqa: BLE001
        from isaaclab.sim import SimulationManager

        return SimulationManager


class PadCubeContacts:
    """Per-step contact points/normals between the cube and each pad.

    ``sample()`` is called after every control step; it returns a JSON-ready dict. It never raises.
    """

    def __init__(self, env, cube_name: str, pad_names=("link7", "link8")):
        self.ok = False
        self.error: str | None = None
        self.dt = 0.01
        self.pad_names = list(pad_names)
        self.view = None
        self._labels: list[str] = []
        try:
            self.dt = float(env.cfg.sim.dt)
        except Exception:  # noqa: BLE001
            pass
        try:
            stage = None
            try:
                import omni.usd

                stage = omni.usd.get_context().get_stage()
            except Exception:  # noqa: BLE001
                pass
            cube_prim = self._find_prim(env, stage, cube_name)
            pad_prims = [self._find_prim(env, stage, name, robot=True) for name in self.pad_names]
            if cube_prim is None or any(p is None for p in pad_prims):
                raise RuntimeError(f"prims not found (cube={cube_prim}, pads={pad_prims})")
            manager = _physx_manager()
            sim = manager.get_physics_sim_view()
            # One sensor pattern (the cube), one filter list (both pads). Isaac Sim orders bodies pattern-major.
            self.view = sim.create_rigid_contact_view(
                [str(cube_prim.GetPath())],
                filter_patterns=[[str(p.GetPath()) for p in pad_prims]],
                max_contact_data_count=64,
            )
            self._labels = list(self.pad_names)
            self.ok = True
        except Exception as exc:  # noqa: BLE001 - contact logging must never fail the attempt
            self.error = f"{type(exc).__name__}: {exc}"

    @staticmethod
    def _find_prim(env, stage, name: str, robot: bool = False):
        if stage is None:
            return None
        try:
            if robot:
                base = env.scene["robot"].cfg.prim_path.replace("{ENV_REGEX_NS}", "/World/envs/env_0")
                root = stage.GetPrimAtPath(base)
                if root:
                    from pxr import Usd, UsdPhysics

                    # The robot and its links are instanceable; a plain PrimRange sees only the instance root.
                    best = None
                    for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
                        if prim.GetName() != name or not prim.IsActive():
                            continue
                        has_col = any(q.HasAPI(UsdPhysics.CollisionAPI)
                                      for q in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()))
                        score = (2 if prim.HasAPI(UsdPhysics.RigidBodyAPI) else 0) + (1 if has_col else 0)
                        if best is None or score > best[0]:
                            best = (score, prim)
                    if best:
                        return best[1]
            else:
                base = env.scene[name].cfg.prim_path.replace("{ENV_REGEX_NS}", "/World/envs/env_0")
                prim = stage.GetPrimAtPath(base)
                if prim:
                    return prim
        except Exception:  # noqa: BLE001 - fall through to the name scan
            pass
        return _scan_stage(stage, name)

    def sample(self) -> dict:
        if not self.ok:
            return {"available": False, "error": self.error, "pairs": []}
        try:
            forces, points, normals, seps, counts, starts = self.view.get_contact_data(dt=self.dt)
            counts = _to_list(counts)
            starts = _to_list(starts)
            pairs = []
            total = 0
            for j, label in enumerate(self._labels):
                try:
                    start = int(starts[0][j])
                    count = int(counts[0][j])
                except Exception:  # noqa: BLE001 - flat buffers on some builds
                    start = int(starts[j])
                    count = int(counts[j])
                entry = {"pad": label, "count": count,
                         "points_w": [], "normals_w": [], "force_n": [], "separation_m": []}
                for k in range(start, start + count):
                    entry["points_w"].append([round(float(v), 6) for v in points[k]])
                    entry["normals_w"].append([round(float(v), 6) for v in normals[k]])
                    entry["force_n"].append(round(float(forces[k][0] if isinstance(forces[k], list) else forces[k]), 4))
                    entry["separation_m"].append(
                        round(float(seps[k][0] if isinstance(seps[k], list) else seps[k]), 6))
                total += count
                pairs.append(entry)
            return {"available": True, "backend": "physx.RigidContactView.get_contact_data",
                    "dt": self.dt, "pairs": pairs, "total": total}
        except Exception as exc:  # noqa: BLE001
            self.error = f"{type(exc).__name__}: {exc}"
            self.ok = False
            return {"available": False, "error": self.error, "pairs": []}


def _scan_stage(stage, name: str):
    """Fallback lookup by prim name under /World/envs. Needed because an Arena entity's cfg.prim_path can be
    unresolved at runtime (box 1204088: the probe returned cube=None and pads=[None, None])."""
    try:
        from pxr import Usd, UsdPhysics

        best = None
        for prim in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
            if prim.GetName() != name or not prim.IsActive():
                continue
            if not str(prim.GetPath()).startswith("/World/envs/"):
                continue
            has_col = any(q.HasAPI(UsdPhysics.CollisionAPI)
                          for q in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()))
            score = (2 if prim.HasAPI(UsdPhysics.RigidBodyAPI) else 0) + (1 if has_col else 0)
            if best is None or score > best[0]:
                best = (score, prim)
        return best[1] if best else None
    except Exception:  # noqa: BLE001
        return None


def cube_net_force(env, cube_name: str) -> dict:
    """Direction-only fallback: the cube's net contact force (world) from the unmodified scene."""
    try:
        from common.cerberus_compat.isaac_data import as_tensor

        data = env.scene[cube_name].data
        for attr in ("net_forces_w", "net_contact_forces_w"):
            value = getattr(data, attr, None)
            if value is not None:
                vec = as_tensor(value)[0]
                try:
                    vec = vec[0]
                except Exception:  # noqa: BLE001
                    pass
                return {"available": True, "attr": attr,
                        "force_w": [round(float(v), 4) for v in vec.tolist()]}
        return {"available": False, "error": f"no net-force field on {type(data).__name__}"}
    except Exception as exc:  # noqa: BLE001
        return {"available": False, "error": f"{type(exc).__name__}: {exc}"}
