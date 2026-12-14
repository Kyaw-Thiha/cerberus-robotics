"""Compatibility shims for the GA stack, Track Q3. Local to q3; documented in the report.

Bug 1 (blocking): Isaac Lab `e3f7d9ff` (`isaaclab_physx/assets/articulation/articulation_data.py`, `joint_acc`)
passes `self.joint_vel` — a `ProxyArray` in Lab 3.0 — straight into `wp.launch(inputs=[...])`. Warp 1.17's argument
packer requires a `wp.array` and raises `RuntimeError: ... expects an array of type array(ndim=2, dtype=float32),
but passed value has type ProxyArray`. Every articulation initialization hits `joint_acc`, so no env can be built.

`patch_warp_proxy_args()` wraps `wp.launch` to unwrap anything exposing a `.warp` attribute (ProxyArray's explicit
warp accessor) in `inputs`/`outputs`. It is a compatibility shim, not a change to Lab or to the physics.
"""

from __future__ import annotations


def _unwrap(value):
    if hasattr(value, "warp") and not isinstance(value, (list, tuple)):
        candidate = value.warp
        if candidate is not None and type(candidate).__name__ == "array":
            return candidate
    return value


def patch_warp_proxy_args() -> dict:
    """Wrap ``warp.launch`` so ProxyArray arguments reach the kernel as wp.array. Idempotent."""
    import warp as wp

    if getattr(wp, "_q3_proxy_patch", None):
        return {"patched": True, "already": True}
    original = wp.launch

    def launch(kernel, *args, **kwargs):
        for key in ("inputs", "outputs"):
            seq = kwargs.get(key)
            if isinstance(seq, (list, tuple)):
                kwargs[key] = type(seq)(_unwrap(v) for v in seq)
        return original(kernel, *args, **kwargs)

    wp.launch = launch
    wp._q3_proxy_patch = launch
    return {"patched": True, "already": False, "warp": getattr(wp, "__version__", "unknown")}


def bypass_broken_joint_acc() -> dict:
    """Replace ``ArticulationData.joint_acc`` with a no-launch accessor.

    Even with ``wp.launch`` unwrapping ProxyArrays, the ``get_joint_acc_from_joint_vel`` kernel faults with a CUDA
    illegal access on this stack (measured with CUDA_LAUNCH_BLOCKING=1, 2026-12-04), and it runs inside every
    articulation's initialization, so no env can be built. S1 does not use joint acceleration (it logs position,
    velocity, effort and contact); this returns the existing (stale) buffer, keeping the ProxyArray type contract.
    """
    from isaaclab.utils.warp.proxy_array import (
        ProxyArray,  # type: ignore[import-not-found]
    )
    from isaaclab_physx.assets.articulation.articulation_data import (
        ArticulationData,  # type: ignore[import-not-found]
    )

    if getattr(ArticulationData, "_q3_joint_acc_patched", False):
        return {"patched": True, "already": True}

    def _joint_acc(self):
        if self._joint_acc_ta is None:
            self._joint_acc_ta = ProxyArray(self._joint_acc.data)
        return self._joint_acc_ta

    ArticulationData.joint_acc = property(_joint_acc)
    ArticulationData._q3_joint_acc_patched = True
    return {"patched": True, "already": False}


def neutralize_physx_close() -> dict:
    """Make ``PhysxManager.close`` a no-op while building an env.

    Lab's env constructor, when ``_init_sim()`` raises, calls ``SimulationContext.clear_instance()`` →
    ``PhysxManager.close()``, which blocks forever in ``omni.kit.app.get_app().update()`` on this stack (measured
    with faulthandler, 2026-12-04). The hang hides the original exception. With the close neutralised the real error
    is raised and can be fixed. One env per process group is built, so skipping the teardown costs nothing here.
    """
    from isaaclab_physx.physics.physx_manager import (
        PhysxManager,  # type: ignore[import-not-found]
    )

    if getattr(PhysxManager, "_q3_close_patched", False):
        return {"patched": True, "already": True}
    PhysxManager.close = classmethod(lambda cls: None)
    PhysxManager._q3_close_patched = True
    return {"patched": True, "already": False}


def patch_timeline_pump() -> dict:
    """Skip ``omni.kit.app.get_app().update()`` in PhysxManager play/pause/stop.

    ``SimulationContext.reset`` calls ``physics_manager.play()``, whose update() pump blocks forever on this headless,
    viewport-disabled app (faulthandler: physx_manager.py:584 in play). The pump only delivers timeline callbacks
    synchronously; physics stepping itself calls ``physx_sim.simulate`` directly, so S1 does not need it. If the
    timeline callbacks matter for a future stage, this patch must be revisited.
    """
    from isaaclab_physx.physics.physx_manager import (
        PhysxManager,  # type: ignore[import-not-found]
    )

    if getattr(PhysxManager, "_q3_pump_patched", False):
        return {"patched": True, "already": True}

    def _play(cls):
        cls._timeline.play()
        cls._sync_fabric_after_resume()

    def _pause(cls):
        cls._timeline.pause()

    def _stop(cls):
        cls._timeline.stop()

    PhysxManager.play = classmethod(_play)
    PhysxManager.pause = classmethod(_pause)
    PhysxManager.stop = classmethod(_stop)
    PhysxManager._q3_pump_patched = True
    return {"patched": True, "already": False}


def patch_actuator_indices() -> dict:
    """Move CPU actuator joint-index tensors to the control buffers' device at compute time.

    On this stack the actuator groups' ``joint_indices`` are created on CPU while the target/state buffers live on
    cuda, so the first ``ActuatorCollection.compute`` raises "indices should be either on cpu or on the same device as
    the indexed tensor" during articulation initialization. The wrap moves each tensor once, in place, before the
    original compute runs.
    """
    import torch
    from isaaclab.actuators.actuator_collection import (  # type: ignore[import-not-found]
        ActuatorCollection,
    )

    if getattr(ActuatorCollection, "_q3_indices_patched", False):
        return {"patched": True, "already": True}
    original = ActuatorCollection.compute

    def compute(self, dt: float = 0.0):
        for actuator, _ in getattr(self, "_execution_actuators", []):
            ji = getattr(actuator, "joint_indices", None)
            if isinstance(ji, torch.Tensor) and ji.device.type == "cpu":
                try:
                    target = self.target_command.position.torch
                    actuator.joint_indices = ji.to(target.device)
                except Exception:  # noqa: BLE001
                    pass
        return original(self, dt)

    ActuatorCollection.compute = compute
    ActuatorCollection._q3_indices_patched = True
    return {"patched": True, "already": False}
