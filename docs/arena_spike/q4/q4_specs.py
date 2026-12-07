"""Q4 named variants and their knob fragments (CONTRACT 3.1; PLAN.md section 4 is the spec).

One dict per variant, built from named fragments so that G8 and the leave-one-out variants cannot drift from the
single-knob variants: ``G8 = BASE + G1 + ... + G7`` and ``G8-Gi = BASE + (all fragments but Gi)``. A test pins that.

MEASURED base values (used only by the G7 fallback while ``q4phys`` has not landed): the E4 built env had
``dt = 0.01`` and ``decimation = 5`` (``~/cerberus-results/q3_e/E4/physics_dump.json``). G7 halves the physics step
and doubles the decimation so the 0.05 s *control* step is unchanged. When ``q4_physics.g7_spec_fragment()`` exists it
wins; the fallback is labelled ``source="fallback"`` by :func:`g7_fragment`.

Driver-only keys (stripped before the box runner sees the spec): ``trials``, ``kind``, ``label``, ``attempts``.
Everything else is a knob the runner applies and the read-back gate verifies.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent

# --- fixed base values ---------------------------------------------------------------------------------------
# The gripper drive every PLAN rung uses, requested explicitly so the read-back gate verifies it instead of trusting
# the asset default (Q3 measured the asset default at 1e3/1e2/50; the plan fixes drive 1e3).
DRIVE = {"drive_stiffness": 1000.0, "drive_damping": 100.0, "drive_effort": 50.0}

# E4's built env (MEASURED, physics_dump.json above). Only the fallback fragment needs them.
G7_BASE_DT_S = 0.01
G7_BASE_DECIMATION = 5
CCD_NOTE = ("CCD NOT APPLIED: Lab 3.0 disables CCD whenever GPU dynamics is on "
            "(isaaclab_physx/physics/physx_manager.py:838-843, q4_physics.py:22-24); G7/G8 run the "
            "physics-step half only")

# Rung 1 removes the controller and the planner: no IK, no planner, absolute joint targets, stiff arm, cube placed
# at the pad midpoint aligned with the closing axis.
RUNG1_BASE: dict = {
    **DRIVE,
    "procedure": "rung1_rigid",
    "rigid_gain_scale": 10.0,
    "cube_start": "pad_midpoint",
    "asset": "patched",
}

# The seven single-knob fragments of rung 1 (PLAN section 4, G1..G7). Disjoint keys on purpose: the merge is a union
# and the leave-one-out is the same union minus one entry.
FRAGMENTS: dict[str, dict] = {
    "G1": {"close_ramp_s": 2.0},
    "G2": {"asset": "padboxes", "pad_box_thickness_mm": 5.0},
    "G3": {"pad_friction": 2.0, "cube_friction": 2.0, "combine": "max"},
    "G4": {"drive_stiffness": 3000.0, "drive_effort": 150.0},  # damping unchanged (100)
    "G5": {"solver": True},
    "G6": {"contact_offset": 0.01, "rest_offset": 0.0},
    # G7 is the plan's "CCD on and physics dt halved". MEASURED by q4phys: Lab 3.0 disables CCD whenever GPU
    # dynamics is on (q4_physics.py:22-24), so requesting it can only produce a NOT RUN variant and would also
    # poison G8. The testable half (physics step halved, same control step) runs; CCD is recorded as NOT APPLIED.
    "G7": {"ccd": False},  # + the dt/decimation fragment from g7_fragment()
}


class _PhysicsFragment:
    _module = "unloaded"

    @classmethod
    def module(cls):
        if cls._module == "unloaded":
            path = HERE / "q4_physics.py"
            if not path.is_file():
                cls._module = None
            else:
                spec = importlib.util.spec_from_file_location("q4_physics", path)
                mod = importlib.util.module_from_spec(spec)
                try:
                    spec.loader.exec_module(mod)
                    cls._module = mod if callable(getattr(mod, "g7_spec_fragment", None)) else None
                except Exception:  # noqa: BLE001 - an unimportable physics module must not break the spec table
                    cls._module = None
        return cls._module


def g7_fragment() -> tuple[dict, str]:
    """The G7 physics-step fragment and where it came from.

    ``q4_physics.g7_spec_fragment()`` (owner ``q4phys``) wins when it exists. Until then: half the physics step,
    double the decimation (same 0.05 s control step). TODO(q4driver/q4phys): delete the fallback when the function
    lands; the tests pin both the fallback values and the unchanged control step.
    """
    mod = _PhysicsFragment.module()
    if mod is not None:
        try:
            raw = dict(mod.g7_spec_fragment())
            frag = {k: raw[k] for k in ("dt", "decimation") if k in raw}
            if {"dt", "decimation"} <= set(frag):
                return frag, "q4_physics.g7_spec_fragment"
        except Exception:  # noqa: BLE001
            pass
    return {"dt": G7_BASE_DT_S / 2.0, "decimation": G7_BASE_DECIMATION * 2}, "fallback"


def _fragment(name: str) -> dict:
    frag = dict(FRAGMENTS[name])
    if name == "G7":
        frag.update(g7_fragment()[0])
    return frag


def _merge(*parts: dict) -> dict:
    out: dict = {}
    for part in parts:
        out.update(part)
    return out


def base_spec() -> dict:
    return dict(RUNG1_BASE)


def rung1_spec(name: str) -> dict:
    """G0..G8 for rung 1 (PLAN section 4)."""
    if name == "G0":
        return base_spec()
    if name == "G8":
        return _merge(base_spec(), *(_fragment(k) for k in FRAGMENTS))
    if name in FRAGMENTS:
        return _merge(base_spec(), _fragment(name))
    raise KeyError(f"unknown rung-1 variant {name!r}")


def g8_min(remove: list[str]) -> dict:
    """G8 with the named fragments dropped (the leave-one-out verification variant)."""
    kept = [k for k in FRAGMENTS if k not in set(remove)]
    return _merge(base_spec(), *(_fragment(k) for k in kept))


def g8_minus(removed: str) -> dict:
    return g8_min([removed])


# --- rung 1 follow-up variants named by the branch table ------------------------------------------------------
def rung1_extra(name: str) -> dict:
    if name == "G2_10mm":
        return _merge(base_spec(), {"asset": "padboxes", "pad_box_thickness_mm": 10.0})
    if name == "G2G3":
        return _merge(base_spec(), _fragment("G2"), _fragment("G3"))
    if name == "G34x10":
        # friction x10 (2.0 -> 10.0) and gripper stiffness/effort x10 (1e3/50 -> 1e4/500); damping unchanged.
        return _merge(base_spec(), {"pad_friction": 10.0, "cube_friction": 10.0, "combine": "max",
                                    "drive_stiffness": 10000.0, "drive_effort": 500.0})
    if name == "G34x10_half":
        return _merge(rung1_extra("G34x10"), {"lift_speed_scale": 0.5})
    raise KeyError(f"unknown rung-1 extra {name!r}")


RUNG1_NAMES = ["G0", "G1", "G2", "G3", "G4", "G5", "G6", "G7", "G8"]
RUNG1_LOO_NAMES = [f"G8-{k}" for k in FRAGMENTS]
RUNG1_EXTRA_NAMES = ["G2_10mm", "G2G3", "G34x10", "G34x10_half", "G8_min"]
RUNG1_FOLLOW_UPS = RUNG1_LOO_NAMES + RUNG1_EXTRA_NAMES

# --- rung 2: put the controller back ---------------------------------------------------------------------------
# COORDINATOR UPDATE 2026-12-07 (cpu_findings/c0_hold_audit.md): the real pipeline already sends a closed-loop
# relative-IK servo every close/lift step, so K0 = as_run is the true control that must reproduce E4's 21-26 mm;
# the plan's literal zero hold is kept as K0z (and as K3z with the arm gains). K3 is E3's intent (as_run + x3).
RUNG2_HOLD = {"K0": "as_run", "K0z": "zero_delta", "K1": "closed_loop", "K2": "closed_loop",
              "K3": "as_run", "K3z": "zero_delta"}
RUNG2_EXTRA = {"K2": {"arm_drive_scale": 3.0}, "K3": {"arm_drive_scale": 3.0},
               "K3z": {"arm_drive_scale": 3.0}}
RUNG2_NAMES = ["K0", "K0z", "K1", "K2", "K3", "K3z"]
# Only if q4ctrl documents that the action config supports absolute-mode IK (PLAN rung 2 branch 3).
RUNG2_ABS_IK = {"K_absIK": {"ik_mode": "absolute"}}

# Keys that only the rung-1 rigid procedure can express. ``q4_rigid.py`` implements ``close_ramp_s`` and
# ``lift_height_m``; ``q4_run.py``'s pick path has a binary gripper action and no lift-height knob, and neither
# ``q4_physics.apply_physics_overrides`` nor ``q4_readback`` knows them, so carrying them into pick_pipeline would be a
# silent no-op (review C3). They are stripped when rung-1 physics is adopted, and a loud DROPPED_RIGID_ONLY decision is
# recorded by the driver.
RIGID_ONLY_KEYS = ("procedure", "rigid_gain_scale", "cube_start", "close_ramp_s", "lift_height_m")
RUNG1_ONLY_KEYS = RIGID_ONLY_KEYS  # historical name used by the driver/tests


def physics_fragments(rung1_name: str) -> dict:
    """The physics knobs a rung-1 variant selected: its spec minus the rung-1 procedure keys."""
    spec = rung1_spec(rung1_name) if rung1_name in RUNG1_NAMES else rung1_extra(rung1_name)
    return {k: v for k, v in spec.items() if k not in RUNG1_ONLY_KEYS}


def pick_spec(physics: dict, hold: str, **extra) -> dict:
    """A ``pick_pipeline`` variant on top of the physics rung 1 selected (rigid-only keys stripped)."""
    out = {k: v for k, v in physics.items() if k not in RIGID_ONLY_KEYS}
    out.update({"procedure": "pick_pipeline", "hold": hold})
    out.update(extra)
    return out


def rung2_spec(name: str, physics: dict | None = None) -> dict:
    physics = dict(RUNG1_BASE if physics is None else physics)
    if name in RUNG2_HOLD:
        return pick_spec(physics, RUNG2_HOLD[name], **RUNG2_EXTRA.get(name, {}))
    if name in RUNG2_ABS_IK:
        return pick_spec(physics, "closed_loop", **RUNG2_ABS_IK[name])
    raise KeyError(f"unknown rung-2 variant {name!r}")


# --- rung 3: real pose and timing ------------------------------------------------------------------------------
RUNG3_OFFSETS = {"R3_off0": 0.0, "R3_off-0.012": -0.012, "R3_off-0.019": -0.019}
RUNG3_NAMES = ["R3_off0", "R3_off-0.012", "R3_off-0.019", "R3_timing", "R3_mount0.0", "R3_mount0.07"]
RUNG3_MOUNT_Z = {"R3_mount0.0": 0.0, "R3_mount0.07": 0.07}


# Rung 3's mount variants are conditional on the planner/grasp targets assuming the arm base at z 0.0 (PLAN rung 3).
# q4ctrl documents mount_z_m=0.0 as NOT SUPPORTED (the fixed arm_mount_joint is baked at 0.07 in the URDF/USD) and
# 0.07 as the baked value, i.e. exactly R3_off0. The driver records both NOT RUN with these reasons instead of spending
# two Kit launches (review M2).
MOUNT_Z_STATUS = {
    "R3_mount0.0": (False, ("NOT SUPPORTED: mount_z_m=0.0 -- the arm mount is the fixed arm_mount_joint baked at "
                            "z=0.07 in the URDF/USD (q4_run.py::unsupported_reason; status/ctrl.md)")),
    "R3_mount0.07": (False, ("DUPLICATE: mount_z_m=0.07 is the baked mount value, so this variant is R3_off0 with an "
                             "identical spec; skipped rather than spent")),
}


def rung3_variants(base: dict) -> dict[str, dict]:
    """Rung 3 variants on top of the rung-2 config that survived (``base`` is a pick_pipeline spec)."""
    out = {name: {**base, "pick_center_dz": dz} for name, dz in RUNG3_OFFSETS.items()}
    out["R3_timing"] = {**base, "settle_delay_s": 0.3, "lift_speed_scale": 0.5}
    out.update({name: {**base, "mount_z_m": z} for name, z in RUNG3_MOUNT_Z.items()})
    return out


# --- rung 4 and rung R ----------------------------------------------------------------------------------------
ACCEPT10_NAME = "ACCEPT10"
REF_LAB_NAME = "REF_LAB"

# Lab's own Franka lift is launched from outside this repo's Arena path; until a launcher is documented, real mode
# returns NOT AVAILABLE with this reason and the rule treats it as an uncovered case (STOP and report).
LAB_REFERENCE = {
    "available": False,
    "reason": ("no unmodified Lab reference launcher is wired into this repo on the image yet; "
               "docs/arena_spike/lab_lift_check.py is a probe, not the Lab reference task"),
}


def lab_reference() -> dict:
    return dict(LAB_REFERENCE)


def accept10_spec(committed: dict | None = None) -> dict:
    base = dict(committed or rung2_spec("K1"))
    base["trials"] = 10
    base["procedure"] = "pick_pipeline"
    return base


def ref_lab_spec() -> dict:
    return {"procedure": "lab_reference", "trials": 10, "kind": "lab_reference"}


# --- the table -------------------------------------------------------------------------------------------------
RUNGS: dict[str, list[str]] = {
    "1": list(RUNG1_NAMES),
    "2": list(RUNG2_NAMES),
    "3": list(RUNG3_NAMES),
    "4": [ACCEPT10_NAME],
    "R": [REF_LAB_NAME],
}

DRIVER_ONLY_KEYS = ("trials", "kind", "label", "attempts")


def get(name: str, *, physics: dict | None = None, base: dict | None = None,
        committed: dict | None = None) -> dict:
    """The spec for one variant name. Dynamic variants need the rung context they were adopted in."""
    if name in RUNG1_NAMES:
        return rung1_spec(name)
    if name.startswith("G8-"):
        return g8_minus(name.removeprefix("G8-"))
    if name in RUNG1_EXTRA_NAMES:
        if name == "G8_min":
            raise ValueError("G8_min is built by the driver from the leave-one-out results (q4_specs.g8_min)")
        return rung1_extra(name)
    if name in RUNG2_HOLD or name in RUNG2_ABS_IK:
        return rung2_spec(name, physics)
    if name in RUNG3_NAMES:
        variants = rung3_variants(base or rung2_spec("K1", physics))
        return variants[name]
    if name == ACCEPT10_NAME:
        return accept10_spec(committed)
    if name == REF_LAB_NAME:
        return ref_lab_spec()
    raise KeyError(f"unknown Q4 variant {name!r}")


def runtime_spec(spec: dict) -> dict:
    """Driver-only keys stripped; the box runner receives exactly the knobs it must apply and verify."""
    return {k: v for k, v in spec.items() if k not in DRIVER_ONLY_KEYS}
