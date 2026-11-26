"""The ARX5 arm, modelled for a LEGS-ONLY policy as a randomised base payload.

Why this exists
---------------
Every policy in this project drives only the 12 leg joints; the arm is held at the contract stowed
pose. What the arm still does to the legs is load them: it adds mass, and it moves the body's centre
of mass away from the trunk's. A Go2 checkpoint trained with no arm has never seen either. Rather
than fuse a 20-joint body into an environment that (a) is fragile on rough terrain and (b) the
authors' JEPLO env refuses outright, the arm is modelled where it actually acts on a walking policy:
as a payload on the ``base`` link.

What is modelled, and how honestly
----------------------------------
- **Mass**: a uniform extra ``mass_range_kg`` on top of the base link. The nominal runtime arm adds
  about 1.624 kg (bench: the asset sums to 3.455 kg of arm links; the spawned PhysX articulation
  reports 1.624 kg more than the asset sum -- an open session-8 finding, pinned in
  ``common/cerberus_description/identity.py``). Training samples 1.2-2.2 kg so the nominal value sits
  inside the range rather than on its edge.
- **Centre of mass**: the payload is a point mass at the arm mount, taken from the identity contract
  (``spec.GO2_ARX5_MOUNT_XYZ``, 0.07 m above the base origin). The *combined* base+payload CoM moves
  by ``m_payload / (m_base + m_payload) * mount`` -- ``com_shift_m`` below. Writing the mount offset
  directly onto the base CoM would overstate the shift by ~5x, so it is mass-weighted here.
- **Inertia**: the stock mass event is used with ``recompute_inertia=True`` (the same uniform-density
  rescaling ``IsaacLab-Arena`` uses), so inertia follows the mass instead of being left stale.
- **Not modelled**: the arm's own joint dynamics, its collision, and the payload's own inertia about
  its own centre. All three are second-order for walking; the arm is stowed and rigid.

Mass and CoM are sampled by two independent stock events, so a given environment's pair (m, c) is
drawn independently rather than tied. That widens the joint coverage slightly; it does not weaken it.

Deployment consequence: the resulting policy must be deployed on the fused body with the arm held at
the stowed pose, because that is the configuration whose mass and CoM it was trained around.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

# Payload used for the "nominal" (un-randomised) mass test: the runtime arm's own added mass.
ARM_PAYLOAD_NOMINAL_KG = 1.624
# Training range, from the session-12 handoff: wide enough to cover the arm plus a carried object.
ARM_PAYLOAD_TRAIN_RANGE_KG = (1.2, 2.2)
# Nominal Go2 trunk mass the mass-weighted CoM shift is computed against
# (``data/assets/go2_arx5/go2_arx5.usd.convert.json`` -> ``mass_by_group_kg.trunk``).
GO2_BASE_MASS_KG = 6.921
# Jitter on the payload's CoM around the mount point, metres, per axis (+-3 cm per the handoff).
ARM_PAYLOAD_COM_JITTER_M = 0.03
# Event-term names, so a run's dumped env.yaml names them the same way the report does.
MASS_TERM_NAME = "arm_payload_mass"
COM_TERM_NAME = "arm_payload_com"
PAYLOAD_BODY_NAME = "base"


def com_shift_m(
    payload_kg: float,
    base_mass_kg: float = GO2_BASE_MASS_KG,
    mount_xyz_m: Sequence[float] = (0.0, 0.0, 0.07),
) -> tuple[float, float, float]:
    """Mass-weighted shift of the base link's CoM for a point payload of ``payload_kg`` at the mount.

    The base link's recorded CoM is at the origin of the link frame for the stock Go2 USD, so the
    combined CoM is ``payload / (base + payload) * mount``; this returns that vector, i.e. the offset
    to ADD to the recorded CoM.
    """
    total = float(base_mass_kg) + float(payload_kg)
    if payload_kg < 0.0:
        raise ValueError(f"payload mass must be >= 0 kg, got {payload_kg}")
    if base_mass_kg <= 0.0:
        raise ValueError(f"base mass must be > 0 kg, got {base_mass_kg}")
    return tuple(float(component) * float(payload_kg) / total for component in mount_xyz_m)


def payload_com_range(
    mass_range_kg: Iterable[float],
    *,
    base_mass_kg: float = GO2_BASE_MASS_KG,
    mount_xyz_m: Sequence[float] = (0.0, 0.0, 0.07),
    jitter_m: float = ARM_PAYLOAD_COM_JITTER_M,
) -> dict[str, tuple[float, float]]:
    """Per-axis CoM offset range for the stock ``randomize_rigid_body_com`` event.

    Covers the mass-weighted mount shift at both ends of ``mass_range_kg`` plus ``+-jitter_m`` on each
    axis. The stock event ADDS its sample to the recorded CoM, which is exactly what ``com_shift_m``
    describes, so the numbers go straight into ``com_range``.
    """
    low, high = (float(v) for v in mass_range_kg)
    if low < 0.0 or high < low:
        raise ValueError(f"mass range must be 0 <= low <= high, got {(low, high)}")
    shifts = [com_shift_m(mass, base_mass_kg, mount_xyz_m) for mass in (low, high)]
    axes = ("x", "y", "z")
    return {
        axis: (
            min(shift[i] for shift in shifts) - float(jitter_m),
            max(shift[i] for shift in shifts) + float(jitter_m),
        )
        for i, axis in enumerate(axes)
    }


def mass_event_params(mass_range_kg: Iterable[float], body_name: str = PAYLOAD_BODY_NAME) -> dict:
    """Params for the stock ``randomize_rigid_body_mass`` event that adds the payload to ``body_name``."""
    low, high = (float(v) for v in mass_range_kg)
    if low < 0.0 or high < low:
        raise ValueError(f"mass range must be 0 <= low <= high, got {(low, high)}")
    return {
        "body_name": body_name,
        "mass_distribution_params": (low, high),
        "operation": "add",
        "recompute_inertia": True,
    }


def add_arm_payload(
    env_cfg,
    *,
    mass_range_kg: Iterable[float] = ARM_PAYLOAD_TRAIN_RANGE_KG,
    base_mass_kg: float = GO2_BASE_MASS_KG,
    mount_xyz_m: Sequence[float] = (0.0, 0.0, 0.07),
    jitter_m: float = ARM_PAYLOAD_COM_JITTER_M,
    asset_name: str = "robot",
) -> None:
    """Add the two payload event terms to ``env_cfg`` in place (both ``mode="startup"``).

    Startup mode is deliberate: the payload is a property of the robot, sampled once per environment,
    not something that should change under an episode's feet. Isaac Lab's startup events run once the
    scene exists, before the first reset, so the sampled mass/com is what every rollout of that env
    sees. Pod-only (imports ``isaaclab`` here, not at module import, so the math above stays testable
    on a workstation without Isaac).
    """
    from isaaclab.envs import mdp
    from isaaclab.managers import EventTermCfg as EventTerm
    from isaaclab.managers import SceneEntityCfg

    mass_params = mass_event_params(mass_range_kg, PAYLOAD_BODY_NAME)
    com_range = payload_com_range(
        mass_range_kg, base_mass_kg=base_mass_kg, mount_xyz_m=mount_xyz_m, jitter_m=jitter_m
    )
    setattr(
        env_cfg.events,
        MASS_TERM_NAME,
        EventTerm(
            func=mdp.randomize_rigid_body_mass,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg(asset_name, body_names=mass_params["body_name"]),
                "mass_distribution_params": mass_params["mass_distribution_params"],
                "operation": mass_params["operation"],
                "recompute_inertia": mass_params["recompute_inertia"],
            },
        ),
    )
    setattr(
        env_cfg.events,
        COM_TERM_NAME,
        EventTerm(
            func=mdp.randomize_rigid_body_com,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg(asset_name, body_names=PAYLOAD_BODY_NAME),
                "com_range": com_range,
            },
        ),
    )


def add_arm_payload_from_args(env_cfg, args_cli, *, asset_name: str = "robot") -> bool:
    """``add_arm_payload`` gated on ``--arm-payload LO HI``. Returns True when the payload is active.

    A single entry point for train.py and play.py so a training run and the eval that judges it cannot
    disagree about whether the arm is on the body.
    """
    masses = getattr(args_cli, "arm_payload", None)
    if not masses:
        return False
    add_arm_payload(env_cfg, mass_range_kg=(masses[0], masses[1]), asset_name=asset_name)
    return True


def apply_jeplo_payload_events(
    env_cfg,
    *,
    payload_kg: float | None = None,
    mass_range_kg: Iterable[float] | None = None,
    base_mass_kg: float = GO2_BASE_MASS_KG,
    mount_xyz_m: Sequence[float] = (0.0, 0.0, 0.07),
    jitter_m: float = ARM_PAYLOAD_COM_JITTER_M,
    extend_authors_range: bool = False,
    mass_term: str = "randomize_rigid_body_mass_base",
    com_term: str = "randomize_com_positions",
) -> dict:
    """Re-point the AUTHORS' JEPLO env events at the arm payload, in place, and report what changed.

    ``payload_kg`` (a fixed mass) is the controlled mass test: the arm is either absent (0.0) or on the
    body (1.624), with the CoM shifted by the mass-weighted mount offset -- nothing else moves.
    ``mass_range_kg`` is training: a random payload per environment.

    ``extend_authors_range=True`` adds the payload to the authors' own base-mass range instead of
    replacing it (their ``(-2.0, +5.0)`` kg hardware variation becomes ``(-2.0 + lo, 5.0 + hi)``), which
    is the "extend their existing mass randomisation to cover the arm" reading of the session-12 plan.
    The CoM jitter is widened by the authors' own +-3 cm when extending, since their offset and ours are
    then both in force.

    Pure python on purpose: it mutates ``params`` dicts on whatever event objects the cfg carries, so it
    works against the authors' Isaac Lab 2.3.2 (their events are ``EventTermCfg`` instances) without
    importing Isaac, and is testable on a workstation. Returns a plain dict for the run report.
    """
    if (payload_kg is None) == (mass_range_kg is None):
        raise ValueError("pass exactly one of payload_kg (fixed mass test) or mass_range_kg (training)")
    if payload_kg is not None:
        if float(payload_kg) < 0.0:
            raise ValueError(f"payload_kg must be >= 0, got {payload_kg}")
        low = high = float(payload_kg)
    else:
        low, high = (float(v) for v in mass_range_kg)
        if low < 0.0 or high < low:
            raise ValueError(f"mass range must be 0 <= low <= high, got {(low, high)}")

    events = getattr(env_cfg, "events", None)
    if events is None:
        raise ValueError("env_cfg has no .events to re-point")
    mass_event = getattr(events, mass_term, None)
    com_event = getattr(events, com_term, None)
    if mass_event is None or com_event is None:
        raise ValueError(
            f"env_cfg.events needs {mass_term!r} and {com_term!r}; found "
            f"{sorted(k for k in vars(events) if not k.startswith('_'))}"
        )

    before = tuple(mass_event.params.get("mass_distribution_params") or ())
    after_mass = (low, high)
    if extend_authors_range and len(before) == 2:
        after_mass = (float(before[0]) + low, float(before[1]) + high)
    mass_event.params["mass_distribution_params"] = after_mass
    mass_event.params["operation"] = "add"

    extra_jitter = ARM_PAYLOAD_COM_JITTER_M if extend_authors_range else 0.0
    com_range = payload_com_range(
        (low, high),
        base_mass_kg=base_mass_kg,
        mount_xyz_m=mount_xyz_m,
        jitter_m=float(jitter_m) + extra_jitter,
    )
    com_event.params["com_range"] = com_range

    return {
        "mass_term": mass_term,
        "mass_distribution_params_before": list(before),
        "mass_distribution_params_after": list(after_mass),
        "operation": "add",
        "com_term": com_term,
        "com_range": {axis: list(bounds) for axis, bounds in com_range.items()},
        "payload_kg": payload_kg,
        "base_mass_kg": float(base_mass_kg),
        "mount_xyz_m": [float(v) for v in mount_xyz_m],
        "com_jitter_m": float(jitter_m) + extra_jitter,
        "extend_authors_range": bool(extend_authors_range),
    }
