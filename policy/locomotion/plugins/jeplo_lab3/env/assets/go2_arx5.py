# Copyright (c) 2026 Cerberus (glue only; plugin GPL-3.0, see README.md).
"""Robot asset glue for the JEPLO env port.

The robot asset is NEVER hand-built here: it is the embodiment ``GO2_ARX5_CFG`` from
``common/cerberus_description/go2_arx5_cfg.py`` (stock Unitree Go2 body + ARX5 arm + gripper, 20 DoF).
Only the leg actuator group ``base_legs`` is replaced with JEPLO's ``UnitreeActuatorCfg_Go2HV``
(12 leg joints matched by exact name) because JEPLO's env/rewards/gain curriculum were tuned against
that actuator; the arm and gripper actuator groups keep the embodiment implicit PD drives.

Imports isaaclab lazily inside :func:`make_go2_arx5_robot_cfg` so this module imports on CPU.
UNTESTED IN SIMULATOR.
"""

from __future__ import annotations

LEG_ACTUATOR_GROUP = "base_legs"
"""Key of the leg actuator group in GO2_ARX5_CFG (stock UNITREE_GO2_CFG uses "base_legs")."""


def make_go2_arx5_robot_cfg(prim_path: str = "{ENV_REGEX_NS}/Robot", leg_actuator: str = "unitree_go2hv"):
    """Return GO2_ARX5_CFG with ``prim_path`` and the requested leg actuator model.

    Args:
        prim_path: articulation prim path expression.
        leg_actuator: ``"unitree_go2hv"`` (JEPLO Go2HV torque-speed + friction, defaults 25/0.5) or
            ``"embodiment"`` (keep GO2_ARX5_CFG's stock leg group as-is).
    """
    from common.cerberus_description.go2_arx5_cfg import GO2_ARX5_CFG
    from common.cerberus_description.go2_arx5_spec import GO2_LEG_JOINTS

    robot = GO2_ARX5_CFG.replace(prim_path=prim_path)
    if leg_actuator == "embodiment":
        return robot
    if leg_actuator != "unitree_go2hv":
        raise ValueError(f"unknown leg_actuator {leg_actuator!r}; expected 'unitree_go2hv' or 'embodiment'")

    from .unitree_actuator import UnitreeActuatorCfg_Go2HV

    legs = UnitreeActuatorCfg_Go2HV(
        joint_names_expr=list(GO2_LEG_JOINTS),
        stiffness=25.0,
        damping=0.5,
        friction=0.01,
        min_delay=0,
        max_delay=4,
    )
    actuators = dict(robot.actuators)
    actuators[LEG_ACTUATOR_GROUP] = legs
    return robot.replace(actuators=actuators)


__all__ = ["LEG_ACTUATOR_GROUP", "make_go2_arx5_robot_cfg"]
