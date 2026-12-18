"""Scripted pick-and-place waypoint state machine for the W2a stack task. Pure python (no torch, no isaaclab).

Sequence for "put cube_2 on cube_1": above pick (gripper open) -> descend -> close (pause) -> lift -> above place ->
descend -> open (pause) -> retreat -> done.

Action convention (the one Isaac Lab Mimic's `target_eef_pose_to_action` uses for the stock Franka stack task, and
the one of the env's single `DifferentialInverseKinematicsActionCfg(use_relative_mode=True, scale=IK_ACTION_SCALE)`):

    action[0:3]  position error target - current (metres), NOT divided by the IK scale
    action[3:6]  rotation error as an axis-angle vector (radians), world/base frame
    action[6]    gripper: +1 open, -1 close (`BinaryJointPositionAction`: a negative command closes)

The controller then moves the commanded pose by `IK_ACTION_SCALE * action` per env step. To keep the arm
inside what the IK can track, the position/rotation parts are norm-clipped so that the *commanded* step stays
below `max_command_step_m` / `max_command_rot_rad`, i.e. `|action| <= max_command / ik_scale`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

Vec3 = tuple[float, float, float]

GRIPPER_ACTION_OPEN = 1.0
GRIPPER_ACTION_CLOSE = -1.0
ACTION_DIM = 7

# Q4 hold modes (PLAN C1 / CONTRACT 3.1). "as_run" is the behaviour every pre-Q4 caller had.
HOLD_MODES: tuple[str, ...] = ("as_run", "zero_delta", "closed_loop")


class Phase(str, Enum):
    ABOVE_PICK = "above_pick"
    DESCEND_PICK = "descend_pick"
    CLOSE = "close"
    LIFT = "lift"
    ABOVE_PLACE = "above_place"
    DESCEND_PLACE = "descend_place"
    OPEN = "open"
    RETREAT = "retreat"
    DONE = "done"
    FAILED = "failed"


PHASE_ORDER: tuple[Phase, ...] = (
    Phase.ABOVE_PICK,
    Phase.DESCEND_PICK,
    Phase.CLOSE,
    Phase.LIFT,
    Phase.ABOVE_PLACE,
    Phase.DESCEND_PLACE,
    Phase.OPEN,
    Phase.RETREAT,
)


def _sub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _norm(v: Vec3) -> float:
    return math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])


def _scale(v: Vec3, k: float) -> Vec3:
    return (v[0] * k, v[1] * k, v[2] * k)


def _up(p: Vec3, dz: float) -> Vec3:
    return (p[0], p[1], p[2] + dz)


def clip_norm(v: Vec3, limit: float) -> Vec3:
    """Scale `v` down to norm `limit` if longer (direction preserved); shorter vectors pass unchanged."""
    n = _norm(v)
    if n <= limit or n == 0.0:
        return (float(v[0]), float(v[1]), float(v[2]))
    k = limit / n
    return (v[0] * k, v[1] * k, v[2] * k)


@dataclass(frozen=True)
class PickPlaceConfig:
    cube_size: float = 0.04
    hover_height: float = 0.10  # TCP height above the grasp / release pose during approach and transport (m)
    grasp_z_offset: float = (
        0.0  # TCP height above the cube centre at grasp (m); tune on the pod
    )
    place_margin: float = 0.004  # extra height above the cube_1 top at release (m)
    ik_scale: float = 0.5  # the DiffIK action scale (IK_ACTION_SCALE)
    max_command_step_m: float = 0.015  # max commanded TCP translation per env step (m)
    max_command_rot_rad: float = 0.04  # max commanded rotation per env step (rad)
    gain_pos: float = 1.0
    gain_rot: float = 1.0
    hover_pos_tol: float = 0.015
    fine_pos_tol: float = 0.006
    rot_tol: float = 0.08
    place_rot_tol: float | None = None  # looser rotation tolerance for the place phases only (None = rot_tol)
    close_pause_steps: int = 40  # pod-tested: fingers still ~0.025 m open after 15 steps and slip before lift
    open_pause_steps: int = 12
    max_phase_steps: int = 300
    # --- Q4 hold modes (PLAN C1). Defaults reproduce the pre-Q4 behaviour byte for byte. ---------------------
    hold_mode: str = (
        "as_run"  # "as_run" | "zero_delta" | "closed_loop"; see `closed_loop_action`
    )
    lift_speed_m_s: float = 0.10  # closed_loop LIFT: commanded z rate of the grasp target (m/s)
    lift_speed_scale: float = 1.0  # 0.5 = half-speed lift
    settle_delay_s: float = 0.0  # zero-speed wait after the close, before the lift target moves (s)
    control_dt: float = 0.05  # seconds per env.step (sim.dt * decimation); only the LIFT ramp uses it
    # --- place-phase diagnosis (S17). Defaults reproduce the pre-S17 behaviour exactly. ---------------------
    # > 0: after ABOVE_PLACE arrival, hold the pose (zero motion, gripper stays CLOSE) for this many control
    # steps BEFORE switching to DESCEND_PLACE. 0 (default) = no hold, the next step is the descent.
    place_hold_steps: int = 0
    # Multiplies the per-step command clip during DESCEND_PLACE only (like `lift_speed_scale` for LIFT).
    # 1.0 (default) = the full `max_command_step_m` descent, i.e. unchanged.
    descend_place_speed_scale: float = 1.0
    # --- strict-place flow (S18). False (default) reproduces the pre-S18 arrival tests exactly. --------------
    # True: DESCEND_PLACE accepts the cube within the pre-registered T2 plate footprint and rest-z tolerance
    # (skill.yaml strict_success: plate_half_extents_m 0.05, place_z_tol_m 0.015), ignoring wrist rotation;
    # RETREAT accepts vertical hover clearance only. Numeric tolerances are NOT loosened.
    strict_place_flow: bool = False
    strict_place_half_extents_m: tuple[float, float] = (0.05, 0.05)
    strict_place_z_tol_m: float = 0.015

    def __post_init__(self) -> None:
        positive = (
            "cube_size",
            "hover_height",
            "ik_scale",
            "max_command_step_m",
            "max_command_rot_rad",
            "lift_speed_m_s",
            "lift_speed_scale",
            "descend_place_speed_scale",
            "control_dt",
        )
        for name in positive + ("hover_pos_tol", "fine_pos_tol", "rot_tol"):
            if not getattr(self, name) > 0.0:
                raise ValueError(f"{name} must be > 0, got {getattr(self, name)!r}")
        if (
            self.close_pause_steps < 1
            or self.open_pause_steps < 1
            or self.max_phase_steps < 1
        ):
            raise ValueError("pause/timeout step counts must be >= 1")
        if self.hold_mode not in HOLD_MODES:
            raise ValueError(f"hold_mode must be one of {HOLD_MODES}, got {self.hold_mode!r}")
        if self.settle_delay_s < 0.0:
            raise ValueError(f"settle_delay_s must be >= 0, got {self.settle_delay_s!r}")
        if self.place_hold_steps < 0:
            raise ValueError(f"place_hold_steps must be >= 0, got {self.place_hold_steps!r}")
        if self.place_hold_steps >= self.max_phase_steps:
            # The hold is a deliberate wait and is not cut short by the phase timeout; requiring it to fit inside
            # `max_phase_steps` keeps "no phase lasts longer than the budget" true for every accepted config.
            raise ValueError(
                f"place_hold_steps ({self.place_hold_steps}) must be < max_phase_steps ({self.max_phase_steps})"
            )
        if len(self.strict_place_half_extents_m) != 2 or any(
            not (float(v) > 0.0) for v in self.strict_place_half_extents_m
        ):
            raise ValueError(
                "strict_place_half_extents_m must be two positive numbers, got "
                f"{self.strict_place_half_extents_m!r}"
            )
        if not (self.strict_place_z_tol_m > 0.0):
            raise ValueError(
                f"strict_place_z_tol_m must be > 0, got {self.strict_place_z_tol_m!r}"
            )

    @property
    def max_pos_action(self) -> float:
        """Largest allowed |position action| (m); commanded step = ik_scale * action <= max_command_step_m."""
        return self.max_command_step_m / self.ik_scale

    @property
    def max_rot_action(self) -> float:
        return self.max_command_rot_rad / self.ik_scale


@dataclass(frozen=True)
class ScriptedAction:
    pos: Vec3
    rot: Vec3
    gripper: float
    phase: Phase

    def as_list(self) -> list[float]:
        return [*self.pos, *self.rot, self.gripper]


@dataclass(frozen=True)
class Waypoint:
    phase: Phase
    target: Vec3
    gripper: float
    pos_tol: float
    hold_steps: int = (
        0  # > 0: advance after this many steps in the phase, regardless of position
    )


def relative_ik_action(
    err_pos: Vec3, err_rot: Vec3, cfg: PickPlaceConfig, limit_scale: float = 1.0
) -> tuple[Vec3, Vec3]:
    """Clipped relative-IK position/rotation action for the given errors (target minus current).

    ``limit_scale`` shrinks the per-step command limit (used by ``lift_speed_scale`` during LIFT only, Q4 M4).
    ``1.0`` multiplies by exactly one, so the default path is unchanged.
    """
    pos = clip_norm(_scale(err_pos, cfg.gain_pos), cfg.max_pos_action * limit_scale)
    rot = clip_norm(_scale(err_rot, cfg.gain_rot), cfg.max_rot_action * limit_scale)
    return pos, rot


def commanded_delta(action_part: Vec3, ik_scale: float) -> Vec3:
    """What the DiffIK action term adds to the commanded pose for this action part (`scale * action`)."""
    return _scale(action_part, ik_scale)


def closed_loop_action(
    err_pos: Vec3, err_rot: Vec3, cfg: PickPlaceConfig, limit_scale: float = 1.0
) -> tuple[Vec3, Vec3]:
    """PLAN C1 servo: the commanded pose delta IS the error, clipped to the per-step command limit.

    The action term moves the commanded pose by `ik_scale * action` per env step, so an action of
    `clip(err, limit) / ik_scale` commands a full-error step (up to the limit). `as_run` instead commands
    `ik_scale * clip(err, limit / ik_scale)`, i.e. only a fraction `ik_scale` (0.5) of the error: a first-order
    servo whose steady-state error under a constant external push is `F / (K * ik_scale)` instead of `F / K`.
    This mode is therefore strictly stiffer and can never command a zero delta while the error is nonzero.
    """
    delta = clip_norm(err_pos, cfg.max_command_step_m * limit_scale)
    delta_rot = clip_norm(err_rot, cfg.max_command_rot_rad * limit_scale)
    return (_scale(delta, 1.0 / cfg.ik_scale), _scale(delta_rot, 1.0 / cfg.ik_scale))


class ScriptedPickPlace:
    """Waypoint state machine. Call `reset()` once per episode, then `step()` once per env step."""

    def __init__(self, cfg: PickPlaceConfig | None = None) -> None:
        self.cfg = cfg or PickPlaceConfig()
        self._plan: list[Waypoint] = []
        self._index = 0
        self._phase_steps = 0
        self.total_steps = 0
        self.phase: Phase = Phase.DONE
        self.failure_reason: str | None = None
        self._grasp: Vec3 = (0.0, 0.0, 0.0)
        # Whole control steps of zero-speed wait after the close; the LIFT target only starts moving after them.
        self._settle_s = float(self.cfg.settle_delay_s)
        dt = float(self.cfg.control_dt)
        self._settle_steps = math.ceil(max(0.0, self._settle_s) / dt - 1e-9) if self._settle_s > 0.0 else 0
        self.settle_s = self._settle_steps * dt
        # Place-phase hold (S17): control steps of zero motion already spent at ABOVE_PLACE. Reset on phase entry.
        self._place_hold_steps_done = 0

    # -- planning ----------------------------------------------------------------------------------------------
    def reset(self, pick_pos: Vec3, place_pos: Vec3) -> None:
        """Plan an episode: grasp the cube centred at `pick_pos`, release it on top of the cube at `place_pos`.

        Both are cube-centre positions in the frame the TCP position is reported in (the env frame).
        """
        c = self.cfg
        grasp = _up(pick_pos, c.grasp_z_offset)
        release = _up(place_pos, c.cube_size + c.grasp_z_offset + c.place_margin)
        hover, fine = c.hover_pos_tol, c.fine_pos_tol
        self._grasp = grasp
        self._plan = [
            Waypoint(
                Phase.ABOVE_PICK, _up(grasp, c.hover_height), GRIPPER_ACTION_OPEN, hover
            ),
            Waypoint(Phase.DESCEND_PICK, grasp, GRIPPER_ACTION_OPEN, fine),
            Waypoint(
                Phase.CLOSE,
                grasp,
                GRIPPER_ACTION_CLOSE,
                fine,
                hold_steps=c.close_pause_steps,
            ),
            Waypoint(
                Phase.LIFT, _up(grasp, c.hover_height), GRIPPER_ACTION_CLOSE, hover
            ),
            Waypoint(
                Phase.ABOVE_PLACE,
                _up(release, c.hover_height),
                GRIPPER_ACTION_CLOSE,
                hover,
            ),
            Waypoint(Phase.DESCEND_PLACE, release, GRIPPER_ACTION_CLOSE, fine),
            Waypoint(
                Phase.OPEN,
                release,
                GRIPPER_ACTION_OPEN,
                fine,
                hold_steps=c.open_pause_steps,
            ),
            Waypoint(
                Phase.RETREAT, _up(release, c.hover_height), GRIPPER_ACTION_OPEN, hover
            ),
        ]
        self._index = 0
        self._phase_steps = 0
        self._place_hold_steps_done = 0
        self.total_steps = 0
        self.phase = self._plan[0].phase
        self.failure_reason = None

    @property
    def plan(self) -> tuple[Waypoint, ...]:
        return tuple(self._plan)

    @property
    def done(self) -> bool:
        return self.phase is Phase.DONE

    @property
    def phase_elapsed_s(self) -> float:
        """Seconds spent in the current phase (control steps x ``control_dt``)."""
        return self._phase_steps * float(self.cfg.control_dt)

    @property
    def failed(self) -> bool:
        return self.phase is Phase.FAILED

    @property
    def finished(self) -> bool:
        return self.done or self.failed

    @property
    def target(self) -> Vec3 | None:
        return (
            self._plan[self._index].target if self._plan and not self.finished else None
        )

    @property
    def command_target(self) -> Vec3 | None:
        """The pose the servo is commanded toward on the next `step()` (the LIFT ramp target, not the endpoint).

        `target` stays the static waypoint (the arrival test and every pre-Q4 caller read it); `command_target`
        differs only inside LIFT, where `closed_loop` ramps z and any mode holds through `settle_delay_s`.
        """
        if not self._plan or self.finished:
            return None
        return self._command_target(self._plan[self._index])

    def _command_target(self, wp: Waypoint) -> Vec3:
        if wp.phase is not Phase.LIFT:
            return wp.target
        elapsed_s = self._phase_steps * self.cfg.control_dt
        if elapsed_s < self._settle_s:
            return self._grasp  # zero-speed wait at the grasp pose before the lift starts
        if self.cfg.hold_mode != "closed_loop":
            return wp.target
        speed = self.cfg.lift_speed_m_s * self.cfg.lift_speed_scale
        dz = min(self.cfg.hover_height, speed * (elapsed_s - self._settle_s))
        return (self._grasp[0], self._grasp[1], self._grasp[2] + dz)

    def _place_hold_pending(self, wp: Waypoint) -> bool:
        """True while ABOVE_PLACE arrival must be held (zero motion) before DESCEND_PLACE starts."""
        return (
            wp.phase is Phase.ABOVE_PLACE
            and self.cfg.place_hold_steps > 0
            and self._place_hold_steps_done < self.cfg.place_hold_steps
        )

    # -- stepping ----------------------------------------------------------------------------------------------
    def step(
        self,
        eef_pos: Vec3,
        rot_err: Vec3 = (0.0, 0.0, 0.0),
        cube_pos: Vec3 | None = None,
    ) -> ScriptedAction:
        """Next action for the observed TCP position and the axis-angle rotation error (desired minus current).

        ``cube_pos`` (optional, env-local) is only read by the strict-place DESCEND_PLACE arrival test. When it
        is omitted, the pre-S18 DESCEND_PLACE arrival test is used even in strict mode.
        """
        if not self._plan:
            raise RuntimeError("ScriptedPickPlace.step() called before reset()")
        eef = (float(eef_pos[0]), float(eef_pos[1]), float(eef_pos[2]))
        rot = (float(rot_err[0]), float(rot_err[1]), float(rot_err[2]))
        if self.finished:
            return ScriptedAction(
                (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), GRIPPER_ACTION_OPEN, self.phase
            )

        wp = self._plan[self._index]
        err = _sub(wp.target, eef)
        if wp.hold_steps > 0:
            arrived = self._phase_steps >= wp.hold_steps
        elif (
            self.cfg.strict_place_flow
            and wp.phase is Phase.DESCEND_PLACE
            and cube_pos is not None
        ):
            # Pre-registered T2 placement tolerance (strict_success in skill.yaml): cube centre inside the plate
            # footprint and within place_z_tol of rest height (release target is place_margin above rest).
            cube = (float(cube_pos[0]), float(cube_pos[1]), float(cube_pos[2]))
            half_x, half_y = self.cfg.strict_place_half_extents_m
            rest_z = wp.target[2] - self.cfg.place_margin
            arrived = (
                abs(cube[0] - wp.target[0]) <= half_x + 1e-12
                and abs(cube[1] - wp.target[1]) <= half_y + 1e-12
                and abs(cube[2] - rest_z) <= self.cfg.strict_place_z_tol_m + 1e-12
            )
        elif self.cfg.strict_place_flow and wp.phase is Phase.RETREAT:
            # After release only vertical clearance matters; place xy/rotation may exceed the pick tolerances.
            arrived = abs(eef[2] - wp.target[2]) <= wp.pos_tol
        else:
            rot_tol = self.cfg.rot_tol
            if self.cfg.place_rot_tol is not None and wp.phase in (Phase.ABOVE_PLACE, Phase.DESCEND_PLACE):
                rot_tol = self.cfg.place_rot_tol
            arrived = _norm(err) <= wp.pos_tol and _norm(rot) <= rot_tol

        if arrived and self._place_hold_pending(wp):
            # S17 place hold: arrived above the place point, but freeze the pose (zero action, gripper CLOSE)
            # for `place_hold_steps` control steps before the descent. A zero action commands no motion, and
            # the phase stays ABOVE_PLACE, so the trace shows the wait where it happens.
            self._place_hold_steps_done += 1
            self._phase_steps += 1
            self.total_steps += 1
            return ScriptedAction(
                (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), GRIPPER_ACTION_CLOSE, wp.phase
            )

        if arrived:
            self._index += 1
            self._phase_steps = 0
            self._place_hold_steps_done = 0  # phase entry: the hold counter starts over
            if self._index >= len(self._plan):
                self.phase = Phase.DONE
                return ScriptedAction(
                    (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), GRIPPER_ACTION_OPEN, self.phase
                )
            wp = self._plan[self._index]
            err = _sub(wp.target, eef)
            self.phase = wp.phase
        elif self._phase_steps >= self.cfg.max_phase_steps:
            self.phase = Phase.FAILED
            self.failure_reason = (
                f"timeout in {wp.phase.value} after {self._phase_steps} steps: "
                f"pos_err={_norm(err):.4f} m, rot_err={_norm(rot):.4f} rad"
            )
            return ScriptedAction(
                (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), GRIPPER_ACTION_OPEN, self.phase
            )

        self._phase_steps += 1
        self.total_steps += 1
        cmd_err = _sub(self._command_target(wp), eef)
        # Q4 M4: the lift speed scale shrinks the per-step command limit during LIFT for EVERY hold mode, so rung 3's
        # "lift at half speed" is not a silent no-op when the adopted mode is as_run or zero_delta.
        if wp.phase is Phase.LIFT:
            limit_scale = self.cfg.lift_speed_scale
        elif wp.phase is Phase.DESCEND_PLACE:
            # S17: a slower descent (smaller per-step clip) so the cube is less likely to be knocked out.
            limit_scale = self.cfg.descend_place_speed_scale
        else:
            limit_scale = 1.0
        if self.cfg.hold_mode == "zero_delta" and wp.phase in (Phase.CLOSE, Phase.LIFT):
            # CONTRACT 3.1: the literal zero pose command (a joint-space hold in Lab's action term).
            pos_action, rot_action = (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
        elif self.cfg.hold_mode == "closed_loop" and wp.phase in (Phase.CLOSE, Phase.LIFT):
            pos_action, rot_action = closed_loop_action(cmd_err, rot, self.cfg, limit_scale)
        else:
            pos_action, rot_action = relative_ik_action(cmd_err, rot, self.cfg, limit_scale)
        return ScriptedAction(pos_action, rot_action, wp.gripper, wp.phase)
