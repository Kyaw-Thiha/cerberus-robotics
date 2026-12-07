"""CPU model of the relative-IK hold, for the PLAN C1 tests and the laptop report (no Isaac, no torch).

The real hold law lives in ``policy/manipulation/go2_arx5_stack/waypoints.py``
(``relative_ik_action`` for ``as_run``, ``closed_loop_action`` for ``closed_loop``, a literal zero for
``zero_delta``). This module is the *plant* those laws are tested against plus the arithmetic that predicts their
steady-state error, so a reviewer can check the claim "a zero-delta hold drifts, the as-run servo keeps an offset,
the C1 servo is stiffer" without a simulator.

Plant (stated deliberately, because it is the whole basis of the test):

    desired    = current + ik_scale * action          # MEASURED: Lab's DiffIK action term, use_relative_mode=True,
                                                      # scale=0.5 (env_cfg.py:400-406, layout.py:108); the term
                                                      # re-anchors at process_actions and then solves DLS toward
                                                      # that fixed setpoint for all decimation substeps
                                                      # (isaaclab/envs/mdp/actions/task_space_actions.py:198-221)
    current'   = desired + push / K                   # a PD-driven arm at quasi-static equilibrium under a constant
                                                      # external push: the servo stiffness K opposes the force

with ``K`` the equivalent task-space stiffness (N/m) and ``push`` a constant force (N) in the world frame. This is
the simplest plant that has the two properties the plan cares about: a finite stiffness, and no integrator in the
position command. ``alpha < 1`` adds a first-order lag toward that equilibrium and changes no steady state.

Steady-state offsets (derived in `test_ctrl_hold.py` docstrings)::

    as_run      err = push / (K * ik_scale)      (the command only closes a fraction ik_scale of the gap each step)
    closed_loop err = push / K                   (the command closes the whole gap, up to the per-step limit)
    zero_delta  err grows by push / K per step   (nothing pulls back: unbounded)
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[3]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from policy.manipulation.go2_arx5_stack import waypoints as wp

DEFAULT_K_N_PER_M = 300.0  # stated modelling choice (the real arm's task-space stiffness is unknown)
DEFAULT_PUSH_N = (0.0, 0.0, 3.0)  # 3 N of vertical wedge push gives a 10 mm offset at K=300 N/m


def _add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _scale(v, k):
    return (v[0] * k, v[1] * k, v[2] * k)


def _norm(v):
    return math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])


class FakeServoArm:
    """One control step of the plant above for a 3-D position (rotation is not modelled: the tests are about z)."""

    def __init__(self, stiffness_n_per_m: float = DEFAULT_K_N_PER_M, alpha: float = 1.0) -> None:
        if stiffness_n_per_m <= 0.0:
            raise ValueError("stiffness_n_per_m must be > 0")
        if not 0.0 < alpha <= 1.0:
            raise ValueError("alpha must be in (0, 1]")
        self.K = float(stiffness_n_per_m)
        self.alpha = float(alpha)

    def equilibrium(self, desired, push) -> tuple[float, float, float]:
        return _add(desired, _scale(push, 1.0 / self.K))

    def step(self, current, action_pos, ik_scale: float, push=DEFAULT_PUSH_N):
        """Return the new TCP position after one control step."""
        desired = _add(current, _scale(action_pos, ik_scale))
        target = self.equilibrium(desired, push)
        if self.alpha >= 1.0:
            return target
        return _add(current, _scale(_sub(target, current), self.alpha))


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def run_close(
    cfg: wp.PickPlaceConfig,
    *,
    steps: int = 40,
    push=DEFAULT_PUSH_N,
    stiffness_n_per_m: float = DEFAULT_K_N_PER_M,
    alpha: float = 1.0,
    eef0=(0.25, 0.0, 0.30),
    pick=(0.25, 0.0, 0.30),
):
    """Drive the machine into CLOSE and hold it there for `steps` control steps against a constant push.

    Returns a list of rows ``{step, phase, pos, target, err, action, push}``. The machine is fed the *plant's*
    measured pose each step, exactly as the recorder does (`arena_mimic_go2_arx5.py:1240-1250`).
    """
    arm = FakeServoArm(stiffness_n_per_m, alpha)
    machine = wp.ScriptedPickPlace(cfg)
    machine.reset(pick_pos=pick, place_pos=(pick[0] + 0.10, pick[1], pick[2]))
    pos = eef0
    rows: list[dict] = []
    # advance the approach phases with an ideal plant (no push) until CLOSE starts
    for _ in range(4000):
        act = machine.step(pos, (0.0, 0.0, 0.0))
        if machine.phase is wp.Phase.CLOSE or machine.finished:
            break
        pos = arm.step(pos, act.pos, cfg.ik_scale, push=(0.0, 0.0, 0.0))
    if machine.finished:
        raise RuntimeError(f"machine finished before CLOSE: {machine.phase} {machine.failure_reason}")
    for i in range(steps):
        target = machine.command_target
        err = _sub(target, pos) if target is not None else (0.0, 0.0, 0.0)
        act = machine.step(pos, (0.0, 0.0, 0.0))
        rows.append({"step": i, "phase": machine.phase.value, "pos": pos, "target": target,
                     "err": err, "err_norm": _norm(err), "action": act.pos,
                     "action_norm": _norm(act.pos)})
        if machine.phase is not wp.Phase.CLOSE or machine.finished:
            break
        pos = arm.step(pos, act.pos, cfg.ik_scale, push)
    return rows


def predicted_steady_state_error(cfg: wp.PickPlaceConfig, push=DEFAULT_PUSH_N,
                                 stiffness_n_per_m: float = DEFAULT_K_N_PER_M) -> dict:
    """Closed-form offsets of the three modes (see the module docstring).

    With ``e`` the error, ``d = push/K`` and ``limit`` the per-step command limit, one control step is
    ``e' = e - min(g*e, limit) + d`` for command gain ``g`` (``ik_scale`` for as_run, 1 for closed_loop, 0 for
    zero_delta). The fixed point is ``e* = d/g`` while ``d < limit``; at ``d >= limit`` the command can never
    overcome the deflection and the error grows by ``d - limit`` every step (zero_delta always grows, by ``d``).
    """
    d = _norm(push) / stiffness_n_per_m
    limit = cfg.max_command_step_m
    out = {"push_n": _norm(push), "stiffness_n_per_m": stiffness_n_per_m,
           "deflection_m": d, "per_step_limit_m": limit, "saturated": d >= limit}
    for name, gain in (("as_run", cfg.ik_scale), ("closed_loop", 1.0)):
        if gain <= 0.0:
            out[f"{name}_m"] = None
            continue
        if d >= limit:
            out[f"{name}_m"] = None
            out[f"{name}_drift_per_step_m"] = d - limit
        else:
            out[f"{name}_m"] = d / gain
    out["zero_delta_drift_per_step_m"] = d
    return out


def summarize(rows: list[dict], tail: int = 5) -> dict:
    """Tail statistics of a `run_close` trace: final error, mean action norm, whether any zero command was sent."""
    if not rows:
        return {"rows": 0}
    last = rows[-tail:]
    return {
        "rows": len(rows),
        "final_err_norm_m": rows[-1]["err_norm"],
        "tail_mean_err_norm_m": sum(r["err_norm"] for r in last) / len(last),
        "min_action_norm": min(r["action_norm"] for r in rows),
        "zero_commands_with_error": sum(
            1 for r in rows if r["action_norm"] == 0.0 and r["err_norm"] > 1e-9
        ),
    }
