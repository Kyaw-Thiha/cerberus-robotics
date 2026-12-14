"""Trace writers for the Q4 runner (schema: ``Q4/TRACE_SCHEMA.md``; consumers: ``q3_arena_driver.parse_trace``,
``verdicts.py``, ``q4reads``).

Two writers, one row shape:

* ``TraceWriter.rigid_row()`` — the ``rung1_rigid`` procedure writes its own rows straight from the sim state.
* ``TraceWriter.arm_error_row()`` — per control step: the arm joint error and (pick pipeline) IK action magnitude.

Rows are appended and flushed immediately: a Kit crash must keep the evidence up to the crash.
"""

from __future__ import annotations

import json
from pathlib import Path

PROCEDURES = ("pick_pipeline", "rung1_rigid")


def _r(value, ndigits: int = 5) -> float:
    return round(float(value), ndigits)


def _flat(value, ndigits: int = 5) -> list[float]:
    return [_r(v, ndigits) for v in value]


def _xy(value, ndigits: int = 4) -> list[float]:
    return [_r(v, ndigits) for v in value[:2]]


def rigid_row(
    *,
    attempt: int,
    step: int,
    phase: str,
    finger_m,
    eef_pos,
    eef_quat,
    pick_pos,
    pick_quat=None,
    pad_w,
    pad_q,
    arm_tracking=None,
    finger_target=None,
    command_delta=None,
    target_pose=None,
    lift_target_z=None,
    phase_elapsed_s=None,
    subphase="",
    ik_error_m=None,
    offset=None,
    contact_sample=None,
    cube_net_force=None,
    success=False,
    variant="",
    hold_mode="",
) -> dict:
    """One ``rung1_rigid`` trace row: the base keys of TRACE_SCHEMA §A plus the Q4 additions of §C."""
    row = {
        "attempt": int(attempt),
        "step": int(step),
        "phase": str(phase),
        "finger_m": _flat(finger_m),
        "eef_z": _r(eef_pos[2], 4),
        "pick_z": _r(pick_pos[2], 4),
        "pick_xy": _xy(pick_pos),
        "success": bool(success),
        "pad_w": [[_r(v, 4) for v in pad] for pad in pad_w],
        "pad_q_xyzw": [[_r(v, 5) for v in quat] for quat in pad_q],
        "eef_quat_xyzw": _flat(eef_quat),
        # --- Q4 additions -----------------------------------------------------------------------------------
        "procedure": "rung1_rigid",
        "variant": str(variant),
        "hold_mode": str(hold_mode),
    }
    if pick_quat is not None:
        row["cube_quat_xyzw"] = _flat(pick_quat)
    if len(pad_w) == 2:
        row["pad_mid_w"] = [_r((pad_w[0][i] + pad_w[1][i]) / 2.0, 4) for i in range(3)]
    if arm_tracking is not None:
        row["arm_joint_tracking_err_rad"] = arm_tracking
    if finger_target is not None:
        row["finger_target_m"] = _flat(finger_target)
    if command_delta is not None:
        row["command_delta"] = _flat(command_delta)
    if target_pose is not None:
        row["target_pose"] = _flat(target_pose)
    if lift_target_z is not None:
        row["lift_target_z"] = _r(lift_target_z)
    if phase_elapsed_s is not None:
        row["phase_elapsed_s"] = _r(phase_elapsed_s, 3)
    if subphase:
        row["subphase"] = str(subphase)
    if ik_error_m is not None:
        row["ik_error_m"] = _r(ik_error_m, 6)
    if offset is not None:
        row["pad_cube_offset"] = _flat(offset)
    if contact_sample is not None:
        row["pad_cube_contacts"] = contact_sample
    if cube_net_force is not None:
        row["cube_net_force_w"] = cube_net_force
    return row


def arm_error_row(*, attempt: int, step: int, phase: str, hold_mode: str,
                  arm_joint_tracking=None, action_pos=None, action_rot=None,
                  target_pose=None, command_delta=None, variant="") -> dict:
    """One line of ``arm_error.jsonl``: per-joint arm error and the IK action magnitude this step."""
    row = {"attempt": int(attempt), "step": int(step), "phase": str(phase),
           "hold_mode": str(hold_mode), "variant": str(variant)}
    if arm_joint_tracking is not None:
        row["arm_joint_tracking_err_rad"] = arm_joint_tracking
    if action_pos is not None:
        row["arm_action_pos"] = _flat(action_pos)
        row["arm_action_norm_pos"] = _r(sum(float(v) ** 2 for v in action_pos) ** 0.5, 6)
    if action_rot is not None:
        row["arm_action_rot"] = _flat(action_rot)
        row["arm_action_norm_rot"] = _r(sum(float(v) ** 2 for v in action_rot) ** 0.5, 6)
    if target_pose is not None:
        row["target_pose"] = _flat(target_pose)
    if command_delta is not None:
        row["command_delta"] = _flat(command_delta)
    return row


class TraceWriter:
    """Append-only JSONL writer with an immediate flush after every row."""

    def __init__(self, trace_path, arm_error_path=None, contact_path=None) -> None:
        self.trace_path = Path(trace_path)
        self.arm_error_path = Path(arm_error_path) if arm_error_path else None
        self.contact_path = Path(contact_path) if contact_path else None
        for path in (self.trace_path, self.arm_error_path, self.contact_path):
            if path is not None:
                path.parent.mkdir(parents=True, exist_ok=True)
        if self.contact_path is not None:
            self.contact_path.write_text("")  # the contract requires the file even with no contact
        # trace.jsonl is created by the FIRST row, never here: an empty file written during a launch looks like a
        # fresh artefact to q3_launch's success test (review H4), which would hide a crash.
        self.rows = 0

    @staticmethod
    def _append(path: Path, row: dict) -> None:
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, allow_nan=False) + "\n")

    def write(self, row: dict) -> dict:
        self._append(self.trace_path, row)
        self.rows += 1
        return row

    def write_arm_error(self, row: dict) -> dict:
        if self.arm_error_path is not None:
            self._append(self.arm_error_path, row)
        return row

    def write_contact(self, sample: dict, attempt: int, step: int) -> None:
        if self.contact_path is None:
            return
        if not (sample.get("total") or sample.get("available")):
            return
        self._append(self.contact_path, {"attempt": attempt, "step": step, **sample})
