"""Rung-1 rigid-arm procedure (PLAN C2): no IK action term, no planner, absolute joint targets (CONTRACT 3.1).

Why this exists: rung 1 asks whether the *gripper physics alone* can hold the cube. The procedure therefore writes
the arm's six joint position targets directly and never goes through the env's action manager, so no differential-IK
term, no `DifferentialIKController`, no waypoint state machine and no relative re-anchoring is in the loop. The arm is
stiffened by ``rigid_gain_scale`` x, applied at cfg stage by the runner as ``arm_drive_scale`` and verified by
q4phys' read-back — this module only passes the key on.

Sequence per attempt (brief item 4), everything in the Go2 ``base`` frame of `q4_kin`:

``settle``  teleport the arm joint state to the DLS-solved grasp configuration (zero velocity), hold absolute
            targets, wait ``rigid_settle_steps`` control steps, then prove FK against the live TCP (2 mm).
``close``   ramp or step the joint7/joint8 targets from open (0.044) to closed (0.0) over ``close_ramp_s``; the phase
            lasts ``max(close_pause_steps, ramp steps)`` control steps (the pick script's close is 40).
``hold``    ``settle_delay_s`` at the closed target, arm targets fixed.
``lift``    replay the joint trajectory solved ONCE by `q4_kin.lift_trajectory` (vertical ``lift_height_m``) over
            ``lift_height_m / (0.10 m/s * lift_speed_scale)`` seconds.
``top``     1 s at the final configuration, written as phase ``lift`` + ``subphase="top"`` (TRACE_SCHEMA §D).

The cube is *not* teleported: the arm is placed so the pad faces sit on the cube's resting centre with the closing
axis perpendicular to the cube faces (``cube_start="pad_midpoint"``). A cube teleported to a floating pad midpoint
would fall before the pads arrive; DECISIONS.md records the choice. The pad↔cube offset is logged at close start.

Every sim attribute is touched through a thin helper so a fake env can drive the whole sequence on the laptop
(`Q4/tests/test_ctrl_rigid.py`); the attribute chains are listed in ``status/ctrl.md`` for the preflight.
"""

from __future__ import annotations

import math
import time
import traceback
from pathlib import Path

from common.cerberus_description.go2_arx5_spec import (
    ARX5_ARM_JOINTS,
    GRIPPER_CLOSED_M,
    GRIPPER_JOINT_NAMES,
    GRIPPER_OPEN_M,
)
from policy.manipulation.go2_arx5_stack import layout

try:  # imported as a top-level module with the Q4 directory on sys.path (the box runner's case)
    import q4_kin as kin
    import q4_trace as trace
except ImportError:  # imported by file path (tests): load the siblings from this directory
    import importlib.util as _ilu

    def _sibling(name: str):
        _spec = _ilu.spec_from_file_location(name, Path(__file__).resolve().parent / f"{name}.py")
        _mod = _ilu.module_from_spec(_spec)
        _spec.loader.exec_module(_mod)
        return _mod

    kin = _sibling("q4_kin")
    trace = _sibling("q4_trace")

ROBOT_SCENE_KEY = "robot"  # common/cerberus_worlds/arena_assets/go2_embodiment.py:87
PAD_BODY_NAMES = ("link7", "link8")
CUBE_SCENE_KEYS = ("dex_cube", "pick_box")  # the two Arena pick kinds (q3_arena_run.py:88)
PAD_FACE_OFFSET_M = 0.0636  # TCP/eef primitive sits this far beyond the pad body origins (q3_arena_driver.py:44)
DEFAULT_SETTLE_STEPS = 20  # 1 s at the 0.05 s control step: a teleported arm stops ringing well inside this
PRE_SETTLE_STEPS = 10  # the recorder's --pre_settle_steps: zero-target steps so the cube stops falling first
OFFSET_TOL_M = 0.008  # PLAN rung 1: the cube centre within 8 mm of the pad midpoint, both axes
TOP_HOLD_S = 1.0  # PLAN HELD: "stays within 1 cm ... for 1 s"
LIFT_SOLVE_STEPS = 20  # DLS increments used to solve the vertical lift once


def to_list(value):
    """torch / warp / numpy / list -> python list, without importing torch."""
    if value is None:
        return None
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "tolist"):
        return value.tolist()
    return list(value)


def _extract(value):
    """The first env's row of a batched tensor/array as a flat python list."""
    data = to_list(value)
    if data and isinstance(data[0], (list, tuple)):
        data = data[0]
    return data


def _import_torch():
    try:
        import torch

        return torch
    except Exception:  # noqa: BLE001 - the laptop has no torch; the box always does
        return None


def make_write_batch(values, device="cpu", torch_module=None):
    """The batched tensor every Lab joint write expects: shape (1, len(values)), float32, on ``device``.

    Review C1: `set_joint_position_target_index` / `write_joint_*_to_sim_index` are declared
    ``torch.Tensor | wp.array`` (`base_articulation.py:997,1051,1641`) and their shape/dtype guard
    (`asset_base.py:263-286`) only checks those two types — a Python list falls through silently, so passing lists
    would only fail (or silently mis-coerce) on the box. ``torch_module`` is injectable so the CPU test can assert the
    dtype/device/shape without torch; with no torch at all (laptop) it returns the nested list, which only the fake
    env sees.
    """
    values = [float(v) for v in values]
    torch_module = torch_module if torch_module is not None else _import_torch()
    if torch_module is None:
        return [values]
    return torch_module.tensor([values], dtype=torch_module.float32, device=device)


def pick_key(env, spec: dict) -> str:
    explicit = (spec or {}).get("pick_entity")
    if explicit:
        return str(explicit)
    try:
        keys = list(env.scene.keys())
    except Exception:  # noqa: BLE001 - a fake scene may not support keys()
        keys = []
    for name in CUBE_SCENE_KEYS:
        if name in keys:
            return name
    return CUBE_SCENE_KEYS[0]


# ---------------------------------------------------------------------------------------------------------
# pure planning (unit-tested without a sim)
# ---------------------------------------------------------------------------------------------------------
def aligned_yaw(cube_quat, snap_quarter_turn: bool = True) -> float:
    """World yaw of the cube; snapped to the nearest 90 degrees so the closing axis hits two faces, not corners."""
    yaw = kin.yaw_from_quat(cube_quat)
    if not snap_quarter_turn:
        return yaw
    quarter = math.pi / 2.0
    return round(yaw / quarter) * quarter


def grasp_orientation(eef_quat, grasp_yaw_rad: float,
                      pitch_rad: float = layout.GRASP_PITCH_RAD):
    """The recorder's grasp convention: yaw about world z, after pitch about world y, before the current eef frame.

    ``scripts/arena_mimic_go2_arx5.py:438-444`` (``_compose_grasp_orientation``).
    """
    q_yaw = kin.quat_from_angle_axis(grasp_yaw_rad, (0.0, 0.0, 1.0))
    q_pitch = kin.quat_from_angle_axis(pitch_rad, (0.0, 1.0, 0.0))
    return kin.quat_mul(kin.quat_mul(q_yaw, q_pitch), tuple(float(v) for v in eef_quat))


def plan_grasp(
    chain,
    cube_pos,
    cube_quat,
    eef_quat,
    *,
    grasp_yaw_deg: float = 90.0,
    pitch_rad: float = layout.GRASP_PITCH_RAD,
    pick_center_dz: float = 0.0,
    snap_quarter_turn: bool = True,
    q0=None,
    lam: float = kin.DEFAULT_LAMBDA,
) -> dict:
    """Solve the grasp joint configuration for the cube's current pose (base frame)."""
    yaw = aligned_yaw(cube_quat, snap_quarter_turn)
    pos_des = (float(cube_pos[0]), float(cube_pos[1]), float(cube_pos[2]) + float(pick_center_dz))

    def solve(yaw_rad: float):
        quat = grasp_orientation(eef_quat, yaw_rad, pitch_rad)
        q, info = kin.solve_ik(chain, pos_des, quat, q0=q0, lam=lam)
        return quat, q, info

    quat_des, q, info = solve(yaw + math.radians(grasp_yaw_deg))
    mirrored = False
    # L1: the +90 grasp pins joint6 at its limit for cubes with y < 0 (review, measured with q4_kin); the -90 mirror
    # is the same pair of faces and converges. Retry only on non-convergence, so nothing changes otherwise.
    if not info["converged"] and abs(grasp_yaw_deg) > 1e-9:
        quat_alt, q_alt, info_alt = solve(yaw - math.radians(grasp_yaw_deg))
        if info_alt["converged"] or info_alt["pos_err_m"] < info["pos_err_m"]:
            quat_des, q, info, mirrored = quat_alt, q_alt, info_alt, True
    return {
        "q": list(q),
        "pos_des": list(pos_des),
        "quat_des": list(quat_des),
        "cube_yaw_rad": yaw,
        "grasp_yaw_rad": (yaw - math.radians(grasp_yaw_deg)) if mirrored else (yaw + math.radians(grasp_yaw_deg)),
        "snapped_quarter_turn": bool(snap_quarter_turn),
        "mirrored": bool(mirrored),
        "ik": info,
    }


def close_target(step_index: int, ramp_steps: int, open_m: float = GRIPPER_OPEN_M,
                 close_m: float = GRIPPER_CLOSED_M) -> float:
    """Finger target for close step ``step_index`` (0-based): linear ramp over ``ramp_steps``, then closed."""
    if ramp_steps <= 1:
        return float(close_m)
    frac = min(1.0, (step_index + 1) / float(ramp_steps))
    return float(open_m + (close_m - open_m) * frac)


def close_phase_steps(spec: dict, control_dt: float) -> tuple[int, int]:
    """``(total steps, ramp steps)`` for the close phase.

    ``close_pause_steps`` is the pick script's close length (40, ``waypoints.py:96``). A ramp longer than that extends
    the phase so it is not truncated; a ramp shorter than the phase is followed by a hold at the closed target.
    """
    pause = int(spec.get("close_pause_steps") or 40)
    ramp_s = spec.get("close_ramp_s")
    if ramp_s is None:
        return pause, 1
    ramp_steps = max(1, math.ceil(float(ramp_s) / control_dt))
    return max(pause, ramp_steps), ramp_steps


def lift_schedule(chain, q_grasp, height_m: float, speed_scale: float, control_dt: float,
                  solve_steps: int = LIFT_SOLVE_STEPS) -> dict:
    """Solve the lift once, then expand it to one joint target per control step (linear in joint space)."""
    traj = kin.lift_trajectory(chain, q_grasp, height_m, steps=solve_steps)
    duration_s = float(height_m) / (0.10 * float(speed_scale))
    steps = max(1, round(duration_s / control_dt))
    targets = []
    for k in range(1, steps + 1):
        pos = (k / steps) * (len(traj) - 1)
        i = min(int(pos), len(traj) - 2)
        w = pos - i
        targets.append([traj[i][j] * (1.0 - w) + traj[i + 1][j] * w for j in range(chain.n)])
    zs = [float(chain.fk(q)[0][2]) for q in targets]
    return {"targets": targets, "steps": steps, "duration_s": duration_s,
            "z_start": float(chain.fk(q_grasp)[0][2]), "z_end": zs[-1] if zs else None,
            "monotone_z": all(zs[i + 1] >= zs[i] - 1e-9 for i in range(len(zs) - 1))}


# ---------------------------------------------------------------------------------------------------------
# the runner
# ---------------------------------------------------------------------------------------------------------
class RigidAbort(RuntimeError):
    """A documented refusal (FK disagrees with the sim, IK did not converge): NOT RUN, never a silent trial."""


class _NullStills:
    def capture(self, label):
        return {"ok": False, "skipped": True, "reason": "no recorder", "label": label}

    def summary(self):
        return {"enabled": False, "captured": [], "errors": []}


class RigidRunner:
    """Run ``attempts`` rung-1 attempts in one process against a built Arena env."""

    def __init__(self, env, spec: dict, writer=None, *, out_dir=None, attempts: int = 1,
                 variant: str = "", stills_factory=None, contact_probe=None,
                 cube_net_force_fn=None, reset_fn=None, chain=None, clock=time.time,
                 torch_module=None, video_factory=None, capture_every: int = 3):
        self.env = env
        self.spec = dict(spec or {})
        self.writer = writer
        self.out_dir = out_dir
        self.attempts = max(1, int(attempts))
        self.variant = variant or str(self.spec.get("variant", ""))
        self.stills_factory = stills_factory
        self.contact_probe = contact_probe
        self.cube_net_force_fn = cube_net_force_fn
        self.reset_fn = reset_fn
        self.clock = clock
        self.chain = chain or kin.load_chain()
        # N10: the 8 mm offset tolerance is a spec key so a surprising first-box number can be re-run unedited
        self.offset_tol_mm = float(self.spec.get("offset_tol_mm", OFFSET_TOL_M * 1000.0))
        self.offset_tol_m = self.offset_tol_mm / 1000.0
        self._torch = torch_module if torch_module is not None else _import_torch()
        self.write_kind = "torch.Tensor" if self._torch is not None else "list"
        # video_factory(index) -> (writer, capture_frame): writer.add(frame) / writer.close(), capture_frame() -> frame
        self.video_factory = video_factory
        self.capture_every = max(1, int(capture_every))
        self._video = None
        self._capture_frame = None
        self.video_errors: list[str] = []

        self.robot = env.scene[ROBOT_SCENE_KEY]
        self.cube_key = pick_key(env, self.spec)
        self.cube = env.scene[self.cube_key]
        self.arm_ids, _ = self._find(ARX5_ARM_JOINTS)
        self.grip_ids, _ = self._find(GRIPPER_JOINT_NAMES)
        body_names = [str(n) for n in to_list(self.robot.data.body_names)]
        self.pad_ids = [body_names.index(n) for n in PAD_BODY_NAMES if n in body_names]
        self.tcp_id = body_names.index(kin.TCP_LINK) if kin.TCP_LINK in body_names else len(body_names) - 1
        self.control_dt = float(getattr(env, "step_dt", 0.05) or 0.05)
        self.physics_dt = float(getattr(env, "physics_dt", 0.01) or 0.01)
        self.decimation = int(env.cfg.decimation)
        self.settle_steps = int(self.spec.get("rigid_settle_steps", DEFAULT_SETTLE_STEPS))
        self.top_steps = max(1, round(TOP_HOLD_S / self.control_dt))
        hold_s = float(self.spec.get("settle_delay_s", 0.0) or 0.0)
        self.hold_steps = max(0, round(hold_s / self.control_dt))
        self._prev_target_pose = None

    # -- sim IO (thin; every chain is listed in status/ctrl.md) ------------------------------------------------
    def _find(self, names):
        ids, resolved = self.robot.find_joints(list(names), preserve_order=True)
        return [int(i) for i in to_list(ids)], list(to_list(resolved))

    def _origin(self):
        origins = to_list(getattr(self.env.scene, "env_origins", None))
        if not origins:
            return (0.0, 0.0, 0.0)
        row = origins[0] if isinstance(origins[0], (list, tuple)) else origins
        return (float(row[0]), float(row[1]), float(row[2]))

    def _entity_pose(self, entity):
        origin = self._origin()
        pos = _extract(entity.data.root_pos_w)
        quat = _extract(entity.data.root_quat_w)
        return ([float(pos[i]) - origin[i] for i in range(3)], [float(v) for v in quat])

    def _base_pos(self):
        """The robot root (`base`) in env-local coordinates. The FK chain is base-relative; the sim poses are not."""
        try:
            p = to_list(self.robot.data.root_pos_w)[0]
        except Exception:  # noqa: BLE001 - a fake or an odd backend: fall back to the placement constant
            return list(layout.ROBOT_BASE_POS)
        origin = self._origin()
        return [float(p[i]) - origin[i] for i in range(3)]

    def _to_base(self, pos):
        base = self._base_pos()
        return [float(pos[i]) - base[i] for i in range(3)]

    def _tcp(self):
        origin = self._origin()
        pos = to_list(self.robot.data.body_pos_w)[0]
        quat = to_list(self.robot.data.body_quat_w)[0]
        p, q = pos[self.tcp_id], quat[self.tcp_id]
        return ([float(p[i]) - origin[i] for i in range(3)], [float(v) for v in q])

    def _pads(self):
        origin = self._origin()
        pos = to_list(self.robot.data.body_pos_w)[0]
        quat = to_list(self.robot.data.body_quat_w)[0]
        p = [[float(pos[i][j]) - origin[j] for j in range(3)] for i in self.pad_ids]
        q = [[float(v) for v in quat[i]] for i in self.pad_ids]
        return p, q

    def _joint_state(self):
        return ([float(v) for v in _extract(self.robot.data.joint_pos)],
                [float(v) for v in _extract(self.robot.data.joint_vel)])

    def _arm_q(self):
        pos, _ = self._joint_state()
        return [pos[i] for i in self.arm_ids]

    def _finger_q(self):
        pos, _ = self._joint_state()
        return [pos[i] for i in self.grip_ids]

    def _finger_target(self):
        target = _extract(self.robot.data.joint_pos_target)
        return [float(target[i]) for i in self.grip_ids]

    def _arm_target(self):
        target = _extract(self.robot.data.joint_pos_target)
        return [float(target[i]) for i in self.arm_ids]

    def _batch(self, values):
        return make_write_batch(values, getattr(self.env, "device", "cpu"), self._torch)

    def _set_targets(self, arm_q, finger_q):
        ids = list(self.arm_ids) + list(self.grip_ids)
        values = [float(v) for v in arm_q] + [float(v) for v in finger_q]
        self.robot.set_joint_position_target_index(target=self._batch(values), joint_ids=ids)

    def _teleport_arm(self, arm_q):
        pos, _ = self._joint_state()
        for j, joint_id in enumerate(self.arm_ids):
            pos[joint_id] = float(arm_q[j])
        n = len(pos)
        self.robot.write_joint_position_to_sim_index(position=self._batch(pos), joint_ids=list(range(n)))
        self.robot.write_joint_velocity_to_sim_index(velocity=self._batch([0.0] * n), joint_ids=list(range(n)))

    def _record_frame(self, step: int) -> None:
        """One video frame every `capture_every` control steps. A render failure never costs a trial."""
        if self._video is None or self._capture_frame is None:
            return
        if (int(step) - 1) % self.capture_every != 0:
            return
        try:
            # N1: every proven capture site renders first (arena_mimic:1284, q4_stills:139); CameraRig.capture's own
            # docstring (camera_rig.py:1153-1170) warns that without sim.render() the frame can repeat.
            self.env.sim.render()
            frame = self._capture_frame()
            if frame is not None:
                self._video.add(frame)
        except BaseException as exc:  # noqa: BLE001
            message = f"frame {step}: {type(exc).__name__}: {exc}"
            if message not in self.video_errors:
                self.video_errors.append(message)

    def _physics_steps(self):
        """The substep loop `env.step` runs, without the action manager, terminations or resets.

        Lab 3.0 ``isaaclab/envs/manager_based_rl_env.py:205-229``: ``action_manager.apply_action()`` is the only part
        replaced — the targets are already in the actuator buffers.
        """
        steps_per_call = self.decimation if getattr(self.env, "_physics_handles_decimation", False) else 1
        for _ in range(self.decimation // steps_per_call):
            self.env._sim_step_counter += steps_per_call
            self.env.scene.write_data_to_sim()
            self.env.sim.step(render=False)
            self.env.scene.update(dt=self.physics_dt * steps_per_call)
        self.env.episode_length_buf += 1
        self.env.common_step_counter += 1

    def _reset(self):
        if self.reset_fn is not None:
            self.reset_fn(self.env)
            return
        hook = getattr(self.env, "reset_fn", None)  # a fake env may carry its own reset
        if callable(hook):
            hook(self.env)
            return
        from common.cerberus_compat.reset import reset_all

        self.env.sim.reset()
        reset_all(self.env)

    def _tracking(self) -> dict:
        pos, _ = self._joint_state()
        target = _extract(self.robot.data.joint_pos_target)
        err = [float(pos[i]) - float(target[i]) for i in self.arm_ids]
        return {"per_joint_rad": [round(e, 5) for e in err],
                "max_abs_rad": round(max(abs(e) for e in err), 5) if err else None}

    def _hold_mode(self) -> str:
        """The spec uses `hold` (CONTRACT 3.1); `hold_mode` is the older spelling. Rung 1 ignores the servo anyway."""
        return str(self.spec.get("hold_mode") or self.spec.get("hold") or "as_run")

    def _contact(self):
        if self.contact_probe is None:
            return None
        return self.contact_probe.sample()

    def _net_force(self):
        if self.cube_net_force_fn is None:
            return None
        return self.cube_net_force_fn(self.env, self.cube_key)

    # -- one control step -------------------------------------------------------------------------------------
    def _step(self, attempt: int, step: int, phase: str, subphase: str, elapsed_s: float,
              arm_target, finger_target, ik_error_m=None, offset=None) -> dict:
        self._physics_steps()
        self._record_frame(step)
        tcp_pos, tcp_quat = self._tcp()
        pads_w, pads_q = self._pads()
        cube_pos, cube_quat = self._entity_pose(self.cube)
        finger = self._finger_q()
        target_pose = list(self.chain.fk(arm_target)[0])
        delta = (None if self._prev_target_pose is None
                 else [target_pose[i] - self._prev_target_pose[i] for i in range(3)])
        self._prev_target_pose = target_pose
        contact = self._contact()
        net = self._net_force()
        row = trace.rigid_row(
            attempt=attempt, step=step, phase=phase, subphase=subphase,
            finger_m=finger, eef_pos=tcp_pos, eef_quat=tcp_quat,
            pick_pos=cube_pos, pick_quat=cube_quat, pad_w=pads_w, pad_q=pads_q,
            arm_tracking=self._tracking(), finger_target=finger_target,
            command_delta=delta, target_pose=target_pose, lift_target_z=target_pose[2],
            phase_elapsed_s=elapsed_s, ik_error_m=ik_error_m, offset=offset,
            contact_sample=contact, cube_net_force=net,
            variant=self.variant, hold_mode=str(self._hold_mode()),
        )
        if self.writer is not None:
            self.writer.write(row)
            if contact is not None:
                self.writer.write_contact(contact, attempt, step)
            self.writer.write_arm_error(trace.arm_error_row(
                attempt=attempt, step=step, phase=phase,
                hold_mode=str(self._hold_mode()),
                arm_joint_tracking=row.get("arm_joint_tracking_err_rad"),
                target_pose=target_pose, command_delta=delta, variant=self.variant))
        return row

    # -- stills -----------------------------------------------------------------------------------------------
    def _stills(self, index: int):
        if self.stills_factory is None or self.spec.get("stills") is False:
            return _NullStills()
        try:
            return self.stills_factory(self.env, self.out_dir, index)
        except BaseException as exc:  # noqa: BLE001 - stills must never cost a trial
            return _FallbackStills(f"{type(exc).__name__}: {exc}")

    # -- one attempt ------------------------------------------------------------------------------------------
    def run_attempt(self, index: int) -> dict:
        """One attempt, with the video writer closed in a `finally` (review N2: a crash keeps the MP4)."""
        try:
            return self._run_attempt_body(index)
        finally:
            self._finish_video(None)

    def _run_attempt_body(self, index: int) -> dict:
        started = self.clock()
        stills = self._stills(index)
        attempt = {"index": index, "status": "running", "phases": [], "errors": [],
                   "stills": None, "cube_key": self.cube_key}
        self._video = None
        self._capture_frame = None
        attempt["video"] = {"requested": self.video_factory is not None}
        if self.video_factory is not None:
            try:
                self._video, self._capture_frame = self.video_factory(index)
            except BaseException as exc:  # noqa: BLE001 - video is evidence, never a gate
                attempt["errors"].append(f"video: {type(exc).__name__}: {exc}")
                self._video = None
                self._capture_frame = None
        self._video_start_errors = len(self.video_errors)
        step = 0

        def run_phase(name, n, arm_q, finger_q, *, subphase="", ik_error_m=None, offset=None):
            nonlocal step
            rows = []
            for k in range(int(n)):
                step += 1
                rows.append(self._step(index, step, name, subphase, k * self.control_dt,
                                       arm_q, finger_q, ik_error_m=ik_error_m, offset=offset))
            attempt["phases"].append({"phase": name, "subphase": subphase, "steps": int(n),
                                      "start_step": step - int(n) + 1 if n else step})
            return rows

        self._reset()
        # H2: let the object settle BEFORE reading its pose and planning. The pick recorder does the same
        # (`--pre_settle_steps`, default 10 zero-action steps, scripts/arena_mimic_go2_arx5.py:145,1215-1216); the cube
        # spawns ~6 mm above its resting height, so planning from the spawn pose put the pads 6 mm high.
        pre_settle = max(0, int(self.spec.get("pre_settle_steps", PRE_SETTLE_STEPS)))
        if pre_settle:
            # N7: a known-open value, not the read-back command buffer (a stale closed command must not survive a reset)
            self._set_targets(self._arm_q(), [GRIPPER_OPEN_M] * 2)
            for _ in range(pre_settle):
                self._physics_steps()
        attempt["pre_settle"] = {"steps": pre_settle}
        q_live = self._arm_q()
        tcp0, quat0 = self._tcp()
        fk0 = kin.check_against_live(self.chain, q_live, self._to_base(tcp0), quat0)
        attempt["fk_check_reset"] = fk0
        if not fk0["ok"]:
            raise RigidAbort(
                f"FK disagrees with the live TCP at reset: {fk0['delta_norm_m'] * 1000:.2f} mm "
                f"> {fk0['tol_m'] * 1000:.2f} mm (q={[round(v, 4) for v in q_live]})")

        cube_pos, cube_quat = self._entity_pose(self.cube)
        snap = self.spec.get("cube_start", "pad_midpoint") != "spawn"
        plan = plan_grasp(
            self.chain, self._to_base(cube_pos), cube_quat, quat0,
            grasp_yaw_deg=float(self.spec.get("grasp_yaw_deg", 90.0)),
            pick_center_dz=float(self.spec.get("pick_center_dz", 0.0) or 0.0),
            snap_quarter_turn=snap,
        )
        attempt["grasp"] = plan
        attempt["pick_center_dz"] = float(self.spec.get("pick_center_dz", 0.0) or 0.0)
        if not plan["ik"]["converged"]:
            attempt["status"] = "ik_failed"
            attempt["errors"].append(f"IK did not converge: {plan['ik']}")
            attempt["seconds"] = round(self.clock() - started, 3)
            attempt["stills"] = stills.summary() if hasattr(stills, "summary") else None
            self._finish_video(attempt)
            return attempt

        # 1. settle at the grasp configuration
        self._teleport_arm(plan["q"])
        self._set_targets(plan["q"], [GRIPPER_OPEN_M] * 2)
        self._prev_target_pose = None
        run_phase("settle", self.settle_steps, plan["q"], [GRIPPER_OPEN_M] * 2)

        # 2. the FK gate that matters: the arm is where the IK said, and this model says where the TCP is
        q_live = self._arm_q()
        tcp, tcp_quat = self._tcp()
        tcp_base = self._to_base(tcp)
        fk = kin.check_against_live(self.chain, q_live, tcp_base, tcp_quat)
        attempt["fk_check_grasp"] = fk
        target_tcp = self.chain.fk(plan["q"])[0]
        placement = [float(tcp_base[i]) - float(target_tcp[i]) for i in range(3)]
        attempt["placement_error_m"] = round(math.sqrt(sum(v * v for v in placement)), 5)
        attempt["placement_error_vec_m"] = [round(v, 5) for v in placement]
        if not fk["ok"]:
            raise RigidAbort(
                f"FK disagrees with the live TCP at the grasp pose: {fk['delta_norm_m'] * 1000:.2f} mm "
                f"> {fk['tol_m'] * 1000:.2f} mm")

        # 3. the offset vector the plan wants within 8 mm, on BOTH axes (H2: the approach axis was never gated)
        offset_doc = self._offset_doc(tcp, tcp_quat, cube_pos)
        attempt["offset"] = offset_doc
        if "close_axis_mm" in offset_doc:
            gates = {
                "close_axis_ok": bool(abs(offset_doc["close_axis_mm"]) <= self.offset_tol_mm),
                "approach_axis_ok": bool(abs(offset_doc["approach_axis_mm"]) <= self.offset_tol_mm),
                "tol_mm": self.offset_tol_mm,
            }
            gates["ok"] = bool(gates["close_axis_ok"] and gates["approach_axis_ok"])
            offset_doc["gates"] = gates
            if not gates["ok"]:
                attempt["status"] = "offset_out_of_tolerance"
                attempt["errors"].append(f"pad/cube offset out of tolerance: {offset_doc}")
                attempt["seconds"] = round(self.clock() - started, 3)
                attempt["stills"] = stills.summary() if hasattr(stills, "summary") else None
                self._finish_video(attempt)
                return attempt
        else:
            offset_doc["gates"] = {"ok": False, "skipped": "pad bodies not measurable"}

        stills.capture("pregrasp")

        # 4. close
        total, ramp = close_phase_steps(self.spec, self.control_dt)
        close_start_tcp, _ = self._tcp()
        close_start_cube, _ = self._entity_pose(self.cube)
        for k in range(total):
            target = close_target(k, ramp)
            self._set_targets(plan["q"], [target, target])
            step += 1
            self._step(index, step, "close", "", k * self.control_dt, plan["q"], [target, target],
                       ik_error_m=plan["ik"]["pos_err_m"], offset=(offset_doc.get("cube_minus_face_mid_m") if k == 0 else None))
        attempt["phases"].append({"phase": "close", "subphase": "", "steps": total,
                                  "start_step": step - total + 1})
        close_end_tcp, _ = self._tcp()
        close_end_cube, _ = self._entity_pose(self.cube)
        attempt["close"] = {
            "rise_mm": round((close_end_tcp[2] - close_start_tcp[2]) * 1000.0, 3),
            "cube_disp_m": round(math.dist(close_start_cube, close_end_cube), 5),
            "finger_m": [round(v, 5) for v in self._finger_q()],
            "finger_target_m": [round(v, 5) for v in self._finger_target()],
        }
        stills.capture("close_end")

        # 5. hold at the closed target
        if self.hold_steps:
            run_phase("hold", self.hold_steps, plan["q"], [GRIPPER_CLOSED_M] * 2)

        # 6. lift + top
        sched = lift_schedule(self.chain, plan["q"], float(self.spec.get("lift_height_m", 0.10)),
                              float(self.spec.get("lift_speed_scale", 1.0)), self.control_dt)
        attempt["lift"] = {"steps": sched["steps"], "duration_s": round(sched["duration_s"], 3),
                           "monotone_z": sched["monotone_z"], "z_end_base_m": sched["z_end"],
                           "negative": any(v < 0.0 for row in sched["targets"] for v in row)}
        for k, q in enumerate(sched["targets"]):
            self._set_targets(q, [GRIPPER_CLOSED_M] * 2)
            step += 1
            self._step(index, step, "lift", "ramp", k * self.control_dt, q,
                       [GRIPPER_CLOSED_M] * 2, ik_error_m=None)
        attempt["phases"].append({"phase": "lift", "subphase": "ramp", "steps": sched["steps"],
                                  "start_step": step - sched["steps"] + 1})
        top_start_cube, _ = self._entity_pose(self.cube)
        stills.capture("lift_top")
        for k in range(self.top_steps):
            step += 1
            self._step(index, step, "lift", "top", k * self.control_dt, sched["targets"][-1],
                       [GRIPPER_CLOSED_M] * 2)
        attempt["phases"].append({"phase": "lift", "subphase": "top", "steps": self.top_steps,
                                  "start_step": step - self.top_steps + 1})
        top_end_cube, _ = self._entity_pose(self.cube)
        pads_top, pads_top_q = self._pads()
        approach = kin.matrix_from_quat(self._tcp()[1])[:, 0]
        if pads_top:
            face_mid = [sum(p[j] for p in pads_top) / len(pads_top) + PAD_FACE_OFFSET_M * approach[j]
                        for j in range(3)]
        else:
            face_mid = list(self._tcp()[0])
        attempt["top"] = {
            "cube_z_rise_m": round(top_end_cube[2] - close_end_cube[2], 5),
            "pad_mid_dist_top_m": round(math.dist(top_end_cube, face_mid), 5),
            "cube_z_stable_m": round(abs(top_end_cube[2] - top_start_cube[2]), 5),
            "stable_s": round(self.top_steps * self.control_dt, 3),
            "pad_q_xyzw": [[round(v, 5) for v in q] for q in pads_top_q],
        }
        attempt["status"] = "done"
        attempt["seconds"] = round(self.clock() - started, 3)
        attempt["stills"] = stills.summary() if hasattr(stills, "summary") else None
        self._finish_video(attempt)
        return attempt

    def _finish_video(self, attempt: dict | None = None) -> None:
        """Close the per-attempt writer. `attempt=None` is the crash path: close only, keep no record (N2)."""
        if self._video is None:
            return
        video = self._video
        self._video = None
        self._capture_frame = None
        error = None
        try:
            video.close()
        except BaseException as exc:  # noqa: BLE001
            error = f"video close: {type(exc).__name__}: {exc}"
        if attempt is None:
            if error:
                self.video_errors.append(error)
            return
        if error:
            attempt.setdefault("errors", []).append(error)
        frames = int(getattr(video, "frames", 0) or 0)
        attempt["video"] = {"requested": True, "frames": frames,
                            "path": str(getattr(video, "path", "")),
                            "stills": list(getattr(video, "stills", []) or []),
                            "errors": self.video_errors[self._video_start_errors:]}

    def _offset_doc(self, tcp, tcp_quat, cube_pos) -> dict:
        """Cube centre minus the pad-face midpoint, and its projection on the closing / approach axes."""
        pads_w, _ = self._pads()
        if len(pads_w) != 2:
            return {"error": f"pad bodies {PAD_BODY_NAMES} not found in body_names"}
        rot = kin.matrix_from_quat(tcp_quat)
        approach = rot[:, 0]
        close_axis = rot[:, 1]
        mid = [float(sum(p[j] for p in pads_w) / len(pads_w)) for j in range(3)]
        face_mid = [mid[j] + PAD_FACE_OFFSET_M * float(approach[j]) for j in range(3)]
        delta = [float(cube_pos[i]) - face_mid[i] for i in range(3)]
        close_m = float(sum(delta[i] * float(close_axis[i]) for i in range(3)))
        approach_m = float(sum(delta[i] * float(approach[i]) for i in range(3)))
        return {
            # plain python floats/bools: report.json and the trace are JSON, numpy scalars would be stringified
            "cube_minus_face_mid_m": [round(v, 5) for v in delta],
            "norm_mm": round(float(math.sqrt(sum(v * v for v in delta))) * 1000.0, 2),
            "close_axis_mm": round(close_m * 1000.0, 2),
            "approach_axis_mm": round(approach_m * 1000.0, 2),
            "within_8mm_close_axis": bool(abs(close_m) <= self.offset_tol_m),
        }

    # -- attempts ---------------------------------------------------------------------------------------------
    def run(self) -> dict:
        report = {
            "variant": self.variant, "procedure": "rung1_rigid", "spec": self.spec,
            "cube_key": self.cube_key, "control_dt": self.control_dt,
            "physics_dt": self.physics_dt, "decimation": self.decimation,
            "chain": {"dof": list(self.chain.dof_names), "urdf": str(kin.DEFAULT_URDF)},
            "attempts_requested": self.attempts,
            "write_kind": self.write_kind,
            "offset_tol_mm": self.offset_tol_mm,
            "attempts": [], "errors": [], "status": "running",
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        try:
            for index in range(self.attempts):
                attempt = self.run_attempt(index)
                report["attempts"].append(attempt)
                if attempt["status"] != "done":
                    report["errors"].append({index: attempt.get("errors")})
            report["status"] = "done"
            refused = [a for a in report["attempts"] if a.get("status") != "done"]
            if report["attempts"] and len(refused) == len(report["attempts"]):
                # every attempt was refused by a gate (IK / FK / offset): this is a NOT RUN, not a bad run
                report["status"] = "not_run"
                report["reason"] = "; ".join(
                    sorted({str(a.get("status")) for a in refused})) + f" on all {len(refused)} attempts"
                report["not_run"] = report["reason"]
        except RigidAbort as exc:
            report["status"] = "not_run"
            report["reason"] = str(exc)
            report["not_run"] = report["reason"]
            report["errors"].append(str(exc))
        except BaseException as exc:  # noqa: BLE001 - the report is evidence; never let it vanish
            # M2: keep and RETURN the report (never re-raise): the caller writes report.json, and attempts_requested
            # vs attempts_done tells the driver that the trace is partial.
            report["status"] = "error"
            report["error"] = f"{type(exc).__name__}: {exc}"
            report["reason"] = report["error"]  # N9: one top-level field the driver can always show
            report["traceback"] = traceback.format_exc()
            report["errors"].append(report["error"])
        finally:
            report["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            report["attempts_done"] = sum(1 for a in report["attempts"] if a.get("status") == "done")
        return report


class _FallbackStills(_NullStills):
    def __init__(self, error: str):
        self.error = error

    def capture(self, label):
        return {"ok": False, "error": self.error, "label": label}

    def summary(self):
        return {"enabled": True, "captured": [], "errors": [{"error": self.error}], "camera_error": self.error}
