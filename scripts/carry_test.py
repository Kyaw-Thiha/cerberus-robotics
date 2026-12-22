#!/usr/bin/env python3
"""Pre-registered carry test: pick/lift the cube then drive at capability speeds (sim untested)."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import yaml

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.box_g import boxg_common as common


def _load_by_path(relative: str, name: str):
    path = _REPO_ROOT / relative
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


core = _load_by_path("policy/locomotion/eval/replay_eval_core.py", "_replay_eval_core_for_carry")

V21_CONFIG = "policy/locomotion/tasks/arm_aware_v2/configs/arm_aware_v2_1.yaml"
DEFAULT_EPISODES = 64
DEFAULT_CARRY_SECONDS = 10.0
DEFAULT_DT_S = 0.05
DEFAULT_PICK_STEPS = 400
DEFAULT_SEED = 42
DEFAULT_SOURCE = "expert"
SOURCES = ("expert", "attached_cube")
PROGRESS_EVERY = 100


def _normalize_speed_names(raw: list[str] | None) -> list[str] | None:
    """Accept ``--speeds min midpoint`` or a comma-separated ``--speeds min,midpoint``."""
    if not raw:
        return None
    out: list[str] = []
    for item in raw:
        for part in str(item).split(","):
            name = part.strip()
            if name:
                out.append(name)
    return out or None


def _validate_speed_names(names: list[str] | None) -> list[str]:
    raw = _normalize_speed_names(names)
    resolved = list(raw) if raw else list(core.CARRY_SPEED_NAMES)
    unknown = [n for n in resolved if n not in core.CARRY_SPEED_NAMES]
    if unknown:
        raise SystemExit(f"unknown speed name {unknown[0]!r}; expected {list(core.CARRY_SPEED_NAMES)}")
    return resolved


def _episode_count(args: argparse.Namespace) -> int:
    return int(getattr(args, "num_episodes", getattr(args, "episodes", DEFAULT_EPISODES)))


class _ProgressLogger:
    """Timestamped, immediately flushed progress: stdout (container log) and out_dir/progress.log."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.path.open("a", encoding="utf-8")

    def log(self, message: str) -> None:
        line = (
            f"[carry_test {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} "
            f"pid={os.getpid()}] {message}"
        )
        print(line, flush=True)
        self._file.write(line + "\n")
        self._file.flush()

    def close(self) -> None:
        try:
            self._file.close()
        except Exception:  # noqa: BLE001
            pass


def build_plan(args: argparse.Namespace) -> dict[str, Any]:
    speeds = core.carry_speeds_from_capability(args.capability_config)
    selected = _validate_speed_names(getattr(args, "speed_names", None))
    num_episodes = _episode_count(args)
    cfg = yaml.safe_load(Path(_REPO_ROOT / V21_CONFIG).read_text(encoding="utf-8")) or {}
    return {
        "script": "carry_test",
        "status": "DRY_RUN",
        "carry_source": str(args.source),
        "source_label": "attached_cube" if args.source == "attached_cube" else "scripted_expert",
        "leg_policy": "arm-aware v2 frozen ONNX (batched infer; vectorized FK/Jac; per-env threaded encoder)",
        "leg_models": str(args.leg_models),
        "base_free": True,
        "episodes_per_speed": num_episodes,
        "episodes_cli": int(getattr(args, "num_episodes", getattr(args, "episodes", num_episodes))),
        "selected_speed_names": selected,
        "carry_duration_s": float(args.carry_seconds),
        "control_dt_s": float(args.dt),
        "carry_steps": round(float(args.carry_seconds) / float(args.dt)),
        "capability_config": str(args.capability_config),
        "speeds": speeds,
        "speed_names": list(core.CARRY_SPEED_NAMES),
        "progress_every_steps": PROGRESS_EVERY,
        "progress_log": str(Path(args.out_dir) / "progress.log"),
        "carry_arm_pose_rad": [float(v) for v in cfg["carry"]["arm_joint_pos_rad"]],
        "fall_definition": {"tilt_deg": 45.0, "drop_m": 0.15},
        "object_retained_definition": "cube centre within 5 cm of gripper pads at end of carry",
        "depth_source": "no_hit_constant (kitchen scene has no Mid360)",
        "pre_settle_steps": "10 (strict expert default)",
        "label": "UNTESTED IN SIMULATOR",
    }


def dry_run_synthetic(args: argparse.Namespace) -> dict[str, Any]:
    speeds = core.carry_speeds_from_capability(args.capability_config)
    selected = _validate_speed_names(getattr(args, "speed_names", None))
    num_episodes = _episode_count(args)
    cube = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    pads = np.array([[0.02, 0.0, 0.0], [0.08, 0.0, 0.0]])
    dist, retained = core.carry_object_retained(cube, pads)
    rows = [
        core.carry_report_row(
            speed_name=name, speed_mps=speeds[name],
            no_fall=max(0, num_episodes - 2),
            retained=int(retained.sum()), tilt_max_deg=[2.0, 4.0, 8.0], n=num_episodes,
            source=str(args.source),
        )
        for name in selected
    ]
    return {
        "synthetic_retained": [bool(v) for v in retained],
        "synthetic_distance_m": [float(v) for v in dist],
        "synthetic_rows": rows,
    }


def _install_free_base_robot() -> None:
    """Replace the Arena fixed-base robot cfg builder with a free-base, gravity-enabled cfg."""
    import common.cerberus_worlds.arena_assets.go2_arx5_embodiment as emb
    from common.cerberus_description.go2_arx5_cfg import make_go2_arx5_cfg

    def make_robot_cfg():
        robot = make_go2_arx5_cfg(fix_base=False)
        return robot.replace(
            prim_path=emb.ROBOT_PRIM_PATH,
            init_state=robot.init_state.replace(pos=emb.layout.ROBOT_BASE_POS),
        )

    emb.make_robot_cfg = make_robot_cfg


def _build_arm_chain(kin: Any) -> list[tuple[np.ndarray, np.ndarray | None, int]]:
    """Batched FK/Jac chain entries: (4x4 fixed transform, unit axis or None, q column)."""
    chain: list[tuple[np.ndarray, np.ndarray | None, int]] = []
    for joint in kin.CHAIN:
        transform = np.eye(4, dtype=np.float64)
        transform[:3, :3] = kin.rpy_to_matrix(*joint.origin_rpy)
        transform[:3, 3] = joint.origin_xyz
        if joint.kind == "revolute":
            axis = np.asarray(joint.axis, dtype=np.float64)
            axis = axis / np.linalg.norm(axis)
            qidx = kin.JOINT_NAMES.index(joint.name)
        else:
            axis = None
            qidx = -1
        chain.append((transform, axis, qidx))
    return chain


def _arm_fk_jac_batch(
    chain: list[tuple[np.ndarray, np.ndarray | None, int]], q: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized ARX5 FK pose (N,3) + geometric Jacobian (N,6,6), parity with arm_kinematics."""
    arr = np.asarray(q, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 6:
        raise ValueError(f"q batch must be (N,6), got {arr.shape}")
    n = arr.shape[0]
    T = np.broadcast_to(np.eye(4), (n, 4, 4)).copy()
    joint_pos: list[np.ndarray] = []
    joint_axes: list[np.ndarray] = []
    for origin, axis, qidx in chain:
        T = T @ origin
        if axis is None:
            continue
        ang = arr[:, qidx]
        c = np.cos(ang)
        s = np.sin(ang)
        c1 = 1.0 - c
        x, y, z = axis
        R = np.empty((n, 3, 3), dtype=np.float64)
        R[:, 0, 0] = x * x * c1 + c
        R[:, 0, 1] = x * y * c1 - z * s
        R[:, 0, 2] = x * z * c1 + y * s
        R[:, 1, 0] = y * x * c1 + z * s
        R[:, 1, 1] = y * y * c1 + c
        R[:, 1, 2] = y * z * c1 - x * s
        R[:, 2, 0] = z * x * c1 - y * s
        R[:, 2, 1] = z * y * c1 + x * s
        R[:, 2, 2] = z * z * c1 + c
        joint_axes.append(T[:, :3, :3] @ axis)
        joint_pos.append(T[:, :3, 3].copy())
        R4 = np.broadcast_to(np.eye(4), (n, 4, 4)).copy()
        R4[:, :3, :3] = R
        T = T @ R4
    pos = T[:, :3, 3]
    jac = np.empty((n, 6, len(joint_pos)), dtype=np.float64)
    for col, (p_joint, axis_w) in enumerate(zip(joint_pos, joint_axes, strict=True)):
        jac[:, 0:3, col] = np.cross(axis_w, pos - p_joint)
        jac[:, 3:6, col] = axis_w
    return pos, jac


class _BatchedLegPolicy:
    """Vectorized arm-aware v2 JEPLO rollout: batched FK/Jac, actor; per-env threaded encoder.

    ``_CarryLegDriver`` passes a constant no-hit depth image (the kitchen scene has no Mid360), so
    the arm-occlusion mask is the identity (it only overwrites no-hit pixels with 1.0); it is not
    recomputed per env/tick here. For a non-constant depth callers can pass ``depth`` and this class
    keeps the same per-env depth stack semantics as the teacher batched bridge.
    """

    def __init__(
        self,
        models_dir: str | Path,
        num_envs: int,
        *,
        leg_ids: list[int] | np.ndarray,
        arm_ids: list[int] | np.ndarray,
        default_leg: np.ndarray,
        default_arm: np.ndarray,
        arm_chain: list[tuple[np.ndarray, np.ndarray | None, int]] | None = None,
        sessions: tuple[Any, Any] | None = None,
        num_workers: int | None = None,
        seed: int = 0,
    ) -> None:
        if int(num_envs) <= 0:
            raise ValueError(f"num_envs must be > 0, got {num_envs}")
        self.num_envs = int(num_envs)
        self.leg_ids = np.asarray(leg_ids, dtype=np.int64)
        self.arm_ids = np.asarray(arm_ids, dtype=np.int64)
        self._default_leg = np.asarray(default_leg, dtype=np.float64).reshape(12)
        self._default_arm = np.asarray(default_arm, dtype=np.float64).reshape(6)
        bridge = core._leg_bridge()
        je, _ = bridge._import_deploy()
        self.je = je
        self._bridge_dcpc = bridge.bridge_dcpc
        kin = bridge._arm_kinematics()
        self._arm_chain = _build_arm_chain(kin) if arm_chain is None else arm_chain
        self._scales = dict(je.OBS_SCALES)
        self._clip = float(je.OBS_CLIP)
        self._action_scale = float(je.ACTION_SCALE)
        self._history = int(je.HISTORY)
        self._frame_dim = int(je.FRAME_DIM_V2)
        self._estimator_every = int(je.ESTIMATOR_EVERY)
        self._depth_stack_size = int(je.DEPTH_STACK)
        self._depth_h, self._depth_w = int(je.DEPTH_H), int(je.DEPTH_W)
        self._feature_dim = int(je.FEATURE_DIM)
        self._hidden_dim = int(je.HIDDEN_DIM)
        self._hist = np.zeros((self.num_envs, self._history, self._frame_dim), dtype=np.float32)
        self._depth_stack = np.zeros(
            (self.num_envs, self._depth_stack_size, self._depth_h, self._depth_w),
            dtype=np.float32,
        )
        self._enc_seen = np.zeros(self.num_envs, dtype=bool)
        self._feature = np.zeros((self.num_envs, self._feature_dim), dtype=np.float32)
        self._hidden = np.zeros((self.num_envs, self._hidden_dim), dtype=np.float32)
        self._last_action = np.zeros((self.num_envs, 12), dtype=np.float32)
        self._step = np.zeros(self.num_envs, dtype=np.int64)
        self.encoder_calls = 0
        self.actor_calls = 0
        self.actor_env_calls = 0
        self._batch_actor = True
        self._actor_warning_shown = False
        self._encoder, self._actor = self._open_sessions(models_dir, sessions)
        if num_workers is None:
            num_workers = max(1, min(16, os.cpu_count() or 1))
        self._encoder_pool = ThreadPoolExecutor(max_workers=int(num_workers))
        self._enc_outputs = list(je.ESTIMATOR_OUTPUT_NAMES)
        self._actor_outputs = list(je.ACTOR_OUTPUT_NAMES)

    def _open_sessions(
        self, models_dir: str | Path, sessions: tuple[Any, Any] | None
    ) -> tuple[Any, Any]:
        if sessions is not None:
            if len(sessions) != 2:
                raise ValueError("sessions must be (encoder_session, actor_session)")
            return sessions[0], sessions[1]
        path = Path(models_dir)
        if path.is_dir():
            encoder_path = path / "sensor_estimator.onnx"
            actor_path = path / "policy.onnx"
        else:
            encoder_path = path
            actor_path = path.with_name("policy.onnx")
        for required in (encoder_path, actor_path):
            if not required.is_file():
                raise FileNotFoundError(f"JEPLO ONNX file missing: {required}")
        import onnx
        import onnxruntime as ort

        # Dynamic batch for the 50 Hz actor (same graph patch as teacher_env); encoder stays batch 1.
        try:
            model = onnx.load(str(actor_path))
            for inp in model.graph.input:
                dim = inp.type.tensor_type.shape.dim[0]
                dim.dim_param = "N"
                dim.ClearField("dim_value")
            model = onnx.shape_inference.infer_shapes(model)
            for out in model.graph.output:
                dim = out.type.tensor_type.shape.dim[0]
                dim.dim_param = "N"
                dim.ClearField("dim_value")
            actor_so = ort.SessionOptions()
            actor_so.log_severity_level = 3
            actor = ort.InferenceSession(
                model.SerializeToString(), actor_so, providers=["CPUExecutionProvider"]
            )
        except Exception:  # noqa: BLE001 - fixed-batch ONNX falls back to per-env actor calls
            self._batch_actor = False
            actor_so = ort.SessionOptions()
            actor_so.log_severity_level = 3
            actor = ort.InferenceSession(
                str(actor_path), actor_so, providers=["CPUExecutionProvider"]
            )
        enc_so = ort.SessionOptions()
        enc_so.intra_op_num_threads = 1
        enc_so.inter_op_num_threads = 1
        enc_so.log_severity_level = 3
        encoder = ort.InferenceSession(
            str(encoder_path), enc_so, providers=["CPUExecutionProvider"]
        )
        return encoder, actor

    def close(self) -> None:
        self._encoder_pool.shutdown(wait=False, cancel_futures=True)

    def reset(self, env_ids: list[int] | np.ndarray | None = None) -> None:
        ids = (
            np.arange(self.num_envs, dtype=np.int64)
            if env_ids is None
            else np.asarray(list(env_ids), dtype=np.int64)
        )
        if ids.size == 0:
            return
        self._hist[ids] = 0.0
        self._depth_stack[ids] = 0.0
        self._enc_seen[ids] = False
        self._feature[ids] = 0.0
        self._hidden[ids] = 0.0
        self._last_action[ids] = 0.0
        self._step[ids] = 0

    def prepare(
        self,
        q_all: np.ndarray,
        qd_all: np.ndarray,
        base_ang_vel: np.ndarray,
        projected_gravity: np.ndarray,
        command: np.ndarray,
        arm_goal_q: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        """Vectorized per-call state: one batched FK/Jac + DCPC + scaled fixed frame columns."""
        n = self.num_envs
        q = np.asarray(q_all, dtype=np.float64)
        qd = np.asarray(qd_all, dtype=np.float64)
        if q.shape[0] != n or qd.shape[0] != n:
            raise ValueError(f"joint state batch must have {n} rows, got {q.shape} and {qd.shape}")
        leg_q = q[:, self.leg_ids]
        leg_vel = qd[:, self.leg_ids]
        arm_measured = q[:, self.arm_ids]
        arm_vel = qd[:, self.arm_ids]
        if arm_goal_q is None:
            arm_goal = arm_measured
        else:
            goal = np.asarray(arm_goal_q, dtype=np.float64)
            if goal.shape == (6,):
                goal = np.tile(goal, (n, 1))
            if goal.shape != (n, 6):
                raise ValueError(f"arm_goal_q must be (6,) or ({n},6), got {goal.shape}")
            arm_goal = goal
        pos_cat, jac_cat = _arm_fk_jac_batch(
            self._arm_chain, np.concatenate([arm_goal, arm_measured], axis=0)
        )
        pos_goal, pos_cur = pos_cat[:n], pos_cat[n:]
        jac = jac_cat[n:]
        dcpc = np.atleast_2d(self._bridge_dcpc(pos_goal, pos_cur, jac))
        # Match leg_observation's float32 observation payload before the float64 frame math.
        ang = np.asarray(base_ang_vel, dtype=np.float32).astype(np.float64).reshape(n, 3) * float(self._scales["ang_vel"])
        grav = np.asarray(projected_gravity, dtype=np.float32).astype(np.float64).reshape(n, 3) * float(self._scales["gravity"])
        cmd = np.asarray(command, dtype=np.float32).astype(np.float64)
        if cmd.shape == (3,):
            cmd = np.tile(cmd, (n, 1))
        if cmd.shape != (n, 3):
            raise ValueError(f"command must be (3,) or ({n},3), got {cmd.shape}")
        cmd_scaled = np.stack(
            [
                cmd[:, 0] * float(self._scales["lin_cmd"]),
                cmd[:, 1] * float(self._scales["lin_cmd"]),
                cmd[:, 2] * float(self._scales["ang_cmd"]),
            ],
            axis=1,
        )
        leg_pos = (leg_q - self._default_leg[None, :]) * float(self._scales["joint_pos"])
        leg_vel_scaled = leg_vel * float(self._scales["joint_vel"])
        dcpc64 = np.asarray(dcpc, dtype=np.float32).astype(np.float64)
        prefix = np.concatenate([ang, grav, cmd_scaled, leg_pos, leg_vel_scaled], axis=1).astype(np.float32)
        suffix = np.concatenate(
            [arm_measured - self._default_arm[None, :], arm_vel, dcpc64], axis=1
        ).astype(np.float32)
        if prefix.shape != (n, 33) or suffix.shape != (n, 17):
            raise ValueError(f"bad frame columns prefix={prefix.shape} suffix={suffix.shape}")
        if not (np.isfinite(prefix).all() and np.isfinite(suffix).all()):
            raise FloatingPointError("JEPLO proprioceptive frame has a non-finite value")
        return {"prefix": prefix, "suffix": suffix}

    def _infer_actor(self, hist: np.ndarray) -> np.ndarray:
        n = self.num_envs
        hist_c = np.ascontiguousarray(hist, dtype=np.float32)
        feat_c = np.ascontiguousarray(self._feature, dtype=np.float32)
        if self._batch_actor:
            try:
                outs = self._actor.run(
                    self._actor_outputs,
                    {"proprio_hist": hist_c, "high_feat": feat_c},
                )
                actions = np.asarray(outs[0], dtype=np.float32).reshape(n, 12)
                self.actor_calls += 1
                self.actor_env_calls += n
                return actions
            except Exception as exc:  # noqa: BLE001 - fixed-batch actor fallback
                self._batch_actor = False
                if not self._actor_warning_shown:
                    self._actor_warning_shown = True
                    print(
                        f"[carry_test] batched actor inference unavailable, per-env fallback: {exc!r}",
                        flush=True,
                    )
        actions = np.empty((n, 12), dtype=np.float32)
        for i in range(n):
            outs = self._actor.run(
                self._actor_outputs,
                {"proprio_hist": hist_c[i : i + 1], "high_feat": feat_c[i : i + 1]},
            )
            actions[i] = np.asarray(outs[0], dtype=np.float32).reshape(12)
        self.actor_calls += n
        self.actor_env_calls += n
        return actions

    def infer(self, context: dict[str, np.ndarray], *, depth: np.ndarray | None = None) -> np.ndarray:
        """One 50 Hz leg-policy tick for all envs; returns clipped joint targets (N,12)."""
        n = self.num_envs
        prefix = context["prefix"]
        suffix = context["suffix"]
        action_cols = np.asarray(self._last_action, dtype=np.float64) * float(self._scales["action"])
        frame = np.concatenate([prefix, action_cols, suffix], axis=1)
        frame = np.clip(frame, -self._clip, self._clip).astype(np.float32)
        if frame.shape != (n, self._frame_dim):
            raise ValueError(f"frame must be {(n, self._frame_dim)}, got {frame.shape}")
        self._hist[:, 1:, :] = self._hist[:, :-1, :]
        self._hist[:, 0, :] = frame
        hist = self._hist.reshape(n, -1)
        est_ids = np.flatnonzero(self._step % self._estimator_every == 0)
        if est_ids.size:
            if depth is None:
                # constant no-hit depth (1.0): both stack rows are always 1.0 at an estimator tick.
                self._depth_stack[est_ids] = 1.0
                self._enc_seen[est_ids] = True
            else:
                d = np.asarray(depth, dtype=np.float32)
                if d.shape != (n, self._depth_h, self._depth_w):
                    raise ValueError(
                        f"depth must be {(n, self._depth_h, self._depth_w)}, got {d.shape}"
                    )
                unseen = ~self._enc_seen[est_ids]
                self._depth_stack[est_ids, 0] = self._depth_stack[est_ids, 1]
                self._depth_stack[est_ids, 1] = d[est_ids]
                first = est_ids[unseen]
                if first.size:
                    self._depth_stack[first, 0] = d[first]
                    self._enc_seen[first] = True
            hist_c = np.ascontiguousarray(hist, dtype=np.float32)
            pairs = [
                (
                    int(i),
                    {
                        "prop_hist": hist_c[int(i) : int(i) + 1],
                        "depth_stack": self._depth_stack[int(i) : int(i) + 1],
                        "hidden_in": self._hidden[int(i) : int(i) + 1],
                    },
                )
                for i in est_ids.tolist()
            ]

            def _enc_one(pair: tuple[int, dict[str, np.ndarray]]):
                i, feed = pair
                return i, self._encoder.run(self._enc_outputs, feed)

            for i, out in self._encoder_pool.map(_enc_one, pairs):
                feat = np.asarray(out[0], dtype=np.float32).reshape(1, -1)
                hid = np.asarray(out[1], dtype=np.float32).reshape(1, -1)
                if feat.shape != (1, self._feature_dim) or hid.shape != (1, self._hidden_dim):
                    raise ValueError(
                        f"encoder output shapes feature={feat.shape} hidden={hid.shape}"
                    )
                if not (np.isfinite(feat).all() and np.isfinite(hid).all()):
                    raise FloatingPointError("JEPLO sensor estimator returned non-finite output")
                self._feature[i] = feat[0]
                self._hidden[i] = hid[0]
            self.encoder_calls += int(est_ids.size)
        actions = self._infer_actor(hist)
        if not np.isfinite(actions).all():
            raise FloatingPointError("JEPLO actor returned non-finite actions")
        actions = np.clip(actions, -self._clip, self._clip).astype(np.float32)
        self._last_action = actions
        self._step += 1
        targets = (
            self._default_leg[None, :].astype(np.float32) + np.float32(self._action_scale) * actions
        ).astype(np.float32)
        return targets


class _CarryLegDriver:
    """Drive the 12 Go2 legs from the frozen arm-aware v2 ONNX policy (20 Hz outer steps)."""

    def __init__(self, leg_models: str, env: Any, *, seed: int = 0) -> None:
        import torch

        plugin_root = _REPO_ROOT / "policy/locomotion/plugins/jeplo_lab3"
        if str(plugin_root) not in sys.path:
            sys.path.insert(0, str(plugin_root))
        from deploy import jepa_encoder_infer as je
        from deploy.quat import projected_gravity_xyzw

        self.je = je
        self.projected_gravity_xyzw = projected_gravity_xyzw
        self.torch = torch
        bridge = core._leg_bridge()
        self.bridge = bridge
        self.robot = env.scene["robot"]
        self.num_envs = int(env.num_envs)
        self.leg_ids, leg_names = self.robot.find_joints(list(je.JOINT_ORDER), preserve_order=True)
        if [str(n) for n in leg_names] != list(je.JOINT_ORDER):
            raise RuntimeError(f"leg joint order mismatch: {leg_names}")
        self.arm_ids, arm_names = self.robot.find_joints(list(je.ARM_JOINT_NAMES), preserve_order=True)
        if [str(n) for n in arm_names] != list(je.ARM_JOINT_NAMES):
            raise RuntimeError(f"arm joint order mismatch: {arm_names}")
        default_q = self.robot.data.default_joint_pos[0].detach().cpu().numpy()
        self._default_leg = np.array(
            [float(default_q[i]) for i in self.leg_ids], dtype=np.float32
        )
        self._default_arm = np.zeros(6, dtype=np.float32)
        self.policy = _BatchedLegPolicy(
            str(leg_models),
            self.num_envs,
            leg_ids=self.leg_ids,
            arm_ids=self.arm_ids,
            default_leg=self._default_leg,
            default_arm=self._default_arm,
            seed=int(seed),
        )
        self.scheduler = bridge.LegRateScheduler(float(env.step_dt))
        self.last_targets = None

    def close(self) -> None:
        self.policy.close()

    def reset(self, env_ids: list[int] | None = None) -> None:
        self.scheduler.reset()
        self.policy.reset(env_ids)
        self.last_targets = None

    def _apply_targets(self, targets: np.ndarray) -> None:
        torch = self.torch
        target = torch.as_tensor(targets, device=self.robot.device, dtype=torch.float32)
        if hasattr(self.robot, "set_joint_position_target_index"):
            self.robot.set_joint_position_target_index(target=target, joint_ids=self.leg_ids)
        else:
            self.robot.set_joint_position_target(target, joint_ids=list(self.leg_ids))
        self.last_targets = targets

    def act(self, command: np.ndarray, *, arm_goal_q: np.ndarray | None = None) -> np.ndarray:
        robot = self.robot
        data = robot.data
        q_all = data.joint_pos.detach().cpu().numpy().astype(np.float64)
        qd_all = data.joint_vel.detach().cpu().numpy().astype(np.float64)
        ang_vel = data.root_com_ang_vel_b.detach().cpu().numpy().astype(np.float64)
        root_quat = data.root_quat_w.detach().cpu().numpy().astype(np.float64)
        pg_all = self.projected_gravity_xyzw(root_quat)
        cmd = np.asarray(command, dtype=np.float64).reshape(self.num_envs, 3)
        # batched FK/Jac/DCPC once per outer act (arm state is constant across leg sub-ticks);
        # constant no-hit depth => arm occlusion mask is identity (see _BatchedLegPolicy).
        context = self.policy.prepare(q_all, qd_all, ang_vel, pg_all, cmd, arm_goal_q)
        targets = self.last_targets
        updates = self.scheduler.updates_for_step()
        for _ in range(updates):
            targets = self.policy.infer(context)
        if targets is None:
            targets = np.zeros((self.num_envs, 12), dtype=np.float32)
        self._apply_targets(np.asarray(targets, dtype=np.float32))
        return targets

def _make_adapter(env_state: dict[str, Any], num_envs: int, dt: float) -> Any:
    from policy.manipulation.eval import vision_sim

    state = dict(env_state)
    state.setdefault("env_id", "go2_arx5_kitchen_pick_and_place")
    state.setdefault("scene", "lightwheel:1:1")
    state.setdefault("camera_mode", "none")
    state.setdefault("camera_sensors", {})
    state.setdefault("image_resolution", [224, 224])
    state.setdefault("control_rate_hz", 1.0 / float(dt))
    state.setdefault("dt", float(dt))
    state.setdefault("object_height_m", 0.04)
    return vision_sim.IsaacPickPlaceEnvAdapter(state)


def _to_numpy_array(value: Any) -> np.ndarray:
    """Convert a numpy/torch/Isaac ProxyArray value to a numpy array without importing torch."""
    if hasattr(value, "torch"):
        value = value.torch
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _attached_cube_world_pose(
    eef_pos_env: np.ndarray, eef_quat: np.ndarray, env_origins: np.ndarray
) -> np.ndarray:
    """World pose for a cube rigidly attached at the TCP given env-frame eef pose + env origins.

    The pick-place observations (`eef_pos`, `cube_pos`) are expressed in the env frame (world minus
    `scene.env_origins`), while `write_root_pose_to_sim` expects world coordinates. Writing the
    env-frame eef position directly as a world pose put each attached cube at the world origin
    instead of its env slot, so `cube_pos - eef_pos` became `-env_origins` (100-148 m on the 8x8 grid).
    """
    pos = np.asarray(_to_numpy_array(eef_pos_env), dtype=np.float32)
    quat = np.asarray(_to_numpy_array(eef_quat), dtype=np.float32)
    origins = np.asarray(_to_numpy_array(env_origins), dtype=np.float32)
    if pos.ndim != 2 or pos.shape[1] != 3:
        raise ValueError(f"eef_pos_env must be (E,3), got {pos.shape}")
    if quat.shape != (pos.shape[0], 4):
        raise ValueError(f"eef_quat must be ({pos.shape[0]},4), got {quat.shape}")
    if origins.shape != pos.shape:
        raise ValueError(f"env_origins must be (E,3) matching eef_pos, got {origins.shape}")
    return np.concatenate([pos + origins, quat], axis=1).astype(np.float32)


def _env_origins_array(raw_env: Any) -> np.ndarray:
    scene = raw_env.scene
    origins = scene.get("env_origins") if isinstance(scene, dict) else getattr(scene, "env_origins", None)
    if origins is None and isinstance(scene, dict):
        origins = scene["env_origins"]
    if origins is None:
        raise ValueError("raw_env.scene.env_origins is required to attach the cube in world coordinates")
    return _to_numpy_array(origins)


def _attach_cube_to_pads(raw_env: Any, pick_name: str, eef_pos: np.ndarray, eef_quat: np.ndarray) -> None:
    import torch

    cube = raw_env.scene[pick_name]
    pose = _attached_cube_world_pose(eef_pos, eef_quat, _env_origins_array(raw_env))
    cube.write_root_pose_to_sim(torch.as_tensor(pose, device=raw_env.device, dtype=torch.float32))
    cube.write_root_velocity_to_sim(torch.zeros((pose.shape[0], 6), device=raw_env.device, dtype=torch.float32))


def _bind_attached_cube_obs(
    obs: dict[str, Any], eef_pos: np.ndarray, eef_quat: np.ndarray | None = None
) -> dict[str, Any]:
    """After re-writing an attached cube to the pads, keep the returned env-frame cube obs in sync.

    `adapter.step` returns the cube pose after the physics step, before the rigid attachment is
    re-applied; without this update the final retention distance would include one step of free fall.
    """
    out = dict(obs)
    cube_pos = np.asarray(_to_numpy_array(eef_pos), dtype=np.float32).copy()
    out["cube_pos"] = cube_pos
    if "cube_vel" in out:
        out["cube_vel"] = np.zeros_like(np.asarray(_to_numpy_array(out["cube_vel"]), dtype=np.float32))
    if eef_quat is not None:
        out["cube_quat"] = np.asarray(_to_numpy_array(eef_quat), dtype=np.float32).copy()
    if "cube_pose" in out and "cube_quat" in out:
        out["cube_pose"] = np.concatenate([cube_pos, out["cube_quat"]], axis=1)
    return out


def _drive_carry(
    args: argparse.Namespace,
    *,
    adapter: Any,
    raw_env: Any,
    leg_driver: _CarryLegDriver,
    pick_name: str,
    speed_mps: float,
    arm_hold: str,
    carry_steps: int,
    dt: float,
    speed_name: str = "",
    progress: _ProgressLogger | None = None,
) -> dict[str, Any]:

    from policy.manipulation.eval.baselines import ScriptedExpertPolicy

    def _plog(message: str) -> None:
        if progress is not None:
            progress.log(f"speed={speed_name} {message}")

    n = _episode_count(args)
    robot = raw_env.scene["robot"]
    action_hold = np.zeros((n, 7), dtype=np.float32)
    action_hold[:, 6] = -1.0  # keep gripper closed during carry

    t_speed = time.monotonic()
    # Reset all slots.
    obs = adapter.reset_slots(list(range(n)), [int(args.seed) + i for i in range(n)])
    leg_driver.reset()
    leg_driver.act(np.zeros((n, 3), dtype=np.float64))
    _plog(f"phase=reset_done episodes={n} carry_steps={carry_steps} dt={dt}")

    pick_wall = 0.0
    pick_steps_run = 0
    leg_act_s = 0.0
    env_step_s = 0.0
    expert_s = 0.0

    pick_failure: str | None = None
    initial_cube_z = obs["cube_pos"][:, 2].copy()
    if args.source == "expert":
        expert = ScriptedExpertPolicy(
            config_path=str(_REPO_ROOT / "configs" / "pick_place_demos.yaml"), control_dt=dt,
            pre_settle_steps=None, strict_place_flow=True,
        )
        expert.reset_slots(list(range(n)), [int(args.seed) + i for i in range(n)])
        lifted = np.zeros(n, dtype=bool)
        pick_t0 = time.monotonic()
        _plog(f"phase=pick_start step=0/{int(args.max_pick_steps)} episodes={n} source=expert")
        for _pick_step in range(int(args.max_pick_steps)):
            pick_steps_run += 1
            t0 = time.monotonic()
            act = expert(obs)
            t1 = time.monotonic()
            leg_driver.act(np.zeros((n, 3), dtype=np.float64))
            t2 = time.monotonic()
            nxt = adapter.step(act)
            t3 = time.monotonic()
            expert_s += t1 - t0
            leg_act_s += t2 - t1
            env_step_s += t3 - t2
            cube_z = nxt["cube_pos"][:, 2]
            lifted |= (cube_z > initial_cube_z + 0.05) & (act[:, 6] < 0.0)
            obs = nxt
            failures = []
            for slot in range(n):
                st = expert._slots.get(slot)
                if st is not None and getattr(st["machine"], "failed", False):
                    failures.append(str(st["machine"].failure_reason))
            if failures:
                pick_failure = f"expert_failed: {failures[0]}"
                pick_wall = time.monotonic() - pick_t0
                _plog(
                    f"phase=pick_failed step={pick_steps_run}/{int(args.max_pick_steps)} "
                    f"reason={pick_failure} elapsed_s={pick_wall:.3f} "
                    f"step_s={pick_wall / max(pick_steps_run, 1):.4f} "
                    f"lifted={int(lifted.sum())}/{n}"
                )
                break
            if bool(lifted.all()):
                pick_wall = time.monotonic() - pick_t0
                break
            if (pick_steps_run % PROGRESS_EVERY == 0) or (pick_steps_run == int(args.max_pick_steps)):
                elapsed = time.monotonic() - pick_t0
                _plog(
                    f"phase=pick step={pick_steps_run}/{int(args.max_pick_steps)} "
                    f"elapsed_s={elapsed:.3f} step_s={elapsed / pick_steps_run:.4f} "
                    f"lifted={int(lifted.sum())}/{n} "
                    f"leg_s={time.monotonic() - t0:.3f}"
                )
        if pick_failure is None and not bool(lifted.all()):
            pick_failure = f"expert_lift_timeout: {int((~lifted).sum())}/{n} envs did not lift >5 cm"
            pick_wall = time.monotonic() - pick_t0
            _plog(
                f"phase=pick_failed step={pick_steps_run}/{int(args.max_pick_steps)} "
                f"reason={pick_failure} elapsed_s={pick_wall:.3f} lifted={int(lifted.sum())}/{n}"
            )
        elif pick_failure is None:
            pick_wall = max(pick_wall, time.monotonic() - pick_t0)
            _plog(
                f"phase=pick_done step={pick_steps_run}/{int(args.max_pick_steps)} "
                f"lifted={int(lifted.sum())}/{n} elapsed_s={pick_wall:.3f} "
                f"step_s={pick_wall / max(pick_steps_run, 1):.4f}"
            )
        if pick_failure is not None:
            return {
                "status": "NOT RUN",
                "carry_source": "expert",
                "reason": pick_failure,
                "pick_steps": pick_steps_run,
                "pick_wall_clock_s": pick_wall,
                "leg_act_s": leg_act_s,
                "env_step_s": env_step_s,
                "expert_s": expert_s,
                "wall_clock_s": time.monotonic() - t_speed,
            }
        arm_pose_now = robot.data.joint_pos[:, leg_driver.arm_ids].detach().cpu().numpy().astype(np.float64)
        arm_hold_q = arm_pose_now
    else:
        # Attached-cube variant: cube follows the gripper pads by construction; arm holds stowed.
        _attach_cube_to_pads(raw_env, pick_name, obs["eef_pos"], obs["eef_quat"])
        obs = _bind_attached_cube_obs(obs, obs["eef_pos"], obs.get("eef_quat"))
        arm_hold_q = None
        _plog(f"phase=attached_cube_attach episodes={n} carry_steps={carry_steps}")

    root_z = robot.data.root_pos_w[:, 2].detach().cpu().numpy().astype(np.float64)
    root_q = robot.data.root_quat_w.detach().cpu().numpy().astype(np.float64)
    initial_z = root_z.copy()
    tilt = common.tilt_deg_from_quat_xyzw(root_q)
    fallen = common.fall_flags(root_z, tilt, initial_z=initial_z)
    max_tilt = tilt.copy()
    command = np.tile(np.array([speed_mps, 0.0, 0.0]), (n, 1))
    carry_t0 = time.monotonic()
    _plog(
        f"phase=carry_start step=0/{int(carry_steps)} speed_mps={speed_mps} "
        f"arm_hold={'measured' if arm_hold_q is not None else 'stowed'}"
    )
    for carry_step in range(int(carry_steps)):
        t0 = time.monotonic()
        leg_driver.act(command, arm_goal_q=arm_hold_q)
        t1 = time.monotonic()
        obs = adapter.step(action_hold)
        if args.source == "attached_cube":
            _attach_cube_to_pads(raw_env, pick_name, obs["eef_pos"], obs["eef_quat"])
            obs = _bind_attached_cube_obs(obs, obs["eef_pos"], obs.get("eef_quat"))
        t2 = time.monotonic()
        leg_act_s += t1 - t0
        env_step_s += t2 - t1
        root_z = robot.data.root_pos_w[:, 2].detach().cpu().numpy().astype(np.float64)
        root_q = robot.data.root_quat_w.detach().cpu().numpy().astype(np.float64)
        tilt = common.tilt_deg_from_quat_xyzw(root_q)
        max_tilt = np.maximum(max_tilt, tilt)
        fallen |= common.fall_flags(root_z, tilt, initial_z=initial_z)
        done_steps = carry_step + 1
        if (done_steps % PROGRESS_EVERY == 0) or (done_steps == int(carry_steps)):
            elapsed = time.monotonic() - carry_t0
            _, retained_now = core.carry_object_retained(obs["cube_pos"], obs["eef_pos"])
            _plog(
                f"phase=carry step={done_steps}/{int(carry_steps)} "
                f"elapsed_s={elapsed:.3f} step_s={elapsed / done_steps:.4f} "
                f"no_fall={int((~fallen).sum())}/{n} retained={int(retained_now.sum())}/{n} "
                f"leg_s={t1 - t0:.4f} env_s={t2 - t1:.4f}"
            )

    carry_wall = time.monotonic() - carry_t0
    dist, retained = core.carry_object_retained(obs["cube_pos"], obs["eef_pos"])
    no_fall = int((~fallen).sum())
    _plog(
        f"phase=carry_done steps={int(carry_steps)} wall_s={carry_wall:.3f} "
        f"step_s={carry_wall / max(int(carry_steps), 1):.4f} no_fall={no_fall}/{n} "
        f"retained={int(retained.sum())}/{n}"
    )
    total_wall = time.monotonic() - t_speed
    return {
        "status": "MEASURED",
        "carry_source": str(args.source),
        "episodes_lifted": int(n),
        "no_fall_count": no_fall,
        "retained_count": int(retained.sum()),
        "tilt_max_deg": [float(v) for v in max_tilt],
        "final_cube_pad_distance_m": [float(v) for v in dist],
        "pick_steps": pick_steps_run,
        "pick_wall_clock_s": pick_wall,
        "carry_wall_clock_s": carry_wall,
        "wall_clock_s": total_wall,
        "leg_act_s": leg_act_s,
        "env_step_s": env_step_s,
        "expert_s": expert_s,
        "total_steps": pick_steps_run + int(carry_steps),
        "seconds_per_step": total_wall / max(pick_steps_run + int(carry_steps), 1),
    }


def _run(args: argparse.Namespace, progress: _ProgressLogger | None = None) -> dict[str, Any]:
    from policy.manipulation.eval import sim_runner

    def _plog(message: str) -> None:
        if progress is not None:
            progress.log(message)

    speeds = core.carry_speeds_from_capability(args.capability_config)
    names = _validate_speed_names(args.speed_names)
    episodes = _episode_count(args)
    carry_steps = round(float(args.carry_seconds) / float(args.dt))
    _plog(
        f"phase=build_env episodes={episodes} speeds={names} "
        f"carry_steps={carry_steps} dt={float(args.dt)} max_pick_steps={int(args.max_pick_steps)} "
        f"source={args.source} leg_models={args.leg_models}"
    )
    _install_free_base_robot()
    eval_cfg = {
        "parallel_envs": episodes,
        "eval_task": "go2_arx5_kitchen_pick_and_place",
        "max_episode_steps": int(args.max_pick_steps + carry_steps + 20),
        "dt": float(args.dt),
        "device": str(args.device),
        "seed": int(args.seed),
    }
    state = sim_runner._build_eval_env(eval_cfg)
    raw_env = state["env"]
    adapter = _make_adapter(state, episodes, float(args.dt))
    leg_driver = _CarryLegDriver(str(args.leg_models), raw_env, seed=int(args.seed))
    _plog(
        f"phase=env_ready num_envs={leg_driver.num_envs} leg_bridge=batched "
        f"(actor_calls={leg_driver.policy.actor_calls}, encoder_calls={leg_driver.policy.encoder_calls}) "
        f"depth_source=no_hit_constant arm_occlusion_mask=skipped_identity"
    )
    rows = []
    try:
        for name in names:
            _plog(f"phase=speed_start speed={name} speed_mps={float(speeds[name])} episodes={episodes}")
            actor_before = leg_driver.policy.actor_calls
            actor_env_before = leg_driver.policy.actor_env_calls
            enc_before = leg_driver.policy.encoder_calls
            t0 = time.monotonic()
            raw = _drive_carry(
                args, adapter=adapter, raw_env=raw_env, leg_driver=leg_driver,
                pick_name=state["pick_name"], speed_mps=float(speeds[name]), arm_hold=name,
                carry_steps=carry_steps, dt=float(args.dt),
                speed_name=name, progress=progress,
            )
            raw["wall_clock_s"] = time.monotonic() - t0
            if raw["status"] != "MEASURED":
                row = {"speed_name": name, "speed_mps": float(speeds[name]), **raw}
            else:
                row = core.carry_report_row(
                    speed_name=name, speed_mps=float(speeds[name]),
                    no_fall=int(raw["no_fall_count"]), retained=int(raw["retained_count"]),
                    tilt_max_deg=raw["tilt_max_deg"], n=episodes, source=str(args.source),
                )
                for key in (
                    "episodes_lifted", "final_cube_pad_distance_m", "wall_clock_s",
                ):
                    row[key] = raw[key]
                row["timing"] = {
                    "pick_steps": raw["pick_steps"],
                    "carry_steps": int(carry_steps),
                    "total_steps": raw["total_steps"],
                    "pick_wall_clock_s": raw["pick_wall_clock_s"],
                    "carry_wall_clock_s": raw["carry_wall_clock_s"],
                    "wall_clock_s": raw["wall_clock_s"],
                    "seconds_per_step": raw["seconds_per_step"],
                    "leg_act_s": raw["leg_act_s"],
                    "env_step_s": raw["env_step_s"],
                    "expert_s": raw["expert_s"],
                }
                row["leg_policy_calls"] = {
                    "actor_calls": int(leg_driver.policy.actor_calls - actor_before),
                    "actor_env_calls": int(leg_driver.policy.actor_env_calls - actor_env_before),
                    "encoder_calls": int(leg_driver.policy.encoder_calls - enc_before),
                    "batched_actor": bool(leg_driver.policy._batch_actor),
                }
            rows.append(row)
            common.write_json(Path(args.out_dir) / f"carry_{args.source}_{name}.json", row)
            _plog(
                f"phase=speed_done speed={name} result_json={Path(args.out_dir) / f'carry_{args.source}_{name}.json'} "
                f"status={raw['status']} wall_s={raw['wall_clock_s']:.3f} "
                f"step_s={raw.get('seconds_per_step', 0.0):.4f}"
            )
            # Progressive summary: partial rows survive if the process is killed on a later speed.
            common.write_json(
                Path(args.out_dir) / "carry_summary.json",
                {
                    "script": "carry_test", "status": "PARTIAL", "complete": False,
                    "carry_source": str(args.source),
                    "capability_config": str(args.capability_config), "speeds": speeds,
                    "speed_names": names, "episodes_per_speed": episodes,
                    "rows": rows,
                },
            )
    finally:
        leg_driver.close()
    return {
        "script": "carry_test", "status": "MEASURED", "complete": True,
        "carry_source": str(args.source),
        "capability_config": str(args.capability_config), "speeds": speeds,
        "speed_names": names, "episodes_per_speed": episodes,
        "rows": rows,
    }


def build_parser(add_launcher: bool = False) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, conflict_handler="resolve")
    ap.add_argument("--leg_models", required=True, help="frozen arm-aware v2 ONNX dir (policy.onnx + sensor_estimator.onnx)")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--source", choices=SOURCES, default=DEFAULT_SOURCE)
    ap.add_argument("--capability-config", default=core.CAPABILITY_CARRY_CONFIG)
    ap.add_argument(
        "--speed-names", "--speeds", dest="speed_names", nargs="*", default=None,
        help="subset of speeds to run (min midpoint max; space- or comma-separated; default all)",
    )
    ap.add_argument(
        "--num-episodes", "--episodes", dest="num_episodes", type=int, default=DEFAULT_EPISODES,
        help=f"episodes per speed (alias --episodes; default {DEFAULT_EPISODES})",
    )
    ap.add_argument("--carry-seconds", type=float, default=DEFAULT_CARRY_SECONDS)
    ap.add_argument("--dt", type=float, default=DEFAULT_DT_S)
    ap.add_argument("--max-pick-steps", type=int, default=DEFAULT_PICK_STEPS)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--dry-run", "--dry_run", dest="dry_run", action="store_true")
    if add_launcher:
        from common.cerberus_compat.launcher import add_launcher_args

        add_launcher_args(ap)
        ap.set_defaults(enable_cameras=False)
    return ap


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    cpu_only = any(a in ("--dry-run", "--dry_run", "-h", "--help") for a in argv)
    ap = build_parser(add_launcher=not cpu_only)
    args = ap.parse_args(argv)
    args.speed_names = _normalize_speed_names(getattr(args, "speed_names", None))
    plan = build_plan(args)
    if args.dry_run:
        plan["synthetic"] = dry_run_synthetic(args)
        print(json.dumps(plan, indent=2, sort_keys=True))
        return 0
    if not Path(args.leg_models).exists():
        print(f"[carry_test] --leg_models not found: {args.leg_models}", file=sys.stderr)
        return 2
    if _episode_count(args) <= 0 or args.carry_seconds <= 0 or args.dt <= 0:
        print(
            "[carry_test] --num-episodes/--episodes, --carry-seconds and --dt must be > 0",
            file=sys.stderr,
        )
        return 2
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    progress = _ProgressLogger(out_dir / "progress.log")
    carry_steps = round(float(args.carry_seconds) / float(args.dt))
    progress.log(
        f"phase=start source={args.source} episodes={_episode_count(args)} "
        f"speeds={args.speed_names or list(core.CARRY_SPEED_NAMES)} "
        f"carry_steps={carry_steps} dt={float(args.dt)} max_pick_steps={int(args.max_pick_steps)} "
        f"leg_models={args.leg_models} out_dir={out_dir} device={args.device} "
        f"progress_every={PROGRESS_EVERY}"
    )
    args.enable_cameras = False
    from isaaclab.app import AppLauncher

    try:
        launcher = AppLauncher(args)
        app = launcher.app
    except BaseException:
        import traceback

        progress.log(f"phase=error stage=app_launch error={traceback.format_exc().strip()}")
        progress.close()
        raise
    summary = None
    try:
        summary = _run(args, progress=progress)
        common.write_json(out_dir / "carry_summary.json", summary)
        progress.log(f"phase=done status={summary.get('status')} rows={len(summary['rows'])}")
        for row in summary["rows"]:
            print(f"[carry_test] {row['speed_name']}: {row}", flush=True)
    except BaseException:  # noqa: BLE001 - Kit close exits 0 and swallows the traceback
        import traceback

        progress.log(f"phase=error error={traceback.format_exc().strip()}")
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        progress.close()
        os._exit(3)
    finally:
        app.close()
        progress.close()
    return 0 if summary and summary.get("status") == "MEASURED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
