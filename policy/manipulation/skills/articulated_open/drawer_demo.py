"""Drawer skill entry for the shared whole-body demo path (pure numpy helpers, script expert).

Hand commands are in the heading frame (x fwd, z up, xyzw); handle pose is in the Lab cabinet_frame.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from policy.manipulation.skills.articulated_open.env_cfg import EE_FRAME_ROT_XYZW
from policy.manipulation.skills.articulated_open.experts.drawer_expert import quat_to_matrix_xyzw

CONFIG_PATH = Path(__file__).with_name("drawer_demo.yaml")
DEFAULT_DATA_DIR = Path("/workspace/cerberus-data")
TASK = "drawer"
MULTI_MESH_CLASS = (
    "policy.locomotion.plugins.jeplo_lab3.env.sensor.mid360_multi_mesh_raycaster:"
    "Mid360MultiMeshRayCaster"
)
VARIANT_NAMES: tuple[str, ...] = ("teacher_path", "grip_test", "script")


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    cfg_path = Path(path) if path is not None else CONFIG_PATH
    data = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, Mapping):
        raise ValueError(f"{cfg_path}: drawer demo config must be a mapping")
    return dict(data)


# ---- quaternion helpers (xyzw) -------------------------------------------------------------------
def quat_normalize(q: Any) -> np.ndarray:
    arr = np.asarray(q, dtype=np.float64).reshape(-1)
    if arr.shape != (4,):
        raise ValueError(f"quaternion must have 4 components, got shape {arr.shape}")
    norm = float(np.linalg.norm(arr))
    if not math.isfinite(norm) or norm < 1e-12:
        raise ValueError("zero or non-finite quaternion")
    return arr / norm


def quat_mul(a: Any, b: Any) -> np.ndarray:
    """Hamilton product of two xyzw quaternions (q_a * q_b)."""
    ax, ay, az, aw = quat_normalize(a)
    bx, by, bz, bw = quat_normalize(b)
    return np.array(
        [
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ],
        dtype=np.float64,
    )


def quat_inv(q: Any) -> np.ndarray:
    x, y, z, w = quat_normalize(q)
    return np.array([-x, -y, -z, w], dtype=np.float64)


def quat_from_yaw(yaw: float) -> np.ndarray:
    return np.array([0.0, 0.0, math.sin(0.5 * yaw), math.cos(0.5 * yaw)], dtype=np.float64)


def quat_rotate(q: Any, v: Any) -> np.ndarray:
    """Rotate vector ``v`` by xyzw quaternion ``q``."""
    x, y, z, w = quat_normalize(q)
    vec = np.asarray(v, dtype=np.float64).reshape(3)
    qv = np.array([x, y, z], dtype=np.float64)
    t = 2.0 * np.cross(qv, vec)
    return vec + w * t + np.cross(qv, t)


def quat_to_matrix(q: Any) -> np.ndarray:
    return quat_to_matrix_xyzw(quat_normalize(q))


def matrix_to_quat(m: Any) -> np.ndarray:
    """xyzw quaternion from a rotation matrix (float64)."""
    r = np.asarray(m, dtype=np.float64).reshape(3, 3)
    tr = float(r[0, 0] + r[1, 1] + r[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        q = [(r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s, 0.25 * s]
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2.0
        q = [0.25 * s, (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s, (r[2, 1] - r[1, 2]) / s]
    elif r[1, 1] > r[2, 2]:
        s = math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2.0
        q = [(r[0, 1] + r[1, 0]) / s, 0.25 * s, (r[1, 2] + r[2, 1]) / s, (r[0, 2] - r[2, 0]) / s]
    else:
        s = math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2.0
        q = [(r[0, 2] + r[2, 0]) / s, (r[1, 2] + r[2, 1]) / s, 0.25 * s, (r[1, 0] - r[0, 1]) / s]
    return quat_normalize(q)


# ---- scene layout (pure) -------------------------------------------------------------------------
def sample_layout(seed: int, path: str | Path | None = None) -> dict[str, Any]:
    cfg = load_config(path)
    lay = cfg["layout"]
    rng = np.random.default_rng(int(seed) * 1000 + int(lay["seed_offset"]))
    rx = float(rng.uniform(*lay["robot_x_range_m"]))
    ry = float(rng.uniform(*lay["robot_y_range_m"]))
    yaw = float(rng.uniform(*lay["robot_yaw_range_rad"]))
    cab = cfg["cabinet"]
    return {
        "skill": TASK,
        "seed": int(seed),
        "scene_id": str(cfg["scene_id"]),
        "robot_pos": [rx, ry, 0.0],
        "robot_yaw": yaw,
        "cabinet_pos": [float(v) for v in cab["pos_env"]],
        "cabinet_quat_xyzw": [float(v) for v in cab["quat_xyzw"]],
        "drawer_joint": str(cab["drawer_joint"]),
    }


def layout_cell(layout: Mapping[str, Any], path: str | Path | None = None) -> tuple[int, int]:
    cfg = load_config(path)
    lay = cfg["layout"]
    rx, ry = (float(v) for v in layout["robot_pos"][:2])
    x0, x1 = (float(v) for v in lay["robot_x_range_m"])
    y0, y1 = (float(v) for v in lay["robot_y_range_m"])
    u = (rx - x0) / (x1 - x0)
    v = (ry - y0) / (y1 - y0)
    col = int(min(4, max(0, math.floor(u * 5))))
    row = int(min(4, max(0, math.floor(v * 5))))
    return row, col


def env_local_layout(layout_in: Mapping[str, Any]) -> dict[str, Any]:
    base = np.asarray(layout_in["robot_pos"], dtype=float)
    cab = np.asarray(layout_in["cabinet_pos"], dtype=float)
    return {
        "skill": TASK,
        "seed": int(layout_in["seed"]),
        "robot_xy": [float(base[0]), float(base[1])],
        "robot_yaw": float(layout_in["robot_yaw"]),
        "cabinet_pos_env": [float(v) for v in cab],
        "drawer_joint": str(layout_in["drawer_joint"]),
    }


# ---- scene configuration (Isaac Lab imports inside) ------------------------------------------------
def data_root(args: Any = None) -> Path:
    data_dir = getattr(args, "data_dir", None) if args is not None else None
    return Path(str(data_dir)) if data_dir else DEFAULT_DATA_DIR


def lidar_status_path(args: Any = None) -> Path:
    cfg = load_config()["lidar"]
    override = str(os.environ.get(str(cfg["status_path_env_var"]), "") or "").strip()
    if override:
        return Path(override)
    return data_root(args) / str(cfg["status_file"])


def lidar_mode(args: Any = None) -> str:
    cfg = load_config()["lidar"]
    valid = ("multi_mesh", "ground_only")
    env_mode = str(os.environ.get(str(cfg["mode_env_var"]), "") or "").strip()
    if env_mode:
        if env_mode not in valid:
            raise ValueError(f"drawer lidar mode must be multi_mesh or ground_only, got {env_mode!r}")
        return env_mode
    status_path = lidar_status_path(args)
    if status_path.is_file():
        try:
            status = json.loads(status_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            status = None
        if isinstance(status, Mapping):
            if status.get("use_ground_only") is True or str(status.get("lidar_mode")) == "ground_only":
                return "ground_only"
            if str(status.get("lidar_mode")) == "multi_mesh":
                return "multi_mesh"
    mode = str(cfg["default_mode"]).strip()
    if mode not in valid:
        raise ValueError(f"drawer lidar default_mode must be multi_mesh or ground_only, got {mode!r}")
    return mode


def write_lidar_status(payload: Mapping[str, Any], args: Any = None) -> Path:
    path = lidar_status_path(args)
    path.parent.mkdir(parents=True, exist_ok=True)
    body = dict(payload)
    body.setdefault("lidar_mode", "ground_only" if body.get("use_ground_only") else "multi_mesh")
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(body, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


def lidar_target_list() -> dict[str, Any]:
    """Prim targets for the drawer LiDAR: floor, static cabinet body, tracked drawer front."""
    cfg = load_config()["lidar"]
    return {
        "static": [str(cfg["ground_prim"]), str(cfg["cabinet_body_prim"])],
        "tracked": [str(cfg["drawer_prim"]), str(cfg["drawer_handle_prim"])],
    }


def _cabinet_usd_path(cfg: Mapping[str, Any], nucleus_dir: str) -> str:
    default = str(cfg["usd_path"]).replace("{ISAAC_NUCLEUS_DIR}", nucleus_dir)
    override = str(os.environ.get(str(cfg["usd_path_env_var"]), "") or "").strip()
    return override or default


def configure_lidar(scene: Any) -> None:
    """Switch the scene Mid360 to the multi-mesh sensor (or keep ground-only for the fallback)."""
    cfg = load_config()["lidar"]
    mode = lidar_mode()
    if mode == "ground_only":
        return
    from isaaclab.sensors.ray_caster.multi_mesh_ray_caster_cfg import MultiMeshRayCasterCfg

    old = scene.mid360
    targets = lidar_target_list()
    mesh_prim_paths: list[Any] = [targets["static"][0]]
    # The cabinet body is an articulation link whose pose reset writes to PhysX only, so read it live.
    for prim in targets["static"][1:] + targets["tracked"]:
        mesh_prim_paths.append(MultiMeshRayCasterCfg.RaycastTargetCfg(prim_expr=prim, track_mesh_transforms=True))
    scene.mid360 = MultiMeshRayCasterCfg(
        prim_path=old.prim_path,
        update_period=old.update_period,
        offset=old.offset,
        pattern_cfg=old.pattern_cfg,
        max_distance=old.max_distance,
        ray_alignment=old.ray_alignment,
        drift_range=getattr(old, "drift_range", (0.0, 0.0)),
        debug_vis=getattr(old, "debug_vis", False),
        class_type=MULTI_MESH_CLASS,
        mesh_prim_paths=mesh_prim_paths,
    )


def configure_scene(
    cfg: Any, layouts: Sequence[Mapping[str, Any]], *, include_cabinet: bool = True
) -> None:
    """Add the cabinet, handle frame and multi-mesh LiDAR to a whole-body play scene cfg."""
    import isaaclab.sim as sim_utils
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets import ArticulationCfg
    from isaaclab.sensors import FrameTransformerCfg
    from isaaclab.sensors.frame_transformer import OffsetCfg
    from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR

    data = load_config()
    cab = data["cabinet"]
    actuators = {
        name: ImplicitActuatorCfg(
            joint_names_expr=list(spec["joint_names_expr"]),
            joint_effort_limit=float(spec["joint_effort_limit"]),
            stiffness=float(spec["stiffness"]),
            damping=float(spec["damping"]),
        )
        for name, spec in cab["actuators"].items()
    }
    if include_cabinet:
        cfg.scene.cabinet = ArticulationCfg(
            prim_path=str(cab["prim_path"]),
            spawn=sim_utils.UsdFileCfg(
                usd_path=_cabinet_usd_path(cab, str(ISAAC_NUCLEUS_DIR)),
                activate_contact_sensors=False,
            ),
            init_state=ArticulationCfg.InitialStateCfg(
                pos=tuple(float(v) for v in cab["pos_env"]),
                rot=tuple(float(v) for v in cab["quat_xyzw"]),
                joint_pos={str(k): float(v) for k, v in cab["joint_pos"].items()},
            ),
            actuators=actuators,
        )
        cfg.scene.cabinet_frame = FrameTransformerCfg(
            prim_path=str(cab["frame_source_prim"]),
            debug_vis=False,
            target_frames=[
                FrameTransformerCfg.FrameCfg(
                    prim_path=str(cab["handle_prim"]),
                    name="drawer_handle_top",
                    offset=OffsetCfg(
                        pos=tuple(float(v) for v in cab["handle_offset_pos"]),
                        rot=tuple(float(v) for v in cab["handle_offset_quat_xyzw"]),
                    ),
                )
            ],
        )
    configure_lidar(cfg.scene)


# ---- scene adapter (reset, state, setup check) ----------------------------------------------------
def _np(value: Any) -> np.ndarray:
    if hasattr(value, "torch") and not callable(value.torch):
        value = value.torch
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


def _first_frame(value: Any, width: int) -> np.ndarray:
    arr = _np(value).astype(float)
    if arr.ndim == 3 and arr.shape[1] == 1:
        arr = arr[:, 0, :]
    return arr.reshape(arr.shape[0], width)


def heading_handle_pose(
    handle_pos_world: np.ndarray,
    handle_quat_world: np.ndarray,
    rot_yaw: np.ndarray,
    origin: np.ndarray,
    yaw_quat: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert world handle poses to the whole-body heading frame (position, xyzw quaternion)."""
    n = handle_pos_world.shape[0]
    pos_h = np.einsum("nji,nj->ni", rot_yaw, handle_pos_world - origin)
    quat_h = np.empty((n, 4), dtype=float)
    for i in range(n):
        quat_h[i] = quat_mul(quat_inv(yaw_quat[i]), handle_quat_world[i])
    return pos_h, quat_h


class DrawerSceneAdapter:
    """Owns the drawer cabinet asset, handle frame reads, resets and setup checks for one RealSkillEnv."""

    def __init__(self, env: Any):
        self.env = env
        self.raw = env.raw_env
        self.num_envs = int(env.num_envs)
        self.device = env.device
        self.torch = env.torch
        self.cfg = load_config()
        self.scene = self.raw.scene
        self.cabinet = self.scene["cabinet"]
        self.cabinet_frame = self.scene["cabinet_frame"]
        cab = self.cfg["cabinet"]
        self.joint_name = str(cab["drawer_joint"])
        joint_ids, names = self.cabinet.find_joints([self.joint_name], preserve_order=True)
        if list(names) != [self.joint_name]:
            raise RuntimeError(f"drawer joint order {list(names)} != [{self.joint_name}]")
        self.joint_id = int(joint_ids[0])
        self.all_joint_names = [str(n) for n in cab["joint_names"]]
        all_ids, all_names = self.cabinet.find_joints(self.all_joint_names, preserve_order=True)
        if list(all_names) != self.all_joint_names:
            raise RuntimeError(f"cabinet joint order {list(all_names)} != {self.all_joint_names}")
        self.all_joint_ids = [int(i) for i in all_ids]
        self.closed_joint_pos = np.array([float(cab["joint_pos"][n]) for n in self.all_joint_names], dtype=np.float32)
        self.cabinet_pos = np.asarray(cab["pos_env"], dtype=np.float32)
        self.cabinet_quat = np.asarray(cab["quat_xyzw"], dtype=np.float32)
        self.lower, self.upper = self._read_limits()
        self._last_state: dict[str, np.ndarray] | None = None

    def _read_limits(self) -> tuple[float, float]:
        limits = np.asarray(_np(self.cabinet.data.joint_pos_limits), dtype=float)
        if limits.ndim == 3:
            limits = limits[0]
        if limits.shape[0] != len(self.all_joint_names):
            raise RuntimeError(
                f"joint_pos_limits has {limits.shape[0]} joints, expected {len(self.all_joint_names)}"
            )
        row = limits[self.joint_id]
        return float(row[0]), float(row[1])

    def reset(self, env_origins: Any) -> None:
        torch = self.torch
        origins = np.asarray(_np(env_origins), dtype=np.float32).reshape(self.num_envs, 3)
        ids = torch.arange(self.num_envs, dtype=torch.long, device=self.device)
        pose = np.zeros((self.num_envs, 7), dtype=np.float32)
        pose[:, :3] = origins + self.cabinet_pos[None, :]
        pose[:, 3:7] = self.cabinet_quat[None, :]
        pose_t = torch.as_tensor(pose, dtype=torch.float32, device=self.device)
        self.cabinet.write_root_pose_to_sim_index(root_pose=pose_t, env_ids=ids)
        self.cabinet.write_root_velocity_to_sim_index(
            root_velocity=torch.zeros((self.num_envs, 6), dtype=torch.float32, device=self.device),
            env_ids=ids,
        )
        joint_pos = np.tile(self.closed_joint_pos[None, :], (self.num_envs, 1))
        joint_t = torch.as_tensor(joint_pos, dtype=torch.float32, device=self.device)
        self.cabinet.write_joint_position_to_sim_index(position=joint_t, env_ids=ids)
        self.cabinet.write_joint_velocity_to_sim_index(
            velocity=torch.zeros_like(joint_t), env_ids=ids
        )
        self.cabinet.set_joint_position_target_index(target=joint_t, env_ids=ids)

    def _heading_frame(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        _root_pos, _root_quat, yaw_q, rot_yaw, origin = self.raw._heading_frame()
        yaw_np = _np(yaw_q).astype(float).reshape(self.num_envs, 4)
        for i in range(self.num_envs):
            yaw_np[i] = quat_normalize(yaw_np[i])
        return np.asarray(_np(rot_yaw), dtype=float), np.asarray(_np(origin), dtype=float), yaw_np

    def state_fields(self) -> dict[str, np.ndarray]:
        n = self.num_envs
        jp = _np(self.cabinet.data.joint_pos).astype(float)
        if jp.ndim == 1:
            jp = jp[None, :]
        jv = _np(self.cabinet.data.joint_vel).astype(float)
        if jv.ndim == 1:
            jv = jv[None, :]
        q = jp[:, self.joint_id]
        v = jv[:, self.joint_id]
        handle_pos_w = _first_frame(self.cabinet_frame.data.target_pos_w, 3)
        handle_quat_w = _first_frame(self.cabinet_frame.data.target_quat_w, 4)
        for i in range(n):
            handle_quat_w[i] = quat_normalize(handle_quat_w[i])
        cab_pos_w = _np(self.cabinet.data.root_pos_w).astype(float).reshape(n, 3)
        cab_quat_w = _np(self.cabinet.data.root_quat_w).astype(float).reshape(n, 4)
        rot_yaw, origin, yaw_q = self._heading_frame()
        pos_h, quat_h = heading_handle_pose(handle_pos_w, handle_quat_w, rot_yaw, origin, yaw_q)
        out = {
            "drawer_joint_pos": q.astype(float),
            "drawer_joint_vel": v.astype(float),
            "drawer_joint_lower": np.full(n, self.lower, dtype=float),
            "drawer_joint_upper": np.full(n, self.upper, dtype=float),
            "handle_pos": pos_h,
            "handle_quat": quat_h,
            "handle_pos_world": handle_pos_w,
            "handle_quat_world": handle_quat_w,
            "cabinet_pos_world": cab_pos_w,
            "cabinet_quat_world": cab_quat_w,
        }
        self._last_state = out
        return out

    def per_env_fields(self, i: int) -> dict[str, Any]:
        st = self._last_state if self._last_state is not None else self.state_fields()
        return {
            "drawer_joint_pos": np.asarray([st["drawer_joint_pos"][i]], dtype=float),
            "drawer_joint_vel": np.asarray([st["drawer_joint_vel"][i]], dtype=float),
            "drawer_joint_lower": float(st["drawer_joint_lower"][i]),
            "drawer_joint_upper": float(st["drawer_joint_upper"][i]),
            "handle_pos": np.asarray(st["handle_pos"][i], dtype=float).copy(),
            "handle_quat": np.asarray(st["handle_quat"][i], dtype=float).copy(),
            "handle_pos_world": np.asarray(st["handle_pos_world"][i], dtype=float).copy(),
            "handle_quat_world": np.asarray(st["handle_quat_world"][i], dtype=float).copy(),
            "cabinet_pos_world": np.asarray(st["cabinet_pos_world"][i], dtype=float).copy(),
            "cabinet_quat_world": np.asarray(st["cabinet_quat_world"][i], dtype=float).copy(),
        }

    def setup_ok(self, tol_m: float) -> np.ndarray:
        st = self.state_fields()
        closed = st["drawer_joint_pos"] - st["drawer_joint_lower"]
        ok = np.abs(closed) <= float(tol_m)
        ok &= np.isfinite(st["handle_pos"]).all(axis=1)
        ok &= np.isfinite(st["handle_quat"]).all(axis=1)
        return ok


# ---- experts ---------------------------------------------------------------------------------------
@dataclass(frozen=True)
class DrawerCommand:
    hand_pos: np.ndarray
    hand_quat: np.ndarray
    gripper: float
    phase: str
    done: bool = False
    success: bool = False
    failure_tag: str | None = None
    attempts: int = 1
    base_lin_vel: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=float))
    base_yaw_rate: float = 0.0


def ee_frame_to_eef_link_quat(quat_ee_frame_xyzw: Any) -> np.ndarray:
    """Undo the Lab ee_frame offset: q_eef_link = q_ee_frame * inverse(EE_FRAME_ROT)."""
    return quat_normalize(quat_mul(quat_ee_frame_xyzw, quat_inv(EE_FRAME_ROT_XYZW)))


def heading_frame_transform(state: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Current heading frame (yaw quaternion, rotation, origin) recovered from the live handle pose."""
    pos_h = np.asarray(state["handle_pos"], dtype=float).reshape(3)
    quat_h = quat_normalize(state["handle_quat"])
    pos_w = np.asarray(state["handle_pos_world"], dtype=float).reshape(3)
    quat_w = quat_normalize(state["handle_quat_world"])
    q_yaw = quat_normalize(quat_mul(quat_w, quat_inv(quat_h)))
    rot_yaw = quat_to_matrix(q_yaw)
    origin = pos_w - rot_yaw @ pos_h
    return q_yaw, rot_yaw, origin


def world_to_heading_pose(
    pos_w: Any, quat_w: Any, state: Mapping[str, Any]
) -> tuple[np.ndarray, np.ndarray]:
    q_yaw, rot_yaw, origin = heading_frame_transform(state)
    pos_h = rot_yaw.T @ (np.asarray(pos_w, dtype=float).reshape(3) - origin)
    quat_h = quat_normalize(quat_mul(quat_inv(q_yaw), np.asarray(quat_w, dtype=float).reshape(4)))
    return pos_h, quat_h


def clearance_report(config: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """INFERRED CPU geometry: drawer front/handle vs Go2 head/trunk and ARX5 base over the start draws."""
    cfg = dict(config) if config is not None else load_config()
    col = cfg["collision"]
    script = cfg["script"]
    lay = cfg["layout"]
    drawer_range = float(col["drawer_range_m"])
    root_x_max = max(float(v) for v in lay["robot_x_range_m"])
    yaw_max = max(abs(float(v)) for v in lay["robot_yaw_range_rad"])
    robot_front_x = (
        root_x_max
        + float(col["robot_front_extent_x_m"]) * math.cos(yaw_max)
        + float(col["robot_front_half_width_m"]) * math.sin(yaw_max)
    )
    arm_front_x = root_x_max + float(col["arm_base_radius_m"])
    front_x_closed = float(col["cabinet_front_x_closed_m"])
    handle_x_closed = float(col["handle_x_closed_m"])
    handle_z = float(col["handle_z_m"])
    handle_half_z = float(col["handle_half_extent_z_m"])
    handle_half_x = float(col["handle_half_extent_x_m"])
    bottom_z = float(col["drawer_front_bottom_z_m"])
    top_z = float(col["drawer_front_top_z_m"])
    arm_mount = float(col["arm_mount_z_m"])
    arm_h = float(col["arm_base_height_m"])
    half_h = float(col["robot_trunk_half_height_m"])

    def _case(name: str, pull: float) -> dict[str, Any]:
        front_x = front_x_closed - pull
        handle_x_lo = handle_x_closed - pull - handle_half_x
        handle_x_hi = handle_x_closed - pull + handle_half_x
        handle_z_lo = handle_z - handle_half_z
        handle_z_hi = handle_z + handle_half_z
        by_height: dict[str, Any] = {}
        for label, body_h in (
            ("nominal", float(col["nominal_body_height_m"])),
            ("max", float(col["max_body_height_m"])),
        ):
            robot_top = body_h + half_h
            arm_z_lo = body_h + arm_mount
            arm_z_hi = arm_z_lo + arm_h
            robot_gap_x = front_x - robot_front_x
            robot_gap_z = bottom_z - robot_top
            arm_gap_x = front_x - arm_front_x
            arm_gap_z = bottom_z - arm_z_hi
            handle_robot_gap_x = handle_x_lo - robot_front_x
            handle_robot_gap_z = handle_z_lo - robot_top
            handle_arm_gap_x = handle_x_lo - arm_front_x
            handle_arm_gap_z = handle_z_lo - arm_z_hi
            by_height[label] = {
                "body_height_m": body_h,
                "robot_front_gap_x_m": robot_gap_x,
                "robot_head_top_gap_z_m": robot_gap_z,
                "robot_head_overlap_3d": bool(robot_gap_x < 0.0 and robot_gap_z < 0.0),
                "arm_base_gap_x_m": arm_gap_x,
                "arm_base_top_gap_z_m": arm_gap_z,
                "arm_base_overlap_3d": bool(arm_gap_x < 0.0 and arm_gap_z < 0.0),
                "handle_to_robot_gap_x_m": handle_robot_gap_x,
                "handle_to_robot_top_gap_z_m": handle_robot_gap_z,
                "handle_robot_overlap_3d": bool(handle_robot_gap_x < 0.0 and handle_robot_gap_z < 0.0),
                "handle_to_arm_gap_x_m": handle_arm_gap_x,
                "handle_to_arm_top_gap_z_m": handle_arm_gap_z,
                "handle_arm_overlap_3d": bool(handle_arm_gap_x < 0.0 and handle_arm_gap_z < 0.0),
                "drawer_front_x_m": front_x,
                "handle_x_band_m": [handle_x_lo, handle_x_hi],
                "handle_z_band_m": [handle_z_lo, handle_z_hi],
            }
        return {"case": name, "pull_m": pull, "by_body_height": by_height}

    target_pull = float(script["pull_target_fraction"]) * drawer_range
    cases = [
        _case("closed", 0.0),
        _case("script_target", target_pull),
        _case("max_pull", float(script["max_pull_m"])),
        _case("full_range", drawer_range),
    ]
    return {
        "label": "INFERRED (CPU geometry from robot spec + approximate cabinet dimensions; no cabinet USD locally)",
        "old_teacher_distance_m": {
            "robot_base_to_cabinet_center": float(col["cabinet_center_x_m"]),
            "robot_base_to_handle_closed": handle_x_closed,
            "note": "old Lab drawer env pinned base at x=0, cabinet at x=0.8; our layout jitters robot x by +/-"
                    f"{root_x_max} m and yaw by +/-{math.degrees(yaw_max):.1f} deg",
        },
        "robot_front_x_max_m": robot_front_x,
        "arm_base_front_x_max_m": arm_front_x,
        "cases": cases,
    }


def _scalar(value: Any) -> float:
    arr = np.asarray(value, dtype=float).reshape(-1)
    if arr.size != 1:
        raise ValueError(f"expected a scalar drawer joint value, got shape {np.asarray(value).shape}")
    return float(arr[0])


def _fraction(state: Mapping[str, Any], lower: Any, upper: Any) -> float:
    lo, hi = _scalar(lower), _scalar(upper)
    span = hi - lo
    if span <= 0.0:
        raise ValueError(f"drawer joint upper ({hi}) must be > lower ({lo})")
    return (_scalar(state["drawer_joint_pos"]) - lo) / span


class DrawerScriptExpert:
    """Reach the handle, close, pull along the drawer axis, hold the open threshold."""

    def __init__(self, layout: Mapping[str, Any], expert_cfg: Mapping[str, Any], params: Mapping[str, Any]):
        self.layout = dict(layout)
        self.cfg = dict(expert_cfg["script"])
        self.variant = str(expert_cfg.get("variant", "script"))
        self.grip_test = self.variant == "grip_test"
        self.control_dt_s = float(expert_cfg["control_dt_s"])
        self.open_threshold = float(params["open_threshold"])
        self.hold_time_s = float(params["hold_time_s"])
        self._started = False
        self.phase = "pregrasp"
        self.done = False
        self.success = False
        self.failure_tag: str | None = None
        self._hand_quat = np.array([0.0, 0.0, 0.0, 1.0])
        self._path_pos = np.zeros(3)
        self._prev_cmd = np.zeros(3)
        self._integral = np.zeros(3)
        self._phase_steps = 0
        self._close_count = 0
        self._hold_count = 0
        self._closed_pos_w = np.zeros(3)
        self._closed_quat_w = np.array([0.0, 0.0, 0.0, 1.0])
        self._axis_w = np.array([-1.0, 0.0, 0.0])
        self._pull_distance = 0.0
        self.attempts = 1
        self.object_slip_m: float | None = None
        self._last_hold_depth_m: float | None = None
        self._pull_stage = ""
        self._stage_steps = 0
        self._check_ref: np.ndarray | None = None
        self._creep_ref: np.ndarray | None = None
        self._slide_push_m = 0.0
        self._slip_ref: np.ndarray | None = None
        self._creep_regrips = 0
        self._creep_squeeze_left = 0
        self._hold_depth_possible_m = self._possible_hold_depth()
        self._check_result_pending = False

    def _possible_hold_depth(self) -> float:
        from policy.manipulation.skills.object_lift import grasp_chooser as chooser

        geo = chooser.load_robot_geometry()
        col = load_config()["collision"]
        front_gap = float(col["cabinet_front_x_closed_m"]) - float(col["handle_x_closed_m"])
        shift_front = front_gap - float(self.cfg["min_fingertip_to_front_m"]) - geo.tip_front_m
        shift_palm = (
            geo.palm_offset_m - float(self.cfg["hold_clearance_m"])
            - float(col["handle_half_extent_x_m"])
        )
        max_shift = max(0.0, min(shift_front, shift_palm))
        return float(geo.tip_front_m + max_shift)

    def diagnostics(self) -> dict[str, Any]:
        return {
            "hold_depth_m": None if self._last_hold_depth_m is None else float(self._last_hold_depth_m),
            "hold_depth_possible_m": float(self._hold_depth_possible_m),
            "object_slip_m": None if self.object_slip_m is None else float(self.object_slip_m),
            "retries": int(max(0, self.attempts - 1)),
            "fail_reason": self.failure_tag if self.done and not self.success else None,
        }

    def _fail(self, tag: str) -> None:
        self.done = True
        self.success = False
        self.failure_tag = tag

    def reset(self, state: Mapping[str, Any]) -> None:
        cfg = self.cfg
        ee_pos = np.asarray(state["ee_pos"], dtype=float).reshape(3)
        self._closed_pos_w = np.asarray(state["handle_pos_world"], dtype=float).reshape(3).copy()
        self._closed_quat_w = quat_normalize(state["handle_quat_world"])
        axis_local = np.asarray(cfg["drawer_axis_in_handle_frame"], dtype=float)
        axis_local = axis_local / np.linalg.norm(axis_local)
        axis_w = quat_to_matrix(self._closed_quat_w) @ axis_local
        self._axis_w = axis_w / np.linalg.norm(axis_w)
        self._pull_distance = 0.0
        self._path_pos = ee_pos.copy()
        self._prev_cmd = ee_pos.copy()
        self._integral = np.zeros(3)
        self.phase = "pregrasp"
        self.done = False
        self.success = False
        self.failure_tag = None
        self._phase_steps = 0
        self._close_count = 0
        self._hold_count = 0
        self._started = True
        self.attempts = 1
        self.object_slip_m = None
        self._last_hold_depth_m = None
        self._pull_stage = ""
        self._stage_steps = 0
        self._check_ref = None
        self._creep_ref = None
        self._slip_ref = None
        self._creep_regrips = 0
        self._creep_squeeze_left = 0

    def _hand_rot(self, state: Mapping[str, Any]) -> np.ndarray:
        quat = state.get("ee_quat")
        if quat is None:
            handle_quat = quat_normalize(state["handle_quat"])
            quat = quat_normalize(
                quat_mul(handle_quat, self.cfg["hand_quat_in_handle_frame_xyzw"])
            )
        return quat_to_matrix(quat_normalize(quat))

    def _measure_depth(self, state: Mapping[str, Any], ee_pos: np.ndarray) -> float:
        from policy.manipulation.skills.object_lift import grasp_chooser

        handle_pos = np.asarray(state["handle_pos"], dtype=float).reshape(3)
        handle_quat = quat_normalize(state["handle_quat"])
        bar_axis = quat_to_matrix(handle_quat)[:, 0]
        return float(grasp_chooser.hold_depth(
            self._hand_rot(state), ee_pos, handle_pos, 0.0, np.zeros(3), "cylinder",
            grasp_chooser.load_robot_geometry(), object_axis=bar_axis,
        ))

    def _current_relative(self, state: Mapping[str, Any], ee_pos: np.ndarray) -> np.ndarray:
        """Handle position between the fingers from the same-step measured poses."""
        from policy.manipulation.skills.object_lift import grasp_chooser

        return grasp_chooser.position_between_fingers(
            self._hand_rot(state), ee_pos, np.asarray(state["handle_pos"], dtype=float).reshape(3),
            state.get("gripper_pos"),
        )

    def _begin_retry(self, ee_pos: np.ndarray) -> None:
        self.attempts += 1
        self.object_slip_m = None
        self.phase = "pregrasp"
        self._phase_steps = 0
        self._pull_stage = ""
        self._stage_steps = 0
        self._check_ref = None
        self._creep_ref = None
        self._slip_ref = None
        self._creep_regrips = 0
        self._creep_squeeze_left = 0
        self._hold_count = 0
        self._pull_distance = 0.0
        self._path_pos = ee_pos.copy()
        self._prev_cmd = ee_pos.copy()
        self._integral = np.zeros(3)

    def _live_targets(self, state: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        cfg = self.cfg
        handle_pos = np.asarray(state["handle_pos"], dtype=float).reshape(3)
        handle_quat = quat_normalize(state["handle_quat"])
        h = quat_to_matrix(handle_quat)
        axis = np.asarray(cfg["drawer_axis_in_handle_frame"], dtype=float)
        axis = axis / np.linalg.norm(axis)
        outward = h @ axis
        outward = outward / np.linalg.norm(outward)
        hand_quat = quat_normalize(quat_mul(handle_quat, cfg["hand_quat_in_handle_frame_xyzw"]))
        grasp_offset = np.asarray(cfg["grasp_offset_in_handle_frame_m"], dtype=float).reshape(3)
        grasp = handle_pos + h @ grasp_offset
        pregrasp = grasp + outward * float(cfg["approach_offset_m"])
        return pregrasp, grasp, outward, hand_quat

    def _pull_target(self, state: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        cfg = self.cfg
        offset_world = quat_to_matrix(self._closed_quat_w) @ np.asarray(
            cfg["grasp_offset_in_handle_frame_m"], dtype=float
        ).reshape(3)
        pos_w = self._closed_pos_w + offset_world + self._axis_w * self._pull_distance
        quat_w = quat_normalize(quat_mul(self._closed_quat_w, cfg["hand_quat_in_handle_frame_xyzw"]))
        return world_to_heading_pose(pos_w, quat_w, state)

    def _refresh_closed_handle_world(self, state: Mapping[str, Any]) -> None:
        cfg = self.cfg
        self._closed_pos_w = np.asarray(state["handle_pos_world"], dtype=float).reshape(3).copy()
        self._closed_quat_w = quat_normalize(state["handle_quat_world"])
        axis_local = np.asarray(cfg["drawer_axis_in_handle_frame"], dtype=float)
        axis_local = axis_local / np.linalg.norm(axis_local)
        axis_w = quat_to_matrix(self._closed_quat_w) @ axis_local
        self._axis_w = axis_w / np.linalg.norm(axis_w)

    def _advance(self, goal: np.ndarray, speed: float, dt: float) -> None:
        delta = goal - self._path_pos
        dist = float(np.linalg.norm(delta))
        step = float(speed) * float(dt)
        if dist <= step or dist < 1e-12:
            self._path_pos = goal.copy()
        else:
            self._path_pos = self._path_pos + delta * (step / dist)

    def _creep_update(
        self, rel: np.ndarray, gripper: float,
    ) -> tuple[float, bool]:
        """Watch handle slip while pulling or holding; re-squeeze once (or fail in grip_test)."""
        cfg = self.cfg
        if self._creep_ref is None:
            return gripper, False
        if self._slip_ref is not None:
            total = float(np.linalg.norm(rel - self._slip_ref))
            self.object_slip_m = max(0.0 if self.object_slip_m is None else self.object_slip_m, total)
        if self._creep_squeeze_left > 0:
            self._creep_squeeze_left -= 1
            if self._creep_squeeze_left == 0:
                self._creep_ref = rel.copy()
            return -1.0, False
        err = float(np.linalg.norm(rel - self._creep_ref))
        self.object_slip_m = max(0.0 if self.object_slip_m is None else self.object_slip_m, err)
        limit = float(cfg["hold_check_slip_max_m"]) if self.grip_test else float(cfg["creep_slip_max_m"])
        if err <= limit:
            return gripper, False
        if self.grip_test:
            self._fail("slip")
            return gripper, True
        if self._creep_regrips >= int(cfg["creep_regrips"]):
            self._fail("creep")
            return gripper, True
        self._creep_regrips += 1
        self._creep_squeeze_left = max(1, round(float(cfg["creep_squeeze_s"]) / self.control_dt_s))
        return -1.0, False

    def _command_pos(self, ee_pos: np.ndarray, dt: float, state: Mapping[str, Any]) -> np.ndarray:
        cfg = self.cfg
        err = self._path_pos - ee_pos
        self._integral = self._integral + err * float(dt) * float(cfg["integral_gain_per_s"])
        if self.phase in ("pull", "hold"):
            # The held handle only moves along its rail: correcting sideways would drag the fingers along the bar.
            start, _ = world_to_heading_pose(self._closed_pos_w, self._closed_quat_w, state)
            end, _ = world_to_heading_pose(self._closed_pos_w + self._axis_w, self._closed_quat_w, state)
            axis = (end - start) / np.linalg.norm(end - start)
            self._integral = axis * float(axis @ self._integral)
        slide_push = np.zeros(3)
        if self.phase in ("pull", "hold") and self._slip_ref is not None:
            # The arm leans to one side while pulling; push back along the bar as soon as the hand slides on it.
            slide = float(self._current_relative(state, ee_pos)[2] - self._slip_ref[2])
            limit = float(cfg["slide_push_max_m"])
            self._slide_push_m = float(np.clip(
                self._slide_push_m + float(cfg["slide_push_gain_per_s"]) * slide * float(dt), -limit, limit))
            slide_push = self._hand_rot(state)[:, 2] * self._slide_push_m
        else:
            self._slide_push_m = 0.0
        norm = float(np.linalg.norm(self._integral))
        max_integral = float(cfg["max_integral_m"])
        if norm > max_integral and norm > 1e-12:
            self._integral = self._integral * (max_integral / norm)
        raw = self._path_pos + self._integral + slide_push
        delta = raw - self._prev_cmd
        dist = float(np.linalg.norm(delta))
        max_step = float(cfg["max_path_step_m"])
        if dist > max_step and dist > 1e-12:
            delta = delta * (max_step / dist)
        self._prev_cmd = self._prev_cmd + delta
        return self._prev_cmd.copy()

    def step(self, state: Mapping[str, Any]) -> DrawerCommand:
        if not self._started:
            self.reset(state)
        cfg = self.cfg
        dt = self.control_dt_s
        ee_pos = np.asarray(state["ee_pos"], dtype=float).reshape(3)
        fraction = _fraction(state, state["drawer_joint_lower"], state["drawer_joint_upper"])
        tol = float(cfg["waypoint_tolerance_m"])
        gripper = 1.0
        cmd_quat = self._hand_quat.copy()
        base_lin_vel = np.zeros(2)
        if self.phase in ("pregrasp", "approach", "close"):
            live_pregrasp, live_grasp, _outward, live_quat = self._live_targets(state)
        if not self.done:
            self._phase_steps += 1
            if self._phase_steps > int(cfg["max_phase_steps"]):
                self._fail("reach" if self.phase in ("pregrasp", "approach") else
                           "grasp" if self.phase == "close" else "lift")
            if self.phase == "pregrasp":
                self._advance(live_pregrasp, float(cfg["approach_speed_m_s"]), dt)
                cmd_quat = live_quat
                if (np.linalg.norm(self._path_pos - live_pregrasp) <= 1e-9
                        and np.linalg.norm(ee_pos - live_pregrasp) <= tol):
                    self.phase = "approach"
                    self._phase_steps = 0
            elif self.phase == "approach":
                self._advance(live_grasp, float(cfg["approach_speed_m_s"]), dt)
                cmd_quat = live_quat
                if (np.linalg.norm(self._path_pos - live_grasp) <= 1e-9
                        and np.linalg.norm(ee_pos - live_grasp) <= tol):
                    self.phase = "close"
                    self._phase_steps = 0
                    self._close_count = 0
            elif self.phase == "close":
                self._path_pos = live_grasp.copy()
                cmd_quat = live_quat
                gripper = -1.0
                self._close_count += 1
                if self._close_count >= int(cfg["close_steps"]):
                    self.phase = "pull"
                    self._phase_steps = 0
                    self._refresh_closed_handle_world(state)
                    self._pull_distance = 0.0
                    self._pull_stage = "settle"
                    self._stage_steps = 0
                    self._check_ref = None
                    self._creep_ref = None
                    self._creep_regrips = 0
                    self._creep_squeeze_left = 0
                    self._hold_count = 0
            elif self.phase == "pull":
                gripper = -1.0
                pull_pos, pull_quat = self._pull_target(state)
                self._path_pos = pull_pos
                cmd_quat = pull_quat
                rel = self._current_relative(state, ee_pos)
                if not self._pull_stage:
                    self._pull_stage = "pull"
                # Settle, short test pull, wait: confirm the handle is still held before the full pull.
                if self._pull_stage == "settle":
                    self._stage_steps += 1
                    if self._stage_steps >= max(1, round(float(cfg["hold_check_settle_s"]) / dt)):
                        self._check_ref = rel.copy()
                        self._pull_stage = "check_pull"
                        self._stage_steps = 0
                        self._pull_distance = 0.0
                elif self._pull_stage == "check_pull":
                    self._pull_distance = min(
                        float(cfg["hold_check_pull_m"]),
                        self._pull_distance + float(cfg["pull_speed_m_s"]) * dt,
                    )
                    self._path_pos = self._pull_target(state)[0]
                    if self._pull_distance >= float(cfg["hold_check_pull_m"]) - 1e-12:
                        self._pull_stage = "check_wait"
                        self._stage_steps = 0
                elif self._pull_stage == "check_wait":
                    self._path_pos = self._pull_target(state)[0]
                    self._stage_steps += 1
                    if self._stage_steps >= max(1, round(float(cfg["hold_check_wait_s"]) / dt)):
                        slip = (
                            float(np.linalg.norm(rel - self._check_ref))
                            if self._check_ref is not None else float("inf")
                        )
                        self.object_slip_m = max(0.0 if self.object_slip_m is None else self.object_slip_m, slip)
                        self._last_hold_depth_m = self._measure_depth(state, ee_pos)
                        if slip <= float(cfg["hold_check_slip_max_m"]):
                            self._creep_ref = rel.copy()
                            self._slip_ref = rel.copy()
                            self._pull_stage = "pull"
                            self._stage_steps = 0
                        elif self.attempts <= int(cfg["retry_limit"]):
                            self._begin_retry(ee_pos)
                            gripper = 1.0
                        else:
                            self._fail("slip")
                elif self._pull_stage == "pull" and not self.done:
                    squeezing = self._creep_squeeze_left > 0
                    if not squeezing:
                        if (not self.grip_test
                                and float(ee_pos[0]) < float(cfg["back_up_hand_x_m"])
                                - float(cfg["back_up_stop_margin_m"])):
                            # The arm cannot pull further once the hand is at the chest, so the body backs away.
                            base_lin_vel[0] = -float(cfg["back_up_speed_m_s"])
                        at_end = self._pull_distance >= float(cfg["max_pull_m"]) - 1e-9
                        if fraction >= (self.open_threshold if at_end
                                        else float(cfg["pull_target_fraction"])) - 1e-9:
                            self.phase = "hold"
                            self._phase_steps = 0
                        elif not at_end:  # at the end the hand gets until max_phase_steps to catch up
                            self._pull_distance += float(cfg["pull_speed_m_s"]) * dt
                    gripper, _ = self._creep_update(rel, gripper)
            elif self.phase == "hold":
                gripper = -1.0
                pull_pos, pull_quat = self._pull_target(state)
                self._path_pos = pull_pos
                cmd_quat = pull_quat
                rel = self._current_relative(state, ee_pos)
                gripper, _ = self._creep_update(rel, gripper)
                if (not self.done and fraction < self.open_threshold - 1e-9
                        and self._pull_distance < float(cfg["max_pull_m"]) - 1e-9):
                    # Drawer slipped back while still held: resume pulling instead of timing out.
                    self.phase = "pull"
                    self._pull_stage = "pull"
                    self._phase_steps = 0
            elif not self.done:
                self._fail("lift")
            if not self.done and self.phase in ("pull", "hold"):
                # Same rule as the success test: open far enough for one unbroken second, also while pulling.
                self._hold_count = self._hold_count + 1 if fraction >= self.open_threshold - 1e-9 else 0
                if self._hold_count >= math.ceil((self.hold_time_s + float(cfg["hold_margin_s"])) / dt) + 2:
                    self.done = True
                    self.success = True
                    self.failure_tag = None
        elif self.phase in ("pull", "hold"):
            pull_pos, pull_quat = self._pull_target(state)
            self._path_pos = pull_pos
            cmd_quat = pull_quat
        if self.phase in ("close", "pull", "hold"):
            gripper = -1.0
        cmd_pos = self._command_pos(ee_pos, dt, state)
        self._hand_quat = quat_normalize(cmd_quat)
        return DrawerCommand(
            hand_pos=cmd_pos,
            hand_quat=self._hand_quat.copy(),
            gripper=gripper,
            phase=self.phase if not self.done else ("done" if self.success else "failed"),
            done=self.done,
            success=self.success,
            failure_tag=self.failure_tag,
            base_lin_vel=base_lin_vel,
        )


def _load_teacher_path(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        required = ("hand_pos_in_handle", "hand_quat_in_handle", "gripper", "control_dt_s")
        missing = [key for key in required if key not in data]
        if missing:
            raise ValueError(f"{path}: missing keys {missing}")
        pos = np.array(data["hand_pos_in_handle"], dtype=float, copy=True)
        quat = np.array(data["hand_quat_in_handle"], dtype=float, copy=True)
        grip = np.array(data["gripper"], dtype=float, copy=True).reshape(-1)
        dt = float(np.asarray(data["control_dt_s"]).reshape(-1)[0])
    if pos.ndim != 2 or pos.shape[1] != 3 or pos.shape[0] < 2:
        raise ValueError(f"{path}: hand_pos_in_handle must be (T,3) with T>=2, got {pos.shape}")
    if quat.shape != (pos.shape[0], 4):
        raise ValueError(f"{path}: hand_quat_in_handle must be ({pos.shape[0]},4), got {quat.shape}")
    if grip.shape[0] != pos.shape[0]:
        raise ValueError(f"{path}: gripper length {grip.shape[0]} != {pos.shape[0]}")
    if not (math.isfinite(dt) and dt > 0.0):
        raise ValueError(f"{path}: control_dt_s must be > 0, got {dt}")
    for i in range(quat.shape[0]):
        quat[i] = quat_normalize(quat[i])
    max_step = validate_hand_path_steps(pos, max_step_m=float(load_config()["teacher_path"]["max_step_m"]))
    return {"hand_pos_in_handle": pos, "hand_quat_in_handle": quat, "gripper": grip,
            "control_dt_s": dt, "max_step_m": max_step}


def validate_hand_path_steps(hand_pos: Any, *, max_step_m: float = 0.05) -> float:
    """Largest consecutive hand step; raise if it exceeds the threshold (reset jump)."""
    pos = np.asarray(hand_pos, dtype=float).reshape(-1, 3)
    if pos.shape[0] < 2:
        return 0.0
    steps = np.linalg.norm(np.diff(pos, axis=0), axis=1)
    largest = float(steps.max())
    if not math.isfinite(largest):
        raise ValueError("hand path contains non-finite positions")
    if largest > float(max_step_m):
        raise ValueError(f"hand path step {largest:.4f} m exceeds {float(max_step_m):.4f} m")
    return largest


class DrawerTeacherPathExpert:
    """Follow the old teacher's recorded hand path, anchored to the closed handle world pose."""

    def __init__(self, layout: Mapping[str, Any], expert_cfg: Mapping[str, Any], params: Mapping[str, Any],
                 path: Path):
        self.layout = dict(layout)
        self.cfg = dict(expert_cfg["teacher_path"])
        self.control_dt_s = float(expert_cfg["control_dt_s"])
        self.open_threshold = float(params["open_threshold"])
        self.hold_time_s = float(params["hold_time_s"])
        self.path = _load_teacher_path(path)
        self._world_pos = np.zeros((0, 3))
        self._world_quat = np.zeros((0, 4))
        self._gripper = np.zeros((0,))
        self._started = False
        self._elapsed = 0.0
        self._end_elapsed: float | None = None
        self._hold_count = 0
        self._phase_steps = 0

    def reset(self, state: Mapping[str, Any]) -> None:
        anchor_pos = np.asarray(state["handle_pos_world"], dtype=float).reshape(3)
        anchor_quat = quat_normalize(state["handle_quat_world"])
        rot = quat_to_matrix(anchor_quat)
        rel_pos = self.path["hand_pos_in_handle"]
        rel_quat = self.path["hand_quat_in_handle"]
        self._world_pos = anchor_pos[None, :] + rel_pos @ rot.T
        self._world_quat = np.stack([quat_normalize(quat_mul(anchor_quat, q)) for q in rel_quat], axis=0)
        self._gripper = self.path["gripper"].copy()
        self._dt_path = float(self.path["control_dt_s"])
        self._elapsed = 0.0
        self._end_elapsed = None
        self._hold_count = 0
        self._phase_steps = 0
        self._started = True
        self.done = False
        self.success = False
        self.failure_tag = None

    def diagnostics(self) -> dict[str, Any]:
        return {
            "hold_depth_m": None,
            "hold_depth_possible_m": None,
            "object_slip_m": None,
            "retries": 0,
            "fail_reason": self.failure_tag if self.done and not self.success else None,
        }

    def step(self, state: Mapping[str, Any]) -> DrawerCommand:
        if not self._started:
            self.reset(state)
        dt = self.control_dt_s
        fraction = _fraction(state, state["drawer_joint_lower"], state["drawer_joint_upper"])
        if fraction >= self.open_threshold - 1e-9:
            self._hold_count += 1
        else:
            self._hold_count = 0
        need = math.ceil((self.hold_time_s + float(self.cfg["hold_margin_s"])) / dt) + 2
        self._phase_steps += 1
        if not self.done and self._hold_count >= need:
            self.done = True
            self.success = True
            self.failure_tag = None
        idx = min(len(self._gripper) - 1, int(self._elapsed / self._dt_path + 1e-9))
        if not self.done and idx >= len(self._gripper) - 1:
            if self._end_elapsed is None:
                self._end_elapsed = self._elapsed
            elif self._elapsed - self._end_elapsed >= self.hold_time_s + float(self.cfg["hold_margin_s"]):
                self.done = True
                self.success = False
                self.failure_tag = "lift"
        if not self.done and self._phase_steps > int(self.cfg["max_phase_steps"]):
            self.done = True
            self.success = False
            self.failure_tag = "lift"
        pos, quat = world_to_heading_pose(self._world_pos[idx], self._world_quat[idx], state)
        gripper = 1.0 if float(self._gripper[idx]) >= 0.0 else -1.0
        self._elapsed += dt
        return DrawerCommand(
            hand_pos=pos,
            hand_quat=quat,
            gripper=gripper,
            phase="done" if self.done and self.success else ("failed" if self.done else "follow"),
            done=self.done,
            success=self.success,
            failure_tag=self.failure_tag,
        )


# ---- variant plumbing ------------------------------------------------------------------------------
def variant_names() -> list[str]:
    return list(VARIANT_NAMES)


def _norm_variant(variant: str) -> str:
    name = str(variant or "").strip()
    if name in ("", "default"):
        return "script"
    if name not in VARIANT_NAMES:
        raise ValueError(f"unknown drawer variant {variant!r}; known: {list(VARIANT_NAMES)}")
    return name


def teacher_path_location(args: Any = None) -> Path:
    cfg = load_config()["teacher_path"]
    override = str(os.environ.get(str(cfg["path_env_var"]), "") or "").strip()
    if override:
        return Path(override)
    return data_root(args) / str(cfg["default_file"])


def variant_unavailable(variant: str, args: Any = None) -> str:
    try:
        name = _norm_variant(variant)
    except ValueError as exc:
        return str(exc)
    if name in ("script", "grip_test"):
        return ""
    path = teacher_path_location(args)
    if not path.is_file():
        return (
            f"teacher hand path not found: {path} "
            "(record it with drawer_teacher_path.py from the old teacher checkpoint)"
        )
    try:
        _load_teacher_path(path)
    except Exception as exc:  # noqa: BLE001 - unreadable recording is reported, not fatal
        return f"teacher hand path {path} is not usable: {type(exc).__name__}: {exc}"
    return ""


def load_variant_config(variant: str = "script", path: str | Path | None = None) -> dict[str, Any]:
    name = _norm_variant(variant)
    cfg = load_config(path)
    script = dict(cfg["script"])
    if name == "grip_test":
        script["grip_test"] = True
    return {
        "variant": name,
        "control_dt_s": float(cfg["control_dt_s"]),
        "expert_every_k": int(cfg["expert_every_k"]),
        "record_every_k": int(cfg["record_every_k"]),
        "script": script,
        "teacher_path": dict(cfg["teacher_path"]),
    }


def make_experts(
    layouts: Sequence[Mapping[str, Any]],
    expert_cfg: Mapping[str, Any],
    params: Mapping[str, Any],
    nominal_height: float = 0.38,
) -> list[Any]:
    del nominal_height
    name = _norm_variant(str(expert_cfg.get("variant", "script")))
    if name == "teacher_path":
        path = teacher_path_location()
        unavailable = variant_unavailable(name, None)
        if unavailable:
            raise RuntimeError(unavailable)
        return [
            DrawerTeacherPathExpert(lay, expert_cfg, params, path)
            for lay in layouts
        ]
    return [DrawerScriptExpert(lay, expert_cfg, params) for lay in layouts]


@dataclass(frozen=True)
class DrawerPredicateResult:
    strict_success: bool
    reason: str
    reached_75: bool = False
    max_fraction: float = 0.0
    not_dropped: bool = True
    not_fallen: bool = True
    result: Any = None


def drawer_predicate(traj: Mapping[str, Any], params: Mapping[str, Any]) -> DrawerPredicateResult:
    from policy.manipulation.skills.articulated_open.success import articulated_open_success

    res = articulated_open_success(traj, params, task=TASK)
    return DrawerPredicateResult(
        strict_success=bool(res.success),
        reason=str(res.reason),
        reached_75=bool(res.reached_75),
        max_fraction=float(res.max_fraction),
        result=res,
    )


def predicate_and_params():
    from policy.manipulation.skills.articulated_open.success import load_strict_success

    return drawer_predicate, load_strict_success


__all__ = [
    "CONFIG_PATH",
    "DrawerCommand",
    "DrawerPredicateResult",
    "DrawerSceneAdapter",
    "DrawerScriptExpert",
    "DrawerTeacherPathExpert",
    "VARIANT_NAMES",
    "configure_lidar",
    "clearance_report",
    "configure_scene",
    "drawer_predicate",
    "ee_frame_to_eef_link_quat",
    "env_local_layout",
    "heading_frame_transform",
    "heading_handle_pose",
    "layout_cell",
    "lidar_mode",
    "lidar_target_list",
    "lidar_status_path",
    "load_config",
    "load_variant_config",
    "make_experts",
    "matrix_to_quat",
    "predicate_and_params",
    "quat_from_yaw",
    "quat_inv",
    "quat_mul",
    "quat_normalize",
    "quat_rotate",
    "quat_to_matrix",
    "sample_layout",
    "teacher_path_location",
    "variant_names",
    "variant_unavailable",
    "validate_hand_path_steps",
    "world_to_heading_pose",
    "write_lidar_status",
]
