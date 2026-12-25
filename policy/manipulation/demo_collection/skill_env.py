"""Real simulator environment adapter for floor_pick / counter_pick demos (whole-body play env).

Heavy modules (torch, isaaclab, h5py) are imported inside functions/methods so this module stays
importable on a CPU-only host. Simulator paths are UNTESTED IN SIMULATOR; the CPU tests cover the
pure helpers and use fakes that mimic the Lab 3.0 ProxyArray/tensor return types.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from common.cerberus_description.go2_arx5_spec import (
    ARX5_ARM_JOINTS,
    GO2_ARX5_TCP_PRIM_REL_PATH,
    GRIPPER_CLOSED_M,
    GRIPPER_JOINT_NAMES,
    GRIPPER_OPEN_M,
)
from policy.manipulation.demo_collection import scenes
from policy.manipulation.go2_arx5_stack import layout

REPO_ROOT = Path(__file__).resolve().parents[3]
ENV_CONFIG_PATH = Path(__file__).with_name("skill_env.yaml")
BODY_TEST_CONFIG = REPO_ROOT / "policy/locomotion/eval/configs/body_test.yaml"
CAMERA_CONFIG_PATH = REPO_ROOT / "policy/manipulation/skills/policy_camera.yaml"
LOOK_POSE_KEY = {"floor_pick": "floor_pick", "counter_pick": "counter_pick"}
LOOK_POSE_FALLBACK = {"floor_pick": "floor_pick", "counter_pick": "pick"}


def load_env_config() -> dict[str, Any]:
    data = yaml.safe_load(ENV_CONFIG_PATH.read_text(encoding="utf-8")) or {}
    if not isinstance(data, Mapping):
        raise ValueError(f"{ENV_CONFIG_PATH}: env config must be a mapping")
    return dict(data)


def load_tilt_threshold_deg() -> float:
    """The fall tilt threshold used by body_test (tilt above this counts as fallen)."""
    data = yaml.safe_load(BODY_TEST_CONFIG.read_text(encoding="utf-8")) or {}
    return float(data["fall_thresholds"]["tilt_deg"])


def look_pose_joints(skill: str) -> list[float]:
    data = yaml.safe_load(CAMERA_CONFIG_PATH.read_text(encoding="utf-8")) or {}
    poses = data.get("look_poses") or {}
    key = LOOK_POSE_KEY[skill]
    if key not in poses:
        key = LOOK_POSE_FALLBACK[skill]
    if key not in poses:
        raise KeyError(f"policy_camera.yaml has no look pose for {skill!r}")
    values = [float(v) for v in poses[key]]
    if len(values) != len(ARX5_ARM_JOINTS):
        raise ValueError(f"look pose {key!r} must have {len(ARX5_ARM_JOINTS)} joints")
    return values


def look_pose_key(skill: str) -> str:
    data = yaml.safe_load(CAMERA_CONFIG_PATH.read_text(encoding="utf-8")) or {}
    key = LOOK_POSE_KEY[skill]
    if key in (data.get("look_poses") or {}):
        return key
    return LOOK_POSE_FALLBACK[skill]


def env_local_layout(skill: str, layout_in: Mapping[str, Any]) -> dict[str, Any]:
    """Layout in the env-local frame: robot at (0, 0) with its yaw, object offset unrotated.

    The env frame is axis-aligned with the world; the robot gets its own yaw. The heading frame is
    R(-robot_yaw) * object_pos_env.
    """
    robot_yaw = float(layout_in["robot_yaw"]) if skill == "floor_pick" else 0.0
    base = np.asarray(layout_in["robot_pos"], dtype=float)
    obj = np.asarray(layout_in["object_pos"], dtype=float)
    obj_local = np.array([obj[0] - base[0], obj[1] - base[1], obj[2]], dtype=float)
    return {
        "skill": skill,
        "seed": int(layout_in["seed"]),
        "robot_xy": [0.0, 0.0],
        "robot_yaw": robot_yaw,
        "object": str(layout_in["object"]),
        "object_pos_env": obj_local,
        "object_yaw": float(layout_in["object_yaw"]),
        "object_yaw_heading": float(layout_in["object_yaw"]) - robot_yaw,
        "support_z": float(layout_in["support_z"]),
    }


def object_heading_from_world(
    obj_pos_w: np.ndarray, root_pos_w: np.ndarray, root_quat_w: np.ndarray, nominal_height: float
) -> np.ndarray:
    """Object position in the heading frame (heading origin = base xy, nominal height above ground)."""
    x, y, z, w = (float(v) for v in root_quat_w)
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    c, s = math.cos(-yaw), math.sin(-yaw)
    dx = float(obj_pos_w[0] - root_pos_w[0])
    dy = float(obj_pos_w[1] - root_pos_w[1])
    # The heading frame's z zero sits at the nominal base height above the ground.
    heading_z = float(obj_pos_w[2]) - float(nominal_height)
    return np.array([c * dx - s * dy, s * dx + c * dy, heading_z], dtype=float)


def tilt_deg_from_quat(quat_xyzw: np.ndarray) -> float:
    q = np.asarray(quat_xyzw, dtype=float).reshape(-1)
    xy2 = float(q[0] * q[0] + q[1] * q[1])
    n2 = max(float(np.dot(q, q)), 1e-12)
    return math.degrees(math.acos(max(-1.0, min(1.0, 1.0 - 2.0 * xy2 / n2))))


def _quat_from_yaw(yaw: float) -> list[float]:
    return [0.0, 0.0, math.sin(0.5 * yaw), math.cos(0.5 * yaw)]


def _load_body_common():
    import policy.locomotion.eval.body_common as common

    return common


def _proxy_numpy(value: Any) -> np.ndarray:
    """Lab 3.0 ProxyArray -> numpy through its .torch tensor view (same as camera_stills)."""
    torch_value = value.torch if hasattr(value, "torch") else value
    if hasattr(torch_value, "detach"):
        torch_value = torch_value.detach().cpu().numpy()
    return np.asarray(torch_value)


def configure_scene_cfg(
    env_cfg: Any, skill: str, layouts: Sequence[Mapping[str, Any]], camera_resolution: int | None = None
) -> None:
    """Add the skill object, counter box, D405 wrist camera and two finger contact sensors to the scene cfg."""
    import isaaclab.sim as sim_utils
    from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
    from isaaclab.sensors import ContactSensorCfg, TiledCamera, TiledCameraCfg, CameraCfg
    from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR

    from common.cerberus_description.sensors.arm_camera_config import (
        load_policy_camera_config,
        policy_camera_tiled_spec,
    )

    object_name = scenes.SKILL_OBJECTS[skill]
    spec = scenes.OBJECT_SPECS[object_name]
    usd_path = str(spec["usd_path"]).replace("{ISAAC_NUCLEUS_DIR}", str(ISAAC_NUCLEUS_DIR))
    cfg = env_cfg
    cfg.scene.skill_object = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/SkillObject",
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 1.0), rot=(0.0, 0.0, 0.0, 1.0)),
        spawn=sim_utils.UsdFileCfg(
            usd_path=usd_path,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False,
                solver_position_iteration_count=16,
                solver_velocity_iteration_count=1,
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=float(spec["mass_kg"])),
            collision_props=sim_utils.CollisionPropertiesCfg(),
        ),
    )
    if skill == "counter_pick":
        cfg.scene.counter_box = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/Counter",
            init_state=AssetBaseCfg.InitialStateCfg(pos=layout.TABLE_CENTER),
            spawn=sim_utils.CuboidCfg(
                size=layout.TABLE_SIZE,
                collision_props=sim_utils.CollisionPropertiesCfg(),
                physics_material=sim_utils.RigidBodyMaterialCfg(
                    static_friction=1.0, dynamic_friction=1.0
                ),
            ),
        )
    cam_cfg = load_policy_camera_config()
    cam = policy_camera_tiled_spec(
        None, config=cam_cfg, resolution=camera_resolution,
        data_types=("rgb", "depth"), sensor_name="wrist_cam",
    )
    cfg.scene.wrist_cam = TiledCameraCfg(
        prim_path=str(cam["prim_path"]),
        update_period=0.0,
        height=int(cam["height"]),
        width=int(cam["width"]),
        data_types=list(cam["data_types"]),
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=float(cam["focal_length"]),
            focus_distance=float(cam["focus_distance"]),
            horizontal_aperture=float(cam["horizontal_aperture"]),
            clipping_range=tuple(cam["clipping_range"]),
        ),
        offset=CameraCfg.OffsetCfg(
            pos=tuple(cam["pos"]), rot=tuple(cam["rot"]), convention=str(cam["convention"])
        ),
    )
    finger_base = GO2_ARX5_TCP_PRIM_REL_PATH.rsplit("/", 1)[0]
    obj_expr = "{ENV_REGEX_NS}/SkillObject"
    for sensor_name, link in (("finger_left_sensor", "link7"), ("finger_right_sensor", "link8")):
        setattr(
            cfg.scene,
            sensor_name,
            ContactSensorCfg(
                prim_path=f"{{ENV_REGEX_NS}}/Robot/{finger_base}/{link}",
                update_period=0.0,
                history_length=1,
                debug_vis=False,
                filter_prim_paths_expr=[obj_expr],
            ),
        )
    video_cfg = (load_env_config().get("video") or {})
    if bool(video_cfg.get("enabled", False)):
        from common.cerberus_description.sensors.arm_camera_config import look_at_quat_xyzw

        eye = tuple(float(v) for v in video_cfg["eye_xyz"])
        target = tuple(float(v) for v in video_cfg["target_xyz"])
        cfg.scene.video_cam = TiledCameraCfg(
            prim_path="{ENV_REGEX_NS}/VideoCam",
            update_period=0.0,
            height=int(video_cfg["height"]),
            width=int(video_cfg["width"]),
            data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=float(video_cfg["focal_length"]),
                focus_distance=400.0,
                horizontal_aperture=float(video_cfg["horizontal_aperture"]),
                clipping_range=(0.05, 100.0),
            ),
            offset=CameraCfg.OffsetCfg(
                pos=eye, rot=look_at_quat_xyzw(eye, target), convention="ros"
            ),
        )
    # LiDAR and both height scanners stay on the body's own mesh list (/World/ground only), so the
    # skill object and counter never appear in the scan, identically for both bodies.
    cfg.scene.num_envs = len(layouts)


class RealSkillEnv:
    """Adapter around the whole-body play env; one layout and one expert object per env."""

    def __init__(self, args: Any, skill: str, layouts: Sequence[Mapping[str, Any]], expert_cfg: Mapping[str, Any]):
        import torch

        common = _load_body_common()
        from policy.manipulation.skills.object_lift import expert as expert_mod

        self.torch = torch
        self.common = common
        self.skill = str(skill)
        self.layouts = [env_local_layout(skill, lay) for lay in layouts]
        self.env_cfg = load_env_config()
        self.expert_cfg = dict(expert_cfg)
        self.tilt_deg = load_tilt_threshold_deg()
        self.contact_threshold = float(self.env_cfg["finger_contact_force_n"])
        self.expert_mod = expert_mod

        def configure(cfg: Any) -> None:
            configure_scene_cfg(cfg, self.skill, self.layouts)

        self.env, self.raw_env = common.setup_whole_body_play(
            args, len(self.layouts), configure_cfg=configure
        )
        self.num_envs = len(self.layouts)
        self.device = torch.device(self.env.device)
        self.body = common.load_body_backend(
            str(args.body), checkpoint=str(args.checkpoint) if args.checkpoint else None, device=str(self.device)
        )
        self.robot = getattr(self.raw_env, "_robot", None) or self.raw_env.scene["robot"]
        self.object_asset = self.raw_env.scene["skill_object"]
        self.camera = self.raw_env.scene["wrist_cam"]
        self.video_cfg = dict(self.env_cfg.get("video") or {})
        self.video_env_ids = [
            int(v) for v in self.video_cfg.get("env_ids", []) if 0 <= int(v) < self.num_envs
        ]
        self.video_cam = None
        if bool(self.video_cfg.get("enabled", False)):
            self.video_cam = self.raw_env.scene["video_cam"]
        self.finger_sensors = (
            self.raw_env.scene["finger_left_sensor"],
            self.raw_env.scene["finger_right_sensor"],
        )
        self.step_dt = float(getattr(self.raw_env, "step_dt"))
        k_expert = int(self.expert_cfg["expert_every_k"])
        k_record = int(self.expert_cfg["record_every_k"])
        expert_dt = self.step_dt * k_expert
        if abs(expert_dt - float(self.expert_cfg["control_dt_s"])) > 1e-9:
            raise RuntimeError(
                f"expert dt {expert_dt} (step_dt {self.step_dt} x k {k_expert}) != expert "
                f"control_dt_s {self.expert_cfg['control_dt_s']}"
            )
        if k_record < 1 or k_record % k_expert != 0:
            raise RuntimeError(f"record_every_k {k_record} must be a positive multiple of expert_every_k {k_expert}")
        if k_expert != 1:
            raise RuntimeError("the expert must run at every policy step (expert_every_k=1)")
        self.expert_every_k = k_expert
        self.record_every_k = k_record
        self.recording_dt = self.step_dt * k_record
        episode_s = float(getattr(self.raw_env.cfg, "episode_length_s", float("inf")))
        planned_s = float(self.env_cfg["settle_time_s"]) + int(self.env_cfg["max_episode_steps"]) * self.step_dt
        if planned_s >= episode_s:
            raise RuntimeError(
                f"settle {self.env_cfg['settle_time_s']} s + max_episode_steps*step_dt "
                f"{planned_s:.3f} s must be shorter than env episode_length_s {episode_s}"
            )

        mapping = common.action_mapping("joint_body_v1")
        self.offset = torch.as_tensor(mapping["offset"], dtype=torch.float32, device=self.device)
        self.scale = torch.as_tensor(mapping["scale"], dtype=torch.float32, device=self.device)
        self.arm_low = torch.as_tensor(mapping["arm_soft_low"], dtype=torch.float32, device=self.device)
        self.arm_high = torch.as_tensor(mapping["arm_soft_high"], dtype=torch.float32, device=self.device)
        self.gripper_ids, names = self.robot.find_joints(list(GRIPPER_JOINT_NAMES), preserve_order=True)
        if list(names) != list(GRIPPER_JOINT_NAMES):
            raise RuntimeError(f"gripper joint order {names} != {GRIPPER_JOINT_NAMES}")
        self.gripper_ids_t = torch.tensor(list(self.gripper_ids), dtype=torch.long, device=self.device)
        self.arm_ids, arm_names = self.robot.find_joints(list(ARX5_ARM_JOINTS), preserve_order=True)
        if list(arm_names) != list(ARX5_ARM_JOINTS):
            raise RuntimeError(f"arm joint order {arm_names} != {ARX5_ARM_JOINTS}")
        self.arm_ids_t = torch.tensor(list(self.arm_ids), dtype=torch.long, device=self.device)
        self.joint_names = _proxy_numpy(self.robot.data.joint_names)
        self.look_key = look_pose_key(self.skill)
        self.look_joints = look_pose_joints(self.skill)
        self.look_pos, self.look_quat = expert_mod.look_pose_target(self.look_key)
        self.nominal_height = float(
            (self.raw_env.cfg.body_config or {}).get("observation", {}).get("nominal_base_height_m", 0.38)
        )
        self.body_obs: Any = None
        self.ids = torch.arange(self.num_envs, dtype=torch.long, device=self.device)

    # ---- low-level state reads -------------------------------------------------------------------------
    def _obs_to_body_obs(self, obs: Any) -> Any:
        policy_obs, depth = self.common.split_observation(obs, {})
        out = {"policy": self.torch.as_tensor(policy_obs, dtype=self.torch.float32, device=self.device)}
        if depth is not None:
            out["depth"] = self.torch.as_tensor(depth, dtype=self.torch.float32, device=self.device)
        return out

    def _refresh_obs(self) -> Any:
        obs_raw = self.raw_env._get_observations()
        self.body_obs = self._obs_to_body_obs(obs_raw)
        return self.body_obs

    def _read_state(self) -> dict[str, Any]:
        torch = self.torch
        raw_state = self.raw_env.body_state()
        root_pos = _proxy_numpy(raw_state["root_pos_w"]).astype(float)
        root_quat = _proxy_numpy(raw_state["root_quat_w"]).astype(float)
        hand_pos_h = _proxy_numpy(raw_state["hand_pos_heading"]).astype(float)
        hand_quat_h = _proxy_numpy(raw_state["hand_quat_heading"]).astype(float)
        obj_w = _proxy_numpy(self.object_asset.data.root_pos_w).astype(float)
        root_pos_w, _root_quat_w, _yaw_q, rot_yaw, origin = self.raw_env._heading_frame()
        origin_np = _proxy_numpy(origin).astype(float)
        rot_yaw_np = _proxy_numpy(rot_yaw).astype(float)
        obj_h = np.einsum("nji,nj->ni", rot_yaw_np, obj_w - origin_np)
        contacts = []
        for sensor in self.finger_sensors:
            force = _proxy_numpy(sensor.data.force_matrix_w).astype(float)
            if force.ndim == 4:
                force = force[:, 0, :, :]
            force_mag = np.linalg.norm(force, axis=-1).max(axis=-1)
            contacts.append(force_mag > self.contact_threshold)
        finger_contact = np.stack(contacts, axis=1)
        tilt = np.array([tilt_deg_from_quat(q) for q in root_quat])
        env_fall = _proxy_numpy(self.raw_env.fall_mask()).astype(bool).reshape(-1)
        fallen = (tilt > self.tilt_deg) | env_fall
        jp = _proxy_numpy(self.robot.data.joint_pos).astype(np.float32)
        jv = _proxy_numpy(self.robot.data.joint_vel).astype(np.float32)
        grip = jp[:, [int(i) for i in self.gripper_ids]]
        rgb_proxy = self.camera.data.output["rgb"]
        rgb_raw = _proxy_numpy(rgb_proxy)
        rgb = self._rgb_to_uint8_batch(rgb_raw)
        extra = {}
        if self.video_cam is not None:
            video_raw = _proxy_numpy(self.video_cam.data.output["rgb"])
            if video_raw.ndim == 5:
                video_raw = video_raw[:, :, :, 0, :]
            if not np.issubdtype(video_raw.dtype, np.uint8):
                video_raw = np.clip(video_raw * 255.0 if float(video_raw.max(initial=0.0)) <= 1.0001 else video_raw, 0, 255).astype(np.uint8)
            video = np.ascontiguousarray(video_raw[..., :3])
            extra["video_rgb"] = {i: video[i].copy() for i in self.video_env_ids}
        return {
            "object_pos_heading": obj_h,
            "object_pos_world": obj_w,
            "root_pos_world": root_pos,
            "root_quat_world": root_quat,
            "ee_pos_heading": hand_pos_h,
            "ee_quat_heading": hand_quat_h,
            "finger_contact": finger_contact,
            "fallen": fallen,
            "gripper_pos": grip,
            "joint_pos": jp,
            "joint_vel": jv,
            "wrist_cam_rgb": rgb,
            **extra,
        }

    def _rgb_to_uint8_batch(self, rgb_raw: np.ndarray) -> np.ndarray:
        arr = np.asarray(rgb_raw)
        if arr.ndim == 4 and arr.shape[-1] in (3, 4):
            pass
        elif arr.ndim == 5:  # (N, H, W, 1, C) style
            arr = arr[:, :, :, 0, :]
        else:
            raise ValueError(f"camera output shape {arr.shape} is not a tiled RGB batch")
        arr = arr[..., :3]
        if np.issubdtype(arr.dtype, np.floating):
            finite = np.nan_to_num(arr, nan=0.0, posinf=255.0, neginf=0.0)
            if float(finite.max(initial=0.0)) <= 1.0001:
                finite = finite * 255.0
            arr = np.clip(finite, 0, 255).astype(np.uint8)
        else:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        return np.ascontiguousarray(arr)

    # ---- reset / settle --------------------------------------------------------------------------------
    def reset_and_settle(self) -> tuple[list[dict[str, Any]], np.ndarray]:
        torch = self.torch
        out = self.raw_env.reset()
        if isinstance(out, tuple):
            obs = out[0]
        else:
            obs = out
        self.body_obs = self._obs_to_body_obs(obs)
        robot = self.robot
        ids = self.ids
        default_root = _proxy_numpy(robot.data.default_root_pose).astype(np.float32)
        env_origins = _proxy_numpy(self.raw_env.scene.env_origins).astype(np.float32)
        root_pose = default_root.copy()
        root_pose[:, :3] = env_origins + default_root[:, :3]
        for i, lay in enumerate(self.layouts):
            root_pose[i, 0] += float(lay["robot_xy"][0])
            root_pose[i, 1] += float(lay["robot_xy"][1])
            root_pose[i, 3:7] = _quat_from_yaw(float(lay["robot_yaw"]))
        robot.write_root_pose_to_sim_index(
            root_pose=torch.as_tensor(root_pose, dtype=torch.float32, device=self.device), env_ids=ids
        )
        robot.write_root_velocity_to_sim_index(
            root_velocity=torch.zeros((self.num_envs, 6), dtype=torch.float32, device=self.device),
            env_ids=ids,
        )
        joint_pos = _proxy_numpy(robot.data.default_joint_pos).astype(np.float32)
        for i in range(self.num_envs):
            joint_pos[i, [int(v) for v in self.arm_ids]] = np.asarray(self.look_joints, dtype=np.float32)
        robot.write_joint_position_to_sim_index(
            position=torch.as_tensor(joint_pos, dtype=torch.float32, device=self.device), env_ids=ids
        )
        robot.write_joint_velocity_to_sim_index(
            velocity=torch.zeros_like(torch.as_tensor(joint_pos)), env_ids=ids
        )
        robot.set_joint_position_target_index(
            target=torch.as_tensor(joint_pos, dtype=torch.float32, device=self.device), env_ids=ids
        )
        obj_pose = np.zeros((self.num_envs, 7), dtype=np.float32)
        for i, lay in enumerate(self.layouts):
            obj_local = np.asarray(lay["object_pos_env"] + np.array([0.0, 0.0, 0.001]), dtype=np.float32)
            obj_pose[i, :3] = env_origins[i] + obj_local
            obj_pose[i, 3:7] = _quat_from_yaw(float(lay["object_yaw"]))
        self.object_asset.write_root_pose_to_sim_index(
            root_pose=torch.as_tensor(obj_pose, dtype=torch.float32, device=self.device), env_ids=ids
        )
        self.object_asset.write_root_velocity_to_sim_index(
            root_velocity=torch.zeros((self.num_envs, 6), dtype=torch.float32, device=self.device),
            env_ids=ids,
        )
        self.raw_env.scene.write_data_to_sim()
        self.raw_env.sim.forward()
        self.raw_env.scene.update(dt=float(self.raw_env.cfg.sim.dt))
        self._refresh_obs()

        # Settle for settle_time_s with the look pose as command.
        look_pos = torch.as_tensor(self.look_pos, dtype=torch.float32, device=self.device).expand(self.num_envs, 3)
        look_quat = torch.as_tensor(self.look_quat, dtype=torch.float32, device=self.device).expand(self.num_envs, 4)
        base_lin = torch.zeros((self.num_envs, 2), dtype=torch.float32, device=self.device)
        base_yaw = torch.zeros((self.num_envs, 1), dtype=torch.float32, device=self.device)
        command = torch.cat([look_pos, look_quat, base_lin, base_yaw], dim=-1)
        settle_steps = max(1, round(float(self.env_cfg["settle_time_s"]) / self.step_dt))
        open_targets = torch.full(
            (self.num_envs, 2), float(GRIPPER_OPEN_M), dtype=torch.float32, device=self.device
        )
        for _ in range(settle_steps):
            self.raw_env.set_command(look_pos, look_quat, base_lin, base_yaw, env_ids=None)
            actions = self._targets_to_actions(self.body.act(self.body_obs, command))
            self.robot.set_joint_position_target_index(
                target=open_targets, joint_ids=self.gripper_ids_t, env_ids=None
            )
            obs, *_ = self.raw_env.step(actions)
            self.body_obs = self._obs_to_body_obs(obs)
        for _ in range(int(self.env_cfg["camera_warmup_renders"])):
            self.raw_env.sim.render()
        self.raw_env.scene.update(dt=float(self.raw_env.cfg.sim.dt))
        state = self._read_state()
        setup_ok = np.ones(self.num_envs, dtype=bool)
        tol = float(self.env_cfg["object_rest_tolerance_m"])
        origins = _proxy_numpy(self.raw_env.scene.env_origins).astype(float)
        for i, lay in enumerate(self.layouts):
            expected = np.asarray(lay["object_pos_env"], dtype=float)
            actual = state["object_pos_world"][i] - origins[i]
            if float(np.linalg.norm(actual - expected)) > tol:
                setup_ok[i] = False
        if not np.all(np.isfinite(state["wrist_cam_rgb"].astype(float))):
            raise RuntimeError("camera frame contains non-finite values")
        if not any(int(np.ptp(frame)) > 0 for frame in state["wrist_cam_rgb"]):
            raise RuntimeError("first camera frame is constant (renderer/camera not working)")
        states = [self._per_env_state(state, i) for i in range(self.num_envs)]
        return states, setup_ok

    def _per_env_state(self, state: Mapping[str, Any], i: int) -> dict[str, Any]:
        return {
            "object_pos": state["object_pos_heading"][i].copy(),
            "ee_pos": state["ee_pos_heading"][i].copy(),
            "ee_quat": state["ee_quat_heading"][i].copy(),
            "finger_contact": state["finger_contact"][i].copy(),
            "robot_fallen": bool(state["fallen"][i]),
            "gripper_pos": state["gripper_pos"][i].copy(),
            "joint_pos": state["joint_pos"][i].copy(),
            "joint_vel": state["joint_vel"][i].copy(),
            "wrist_cam_rgb": state["wrist_cam_rgb"][i].copy(),
            "object_pos_world": state["object_pos_world"][i].copy(),
            "root_pos_world": state["root_pos_world"][i].copy(),
            "root_quat_world": state["root_quat_world"][i].copy(),
            **({"video_rgb": state["video_rgb"][i]} if "video_rgb" in state and i in state["video_rgb"] else {}),
        }

    def _targets_to_actions(self, targets: Any) -> Any:
        torch = self.torch
        effective = targets.clone()
        effective[:, 12:] = torch.minimum(torch.maximum(effective[:, 12:], self.arm_low), self.arm_high)
        return (effective - self.offset) / self.scale

    # ---- one policy step -------------------------------------------------------------------------------
    def step(self, commands: Sequence[Any]) -> tuple[list[dict[str, Any]], np.ndarray]:
        torch = self.torch
        n = self.num_envs
        pre_root_quat = _proxy_numpy(self.robot.data.root_quat_w).astype(float)
        hand_pos = np.tile(np.asarray(self.look_pos, dtype=np.float32), (n, 1))
        hand_quat = np.tile(np.asarray(self.look_quat, dtype=np.float32), (n, 1))
        gripper = np.full((n,), 1.0, dtype=np.float32)
        for i, cmd in enumerate(commands):
            if cmd is None:
                continue
            hand_pos[i] = np.asarray(cmd.hand_pos, dtype=np.float32)
            hand_quat[i] = np.asarray(cmd.hand_quat, dtype=np.float32)
            gripper[i] = float(cmd.gripper)
        hp_t = torch.as_tensor(hand_pos, dtype=torch.float32, device=self.device)
        hq_t = torch.as_tensor(hand_quat, dtype=torch.float32, device=self.device)
        base_lin = torch.zeros((n, 2), dtype=torch.float32, device=self.device)
        base_yaw = torch.zeros((n, 1), dtype=torch.float32, device=self.device)
        command = torch.cat([hp_t, hq_t, base_lin, base_yaw], dim=-1)
        self.raw_env.set_command(hp_t, hq_t, base_lin, base_yaw, env_ids=None)
        targets = self.body.act(self.body_obs, command)
        actions = self._targets_to_actions(targets)
        finger_target = np.where(gripper > 0.0, float(GRIPPER_OPEN_M), float(GRIPPER_CLOSED_M))
        grip_targets = torch.as_tensor(
            np.repeat(finger_target[:, None], len(self.gripper_ids), axis=1),
            dtype=torch.float32,
            device=self.device,
        )
        self.robot.set_joint_position_target_index(
            target=grip_targets, joint_ids=self.gripper_ids_t, env_ids=None
        )
        obs, _rew, terminated, _truncated, _extras = self.raw_env.step(actions)
        # Read the fall state BEFORE the env's own reset (which teleports terminated envs) can hide it.
        env_fall = _proxy_numpy(self.raw_env.fall_mask()).astype(bool).reshape(-1)
        terminated_np = _proxy_numpy(terminated).astype(bool).reshape(-1)
        tilt_pre = np.array([tilt_deg_from_quat(q) for q in pre_root_quat])
        fallen = env_fall | terminated_np | (tilt_pre > self.tilt_deg)
        self.body_obs = self._obs_to_body_obs(obs)
        state = self._read_state()
        per_env = [self._per_env_state(state, i) for i in range(n)]
        for i in range(n):
            per_env[i]["robot_fallen"] = bool(fallen[i])
        return per_env, fallen

    def close(self) -> None:
        try:
            self.raw_env.release_command()
        finally:
            try:
                self.env.close()
            finally:
                pass


def make_experts(
    skill: str, layouts: Sequence[Mapping[str, Any]], expert_cfg: Mapping[str, Any],
    params: Mapping[str, Any],
) -> list[Any]:
    from policy.manipulation.skills.object_lift import expert as expert_mod

    experts = []
    for lay in layouts:
        env_layout = env_local_layout(skill, lay)
        spec = scenes.OBJECT_SPECS[env_layout["object"]]
        experts.append(
            expert_mod.ObjectLiftExpert(
                expert_cfg, params, seed=int(lay["seed"]),
                object_yaw=float(env_layout["object_yaw_heading"]),
                yaw_mode=str(spec["grasp_yaw_mode"]),
            )
        )
    return experts
