"""Simulator environment adapter for skill demos; heavy imports stay inside functions."""

from __future__ import annotations

import importlib.util
import math
import sys
import time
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
LOOK_POSE_KEY = {
    "floor_pick": "floor_pick", "counter_pick": "counter_pick", "pick_place": "pick", "drawer": "drawer",
}
LOOK_POSE_FALLBACK = {
    "floor_pick": "floor_pick", "counter_pick": "pick", "pick_place": "pick", "drawer": "drawer",
}


def _drawer_demo():
    from policy.manipulation.skills.articulated_open import drawer_demo

    return drawer_demo


def _body_card_path(body_name: str) -> Path | None:
    card = REPO_ROOT / "policy/locomotion/bodies/cards" / f"{body_name}.yaml"
    return card if card.is_file() else None


def _quat_matrix_xyzw(quat: Sequence[float]) -> np.ndarray:
    x, y, z, w = (float(v) for v in quat)
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n <= 1e-12:
        raise ValueError("zero quaternion")
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def object_bbox_check(
    object_name: str, object_yaw: float, measured_local_size: Sequence[float],
    measured_world_size: Sequence[float], tolerance_m: float = 0.005,
) -> dict[str, Any]:
    """Compare the simulator's spawned mesh bounds with the layout object spec (5 mm limit)."""
    spec = scenes.OBJECT_SPECS[str(object_name)]
    size = np.asarray(spec["size_m"], dtype=float)
    upright = np.asarray(spec["upright_quat_xyzw"], dtype=float)
    r_up = _quat_matrix_xyzw(upright)
    expected_local = np.abs(r_up).T @ size  # world to object frame
    c, s = math.cos(float(object_yaw)), math.sin(float(object_yaw))
    r_yaw = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    expected_world = np.abs(r_yaw) @ size
    local = np.asarray(measured_local_size, dtype=float)
    world = np.asarray(measured_world_size, dtype=float)
    local_diff = local - expected_local
    world_diff = world - expected_world
    size_ok = bool(np.all(np.abs(local_diff) <= tolerance_m + 1e-12))
    upright_ok = bool(np.all(np.abs(world_diff) <= tolerance_m + 1e-12))
    return {
        "object": str(object_name),
        "spec_size_m": size.tolist(),
        "expected_local_size_m": expected_local.tolist(),
        "measured_local_size_m": local.tolist(),
        "expected_world_size_m": expected_world.tolist(),
        "measured_world_size_m": world.tolist(),
        "local_diff_m": local_diff.tolist(),
        "world_diff_m": world_diff.tolist(),
        "size_ok": size_ok,
        "upright_ok": upright_ok,
        "ok": bool(size_ok and upright_ok),
        "tolerance_m": float(tolerance_m),
    }


def load_env_config() -> dict[str, Any]:
    data = yaml.safe_load(ENV_CONFIG_PATH.read_text(encoding="utf-8")) or {}
    if not isinstance(data, Mapping):
        raise ValueError(f"{ENV_CONFIG_PATH}: env config must be a mapping")
    return dict(data)


def load_tilt_threshold_deg() -> float:
    """Fall tilt threshold from body_test."""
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
    """Layout in env-local frame: robot at origin with yaw, heading frame R(-yaw)*object."""
    if skill == "drawer":
        return _drawer_demo().env_local_layout(layout_in)
    robot_yaw = float(layout_in["robot_yaw"])
    base = np.asarray(layout_in["robot_pos"], dtype=float)
    obj = np.asarray(layout_in["object_pos"], dtype=float)
    obj_local = np.array([obj[0] - base[0], obj[1] - base[1], obj[2]], dtype=float)
    out = {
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
    if "plate_pos" in layout_in:
        plate = np.asarray(layout_in["plate_pos"], dtype=float)
        out["plate_pos_env"] = [plate[0] - base[0], plate[1] - base[1], plate[2]]
        out["plate_size"] = [float(v) for v in layout_in["plate_size"]]
    return out


def object_heading_from_world(
    obj_pos_w: np.ndarray, root_pos_w: np.ndarray, root_quat_w: np.ndarray, nominal_height: float
) -> np.ndarray:
    """Object position in the heading frame."""
    x, y, z, w = (float(v) for v in root_quat_w)
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    c, s = math.cos(-yaw), math.sin(-yaw)
    dx = float(obj_pos_w[0] - root_pos_w[0])
    dy = float(obj_pos_w[1] - root_pos_w[1])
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
    """Convert a Lab 3.0 ProxyArray to numpy via its .torch view."""
    torch_value = value.torch if hasattr(value, "torch") else value
    if hasattr(torch_value, "detach"):
        torch_value = torch_value.detach().cpu().numpy()
    return np.asarray(torch_value)


def _new_weight_estimator(enabled: bool) -> Any:
    """Build the weight estimator the same way weight_delay_test.py does."""
    path = REPO_ROOT / "policy/locomotion/bodies/weight_estimator.py"
    name = "_skill_demo_weight_estimator"
    module = sys.modules.get(name)
    if module is None:
        spec = importlib.util.spec_from_file_location(name, path)
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot load {path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    cfg = module.load_config(enabled="on" if enabled else "off")
    return module.WeightEstimator(cfg)


def configure_scene_cfg(
    env_cfg: Any, skill: str, layouts: Sequence[Mapping[str, Any]], camera_resolution: int | None = None,
    object_mass_kg: float | None = None,
) -> None:
    """Add the skill object, counter, wrist camera, and finger sensors to the scene cfg."""
    import isaaclab.sim as sim_utils
    from isaaclab.assets import RigidObjectCfg
    from isaaclab.sensors import ContactSensorCfg, TiledCameraCfg, CameraCfg
    from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR

    from common.cerberus_description.sensors.arm_camera_config import (
        load_policy_camera_config,
        policy_camera_tiled_spec,
    )

    cfg = env_cfg
    if skill == "drawer":
        _drawer_demo().configure_scene(cfg, layouts)
        obj_expr = "{ENV_REGEX_NS}/Cabinet"
    else:
        object_name = str(layouts[0].get("object", scenes.ALL_SKILL_OBJECTS[skill])) if layouts else scenes.ALL_SKILL_OBJECTS[skill]
        spec = scenes.OBJECT_SPECS[object_name]
        usd_path = str(spec["usd_path"]).replace("{ISAAC_NUCLEUS_DIR}", str(ISAAC_NUCLEUS_DIR))
        cfg.scene.skill_object = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/SkillObject",
            init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 1.0), rot=(0.0, 0.0, 0.0, 1.0)),
            spawn=sim_utils.UsdFileCfg(
                usd_path=usd_path,
                scale=(float(spec["scale"]),) * 3 if "scale" in spec else None,
                rigid_props=sim_utils.RigidBodyPropertiesCfg(
                    disable_gravity=False,
                    solver_position_iteration_count=16,
                    solver_velocity_iteration_count=1,
                ),
                mass_props=sim_utils.MassPropertiesCfg(
                    mass=float(spec["mass_kg"]) if object_mass_kg is None else float(object_mass_kg)
                ),
                collision_props=sim_utils.CollisionPropertiesCfg(),
            ),
        )
        if skill in ("counter_pick", "pick_place"):
            # A fixed (kinematic) body, so that reset can move it to the robot's terrain origin.
            cfg.scene.counter_box = RigidObjectCfg(
                prim_path="{ENV_REGEX_NS}/Counter",
                init_state=RigidObjectCfg.InitialStateCfg(pos=layout.TABLE_CENTER),
                spawn=sim_utils.CuboidCfg(
                    size=layout.TABLE_SIZE,
                    rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
                    collision_props=sim_utils.CollisionPropertiesCfg(),
                    physics_material=sim_utils.RigidBodyMaterialCfg(
                        static_friction=1.0, dynamic_friction=1.0
                    ),
                ),
            )
        if skill == "pick_place":
            plate_size = tuple(float(v) for v in scenes.PICK_PLACE_PLATE_SIZE_M)
            cfg.scene.plate = RigidObjectCfg(
                prim_path="{ENV_REGEX_NS}/Plate",
                init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 1.0)),
                spawn=sim_utils.CuboidCfg(
                    size=plate_size,
                    rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
                    collision_props=sim_utils.CollisionPropertiesCfg(),
                    physics_material=sim_utils.RigidBodyMaterialCfg(
                        static_friction=1.0, dynamic_friction=1.0
                    ),
                ),
            )
        obj_expr = "{ENV_REGEX_NS}/SkillObject"
    cam_cfg = load_policy_camera_config()
    cam = policy_camera_tiled_spec(
        None, config=cam_cfg, resolution=camera_resolution,
        data_types=("rgb", "depth"), sensor_name="wrist_cam",
    )
    cfg.scene.wrist_cam = TiledCameraCfg(
        prim_path=str(cam["prim_path"]),
        update_period=0.0,
        # Off by default in Isaac Lab, which then keeps reporting the camera's spawn position.
        update_latest_camera_pose=True,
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
    # LiDAR/scanners stay on the body mesh, so skill objects never appear in scans.
    cfg.scene.num_envs = len(layouts)


class RealSkillEnv:
    """Adapter around the whole-body play env; one layout per env."""

    def __init__(self, args: Any, skill: str, layouts: Sequence[Mapping[str, Any]], expert_cfg: Mapping[str, Any]):
        import torch

        common = _load_body_common()
        from policy.manipulation.skills.object_lift import expert as expert_mod

        self.torch = torch
        self.common = common
        self.skill = str(skill)
        self.layouts = [env_local_layout(skill, lay) for lay in layouts]
        if self.skill == "drawer":
            self.initial_object_quats = np.tile(np.array([0.0, 0.0, 0.0, 1.0]), (len(self.layouts), 1))
        else:
            self.initial_object_quats = np.array(
                [
                    scenes.object_quat_xyzw(str(lay["object"]), float(lay["object_yaw"]))
                    for lay in self.layouts
                ],
                dtype=float,
            )
        self.env_cfg = load_env_config()
        self.expert_cfg = dict(expert_cfg)
        self.tilt_deg = load_tilt_threshold_deg()
        self.contact_threshold = float(self.env_cfg["finger_contact_force_n"])
        self.weight_estimator_arg = str(getattr(args, "weight_estimator", "off"))
        self.command_guard_arg = str(getattr(args, "command_guard", "off"))
        if self.weight_estimator_arg not in ("on", "off"):
            raise ValueError(f"weight_estimator must be on/off, got {self.weight_estimator_arg!r}")
        if self.command_guard_arg not in ("on", "off"):
            raise ValueError(f"command_guard must be on/off, got {self.command_guard_arg!r}")
        object_mass = getattr(args, "object_mass_kg", None)
        self.object_mass_kg = None if object_mass is None else float(object_mass)
        if self.object_mass_kg is not None and not self.object_mass_kg > 0.0:
            raise ValueError(f"object_mass_kg must be > 0, got {self.object_mass_kg!r}")
        self.guard = None
        if self.command_guard_arg == "on":
            from policy.interfaces.command_guard import CommandGuard

            self.guard = CommandGuard()

        def configure(cfg: Any) -> None:
            card_path = _body_card_path(str(args.body))
            if card_path is not None and hasattr(common, "apply_card_config"):
                common.apply_card_config(cfg, common.load_card(str(args.body)))
            configure_scene_cfg(cfg, self.skill, self.layouts, object_mass_kg=self.object_mass_kg)
            # The locomotion "flat" ground has 2-6 cm bumps; objects need an even floor.
            for terrain in cfg.scene.terrain.terrain_generator.sub_terrains.values():
                terrain.apply_roughness = False

        self.env, self.raw_env = common.setup_whole_body_play(
            args, len(self.layouts), configure_cfg=configure
        )
        self.num_envs = len(self.layouts)
        self.device = torch.device(self.env.device)
        self.body = common.load_body_backend(
            str(args.body), checkpoint=str(args.checkpoint) if args.checkpoint else None, device=str(self.device)
        )
        self.raw_env._weight_estimator = (
            _new_weight_estimator(True) if self.weight_estimator_arg == "on" else None
        )
        self.object_bbox: dict[str, Any] | None = None
        self.robot = getattr(self.raw_env, "_robot", None) or self.raw_env.scene["robot"]
        if self.skill == "drawer":
            self.drawer = _drawer_demo().DrawerSceneAdapter(self)
            self.object_asset = None
            self.plate_asset = None
        else:
            self.drawer = None
            self.object_asset = self.raw_env.scene["skill_object"]
            self.plate_asset = self.raw_env.scene["plate"] if self.skill == "pick_place" else None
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
        self.look_key = look_pose_key(self.skill)
        self.look_joints = look_pose_joints(self.skill)
        self.look_pos, self.look_quat = expert_mod.look_pose_target(self.look_key)
        self.nominal_height = float(
            (self.raw_env.cfg.body_config or {}).get("observation", {}).get("nominal_base_height_m", 0.38)
        )
        self.body_obs: Any = None
        self.ids = torch.arange(self.num_envs, dtype=torch.long, device=self.device)

    def _measure_object_bbox(self) -> dict[str, Any] | None:
        """Read the spawned object's mesh bounding box from the USD stage and compare with spec."""
        if self.object_asset is None:
            return None
        if importlib.util.find_spec("pxr") is None or importlib.util.find_spec("omni") is None:
            return None
        from pxr import Usd, UsdGeom
        from omni.usd import get_context

        stage = get_context().get_stage()
        if stage is None:
            return None
        raw_path = str(self.object_asset.cfg.prim_path)
        # The scene has already turned {ENV_REGEX_NS} into a regex, so keep only the object's own name.
        prim_path = "/World/envs/env_0/" + raw_path.rsplit("/", 1)[-1]
        prim = stage.GetPrimAtPath(prim_path)
        if not prim or not prim.IsValid():
            raise RuntimeError(f"object prim not found for bbox check: {prim_path}")
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default"])
        local_box = cache.ComputeLocalBound(prim).ComputeAlignedRange()
        local_size = np.abs(np.asarray(local_box.GetMax()) - np.asarray(local_box.GetMin()))
        # The USD stage keeps the spawn pose, so turn the box with the simulated orientation instead.
        quat = _proxy_numpy(self.object_asset.data.root_quat_w).astype(float)[0]
        world_size = np.abs(_quat_matrix_xyzw(quat)) @ local_size
        report = object_bbox_check(
            str(self.layouts[0]["object"]), float(self.layouts[0]["object_yaw"]),
            local_size, world_size,
        )
        print(
            f"[skill-env] object bbox {report['object']} local={np.round(local_size, 4).tolist()} "
            f"world={np.round(world_size, 4).tolist()} spec={report['spec_size_m']} ok={report['ok']}",
            flush=True,
        )
        return report

    def _obs_to_body_obs(self, obs: Any) -> Any:
        policy_obs, depth = self.common.split_observation(obs, {})
        out = {"policy": self.torch.as_tensor(policy_obs, dtype=self.torch.float32, device=self.device)}
        if depth is not None:
            out["depth"] = self.torch.as_tensor(depth, dtype=self.torch.float32, device=self.device)
        body_sensors = getattr(self.common, "body_sensors", None)
        if callable(body_sensors):
            data = self.robot.data
            joint_pos = _proxy_numpy(data.joint_pos)
            state = {
                "root_pos_w": self.torch.as_tensor(_proxy_numpy(data.root_pos_w), dtype=self.torch.float32, device=self.device),
                "root_quat_w": self.torch.as_tensor(_proxy_numpy(data.root_quat_w), dtype=self.torch.float32, device=self.device),
                "arm_joint_pos": self.torch.as_tensor(
                    joint_pos[:, [int(i) for i in self.arm_ids]], dtype=self.torch.float32, device=self.device
                ),
            }
            out["sensors"] = body_sensors(self.raw_env, self.torch, self.device, self.num_envs, state)
        return out

    def _read_state(self) -> dict[str, Any]:
        raw_state = self.raw_env.body_state()
        root_pos = _proxy_numpy(raw_state["root_pos_w"]).astype(float)
        root_quat = _proxy_numpy(raw_state["root_quat_w"]).astype(float)
        hand_pos_h = _proxy_numpy(raw_state["hand_pos_heading"]).astype(float)
        hand_quat_h = _proxy_numpy(raw_state["hand_quat_heading"]).astype(float)
        root_pos_w, _root_quat_w, _yaw_q, rot_yaw, origin = self.raw_env._heading_frame()
        origin_np = _proxy_numpy(origin).astype(float)
        rot_yaw_np = _proxy_numpy(rot_yaw).astype(float)
        if self.object_asset is not None:
            obj_w = _proxy_numpy(self.object_asset.data.root_pos_w).astype(float)
            if hasattr(self.object_asset.data, "root_quat_w"):
                obj_quat_w = _proxy_numpy(self.object_asset.data.root_quat_w).astype(float)
            else:
                obj_quat_w = self.initial_object_quats.copy()
            obj_h = np.einsum("nji,nj->ni", rot_yaw_np, obj_w - origin_np)
        else:
            obj_w = np.zeros((self.num_envs, 3), dtype=float)
            obj_quat_w = self.initial_object_quats.copy()
            obj_h = np.zeros((self.num_envs, 3), dtype=float)
        forces = []
        for sensor in self.finger_sensors:
            force = _proxy_numpy(sensor.data.force_matrix_w).astype(float)
            if force.ndim == 4:
                force = force[:, 0, :, :]
            forces.append(np.linalg.norm(force, axis=-1).max(axis=-1))
        finger_force = np.stack(forces, axis=1)
        tilt = np.array([tilt_deg_from_quat(q) for q in root_quat])
        env_fall = _proxy_numpy(self.raw_env.fall_mask()).astype(bool).reshape(-1)
        fallen = (tilt > self.tilt_deg) | env_fall
        jp = _proxy_numpy(self.robot.data.joint_pos).astype(np.float32)
        jv = _proxy_numpy(self.robot.data.joint_vel).astype(np.float32)
        camera_pos = np.zeros((self.num_envs, 3), dtype=float)
        camera_quat = np.tile(np.array([0.0, 0.0, 0.0, 1.0]), (self.num_envs, 1))
        cam_data = getattr(self.camera, "data", None)
        if cam_data is not None and hasattr(cam_data, "pos_w") and hasattr(cam_data, "quat_w_world"):
            camera_pos = _proxy_numpy(cam_data.pos_w).astype(float).reshape(self.num_envs, 3)
            camera_quat = _proxy_numpy(cam_data.quat_w_world).astype(float).reshape(self.num_envs, 4)
        plate_center = np.zeros((self.num_envs, 3), dtype=float)
        plate_center_world = np.zeros((self.num_envs, 3), dtype=float)
        plate_half = np.zeros((self.num_envs, 2), dtype=float)
        if self.plate_asset is not None:
            plate_w = _proxy_numpy(self.plate_asset.data.root_pos_w).astype(float)
            plate_center = np.einsum("nji,nj->ni", rot_yaw_np, plate_w - origin_np)
            plate_center[:, 2] += 0.5 * scenes.PICK_PLACE_PLATE_SIZE_M[2]
            plate_center_world = plate_w + np.array([0.0, 0.0, 0.5 * scenes.PICK_PLACE_PLATE_SIZE_M[2]])
            plate_half[:] = [0.5 * scenes.PICK_PLACE_PLATE_SIZE_M[0], 0.5 * scenes.PICK_PLACE_PLATE_SIZE_M[1]]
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
        state = {
            "object_pos_heading": obj_h,
            "object_pos_world": obj_w,
            "object_quat_world": obj_quat_w,
            "root_pos_world": root_pos,
            "root_quat_world": root_quat,
            "ee_pos_heading": hand_pos_h,
            "ee_quat_heading": hand_quat_h,
            "finger_contact": finger_force > self.contact_threshold,
            "finger_force_n": finger_force,
            "fallen": fallen,
            "gripper_pos": grip,
            "joint_pos": jp,
            "joint_vel": jv,
            "camera_pos_world": camera_pos,
            "camera_quat_world": camera_quat,
            "plate_center_heading": plate_center,
            "plate_center_world": plate_center_world,
            "plate_half_extents": plate_half,
            "wrist_cam_rgb": rgb,
            **extra,
        }
        if self.drawer is not None:
            drawer_state = self.drawer.state_fields()
            if not isinstance(drawer_state, Mapping):
                raise TypeError("drawer.state_fields() must return a mapping of arrays")
            state.update(drawer_state)
        return state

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

    def reset_and_settle(self) -> tuple[list[dict[str, Any]], np.ndarray]:
        torch = self.torch
        out = self.raw_env.reset()
        if isinstance(out, tuple):
            obs = out[0]
        else:
            obs = out
        self.body.reset(None)
        if getattr(self.body, "drives_arm_directly", False) and hasattr(self.raw_env, "clear_arm_joint_targets"):
            self.raw_env.clear_arm_joint_targets(None)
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
            velocity=torch.zeros(joint_pos.shape, dtype=torch.float32, device=self.device), env_ids=ids
        )
        robot.set_joint_position_target_index(
            target=torch.as_tensor(joint_pos, dtype=torch.float32, device=self.device), env_ids=ids
        )
        if self.object_asset is not None:
            obj_pose = np.zeros((self.num_envs, 7), dtype=np.float32)
            for i, lay in enumerate(self.layouts):
                obj_local = np.asarray(lay["object_pos_env"] + np.array([0.0, 0.0, 0.001]), dtype=np.float32)
                obj_pose[i, :3] = env_origins[i] + obj_local
                obj_pose[i, 3:7] = scenes.object_quat_xyzw(str(lay["object"]), float(lay["object_yaw"]))
            self.object_asset.write_root_pose_to_sim_index(
                root_pose=torch.as_tensor(obj_pose, dtype=torch.float32, device=self.device), env_ids=ids
            )
            self.object_asset.write_root_velocity_to_sim_index(
                root_velocity=torch.zeros((self.num_envs, 6), dtype=torch.float32, device=self.device),
                env_ids=ids,
            )
        # Robots stand at the terrain origins, not at the simulator's own grid positions.
        origins_t = torch.as_tensor(env_origins, dtype=torch.float32, device=self.device)
        if self.drawer is not None:
            self.drawer.reset(origins_t)
        if self.skill in ("counter_pick", "pick_place"):
            pose = torch.zeros((self.num_envs, 7), dtype=torch.float32, device=self.device)
            pose[:, :3] = origins_t + torch.tensor(layout.TABLE_CENTER, device=self.device)
            pose[:, 6] = 1.0
            self.raw_env.scene["counter_box"].write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
        if self.plate_asset is not None:
            plate_pose = np.zeros((self.num_envs, 7), dtype=np.float32)
            for i, lay in enumerate(self.layouts):
                plate_pose[i, :3] = np.asarray(_proxy_numpy(env_origins).astype(float)[i]) + np.asarray(
                    lay["plate_pos_env"], dtype=float
                )
                plate_pose[i, 6] = 1.0
            self.plate_asset.write_root_pose_to_sim_index(
                root_pose=torch.as_tensor(plate_pose, dtype=torch.float32, device=self.device), env_ids=ids
            )
            self.plate_asset.write_root_velocity_to_sim_index(
                root_velocity=torch.zeros((self.num_envs, 6), dtype=torch.float32, device=self.device),
                env_ids=ids,
            )
        if self.video_cam is not None:
            eye, target = (torch.tensor(self.video_cfg[key], dtype=torch.float32, device=self.device)
                           for key in ("eye_xyz", "target_xyz"))
            self.video_cam.set_world_poses_from_view(origins_t + eye, origins_t + target)
        self.raw_env.scene.write_data_to_sim()
        self.raw_env.sim.forward()
        self.raw_env.scene.update(dt=float(self.raw_env.cfg.sim.dt))
        self.body_obs = self._obs_to_body_obs(self.raw_env._get_observations())

        look_pos = torch.as_tensor(self.look_pos, dtype=torch.float32, device=self.device).expand(self.num_envs, 3)
        look_quat = torch.as_tensor(self.look_quat, dtype=torch.float32, device=self.device).expand(self.num_envs, 4)
        base_lin = torch.zeros((self.num_envs, 2), dtype=torch.float32, device=self.device)
        base_yaw = torch.zeros((self.num_envs, 1), dtype=torch.float32, device=self.device)
        command = torch.cat([look_pos, look_quat, base_lin, base_yaw], dim=-1)
        settle_steps = max(1, round(float(self.env_cfg["settle_time_s"]) / self.step_dt))
        open_targets = torch.full(
            (self.num_envs, 2), float(GRIPPER_OPEN_M), dtype=torch.float32, device=self.device
        )

        def _stand(steps: int) -> None:
            for _ in range(steps):
                self.raw_env.set_command(look_pos, look_quat, base_lin, base_yaw, env_ids=None)
                targets = self.body.act(self.body_obs, command)
                if getattr(self.body, "drives_arm_directly", False):
                    self.raw_env.set_arm_joint_targets(targets[:, 12:].clone(), env_ids=None)
                    body_cmd = getattr(self.body, "body_command", None)
                    if body_cmd is not None:
                        self.raw_env.set_body_command(body_cmd, env_ids=None)
                actions = self._targets_to_actions(targets)
                self.robot.set_joint_position_target_index(
                    target=open_targets, joint_ids=self.gripper_ids_t, env_ids=None
                )
                obs, *_ = self.raw_env.step(actions)
                self.body_obs = self._obs_to_body_obs(obs)

        _stand(settle_steps)
        # On a busy GPU the first frames can be blank. Rendering again does not help while simulated time
        # stands still (the camera drops those frames), so keep standing until a picture arrives.
        deadline = time.monotonic() + float(self.env_cfg["camera_warmup_max_s"])
        while True:
            for _ in range(int(self.env_cfg["camera_warmup_renders"])):
                self.raw_env.sim.render()
            self.raw_env.scene.update(dt=float(self.raw_env.cfg.sim.dt))
            state = self._read_state()
            if any(int(np.ptp(frame)) > 0 for frame in state["wrist_cam_rgb"]) or time.monotonic() > deadline:
                break
            _stand(5)
            self.raw_env.episode_length_buf[:] = 0  # a long wait must not run into the episode time limit
        if self.drawer is None:
            self.object_bbox = self._measure_object_bbox()
        tol = float(self.env_cfg["object_rest_tolerance_m"])
        if self.drawer is not None:
            setup_ok = np.asarray(self.drawer.setup_ok(tol), dtype=bool).reshape(-1)
            if setup_ok.shape != (self.num_envs,):
                raise ValueError(f"drawer.setup_ok must return ({self.num_envs},), got {setup_ok.shape}")
            print(f"[skill-env] drawer setup ok {int(setup_ok.sum())}/{len(setup_ok)}", flush=True)
        else:
            setup_ok = np.ones(self.num_envs, dtype=bool)
            origins = _proxy_numpy(self.raw_env.scene.env_origins).astype(float)
            expected = np.stack([np.asarray(lay["object_pos_env"], dtype=float) for lay in self.layouts])
            shift = state["object_pos_world"] - origins - expected
            setup_ok[np.linalg.norm(shift, axis=1) > tol] = False
            print(f"[skill-env] object shift after settling (cm): median {np.round(100 * np.median(shift, axis=0), 2)}, "
                  f"largest {np.round(100 * np.abs(shift).max(axis=0), 2)}; {int(setup_ok.sum())}/{len(setup_ok)} in place",
                  flush=True)
        if not np.all(np.isfinite(state["wrist_cam_rgb"].astype(float))):
            raise RuntimeError("camera frame contains non-finite values")
        if not any(int(np.ptp(frame)) > 0 for frame in state["wrist_cam_rgb"]):
            raise RuntimeError("first camera frame is constant (renderer/camera not working)")
        if self.guard is not None:
            self.guard.reset(
                None,
                hand_pos=state["ee_pos_heading"],
                hand_quat=state["ee_quat_heading"],
            )
        states = [self._per_env_state(state, i) for i in range(self.num_envs)]
        return states, setup_ok

    def _per_env_state(self, state: Mapping[str, Any], i: int) -> dict[str, Any]:
        out = {
            "object_pos": state["object_pos_heading"][i].copy(),
            "ee_pos": state["ee_pos_heading"][i].copy(),
            "ee_quat": state["ee_quat_heading"][i].copy(),
            "finger_contact": state["finger_contact"][i].copy(),
            "finger_force_n": state["finger_force_n"][i].copy(),
            "robot_fallen": bool(state["fallen"][i]),
            "gripper_pos": state["gripper_pos"][i].copy(),
            "joint_pos": state["joint_pos"][i].copy(),
            "joint_vel": state["joint_vel"][i].copy(),
            "wrist_cam_rgb": state["wrist_cam_rgb"][i].copy(),
            "object_pos_world": state["object_pos_world"][i].copy(),
            "object_quat_world": state["object_quat_world"][i].copy(),
            "root_pos_world": state["root_pos_world"][i].copy(),
            "root_quat_world": state["root_quat_world"][i].copy(),
            "camera_pos_world": state["camera_pos_world"][i].copy(),
            "camera_quat_world": state["camera_quat_world"][i].copy(),
            "plate_center": state["plate_center_heading"][i].copy(),
            "plate_center_world": state["plate_center_world"][i].copy(),
            "plate_half_extents": state["plate_half_extents"][i].copy(),
            **({"video_rgb": state["video_rgb"][i]} if "video_rgb" in state and i in state["video_rgb"] else {}),
        }
        if self.drawer is not None:
            out.update(self.drawer.per_env_fields(i))
        return out

    def _targets_to_actions(self, targets: Any) -> Any:
        torch = self.torch
        effective = targets.clone()
        effective[:, 12:] = torch.minimum(torch.maximum(effective[:, 12:], self.arm_low), self.arm_high)
        return (effective - self.offset) / self.scale

    def step(self, commands: Sequence[Any]) -> tuple[list[dict[str, Any]], np.ndarray]:
        torch = self.torch
        n = self.num_envs
        pre_root_quat = _proxy_numpy(self.robot.data.root_quat_w).astype(float)
        hand_pos = np.tile(np.asarray(self.look_pos, dtype=np.float32), (n, 1))
        hand_quat = np.tile(np.asarray(self.look_quat, dtype=np.float32), (n, 1))
        gripper = np.full((n,), 1.0, dtype=np.float32)
        base_lin_np = np.zeros((n, 2), dtype=np.float32)
        base_yaw_np = np.zeros((n, 1), dtype=np.float32)
        for i, cmd in enumerate(commands):
            if cmd is None:
                continue
            hand_pos[i] = np.asarray(cmd.hand_pos, dtype=np.float32)
            hand_quat[i] = np.asarray(cmd.hand_quat, dtype=np.float32)
            gripper[i] = float(cmd.gripper)
            base_lin_np[i] = np.asarray(getattr(cmd, "base_lin_vel", np.zeros(2)), dtype=np.float32)
            base_yaw_np[i, 0] = float(getattr(cmd, "base_yaw_rate", 0.0))
        if self.guard is not None:
            hand_pos, hand_quat = self.guard.apply(hand_pos, hand_quat, float(self.step_dt))
        hp_t = torch.as_tensor(hand_pos, dtype=torch.float32, device=self.device)
        hq_t = torch.as_tensor(hand_quat, dtype=torch.float32, device=self.device)
        base_lin = torch.as_tensor(base_lin_np, dtype=torch.float32, device=self.device)
        base_yaw = torch.as_tensor(base_yaw_np, dtype=torch.float32, device=self.device)
        command = torch.cat([hp_t, hq_t, base_lin, base_yaw], dim=-1)
        self.raw_env.set_command(hp_t, hq_t, base_lin, base_yaw, env_ids=None)
        targets = self.body.act(self.body_obs, command)
        if getattr(self.body, "drives_arm_directly", False):
            self.raw_env.set_arm_joint_targets(targets[:, 12:].clone(), env_ids=None)
            body_cmd = getattr(self.body, "body_command", None)
            if body_cmd is not None:
                self.raw_env.set_body_command(body_cmd, env_ids=None)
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
        # Read fall state before env reset can hide it.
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
            self.env.close()


def make_experts(
    skill: str, layouts: Sequence[Mapping[str, Any]], expert_cfg: Mapping[str, Any],
    params: Mapping[str, Any], *, chooser_cfg: Mapping[str, Any] | None = None,
    nominal_height: float = 0.38,
) -> list[Any]:
    from policy.manipulation.skills.object_lift import expert as expert_mod
    from policy.manipulation.skills.object_lift import grasp_chooser as chooser_mod

    if skill == "drawer":
        return _drawer_demo().make_experts(layouts, expert_cfg, params, nominal_height)

    experts = []
    if skill == "pick_place":
        from policy.manipulation.skills.pick_place.experts.scripted_expert import PickPlaceExpert

    for lay in layouts:
        env_layout = env_local_layout(skill, lay)
        spec = scenes.OBJECT_SPECS[env_layout["object"]]
        support_heading = float(env_layout["support_z"]) - float(nominal_height)
        obstacles = (
            (chooser_mod.table_obstacle(nominal_height),)
            if skill in ("counter_pick", "pick_place")
            else ()
        )
        if skill == "pick_place":
            experts.append(
                PickPlaceExpert(
                    expert_cfg, params, seed=int(lay["seed"]),
                    object_yaw=float(env_layout["object_yaw_heading"]),
                    object_size=spec["size_m"],
                    nominal_height=nominal_height,
                    support_z=support_heading,
                    obstacles=obstacles,
                    chooser_cfg=chooser_cfg,
                )
            )
        else:
            experts.append(
                expert_mod.ObjectLiftExpert(
                    expert_cfg, params, seed=int(lay["seed"]),
                    object_yaw=float(env_layout["object_yaw_heading"]),
                    yaw_mode=str(spec["grasp_yaw_mode"]),
                    object_size=spec["size_m"],
                    object_shape=spec["shape"],
                    support_z=support_heading,
                    obstacles=obstacles,
                    nominal_height=nominal_height,
                    skill=skill,
                    chooser_cfg=chooser_cfg,
                )
            )
    return experts
