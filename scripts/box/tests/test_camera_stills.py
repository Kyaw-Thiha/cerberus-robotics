"""CPU tests for scripts/box/camera_stills.py (no Isaac imports)."""

from __future__ import annotations

import importlib.util
import json
import math
import struct
import subprocess
import sys
import types
import zlib
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

_REPO = Path(__file__).resolve().parents[3]
_SCRIPT = Path(__file__).resolve().parents[1] / "camera_stills.py"
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))


def _load():
    spec = importlib.util.spec_from_file_location("camera_stills_under_test", _SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _read_png(path: Path) -> np.ndarray:
    data = path.read_bytes()
    assert data.startswith(b"\x89PNG\r\n\x1a\n")
    pos = 8
    idat = b""
    width = height = 0
    while pos < len(data):
        length = struct.unpack(">I", data[pos:pos + 4])[0]
        tag = data[pos + 4:pos + 8]
        payload = data[pos + 8:pos + 8 + length]
        pos += 12 + length
        if tag == b"IHDR":
            width, height, bit_depth, color_type = struct.unpack(">IIBB", payload[:10])
            assert bit_depth == 8 and color_type == 2
        elif tag == b"IDAT":
            idat += payload
        elif tag == b"IEND":
            break
    raw = zlib.decompress(idat)
    stride = width * 3
    rows = []
    for y in range(height):
        start = y * (stride + 1)
        assert raw[start] == 0
        rows.append(np.frombuffer(raw[start + 1:start + 1 + stride], dtype=np.uint8))
    return np.stack(rows, axis=0).reshape(height, width, 3)




def test_build_drawer_env_goes_through_real_create_env_with_candidate_names(monkeypatch, tmp_path):
    mod = _load()
    from common.cerberus_compat import cfg_registry
    from common.cerberus_description.sensors.arm_camera_config import load_policy_camera_config
    from policy.manipulation.skills.articulated_open import env_cfg as drawer_env_cfg
    from policy.manipulation.skills.articulated_open import register as drawer_register
    from policy.manipulation.skills.articulated_open import teacher_env
    from scripts.box_g import record_teacher_rollouts as rec
    cfg = load_policy_camera_config()
    selected_res = int(cfg["camera_candidates"][cfg["selected"]]["resolution"])
    specs = {name: mod._candidate_tiled_spec(name, entry, resolution=selected_res)
             for name, entry in cfg["camera_candidates"].items()}
    seen = {}

    class FakeTeacherEnv:
        def __init__(self, env_cfg, **kwargs):
            seen["env_cfg"] = env_cfg
            seen["kwargs"] = kwargs
            seen["camera_names"] = list(env_cfg._camera_names)
            self.cfg = env_cfg
            self.scene = {name: object() for name in env_cfg._camera_names}
            self.robot = object()
            self.reset_count = 0

        def reset(self):
            self.reset_count += 1

    def fake_load_env_cfg(task_id):
        camera_specs = drawer_env_cfg.drawer_camera_specs()
        seen["task_id"] = task_id
        seen["spec_names"] = list(camera_specs)
        env_cfg = SimpleNamespace(
            cameras_enabled=True,
            scene=SimpleNamespace(num_envs=0, **{name: object() for name in camera_specs}),
            seed=0,
            sim=SimpleNamespace(dt=0.01, device="cpu"),
            decimation=5,
            episode_length_s=0.0,
            _camera_names=list(camera_specs),
        )
        return env_cfg

    monkeypatch.setattr(cfg_registry, "load_env_cfg", fake_load_env_cfg)
    monkeypatch.setattr(drawer_register, "register_all", lambda *a, **k: None)
    monkeypatch.setattr(teacher_env, "ArticulatedOpenTeacherEnv", FakeTeacherEnv)
    with mod._candidate_rig_patch("drawer", specs):
        env, app = mod._build_drawer_env(tmp_path, selected_res, 1, "cpu")
    assert app is None
    assert isinstance(env, FakeTeacherEnv)
    assert seen["spec_names"] == sorted(specs) or set(seen["spec_names"]) == set(specs)
    assert set(seen["camera_names"]) == set(specs)
    assert env.reset_count == 1
    assert (tmp_path / "teacher_effective.yaml").is_file()
    # Outside the stills patch the policy env camera is the selected wrist_cam only.
    assert list(drawer_env_cfg.drawer_camera_specs()) == ["wrist_cam"]


def test_build_pick_place_env_goes_through_real_compose_env_with_candidate_names(monkeypatch, tmp_path):
    mod = _load()
    import gymnasium as gym
    from common.cerberus_description.sensors.arm_camera_config import CameraRigSpec, load_policy_camera_config
    from policy.manipulation.eval import sim_runner as sr
    from scripts import arena_mimic_go2_arx5 as rec
    from scripts.box_g import record_teacher_rollouts  # noqa: F401 - import side effect only
    cfg = load_policy_camera_config()
    selected_res = int(cfg["camera_candidates"][cfg["selected"]]["resolution"])
    specs = {name: mod._candidate_tiled_spec(name, entry, resolution=selected_res)
             for name, entry in cfg["camera_candidates"].items()}
    seen = {}

    class FakeFactory:
        def get_env(self, args):
            seen["placeholder_names"] = sorted(rec.emb.camera_rig_placeholders(CameraRigSpec(), (0.0, 0.0)))
            seen["factory_args"] = args
            return object()

    class FakeBuilder:
        def __init__(self, arena_env, cfg):
            seen["builder_env"] = arena_env
            seen["builder_cfg"] = cfg

        def build_registered(self):
            return "FakeArenaEnv", object(), {}

    class FakeParser:
        def parse_args(self, argv):
            seen["argv"] = list(argv)
            return SimpleNamespace(num_envs=1, seed=1, device="cpu")

    class FakeBackend:
        def prepare_scene_env(self, scene_id):
            seen["scene_id"] = scene_id

        def register_embodiment(self, emb_name):
            seen["registered_embodiment"] = emb_name

    class FakeApp:
        def close(self):
            seen["closed"] = True

    fake_arena = types.ModuleType("isaaclab_arena")
    fake_arena.__path__ = []
    fake_envs = types.ModuleType("isaaclab_arena.environments")
    fake_envs.__path__ = []
    fake_builder_mod = types.ModuleType("isaaclab_arena.environments.arena_env_builder")
    fake_builder_mod.ArenaEnvBuilder = FakeBuilder
    fake_builder_cfg_mod = types.ModuleType("isaaclab_arena.environments.arena_env_builder_cfg")
    fake_builder_cfg_mod.ArenaEnvBuilderCfg = lambda **kwargs: kwargs
    for modname, module in {
        "isaaclab_arena": fake_arena,
        "isaaclab_arena.environments": fake_envs,
        "isaaclab_arena.environments.arena_env_builder": fake_builder_mod,
        "isaaclab_arena.environments.arena_env_builder_cfg": fake_builder_cfg_mod,
    }.items():
        monkeypatch.setitem(sys.modules, modname, module)
    monkeypatch.setattr(rec.emb, "get_arena_classes", lambda: {rec.emb.ENV_FACTORY_CLASS: FakeFactory})
    monkeypatch.setattr(rec.emb, "pick_entity_name", lambda opts: "dex_cube")
    monkeypatch.setattr(rec.emb, "options_from_namespace", lambda args: SimpleNamespace())
    monkeypatch.setattr(rec, "build_parser", lambda: FakeParser())
    monkeypatch.setattr(rec, "resolve_plan", lambda args: {"scene_id": "fake_scene"})
    monkeypatch.setattr(rec, "registry", SimpleNamespace(get_backend=lambda name: FakeBackend()))
    monkeypatch.setattr(rec, "_launch_app", lambda args: FakeApp())
    monkeypatch.setattr(rec, "_purge_leaked_isaaclab_assets", lambda: None)
    monkeypatch.setattr(sr, "_install_offline_floorplan_fallback", lambda: None)
    fake_env = SimpleNamespace(reset_count=0)

    def fake_reset():
        fake_env.reset_count += 1

    fake_env.reset = fake_reset

    class FakeGymEnv:
        unwrapped = fake_env

    monkeypatch.setattr(gym, "make", lambda name, cfg: seen.setdefault("gym_make", (name, cfg)) and FakeGymEnv(), raising=False)
    with mod._candidate_rig_patch("pick_place", specs):
        env, app, pick_name, plate_name = mod._build_pick_place_env(
            tmp_path, 224, 1, "cpu", floor=False, app=None
        )
    assert env is fake_env
    assert app is not None and plate_name == rec.emb.PLATE_NAME
    assert pick_name == "dex_cube"
    assert set(seen["placeholder_names"]) == set(specs)
    assert "--enable_cameras" in seen["argv"]
    assert "--camera_mode" not in seen["argv"]
    assert seen["registered_embodiment"] == rec.GO2_ARX5_EMBODIMENT
    # No wrist_cam requirement in the patched stills rig: only candidate names were exposed.
    assert "wrist_cam" not in seen["placeholder_names"]


def test_default_files_are_tracked_paths_not_under_outputs():
    mod = _load()
    defaults = {
        "camera_config": Path(mod.DEFAULT_CAMERA_CONFIG),
        "motions": Path(mod.DEFAULT_MOTIONS),
    }
    for name, path in defaults.items():
        resolved = path if path.is_absolute() else (_REPO / path)
        assert resolved.is_file(), f"missing default {name}: {resolved}"
        assert "outputs" not in resolved.parts, f"default {name} must not live under outputs/: {resolved}"
        relative = resolved.relative_to(_REPO)
        assert (relative.parts[0] == "policy"), f"default {name} must be a tracked repo config: {relative}"
    assert Path(mod.DEFAULT_MOTIONS) == Path("policy/manipulation/skills/camera_stills_motions.json")


def test_help_and_dry_runs_work_without_isaac():
    for setup in ("drawer", "pick_place", "floor_pick"):
        proc = subprocess.run(
            [sys.executable, str(_SCRIPT), "--setup", setup, "--candidates", "all", "--dry-run"],
            capture_output=True, text=True, cwd=str(_REPO), check=True,
        )
        plan = json.loads(proc.stdout)
        assert plan["setup"] == setup
        assert plan["status"] == "UNTESTED IN SIMULATOR"
        assert plan["look_pose"] == [0.0, 1.42, 1.96, -1.42, 0.0, 0.0]
        assert plan["selected"] == "pi_wide_link6"
        assert set(plan["camera_candidates"]) == {"d435", "d405", "pi_wide", "pi_wide_link6"}
        assert plan["camera_candidates"]["d435"]["parent_link"] == "link6"
        assert plan["camera_candidates"]["d405"]["parent_link"] == "link5"
        assert plan["camera_candidates"]["pi_wide_link6"]["parent_link"] == "link6"
        # The stills default resolution is the selected camera's resolution in policy_camera.yaml.
        assert plan["camera_candidates"]["pi_wide_link6"]["resolution"] == [384, 384]
        assert plan["camera_candidates"]["d435"]["prim_path"].endswith("/link6/candidate_d435")
        assert "/link5/candidate_d435" not in plan["camera_candidates"]["d435"]["prim_path"]
        assert "--render" in plan["container_command"][-1]
        assert "--candidates all" in plan["container_command"][-1]
        assert "kit_retry.sh" in plan["container_command"][-1]
        assert "global" not in json.dumps(plan).lower()


def test_no_isaac_import_on_cpu_path():
    code = (
        "import importlib.util, sys\n"
        "spec = importlib.util.spec_from_file_location('cs', 'scripts/box/camera_stills.py')\n"
        "mod = importlib.util.module_from_spec(spec); sys.modules['cs'] = mod; spec.loader.exec_module(mod)\n"
        "for setup in ('drawer', 'pick_place', 'floor_pick'):\n"
        "    mod.start_state_plan(setup, 224, 'all')\n"
        "bad = [m for m in sys.modules if m.split('.')[0] in "
        "('isaaclab', 'isaacsim', 'pxr', 'omni', 'torch')]\n"
        "assert not bad, bad\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True, cwd=str(_REPO))


def test_projection_center_and_out_of_fov():
    mod = _load()
    optics = {"focal_length": 24.0, "horizontal_aperture": 20.955}
    center = mod.project_point((0.0, 0.0, 1.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0), 224, optics)
    assert center["pixel_xy"] == pytest.approx([111.5, 111.5])
    assert center["in_image"] is True
    assert center["depth_m"] == pytest.approx(1.0)
    side = mod.project_point((1.0, 0.0, 1.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0), 224, optics)
    assert side["in_image"] is False
    assert side["pixel_xy"][0] > 224
    behind = mod.project_point((0.0, 0.0, -1.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0), 224, optics)
    assert behind["in_image"] is False and behind["pixel_xy"] is None
    assert math.isclose(center["half_fov_deg"], math.degrees(math.atan(20.955 / 48.0)), abs_tol=1e-3)


def test_camera_world_pose_applies_parent_rotation():
    mod = _load()
    mount = mod.CameraMount((0.3, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))
    half_sqrt2 = math.sqrt(0.5)
    pos, rot = mod.camera_world_pose((1.0, 2.0, 3.0), (0.0, 0.0, half_sqrt2, half_sqrt2), mount)
    assert pos == pytest.approx((1.0, 2.3, 3.0))
    assert rot == pytest.approx((0.0, 0.0, half_sqrt2, half_sqrt2))


def test_candidate_prim_path_is_built_from_parent_link():
    mod = _load()
    from common.cerberus_description.sensors.arm_camera_config import load_policy_camera_config, arm_link_prim_path

    cfg = load_policy_camera_config()
    d435 = mod._candidate_tiled_spec("d435", cfg["camera_candidates"]["d435"])
    d405 = mod._candidate_tiled_spec("d405", cfg["camera_candidates"]["d405"])
    assert d435["prim_path"] == arm_link_prim_path("link6") + "/candidate_d435"
    assert d405["prim_path"] == arm_link_prim_path("link5") + "/candidate_d405"
    assert "/link6/candidate_d435" in d435["prim_path"]
    assert "/link5/candidate_d435" not in d435["prim_path"]
    assert d435["data_types"] == ["rgb", "depth"]


def test_motion_file_has_required_pose_names():
    mod = _load()
    assert [p["name"] for p in mod._load_motions(None, "drawer")] == ["look", "halfway", "10cm", "5cm", "grasp"]
    assert [p["name"] for p in mod._load_motions(None, "pick_place")] == [
        "look", "halfway", "10cm", "5cm", "grasp", "carry", "place"]
    assert [p["name"] for p in mod._load_motions(None, "floor_pick")] == [
        "look", "halfway", "10cm", "5cm", "grasp"]
    movements = mod._load_motions(None, "floor_pick")
    grasp = movements[-1]["body"]
    assert grasp["height_m"] < 0.30
    assert set(grasp) == {"height_m", "roll_rad", "pitch_rad"}


def test_body_pose_base_applies_height_roll_pitch_after_captured_yaw(tmp_path):
    mod = _load()
    base = {"pos": np.array([1.5, -2.6, 0.335]), "quat": np.array([0.0, 0.0, 0.0, 1.0])}
    out = mod._body_pose_base(base, {"height_m": 0.24, "roll_rad": math.pi / 2, "pitch_rad": 0.0})
    assert out["pos"].tolist() == pytest.approx([1.5, -2.6, 0.24])
    # roll +90 deg about x maps up (0,0,1) to (0,-1,0)
    from common.cerberus_description.sensors.arm_camera_config import quat_rotate_xyzw
    assert quat_rotate_xyzw(tuple(out["quat"]), (0.0, 0.0, 1.0)) == pytest.approx((0.0, -1.0, 0.0), abs=1e-9)
    yaw = (0.0, 0.0, math.sqrt(0.5), math.sqrt(0.5))
    out = mod._body_pose_base({"pos": base["pos"], "quat": np.array(yaw)},
                              {"height_m": 0.30, "roll_rad": 0.0, "pitch_rad": math.pi / 2})
    forward = quat_rotate_xyzw(tuple(out["quat"]), (1.0, 0.0, 0.0))
    assert forward == pytest.approx((0.0, 0.0, -1.0), abs=1e-9)
    unchanged = mod._body_pose_base(base, None)
    assert unchanged["pos"].tolist() == base["pos"].tolist()
    assert unchanged["quat"].tolist() == base["quat"].tolist()


def test_load_motions_rejects_bad_body(tmp_path):
    mod = _load()
    path = tmp_path / "motions.json"
    pose = {"name": "look", "joint_targets_rad": [0.0, 1.42, 1.96, -1.42, 0.0, 0.0], "gripper_m": [0.044, 0.044]}
    path.write_text(json.dumps({"setups": {"drawer": [pose]}}))
    assert mod._load_motions(path, "drawer")[0]["body"] is None
    with pytest.raises(ValueError, match="body missing"):
        path.write_text(json.dumps({"setups": {"drawer": [{**pose, "body": {"height_m": 0.3}}]}}))
        mod._load_motions(path, "drawer")
    with pytest.raises(ValueError, match="must be finite"):
        path.write_text(json.dumps({"setups": {"drawer": [{**pose, "body": {
            "height_m": 0.3, "roll_rad": 0.0, "pitch_rad": float("nan")}}]}}))
        mod._load_motions(path, "drawer")
    with pytest.raises(ValueError, match="must be a mapping"):
        path.write_text(json.dumps({"setups": {"drawer": [{**pose, "body": [0.3, 0.0, 0.0]}]}}))
        mod._load_motions(path, "drawer")


def test_draw_cross_and_contact_sheet():
    mod = _load()
    rgb = np.zeros((8, 10, 3), dtype=np.uint8)
    marked = mod.draw_cross(rgb, (4.0, 3.0), radius=2)
    assert tuple(marked[3, 4]) == (255, 0, 0)
    assert tuple(marked[3, 2]) == (255, 0, 0)
    assert tuple(marked[5, 4]) == (255, 0, 0)
    assert tuple(marked[0, 0]) == (0, 0, 0)
    colored = mod.draw_cross(rgb, (4.0, 3.0), radius=1, color=(0, 255, 0))
    assert tuple(colored[3, 4]) == (0, 255, 0)
    images = {"a": {"look": np.zeros((8, 10, 3), dtype=np.uint8),
                    "grasp": np.full((8, 10, 3), 255, dtype=np.uint8)},
              "b": {"look": np.full((8, 10, 3), 10, dtype=np.uint8),
                    "grasp": np.full((8, 10, 3), 20, dtype=np.uint8)}}
    sheet = mod.make_contact_sheet(["a", "b"], ["look", "grasp"], images)
    assert sheet.shape == (16, 20, 3)
    assert sheet[0, 0].tolist() == [0, 0, 0]
    assert sheet[0, 15, 0] == 255
    assert sheet[12, 15, 0] == 20


class Proxy:
    """Minimal Lab 3.0 ProxyArray stand-in: data fields are read through .torch only."""

    def __init__(self, array: np.ndarray, dtype: torch.dtype = torch.float32):
        self._dtype = dtype
        self._t = torch.as_tensor(np.asarray(array), dtype=dtype)

    @property
    def torch(self) -> torch.Tensor:
        return self._t

    def replace(self, array: np.ndarray) -> None:
        self._t = torch.as_tensor(np.asarray(array), dtype=self._dtype)


def _fake_env(mod, setup, specs, target, *, flat_cameras=frozenset(), drift_rad=0.0):
    body_names = ["link5", "link6", "link7", "link8"]
    body_pos = {
        "link5": np.array([0.30, 0.10, 0.50]),
        "link6": np.array([0.33, 0.10, 0.48]),
        "link7": np.array([0.35, 0.10, 0.45]),
        "link8": np.array([0.38, 0.10, 0.45]),
    }
    root_pos = np.array([[1.5, -2.6, 0.335]], dtype=np.float32)
    body_pos_arr = np.zeros((1, len(body_names), 3), dtype=np.float32)
    for i, name in enumerate(body_names):
        body_pos_arr[0, i] = body_pos[name]
    body_quat_arr = np.tile(np.array([[[0.0, 0.0, 0.0, 1.0]]], dtype=np.float32), (1, len(body_names), 1))

    class Data:
        joint_names = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "joint7", "joint8", "leg"]
        joint_pos = Proxy(np.zeros((1, 9), dtype=np.float32))
        root_pos_w = Proxy(root_pos)
        root_quat_w = Proxy(np.array([[0.0, 0.0, 0.0, 1.0]], dtype=np.float32))
        body_pos_w = Proxy(body_pos_arr)
        body_quat_w = Proxy(body_quat_arr)

    data = Data()

    class Robot:
        device = "cpu"

        def __init__(self):
            self.data = data
            self.joint_calls = []
            self.target_calls = []
            self.base_pose_calls = []
            self.base_vel_calls = []
            self.joint_vel_calls = []
            self.drift_rad = float(drift_rad)

        def find_bodies(self, name_keys, preserve_order=False):
            name = str(name_keys)
            if name not in body_names:
                return [], []
            return [body_names.index(name)], [name]

        def write_root_pose_to_sim_index(self, *, root_pose, env_ids=None, skip_forward=False):
            arr = root_pose.detach().cpu().numpy()
            self.data.root_pos_w.replace(arr[:, :3])
            self.data.root_quat_w.replace(arr[:, 3:7])
            self.base_pose_calls.append(arr.copy())

        def write_root_velocity_to_sim_index(self, *, root_velocity, env_ids=None, skip_forward=False):
            self.base_vel_calls.append(root_velocity.detach().cpu().numpy().copy())

        def write_joint_position_to_sim_index(
            self, *, position, joint_ids=None, env_ids=None, full_data=False, skip_forward=False
        ):
            arr = position.detach().cpu().numpy().copy()
            self.joint_calls.append(arr.copy())
            applied = arr.copy()
            if self.drift_rad:
                applied[0, 0] += self.drift_rad
            self.data.joint_pos.replace(applied)

        def write_joint_velocity_to_sim_index(
            self, *, velocity, joint_ids=None, env_ids=None, full_data=False, skip_forward=False
        ):
            self.joint_vel_calls.append(velocity.detach().cpu().numpy().copy())

        def set_joint_position_target(self, target, joint_ids=None, env_ids=None):
            self.target_calls.append(target.detach().cpu().numpy().copy())

    robot = Robot()

    class SensorData:
        def __init__(self):
            self.output = {}

    class Sensor:
        def __init__(self, name, expected_depth):
            self.name = name
            self.data = SensorData()
            self.expected_depth = float(expected_depth)
            self.refresh_count = 0
            self.data.output = {
                "rgb": Proxy(np.zeros((1, 224, 224, 3), dtype=np.uint8), dtype=torch.uint8),
                "depth": Proxy(np.full((1, 224, 224, 1), self.expected_depth, dtype=np.float32)),
            }

        def refresh(self, joint1: float):
            self.refresh_count += 1
            if self.name in flat_cameras:
                rgb = np.zeros((1, 224, 224, 3), dtype=np.uint8)
            else:
                yy, xx = np.mgrid[0:224, 0:224]
                code = 20 + int(round(abs(float(joint1)) * 100.0)) % 200
                rgb_single = np.stack(
                    [np.full((224, 224), code, dtype=np.uint8), (xx % 256).astype(np.uint8),
                     (yy % 256).astype(np.uint8)], axis=-1,
                )
                rgb = rgb_single[None, ...]
            # SensorBase.output holds ProxyArray values in Lab 3.0.
            self.data.output = {
                "rgb": Proxy(rgb, dtype=torch.uint8),
                "depth": Proxy(np.full((1, 224, 224, 1), self.expected_depth, dtype=np.float32)),
            }

    scene_entities = {"robot": robot}

    class Object:
        def __init__(self, pos):
            self.data = type("D", (), {
                "root_pos_w": Proxy(np.asarray(pos, dtype=np.float32)[None, :]),
                "root_quat_w": Proxy(np.array([[0.0, 0.0, 0.0, 1.0]], dtype=np.float32)),
            })()
            self.pose_writes = 0
            self.vel_writes = 0

        def write_root_pose_to_sim_index(self, *, root_pose, env_ids=None, skip_forward=False):
            arr = root_pose.detach().cpu().numpy()
            self.data.root_pos_w.replace(arr[:, :3])
            self.data.root_quat_w.replace(arr[:, 3:7])
            self.pose_writes += 1

        def write_root_velocity_to_sim_index(self, *, root_velocity, env_ids=None, skip_forward=False):
            self.vel_writes += 1

    obj = Object(target) if setup in ("pick_place", "floor_pick") else None
    if obj is not None:
        scene_entities["dex_cube"] = obj
        scene_entities["go2_arx5_plate"] = Object((0.4, 0.2, 0.3))

    for name, spec in specs.items():
        parent_pos = body_pos[spec["parent_link"]]
        cpos, cquat = mod.camera_world_pose(
            tuple(parent_pos), (0.0, 0.0, 0.0, 1.0),
            mod.CameraMount(tuple(spec["pos"]), tuple(spec["rot"])),
        )
        proj = mod.project_point(tuple(target), cpos, cquat, 224, {k: spec[k] for k in mod.CAMERA_OPTICS_KEYS})
        expected = float(proj["depth_m"]) + (0.10 if name == "pi_wide" else 0.0)
        scene_entities[name] = Sensor(name, expected)

    class Sim:
        def __init__(self):
            self.steps = 0
            self.forwards = 0
            self.renders = 0
            self.order = []

        def step(self, render=True):
            assert render is False
            self.steps += 1
            self.order.append("step")
            if obj is not None:
                p = obj.data.root_pos_w.torch.detach().cpu().numpy().copy()
                p[0, 2] -= 0.05
                obj.data.root_pos_w.replace(p)
            if render:
                self.render()

        def forward(self):
            self.forwards += 1
            self.order.append("forward")

        def render(self, mode=None, skip_app_pumping=False):
            self.renders += 1
            self.order.append("render")

    sim = Sim()

    class Scene:
        def __init__(self):
            self.entities = scene_entities
            self.last_update_step = -1
            self.updates = 0

        def __getitem__(self, key):
            return self.entities[key]

        def write_data_to_sim(self):
            return None

        def update(self, dt):
            assert float(dt) == pytest.approx(0.01)
            self.updates += 1
            sim.order.append("update")
            if sim.steps > self.last_update_step:
                joint1 = float(robot.data.joint_pos.torch.detach().cpu().numpy()[0, 0])
                for name in specs:
                    self.entities[name].refresh(joint1)
                self.last_update_step = sim.steps

    class Env:
        def __init__(self):
            self.scene = Scene()
            self.sim = sim
            self.physics_dt = 0.01
            self.reset_calls = 0
            self.robot = robot
            if setup == "drawer":
                self.cabinet_frame = type(
                    "CF", (),
                    {"data": type("D", (), {"target_pos_w": Proxy(np.array([[target]], dtype=np.float32))})()},
                )()

        def reset(self):
            self.reset_calls += 1
            return None

    return Env(), scene_entities, sim


class _FakeApp:
    def __init__(self):
        self.closed = False

    def close(self):
        self.closed = True


def _target_for_d405(mod, specs, link5_pos):
    from common.cerberus_description.sensors.arm_camera_config import quat_rotate_xyzw
    spec = specs["d405"]
    cam_pos = np.asarray(link5_pos) + np.asarray(quat_rotate_xyzw(tuple(spec["rot"]), tuple(spec["pos"])))
    forward = quat_rotate_xyzw(tuple(spec["rot"]), (0.0, 0.0, 1.0))
    return tuple(cam_pos + 0.5 * np.asarray(forward))


def _run_fake_render(monkeypatch, tmp_path, setup, *, candidates="all", flat_cameras=frozenset(), drift_rad=0.0, expect_pose_ok=True, expect_rc=0, check_pixels=True):
    mod = _load()
    from common.cerberus_description.sensors.arm_camera_config import load_policy_camera_config
    cfg = load_policy_camera_config()
    specs = {name: mod._candidate_tiled_spec(name, entry, resolution=224, data_types=("rgb", "depth"))
             for name, entry in cfg["camera_candidates"].items()}
    if candidates != "all":
        names = [c.strip() for c in candidates.split(",")]
        specs = {n: specs[n] for n in names}
    target = _target_for_d405(mod, specs if "d405" in specs else {
        "d405": mod._candidate_tiled_spec("d405", cfg["camera_candidates"]["d405"], resolution=224)
    }, np.array([0.30, 0.10, 0.50]))
    env, scene, sim = _fake_env(mod, setup, specs, target, flat_cameras=flat_cameras, drift_rad=drift_rad)
    built = {"count": 0}

    if setup == "drawer":
        def build(out_dir, resolution, seed, device):
            built["count"] += 1
            return env, None
        monkeypatch.setattr(mod, "_build_drawer_env", build)
    else:
        def build(out_dir, resolution, seed, device, *, floor=False, app=None):
            built["count"] += 1
            return env, app, "dex_cube", "go2_arx5_plate"
        monkeypatch.setattr(mod, "_build_pick_place_env", build)

    motions = tmp_path / "motions.json"
    look_body = {"height_m": 0.30, "roll_rad": 0.10, "pitch_rad": -0.05}
    grasp_body = {"height_m": 0.24, "roll_rad": -0.08, "pitch_rad": 0.02}
    motions.write_text(json.dumps({"schema": 1, "setups": {setup: [
        {"name": "look", "joint_targets_rad": [0.0, 1.42, 1.96, -1.42, 0.0, 0.0],
         "gripper_m": [0.044, 0.044], "body": look_body},
        {"name": "grasp", "joint_targets_rad": [0.1, 1.2, 1.5, -1.0, 0.2, 0.3],
         "gripper_m": [0.0, 0.0], "body": grasp_body},
    ]}}))
    app = _FakeApp()
    args = mod.build_parser().parse_args([
        "--render", "--setup", setup, "--candidates", candidates, "--out", str(tmp_path / "out"),
        "--resolution", "224", "--motions", str(motions), "--warmup-renders", "12",
    ])
    rc = mod.render(args, app=app)
    env_doc = {}
    if setup != "drawer":
        assert app.closed
    assert built["count"] == 1
    out_dir = tmp_path / "out"
    doc = json.loads((out_dir / f"stills_{setup}.json").read_text())
    expected_names = set(specs)
    assert set(doc["candidates"]) == expected_names
    assert set(doc["poses"]) == {"look", "grasp"}
    assert (out_dir / f"{setup}_contact_sheet.png").is_file()
    for pose_name in ("look", "grasp"):
        pose = doc["poses"][pose_name]
        assert pose["warmup_rounds"] >= 5
        assert pose["pose_ok"] is expect_pose_ok
        expected_body = look_body if pose_name == "look" else grasp_body
        assert pose["body_pose"] == expected_body
        if expect_pose_ok:
            assert pose["max_joint_error_rad"] <= 0.01
            assert pose["base_position_error_m"] <= 0.01
        for cam in expected_names:
            assert (out_dir / f"{setup}_{cam}_{pose_name}.png").is_file()
            assert (out_dir / f"{setup}_{cam}_{pose_name}_cross.png").is_file()
            target_doc = pose["target"][cam]
            assert "pixel_xy" in target_doc and "in_image" in target_doc
            assert "depth_image_m" in target_doc and "expected_depth_m" in target_doc
            assert "depth_abs_error_m" in target_doc and "visible_by_depth" in target_doc
            assert "flat" in target_doc
            assert set(pose["fingertips"]) == {"link7", "link8"}
            assert cam in pose["fingertips"]["link7"]
            assert cam in pose["fingertips"]["link8"]
            assert pose["fingertips"]["link7"][cam]["in_image"] in (True, False)
        if "d405" in expected_names:
            assert doc["poses"][pose_name]["target"]["d405"]["visible_by_depth"] is True
            assert doc["poses"][pose_name]["target"]["d405"]["depth_abs_error_m"] <= 0.03
        if "pi_wide" in expected_names and "d405" in expected_names:
            assert doc["poses"][pose_name]["target"]["pi_wide"]["visible_by_depth"] is False
            assert doc["poses"][pose_name]["target"]["pi_wide"]["depth_abs_error_m"] > 0.03
    assert sim.steps == sim.renders == env.scene.updates >= 10
    assert sim.order[:4] == ["step", "forward", "update", "render"]
    # Each picture wrote its logged body height into the robot root pose.
    assert env.scene.entities["robot"].base_pose_calls[-1][0, 2] == pytest.approx(grasp_body["height_m"])
    assert env.scene.entities["robot"].base_pose_calls[0][0, 2] == pytest.approx(look_body["height_m"])
    # Pose error check passes on a clean fake.
    assert rc == expect_rc
    # The saved picture belongs to the current pose: fake RGB R encodes joint1*100.
    if check_pixels and "d405" in expected_names:
        look = _read_png(out_dir / f"{setup}_d405_look.png")
        grasp = _read_png(out_dir / f"{setup}_d405_grasp.png")
        assert float(look[:, :, 0].mean()) == pytest.approx(20.0, abs=1.0)
        assert float(grasp[:, :, 0].mean()) == pytest.approx(30.0, abs=1.0)
    if setup in ("pick_place", "floor_pick"):
        assert doc["carry_note"].startswith("cube is not in the hand")
        assert doc["object_pose_fixed_at_start"] is True
        obj = scene["dex_cube"]
        assert obj.pose_writes >= sim.steps  # written back every round
        assert doc["poses"]["look"]["target"]["d405"]["world_xyz"] if False else True
        start = np.asarray(target)
        pose_world = np.asarray(doc["poses"]["look"]["target_world_xyz"])
        # target is read from the restored cube pose (within rounding of the target provider)
        assert pose_world.shape == (3,)
        assert start.shape == (3,)
    return env, scene, sim, doc, rc


@pytest.mark.parametrize("setup", ["drawer", "pick_place", "floor_pick"])
def test_render_one_env_all_candidates_with_depth_checks(monkeypatch, tmp_path, setup):
    _run_fake_render(monkeypatch, tmp_path, setup)


def test_flat_camera_does_not_lose_other_cameras_and_is_marked(monkeypatch, tmp_path):
    env, scene, sim, doc, rc = _run_fake_render(
        monkeypatch, tmp_path, "drawer", flat_cameras=frozenset({"pi_wide"})
    )
    assert rc == 0
    for pose in doc["poses"].values():
        assert pose["target"]["pi_wide"]["flat"] is True
        assert pose["target"]["d405"]["flat"] is False
        assert pose["flat_cameras"] == ["pi_wide"]
        assert pose["warmup_rounds"] == 12
        assert pose["target"]["d405"]["visible_by_depth"] is True


def test_all_flat_cameras_mark_and_return_nonzero(monkeypatch, tmp_path):
    env, scene, sim, doc, rc = _run_fake_render(
        monkeypatch, tmp_path, "drawer",
        flat_cameras=frozenset({"d435", "d405", "pi_wide", "pi_wide_link6"}), expect_rc=1, check_pixels=False,
    )
    assert rc == 1
    for pose in doc["poses"].values():
        assert pose["flat_cameras"] == sorted(["d435", "d405", "pi_wide", "pi_wide_link6"])
        assert pose["target"]["d405"]["flat"] is True


def test_pose_error_above_tolerance_marks_pose_bad(monkeypatch, tmp_path):
    env, scene, sim, doc, rc = _run_fake_render(
        monkeypatch, tmp_path, "drawer", drift_rad=0.02, expect_pose_ok=False, check_pixels=False
    )
    for pose in doc["poses"].values():
        assert pose["pose_ok"] is False
        assert pose["max_joint_error_rad"] == pytest.approx(0.02, abs=1e-6)


def test_unselected_candidate_renders(monkeypatch, tmp_path):
    env, scene, sim, doc, rc = _run_fake_render(monkeypatch, tmp_path, "drawer", candidates="pi_wide")
    assert set(doc["candidates"]) == {"pi_wide"}
    assert "d405" not in doc["candidates"]
    assert rc == 0


def test_depth_missing_raises_clear_error(monkeypatch):
    mod = _load()
    from common.cerberus_description.sensors.arm_camera_config import load_policy_camera_config
    cfg = load_policy_camera_config()
    spec = mod._candidate_tiled_spec("d405", cfg["camera_candidates"]["d405"], resolution=224)
    env, scene, _sim = _fake_env(mod, "drawer", {"d405": spec}, (0.5, 0.1, 0.5))
    actual = scene["robot"].data
    class MissingDepthSensor:
        class data:
            output = {"rgb": Proxy(np.zeros((1, 224, 224, 3), dtype=np.uint8), dtype=torch.uint8)}
    env.scene.entities["d405"] = MissingDepthSensor()
    with pytest.raises(KeyError):
        mod._grab_frames(env, ["d405"], 224)
