"""CPU-torch tests comparing env math against the REAL Isaac Lab 3.0 isaaclab.utils.math.

Loads ``data/ref/IsaacLab-v3.0.0/source/isaaclab/isaaclab/utils/math.py`` directly by path (no
simulator, no isaaclab package __init__ / omni / lazy_loader needed: that file only imports torch,
numpy and stdlib).  Skips when the reference tree or torch is absent (laptop default env).  Everything
here is CPU torch only; simulator behavior remains UNTESTED IN SIMULATOR.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import pytest

_ENV = Path(__file__).resolve().parent.parent
_REPO = Path(__file__).resolve().parents[6]
_REF_MATH = (
    _REPO.parent
    / "cerberus-robotics"
    / "data"
    / "ref"
    / "IsaacLab-v3.0.0"
    / "source"
    / "isaaclab"
    / "isaaclab"
    / "utils"
    / "math.py"
)

pytestmark = pytest.mark.skipif(
    not _REF_MATH.is_file(), reason="Isaac Lab 3.0 ref math.py absent"
)

torch = pytest.importorskip("torch")


def _load_path(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _real_math():
    name = "_jenv_real_isaaclab_math"
    if name in sys.modules:
        return sys.modules[name]
    return _load_path(name, _REF_MATH)


def _torch_ops():
    path = _REPO / "policy/locomotion/tasks/arm_aware_v2/torch_ops.py"
    return _load_path("_jenv_real_test_torch_ops", path)


def _load_height_scan():
    pkg = sys.modules.get("_jenv_real_env_pkg")
    if pkg is None:
        pkg = types.ModuleType("_jenv_real_env_pkg")
        pkg.__path__ = [str(_ENV)]
        sys.modules[pkg.__name__] = pkg
        arr = types.ModuleType("_jenv_real_env_pkg.array_ops")
        arr_path = _ENV / "array_ops.py"
        arr_spec = importlib.util.spec_from_file_location("_jenv_real_env_pkg.array_ops", arr_path)
        arr = importlib.util.module_from_spec(arr_spec)
        sys.modules[arr_spec.name] = arr
        arr_spec.loader.exec_module(arr)
        tasks_pkg = types.ModuleType("_jenv_real_env_pkg.tasks")
        tasks_pkg.__path__ = [str(_ENV / "tasks")]
        sys.modules[tasks_pkg.__name__] = tasks_pkg
    return _load_path("_jenv_real_env_pkg.tasks.height_scan_math", _ENV / "tasks/height_scan_math.py")


def _quat_from_euler(real, roll: float, pitch: float, yaw: float):
    return real.quat_from_euler_xyz(
        torch.tensor([roll], dtype=torch.float64),
        torch.tensor([pitch], dtype=torch.float64),
        torch.tensor([yaw], dtype=torch.float64),
    )


def test_real_math_xyzw_and_env_mid360_offset_literal():
    real = _real_math()
    ops = _torch_ops()
    # Env Mid360 offset rot=(1,0,0,0) in Lab 3.0 xyzw is 180 deg about x.
    q = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float64)
    v = torch.tensor([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]], dtype=torch.float64)
    rotated = real.quat_apply(q, v)
    expected = torch.tensor([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]], dtype=torch.float64)
    assert torch.allclose(rotated, expected, atol=1e-12)
    # The JEPLO wxyz literal reinterpreted in xyzw would rotate y->? and x->-x (wrong for env literal).
    old_as_xyzw = torch.tensor([[0.0, 1.0, 0.0, 0.0]], dtype=torch.float64)
    assert torch.allclose(
        real.quat_apply(old_as_xyzw, v[:1]), torch.tensor([[0.0, 1.0, 0.0]], dtype=torch.float64)
    )
    # Our torch_ops matrix matches the real matrix_from_quat; arm_occlusion xyzw->wxyz matches too
    assert torch.allclose(ops.quat_to_matrix(q), real.matrix_from_quat(q), atol=1e-12)
    ao = _load_path("_jenv_real_ao", _ENV / "sensor/arm_occlusion.py")
    wxyz = ao.xyzw_to_wxyz((1.0, 0.0, 0.0, 0.0))
    assert wxyz == (0.0, 1.0, 0.0, 0.0)
    blocking = _load_path(
        "_jenv_real_blocking",
        _REPO / "policy/locomotion/analysis/arm_lidar_blocking/blocking.py",
    )
    np.testing.assert_allclose(
        blocking.quat_wxyz_to_matrix(wxyz), real.matrix_from_quat(q)[0].numpy(), atol=1e-12
    )


def test_real_math_quat_helpers_match_env_torch_ops():
    real = _real_math()
    ops = _torch_ops()
    q = _quat_from_euler(real, 0.15, -0.22, 0.7)
    v = torch.tensor([[1.0, 2.0, -0.5], [-0.3, 0.8, 1.4]], dtype=torch.float64)
    assert torch.allclose(ops.quat_to_matrix(q), real.matrix_from_quat(q), atol=1e-12)
    assert torch.allclose(ops.quat_rotate_inverse(q, v), real.quat_apply_inverse(q, v), atol=1e-12)
    roll, pitch, yaw = ops.euler_xyz_from_quat_xyzw(q)
    r_real, p_real, y_real = real.euler_xyz_from_quat(q)
    assert torch.allclose(roll, r_real, atol=1e-10)
    assert torch.allclose(pitch, p_real, atol=1e-10)
    assert torch.allclose(yaw, y_real, atol=1e-10)
    # yaw code path: yaw-only quaternion and yaw_quat agree with real quat_apply_yaw
    yaw_quat = real.quat_from_euler_xyz(
        torch.zeros(1, dtype=torch.float64), torch.zeros(1, dtype=torch.float64), yaw
    )
    assert torch.allclose(yaw_quat, real.yaw_quat(q), atol=1e-10)
    assert torch.allclose(real.quat_apply_yaw(q, v), real.quat_apply(yaw_quat, v), atol=1e-12)


def _install_fake_isaaclab(real):
    pkg = types.ModuleType("isaaclab")
    pkg.__path__ = []
    utils = types.ModuleType("isaaclab.utils")
    utils.__path__ = []
    utils.math = real
    assets = types.ModuleType("isaaclab.assets")

    class Articulation:  # typing-only for import; never instantiated
        pass

    assets.Articulation = Articulation
    pkg.utils = utils
    pkg.assets = assets
    old = {k: sys.modules.get(k) for k in ("isaaclab", "isaaclab.utils", "isaaclab.utils.math", "isaaclab.assets")}
    sys.modules["isaaclab"] = pkg
    sys.modules["isaaclab.utils"] = utils
    sys.modules["isaaclab.utils.math"] = real
    sys.modules["isaaclab.assets"] = assets
    return old


def _restore_modules(old):
    for k, v in old.items():
        if v is None:
            sys.modules.pop(k, None)
        else:
            sys.modules[k] = v


class _Proxy:
    def __init__(self, tensor):
        self.torch = tensor


def test_real_math_spherical_depth_generator_path_with_known_rotation():
    real = _real_math()
    old = _install_fake_isaaclab(real)
    try:
        pkg = types.ModuleType("_jenv_real_sensor_pkg")
        pkg.__path__ = [str(_ENV / "sensor")]
        sys.modules[pkg.__name__] = pkg
        _load_path("_jenv_real_sensor_pkg.depth_noise", _ENV / "sensor/depth_noise.py")
        sdg = _load_path(
            "_jenv_real_sensor_pkg.spherical_depth_generator",
            _ENV / "sensor/spherical_depth_generator.py",
        )
        depth_math = _load_path("_jenv_real_depth_math", _ENV / "sensor/spherical_depth_math.py")

        v_fov, h_fov, V, H = (-4.5, 45.5), (-60.0, 60.0), 25, 60
        # Known root pose from real Euler quaternion + env Mid360 mount (xyzw offset rot 180 about x)
        root_pos = torch.tensor([[1.0, -2.0, 0.4]], dtype=torch.float32)
        root_quat = real.quat_from_euler_xyz(
            torch.tensor([0.12], dtype=torch.float32),
            torch.tensor([-0.08], dtype=torch.float32),
            torch.tensor([0.6], dtype=torch.float32),
        )
        offset_pos = torch.tensor([0.275, 0.0, 0.148], dtype=torch.float32)
        offset_rot = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32)
        pos_w = root_pos + real.quat_apply(root_quat, offset_pos.unsqueeze(0))
        quat_w = real.quat_mul(root_quat, offset_rot.unsqueeze(0))

        # One point per pixel bin at varying ranges in sensor frame. The JEPLO binning is
        # round((theta - fov_low) / res), so bin k is centred on angle fov_low + k*res.
        h_res = np.deg2rad(h_fov[1] - h_fov[0]) / H
        v_res = np.deg2rad(v_fov[1] - v_fov[0]) / V
        h_angles = np.deg2rad(h_fov[0]) + np.arange(H) * h_res
        v_angles = np.deg2rad(v_fov[0]) + np.arange(V) * v_res
        vv, hh = np.meshgrid(v_angles, h_angles, indexing="ij")
        dirs_b = np.stack([np.cos(vv) * np.cos(hh), np.cos(vv) * np.sin(hh), np.sin(vv)], axis=-1)
        ranges = (0.6 + 1.1 * ((np.arange(V * H).reshape(V, H) % 17) / 16.0)).astype(np.float32)
        points_b = (dirs_b * ranges[..., None]).reshape(1, V * H, 3)
        points_b_t = torch.tensor(points_b, dtype=torch.float32)
        # World points using the REAL math quat_apply with sensor pose
        points_w = pos_w[:, None, :] + real.quat_apply(quat_w[:, None, :], points_b_t)

        offset_cfg = types.SimpleNamespace(pos=tuple(offset_pos.tolist()), rot=tuple(offset_rot.tolist()))
        pattern_cfg = types.SimpleNamespace(
            vertical_fov_deg=v_fov, horizontal_fov_deg=h_fov, vertical_num_rays=V, horizontal_num_rays=H
        )
        scanner = types.SimpleNamespace(
            cfg=types.SimpleNamespace(
                pattern_cfg=pattern_cfg, offset=offset_cfg, max_distance=2.0
            ),
            data=types.SimpleNamespace(ray_hits_w=_Proxy(points_w)),
        )
        robot = types.SimpleNamespace(
            data=types.SimpleNamespace(
                root_pos_w=_Proxy(root_pos),
                root_quat_w=_Proxy(root_quat),
            )
        )
        gen = sdg.SphericalDepthGenerator(
            scanner=scanner,
            robot=robot,
            num_envs=1,
            device="cpu",
            num_stacked=1,
            update_freq=1,
            noise_std=0.0,
            bottom_dropout_fraction=0.0,
            occlusion_level=None,
        )
        gen_pos, gen_quat = gen._get_sensor_pose_w()
        assert torch.allclose(gen_pos, pos_w, atol=1e-5)
        assert torch.allclose(gen_quat, quat_w, atol=1e-5)

        grid = gen._project_to_spherical_grid()  # metres, (1,V,H)
        expected_grid = torch.tensor(ranges.reshape(1, V, H), dtype=grid.dtype)
        assert torch.allclose(grid, expected_grid, atol=1e-4)
        # numpy spherical_depth_math agrees on the sensor-frame binning
        grid_np = depth_math.bin_points_to_spherical_grid(points_b, v_fov, h_fov, V, H, 2.0)
        np.testing.assert_allclose(grid.numpy(), grid_np, rtol=1e-5, atol=1e-5)
        scan = gen._process_scan(grid)
        scan_np = depth_math.normalize_depth_scan(grid_np, 2.0, noise_std=0.0, bottom_dropout_fraction=0.0)
        np.testing.assert_allclose(scan.numpy(), scan_np, rtol=1e-6, atol=1e-6)
    finally:
        _restore_modules(old)


def test_real_math_height_scan_yaw_alignment():
    real = _real_math()
    hm = _load_height_scan()
    root_pos = torch.tensor([[1.0, -2.0, 0.4]], dtype=torch.float64)
    root_quat = _quat_from_euler(real, 0.1, -0.05, 0.65)
    # Local height-scanner grid hits in root frame (x, y, z relative to root)
    xs = torch.linspace(-0.5, 0.5, 20, dtype=torch.float64)
    ys = torch.linspace(-0.4, 0.4, 15, dtype=torch.float64)
    gx, gy = torch.meshgrid(xs, ys, indexing="ij")
    local = torch.stack([gx, gy, torch.full_like(gx, -0.1)], dim=-1).reshape(1, -1, 3)
    # ray_alignment="yaw": real.quat_apply_yaw rotates the local grid by root yaw only
    yaw_quat = real.yaw_quat(root_quat)
    assert torch.allclose(real.quat_apply_yaw(root_quat, local), real.quat_apply(yaw_quat, local), atol=1e-12)
    hits_w = root_pos[:, None, :] + real.quat_apply(yaw_quat[:, None, :], local)
    got = hm.height_scan_features(hits_w, root_pos)
    # z delta = -0.1 across all rays; height features = -0.05
    assert torch.allclose(got, torch.full_like(got, -0.05), atol=1e-10)
    np.testing.assert_allclose(
        hm.height_scan_features(hits_w.numpy(), root_pos.numpy()), got.numpy(), atol=1e-10
    )
    # Roll/pitch change the rotated local z too; height features follow the actual world z ray hits.
    full_hits = root_pos[:, None, :] + real.quat_apply(root_quat[:, None, :], local)
    full_expected = torch.clamp(full_hits[..., 2] - root_pos[:, 2:3], min=-2.0, max=2.0) * 0.5
    assert not torch.allclose(full_hits[..., 2], hits_w[..., 2])
    assert torch.allclose(hm.height_scan_features(full_hits, root_pos), full_expected, atol=1e-10)


def test_real_math_event_functions_with_stub_env():
    real = _real_math()
    old = _install_fake_isaaclab(real)
    try:
        events = _load_path("_jenv_real_events", _ENV / "tasks/go2_loco_events.py")
        n = 3

        class _RobotData:
            default_root_state = _Proxy(
                torch.tensor(
                    [[0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]] * n,
                    dtype=torch.float32,
                )
            )

        class _Robot:
            data = _RobotData()

            def __init__(self):
                self.written_pose = None
                self.written_vel = None

            def write_root_pose_to_sim_index(self, root_pose, env_ids):
                self.written_pose = (root_pose.clone(), env_ids.clone())

            def write_root_velocity_to_sim_index(self, root_velocity, env_ids):
                self.written_vel = (root_velocity.clone(), env_ids.clone())

        robot = _Robot()
        env = types.SimpleNamespace(
            device="cpu",
            num_envs=n,
            _robot=robot,
            _motor_zero_offset=None,
            _num_actions=12,
            _env_goals=torch.tensor(
                [[[1.0, 2.0, 0.5], [9.0, 9.0, 9.0]]] * n, dtype=torch.float32
            ),
            _direct_command_terrain_mask=torch.tensor([False, True, False]),
            _waypoint_command_terrain_mask=torch.tensor([True, False, False]),
            _terrain=types.SimpleNamespace(
                env_origins=torch.tensor([[10.0, 20.0, 0.1], [30.0, 40.0, 0.2], [-5.0, -6.0, 0.3]])
            ),
        )
        env_ids = torch.tensor([0, 1, 2])
        events.reset_root_state_uniform(
            env,
            env_ids,
            pose_range={"x": (0.0, 0.0), "y": (0.0, 0.0), "z": (0.0, 0.0), "yaw": (0.0, 0.0)},
            velocity_range={},
        )
        pose, ids = robot.written_pose
        vel, _ = robot.written_vel
        assert torch.equal(ids, env_ids)
        # env0 waypoint: zero offsets, origin from _env_goals; env1 direct: terrain origin; env2 normal
        np.testing.assert_allclose(pose[0, :3].numpy(), [1.0, 2.0, 0.5 + 0.4], atol=1e-6)
        np.testing.assert_allclose(pose[1, :3].numpy(), [30.0, 40.0, 0.2 + 0.4], atol=1e-6)
        np.testing.assert_allclose(pose[2, :3].numpy(), [1.0, 2.0, 0.5 + 0.4], atol=1e-6)
        # identity rotations since zero pose offsets
        np.testing.assert_allclose(pose[:, 3:7].numpy(), [[0, 0, 0, 1]] * n, atol=1e-6)
        np.testing.assert_allclose(vel.numpy(), np.zeros((n, 6)), atol=1e-6)

        # non-zero yaw offset with known angle uses real quat_mul/quat_from_euler_xyz
        yaw = 0.4
        events.reset_root_state_uniform(
            env,
            torch.tensor([2]),
            pose_range={"yaw": (yaw, yaw)},
            velocity_range={"yaw": (0.5, 0.5)},
        )
        pose, _ = robot.written_pose
        expected_q = real.quat_from_euler_xyz(
            torch.tensor([0.0]), torch.tensor([0.0]), torch.tensor([yaw])
        )
        assert torch.allclose(pose[0, 3:7], expected_q[0], atol=1e-6)
        assert torch.allclose(robot.written_vel[0][0, 5], torch.tensor(0.5), atol=1e-6)

        # randomize_motor_zero_offset writes only env_ids within range
        events.randomize_motor_zero_offset(env, env_ids=torch.tensor([0, 2]), offset_range=(-0.01, 0.01))
        assert env._motor_zero_offset.shape == (n, 12)
        assert torch.all(env._motor_zero_offset[0].abs() <= 0.01)
        assert torch.all(env._motor_zero_offset[2].abs() <= 0.01)
        assert torch.all(env._motor_zero_offset[1] == 0.0)
    finally:
        _restore_modules(old)
