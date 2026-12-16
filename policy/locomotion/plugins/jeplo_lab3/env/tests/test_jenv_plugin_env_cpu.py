"""CPU tests for the JEPLO Lab 3.0 env port (pure numpy/torch-free parts + static checks).

No torch / isaaclab / gymnasium available on the laptop: simulator-only modules are checked by
compilation and source/AST assertions; pure modules are imported through a synthetic package
hierarchy so ``policy/locomotion/__init__.py`` (which imports isaaclab_tasks) is not executed.
"""

from __future__ import annotations

import ast
import importlib
import math
import sys
import types
from pathlib import Path

import numpy as np
import pytest

_ENV = Path(__file__).resolve().parent.parent
_REPO = Path(__file__).resolve().parents[6]


def _install_fake_pkg(tmp_name: str = "jenv_pkg"):
    """Create lightweight package modules for env/ and subpackages under a neutral top name."""
    if tmp_name in sys.modules:
        return sys.modules[tmp_name]
    mapping = {
        tmp_name: _ENV,
        f"{tmp_name}.sensor": _ENV / "sensor",
        f"{tmp_name}.tasks": _ENV / "tasks",
        f"{tmp_name}.terrain": _ENV / "terrain",
        f"{tmp_name}.motor": _ENV / "motor",
        f"{tmp_name}.assets": _ENV / "assets",
    }
    root = None
    for name, path in mapping.items():
        pkg = types.ModuleType(name)
        pkg.__path__ = [str(path)]
        sys.modules[name] = pkg
        if root is None:
            root = pkg
    return root


def _load(mod: str):
    _install_fake_pkg()
    return importlib.import_module(f"jenv_pkg.{mod}")


@pytest.fixture(autouse=True)
def _fake_pkg():
    _install_fake_pkg()
    yield


# --------------------------------------------------------------------------- compile / static
def _env_py_files():
    return sorted(p for p in _ENV.rglob("*.py") if "__pycache__" not in p.parts)


def test_all_env_files_compile():
    files = _env_py_files()
    assert len(files) >= 15
    for path in files:
        compile(path.read_text(encoding="utf-8"), str(path), "exec")


def test_previously_unported_simulator_files_are_labelled_untested():
    names = [
        "sensor/mid360_raycaster.py",
        "sensor/spherical_depth_generator.py",
        "sensor/livox_scan_generator.py",
        "sensor/lidar_pattern.py",
        "sensor/depth_noise.py",
        "motor/random_dc_motor.py",
        "assets/unitree_actuator.py",
        "tasks/go2_loco_env.py",
        "tasks/go2_loco_env_cfg.py",
        "tasks/go2_loco_events.py",
        "terrain/parkour_terrain_importer.py",
        "terrain/parkour_terrain_generator.py",
    ]
    for rel in names:
        text = (_ENV / rel).read_text(encoding="utf-8")
        assert "UNTESTED IN SIMULATOR" in text, rel


def test_mid360_raycaster_avoids_factory_base():
    src = (_ENV / "sensor/mid360_raycaster.py").read_text(encoding="utf-8")
    assert "isaaclab_physx" in src and "_PhysxRayCaster" in src
    assert "from isaaclab.sensors import RayCaster" not in src
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "Mid360RayCaster":
            bases = [ast.unparse(b) for b in node.bases]
            assert bases == ["_PhysxRayCaster"], bases


def test_mid360_offset_is_xyzw_180_about_x():
    src = (_ENV / "tasks/go2_loco_env_cfg.py").read_text(encoding="utf-8")
    assert "rot=(1.0, 0.0, 0.0, 0.0)" in src
    assert "rot=(0.0, 1.0, 0.0, 0.0)" not in src


def test_quaternion_literal_meaning_with_known_rotation():
    """Pure-numpy check: xyzw (1,0,0,0) is 180 deg about x; (0,1,0,0) is 180 deg about y."""

    def rot(q, v):
        x, y, z, w = q
        # rotate vector using quaternion formula (xyzw)
        qv = np.array([x, y, z])
        v = np.asarray(v, dtype=float)
        t = 2.0 * np.cross(qv, v)
        return v + w * t + np.cross(qv, t)

    new_literal = (1.0, 0.0, 0.0, 0.0)  # xyzw 180 deg about x
    old_literal_as_xyzw = (0.0, 1.0, 0.0, 0.0)  # what JEPLO's wxyz literal means in xyzw
    np.testing.assert_allclose(rot(new_literal, [0, 1, 0]), [0, -1, 0], atol=1e-12)
    np.testing.assert_allclose(rot(new_literal, [0, 0, 1]), [0, 0, -1], atol=1e-12)
    np.testing.assert_allclose(rot(new_literal, [1, 0, 0]), [1, 0, 0], atol=1e-12)
    np.testing.assert_allclose(rot(old_literal_as_xyzw, [1, 0, 0]), [-1, 0, 0], atol=1e-12)
    # the two conventions differ for a non-symmetric vector
    assert not np.allclose(rot(new_literal, [1, 1, 0]), rot(old_literal_as_xyzw, [1, 1, 0]))


def test_robot_asset_is_go2_arx5_not_handbuilt():
    src = (_ENV / "assets/go2_arx5.py").read_text(encoding="utf-8")
    assert "GO2_ARX5_CFG" in src
    assert "UrdfFileCfg" not in src
    assert "GO2_CFG_UNITREE" not in src
    # env cfg imports the asset helper, not an UrdfFileCfg robot
    cfg_src = (_ENV / "tasks/go2_loco_env_cfg.py").read_text(encoding="utf-8")
    assert "make_go2_arx5_robot_cfg" in cfg_src
    assert "GO2_CFG_UNITREE" not in cfg_src


def test_joint_names_by_name_contract():
    jn = _load("joint_names")
    from common.cerberus_description.go2_arx5_spec import (
        ARX5_ARM_JOINTS,
        GO2_LEG_JOINTS,
    )

    assert tuple(jn.POLICY_JOINT_NAMES) == (
        "FL_hip_joint",
        "FR_hip_joint",
        "RL_hip_joint",
        "RR_hip_joint",
        "FL_thigh_joint",
        "FR_thigh_joint",
        "RL_thigh_joint",
        "RR_thigh_joint",
        "FL_calf_joint",
        "FR_calf_joint",
        "RL_calf_joint",
        "RR_calf_joint",
    )
    assert len(jn.POLICY_JOINT_NAMES) == 12
    assert set(jn.POLICY_JOINT_NAMES) == set(GO2_LEG_JOINTS)
    assert tuple(jn.ARM_JOINT_NAMES) == tuple(ARX5_ARM_JOINTS)
    assert tuple(jn.JEPLO_CONTACT_BODY_NAMES) == (
        "base",
        "Head_upper",
        "Head_lower",
        "FL_hip",
        "FR_hip",
        "RL_hip",
        "RR_hip",
        "FL_thigh",
        "FR_thigh",
        "RL_thigh",
        "RR_thigh",
        "FL_calf",
        "FR_calf",
        "RL_calf",
        "RR_calf",
        "FL_foot",
        "FR_foot",
        "RL_foot",
        "RR_foot",
    )
    assert len(jn.JEPLO_CONTACT_BODY_NAMES) == 19
    assert len(set(jn.JEPLO_CONTACT_BODY_NAMES)) == 19
    assert tuple(jn.ARM_CONTACT_BODY_NAMES) == ("base_link", "eef_link")
    # fused robot lacks Head_upper/Head_lower -> mapping zero-pads them, hips map by name
    cs_names = [n for n in jn.JEPLO_CONTACT_BODY_NAMES if not n.startswith("Head_")]
    mapping = jn.select_indices_or_zero_pad(cs_names, jn.JEPLO_CONTACT_BODY_NAMES)
    assert mapping[1] == -1 and mapping[2] == -1 and mapping[0] == 0
    assert mapping[3] == 1  # FL_hip follows the two zero-padded head slots
    # mapping helper: missing names become -1 and preserve width
    assert jn.select_indices_or_zero_pad(["a", "b"], ["b", "z", "a"]) == [1, -1, 0]
    assert jn.select_indices_or_zero_pad([], ["x", "y"]) == [-1, -1]


# --------------------------------------------------------------------------- lidar pattern math
def test_lidar_pattern_geometry():
    lidar = _load("sensor.lidar_math")
    dirs = lidar.spherical_slice_ray_directions((-60.0, 60.0), 60, (-4.5, 45.5), 25)
    assert dirs.shape == (25 * 60, 3)
    assert dirs.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(dirs, axis=1), 1.0, atol=1e-6)
    # first ray: lowest vertical angle row, first horizontal angle column
    h_res = 120.0 / 60
    v_res = 50.0 / 25
    h0 = math.radians(-60.0 + h_res / 2.0)
    v0 = math.radians(-4.5 + v_res / 2.0)
    expected0 = [math.cos(v0) * math.cos(h0), math.cos(v0) * math.sin(h0), math.sin(v0)]
    np.testing.assert_allclose(dirs[0], expected0, atol=1e-6)
    # last ray: highest vertical row, last horizontal column
    h_last = math.radians(60.0 - h_res / 2.0)
    v_last = math.radians(45.5 - v_res / 2.0)
    expected_last = [math.cos(v_last) * math.cos(h_last), math.cos(v_last) * math.sin(h_last), math.sin(v_last)]
    np.testing.assert_allclose(dirs[-1], expected_last, atol=1e-6)
    # row-major ordering: ray 0 has z < ray 60 (next vertical row)
    assert dirs[60, 2] > dirs[0, 2]
    assert lidar.ray_starts_zeros(5).shape == (5, 3)


# --------------------------------------------------------------------------- scan-mode math
def test_scan_mode_loading_when_checkout_present():
    scan = _load("sensor.livox_scan_math")
    try:
        path = scan.resolve_scan_mode_file("mid360")
    except FileNotFoundError:
        pytest.skip("JEPLO third_party scan_mode/mid360.npy not present")
    assert path.name == "mid360.npy" and path.is_file()
    angles, n_samples = scan.load_fov_filtered_scan_angles("mid360", (-60.0, 60.0), (-4.5, 45.5), path)
    assert angles.ndim == 2 and angles.shape[1] == 2 and angles.shape[0] > 0
    assert angles.dtype == np.float32
    assert n_samples > 0
    az = (angles[:, 0] + np.pi) % (2.0 * np.pi) - np.pi
    assert az.min() >= math.radians(-60.0) - 1e-5 and az.max() <= math.radians(60.0) + 1e-5
    assert angles[:, 1].min() >= math.radians(-4.5) - 1e-5
    assert angles[:, 1].max() <= math.radians(45.5) + 1e-5

    cursor = np.zeros(2, dtype=np.int64)
    ray_out, new_cursor = scan.sample_ray_angles_numpy(angles, cursor, n_samples)
    assert ray_out.shape == (2, n_samples, 2)
    assert np.array_equal(new_cursor, np.full(2, n_samples % angles.shape[0]))
    dirs = scan.angles_to_directions_numpy(ray_out)
    assert dirs.shape == (2, n_samples, 3)
    np.testing.assert_allclose(np.linalg.norm(dirs, axis=-1), 1.0, atol=1e-5)

    # cycling: sampling again wraps the cursor
    ray_out2, new_cursor2 = scan.sample_ray_angles_numpy(angles, new_cursor, n_samples)
    np.testing.assert_array_equal(new_cursor2, np.full(2, (2 * n_samples) % angles.shape[0]))
    assert ray_out2.shape == ray_out.shape
    # small custom table: exact wrap/indexing
    table = np.array([[0.0, 0.0], [0.5, 0.1], [1.0, 0.2], [-0.5, -0.1]], dtype=np.float32)
    cur = np.array([3], dtype=np.int64)
    out, cur2 = scan.sample_ray_angles_numpy(table, cur, 3)
    assert cur2[0] == (3 + 3) % 4
    np.testing.assert_allclose(out[0, :, 0], [table[3, 0], table[0, 0], table[1, 0]])
    with pytest.raises(ValueError):
        scan.sample_ray_angles_numpy(table, cur, 3, downsample=2)


def test_scan_mode_loading_synthetic_table(tmp_path, monkeypatch):
    scan = _load("sensor.livox_scan_math")
    # 4 rays: two inside FOV (after azimuth wrap), one elevation outside, one azimuth outside
    table = np.array(
        [
            [0.0, 0.0],
            [0.5, 0.2],
            [0.0, 1.5],     # elevation 86 deg > 45.5 outside v FOV
            [2.5, 0.0],     # wraps to -0.64 rad < -60 deg? -60 deg=-1.047 -> inside; use pi -> 0
        ],
        dtype=np.float32,
    )
    table[3] = [3.0, 0.0]  # wraps to -pi+... outside horizontal FOV
    path = tmp_path / "mid360.npy"
    np.save(path, table)
    monkeypatch.setenv("JEPLO_SCAN_MODE_DIR", str(tmp_path))
    assert scan.resolve_scan_mode_file("mid360") == path
    angles, n_samples = scan.load_fov_filtered_scan_angles("mid360", (-60.0, 60.0), (-4.5, 45.5), path)
    assert angles.shape == (2, 2)
    np.testing.assert_allclose(angles, table[:2], atol=1e-6)
    # 3000 * mean(fov_mask) = 3000 * 0.5 = 1500 -> independent of table ray count
    assert n_samples == 1500
    cur = np.array([0], dtype=np.int64)
    out, cur2 = scan.sample_ray_angles_numpy(angles, cur, 3)
    assert out.shape == (1, 3, 2)
    assert cur2[0] == (0 + 3) % 2
    dirs = scan.angles_to_directions_numpy(out)
    np.testing.assert_allclose(np.linalg.norm(dirs, axis=-1), 1.0, atol=1e-5)
    with pytest.raises(ValueError):
        scan.load_fov_filtered_scan_angles("mid360", (-60.0, 60.0), (-4.5, 45.5)) if False else scan.resolve_scan_mode_file("nope")


def test_scan_mode_resolution_error_lists_searched_paths(monkeypatch):
    scan = _load("sensor.livox_scan_math")
    with pytest.raises(ValueError):
        scan.resolve_scan_mode_file("bogus")
    monkeypatch.setenv("JEPLO_SCAN_MODE_DIR", "/nonexistent-dir-xyz")
    # only test the error path when the repo/plugin copy is also absent
    try:
        if any(p.is_file() for p in scan.scan_mode_candidates("mid360")):
            pytest.skip("a scan_mode file exists elsewhere")
    except Exception:  # noqa: BLE001
        pass
    with pytest.raises(FileNotFoundError):
        scan.resolve_scan_mode_file("mid360")


# --------------------------------------------------------------------------- depth image math
def test_depth_binning_and_normalisation():
    sm = _load("sensor.spherical_depth_math")
    V, H = 25, 60
    # construct one point per bin along a flat wall x=2, using bin-centre angles
    v_low, v_high = math.radians(-4.5), math.radians(45.5)
    h_low, h_high = math.radians(-60.0), math.radians(60.0)
    v_res = (v_high - v_low) / V
    h_res = (h_high - h_low) / H
    vs = v_low + (np.arange(V) + 0.2) * v_res
    hs = h_low + (np.arange(H) + 0.2) * h_res
    vv, hh = np.meshgrid(vs, hs, indexing="ij")
    dirs = np.stack(
        [np.cos(vv) * np.cos(hh), np.cos(vv) * np.sin(hh), np.sin(vv)], axis=-1
    ).reshape(1, V * H, 3)
    points_b = dirs * 2.0  # ranges = 2 m
    grid = sm.bin_points_to_spherical_grid(points_b, (-4.5, 45.5), (-60.0, 60.0), V, H, max_distance=5.0)
    assert grid.shape == (1, V, H)
    np.testing.assert_allclose(grid, 2.0, atol=1e-6)

    # empty / out of range points -> max_distance
    empty = np.full((1, 4, 3), np.inf)
    g_empty = sm.bin_points_to_spherical_grid(empty, (-4.5, 45.5), (-60.0, 60.0), V, H, 5.0)
    assert np.allclose(g_empty, 5.0)
    near = np.array([[[0.05, 0.0, 0.0]]])  # r <= 0.1 invalid
    assert np.allclose(sm.bin_points_to_spherical_grid(near, (-4.5, 45.5), (-60.0, 60.0), V, H, 5.0), 5.0)
    out_of_fov = np.array([[[0.0, 0.0, -2.0]]])  # straight down, outside v FOV
    assert np.allclose(sm.bin_points_to_spherical_grid(out_of_fov, (-4.5, 45.5), (-60.0, 60.0), V, H, 5.0), 5.0)

    # minimum per bin: two hits same bin (r=3, r=1.5) -> 1.5
    d = np.array([math.cos(vv[0, 0]) * math.cos(hh[0, 0]), math.cos(vv[0, 0]) * math.sin(hh[0, 0]), math.sin(vv[0, 0])])
    two = np.stack([d * 3.0, d * 1.5], axis=0)[None, :, :]
    g_two = sm.bin_points_to_spherical_grid(two, (-4.5, 45.5), (-60.0, 60.0), V, H, 5.0)
    assert g_two[0, 0, 0] == pytest.approx(1.5, abs=1e-5)
    assert np.sum(g_two < 4.9) == 1

    # normalisation: clip to [0, max] / max, noise_std=0, dropout off
    scan = np.array([[[0.0, 2.5, 5.0, 9.0]]])
    norm = sm.normalize_depth_scan(scan, max_distance=5.0, noise_std=0.0, bottom_dropout_fraction=0.0)
    np.testing.assert_allclose(norm, [[[0.0, 0.5, 1.0, 1.0]]])

    # bottom dropout: every pixel in the bottom rows with probability 1 if the first row prob ~0.5
    rng = np.random.default_rng(0)
    full = np.zeros((8, 10, 10))
    drop = sm.normalize_depth_scan(full, max_distance=5.0, noise_std=0.0, bottom_dropout_fraction=0.1, rng=rng)
    assert set(np.unique(drop)).issubset({0.0, 1.0})
    assert np.all(drop[:, :9, :] == 0.0)  # rows above dropout untouched
    assert drop[:, 9, :].mean() > 0.2  # some bottom row pixels dropped to 1.0
    assert drop[:, 9, :].mean() < 0.8


# --------------------------------------------------------------------------- command curriculum
def test_command_curriculum_numpy():
    cc = _load("tasks.command_curriculum")
    max_d = np.array([0.0, 0.0, 1.0])
    robot_xy = np.array([[1.0, 0.0], [0.0, 2.0], [1.0, 1.0]])
    spawn_xy = np.array([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]])
    mask = np.array([True, False, True])
    cc.update_direct_command_max_distance(max_d, robot_xy, spawn_xy, mask)
    np.testing.assert_allclose(max_d, [1.0, 0.0, math.sqrt(2.0)])

    # moves: up when max > len/2; down when max < target*0.5 and not up
    accum = np.array([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]])
    max_move = np.array([5.0, 0.1, 1.0])
    up, down = cc.direct_command_curriculum_moves(
        max_move, accum, terrain_length=8.0, resampling_time=4.0, command_not_zero_probability=0.9
    )
    # target = norm([1,0])*4*0.9 = 3.6 -> 0.5*target = 1.8
    np.testing.assert_array_equal(up, [True, False, False])  # 5>4 up; 0.1,1.0 <=4
    np.testing.assert_array_equal(down, [False, True, True])  # 0.1<1.8, 1.0<1.8
    # boundary: max == len/2 is not up; max == target*0.5 is not down
    up_b, down_b = cc.direct_command_curriculum_moves(
        np.array([4.0]), accum[:1], terrain_length=8.0, resampling_time=4.0, command_not_zero_probability=0.9
    )
    assert not up_b[0] and not down_b[0]


# --------------------------------------------------------------------------- reward formulas
def test_reward_formulas_numpy():
    rw = _load("tasks.go2_loco_rewards")
    assert rw.linear_schedule(0, 1.0, 2.0, 10, 20) == 1.0
    assert rw.linear_schedule(15, 1.0, 2.0, 10, 20) == pytest.approx(1.5)
    assert rw.linear_schedule(25, 1.0, 2.0, 10, 20) == 2.0

    command = np.array([[0.5, 0.0, 0.0], [0.0, 0.5, -1.0]])
    vel_b = np.array([[0.5, 0.0, 0.0], [0.0, 0.0, 0.0]])
    out = rw.track_lin_vel_xy_exp(command, vel_b, std=0.5)
    np.testing.assert_allclose(out, [1.0, math.exp(-(0.25) / 0.25)], rtol=1e-6)
    cmd_ang = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 2.0]])
    ang = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    np.testing.assert_allclose(rw.track_ang_vel_z_exp(cmd_ang, ang, std=0.5), [1.0, math.exp(-4.0)])

    # action smoothness masks rows where prev or prevprev are zero
    a = np.array([[1.0, 1.0], [2.0, 0.0]])
    prev = np.array([[1.0, 0.0], [1.0, 0.0]])
    prev2 = np.array([[1.0, 1.0], [0.0, 0.0]])
    sm = rw.action_smoothness_l2(a, prev, prev2)
    # row0: [1-2+1=0, 1-0+1=2] masked on prev[:,1]==0 -> 0. row1: all masked prev2==0 -> 0
    np.testing.assert_allclose(sm, [0.0, 0.0])
    sm2 = rw.action_smoothness_l2(np.array([[2.0]]), np.array([[1.0]]), np.array([[1.0]]))
    np.testing.assert_allclose(sm2, [1.0])

    # base height returns base_z - mean(ray_hits_z); invalid scan falls back to base_z - target
    root = np.array([[0.0, 0.0, 0.4]])
    hits = np.zeros((1, 4, 3))
    hits[..., 2] = -0.1
    np.testing.assert_allclose(rw.base_height(root, hits, 0.38), [0.5])
    hits_bad = hits.copy()
    hits_bad[0, 0, 2] = np.nan
    np.testing.assert_allclose(rw.base_height(root, hits_bad, 0.38), [0.38])

    # undesired contacts: max over history norm > threshold -> count per env
    forces = np.zeros((2, 3, 4, 3))  # (env, history, bodies, xyz)
    forces[0, 0, 0, 0] = 10.0
    forces[0, 1, 1, 0] = 6.0
    forces[1, 2, 2, 0] = 5.0  # not > 5
    np.testing.assert_allclose(rw.undesired_contacts(forces, 5.0), [2.0, 0.0])

    # feet regulation hand calc: one foot at ground moving horizontally
    feet_pos = np.array([[[0.0, 0.0, -0.3], [0.0, 0.0, -0.3]]])
    base_pos = np.array([[0.0, 0.0, 0.0]])
    feet_vel = np.array([[[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]])  # speed^2 = 1, 0
    measured = np.array([0.3])
    expected = 1.0 * math.exp(-0.0 / (0.025 * 0.3))  # feet_height = max(0.3-0.3, 0) = 0
    got = rw.feet_regulation(feet_pos, base_pos, feet_vel, measured, (0.0, 0.0, -9.81), 0.3)
    np.testing.assert_allclose(got, [expected], rtol=1e-6)

    # hip/joint pos penalties switch scale with command/velocity magnitude
    jp = np.array([[0.2, -0.1]])
    dj = np.zeros_like(jp)
    cmd = np.array([[0.0, 0.0, 0.0], [0.0, 0.5, 0.0]])
    jp2 = np.vstack([jp, jp])
    dj2 = np.vstack([dj, dj])
    hip = rw.hip_pos_penalty_l1(jp2, dj2, cmd, stand_still_scale=2.0, command_threshold=0.1)
    np.testing.assert_allclose(hip, [2.0 * 0.3, 0.3])
    body_speed = np.array([[0.0, 0.0, 0.0], [0.2, 0.0, 0.0]])
    joint_l1 = rw.joint_pos_penalty_l1(jp2, dj2, cmd, body_speed, stand_still_scale=3.0)
    np.testing.assert_allclose(joint_l1, [3.0 * 0.3, 0.3])


def test_reward_numpy_matches_torch_when_available():
    torch = pytest.importorskip("torch")
    rw = _load("tasks.go2_loco_rewards")
    command = torch.tensor([[0.5, 0.0, 0.0], [0.0, 0.5, -1.0]])
    vel = torch.tensor([[0.5, 0.0, 0.0], [0.0, 0.0, 0.0]])
    np.testing.assert_allclose(
        rw.track_lin_vel_xy_exp(command, vel).numpy(),
        rw.track_lin_vel_xy_exp(command.numpy(), vel.numpy()),
        rtol=1e-6,
    )
    a = torch.tensor([[1.0, 1.0], [2.0, 0.0]])
    p = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
    p2 = torch.tensor([[1.0, 1.0], [0.0, 0.0]])
    np.testing.assert_allclose(
        rw.action_smoothness_l2(a, p, p2).numpy(),
        rw.action_smoothness_l2(a.numpy(), p.numpy(), p2.numpy()),
    )
    root = torch.tensor([[0.0, 0.0, 0.4]])
    hits = torch.zeros((1, 4, 3))
    hits[..., 2] = -0.1
    np.testing.assert_allclose(
        rw.base_height(root, hits, 0.38).numpy(),
        rw.base_height(root.numpy(), hits.numpy(), 0.38),
        rtol=1e-6,
    )


def test_array_ops_selects_namespace():
    ao = _load("array_ops")
    assert ao.ops_for(np.zeros(2)) is ao.NUMPY_OPS
    assert ao.ops_for(1.0, [np.zeros(1)]) is ao.NUMPY_OPS
    # torch is absent on the CPU laptop; when present, a torch tensor must select TORCH_OPS
    try:
        import torch

        assert ao.ops_for(torch.zeros(2)) is ao.TORCH_OPS
    except ImportError:
        pass


def test_plugin_gpl_isolation_readme_exists():
    readme = _ENV.parent / "README.md"
    if not readme.is_file():
        pytest.skip("plugin README owned by another task not present yet")
    text = readme.read_text(encoding="utf-8")
    assert "GPL-3.0" in text and "never" in text.lower()


# --------------------------------------------------------------------------- height-scan math
def test_height_scan_features_numpy_and_torch():
    hm = _load("tasks.height_scan_math")
    ray_hits = np.array(
        [
            [[0.0, 0.0, 0.4], [0.0, 0.0, -0.1], [0.0, 0.0, 2.0], [0.0, 0.0, np.nan]],
            [[0.0, 0.0, np.inf], [0.0, 0.0, -np.inf], [0.0, 0.0, 0.5], [0.0, 0.0, -0.5]],
        ]
    )
    root = np.array([[0.0, 0.0, 0.4], [0.0, 0.0, 0.2]])
    got = hm.height_scan_features(ray_hits, root)
    assert got.shape == (2, 4)
    # env0: delta [0, -0.5, 1.6, nan] -> nan->2.0, clamp*0.5 -> [0, -0.25, 0.8, 1.0]
    np.testing.assert_allclose(got[0], [0.0, -0.25, 0.8, 1.0])
    # env1: delta [inf, -inf, 0.3, -0.7] -> [inf->2, -inf->-2, .3, -.7] *.5
    np.testing.assert_allclose(got[1], [1.0, -1.0, 0.15, -0.35])

    torch = pytest.importorskip("torch")
    got_t = hm.height_scan_features(
        torch.tensor(ray_hits, dtype=torch.float32), torch.tensor(root, dtype=torch.float32)
    )
    assert tuple(got_t.shape) == (2, 4)
    np.testing.assert_allclose(got_t.numpy(), got, rtol=1e-6)


# --------------------------------------------------------------------------- all torch dispatch
def test_all_rewards_and_curriculum_torch_matches_numpy():
    torch = pytest.importorskip("torch")
    rw = _load("tasks.go2_loco_rewards")
    cc = _load("tasks.command_curriculum")

    def check(fn, *args, **kwargs):
        np_out = fn(*[a.numpy() if isinstance(a, torch.Tensor) else a for a in args], **kwargs)
        t_out = fn(*args, **kwargs)
        np.testing.assert_allclose(t_out.numpy(), np_out, rtol=1e-5, atol=1e-6)

    cmd = torch.tensor([[0.5, 0.0, 0.0], [0.0, 0.5, -1.0]])
    vel = torch.tensor([[0.5, 0.0, 0.0], [0.0, 0.0, 0.0]])
    check(rw.track_lin_vel_xy_exp, cmd, vel, std=0.5)
    cmd_ang = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 2.0]])
    ang = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    check(rw.track_ang_vel_z_exp, cmd_ang, ang, std=0.5)
    a = torch.tensor([[1.0, 1.0], [2.0, 0.0], [3.0, 2.0]])
    p = torch.tensor([[1.0, 0.0], [1.0, 0.0], [2.0, 1.0]])
    p2 = torch.tensor([[1.0, 1.0], [0.0, 0.0], [1.0, 1.0]])
    check(rw.action_smoothness_l2, a, p, p2)
    root = torch.tensor([[0.0, 0.0, 0.4], [0.0, 0.0, 0.5]])
    hits = torch.zeros((2, 4, 3))
    hits[..., 2] = -0.1
    check(rw.base_height, root, hits, 0.38)
    hits_bad = hits.clone()
    hits_bad[0, 0, 2] = float("nan")
    hits_bad[1, 1, 2] = float("inf")
    check(rw.base_height, root, hits_bad, 0.38)
    forces = torch.zeros((2, 3, 4, 3))
    forces[0, 0, 0, 0] = 10.0
    forces[0, 1, 1, 0] = 6.0
    forces[1, 2, 2, 0] = 5.0
    check(rw.undesired_contacts, forces, 5.0)
    feet_pos = torch.tensor([[[0.0, 0.0, -0.3], [0.0, 0.0, -0.3]]])
    base_pos = torch.tensor([[0.0, 0.0, 0.0]])
    feet_vel = torch.tensor([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]])
    measured = torch.tensor([0.3])
    check(rw.feet_regulation, feet_pos, base_pos, feet_vel, measured, (0.0, 0.0, -9.81), 0.3)
    jp = torch.tensor([[0.2, -0.1], [0.1, 0.3]])
    dj = torch.zeros_like(jp)
    check(rw.hip_pos_penalty_l1, jp, dj, cmd, stand_still_scale=2.0, command_threshold=0.1)
    body_speed = torch.tensor([[0.0, 0.0, 0.0], [0.2, 0.0, 0.0]])
    check(rw.joint_pos_penalty_l1, jp, dj, cmd, body_speed, stand_still_scale=3.0)

    max_d = torch.tensor([0.0, 0.0, 1.0])
    robot_xy = torch.tensor([[1.0, 0.0], [0.0, 2.0], [1.0, 1.0]])
    spawn_xy = torch.zeros_like(robot_xy)
    mask = torch.tensor([True, False, True])
    cc.update_direct_command_max_distance(max_d, robot_xy, spawn_xy, mask)
    np.testing.assert_allclose(max_d.numpy(), [1.0, 0.0, math.sqrt(2.0)], rtol=1e-6)
    accum = torch.tensor([[1.0, 0.0]] * 3)
    max_move = torch.tensor([5.0, 0.1, 1.0])
    up, down = cc.direct_command_curriculum_moves(
        max_move, accum, terrain_length=8.0, resampling_time=4.0, command_not_zero_probability=0.9
    )
    np.testing.assert_array_equal(up.numpy(), [True, False, False])
    np.testing.assert_array_equal(down.numpy(), [False, True, True])


def test_nominal_base_mass_from_event_static():
    src = (_ENV / "tasks/go2_loco_env.py").read_text(encoding="utf-8")
    assert "nominal_base_mass_from_event(" in src
    assert "self._robot.data.default_mass" not in src
    assert "delta_mass privileged signal is identically zero" in src
    events_src = (_ENV / "tasks/go2_loco_events.py").read_text(encoding="utf-8")
    assert "def nominal_base_mass_from_event" in events_src
    assert 'get_term_cfg("randomize_rigid_body_mass_base")' in events_src


def test_nominal_base_mass_from_event_torch():
    torch = pytest.importorskip("torch")
    events = _load("tasks.go2_loco_events")
    assert events.nominal_base_mass_from_event(None, 2, 3, "cpu") is None

    class _FakeEventManager:
        def __init__(self, func):
            self._func = func

        def get_term_cfg(self, name):
            assert name == "randomize_rigid_body_mass_base"
            if self._func is None:
                raise ValueError("missing")
            return types.SimpleNamespace(func=self._func)

    assert events.nominal_base_mass_from_event(_FakeEventManager(None), 2, 3, "cpu") is None
    nominal_full = torch.arange(3 * 5, dtype=torch.float32).reshape(3, 5)
    func = types.SimpleNamespace(default_mass=nominal_full.clone())
    got = events.nominal_base_mass_from_event(_FakeEventManager(func), 2, 3, "cpu")
    assert tuple(got.shape) == (3, 1)
    torch.testing.assert_close(got[:, 0], nominal_full[:, 2])
    # returned tensor is a clone (mutating event default_mass later must not alias)
    func.default_mass[0, 2] = -1.0
    torch.testing.assert_close(got[:, 0], nominal_full[:, 2])



def test_rl_config_arm_payload_disabled_for_fused_env():
    import yaml

    yaml_path = _REPO / "policy/locomotion/plugins/jeplo_lab3/configs/jeplo_lab3_cts.yaml"
    data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    assert data["env"]["arm_payload"]["enabled"] is False


def test_nits_deprecated_fields_and_preflight():
    env_src = (_ENV / "tasks/go2_loco_env.py").read_text(encoding="utf-8")
    events_src = (_ENV / "tasks/go2_loco_events.py").read_text(encoding="utf-8")
    arm_src = (_ENV / "tasks/go2_loco_arm_aware.py").read_text(encoding="utf-8")
    motor_src = (_ENV / "motor/random_dc_motor.py").read_text(encoding="utf-8")
    assert "root_state_w" not in env_src
    assert "_ALL_INDICES" not in env_src
    assert "robot.data.default_root_state" not in events_src
    assert "default_root_pose" in events_src and "default_root_vel" in events_src
    assert "_joint_vel" not in motor_src
    assert "Path(npz_path).is_file()" in arm_src
    assert "if not Path(npz_path).is_file():" in arm_src
