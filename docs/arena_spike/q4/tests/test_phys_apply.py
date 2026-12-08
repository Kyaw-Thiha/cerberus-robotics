"""Unit tests for ``q4_physics.apply_physics_overrides`` and the small helpers, against fake Lab config objects.

No Isaac here: ``isaaclab.sim`` is a stub whose cfg classes only support ``.replace(**kwargs)``, which is exactly the
interface the real spawner cfgs expose. The test asserts which object got which value -- the read-back gate then
proves it survives into the build (``test_phys_readback.py`` / the box run).
"""

from __future__ import annotations

import copy
import sys
import types
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[4]
for _p in (REPO, REPO / "docs/arena_spike/q4", REPO / "docs/arena_spike/q3"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import q4_physics as Q


class Cfg:
    """A configclass stand-in: attributes plus the real ``replace`` contract (returns a new object)."""

    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)

    def replace(self, **kwargs):
        new = copy.copy(self)
        new.__dict__ = dict(self.__dict__)
        new.__dict__.update(kwargs)
        return new


class Actuator(Cfg):
    pass


class ArticulationCfg(Cfg):
    pass


class RigidObjectCfg(Cfg):
    pass


def _arm_groups(scale: float = 1.0) -> dict:
    from common.cerberus_description.go2_arx5_spec import ARX5_ACTUATOR_GAINS

    return {f"arx5_{name}": Actuator(joint_names_expr=[name], stiffness=g.stiffness * scale,
                                     damping=g.damping * scale, effort_limit=g.effort_limit)
            for name, g in ARX5_ACTUATOR_GAINS.items()}


def _scene_cfg():
    spawn = Cfg(usd_path=str(Q.ASSETS_DIR / "go2_arx5_patched.usd"), make_uninstanceable=False,
                articulation_props=[Cfg(solver_position_iteration_count=4, solver_velocity_iteration_count=0,
                                        enabled_self_collisions=False),
                                    Cfg(self_collision_enabled=False)],
                physics_material=None, collision_props=None, scale=1.0)
    robot = ArticulationCfg(spawn=spawn, actuators={**_arm_groups(),
                                                    "arx5_gripper": Actuator(joint_names_expr=["joint7", "joint8"],
                                                                             stiffness=1000.0, damping=100.0,
                                                                             effort_limit=50.0)})
    pick_spawn = Cfg(usd_path=str(Q.ASSETS_DIR / "go2_arx5_patched.usd"), make_uninstanceable=False, scale=0.8,
                     physics_material=None, collision_props=None, rigid_props=Cfg(kinematic_enabled=False),
                     mass_props=Cfg(mass=0.2))
    pick = RigidObjectCfg(spawn=pick_spawn)
    scene = types.SimpleNamespace(robot=robot, dex_cube=pick)
    sim = Cfg(dt=0.01, decimation=5,
              physics=Cfg(min_position_iteration_count=1, max_position_iteration_count=255,
                          min_velocity_iteration_count=0, max_velocity_iteration_count=255, enable_ccd=False))
    return Cfg(scene=scene, sim=sim, decimation=5)


@pytest.fixture()
def fake_sim_utils(monkeypatch):
    """Register a stub ``isaaclab.sim`` so the lazy imports inside the appliers resolve off-pod."""

    class RigidBodyMaterialCfg(Cfg):
        pass

    class CollisionPropertiesCfg(Cfg):
        pass

    class MassPropertiesCfg(Cfg):
        pass

    mod = types.ModuleType("isaaclab.sim")
    mod.RigidBodyMaterialCfg = RigidBodyMaterialCfg
    mod.CollisionPropertiesCfg = CollisionPropertiesCfg
    mod.MassPropertiesCfg = MassPropertiesCfg
    mod.spawn_physics_material = lambda *a, **k: None
    class PhysxCollisionCfg(Cfg):
        pass

    schemas = types.ModuleType("isaaclab_physx.sim.schemas")
    schemas.PhysxCollisionCfg = PhysxCollisionCfg
    physx_pkg = types.ModuleType("isaaclab_physx")
    physx_pkg.__path__ = []
    physx_sim = types.ModuleType("isaaclab_physx.sim")
    physx_sim.__path__ = []
    physx_sim.schemas = schemas
    physx_pkg.sim = physx_sim
    pkg = types.ModuleType("isaaclab")
    pkg.sim = mod
    monkeypatch.setitem(sys.modules, "isaaclab", pkg)
    monkeypatch.setitem(sys.modules, "isaaclab.sim", mod)
    monkeypatch.setitem(sys.modules, "isaaclab_physx", physx_pkg)
    monkeypatch.setitem(sys.modules, "isaaclab_physx.sim", physx_sim)
    monkeypatch.setitem(sys.modules, "isaaclab_physx.sim.schemas", schemas)
    return mod


FULL_SPEC = {
    "asset": "padboxes",
    "pad_box_thickness_mm": 10.0,
    "pad_friction": 2.0,
    "cube_friction": 2.0,
    "combine": "max",
    "contact_offset": 0.01,
    "rest_offset": 0.0,
    "drive_stiffness": 3000.0,
    "drive_damping": 100.0,
    "drive_effort": 150.0,
    "arm_drive_scale": 3.0,
    "dt": 0.005,
    "decimation": 10,
    "solver": True,
    "ccd": True,
    "cube_mass": 0.2,
    "cube_edge_m": 0.048,
}


def test_full_spec_applies_every_layer(fake_sim_utils):
    cfg = _scene_cfg()
    applied = Q.apply_physics_overrides(cfg, FULL_SPEC)

    robot = cfg.scene.robot
    assert applied["asset"]["ok"] is True
    assert robot.spawn.usd_path.endswith("go2_arx5_padboxes10.usd")
    assert robot.spawn.make_uninstanceable is True
    assert cfg.scene.dex_cube.spawn.make_uninstanceable is True

    assert robot.spawn.physics_material.static_friction == 2.0
    assert robot.spawn.physics_material.dynamic_friction == 2.0
    assert robot.spawn.physics_material.friction_combine_mode == "max"
    assert cfg.scene.dex_cube.spawn.physics_material.static_friction == 2.0
    assert cfg.scene.dex_cube.spawn.physics_material.friction_combine_mode == "max"

    # G6 is finger-scoped: a fragment mapping, not a whole-robot legacy cfg
    assert isinstance(robot.spawn.collision_props, dict)
    assert list(robot.spawn.collision_props) == [Q.FINGER_COLLIDER_PATTERN]
    fragment = robot.spawn.collision_props[Q.FINGER_COLLIDER_PATTERN][0]
    assert fragment.contact_offset == 0.01 and fragment.rest_offset == 0.0

    assert cfg.sim.physics.min_position_iteration_count == 64
    assert cfg.sim.physics.max_position_iteration_count == 64
    assert cfg.sim.physics.min_velocity_iteration_count == 16
    assert cfg.sim.physics.max_velocity_iteration_count == 16
    assert robot.spawn.articulation_props[0].solver_position_iteration_count == 64
    assert robot.spawn.articulation_props[0].solver_velocity_iteration_count == 16
    assert robot.spawn.articulation_props[1].self_collision_enabled is False  # the other fragment is untouched

    assert cfg.sim.physics.enable_ccd is True
    assert cfg.sim.dt == 0.005
    assert cfg.decimation == 10

    grip = robot.actuators["arx5_gripper"]
    assert grip.stiffness == 3000.0 and grip.effort_limit == 150.0 and grip.damping == 100.0
    from common.cerberus_description.go2_arx5_spec import ARX5_ACTUATOR_GAINS

    for name, gains in ARX5_ACTUATOR_GAINS.items():
        group = robot.actuators[f"arx5_{name}"]
        assert group.stiffness == pytest.approx(gains.stiffness * 3.0)
        assert group.damping == pytest.approx(gains.damping * 3.0)
    assert cfg.scene.dex_cube.spawn.mass_props.mass == 0.2


def test_applied_document_says_what_each_layer_did(fake_sim_utils):
    applied = Q.apply_physics_overrides(_scene_cfg(), FULL_SPEC)
    for key in ("asset", "uninstanceable", "legacy", "pad_material", "collision_offsets", "cube_material",
                "solver", "ccd", "requested"):
        assert key in applied
    assert applied["pad_material"]["ok"] is True
    assert applied["solver"]["scene"]["min_position_iteration_count"] == 64
    # the CCD request is recorded with Lab's GPU caveat instead of pretending it will apply
    assert "GPU" in (applied["ccd"].get("error") or "")


def test_asset_is_set_from_the_cfg_even_without_the_env_var(fake_sim_utils, monkeypatch):
    monkeypatch.delenv("CERBERUS_GO2_ARX5_USD", raising=False)
    monkeypatch.delenv("CERBERUS_FUSED_USD", raising=False)
    cfg = _scene_cfg()
    Q.apply_physics_overrides(cfg, {"asset": "padboxes"})
    assert cfg.scene.robot.spawn.usd_path.endswith("go2_arx5_padboxes.usd")


def test_missing_asset_file_is_reported_not_raised(fake_sim_utils):
    applied = Q.apply_physics_overrides(_scene_cfg(), {"asset": "padboxes", "pad_box_thickness_mm": 7.5})
    assert applied["asset"]["ok"] is False
    assert "no pad-box asset for thickness 7.5" in applied["asset"]["error"]


def test_finger_offset_falls_back_to_the_whole_robot_when_the_fragment_is_missing(fake_sim_utils, monkeypatch):
    # Simulate a Lab build without the PhysX fragment: the fallback must be visible, not silent.
    monkeypatch.setitem(sys.modules, "isaaclab_physx.sim.schemas", types.ModuleType("isaaclab_physx.sim.schemas"))
    cfg = _scene_cfg()
    applied = Q.apply_physics_overrides(cfg, {"contact_offset": 0.01, "rest_offset": 0.0})
    assert applied["collision_offsets"]["ok"] is True
    assert applied["collision_offsets"]["value"]["scope"] == "all_robot_colliders"
    assert "whole-robot fallback" in applied["collision_offsets"]["error"]
    assert cfg.scene.robot.spawn.collision_props.contact_offset == 0.01


def test_no_recursive_override_leaves_instancing_alone(fake_sim_utils):
    cfg = _scene_cfg()
    applied = Q.apply_physics_overrides(cfg, {"dt": 0.005, "decimation": 10})
    assert applied["uninstanceable"]["required"] is False
    assert cfg.scene.robot.spawn.make_uninstanceable is False


def test_solver_without_an_articulation_fragment_is_reported(fake_sim_utils):
    cfg = _scene_cfg()
    cfg.scene.robot.spawn.articulation_props = None
    applied = Q.apply_physics_overrides(cfg, {"solver": True})
    assert applied["solver"]["articulation"]["ok"] is False
    assert "no articulation fragment" in applied["solver"]["articulation"]["error"]
    # the scene-level half still applied
    assert cfg.sim.physics.min_position_iteration_count == 64


def test_ccd_request_without_a_physx_backend_is_reported(fake_sim_utils):
    cfg = _scene_cfg()
    cfg.sim.physics = Cfg()  # no enable_ccd field
    applied = Q.apply_physics_overrides(cfg, {"ccd": True})
    assert applied["ccd"]["ok"] is False


def test_rigid_gain_scale_reaches_the_arm_groups_through_the_legacy_path(fake_sim_utils):
    from common.cerberus_description.go2_arx5_spec import ARX5_ACTUATOR_GAINS

    cfg = _scene_cfg()
    Q.apply_physics_overrides(cfg, {"procedure": "rung1_rigid", "rigid_gain_scale": 10.0})
    for name, gains in ARX5_ACTUATOR_GAINS.items():
        group = cfg.scene.robot.actuators[f"arx5_{name}"]
        assert group.stiffness == pytest.approx(gains.stiffness * 10.0)
        assert group.damping == pytest.approx(gains.damping * 10.0)


def test_install_runtime_physics_without_a_stage_never_raises(monkeypatch):
    # No omni.usd on the laptop: the function must record that and return.
    monkeypatch.setitem(sys.modules, "omni", None)
    report = Q.install_runtime_physics(object(), {"pad_friction": 2.0, "solver": True, "ccd": True})
    assert report.get("notes")


def test_enable_box_contact_sensor_sets_the_spawner_flag():
    pick = RigidObjectCfg(spawn=Cfg(activate_contact_sensors=False, size=(0.04, 0.04, 0.04),
                                    rigid_props=Cfg(kinematic_enabled=False), physics_material=None))
    out = Q.enable_box_contact_sensor(pick)
    assert out.spawn.activate_contact_sensors is True
    assert out.spawn.size == (0.04, 0.04, 0.04)
    assert Q.box_contact_sensor_state(out)["activate_contact_sensors"] is True
    assert Q.box_contact_sensor_state(pick)["activate_contact_sensors"] is False


def test_g7_fragment_halves_dt_and_doubles_decimation():
    timing = Q.base_timing()
    fragment = Q.g7_spec_fragment()
    assert fragment["dt"] == pytest.approx(timing["dt"] / 2.0)
    assert fragment["decimation"] == timing["decimation"] * 2
    assert fragment["dt"] * fragment["decimation"] == pytest.approx(timing["control_dt"])
    # CCD is not runnable on GPU dynamics, so the default is the plan's "2x substeps" alternative
    assert "ccd" not in fragment
    assert Q.g7_spec_fragment(include_ccd=True)["ccd"] is True


def test_asset_for_resolves_the_spec_and_rejects_unknowns():
    assert Q.asset_for({}).endswith("go2_arx5_patched.usd")
    assert Q.asset_for({"asset": "shipped"}).endswith("go2_arx5.usd")
    assert Q.asset_for({"asset": "padboxes"}).endswith("go2_arx5_padboxes.usd")
    assert Q.asset_for({"asset": "padboxes", "pad_box_thickness_mm": 10.0}).endswith("go2_arx5_padboxes10.usd")
    with pytest.raises(ValueError):
        Q.asset_for({"asset": "padboxes", "pad_box_thickness_mm": 7.5})
    with pytest.raises(ValueError):
        Q.asset_for({"asset": "nonsense"})


def test_apply_then_verify_round_trips_on_a_synthetic_perfect_build(fake_sim_utils):
    """The seam between applying and verifying: a build that really received every knob must pass the gate.

    The observed document is synthesised FROM the applied cfg, which is what a perfect build would expose. This
    proves the two halves agree on names and units; it is NOT evidence that Isaac authors these values (that is the
    box read-back's job).
    """
    cfg = _scene_cfg()
    applied = Q.apply_physics_overrides(cfg, FULL_SPEC)
    robot = cfg.scene.robot
    material = {"static_friction": 2.0, "dynamic_friction": 2.0, "combine": "max"}

    def collider(link):
        thickness = 0.010
        return {"path": f"/World/envs/env_0/Robot/.../{link}/colliders/{link}_pad_box", "type": "Cube",
                "scale": [0.015, thickness, 0.018328],
                "translate": [0.0635, (-1 if link == "link7" else 1) * (0.021898 + thickness / 2), -0.001057],
                "active": True, "material": material, "contact_offset": 0.01, "rest_offset": 0.0,
                "instance_proxy": False}

    drives = {name: {"stiffness": [g.stiffness], "damping": [g.damping], "effort": [g.effort_limit]}
              for name, g in robot.actuators.items()}
    observed = {
        "asset": {"usd_path": robot.spawn.usd_path, "layer": robot.spawn.usd_path},
        "robot": {"usd_path": robot.spawn.usd_path, "layer": robot.spawn.usd_path},
        "sim": {"dt": 0.005, "decimation": 10, "control_dt": 0.05,
                "scene_solver": {"min_position_iteration_count": 64, "max_position_iteration_count": 64,
                                 "min_velocity_iteration_count": 16, "max_velocity_iteration_count": 16},
                "articulation_solver": {"solver_position_iteration_count": 64,
                                        "solver_velocity_iteration_count": 16},
                "articulation_selection": "robot",
                "robot_articulation_prims": ["/World/envs/env_0/Robot"],
                "articulation_prims": ["/World/envs/env_0/Geometry/door", "/World/envs/env_0/Robot"],
                "enable_ccd": False, "gpu_dynamics": True},
        "pads": {link: {"colliders": [collider(link)], "hull_paths": []} for link in ("link7", "link8")},
        "cube": {"mass": 0.2, "edge_m": 0.048, "kinematic": False,
                 "colliders": [{"material": material, "collision_enabled": True,
                                "path": "/World/envs/env_0/dex_cube/geometry/mesh"}]},
        "drives": drives,
        "collision_offsets_scope": "finger_colliders",
        "robot_other_colliders": [{"path": "/World/envs/env_0/Robot/.../link6/colliders/link6_collision",
                                   "type": "Mesh", "contact_offset": None, "rest_offset": None}],
    }
    no_ccd = {k: v for k, v in FULL_SPEC.items() if k != "ccd"}
    out = Q.verify_physics(no_ccd, observed)
    assert out["ok"], out["failures"]
    # and the same document must fail once one knob is left at its baseline (solver 4/0 on the root)
    observed["sim"]["articulation_solver"]["solver_position_iteration_count"] = 4
    out = Q.verify_physics(no_ccd, observed)
    assert not out["ok"]
    assert "solver_articulation" in {row["name"] for row in out["checks"] if not row["ok"]}
    # and a runner-recorded whole-robot offset fallback must fail even when every observed value matches
    observed["sim"]["articulation_solver"]["solver_position_iteration_count"] = 64
    assert Q.verify_physics(no_ccd, observed)["ok"]
    observed["collision_offsets_scope"] = "all_robot_colliders"
    assert not Q.verify_physics(no_ccd, observed)["ok"]


# --- N3: the install call site must use the robot-only root selection ------------------------------------------
def _install_stage():
    """A real usd-core stage with a door articulation (4/0) and the robot root (4/0)."""
    pxr = pytest.importorskip("pxr")
    from pxr import Sdf, UsdGeom

    stage = pxr.Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, "/World/envs/env_0")
    UsdGeom.Xform.Define(stage, "/World/envs/env_0/Robot")
    for path, (pos, vel) in {"/World/envs/env_0/Geometry/door": (4, 0),
                             "/World/envs/env_0/Robot": (4, 0)}.items():
        prim = UsdGeom.Xform.Define(stage, path).GetPrim()
        prim.CreateAttribute("physxArticulation:solverPositionIterationCount", Sdf.ValueTypeNames.Int).Set(pos)
        prim.CreateAttribute("physxArticulation:solverVelocityIterationCount", Sdf.ValueTypeNames.Int).Set(vel)
    return stage


def test_install_runtime_physics_calls_the_robot_root_selection(monkeypatch):
    """If the install site is changed to "write every articulation root", this test goes red.

    It patches the callee to record the call and delegates, then checks BOTH the call and its consequence: the
    robot root gets 64/16, the kitchen door stays at its 4/0, and the report names what was written and skipped.
    """
    stage = _install_stage()
    robot = stage.GetPrimAtPath("/World/envs/env_0/Robot")
    door = stage.GetPrimAtPath("/World/envs/env_0/Geometry/door")
    calls = []
    real = Q._solver_roots_to_write

    def spy(arg):
        calls.append(arg)
        return real(arg)

    monkeypatch.setattr(Q, "_solver_roots_to_write", spy)
    omni = types.ModuleType("omni")
    omni.__path__ = []
    omni_usd = types.ModuleType("omni.usd")
    omni_usd.get_context = lambda: types.SimpleNamespace(get_stage=lambda: stage)
    omni.usd = omni_usd
    monkeypatch.setitem(sys.modules, "omni", omni)
    monkeypatch.setitem(sys.modules, "omni.usd", omni_usd)

    report = Q.install_runtime_physics(None, {"solver": True})

    assert calls == [stage], "install_runtime_physics must route the solver write through _solver_roots_to_write"
    assert report["solver"]["roots_written"] == [{"path": "/World/envs/env_0/Robot", "ok": True}]
    assert report["solver"]["roots_skipped"] == ["/World/envs/env_0/Geometry/door"]
    assert report["solver"]["selection"] == "robot"
    assert robot.GetAttribute("physxArticulation:solverPositionIterationCount").Get() == 64
    assert robot.GetAttribute("physxArticulation:solverVelocityIterationCount").Get() == 16
    assert door.GetAttribute("physxArticulation:solverPositionIterationCount").Get() == 4
    assert door.GetAttribute("physxArticulation:solverVelocityIterationCount").Get() == 0


def test_install_runtime_physics_writes_no_root_when_the_selection_is_ambiguous(monkeypatch):
    stage = _install_stage()
    # make a second root under the robot: the selection must refuse rather than pick one
    from pxr import Sdf, UsdGeom
    extra = UsdGeom.Xform.Define(stage, "/World/envs/env_0/Robot/go2_arx5").GetPrim()
    extra.CreateAttribute("physxArticulation:solverPositionIterationCount", Sdf.ValueTypeNames.Int).Set(4)
    omni = types.ModuleType("omni")
    omni.__path__ = []
    omni_usd = types.ModuleType("omni.usd")
    omni_usd.get_context = lambda: types.SimpleNamespace(get_stage=lambda: stage)
    omni.usd = omni_usd
    monkeypatch.setitem(sys.modules, "omni", omni)
    monkeypatch.setitem(sys.modules, "omni.usd", omni_usd)

    report = Q.install_runtime_physics(None, {"solver": True})
    assert report["solver"]["roots_written"] == []
    assert report["solver"]["selection"] == "multiple_robot_roots"
    assert sorted(report["solver"]["roots_skipped"]) == sorted(["/World/envs/env_0/Geometry/door",
                                                               "/World/envs/env_0/Robot",
                                                               "/World/envs/env_0/Robot/go2_arx5"])
