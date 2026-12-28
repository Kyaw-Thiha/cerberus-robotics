"""Settings batching, object physics overrides and diagnostics plumbing tests."""

from __future__ import annotations

import json
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[3]
SCRIPT = REPO / "scripts/box_g/run_skill_demos.py"


def _run(args):
    return subprocess.run([sys.executable, str(SCRIPT), *args], cwd=REPO,
                          capture_output=True, text=True, check=False)


def test_old_single_command_dry_run_still_works(tmp_path):
    proc = _run(["--skill", "floor_pick", "--body", "fake_body", "--checkpoint", "x.pt",
                 "--episodes", "3", "--seed-list", "demos_smoke",
                 "--out", str(tmp_path / "a.hdf5"), "--weight-estimator", "on",
                 "--command-guard", "on", "--dry-run"])
    assert proc.returncode == 0, proc.stderr
    plan = json.loads(proc.stdout)
    assert plan["skill"] == "floor_pick" and plan["episodes"] == 3
    cmd = " ".join(plan["container_command"])
    assert "--weight-estimator on" in cmd and "--command-guard on" in cmd


def test_settings_file_groups_by_scene_type(tmp_path):
    settings = [
        {"skill": "floor_pick", "variant": "default", "seed_list": "demos_smoke", "episodes": 2,
         "object_mass_kg": 0.1, "object_friction": 0.3},
        {"skill": "floor_pick", "variant": "default", "seed_list": "demos_smoke", "episodes": 2,
         "object_mass_kg": 0.6, "object_friction": 1.0},
        {"skill": "counter_pick", "variant": "default", "seed_list": "demos_smoke", "episodes": 2},
    ]
    sf = tmp_path / "settings.json"
    sf.write_text(json.dumps(settings), encoding="utf-8")
    out = tmp_path / "out"
    proc = _run(["--settings-file", str(sf), "--body", "fake_body", "--checkpoint", "x.pt",
                 "--out", str(out), "--weight-estimator", "on", "--command-guard", "on",
                 "--work-dir", str(tmp_path / "work"), "--dry-run"])
    assert proc.returncode == 0, proc.stderr
    plan = json.loads(proc.stdout)
    groups = plan["scene_groups"]
    assert len(groups) == 2
    assert [g["scene"]["skill"] for g in groups] == ["floor_pick", "counter_pick"]
    assert groups[0]["settings"] == 2 and groups[1]["settings"] == 1
    first_cmd = " ".join(groups[0]["container_command"])
    assert "--settings-file" in first_cmd and "--weight-estimator on" in first_cmd
    written = json.loads(Path(groups[0]["settings_file"]).read_text())
    assert [s["object_mass_kg"] for s in written["settings"]] == [0.1, 0.6]
    assert [s["object_friction"] for s in written["settings"]] == [0.3, 1.0]


def test_settings_file_rejects_unknown_keys(tmp_path):
    sf = tmp_path / "bad.json"
    sf.write_text(json.dumps([{"skill": "floor_pick", "mass": 0.3}]), encoding="utf-8")
    proc = _run(["--settings-file", str(sf), "--body", "fake_body", "--checkpoint", "x.pt",
                 "--out", str(tmp_path / "out"), "--dry-run"])
    assert proc.returncode != 0
    assert "unknown keys" in proc.stderr


def test_configure_scene_cfg_passes_object_friction_material(monkeypatch):
    from policy.manipulation.demo_collection import skill_env

    class Dummy:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class RigidObjectCfg(Dummy):
        class InitialStateCfg(Dummy):
            pass

    class CameraCfg(Dummy):
        class OffsetCfg(Dummy):
            pass

    class Namespace(SimpleNamespace):
        pass

    modules = {}
    for name in ("isaaclab", "isaaclab.sim", "isaaclab.assets", "isaaclab.sensors",
                 "isaaclab.utils", "isaaclab.utils.assets"):
        modules[name] = types.ModuleType(name)
    sim_utils = modules["isaaclab.sim"]
    for cls in ("RigidBodyPropertiesCfg", "MassPropertiesCfg", "CollisionPropertiesCfg",
                "UsdFileCfg", "CuboidCfg", "RigidBodyMaterialCfg", "PinholeCameraCfg"):
        setattr(sim_utils, cls, Dummy)
    modules["isaaclab.assets"].RigidObjectCfg = RigidObjectCfg
    modules["isaaclab.sensors"].ContactSensorCfg = Dummy
    modules["isaaclab.sensors"].TiledCameraCfg = Dummy
    modules["isaaclab.sensors"].CameraCfg = CameraCfg
    modules["isaaclab.utils.assets"].ISAAC_NUCLEUS_DIR = "/fake/nucleus"
    for name, mod in modules.items():
        monkeypatch.setitem(sys.modules, name, mod)

    cfg = Namespace(scene=Namespace(terrain=Namespace(
        terrain_generator=Namespace(sub_terrains={"parkour_flat": Namespace(apply_roughness=True)}))))
    layout = {"object_pos_env": [0.4, 0.0, 0.0], "object_yaw": 0.0, "robot_xy": [0.0, 0.0],
              "robot_yaw": 0.0, "support_z": 0.0}
    skill_env.configure_scene_cfg(cfg, "floor_pick", [layout], object_mass_kg=0.6,
                                  object_friction=0.3)
    spawn = cfg.scene.skill_object.kwargs["spawn"]
    assert spawn.kwargs["mass_props"].kwargs["mass"] == 0.6
    assert spawn.kwargs["physics_material"].kwargs["static_friction"] == 0.3
    assert spawn.kwargs["physics_material"].kwargs["dynamic_friction"] == 0.3


def test_set_object_physics_overrides_per_env_mass_and_resets_friction(monkeypatch):
    from policy.manipulation.demo_collection import skill_env

    class FakeView:
        def __init__(self, materials):
            self.materials = materials.clone()
            self.writes = []

        def get_material_properties(self):
            return self.materials

        def set_material_properties(self, materials, ids):
            self.materials[:] = materials
            self.writes.append(ids)

    class FakeAsset:
        def __init__(self, update_mass=True, fail_inertia=False):
            self.device = "cpu"
            self.data = SimpleNamespace(
                body_mass=SimpleNamespace(torch=torch.tensor([[0.35], [0.35]])),
                body_inertia=SimpleNamespace(torch=torch.ones((2, 1, 9))),
            )
            self.root_view = FakeView(torch.tensor([[[0.7, 0.7, 0.0]], [[0.7, 0.7, 0.0]]]))
            self.mass_calls = []
            self.inertia_calls = []
            self.update_mass = update_mass
            self.fail_inertia = fail_inertia

        def set_masses_index(self, masses, body_ids, env_ids):
            self.mass_calls.append((masses.clone(), env_ids.clone()))
            if self.update_mass:
                for k, env_id in enumerate(env_ids.tolist()):
                    self.data.body_mass.torch[env_id, 0] = masses[k, 0]

        def set_inertias_index(self, inertias, body_ids, env_ids):
            if self.fail_inertia:
                raise RuntimeError("inertia write rejected")
            self.inertia_calls.append((inertias.clone(), env_ids.clone()))
            for k, env_id in enumerate(env_ids.tolist()):
                self.data.body_inertia.torch[env_id] = inertias[k]

    monkeypatch.setitem(sys.modules, "warp", SimpleNamespace(
        to_torch=lambda x: x, from_torch=lambda x, dtype=None: x,
        float32="f32", int32="i32",
    ))
    env = object.__new__(skill_env.RealSkillEnv)
    env.torch = torch
    env.device = "cpu"
    env.object_asset = FakeAsset()
    env.num_envs = 2
    env.set_object_physics(masses=[0.1, 0.6], frictions=[0.3, 1.0])
    assert env.object_asset.mass_calls[0][0].flatten().tolist() == pytest.approx([0.1, 0.6])
    assert env.object_asset.root_view.materials[0, 0, 0].item() == pytest.approx(0.3)
    assert env.object_asset.root_view.materials[0, 0, 1].item() == pytest.approx(0.3)
    assert env.object_asset.root_view.materials[1, 0, 0].item() == pytest.approx(1.0)
    base_inertia = torch.ones((2, 1, 9))
    assert env.object_asset.inertia_calls[0][0][0].mean().item() == pytest.approx(0.1 / 0.35)
    assert env.object_asset.inertia_calls[0][0][1].mean().item() == pytest.approx(0.6 / 0.35)
    assert env.applied_object_mass_kg == pytest.approx([0.1, 0.6])
    assert env.applied_object_friction == pytest.approx([0.3, 1.0])
    # A later setting without an override restores the original mass and friction.
    env.set_object_physics(masses=[None, None], frictions=[None, None])
    assert env.object_asset.mass_calls[1][0].flatten().tolist() == pytest.approx([0.35, 0.35])
    assert env.object_asset.root_view.materials[0, 0, 0].item() == pytest.approx(0.7)
    assert env.object_asset.root_view.materials[1, 0, 0].item() == pytest.approx(0.7)
    # Repeated overrides use the stored base mass/inertia, not the previous result.
    env.set_object_physics(masses=[0.1], frictions=[0.3])
    assert env.object_asset.inertia_calls[-1][0][0].mean().item() == pytest.approx(0.1 / 0.35)
    assert base_inertia.mean().item() == 1.0


def test_set_object_physics_raises_when_api_or_readback_fails(monkeypatch):
    from policy.manipulation.demo_collection import skill_env

    monkeypatch.setitem(sys.modules, "warp", SimpleNamespace(
        to_torch=lambda x: x, from_torch=lambda x, dtype=None: x,
        float32="f32", int32="i32",
    ))

    class NoApi:
        data = SimpleNamespace(body_mass=SimpleNamespace(torch=torch.ones((1, 1))),
                               body_inertia=SimpleNamespace(torch=torch.ones((1, 1, 9))))

    env = object.__new__(skill_env.RealSkillEnv)
    env.torch = torch
    env.device = "cpu"
    env.num_envs = 1
    env.object_asset = NoApi()
    with pytest.raises(RuntimeError, match="set_masses_index"):
        env.set_object_physics(masses=[0.2], frictions=None)

    # A fake asset that does not update body_mass must trip the readback check.
    class BadReadback:
        def __init__(self):
            self.device = "cpu"
            self.data = SimpleNamespace(
                body_mass=SimpleNamespace(torch=torch.tensor([[0.35]])),
                body_inertia=SimpleNamespace(torch=torch.ones((1, 1, 9))),
            )
            self.root_view = SimpleNamespace(
                get_material_properties=lambda: torch.tensor([[[0.7, 0.7, 0.0]]]),
                set_material_properties=lambda mats, ids: None,
            )

        def set_masses_index(self, **kwargs):
            pass

        def set_inertias_index(self, **kwargs):
            pass

    env.object_asset = BadReadback()
    with pytest.raises(RuntimeError, match="mass readback mismatch"):
        env.set_object_physics(masses=[0.9], frictions=None)

    # A failing inertia write must propagate, not be swallowed.
    class BadInertia(BadReadback):
        def set_masses_index(self, masses, body_ids, env_ids):
            for k, env_id in enumerate(env_ids.tolist()):
                self.data.body_mass.torch[env_id, 0] = masses[k, 0]

        def set_inertias_index(self, **kwargs):
            raise RuntimeError("inertia write rejected")

    env2 = object.__new__(skill_env.RealSkillEnv)
    env2.torch = torch
    env2.device = "cpu"
    env2.num_envs = 1
    env2.object_asset = BadInertia()
    with pytest.raises(RuntimeError, match="inertia write rejected"):
        env2.set_object_physics(masses=[0.2], frictions=None)


def test_apply_object_physics_precedence_setting_then_layout_then_catalogue(monkeypatch):
    from scripts.box_g import run_skill_demos as runner
    from policy.manipulation.demo_collection import scenes

    calls = []

    class FakeEnv:
        object_asset = object()

        def base_object_physics(self):
            return {"mass_kg": [0.35] * 3, "friction": [0.7] * 3}

        def set_object_physics(self, masses=None, frictions=None):
            calls.append((list(masses), list(frictions)))

        def read_object_physics(self):
            return {"mass_kg": list(calls[-1][0]), "friction": list(calls[-1][1])}

    layouts = [
        {**scenes.sample_layout("floor_pick", 70000), "object_mass_kg": 0.1, "object_friction": 0.2},
        {**scenes.sample_layout("floor_pick", 70001), "object_mass_kg": 0.6},
        {**scenes.sample_layout("floor_pick", 60005)},
    ]
    assert layouts[2].get("object_mass_kg") is None
    summary = {}
    args = SimpleNamespace(object_mass_kg=0.5, object_friction=None, _settings_launch=True)
    runner._apply_object_physics(args, FakeEnv(), layouts, summary)
    # setting mass wins over layout; layout mass/friction used where setting absent.
    assert calls[0][0] == [0.5, 0.5, 0.5]
    assert calls[0][1] == [0.2, 0.7, 0.7]
    assert summary["applied_object_mass_kg"] == [0.5, 0.5, 0.5]
    assert summary["applied_object_friction"] == [0.2, 0.7, 0.7]
    assert summary["object_mass_source"] == "setting"

    calls.clear()
    summary2 = {}
    args2 = SimpleNamespace(object_mass_kg=None, object_friction=None, _settings_launch=True)
    runner._apply_object_physics(args2, FakeEnv(), layouts, summary2)
    catalogue = float(scenes.OBJECT_SPECS[layouts[0]["object"]]["mass_kg"])
    assert calls[0][0] == pytest.approx([0.1, 0.6, catalogue])
    assert summary2["object_mass_source"] == "layout"

    # Single-run path uses the same layout precedence when no settings flag is present.
    calls.clear()
    summary3 = {}
    args3 = SimpleNamespace(object_mass_kg=None, object_friction=None)
    runner._apply_object_physics(args3, FakeEnv(), layouts, summary3)
    assert calls[0][0] == pytest.approx([0.1, 0.6, catalogue])
    assert summary3["applied_object_mass_kg"] == pytest.approx([0.1, 0.6, catalogue])


def test_make_experts_grip_test_uses_interface_and_layout_skill(monkeypatch):
    from policy.manipulation.demo_collection import scenes, skill_env

    calls = []

    def make_grip_test_expert(expert_cfg, params, *, seed, object_yaw, object_size,
                              object_shape, support_z, nominal_height, skill, chooser_cfg):
        calls.append({"seed": seed, "object_shape": object_shape, "skill": skill})
        return SimpleNamespace(seed=seed)

    from policy.manipulation.skills.object_lift import grip_test as grip_mod

    monkeypatch.setattr(grip_mod, "make_grip_test_expert", make_grip_test_expert)
    layouts = [
        {**scenes.sample_layout("floor_pick", scenes.SMOKE_SEEDS[0]), "layout_skill": "floor_pick"},
        {**scenes.sample_layout("floor_pick", scenes.SMOKE_SEEDS[1]), "layout_skill": "floor_pick"},
    ]
    experts = skill_env.make_experts("grip_test", layouts, {}, {}, nominal_height=0.38)
    assert len(experts) == 2
    assert [c["skill"] for c in calls] == ["floor_pick", "floor_pick"]
    assert calls[0]["object_shape"] == "cylinder"


def test_ladder_records_from_summary_keeps_diagnostics_per_try(monkeypatch):
    from policy.manipulation.demo_collection import scenes, skill_runner
    from scripts.box import ladder

    seed = scenes.SMOKE_SEEDS[0]
    layout = scenes.sample_layout("floor_pick", seed)
    summary = {
        "seeds": [seed],
        "episodes": [{
            "seed": seed, "success": True, "failure_tag": None, "reason": "",
            "diagnostics": {"hold_depth_m": 0.012, "hold_depth_possible_m": 0.015,
                            "object_slip_m": 0.0004, "retries": 0, "fail_reason": None},
        }],
    }
    config = ladder.load_config()
    settings = [{"skill": "floor_pick", "layout_skill": "floor_pick"}]
    # sample_layout must see the same skill layout; monkeypatch seed list not needed for one seed.
    records = skill_runner.summary_try_records(summary, settings[0], config)
    assert len(records) == 1
    rec = records[0]
    assert rec["success"] and rec["deep"] is True
    assert rec["hold_depth_m"] == 0.012 and rec["slip_m"] == pytest.approx(0.0004)
    assert rec["cell"] == list(scenes.layout_cell("floor_pick", layout))


def test_execute_settings_runs_in_order_and_applies_physics(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from scripts.box_g import run_skill_demos as runner

    calls = []

    class DummyEnv:
        def __init__(self):
            self.layouts = []
            self.physics = []

        def set_layouts(self, layouts):
            self.layouts = layouts

        def set_object_physics(self, masses=None, frictions=None):
            self.physics.append((masses, frictions))

    def fake_execute_one(item_args, env, seeds, layouts, *, close_env=True):
        calls.append({"out": item_args.out, "mass": item_args.object_mass_kg,
                      "friction": item_args.object_friction, "close": close_env,
                      "settings_launch": getattr(item_args, "_settings_launch", False)})
        Path(item_args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(item_args.out).with_suffix(".summary.json").write_text("{}", encoding="utf-8")
        return {"summary": str(Path(item_args.out).with_suffix(".summary.json"))}

    monkeypatch.setattr(runner, "_execute_one", fake_execute_one)
    args = SimpleNamespace(skill="grip_test", variant="default", seed_list="demos_smoke",
                           object_mass_kg=None, object_friction=None)
    items = [
        {"skill": "grip_test", "layout_skill": "floor_pick", "seeds": [90000, 90001],
         "object_mass_kg": 0.1, "object_friction": 0.3, "out": "a.hdf5"},
        {"skill": "grip_test", "layout_skill": "floor_pick", "seeds": [90000],
         "out": "b.hdf5"},
    ]
    env = DummyEnv()
    finals = runner.execute_settings(args, env, items, tmp_path)
    assert len(finals) == 2
    assert [c["mass"] for c in calls] == [0.1, None]
    assert [c["friction"] for c in calls] == [0.3, None]
    assert calls[0]["close"] is False and calls[1]["close"] is False
    assert Path(calls[0]["out"]).name == "a.hdf5" and Path(calls[1]["out"]).name == "b.hdf5"
    assert all(c["settings_launch"] for c in calls)
    assert all(lay.get("layout_skill") == "floor_pick" for lay in env.layouts)


def test_execute_loop_records_diagnostics_in_summary_and_trace(tmp_path, monkeypatch):
    import importlib.util

    from policy.manipulation.demo_collection import scenes, skill_env
    from scripts.box_g import run_skill_demos as runner

    e2e_path = REPO / "policy/manipulation/demo_collection/tests/test_e2e_skill_env.py"
    spec = importlib.util.spec_from_file_location("_e2e_fakes", e2e_path)
    e2e = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(e2e)
    e2e._install_fake_isaaclab(monkeypatch)
    monkeypatch.setattr(skill_env, "_load_body_common", lambda: e2e.FakeCommon())
    orig_make = skill_env.make_experts

    def wrapped_make(*a, **k):
        experts = orig_make(*a, **k)
        for expert in experts:
            expert.diagnostics = lambda: {
                "hold_depth_m": 0.012, "hold_depth_possible_m": 0.015,
                "object_slip_m": 0.0005, "retries": 0, "fail_reason": None,
            }
        return experts

    monkeypatch.setattr(skill_env, "make_experts", wrapped_make)
    out = tmp_path / "one.hdf5"
    args = e2e._args("floor_pick", 1, out)
    seeds = [scenes.SMOKE_SEEDS[0]]
    layouts = [scenes.sample_layout("floor_pick", seeds[0])]
    env = skill_env.RealSkillEnv(args, "floor_pick", layouts, e2e.expert_mod.load_expert_config())
    final = runner.execute_loop(args, env, seeds, layouts)
    summary = json.loads(Path(final["summary"]).read_text())
    diag = summary["episodes"][0]["diagnostics"]
    assert diag["hold_depth_m"] == 0.012 and diag["object_slip_m"] == 0.0005

    trace = np.load(tmp_path / "traces" / f"one__floor_pick_seed{seeds[0]}.npz", allow_pickle=False)
    assert float(trace["hold_depth_m"]) == pytest.approx(0.012)
    assert float(trace["object_slip_m"]) == pytest.approx(0.0005)
    assert float(trace["hold_depth_possible_m"]) == pytest.approx(0.015)
    assert "finger_force_n" in trace.files


@pytest.mark.parametrize("step2_ok,step2_rule", [(True, {"gate": True}), (False, {"report_only": True})])
def test_execute_settings_stops_remaining_settings_and_writes_skipped(tmp_path, monkeypatch, step2_ok, step2_rule):
    from types import SimpleNamespace

    from scripts.box import ladder as ladder_mod
    from scripts.box_g import run_skill_demos as runner

    cfg = ladder_mod.load_config()
    cfg["scored"] = {**cfg["scored"], "tries": 30, "batch_size": 10,
                     "min_successes": 27, "max_failures": 6}
    calls = []

    def fake_execute_one(item_args, env, seeds, layouts, *, close_env=True):
        calls.append(len(calls))
        success_flags = list(item_args._success_flags)
        episodes = []
        for seed, success in zip(seeds, success_flags):
            diag = {"hold_depth_m": 0.013 if success else 0.0,
                    "hold_depth_possible_m": 0.015,
                    "object_slip_m": 0.0005 if success else 0.01,
                    "retries": 0 if success else 1,
                    "fail_reason": None if success else "slip"}
            episodes.append({"seed": seed, "success": success, "reason": "" if success else "slip",
                             "failure_tag": None if success else "slip", "diagnostics": diag})
        out = Path(item_args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        summary = {"seeds": seeds, "episodes": episodes, "videos": []}
        out.with_suffix(".summary.json").write_text(json.dumps(summary), encoding="utf-8")
        return {"summary": str(out.with_suffix(".summary.json")), "videos": []}

    monkeypatch.setattr(runner, "_execute_one", fake_execute_one)

    class DummyEnv:
        def set_layouts(self, layouts):
            pass

        def set_object_physics(self, masses=None, frictions=None):
            pass

    class Args(SimpleNamespace):
        @property
        def _success_flags(self):
            return self.__dict__.get("success_flags", [])

    args = Args(skill="floor_pick", body="fake_body", variant="default",
                seed_list="dev_quick", object_mass_kg=None, object_friction=None)
    # Attach per-setting success flags directly in fake by reading a global queue.
    flag_sets = iter([
        [step2_ok] * 5,                                 # step 2: passes its gate, or fails but is report only
        [True] * 9 + [False],                           # batch 0: 1 failure
        [False] * 5 + [True] * 5,                       # batch 1: 6 failures total
        [True] * 10,                                    # batch 2 must be skipped
    ])

    def fake_execute_one2(item_args, env, seeds, layouts, *, close_env=True):
        calls.append(len(calls))
        success_flags = next(flag_sets)
        episodes = [{
            "seed": seed, "success": bool(success), "reason": "" if success else "slip",
            "failure_tag": None if success else "slip",
            "diagnostics": {"hold_depth_m": 0.013 if success else 0.0,
                            "hold_depth_possible_m": 0.015,
                            "object_slip_m": 0.0005 if success else 0.01,
                            "retries": 0 if success else 1,
                            "fail_reason": None if success else "slip"},
        } for seed, success in zip(seeds, success_flags)]
        out = Path(item_args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        summary = {"seeds": seeds, "episodes": episodes, "videos": []}
        out.with_suffix(".summary.json").write_text(json.dumps(summary), encoding="utf-8")
        return {"summary": str(out.with_suffix(".summary.json")), "videos": []}

    monkeypatch.setattr(runner, "_execute_one", fake_execute_one2)
    settings = [
        {"skill": "floor_pick", "layout_skill": "floor_pick", "seeds": [90000 + i for i in range(5)],
         "out": "step2.hdf5"},
        {"skill": "floor_pick", "layout_skill": "floor_pick", "seeds": [90100 + i for i in range(10)],
         "out": "scored_00.hdf5"},
        {"skill": "floor_pick", "layout_skill": "floor_pick", "seeds": [90200 + i for i in range(10)],
         "out": "scored_01.hdf5"},
        {"skill": "floor_pick", "layout_skill": "floor_pick", "seeds": [90300 + i for i in range(10)],
         "out": "scored_02.hdf5"},
    ]
    rules = [
        {"start_setting": 0, "step": "2", "total": 5, **step2_rule},
        {"start_setting": 1, "step": "scored", "total": 30, "gate": False},
    ]
    finals = runner.execute_settings(args, DummyEnv(), settings, tmp_path, step_rules=rules,
                                     ladder_config=cfg)
    assert len(calls) == 3
    assert finals[3]["status"] == "SKIPPED"
    assert "stopped at 20 of 30" in finals[3]["reason"]
    skipped_summary = json.loads((tmp_path / "scored_02.summary.json").read_text())
    assert skipped_summary["status"] == "SKIPPED" and skipped_summary["episodes"] == []
    assert "stopped at 20 of 30" in skipped_summary["reason"]


def test_execute_settings_gate_failure_skips_scored_settings(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from scripts.box import ladder as ladder_mod
    from scripts.box_g import run_skill_demos as runner

    cfg = ladder_mod.load_config()
    cfg["scored"] = {**cfg["scored"], "tries": 20, "batch_size": 10,
                     "min_successes": 18, "max_failures": 6}
    calls = []

    def fake_execute_one(item_args, env, seeds, layouts, *, close_env=True):
        calls.append(len(calls))
        episodes = []
        for j, seed in enumerate(seeds):
            success = j >= 2
            episodes.append({
                "seed": seed, "success": success, "reason": "" if success else "slip",
                "failure_tag": None if success else "slip",
                "diagnostics": {"hold_depth_m": 0.013 if success else 0.0,
                                "hold_depth_possible_m": 0.015,
                                "object_slip_m": 0.0005 if success else 0.01,
                                "retries": 0 if success else 1,
                                "fail_reason": None if success else "slip"},
            })
        out = Path(item_args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        summary = {"seeds": seeds, "episodes": episodes, "videos": []}
        out.with_suffix(".summary.json").write_text(json.dumps(summary), encoding="utf-8")
        return {"summary": str(out.with_suffix(".summary.json")), "videos": []}

    monkeypatch.setattr(runner, "_execute_one", fake_execute_one)

    class DummyEnv:
        def set_layouts(self, layouts):
            pass

        def set_object_physics(self, masses=None, frictions=None):
            pass

    args = SimpleNamespace(skill="floor_pick", body="fake_body", variant="default",
                           seed_list="dev_quick", object_mass_kg=None, object_friction=None)
    settings = [
        {"skill": "floor_pick", "layout_skill": "floor_pick", "seeds": [90000 + i for i in range(5)],
         "out": "step2.hdf5"},
        {"skill": "floor_pick", "layout_skill": "floor_pick", "seeds": [90100 + i for i in range(10)],
         "out": "scored_00.hdf5"},
        {"skill": "floor_pick", "layout_skill": "floor_pick", "seeds": [90200 + i for i in range(10)],
         "out": "scored_01.hdf5"},
    ]
    rules = [
        {"start_setting": 0, "step": "2", "total": 5, "gate": True},
        {"start_setting": 1, "step": "scored", "total": 20, "gate": False},
    ]
    finals = runner.execute_settings(args, DummyEnv(), settings, tmp_path, step_rules=rules,
                                     ladder_config=cfg)
    assert len(calls) == 1
    assert finals[1]["status"] == "SKIPPED" and "gate not passed" in finals[1]["reason"]
    assert finals[2]["status"] == "SKIPPED"
    assert (tmp_path / "scored_00.summary.json").is_file()


def test_run_settings_paths_include_body_and_out_folder(tmp_path):
    settings = [{"skill": "floor_pick", "variant": "default", "seed_list": "dev_quick",
                 "episodes": 1}]
    sf = tmp_path / "settings.json"
    sf.write_text(json.dumps(settings), encoding="utf-8")
    plans = []
    for idx, (body, out_name) in enumerate((("body_a", "out_a"), ("body_b", "out_b"))):
        proc = _run(["--settings-file", str(sf), "--body", body, "--checkpoint", "x.pt",
                     "--out", str(tmp_path / out_name), "--dry-run",
                     "--work-dir", str(tmp_path / "work")])
        assert proc.returncode == 0, proc.stderr
        plans.append(json.loads(proc.stdout)["scene_groups"][0])
    assert plans[0]["settings_file"] != plans[1]["settings_file"]
    assert plans[0]["log_path"] != plans[1]["log_path"]
    assert "body_a" in plans[0]["settings_file"] and "out_a" in plans[0]["settings_file"]
    assert "body_b" in plans[1]["settings_file"] and "out_b" in plans[1]["settings_file"]


def test_setting_seeds_layouts_uses_grip_test_placement():
    from scripts.box_g import run_skill_demos as runner
    from policy.manipulation.demo_collection import scenes

    _seeds, layouts = runner._setting_seeds_layouts(
        "grip_test", {"layout_skill": "floor_pick", "seeds": [60005]}
    )
    assert layouts[0] == {**scenes.sample_grip_test_layout("floor_pick", 60005), "layout_skill": "floor_pick"}
    _seeds, layouts = runner._setting_seeds_layouts(
        "drawer", {"layout_skill": "drawer", "variant": "grip_test", "seeds": [60005]}
    )
    assert layouts[0] == scenes.sample_grip_test_layout("drawer", 60005)


def test_apply_object_physics_resets_carried_over_values_on_next_setting(monkeypatch):
    from scripts.box_g import run_skill_demos as runner
    from policy.manipulation.demo_collection import scenes

    class FakeEnv:
        object_asset = object()

        def __init__(self):
            self.mass = [0.35]
            self.friction = [0.7]
            self.calls = []

        def base_object_physics(self):
            return {"mass_kg": [0.35], "friction": [0.7]}

        def set_object_physics(self, masses=None, frictions=None):
            self.mass = list(masses)
            self.friction = list(frictions)
            self.calls.append((list(masses), list(frictions)))

        def read_object_physics(self):
            return {"mass_kg": list(self.mass), "friction": list(self.friction)}

    env = FakeEnv()
    layout = scenes.sample_layout("floor_pick", 60005)
    catalogue = float(scenes.OBJECT_SPECS[layout["object"]]["mass_kg"])
    first_summary, second_summary = {}, {}
    first_args = SimpleNamespace(object_mass_kg=0.5, object_friction=0.3, _settings_launch=True)
    second_args = SimpleNamespace(object_mass_kg=None, object_friction=None, _settings_launch=True)
    runner._apply_object_physics(first_args, env, [layout], first_summary)
    assert first_summary["applied_object_mass_kg"] == pytest.approx([0.5])
    assert first_summary["applied_object_friction"] == pytest.approx([0.3])
    runner._apply_object_physics(second_args, env, [layout], second_summary)
    assert second_summary["applied_object_mass_kg"] == pytest.approx([catalogue])
    assert second_summary["applied_object_friction"] == pytest.approx([0.7])
    assert second_summary["object_mass_source"] == "catalogue"
    assert second_summary["object_friction_source"] == "base"
    assert env.calls[-1] == ([catalogue], [0.7])


def test_run_settings_launches_one_container_per_scene(tmp_path, monkeypatch):
    from scripts.box import box_jobs
    from scripts.box_g import run_skill_demos as rsd

    launched = []
    monkeypatch.setattr(box_jobs, "run_inner", lambda name, inner, log, **kw: launched.append((name, log)) or (0, log))
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({"settings": [
        {"skill": "grip_test", "layout_skill": "floor_pick", "seeds": [60005], "object_mass_kg": 0.1},
        {"skill": "grip_test", "layout_skill": "floor_pick", "seeds": [60006], "object_mass_kg": 0.6},
    ]}), encoding="utf-8")
    rc = rsd.main(["--settings-file", str(settings), "--skill", "", "--body", "go2_arx5_joint_body_v5",
                   "--checkpoint", "/workspace/x.pt", "--out", str(tmp_path / "out"),
                   "--work-dir", str(tmp_path / "work"), "--data-dir", str(tmp_path / "data")])
    assert rc == 0 and len(launched) == 1
    inside = []
    monkeypatch.setattr(rsd, "run_inside", lambda args: inside.append(args.settings_file) or 0)
    assert rsd.main(["--settings-file", str(settings), "--skill", "", "--body", "x", "--run-inside"]) == 0
    assert inside == [str(settings)] and len(launched) == 1
