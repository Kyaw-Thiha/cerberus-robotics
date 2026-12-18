"""Pure-python tests for scripts/arena_mimic_go2_arx5.py (no Isaac, no GPU)."""

import json
import subprocess
import sys
import types
from pathlib import Path

import arena_mimic_go2_arx5 as am
import numpy as np
import pytest

from common.cerberus_worlds.arena_assets import go2_arx5_embodiment as emb

ROOT = Path(__file__).resolve().parents[2]


def parse(*argv):
    return am.build_parser().parse_args(list(argv))


def test_module_import_is_isaac_free():
    code = (
        "import sys\n"
        f"sys.path.insert(0, {str(ROOT / 'scripts')!r})\n"
        "import arena_mimic_go2_arx5\n"
        "bad = [m for m in sys.modules if m.split('.')[0] in ('isaaclab', 'isaaclab_arena', 'isaaclab_tasks', 'isaacsim', 'omni', 'pxr', 'torch')]\n"
        "assert not bad, bad\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True, cwd=ROOT)


def test_script_never_imports_a_backend_directly():
    source = (ROOT / "scripts" / "arena_mimic_go2_arx5.py").read_text()
    assert "cerberus_worlds.backends" not in source
    assert "registry.get_backend(BACKEND)" in source and am.BACKEND == "arena"


# --- subcommand parsing -------------------------------------------------------------------------------------
def test_subcommand_required_and_known():
    with pytest.raises(SystemExit):
        parse()
    with pytest.raises(SystemExit):
        parse("train")
    assert am.COMMANDS == ("smoke", "record", "annotate", "generate")


@pytest.mark.parametrize("command", am.COMMANDS)
def test_every_subcommand_has_the_common_flags(command):
    args = parse(command)
    assert args.command == command
    assert args.num_envs == am.DEFAULT_NUM_ENVS[command]
    assert args.report == am.DEFAULT_REPORTS[command]
    assert args.headless is False and args.dry_run is False and args.watchdog_s == 900.0
    args = parse(command, "--num_envs", "3", "--report", "r.json", "--headless", "--watchdog_s", "5", "--dry-run")
    assert (args.num_envs, args.report, args.headless, args.watchdog_s, args.dry_run) == (3, "r.json", True, 5.0, True)
    assert parse(command, "--dry_run").dry_run is True
    # kitchen flags are shared by all stages
    assert parse(command, "--robot_xy", "2", "-1").robot_xy == [2.0, -1.0]
    assert parse(command).kitchen_scene == emb.DEFAULT_KITCHEN_REF


def test_stage_specific_flags_and_defaults():
    assert parse("smoke").steps == 30 and parse("smoke").env_kind == "mimic"
    r = parse(
        "record", "--num_demos", "3", "--output", "x.hdf5", "--grasp_z_offset", "0.01", "--grasp_yaw_deg", "37.5"
    )
    assert (r.num_demos, r.output, r.grasp_z_offset, r.grasp_yaw_deg) == (3, "x.hdf5", 0.01, 37.5)
    assert parse("record").grasp_yaw_deg == pytest.approx(90.0)
    a = parse("annotate")
    assert (a.input_file, a.output_file, a.engine) == (am.DEFAULT_RECORDED, am.DEFAULT_ANNOTATED, "inprocess")
    g = parse("generate")
    assert (g.input_file, g.output_file, g.generation_num_trials) == (am.DEFAULT_ANNOTATED, am.DEFAULT_GENERATED, 10)
    assert g.num_envs == 4 and g.arena_root == am.DEFAULT_ARENA_ROOT


def test_object_yaw_extraction_and_grasp_quaternion_order():
    calls = []
    extracted_yaw = object()

    class FakeMathUtils:
        @staticmethod
        def euler_xyz_from_quat(quaternion):
            calls.append(("euler_xyz_from_quat", quaternion))
            return object(), object(), extracted_yaw

        @staticmethod
        def quat_mul(left, right):
            calls.append(("quat_mul", left, right))
            return ("mul", left, right)

    object_quat, q_yaw, q_pitch, eef = object(), object(), object(), object()
    yaw = am._yaw_from_quaternion(FakeMathUtils, object_quat)
    result = am._compose_grasp_orientation(FakeMathUtils, q_yaw, q_pitch, eef)

    assert yaw is extracted_yaw
    assert calls == [
        ("euler_xyz_from_quat", object_quat),
        ("quat_mul", q_yaw, q_pitch),
        ("quat_mul", ("mul", q_yaw, q_pitch), eef),
    ]
    assert result == ("mul", ("mul", q_yaw, q_pitch), eef)

def test_object_yaw_extraction_converts_lab_proxy_array():
    tensor = object()
    proxy = type("ProxyArray", (), {"torch": tensor})()
    seen = []

    class FakeMathUtils:
        @staticmethod
        def euler_xyz_from_quat(quaternion):
            seen.append(quaternion)
            return None, None, "yaw"

    assert am._yaw_from_quaternion(FakeMathUtils, proxy) == "yaw"
    assert seen == [tensor]




def test_validate_args():
    assert am.validate_args(parse("smoke")) == []
    assert any("--grasp_yaw_deg must be finite" in issue for issue in am.validate_args(parse("record", "--grasp_yaw_deg", "nan")))
    assert am.validate_args(parse("record", "--num_envs", "2"))  # single-env recorder
    assert am.validate_args(parse("annotate", "--num_envs", "2"))
    assert am.validate_args(parse("generate", "--num_envs", "8")) == []
    assert am.validate_args(parse("smoke", "--num_envs", "0"))
    assert am.validate_args(parse("smoke", "--steps", "0"))
    assert am.validate_args(parse("record", "--num_demos", "0"))
    assert am.validate_args(parse("record", "--output", "demos.txt"))
    assert am.validate_args(parse("record", "--hover_height", "0"))
    assert am.validate_args(parse("generate", "--input_file", "in.txt"))
    assert am.validate_args(parse("generate", "--seed", "10", "--generation_num_trials", "10"))  # Lab token check
    assert am.validate_args(parse("generate", "--timeout_s", "0"))


def test_export_all_refuses_the_default_training_output_directory():
    args = parse("record", "--export_all")
    problems = am.validate_args(args)
    assert any("--export_all" in p and "data/demos" in p for p in problems)
    assert am.validate_args(parse("record", "--output", "data/demos/other.hdf5", "--export_all"))
    assert am.validate_args(parse("record", "--export_all", "--output", "/tmp/q5_diag.hdf5")) == []


def test_export_all_explicit_output_is_loud_in_the_plan(capsys, tmp_path):
    rc, plan, err = run_dry(
        capsys, "record", "--export_all", "--output", str(tmp_path / "diagnostic.hdf5")
    )
    assert rc == 0, err
    assert plan["diagnostic_export_all"] is True
    assert any("DIAGNOSTIC --export_all" in w and "NOT training data" in w for w in plan["warnings"])
    assert "DIAGNOSTIC --export_all" in err and "NOT training data" in err


def test_export_all_default_record_dry_run_exits_2(capsys):
    rc, plan, err = run_dry(capsys, "record", "--export_all")
    assert rc == 2 and plan is None
    assert "--export_all" in err and "data/demos" in err


def test_attempt_budget_and_waypoint_config():
    assert am.attempt_budget(parse("record", "--num_demos", "4")) == 17
    assert am.attempt_budget(parse("record", "--num_demos", "4", "--max_attempts", "6")) == 6
    cfg = am.pick_place_config(parse("record", "--hover_height", "0.12", "--object_height_m", "0.05"))
    assert cfg.hover_height == 0.12 and cfg.cube_size == 0.05 and cfg.ik_scale == am.layout.IK_ACTION_SCALE


def test_strict_place_flags_default_off_and_propagate(monkeypatch):
    monkeypatch.delenv("CERBERUS_STRICT_PLACE_FLOW", raising=False)
    default = parse("record")
    assert default.strict_place_flow is False
    assert default.strict_place_rest_s == 1.0
    assert default.strict_place_half_extent_m == 0.05
    assert default.strict_place_z_tol_m == 0.015
    cfg = am.pick_place_config(default)
    assert cfg.strict_place_flow is False
    assert cfg.strict_place_half_extents_m == (0.05, 0.05)
    assert cfg.strict_place_z_tol_m == 0.015

    args = parse(
        "record", "--strict_place_flow", "--strict_place_rest_s", "1.0",
        "--strict_place_half_extent_m", "0.05", "--strict_place_z_tol_m", "0.015",
    )
    assert args.strict_place_flow is True
    cfg = am.pick_place_config(args)
    assert cfg.strict_place_flow is True
    assert cfg.strict_place_half_extents_m == (0.05, 0.05)
    assert cfg.strict_place_z_tol_m == 0.015

    monkeypatch.setenv("CERBERUS_STRICT_PLACE_FLOW", "1")
    assert parse("record").strict_place_flow is True  # q4_run forwards fixed flags only


def test_strict_place_arg_validation():
    for bad in (
        ("--strict_place_rest_s", "-0.1"),
        ("--strict_place_half_extent_m", "0"),
        ("--strict_place_z_tol_m", "-0.01"),
    ):
        assert am.validate_args(parse("record", *bad)), bad


def test_strict_place_gate_blocks_early_env_success_and_requires_one_second_after_done(monkeypatch):
    # pre-registered rest_time_s 1.0 at control dt 0.05 -> 21 samples span (21-1)*0.05 = 1.0 s
    assert am.strict_place_hold_samples(1.0, 0.05) == 21
    assert am.strict_place_success_allowed(False, False, 0, 1.0, 0.05) is True  # old behavior
    assert am.strict_place_success_allowed(True, False, 999, 1.0, 0.05) is False  # before release/retreat
    assert am.strict_place_success_allowed(True, True, 20, 1.0, 0.05) is False
    assert am.strict_place_success_allowed(True, True, 21, 1.0, 0.05) is True
    with pytest.raises(ValueError):
        am.strict_place_hold_samples(-1.0, 0.05)
    with pytest.raises(ValueError):
        am.strict_place_hold_samples(1.0, 0.0)


def test_strict_place_dry_run_plan_shows_strict_fields(capsys, monkeypatch):
    monkeypatch.delenv("CERBERUS_STRICT_PLACE_FLOW", raising=False)
    rc, plan, err = run_dry(
        capsys, "record", "--strict_place_flow", "--output", "/tmp/strict_place_dry.hdf5"
    )
    assert rc == 0, err
    assert plan["waypoints"]["strict_place_flow"] is True
    assert plan["waypoints"]["strict_place_half_extents_m"] == [0.05, 0.05]
    assert plan["waypoints"]["strict_place_z_tol_m"] == 0.015


# --- dry-run plans -------------------------------------------------------------------------------------------
def run_dry(capsys, *argv):
    rc = am.main([*argv, "--dry-run"])
    captured = capsys.readouterr()
    return rc, (json.loads(captured.out) if captured.out.strip() else None), captured.err


def test_smoke_dry_run_resolves_the_plan(capsys):
    rc, plan, err = run_dry(capsys, "smoke")
    assert rc == 0, err
    assert plan["command"] == "smoke" and plan["backend"] == "arena" and plan["backend_class"] == "ArenaBackend"
    assert plan["scene_id"] == "lightwheel_kitchen_one_wall_coastal"
    assert plan["scene"]["kind"] == "lightwheel"
    e = plan["embodiment"]
    assert e["name"] == "go2_arx5" and e["fixed_base"] is True and e["leg_action_term"] is None
    assert e["action_dim"] == 7
    assert e["arm_action"]["body_name"] == "eef_link" and e["arm_action"]["scale"] == 0.5
    assert e["arm_action"]["joint_names"] == [f"joint{i}" for i in range(1, 7)]
    assert e["gripper_action"]["joint_names"] == ["joint7", "joint8"]
    assert "eef_pos" in e["observation_terms"] and "eef_quat" in e["observation_terms"]
    assert e["ee_frame"]["name"] == "ee_frame"
    assert len(e["joint_groups"]["legs"]) == 12
    assert plan["environment"]["name"] == emb.ENV_NAME and plan["environment"]["options"]["pick_object"] == "sweet_potato"
    assert plan["environment"]["geometry"]["robot_yaw_rad"] == 0.0
    assert plan["cameras"]["enabled"] is False and plan["cameras"]["camera_mode"] == "fixed"
    assert plan["cameras"]["camera_resolution"] == 224 and plan["cameras"]["camera_randomization"] == "off"
    assert plan["steps"] == 30 and plan["env_kind"] == "mimic" and plan["problems"] == []


def test_camera_flags_flow_into_the_plan_and_lab_command(capsys):
    rc, plan, err = run_dry(
        capsys,
        "generate",
        "--enable_cameras",
        "--camera_mode",
        "body",
        "--camera_resolution",
        "96",
        "--camera_randomization",
        "light",
        "--overwrite",
        "--input_file",
        "/tmp/none.hdf5",
        "--output_file",
        "/tmp/none_out.hdf5",
    )
    assert rc == 0, err
    assert plan["cameras"] == {
        "camera_mode": "body",
        "camera_resolution": 96,
        "camera_randomization": "light",
        "update_period_s": 0.0,
        "camera_names": ["wrist_cam", "global_cam"],
        "enabled": True,
    }
    cmd = plan["lab_command"]
    for expected in ("--enable_cameras", "--camera_mode", "body", "--camera_resolution", "96", "--camera_randomization", "light"):
        assert expected in cmd
    assert am.camera_sensors_enabled(parse("smoke")) is False
    assert am.camera_sensors_enabled(parse("smoke", "--enable_cameras")) is True


def test_dry_run_accepts_scene_refs_and_flags(capsys):
    rc, plan, _ = run_dry(
        capsys, "smoke", "--kitchen_scene", "lightwheel:3:5", "--num_envs", "4", "--env_kind", "rl", "--pick_object", "jug"
    )
    assert rc == 0
    assert plan["scene_id"] == "lightwheel_kitchen_l_shaped_modern1"
    assert plan["num_envs"] == 4 and plan["env_kind"] == "rl" and plan["environment"]["options"]["pick_object"] == "jug"
    rc, plan, _ = run_dry(capsys, "smoke", "--kitchen_scene", "lightwheel_kitchen_galley_rustic")
    assert rc == 0 and plan["scene_id"] == "lightwheel_kitchen_galley_rustic"


def test_dry_run_bad_scene_ref_is_exit_2(capsys):
    rc, plan, err = run_dry(capsys, "smoke", "--kitchen_scene", "lightwheel:11:1")
    assert rc == 2 and plan is None and "Bad Lightwheel ref" in err


def test_dry_run_non_lightwheel_scene_is_a_problem(capsys):
    rc, plan, err = run_dry(capsys, "smoke", "--kitchen_scene", "stock")
    assert rc == 1 and plan["problems"] and "Lightwheel" in err


def test_record_dry_run_plan(capsys, tmp_path):
    rc, plan, err = run_dry(capsys, "record", "--num_demos", "4", "--output", str(tmp_path / "d.hdf5"))
    assert rc == 0, err
    assert plan["num_demos"] == 4 and plan["attempt_budget"] == 17
    assert plan["waypoints"]["ik_scale"] == 0.5 and plan["waypoints"]["cube_size"] == 0.04
    assert plan["grasp_yaw_offset_deg"] == pytest.approx(90.0)
    assert plan["grasp_yaw_mode"] == "object_yaw_plus_offset"
    assert plan["output"].endswith("d.hdf5")


def test_record_dry_run_refuses_to_overwrite(capsys, tmp_path):
    out = tmp_path / "d.hdf5"
    out.write_text("x")
    rc, plan, err = run_dry(capsys, "record", "--output", str(out))
    assert rc == 1 and "exists" in err
    rc, _, _ = run_dry(capsys, "record", "--output", str(out), "--overwrite")
    assert rc == 0


def test_annotate_dry_run_default_engine_is_inprocess(capsys):
    rc, plan, err = run_dry(capsys, "annotate")
    assert rc == 0, err
    assert plan["engine"] == "inprocess" and "lab_command" not in plan
    assert plan["input_file"] == am.DEFAULT_RECORDED


def test_annotate_dry_run_lab_engine_command(capsys):
    rc, plan, err = run_dry(capsys, "annotate", "--engine", "lab")
    assert rc == 0, err
    cmd = plan["lab_command"]
    assert cmd[1].endswith("isaaclab_mimic/annotate_demos.py")
    assert "--auto" in cmd and "--mimic" in cmd
    assert cmd[cmd.index("--task") + 1] == emb.ENV_NAME
    assert cmd[cmd.index("--external_callback") + 1] == am.INTEROP_CALLBACK
    assert cmd[cmd.index("--external_environment_class_path") + 1] == emb.ENV_FACTORY_PATH
    assert "args_cli.headless" in err  # known Lab-side problem is surfaced


def test_generate_dry_run_command(capsys):
    rc, plan, err = run_dry(
        capsys, "generate", "--generation_num_trials", "25", "--num_envs", "6", "--robot_xy", "2.0", "-2.0"
    )
    assert rc == 0, err
    cmd = plan["lab_command"]
    assert cmd[1].endswith("submodules/IsaacLab/scripts/imitation_learning/isaaclab_mimic/generate_dataset.py")
    assert cmd[cmd.index("--generation_num_trials") + 1] == "25" and cmd[cmd.index("--num_envs") + 1] == "6"
    assert "--mimic" in cmd and "--no_solve_relations" in cmd and "--auto" not in cmd
    # the kitchen flags travel to the interop callback, same values as the other stages
    i = cmd.index("--robot_xy")
    assert cmd[i + 1 : i + 3] == ["2.0", "-2.0"]
    assert cmd[cmd.index("--kitchen_scene") + 1] == "lightwheel:1:1"
    assert plan["lab_command_line"].startswith(cmd[0])


def test_lab_env_makes_repo_importable_and_headless(monkeypatch):
    monkeypatch.setenv("PYTHONPATH", "/somewhere")
    env = am.lab_env()
    assert env["HEADLESS"] == "1"
    assert env["PYTHONPATH"].split(":")[0] == str(am.Path(am.__file__).resolve().parents[1])
    assert "/somewhere" in env["PYTHONPATH"]
    assert "HEADLESS" not in {k: v for k, v in am.lab_env(headless=False).items() if k not in __import__("os").environ}


# --- evaluation functions --------------------------------------------------------------------------------------
def _good_smoke() -> dict:
    return {
        "env_kind": "mimic",
        "num_envs": 1,
        "pick_name": "sweet_potato",
        "action_dim": 7,
        "action_terms": ["arm_action", "gripper_action"],
        "policy_obs_keys": list(emb.OBSERVATION_TERMS),
        "subtask_obs_keys": ["grasp_1"],
        "scene_keys": ["robot", "ee_frame", "sweet_potato", emb.PLATE_NAME],
        "is_fixed_base": True,
        "finite": True,
        "base_z_drift": 0.0,
        "arm_drift_rad": 0.001,
        "pick_dz_to_support": 0.03,
        "plate_dz_to_support": 0.006,
        "mimic_eef_pose_shape": [1, 4, 4],
        "mimic_object_pose_keys": ["sweet_potato", emb.PLATE_NAME],
        "mimic_signal_keys": ["grasp_1"],
    }


def test_evaluate_smoke_pass_and_each_failure():
    assert am.evaluate_smoke(_good_smoke()) == []
    cases = {
        "action_dim": 9,
        "action_terms": ["arm_action", "legs", "gripper_action"],
        "policy_obs_keys": ["actions"],
        "subtask_obs_keys": [],
        "scene_keys": ["robot"],
        "is_fixed_base": False,
        "finite": False,
        "base_z_drift": 0.1,
        "arm_drift_rad": 0.5,
        "pick_dz_to_support": -1.0,
        "mimic_eef_pose_shape": [1, 4],
        "mimic_object_pose_keys": [],
        "mimic_signal_keys": [],
    }
    for key, value in cases.items():
        m = _good_smoke()
        m[key] = value
        assert am.evaluate_smoke(m), key
    rl = _good_smoke()
    rl.update(env_kind="rl", mimic_eef_pose_shape=None, mimic_object_pose_keys=None, mimic_signal_keys=None)
    assert am.evaluate_smoke(rl) == []


def test_evaluate_record():
    ok = {"num_demos": 2, "success": [True, True]}
    assert am.evaluate_record(2, 2, ok, None) == []
    assert am.evaluate_record(3, 2, ok, None)
    assert am.evaluate_record(2, 2, None, None)
    assert am.evaluate_record(2, 2, {"error": "x"}, None)
    assert am.evaluate_record(2, 2, {"num_demos": 1, "success": [True]}, None)
    assert am.evaluate_record(2, 2, {"num_demos": 2, "success": [True, False]}, None)
    assert am.evaluate_record(2, 2, ok, "boom")


def test_failure_diagnostics_include_terminal_pose_errors_and_grasp_signal():
    diagnostic = am._failure_diagnostics(
        obs={
            "policy": {"eef_pos": [[0.30, 0.10, 0.33]], "gripper_pos": [[0.02, 0.03]]},
            "subtask_terms": {"grasp_1": [[True]]},
        },
        target_pos=(0.32, 0.10, 0.33),
        rot_error=(0.0, 0.1, 0.0),
        pick_pose={"position_m": [0.32, 0.1, 0.33], "root_quaternion_wxyz": [1, 0, 0, 0]},
        phase="descend_pick",
        joint_state=[{"name": "joint", "position_rad": 0.5, "soft_limits_rad": [-1, 1]}],
    )
    assert diagnostic["phase"] == "descend_pick"
    assert diagnostic["eef_position_m"] == [0.30, 0.10, 0.33]
    assert diagnostic["target_eef_position_m"] == [0.32, 0.10, 0.33]
    assert diagnostic["position_error_vector_m"] == pytest.approx([0.02, 0.0, 0.0])
    assert diagnostic["position_error_m"] == pytest.approx(0.02)
    assert diagnostic["finger_positions_m"] == [0.02, 0.03]
    assert diagnostic["rotation_error_vector_rad"] == [0.0, 0.1, 0.0]
    assert diagnostic["grasp_1_signal"] is True
    assert diagnostic["pick_object_root_pose"]["position_m"] == [0.32, 0.1, 0.33]
    assert diagnostic["arm_joint_state"][0]["position_rad"] == 0.5
    assert diagnostic["arm_joint_state"][0]["soft_limits_rad"] == [-1.0, 1.0]


def test_evaluate_annotate():
    assert am.evaluate_annotate(3, 3, {"num_demos": 3}) == []
    assert am.evaluate_annotate(0, 0, None)
    assert am.evaluate_annotate(3, 2, {"num_demos": 2})
    assert am.evaluate_annotate(3, 3, {"num_demos": 2})


def test_evaluate_generate():
    ok = {"num_demos": 5, "success": [True] * 5}
    assert am.evaluate_generate(0, False, ok, 5, False) == []
    assert am.evaluate_generate(1, False, ok, 5, False)
    assert am.evaluate_generate(None, True, ok, 5, False)  # killed on timeout
    assert am.evaluate_generate(None, True, ok, 5, True) == []  # explicitly accepted
    assert am.evaluate_generate(0, False, ok, 6, False)
    assert am.evaluate_generate(0, False, None, 1, False)
    assert am.evaluate_generate(0, False, {"num_demos": 1, "success": [False]}, 1, False)


# --- main() flow with fakes: report first, then hard exit with the right code ----------------------------------
@pytest.fixture
def fake_main(monkeypatch, tmp_path):
    state = {"exit": None, "launched": 0, "report_at_exit": None}

    def finish(code):
        state["exit"] = code
        state["report_at_exit"] = report_path.exists()

    report_path = tmp_path / "r.json"
    monkeypatch.setattr(am, "_finish", finish)
    monkeypatch.setattr(am, "_launch_app", lambda args: state.__setitem__("launched", state["launched"] + 1))
    monkeypatch.setattr(am, "_purge_leaked_isaaclab_assets", lambda: None)
    return state, report_path


@pytest.mark.parametrize("verdict, expected", [(True, 0), (False, 1)])
def test_main_writes_report_before_exit(monkeypatch, fake_main, verdict, expected):
    state, report_path = fake_main

    def runner(args, plan, report, path):
        report["passed"], report["failure_reasons"] = verdict, ([] if verdict else ["nope"])

    monkeypatch.setitem(am.RUNNERS, "smoke", runner)
    rc = am.main(["smoke", "--report", str(report_path), "--watchdog_s", "0"])
    assert state["exit"] == expected and rc == expected
    assert state["report_at_exit"] is True and state["launched"] == 1
    data = json.loads(report_path.read_text())
    assert data["passed"] is verdict and data["command"] == "smoke" and data["plan"]["scene_id"]


def test_main_runner_exception_is_a_failed_report(monkeypatch, fake_main):
    state, report_path = fake_main

    def runner(args, plan, report, path):
        report["progress"]["stage"] = "build"
        raise RuntimeError("kaboom")

    monkeypatch.setitem(am.RUNNERS, "record", runner)
    am.main(["record", "--report", str(report_path), "--output", str(report_path.parent / "o.hdf5"), "--watchdog_s", "0"])
    assert state["exit"] == 1
    data = json.loads(report_path.read_text())
    assert data["passed"] is False and "kaboom" in json.dumps(data["failure_reasons"]) and "build" in json.dumps(
        data["failure_reasons"]
    )


def test_generate_does_not_launch_the_app(monkeypatch, fake_main):
    state, report_path = fake_main
    monkeypatch.setitem(
        am.RUNNERS, "generate", lambda a, p, r, path: r.update(passed=True, failure_reasons=[])
    )
    am.main(["generate", "--report", str(report_path), "--output_file", str(report_path.parent / "g.hdf5"), "--watchdog_s", "0"])
    assert state["launched"] == 0 and state["exit"] == 0


def test_lab_subprocess_failure_and_timeout(monkeypatch, tmp_path):
    args = parse(
        "generate", "--report", str(tmp_path / "rep.json"), "--output_file", str(tmp_path / "g.hdf5"), "--timeout_s", "30"
    )
    plan = {"lab_command": [sys.executable, "-c", "raise SystemExit(3)"], "lab_command_line": "x"}
    report = am._new_report(args, plan)
    am._run_lab_subprocess(args, plan, report, tmp_path / "rep.json", "generate")
    assert report["passed"] is False and report["metrics"]["returncode"] == 3
    assert any("exited with code 3" in r for r in report["failure_reasons"])
    assert (tmp_path / "rep.log").exists()

    args.timeout_s = 0.5
    plan = {"lab_command": [sys.executable, "-c", "import time; time.sleep(30)"], "lab_command_line": "x"}
    report = am._new_report(args, plan)
    am._run_lab_subprocess(args, plan, report, tmp_path / "rep.json", "generate")
    assert report["metrics"]["timed_out"] is True and report["passed"] is False
    assert any("--timeout_s" in r for r in report["failure_reasons"])


def test_main_launch_failure_still_leaves_a_failed_report(monkeypatch, fake_main):
    state, report_path = fake_main

    def boom(args):
        raise RuntimeError("no GPU")

    monkeypatch.setattr(am, "_launch_app", boom)
    am.main(["smoke", "--report", str(report_path), "--watchdog_s", "0"])
    assert state["exit"] == 1 and state["report_at_exit"] is True
    data = json.loads(report_path.read_text())
    assert data["passed"] is False and "no GPU" in json.dumps(data["failure_reasons"])


# --- scene membership (BLOCKER 1: InteractiveScene has keys() but no __contains__/__iter__) ------------------
class _FakeScene:
    """Only keys() and __getitem__: the exact protocol of Lab 3.0's InteractiveScene."""

    def __init__(self, names):
        self._entities = {name: object() for name in names}

    def keys(self):
        return self._entities.keys()

    def __getitem__(self, key):
        return self._entities[key]


class _FakeEnv:
    def __init__(self, names):
        self.scene = _FakeScene(names)


def test_scene_keys_helper_uses_keys_and_never_membership():
    env = _FakeEnv(["robot", "contact_pads", "wrist_cam"])
    assert am._scene_keys(env) == {"robot", "contact_pads", "wrist_cam"}
    assert "wrist_cam" in am._scene_keys(env)
    assert "global_cam" not in am._scene_keys(env)
    # Prove the trap this helper exists for: membership falls back to __getitem__(0) -> KeyError.
    with pytest.raises(KeyError):
        assert "wrist_cam" in env.scene
    with pytest.raises(KeyError):
        list(env.scene)


def test_record_uses_scene_keys_not_in_scene_membership():
    source = (ROOT / "scripts" / "arena_mimic_go2_arx5.py").read_text()
    assert 'in env.scene:' not in source  # no membership test (only the docstring mentions the trap)
    assert "set(env.scene.keys())" in source
    assert "camera_names = [n for n in (\"wrist_cam\", \"global_cam\") if n in scene_keys]" in source


def test_camera_recorder_import_is_a_single_pinned_path(monkeypatch):
    source = (ROOT / "scripts" / "arena_mimic_go2_arx5.py").read_text()
    assert "from isaaclab_arena.terms.recorders import PreStepFlatCameraObservationsRecorderCfg" in source
    assert "isaaclab_arena.utils.isaaclab_utils.recorders" not in source
    pin_doc = (ROOT / "docs" / "arena_spike" / "q5" / "ARENA_PIN.md").read_text()
    assert "276d9731356e77e974173f6c47cf53d719a764a9" in pin_doc
    assert "isaaclab_arena/terms/recorders.py" in pin_doc

    sentinel = object()
    pkg = types.ModuleType("isaaclab_arena")
    pkg.__path__ = []
    terms = types.ModuleType("isaaclab_arena.terms")
    terms.__path__ = []
    recorders = types.ModuleType("isaaclab_arena.terms.recorders")
    recorders.PreStepFlatCameraObservationsRecorderCfg = sentinel
    pkg.terms = terms
    terms.recorders = recorders
    monkeypatch.setitem(sys.modules, "isaaclab_arena", pkg)
    monkeypatch.setitem(sys.modules, "isaaclab_arena.terms", terms)
    monkeypatch.setitem(sys.modules, "isaaclab_arena.terms.recorders", recorders)
    assert am._camera_recorder_cfg_cls() is sentinel


# --- camera proof collector (raw depth, even-stride ring) ----------------------------------------------------
class _FakeSensor:
    def __init__(self, size=4):
        self.data = types.SimpleNamespace(
            output={
                "rgb": np.zeros((1, size, size, 3), dtype=np.float32),
                "depth": np.full((1, size, size, 1), 0.5, dtype=np.float32),
            }
        )


class _FakeProofEnv:
    def __init__(self):
        self.scene = {"wrist_cam": _FakeSensor(), "global_cam": _FakeSensor()}


def _fake_imageio(monkeypatch, writes):
    fake = types.ModuleType("imageio")
    v2 = types.ModuleType("imageio.v2")

    def imwrite(path, array):
        writes.append(Path(path))

    v2.imwrite = imwrite
    fake.v2 = v2
    monkeypatch.setitem(sys.modules, "imageio", fake)
    monkeypatch.setitem(sys.modules, "imageio.v2", v2)


def test_camera_proof_saves_raw_metric_depth_and_a_preview(tmp_path, monkeypatch):
    writes = []
    _fake_imageio(monkeypatch, writes)
    depth = np.linspace(0.0, 2.0, 16, dtype=np.float32).reshape(1, 4, 4, 1)
    proof = am._CameraProof(tmp_path, ["wrist_cam"], 4, 0.05, ring=10, max_steps=10)
    frames = {
        "rgb": {"wrist_cam": np.zeros((4, 4, 3), dtype=np.uint8)},
        "depth": am.camera_proof.first_env_frame(depth),
    }
    proof._save_boundary("grasp", frames)
    raw = np.load(tmp_path / "grasp_wrist_depth.npy")
    assert raw.shape == (4, 4) and raw.dtype == np.float32
    assert np.array_equal(raw, depth[0, ..., 0])  # metres, untouched (not 0..1 normalised)
    assert (tmp_path / "grasp_wrist_depth_norm.png") in writes
    assert (tmp_path / "grasp_wrist_rgb.png") in writes


def test_camera_proof_ring_strides_over_the_whole_episode(tmp_path):
    proof = am._CameraProof(tmp_path, ["wrist_cam"], 4, 0.05, ring=3, max_steps=6)
    assert (proof.stride, proof.fps) == (2, 10)
    env = _FakeProofEnv()
    for _ in range(6):
        proof.observe(env, None)
    assert len(proof._frames) == 3  # steps 1, 3, 5, not the last three


def test_camera_proof_boundary_captures_still_land_with_a_ring(tmp_path, monkeypatch):
    writes = []
    _fake_imageio(monkeypatch, writes)
    proof = am._CameraProof(tmp_path, ["wrist_cam"], 4, 0.05, ring=3, max_steps=6)
    proof.observe(_FakeProofEnv(), "start")
    assert "start" in proof.captures
    assert len(proof._frames) == 1


# --- Q5 instrumentation helpers (t5) -------------------------------------------------------------------------
def test_place_forward_offset_shifts_only_the_place_target():
    pick, place = am.offset_targets_forward([0.3, 0.4, 0.3], [0.5, 0.4, 0.32], (0.0, 0.0), 0.0, 0.05)
    assert pick == pytest.approx([0.3, 0.4, 0.3])
    assert place == pytest.approx([0.47, 0.36, 0.32])  # unit base->object (0.6, 0.8)
    # grasp_forward_offset_m keeps shifting BOTH targets; place_forward_offset_m adds to place only
    pick2, place2 = am.offset_targets_forward(
        [0.3, 0.4, 0.3], [0.5, 0.4, 0.32], (0.0, 0.0), 0.02, 0.05
    )
    assert pick2 == pytest.approx([0.288, 0.384, 0.3])
    assert place2 == pytest.approx([0.5 - 0.07 * 0.6, 0.4 - 0.07 * 0.8, 0.32])
    # zero vector guard: targets unchanged
    assert am.offset_targets_forward([0.0, 0.0, 0.3], [0.1, 0.1, 0.3], (0.0, 0.0), 0.02, 0.03) == (
        [0.0, 0.0, 0.3], [0.1, 0.1, 0.3])


def test_place_cli_flag_defaults_and_plan():
    args = parse("record")
    assert args.place_forward_offset_m == 0.0
    assert args.debug_closeup_camera is False and args.debug_closeup_resolution == 512


def test_debug_closeup_plan_does_not_alter_target_cameras(capsys, tmp_path):
    rc, plan, err = run_dry(
        capsys, "record", "--debug_closeup_camera", "--debug_closeup_resolution", "256",
        "--output", str(tmp_path / "d.hdf5"),
    )
    assert rc == 0, err
    assert plan["debug_closeup_camera"]["enabled"] is True
    assert plan["debug_closeup_camera"]["resolution"] == 256
    assert plan["cameras"]["camera_names"] == ["wrist_cam", "global_cam"]
    assert plan["cameras"]["camera_resolution"] == 224 and plan["cameras"]["enabled"] is False
    spec = am.debug_closeup_camera_spec(512)
    assert spec["data_types"] == ["rgb"] and spec["height"] == 512 and spec["width"] == 512
    assert spec["name"] == am.DEBUG_CLOSEUP_CAMERA_NAME and "wrist_cam" not in spec["prim_path"]


def test_contact_sensor_key_lookup_and_real_sensor_conversion():
    assert am.find_contact_sensor_key(["robot", "dex_cube", "contact_sensor_dex_cube"], "dex_cube") == (
        "contact_sensor_dex_cube")
    assert am.find_contact_sensor_key(["robot", "other_sensor"]) is None

    class _Val:
        def __init__(self, values):
            self._values = values

        def detach(self):
            return self

        def cpu(self):
            return self

        def tolist(self):
            return self._values

    class _Values:
        """ProxyArray/torch-like: indexing is not used; .torch holds a convertible tensor."""
        def __init__(self, values):
            self.torch = _Val(values)

    class _SensorData:
        net_forces_w = _Values([[[1.0, 2.0, 2.0], [0.0, 0.0, 4.0]]])
        force_matrix_w = _Values([[[[3.0, 4.0, 0.0]], [[0.0, 5.0, 0.0]]]])

    class _Sensor:
        data = _SensorData()

    class _Env:
        scene = {"contact_sensor_dex_cube": _Sensor()}

    out = am._read_contact_sensor_fields(_Env(), "contact_sensor_dex_cube")
    assert out["pad_cube_net_force_n"] == pytest.approx([3.0, 4.0], abs=1e-3)
    assert out["cube_net_force_w"] == pytest.approx([1.0, 2.0, 6.0], abs=1e-3)
    assert out["pad_cube_force_matrix_n"][0] == pytest.approx([5.0], abs=1e-3)
    assert out["pad_cube_force_matrix_n"][1] == pytest.approx([5.0], abs=1e-3)
    with pytest.raises(KeyError):
        am._read_contact_sensor_fields(_Env(), None)


def test_warp_like_contact_array_is_converted_not_indexed():
    class WarpLike:
        def __getitem__(self, item):
            raise RuntimeError("Item indexing is not supported on wp.array objects")

        def numpy(self):
            return np.asarray([[7.0, 0.0, 0.0]])

    assert am._to_plain(WarpLike()) == [[7.0, 0.0, 0.0]]
    assert am._first_env_vec(WarpLike(), 3) == [7.0, 0.0, 0.0]


def test_place_xy_error_only_in_place_phases():
    target = [1.0, 2.0, 0.32]
    cube = [1.03, 1.96, 0.32]
    assert am.place_xy_error_m("above_place", cube, target) == pytest.approx(0.05, abs=1e-6)
    assert am.place_xy_error_m("descend_place", cube, target) == pytest.approx(0.05, abs=1e-6)
    assert am.place_xy_error_m("open", cube, target) == pytest.approx(0.05, abs=1e-6)
    assert am.place_xy_error_m("retreat", cube, target) == pytest.approx(0.05, abs=1e-6)
    assert am.place_xy_error_m("above_pick", cube, target) is None
    assert am.place_xy_error_m("descend_place", cube, None) is None


def test_joint_limit_margin_and_names():
    margin, names = am.joint_limit_margin_rad(
        [0.0, 0.9, 0.5],
        [[-1.0, 1.0], [0.0, 1.0], [-1.0, 2.0]],
        ["joint1", "joint2", "joint3"],
    )
    assert margin == pytest.approx(0.1, abs=1e-9)
    assert names == ["joint2"]
    # tie -> both names reported
    margin2, names2 = am.joint_limit_margin_rad(
        [1.0, -1.0], [[-1.0, 1.0], [-1.0, 1.0]], ["a", "b"]
    )
    assert margin2 == pytest.approx(0.0) and names2 == ["a", "b"]
    assert am.joint_limit_margin_rad([], [], []) == (None, None)


def test_overlay_lines_include_phase_cube_contact_and_step():
    lines = am.build_overlay_lines("descend_place", 0.335, [25.2, 27.1], 194)
    joined = "\n".join(lines)
    assert "phase: descend_place" in joined
    assert "cube_z: 0.3350" in joined
    assert "25.20" in joined and "27.10" in joined and "N" in joined
    assert "step: 194" in joined
    missing = "\n".join(am.build_overlay_lines("lift", None, None, 3))
    assert "n/a" in missing and "step: 3" in missing


def test_camera_proof_closeup_writes_closeup_mp4_and_draws_overlay(tmp_path, monkeypatch):
    class FakeWriter:
        def __init__(self, path):
            self.path = Path(path)
            self.frames = []
            FakeWriters.append(self)

        def append_data(self, frame):
            self.frames.append(frame)

        def close(self):
            pass

    FakeWriters = []
    fake = types.ModuleType("imageio")
    v2 = types.ModuleType("imageio.v2")

    def imwrite(path, array):
        Path(path).write_bytes(b"png")

    def get_writer(path, **kwargs):
        return FakeWriter(path)

    v2.imwrite = imwrite
    v2.get_writer = get_writer
    fake.v2 = v2
    monkeypatch.setitem(sys.modules, "imageio", fake)
    monkeypatch.setitem(sys.modules, "imageio.v2", v2)

    class Env:
        scene = {"wrist_cam": _FakeSensor(64), "debug_closeup_cam": _FakeSensor(64)}

    proof = am._CameraProof(tmp_path, ["wrist_cam"], 4, 0.05, ring=3, max_steps=3,
                            closeup_camera="debug_closeup_cam")
    proof.add_overlay(1, am.build_overlay_lines("lift", 0.4, [10.0, 12.0], 1))
    proof.observe(Env(), None, step=1, phase="lift")
    summary = proof.finish()
    assert summary["closeup_video"]["path"] == str(tmp_path / "closeup.mp4")
    assert summary["closeup_video"]["frames"] == 1
    writers = {w.path.name: w for w in FakeWriters}
    assert "closeup.mp4" in writers and "side_by_side.mp4" in writers
    # the overlay was drawn (non-black pixels from text) on a copy, raw frame untouched
    assert int(writers["closeup.mp4"].frames[0].sum()) > 0
    assert summary["timeline"]["overlay_steps"] == 1


def test_physics_readback_report_records_errors_without_stage():
    opts = emb.KitchenOptions(object_height_m=0.05, pick_kind="arena", pick_object="dex_cube")
    env = types.SimpleNamespace(scene={"dex_cube": types.SimpleNamespace()}, _probe_cube_edge_m=0.048)
    out = am._physics_readback_report(env, opts)
    assert out["object_height_m"] == 0.05 and out["probe_cube_edge_m"] == 0.048
    assert "mass_kg_physx" in out["cube"]
    assert out["errors"]  # no omni.usd/pxr on the laptop -> recorded, not raised


def test_contact_from_probe_sample_per_pad_total_and_error():
    sample = {
        "pad_cube_contacts": {
            "available": True,
            "pairs": [
                {"pad": "link7", "normal_force_sum_n": 25.5, "force_n": [25.5]},
                {"pad": "link8", "force_n": [-26.0]},  # fallback sum of abs(force_n)
            ],
            "total": 2,
        }
    }
    per_pad, total, status = am.contact_from_probe_sample(sample)
    assert per_pad == [25.5, 26.0] and total == 51.5 and status == "ok"
    bad = {"pad_cube_contacts": {"available": False, "error": "RuntimeError: Item indexing"}}
    assert am.contact_from_probe_sample(bad) == (None, None, "RuntimeError: Item indexing")
    assert am.contact_from_probe_sample(None) == (None, None, "unavailable: no pad contact probe sample")


def test_read_q5_step_context_returns_plain_values_and_never_raises_on_failure():
    opts = emb.KitchenOptions(object_height_m=0.05, pick_kind="arena", pick_object="dex_cube")
    pol = {"eef_pos": [[1.0, 2.0, 0.4]], "eef_quat": [[0.0, 0.0, 0.0, 1.0]]}
    obs = {"policy": {"eef_pos": [[1.0, 2.0, 0.3]], "eef_quat": [[0.0, 0.0, 0.0, 1.0]]}}

    class Data:
        root_pos_w = [[1.0, 2.0, 0.32]]

    class Cube:
        data = Data()

    env = types.SimpleNamespace(scene={"dex_cube": Cube()}, _probe_cube_edge_m=0.048)
    ok = am.read_q5_step_context(env, opts, pol, obs, "descend_place")
    assert ok["error"] is None and ok["pick_key"] == "dex_cube"
    assert ok["cube_edge_m"] == pytest.approx(0.048)
    assert ok["cube_pos_w"] == pytest.approx([1.0, 2.0, 0.32])
    assert ok["eef_pos_w"] == pytest.approx([1.0, 2.0, 0.3])
    assert ok["eef_quat_w"] == pytest.approx([0.0, 0.0, 0.0, 1.0])

    # A missing scene entity must be recorded as an error string, not raised inside the control loop.
    bad = types.SimpleNamespace(scene={}, _probe_cube_edge_m=0.048)
    out = am.read_q5_step_context(bad, opts, pol, obs, "lift")
    assert out["phase"] == "lift" and out["cube"] is None and out["cube_pos_w"] is None
    assert "KeyError" in out["error"]


def test_q5_trace_row_new_fields_are_json_serialisable():
    sensor = types.SimpleNamespace(
        data=types.SimpleNamespace(
            net_forces_w=[[[1.0, 2.0, 2.0]]],
            force_matrix_w=[[[[0.0, 0.0, 3.0]]]],
        )
    )
    env = types.SimpleNamespace(scene={"contact_sensor_dex_cube": sensor})
    extra = am._read_contact_sensor_fields(env, "contact_sensor_dex_cube")
    extra.update({
        "pad_cube_geometry": "unavailable: synthetic",
        "contact_normal_force_n": [12.5, 14.0],
        "contact_normal_force_total_n": 26.5,
        "contact_status": "ok",
        "eef_pos_w": [1.0, 2.0, 0.3],
        "pos_err_m": 0.001,
        "rot_err_rad": 0.02,
        "cube_pos_w": [1.0, 2.0, 0.32],
        "cube_lin_vel_w": [0.0, 0.0, 0.0],
        "cube_to_tcp_m": 0.02,
        "cube_in_eef_m": [0.02, 0.0, 0.0],
        "place_xy_err_m": 0.01,
        "joint_limit_margin_rad": 0.2,
        "arm_joint_names_at_margin": ["joint1"],
    })
    row = am._trace_row(
        step=5,
        phase="descend_place",
        finger_m=[0.026, 0.026],
        eef_z=0.3,
        pick_z=0.32,
        pick_xy=[1.0, 2.0],
        success=False,
        pad_w=[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
        pad_q=[[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]],
        eef_quat=[0.0, 0.0, 0.0, 1.0],
        extra=extra,
    )
    assert json.loads(json.dumps(row))["contact_normal_force_n"] == [12.5, 14.0]


def test_debug_closeup_presence_keeps_the_add_error_string():
    metrics = {"debug_closeup_camera": {"enabled": True, "error": "ImportError: no CameraCfg"}}
    entry = am.mark_debug_closeup_presence(metrics, present=False)
    assert entry["present_in_scene"] is False
    assert entry["error"] == "ImportError: no CameraCfg"
    assert "missing from scene keys" in am.mark_debug_closeup_presence({}, present=False)["error"]
    ok = am.mark_debug_closeup_presence({}, present=True)
    assert ok == {"present_in_scene": True}
