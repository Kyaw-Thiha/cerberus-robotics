import ast
import json
import sys
from pathlib import Path

import pytest
import yaml

from policy.manipulation.skills.articulated_open import env_cfg


def test_cpu_import_has_no_heavy_libraries_and_make_env_cfg_requires_isaaclab():
    import subprocess

    root = Path(__file__).resolve().parents[5]
    code = (
        "import sys\n"
        "from policy.manipulation.skills.articulated_open import env_cfg\n"
        "assert 'torch' not in sys.modules, 'torch pulled in'\n"
        "assert 'isaaclab' not in sys.modules, 'isaaclab pulled in'\n"
        "assert env_cfg._HAS_ISAACLAB is False\n"
        "for cls in (env_cfg.make_env_cfg, env_cfg.ArticulatedOpenDrawerEnvCfg, env_cfg.ArticulatedOpenDoorEnvCfg):\n"
        "    try:\n"
        "        cls('drawer') if cls is env_cfg.make_env_cfg else cls()\n"
        "    except RuntimeError as exc:\n"
        "        assert 'requires Isaac Lab' in str(exc), exc\n"
        "    else:\n"
        "        raise AssertionError('expected requires Isaac Lab')\n"
    )
    subprocess.run([sys.executable, "-c", code], cwd=root, check=True)
    from policy.manipulation.skills.articulated_open import env_cfg as live_cfg
    assert live_cfg._HAS_ISAACLAB is False
    with pytest.raises(RuntimeError, match="requires Isaac Lab"):
        live_cfg.make_env_cfg("drawer")
    with pytest.raises(RuntimeError, match="requires Isaac Lab"):
        live_cfg.ArticulatedOpenDrawerEnvCfg()
    with pytest.raises(RuntimeError, match="requires Isaac Lab"):
        live_cfg.ArticulatedOpenDoorEnvCfg()


def test_interface_action_spec_comes_from_policy_interfaces():
    spec = env_cfg.interface_action_spec()
    assert spec["interface"] == "structured_arm_rollpitch"
    assert spec["names"][:6] == [f"joint{i}" for i in range(1, 7)]
    assert spec["names"][6:] == ["gripper", "vx", "vy", "wz"]
    assert spec["dims"] == [6, 1, 3]
    assert spec["roll_pitch_deg"] == [0.0, 0.0]


def test_base_velocity_ranges_are_read_from_arm_aware_v2_yaml():
    commands = env_cfg.load_base_velocity_commands()
    raw = yaml.safe_load(env_cfg.ARM_AWARE_V2_CONFIG.read_text())
    for key in ("lin_vel_x", "lin_vel_y", "ang_vel_z", "heading", "resampling_time_s"):
        assert commands[key] == raw["commands"][key]
    assert commands["heading_command"] == raw["commands"]["heading_command"]


def _class_nodes(tree):
    return {node.name: node for node in ast.walk(tree) if isinstance(node, ast.ClassDef)}


def _declared_fields(cls_node):
    names = set()
    for stmt in cls_node.body:
        if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            names.add(stmt.target.id)
        elif isinstance(stmt, ast.Assign):
            names.update(t.id for t in stmt.targets if isinstance(t, ast.Name))
    return names


def _missing_fields(cls_node):
    out = set()
    for stmt in cls_node.body:
        if (
            isinstance(stmt, ast.AnnAssign)
            and isinstance(stmt.target, ast.Name)
            and isinstance(stmt.value, ast.Name)
            and stmt.value.id == "MISSING"
        ):
            out.add(stmt.target.id)
    return out


def _post_init_self_paths(cls_node):
    paths = set()
    for item in cls_node.body:
        if not isinstance(item, ast.FunctionDef) or item.name != "__post_init__":
            continue
        for node in ast.walk(item):
            if isinstance(node, ast.Assign):
                targets = node.targets
            elif isinstance(node, ast.AnnAssign) and node.value is not None:
                targets = [node.target]
            else:
                continue
            for target in targets:
                parts = []
                cur = target
                while isinstance(cur, ast.Attribute):
                    parts.append(cur.attr)
                    cur = cur.value
                if isinstance(cur, ast.Name) and cur.id == "self":
                    paths.add(".".join(reversed(parts)))
    return paths


def test_env_cfg_has_no_lab3_missing_fields_and_declares_mid360():
    # Lab is not importable on the CPU laptop: AST-check every MISSING field we own plus the Lab 3.0
    # ManagerBasedEnvCfg/ManagerBasedRLEnvCfg and CabinetSceneCfg fields this cfg must fill. When Lab
    # is importable (GPU box), also instantiate both tasks and run Lab's own validate().
    tree = ast.parse(Path(env_cfg.__file__).read_text(encoding="utf-8"))
    classes = _class_nodes(tree)
    env_node = classes["ArticulatedOpenEnvCfg"]
    assigned = _post_init_self_paths(env_node)

    prefixes = {
        "ActionsCfg": "actions",
        "CommandsCfg": "commands",
        "TerminationsCfg": "terminations",
        "ArticulatedOpenSceneCfg": "scene",
    }
    for cls_name, prefix in prefixes.items():
        for field in _missing_fields(classes[cls_name]):
            assert f"{prefix}.{field}" in assigned, f"{prefix}.{field} left MISSING"
    for inherited in ("scene.robot", "scene.ee_frame"):
        assert inherited in assigned
    assert {"decimation", "episode_length_s"} <= assigned
    required = {"scene", "observations", "actions", "commands", "events", "rewards", "terminations"}
    assert required <= _declared_fields(env_node)
    assert "mid360" in _declared_fields(classes["ArticulatedOpenSceneCfg"])

    calls = [
        node
        for node in ast.walk(env_node)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "UniformVelocityCommandCfg"
    ]
    assert calls
    keywords = {kw.arg for call in calls for kw in call.keywords}
    assert {"asset_name", "ranges", "resampling_time_range"} <= keywords
    assert "resampling_time_s" in ast.unparse(calls[0])

    if env_cfg._HAS_ISAACLAB:
        from isaaclab.utils.configclass import validate

        for task in ("drawer", "door"):
            cfg = env_cfg.make_env_cfg(task)
            assert validate(cfg) == []
            assert hasattr(cfg.scene, "mid360")


def test_success_helpers_match_predicate():
    params = env_cfg.success_parameters()
    assert set(params) >= {"open_threshold", "close_threshold", "hold_time_s"}
    assert env_cfg.required_hold_steps(1.0, 0.05) == 21
    assert env_cfg.required_hold_steps(1.0, 0.1) == 11
    with pytest.raises(ValueError, match="hold_time_s"):
        env_cfg.required_hold_steps(0.0, 0.05)
    with pytest.raises(ValueError, match="control_dt"):
        env_cfg.required_hold_steps(1.0, -0.1)
    assert env_cfg.joint_fraction(0.5, 0.0, 2.0) == pytest.approx(0.25)
    with pytest.raises(ValueError, match="upper"):
        env_cfg.joint_fraction(0.5, 1.0, 1.0)

    # 21 samples (1.0 s elapsed) at dt=0.05 above the 33% open threshold: predicate says success.
    q = [0.0] * 5 + [0.5] * 21
    result = env_cfg.evaluate_open_success(
        q, 0.0, 1.0, 0.05, task="drawer", params=params
    )
    assert result.success is True
    short = env_cfg.evaluate_open_success(q[:15] + [0.0] * 5, 0.0, 1.0, 0.05)
    assert short.success is False


def test_audit_default_off_in_committed_teacher_yaml():
    cfg = env_cfg.load_teacher_config()
    assert env_cfg.audit_enabled(cfg) is False
    assert env_cfg.articulation_audit_block(cfg)["enabled"] is False
    assert env_cfg.articulation_audit_block(cfg)["audit_json"] is None
    assert env_cfg.load_audited_objects(cfg) == []


def _audit_doc(objects):
    return {
        "schema_version": 1,
        "objects": objects,
    }


def _obj(oid, verdict, **extra):
    return {"object_id": oid, "object_kind": "drawer", "verdict": verdict, **extra}


def test_audit_enabled_requires_path_and_filters_verdicts(tmp_path):
    cfg = {
        "objects": {
            "articulation_audit": {
                "enabled": True,
                "audit_json": None,
                "accept_verdicts": ["openable_by_drive", "openable_by_contact"],
            }
        }
    }
    with pytest.raises(ValueError, match="audit_json is null"):
        env_cfg.load_audited_objects(cfg)
    cfg["objects"]["articulation_audit"]["audit_json"] = "missing.json"
    with pytest.raises(FileNotFoundError, match="articulation audit JSON"):
        env_cfg.load_audited_objects(cfg, repo_root=tmp_path)

    audit = _audit_doc(
        [
            _obj("candidate", "candidate_openable"),
            _obj("drive", "openable_by_drive", source_usd="/assets/drive.usd"),
            _obj("contact", "openable_by_contact", source_usd="/assets/contact.usd"),
            _obj("bad", "not_openable"),
        ]
    )
    audit_path = tmp_path / "audit.json"
    audit_path.write_text(json.dumps(audit))
    cfg["objects"]["articulation_audit"]["audit_json"] = "audit.json"
    allowed = env_cfg.load_audited_objects(cfg, repo_root=tmp_path)
    assert [o["object_id"] for o in allowed] == ["drive", "contact"]
    assert env_cfg.audited_object_usd(allowed[0]) == "/assets/drive.usd"

    cfg["objects"]["articulation_audit"]["accept_verdicts"] = ["candidate_openable"]
    cand = env_cfg.load_audited_objects(cfg, repo_root=tmp_path)
    assert [o["object_id"] for o in cand] == ["candidate"]

    # compiler product format with an allowed list
    product = {
        "schema_version": 1,
        "allowed": [
            {"object_path": "/World/cabinet", "verdict": "openable_by_drive"},
            {"object_path": "/World/other", "verdict": "openable_by_contact"},
        ],
    }
    (tmp_path / "product.json").write_text(json.dumps(product))
    cfg["objects"]["articulation_audit"]["audit_json"] = "product.json"
    cfg["objects"]["articulation_audit"]["accept_verdicts"] = ["openable_by_drive"]
    allowed_product = env_cfg.load_audited_objects(cfg, repo_root=tmp_path)
    assert [o["object_path"] for o in allowed_product] == ["/World/cabinet"]

    (tmp_path / "bad.json").write_text(json.dumps({"no": "objects"}))
    cfg["objects"]["articulation_audit"]["audit_json"] = "bad.json"
    with pytest.raises(ValueError, match="expected an audit document"):
        env_cfg.load_audited_objects(cfg, repo_root=tmp_path)


def test_audited_object_helpers_and_task_aliases():
    entry = {
        "source_usd": "/assets/x.usd",
        "object_path": None,
        "joints": [
            {"prim_path": "/World/x/joints/base", "joint_type": "fixed"},
            {"prim_path": "/World/x/joints/drawer_top_joint", "joint_type": "prismatic"},
        ],
    }
    assert env_cfg.audited_object_usd(entry) == "/assets/x.usd"
    # A compiler-product 'allowed' entry has only a prim path: never pass it to UsdFileCfg.
    with pytest.raises(ValueError, match="no usable USD file path"):
        env_cfg.audited_object_usd({"object_path": "/World/x"})
    with pytest.raises(ValueError, match="no usable USD file path"):
        env_cfg.audited_object_usd({"object_id": "/World/x"})
    # A scene-composed audit object points at the interaction scene + a prim path.
    with pytest.raises(ValueError, match="composed inside an interaction scene"):
        env_cfg.audited_object_usd({"source_usd": "/scenes/home/start_result_interaction.usd", "object_path": "/Root/door_0"})
    with pytest.raises(ValueError, match="no usable USD file path"):
        env_cfg.audited_object_usd({})
    assert env_cfg.audited_joint_name(entry) == "drawer_top_joint"
    assert env_cfg.audited_joint_name({"joints": []}) is None


def test_cabinet_usd_path_uses_local_override_else_nucleus_default():
    default = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.0/Props/Sektion_Cabinet/sektion_cabinet_instanceable.usd"
    assert env_cfg.cabinet_usd_path(default, env={}) == default
    assert env_cfg.cabinet_usd_path(default, env={"CERBERUS_CABINET_USD": "/data/sektion.usd"}) == "/data/sektion.usd"

    assert env_cfg.canonical_task("drawer") == "drawer"
    assert env_cfg.canonical_task("cabinet_door") == "door"
    assert env_cfg.canonical_task("room_door") == "door"
    with pytest.raises(ValueError, match="unknown articulated_open task"):
        env_cfg.canonical_task("push")
