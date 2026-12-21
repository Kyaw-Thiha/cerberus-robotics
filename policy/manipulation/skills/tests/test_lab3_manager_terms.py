"""CPU sweep: every manager term registered by the manipulation task cfgs passes Lab 3.0's signature rule.

Reuses the Lab 3.0 reference resolver extracted by
``policy/locomotion/plugins/jeplo_lab3/env/tests/test_jenv_term_signatures.py`` and validates every
manager term in the Go2+ARX5 stack and articulated_open cfg sources (custom + stock MDP functions),
with stock signatures read from the local Lab 3.0 reference tree. No isaaclab/torch import.
"""

from __future__ import annotations

import ast
import copy
import importlib.util
import inspect
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[4]
_REF = _ROOT.parent / "cerberus-robotics" / "data" / "ref" / "IsaacLab-v3.0.0"
_HELPER = _ROOT / "policy/locomotion/plugins/jeplo_lab3/env/tests/test_jenv_term_signatures.py"
_CFG_FILES = (
    _ROOT / "policy/manipulation/go2_arx5_stack/env_cfg.py",
    _ROOT / "policy/manipulation/skills/articulated_open/env_cfg.py",
)
_MIN_ARGC = {
    "EventTerm": 2,
    "EventTermCfg": 2,
    "ObservationTermCfg": 1,
    "RewardTermCfg": 1,
    "TerminationTermCfg": 1,
    "CurriculumTermCfg": 2,
}


def _load_helper():
    if not _HELPER.is_file() or not _REF.is_dir():
        pytest.skip("Lab 3.0 reference tree or jeplo term helper absent")
    spec = importlib.util.spec_from_file_location("_jeplo_term_helpers", _HELPER)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _ref_index():
    """Map function name -> source Path for Lab 3.0 MDP functions used by our task cfgs."""
    dirs = {
        "mdp": _REF / "source/isaaclab/isaaclab/envs/mdp",
        "cabinet": _REF / "source/isaaclab_tasks/isaaclab_tasks/core/cabinet/mdp",
        "stack": _REF / "source/isaaclab_tasks/isaaclab_tasks/contrib/stack/mdp",
    }
    out: dict[str, dict[str, tuple[str, Path]]] = {}
    for label, base in dirs.items():
        table: dict[str, tuple[str, Path]] = {}
        for path in sorted(base.rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in tree.body:
                if isinstance(node, ast.FunctionDef):
                    table.setdefault(node.name, ("function", path))
                elif isinstance(node, ast.ClassDef) and node.name[:1].islower():
                    # class-based ManagerTermBase terms (e.g. randomize_rigid_body_material)
                    table.setdefault(node.name, ("class", path))
        out[label] = table
    return out


def _stub_function(path: Path, name: str, *, in_class: bool = False):
    """Build a callable with the same parameter names/default presence as ``name`` in ``path``."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    nodes = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name]
    if not nodes:
        raise AssertionError(f"{path}: function {name} not found")
    node = nodes[0]
    args = copy.deepcopy(node.args)
    for arg in list(args.posonlyargs) + list(args.args) + list(args.kwonlyargs):
        arg.annotation = None
    # default presence only; the values are never used by the resolver, and default expressions
    # (e.g. SceneEntityCfg) are not importable in this CPU stub.
    args.defaults = [ast.Constant(None) for _ in args.defaults]
    args.kw_defaults = [ast.Constant(None) if d is not None else None for d in args.kw_defaults]
    if args.vararg is not None:
        args.vararg.annotation = None
    if args.kwarg is not None:
        args.kwarg.annotation = None
    args.returns = None
    ns: dict = {}
    exec(f"def {name}({ast.unparse(args)}): pass", ns)  # noqa: S102
    fn = ns[name]
    if in_class:
        return fn
    return fn


def _method_stub(node: ast.FunctionDef, class_name: str):
    args = copy.deepcopy(node.args)
    for arg in list(args.posonlyargs) + list(args.args) + list(args.kwonlyargs):
        arg.annotation = None
    args.defaults = [ast.Constant(None) for _ in args.defaults]
    args.kw_defaults = [ast.Constant(None) if d is not None else None for d in args.kw_defaults]
    if args.vararg is not None:
        args.vararg.annotation = None
    if args.kwarg is not None:
        args.kwarg.annotation = None
    args.returns = None
    ns: dict = {}
    exec(f"def {node.name}({ast.unparse(args)}): pass", ns)  # noqa: S102
    fn = ns[node.name]
    fn.__qualname__ = f"{class_name}.{node.name}"
    return fn


def _stub_class(path: Path, name: str, base):
    """Stub a Lab 3.0 class-based ManagerTermBase term and validate its required signatures.

    Lab instantiates class terms as ``term_cls(cfg, env)`` (via ``_process_term_cfg_at_play``)
    and invokes them through ``term(env, env_ids, **params)``; the resolver below checks the
    ``__call__`` signature, and here we additionally require ``__init__(self, cfg, env)``.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"))
    cls = next((n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == name), None)
    assert cls is not None, f"{path}: class {name} not found"
    methods = {n.name: n for n in cls.body if isinstance(n, ast.FunctionDef)}
    assert "__call__" in methods, f"{path}: class {name} has no __call__"
    assert "__init__" in methods, f"{path}: class {name} has no __init__"
    fn_init = _method_stub(methods["__init__"], name)
    fn_call = _method_stub(methods["__call__"], name)
    params = list(inspect.signature(fn_init).parameters.values())
    assert [p.name for p in params[:3]] == ["self", "cfg", "env"], (
        f"{path}: {name}.__init__ must be (self, cfg, env), got {[p.name for p in params]}"
    )
    for p in params[1:3]:
        assert p.default is inspect.Parameter.empty and p.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ), f"{path}: {name}.__init__ {p.name} must be a mandatory positional arg"
    for p in params[3:]:
        assert p.default is not inspect.Parameter.empty or p.kind in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        ), f"{path}: {name}.__init__ unexpected mandatory arg {p.name}"
    return type(name, (base,), {"__init__": fn_init, "__call__": fn_call})


def _resolve_ref(imports: dict, func_expr: ast.AST, index: dict[str, dict[str, Path]], cfg_path: Path):
    if isinstance(func_expr, ast.Attribute) and isinstance(func_expr.value, ast.Name):
        base = func_expr.value.id
        attr = func_expr.attr
        module, imported = imports.get(base, ("", base))
        if base in ("mdp", "lab_mdp"):
            # go2 stack: mdp from stack package; articulated: lab_mdp from isaaclab.envs.mdp
            order = ("stack", "mdp") if module.endswith("stack") or base == "mdp" else ("mdp",)
            for bucket in order:
                if attr in index[bucket]:
                    kind, src = index[bucket][attr]
                    return (kind, src, attr)
            raise AssertionError(f"{cfg_path}: unresolved {base}.{attr} (module={module})")
        if base == "cabinet_mdp":
            if attr in index["cabinet"]:
                kind, src = index["cabinet"][attr]
                return (kind, src, attr)
            raise AssertionError(f"{cfg_path}: unresolved cabinet_mdp.{attr}")
        if base == "stack_events":
            if attr in index["stack"]:
                kind, src = index["stack"][attr]
                return (kind, src, attr)
            raise AssertionError(f"{cfg_path}: unresolved stack_events.{attr}")
        raise AssertionError(f"{cfg_path}: unexpected term module base {base!r} ({module})")
    if isinstance(func_expr, ast.Name):
        local = func_expr.id
        # local function or class in the cfg source
        tree = ast.parse(cfg_path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == local:
                return ("function", cfg_path, local)
            if isinstance(node, ast.ClassDef) and node.name == local:
                return ("class", cfg_path, local)
        raise AssertionError(f"{cfg_path}: unresolved local term func {local!r}")
    raise AssertionError(f"{cfg_path}: unexpected func expression {ast.dump(func_expr)}")


def _all_term_entries():
    helper = _load_helper()
    index = _ref_index()
    entries = []
    for cfg in _CFG_FILES:
        calls, imports = helper._term_calls(cfg)
        for _path, kind, func_expr, params, _module in calls:
            resolved = _resolve_ref(imports, func_expr, index, cfg)
            entries.append((kind, resolved, params, cfg))
    return entries, helper


def test_every_manipulation_manager_term_passes_lab3_signature_resolution():
    entries, helper = _all_term_entries()
    names = {(src.name, name) for _kind, (_t, src, name), _p, _c in entries}
    assert names, "sweep found no manager terms"
    assert ("env_cfg.py", "cube_positions_env_frame") in names
    assert ("env_cfg.py", "ArticulatedOpenSuccessTerm") in names
    assert ("observations.py", "ee_pos") in names
    assert ("stack_events.py", "randomize_object_pose") in names
    mgr = helper._lab3_resolver()
    errors = []
    for kind, (resolved_kind, src, name), params, cfg in entries:
        if resolved_kind == "class":
            func = _stub_class(src, name, helper._ManagerTermBase)
        else:
            func = _stub_function(src, name)
        term_cfg = helper._ManagerTermBaseCfg(func, {k: None for k in params})
        try:
            mgr._resolve_common_term_cfg(
                f"{cfg.name}:{name}", term_cfg, min_argc=_MIN_ARGC[kind]
            )
        except Exception as exc:  # noqa: BLE001 - collect all failures
            errors.append(f"{cfg.name} {kind} {name}: {type(exc).__name__}: {exc}")
    assert not errors, "\n".join(errors)


def test_positive_control_rejects_bad_env_ids_default():
    helper = _load_helper()
    mgr = helper._lab3_resolver()
    ns: dict = {}
    exec("def bad(env, env_ids=None, x=''): pass", ns)  # noqa: S102
    with pytest.raises(ValueError, match="expects mandatory parameters"):
        mgr._resolve_common_term_cfg(
            "bad", helper._ManagerTermBaseCfg(ns["bad"], {"x": "y"}), min_argc=2
        )
    assert inspect.signature(ns["bad"]).parameters["env_ids"].default is None


def _ref_class_fields(path: Path, name: str) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    classes = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)}
    assert name in classes, f"{path}: class {name} not found"

    def collect(cls_name: str, seen: set[str]) -> set[str]:
        if cls_name in seen or cls_name not in classes:
            return set()
        seen.add(cls_name)
        cls = classes[cls_name]
        fields = set()
        for n in cls.body:
            if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name):
                fields.add(n.target.id)
        for base in cls.bases:
            if isinstance(base, ast.Name):
                fields |= collect(base.id, seen)
        return fields

    return collect(name, set())


def test_manipulation_cfg_classes_and_fields_exist_in_lab3_reference():
    if not _REF.is_dir():
        pytest.skip("Isaac Lab 3.0 reference tree absent")
    checks = [
        (
            _REF / "source/isaaclab/isaaclab/envs/mdp/actions/actions_cfg.py",
            "JointPositionActionCfg",
            {"use_default_offset", "preserve_order"},
        ),
        (
            _REF / "source/isaaclab/isaaclab/envs/mdp/actions/actions_cfg.py",
            "BinaryJointPositionActionCfg",
            {"open_command_expr", "close_command_expr", "joint_names"},
        ),
        (
            _REF / "source/isaaclab/isaaclab/envs/mdp/actions/actions_cfg.py",
            "DifferentialInverseKinematicsActionCfg",
            {"joint_names", "body_name", "controller", "body_offset", "scale"},
        ),
        (
            _REF / "source/isaaclab/isaaclab/envs/mdp/commands/commands_cfg.py",
            "UniformVelocityCommandCfg",
            {"asset_name", "heading_command", "heading_control_stiffness", "rel_standing_envs", "ranges"},
        ),
        (
            _REF / "source/isaaclab/isaaclab/envs/mimic_env_cfg.py",
            "MimicEnvCfg",
            {"datagen_config", "subtask_configs"},
        ),
        (
            _REF / "source/isaaclab/isaaclab/envs/mimic_env_cfg.py",
            "DataGenConfig",
            {
                "name",
                "generation_guarantee",
                "generation_keep_failed",
                "max_num_failures",
                "seed",
                "generation_num_trials",
                "generation_select_src_per_subtask",
                "generation_transform_first_robot_pose",
                "generation_interpolate_from_last_target_pose",
            },
        ),
        (
            _REF / "source/isaaclab_rl/isaaclab_rl/rsl_rl/distillation_cfg.py",
            "RslRlDistillationRunnerCfg",
            {"student", "teacher", "algorithm", "policy"},
        ),
        (
            _REF / "source/isaaclab_rl/isaaclab_rl/rsl_rl/rl_cfg.py",
            "RslRlMLPModelCfg",
            {"hidden_dims", "activation", "obs_normalization", "distribution_cfg"},
        ),
    ]
    for path, cls, required in checks:
        fields = _ref_class_fields(path, cls)
        assert required <= fields, f"{cls}: missing {sorted(required - fields)}"
    cabinet = _REF / "source/isaaclab_tasks/isaaclab_tasks/core/cabinet/cabinet_env_cfg.py"
    text = cabinet.read_text(encoding="utf-8")
    for symbol in ("CABINET_CFG", "FRAME_MARKER_SMALL_CFG", "class CabinetSceneCfg"):
        assert symbol in text
