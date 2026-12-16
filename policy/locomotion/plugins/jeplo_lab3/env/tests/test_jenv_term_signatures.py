"""CPU sweep: every custom manager term registered by the task cfgs obeys Lab 3.0's signature rule.

The real ``_resolve_common_term_cfg`` (and ``_populate_term_defaults``) are extracted by AST from the
reference tree ``data/ref/IsaacLab-v3.0.0/.../managers/manager_base.py`` and executed on function
signatures extracted from our cfg sources (no isaaclab/torch import needed).  EventManager calls the
check with ``min_argc=2`` (``env``, ``env_ids`` must have no defaults); reward / observation /
termination managers call it with ``min_argc=1``.
"""

from __future__ import annotations

import ast
import copy
import inspect
import textwrap
import typing
from pathlib import Path

import pytest

_ENV = Path(__file__).resolve().parent.parent
_REPO = Path(__file__).resolve().parents[6]
_MANAGER_BASE = (
    _REPO.parent
    / "cerberus-robotics"
    / "data"
    / "ref"
    / "IsaacLab-v3.0.0"
    / "source"
    / "isaaclab"
    / "isaaclab"
    / "managers"
    / "manager_base.py"
)

_CFG_FILES = (
    _ENV / "tasks/go2_loco_env_cfg.py",
    _ENV / "tasks/go2_loco_arm_aware.py",
    _REPO / "policy/locomotion/tasks/arm_aware_v2/env_cfg.py",
)

_MIN_ARGC = {
    "EventTerm": 2,
    "EventTermCfg": 2,
    "ObservationTermCfg": 1,
    "RewardTermCfg": 1,
    "TerminationTermCfg": 1,
    "CurriculumTermCfg": 2,
}

_MODULE_FILES = {
    "go2_loco_events": _ENV / "tasks/go2_loco_events.py",
    "env_terms": _REPO / "policy/locomotion/tasks/arm_aware_v2/env_terms.py",
}


class _ManagerTermBaseCfg:
    def __init__(self, func, params):
        self.func = func
        self.params = params


class _ManagerTermBase:
    pass


class _FakeSim:
    is_playing = staticmethod(lambda: False)


class _FakeEnv:
    sim = _FakeSim()


class _Mgr:
    class _env:
        sim = _FakeSim()

    def _resolve_param_value(self, name, field, value, resolve_callable=False):
        return value


def _lab3_resolver():
    text = _MANAGER_BASE.read_text(encoding="utf-8")
    tree = ast.parse(text)

    def segment(name: str) -> str:
        node = next(
            x for x in ast.walk(tree) if isinstance(x, ast.FunctionDef) and x.name == name
        )
        return textwrap.dedent(ast.get_source_segment(text, node))

    ns = {
        "inspect": inspect,
        "copy": copy,
        "Any": typing.Any,
        "Callable": typing.Callable,
        "ManagerTermBaseCfg": _ManagerTermBaseCfg,
        "ManagerTermBase": _ManagerTermBase,
    }
    exec(segment("_populate_term_defaults"), ns)  # noqa: S102 - executes Lab 3.0 reference source
    exec(segment("_resolve_common_term_cfg"), ns)  # noqa: S102
    mgr = _Mgr()
    mgr._resolve_common_term_cfg = ns["_resolve_common_term_cfg"].__get__(mgr, _Mgr)
    return mgr


def _stub_signature(path: Path, name: str):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    node = next(
        x for x in ast.walk(tree) if isinstance(x, ast.FunctionDef) and x.name == name
    )
    args = copy.deepcopy(node.args)
    for arg in list(args.posonlyargs) + list(args.args) + list(args.kwonlyargs):
        arg.annotation = None
    if args.vararg is not None:
        args.vararg.annotation = None
    if args.kwarg is not None:
        args.kwarg.annotation = None
    args.returns = None
    ns: dict = {}
    exec(f"def {name}({ast.unparse(args)}): pass", ns)  # noqa: S102
    return ns[name]


def _term_calls(path: Path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    imports: dict[str, tuple[str, str]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            for alias in node.names:
                imports[alias.asname or alias.name] = (node.module, alias.name)
    out = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        if isinstance(fn, ast.Name):
            local = fn.id
        elif isinstance(fn, ast.Attribute):
            local = fn.attr
        else:
            continue
        module, imported = imports.get(local, ("", local))
        kind = imported if local in imports else local
        if kind not in _MIN_ARGC:
            continue
        func_kw = next((k.value for k in node.keywords if k.arg == "func"), None)
        if func_kw is None:
            continue
        params_kw = next((k.value for k in node.keywords if k.arg == "params"), None)
        if params_kw is None:
            params: list[str] = []
        elif isinstance(params_kw, ast.Dict):
            params = [ast.literal_eval(k) for k in params_kw.keys]
        else:
            raise AssertionError(f"{path}: non-literal params for {kind} term")
        out.append((path, kind, func_kw, params, module))
    return out, imports


def _resolve_custom_func(path: Path, imports: dict, func_expr: ast.AST):
    """Return (source_path, function_name) or None for stock mdp/Lab functions."""
    if isinstance(func_expr, ast.Attribute) and isinstance(func_expr.value, ast.Name):
        base = func_expr.value.id
        if base == "mdp":
            return None
        module, imported = imports.get(base, ("", base))
        if imported == "env_terms" or module.endswith("arm_aware_v2"):
            return _MODULE_FILES["env_terms"], func_expr.attr
        raise AssertionError(f"{path}: unresolved term func base {base!r} (module={module})")
    if isinstance(func_expr, ast.Name):
        local = func_expr.id
        if local not in imports:
            raise AssertionError(f"{path}: unresolved term func {local!r}")
        module, imported = imports[local]
        if module.startswith("isaaclab"):
            return None
        leaf = module.split(".")[-1]
        if leaf in _MODULE_FILES:
            return _MODULE_FILES[leaf], imported
        if module == "policy.locomotion.tasks.arm_aware_v2" and imported == "env_terms":
            raise AssertionError(f"{path}: indirect env_terms attribute not expected")
        raise AssertionError(f"{path}: unresolved term func {local!r} from {module!r}")
    raise AssertionError(f"{path}: unexpected func expression {ast.dump(func_expr)}")


def _custom_registrations():
    entries = []
    stock = 0
    for path in _CFG_FILES:
        calls, imports = _term_calls(path)
        for path_, kind, func_expr, params, _module in calls:
            resolved = _resolve_custom_func(path_, imports, func_expr)
            if resolved is None:
                stock += 1
                continue
            src_path, func_name = resolved
            entries.append((kind, src_path, func_name, params))
    return entries, stock


def test_lab3_term_signature_rule_rejects_env_ids_default():
    """Positive control: the extracted Lab 3.0 check rejects the pre-fix signature."""
    if not _MANAGER_BASE.is_file():
        pytest.skip("Isaac Lab 3.0 reference tree absent")
    mgr = _lab3_resolver()
    ns: dict = {}
    exec(  # noqa: S102
        "def bad_term(env, env_ids=None, npz_path=''): pass",
        {"Any": typing.Any},
        ns,
    )
    cfg = _ManagerTermBaseCfg(ns["bad_term"], {"npz_path": "x.npz"})
    with pytest.raises(ValueError, match="expects mandatory parameters"):
        mgr._resolve_common_term_cfg("bad_term", cfg, min_argc=2)


def test_all_registered_custom_manager_terms_pass_lab3_signature_check():
    if not _MANAGER_BASE.is_file():
        pytest.skip("Isaac Lab 3.0 reference tree absent")
    mgr = _lab3_resolver()
    entries, stock = _custom_registrations()
    names = {name for _, _, name, _ in entries}
    # The sweep must actually see the two blocker functions and the v2 terms.
    assert {
        "randomize_motor_zero_offset",
        "reset_root_state_uniform",
        "resample_arm_goal",
        "arm_joint_pos_obs",
        "arm_joint_vel_obs",
        "arm_dcpc_obs",
        "manipulability_penalty_reward",
        "base_tilt_penalty_reward",
    } <= names, names
    assert stock > 0
    errors = []
    for kind, src_path, func_name, params in entries:
        stub = _stub_signature(src_path, func_name)
        cfg = _ManagerTermBaseCfg(stub, {k: None for k in params})
        try:
            mgr._resolve_common_term_cfg(
                f"{src_path.name}:{func_name}", cfg, min_argc=_MIN_ARGC[kind]
            )
        except Exception as exc:  # noqa: BLE001 - collect all failures
            errors.append(f"{kind} {func_name}: {type(exc).__name__}: {exc}")
    assert not errors, "\n".join(errors)
