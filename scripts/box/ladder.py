#!/usr/bin/env python3
"""Unit ladder: gated small steps, fixes, training watch and the phase B box jobs."""

from __future__ import annotations

import argparse
import contextvars
import json
import os
import statistics
import subprocess
import sys
import threading
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.box import s27_rules

LADDER_YAML = Path(__file__).with_name("ladder.yaml")


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    raw = yaml.safe_load(Path(path or LADDER_YAML).read_text(encoding="utf-8")) or {}
    if not isinstance(raw, Mapping):
        raise ValueError("ladder config must be a mapping")
    return dict(raw)


def _repo_path(raw: str | Path) -> Path:
    path = Path(str(raw))
    return path if path.is_absolute() else (_REPO_ROOT / path)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _read_json(path: Path) -> Any:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _load_state(path: Path) -> dict[str, Any]:
    doc = _read_json(path)
    if not isinstance(doc, dict) or not isinstance(doc.get("passed"), dict):
        return {"schema": 1, "passed": {}}
    return doc


def _record_passed(state: dict[str, Any], card: str, skill: str, step: str) -> None:
    key = f"{card}|{skill}"
    steps = list(state["passed"].get(key) or [])
    if step not in steps:
        steps.append(step)
    state["passed"][key] = steps


def _passed_steps(state: Mapping[str, Any], card: str, skill: str) -> list[str]:
    return list((state.get("passed") or {}).get(f"{card}|{skill}") or [])


def parse_bodies(raw: str) -> list[dict[str, str]]:
    entries: list[dict[str, str]] = []
    for item in [p.strip() for p in str(raw).split(",") if p.strip()]:
        if "=" not in item:
            raise ValueError(f"body entry must be card=checkpoint, got {item!r}")
        card, ckpt = item.split("=", 1)
        card, ckpt = card.strip(), ckpt.strip()
        if not card or not ckpt:
            raise ValueError(f"body entry must be card=checkpoint, got {item!r}")
        entries.append({"card": card, "checkpoint": ckpt})
    if len(entries) not in (1, 2):
        raise ValueError("--bodies needs one card=checkpoint entry (a rerun) or two")
    if len({e["card"] for e in entries}) != len(entries):
        raise ValueError("--bodies must name two different body cards")
    return entries


def assert_robot_env(config: Mapping[str, Any], *, dry_run: bool) -> Path:
    env_name = str(config["robot_usd_env"])
    expected = _repo_path(config["robot_usd"]).resolve()
    raw = os.environ.get(env_name)
    if not raw:
        raise SystemExit(f"{env_name} is not set; expected {expected}")
    got = Path(raw)
    got = got.resolve() if got.is_absolute() else (Path.cwd() / got).resolve()
    if got != expected:
        raise SystemExit(f"{env_name}={got} differs from configured robot_usd {expected}")
    if not dry_run and not got.is_file():
        raise SystemExit(f"robot USD file missing: {got}")
    return got


def _launch_prefix(tag: str) -> str:
    base = os.environ.get("QUEUE_CONTAINER_NAME", "cerberus_ladder")[:80]
    safe = "".join(ch if ch.isalnum() or ch in "_.-" else "_" for ch in str(tag))
    return f"{base}_{safe}"[:100]


def _ckpt_container(spec: str, data_dir: Path) -> str:
    from scripts.box import box_jobs

    text = str(spec)
    if text.startswith("/workspace/"):
        return text
    if text.startswith("data:"):
        return box_jobs.to_container(box_jobs.resolve_data_path(text, data_dir), data_dir)
    return box_jobs.to_container(Path(text).expanduser(), data_dir)


def _area_of(layout: Mapping[str, Any], cell: Sequence[int] | None, config: Mapping[str, Any]) -> str:
    for key in ("area", "hard_area", "dev_area", "category"):
        if layout.get(key) not in (None, ""):
            return str(layout[key])
    mass = layout.get("object_mass_kg")
    if mass is not None:
        try:
            mass_f = float(mass)
            masses = [float(v) for v in config["step1"]["masses_kg"]]
            mid = 0.5 * (min(masses) + max(masses))
            return "light" if mass_f <= mid else "heavy"
        except (TypeError, ValueError):
            pass
    if cell is not None:
        return f"cell:{int(cell[0])},{int(cell[1])}"
    return "unknown"


def _dev_seeds(name: str, count: int, *, dry_run: bool = False) -> list[int]:
    from policy.manipulation.demo_collection import scenes

    return [int(s) for s in scenes.seed_list(name)[: int(count)]]


def _step1_settings(skill: str, config: Mapping[str, Any], *, dry_run: bool = False) -> list[dict[str, Any]]:
    step1 = config["step1"]
    seeds_name = config["seed_lists"]["step2"]
    tries = int(step1["tries_per_setting"])
    seeds = _dev_seeds(seeds_name, tries, dry_run=dry_run)
    if skill == "drawer":
        return [{
            "skill": "drawer", "layout_skill": "drawer", "variant": "grip_test",
            "seed_list": seeds_name, "seeds": seeds, "out": "s0.hdf5",
        }]
    if skill not in config["step1_skills"]:
        raise ValueError(f"skill {skill!r} has no step 1 object")
    # Every mass and friction pair gets its own five placements, all in one scene.
    pairs = [(float(m), float(f)) for m in step1["masses_kg"] for f in step1["frictions"]]
    return [{
        "skill": "grip_test", "layout_skill": skill, "variant": "default", "seed_list": seeds_name,
        "seeds": [seed + int(step1["pair_seed_offset"]) * k for k in range(len(pairs)) for seed in seeds],
        "try_masses_kg": [m for m, _ in pairs for _ in seeds],
        "try_frictions": [f for _, f in pairs for _ in seeds], "out": "s0.hdf5",
    }]


def _step_settings(skill: str, step: str, config: Mapping[str, Any],
                   *, dry_run: bool = False) -> list[dict[str, Any]]:
    if step == s27_rules.STEP_GRIP:
        return _step1_settings(skill, config, dry_run=dry_run)
    key = {s27_rules.STEP_QUICK: "step2", s27_rules.STEP_HARD: "step3",
           s27_rules.STEP_SCORED: "scored"}[step]
    list_name = config["seed_lists"][key]
    seeds = _dev_seeds(list_name, int(config[key]["tries"]), dry_run=dry_run)
    if step == s27_rules.STEP_SCORED:
        batch = int(config["scored"]["batch_size"])
        return [{
            "skill": skill, "layout_skill": skill, "variant": "default",
            "seed_list": list_name, "seeds": seeds[start:start + batch],
            "out": f"batch_{start // batch:02d}.hdf5",
        } for start in range(0, len(seeds), batch)]
    return [{
        "skill": skill, "layout_skill": skill, "variant": "default",
        "seed_list": list_name, "seeds": seeds, "out": "s0.hdf5",
    }]


def _rules_for(step: str, settings: Sequence[Mapping[str, Any]], config: Mapping[str, Any]) -> list[dict[str, Any]]:
    if step == s27_rules.STEP_GRIP:
        total = sum(len(s.get("seeds") or []) for s in settings)
    elif step == s27_rules.STEP_QUICK:
        total = int(config["step2"]["tries"])
    elif step == s27_rules.STEP_HARD:
        total = int(config["step3"]["tries"])
    else:
        total = int(config["scored"]["tries"])
    return [{"start_setting": 0, "step": step, "total": total, "gate": False}]


def _fake_records_for_setting(step: str, setting: Mapping[str, Any], config: Mapping[str, Any],
                              mode: str, setting_index: int) -> list[dict[str, Any]]:
    from policy.manipulation.demo_collection import scenes

    layout_skill = str(setting.get("layout_skill") or setting.get("skill"))
    seeds = [int(s) for s in setting.get("seeds") or []]
    records: list[dict[str, Any]] = []
    for j, seed in enumerate(seeds):
        if mode == "pass" or step == "2" and mode == "early-stop":
            success = True
        elif mode == "early-stop" and step == "scored":
            success = not ((setting_index == 0 and j == 9) or (setting_index > 0 and j < 5))
        elif mode == "fail" and step == "1":
            success = False
        elif mode == "fail" and step == "2":
            success = j >= 2
        elif mode == "fail" and step == "3":
            success = j >= 3
        else:
            success = False
        # Fake hold depth around the deep-hold threshold to exercise the deep flag.
        possible = 0.015
        frac = float(config["deep_hold_fraction"])
        depth = possible * min(0.98, frac + 0.2) if success else 0.0
        diag = {
            "hold_depth_m": depth, "hold_depth_possible_m": possible,
            "object_slip_m": 0.0005 if success else 0.012,
            "retries": 0 if success else 1, "fail_reason": None if success else "slip",
        }
        layout = scenes.sample_layout(layout_skill, seed)
        cell = None
        try:
            cell = list(scenes.layout_cell(layout_skill, layout))
        except Exception:  # noqa: BLE001
            pass
        rec = {
            "skill": layout_skill, "seed": seed, "success": success,
            "fail_reason": None if success else "slip", "failure_tag": None if success else "slip",
            "diagnostics": diag, "hold_depth_m": diag["hold_depth_m"],
            "hold_depth_possible_m": diag["hold_depth_possible_m"],
            "slip_m": diag["object_slip_m"], "cell": cell,
            "area": _area_of(layout, cell, config),
            "object_mass_kg": (setting.get("try_masses_kg") or {j: setting.get("object_mass_kg")})[j],
            "object_friction": (setting.get("try_frictions") or {j: setting.get("object_friction")})[j],
        }
        rec["deep"] = s27_rules.deep_hold(rec, float(config["deep_hold_fraction"]))
        records.append(rec)
    return records


def _run_launch(args: argparse.Namespace, config: Mapping[str, Any],
                settings: Sequence[dict[str, Any]], step_rules: Sequence[Mapping[str, Any]],
                out_dir: Path, body: Mapping[str, str], *, dry_run: bool, simulate: str | None,
                cache_suffix: str | None = None) -> dict[str, Any]:
    """Run one settings launch (or simulate it) and return executed records, skipped settings and videos."""
    if dry_run:
        mode = simulate or "pass"
        per_setting = []
        step_for_fake = str(step_rules[0]["step"]) if step_rules else str(getattr(args, "step", "2"))
        for s_idx, setting in enumerate(settings):
            active_rule = step_rules[0] if step_rules else {"step": step_for_fake, "start_setting": 0}
            for rule in step_rules:
                if int(rule.get("start_setting", 0)) <= s_idx:
                    active_rule = rule
            step_here = str(active_rule["step"])
            batch_idx = s_idx - int(active_rule.get("start_setting", 0))
            per_setting.append(_fake_records_for_setting(step_here, setting, config, mode, batch_idx))
        evaluation = s27_rules.evaluate_setting_rules(per_setting, step_rules, config)
        records = [rec for idx in evaluation["executed"] for rec in per_setting[idx]]
        skipped = {str(k): v for k, v in evaluation["skipped"].items()}
        videos = [str(out_dir / "clips" / "good_success.mp4"),
                  str(out_dir / "clips" / "bad_failure.mp4")]
        return {"records": records, "skipped": skipped, "videos": videos,
                "outcomes": evaluation["outcomes"], "partial": False}
    from scripts.box import box_jobs

    out_dir.mkdir(parents=True, exist_ok=True)
    settings_path = out_dir / "settings.json"
    _write_json(settings_path, {"settings": list(settings), "step_rules": list(step_rules),
                                "ladder_config": config})
    data = box_jobs.host_data_dir(args)
    cmd = [
        sys.executable, str(_REPO_ROOT / "scripts/box_g/run_skill_demos.py"),
        "--settings-file", str(settings_path), "--body", str(body["card"]),
        "--checkpoint", _ckpt_container(str(body["checkpoint"]), data),
        "--weight-estimator", "on", "--command-guard", "on",
        "--out", str(out_dir), "--device", str(getattr(args, "device", "cuda:0")),
        "--seed", "42", "--work-dir", str(box_jobs.work_dir_of(args)), "--data-dir", str(data),
    ]
    if getattr(args, "grip_slip_max_m", None) is None:
        cmd += ["--grip-slip-max-m", str(float(config["step1"]["max_slip_m"]))]
    env = dict(os.environ)
    env["QUEUE_CONTAINER_NAME"] = _launch_prefix(
        f"{out_dir.parent.name}_{out_dir.name}_{body['card']}")
    if cache_suffix is not None:
        env["CERBERUS_CACHE_SUFFIX"] = str(cache_suffix)
    proc = subprocess.run(cmd, cwd=str(_REPO_ROOT), env=env, capture_output=True, text=True,
                          check=False)
    error = None
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "")[-2000:]
        (out_dir / "run_failed.txt").write_text(tail, encoding="utf-8")
        error = f"run_skill_demos failed rc={proc.returncode}: {tail[-400:]}"
    records: list[dict[str, Any]] = []
    skipped: dict[str, str] = {}
    videos: list[str] = []
    partial = False
    for setting in settings:
        out_name = Path(str(setting.get("out") or "s0.hdf5"))
        summary_path = (out_dir / out_name).with_suffix(".summary.json")
        summary = _read_json(summary_path)
        if not isinstance(summary, dict):
            if error:
                continue
            raise RuntimeError(f"summary missing after run: {summary_path}")
        if summary.get("status") == "SKIPPED":
            skipped[out_name.stem] = str(summary.get("reason") or "skipped")
            continue
        if summary.get("status") == "RUNNING":
            partial = True
        from policy.manipulation.demo_collection import skill_runner
        records.extend(skill_runner.summary_try_records(summary, setting, config))
        for raw in summary.get("videos") or []:
            videos.append(str(raw))
    return {"records": records, "skipped": skipped, "videos": videos, "error": error,
            "partial": partial}


_CACHE_SLOT = contextvars.ContextVar("cerberus_cache_slot", default=None)


def _slot_cache_suffix() -> str | None:
    slot = _CACHE_SLOT.get()
    # Two ladder processes at once need different caches: the second one sets its own first slot.
    return None if slot is None else f"-slot{slot + int(os.environ.get('CERBERUS_LADDER_FIRST_SLOT', 0))}"


def _run_parallel(tasks: Sequence[tuple[str, Any]], parallel: int, stagger_s: float) -> dict[str, tuple[bool, Any]]:
    """Run callables with at most `parallel` active, starting them staggered by `stagger_s`."""
    results: dict[str, tuple[bool, Any]] = {}
    lock = threading.Lock()
    pending = list(tasks)
    slots = [False] * max(1, int(parallel))

    def worker(key: str, fn: Any, slot: int) -> None:
        token = _CACHE_SLOT.set(slot)
        try:
            value = fn()
            outcome = (True, value)
        except Exception as exc:  # noqa: BLE001 - one launch failure must not block others
            outcome = (False, f"{type(exc).__name__}: {exc}")
        finally:
            _CACHE_SLOT.reset(token)
        with lock:
            results[key] = outcome

    running: list[tuple[threading.Thread, int]] = []
    last_start = -1e9
    while pending or running:
        now = time.monotonic()
        if pending and len(running) < int(parallel) and (not running or now - last_start >= stagger_s):
            key, fn = pending.pop(0)
            slot = slots.index(False)
            slots[slot] = True
            thread = threading.Thread(target=worker, args=(key, fn, slot), daemon=True)
            thread.start()
            running.append((thread, slot))
            last_start = time.monotonic()
            continue
        alive = []
        for thread, slot in running:
            if thread.is_alive():
                alive.append((thread, slot))
            else:
                slots[slot] = False
        running = alive
        if pending and not running:
            continue
        if running or pending:
            time.sleep(0.02)
    return results


def _friction_pairs(records: Sequence[Mapping[str, Any]],
                    config: Mapping[str, Any]) -> list[dict[str, Any]]:
    cfg = config.get("friction_pair") or {}
    finger = float(cfg.get("finger_friction", 0.0))
    combine = str(cfg.get("combine_mode", "average"))
    values = sorted({float(r["object_friction"]) for r in records
                     if isinstance(r.get("object_friction"), (int, float))
                     and not isinstance(r.get("object_friction"), bool)})
    pairs = []
    for obj in values:
        if combine == "average":
            pair = 0.5 * (obj + finger)
        elif combine == "max":
            pair = max(obj, finger)
        elif combine == "min":
            pair = min(obj, finger)
        elif combine == "multiply":
            pair = obj * finger
        else:
            raise ValueError(f"unknown friction combine mode {combine!r}")
        pairs.append({"object_friction": obj, "finger_friction": finger,
                      "combine_mode": combine, "resulting_pair_friction": pair,
                      "finger_material": cfg.get("finger_material", "")})
    return pairs


def _skill_report(step: str, records: Sequence[Mapping[str, Any]], decision: Mapping[str, Any],
                  videos: Sequence[str], out_dir: Path, *, dry_run: bool) -> dict[str, Any]:
    from policy.manipulation.demo_collection import scenes

    table: dict[tuple[int, int], list[int]] = {}
    for rec in records:
        cell = rec.get("cell")
        if not cell or len(cell) != 2:
            try:
                layout = scenes.sample_layout(str(rec.get("skill")), int(rec["seed"]))
                cell = list(scenes.layout_cell(str(rec.get("skill")), layout))
            except Exception:  # noqa: BLE001
                cell = None
        if cell and len(cell) == 2:
            key = (int(cell[0]), int(cell[1]))
            ent = table.setdefault(key, [0, 0])
            ent[1] += 1
            ent[0] += 1 if rec.get("success") else 0
    rows = []
    for r in range(5):
        line = []
        for c in range(5):
            ent = table.get((r, c))
            if not ent:
                line.append("..")
            elif ent[0] == ent[1]:
                line.append(f"ok{ent[1]}")
            else:
                line.append(f"FAIL{ent[1] - ent[0]}/{ent[1]}")
        rows.append(" ".join(line))
    fail_reasons = Counter(str(r.get("fail_reason") or r.get("failure_tag") or "unknown")
                           for r in records if not r.get("success"))
    depths = [float(r["hold_depth_m"]) for r in records
              if isinstance(r.get("hold_depth_m"), (int, float)) and not isinstance(r.get("hold_depth_m"), bool)]
    slips = [float(r["slip_m"]) for r in records
             if isinstance(r.get("slip_m"), (int, float)) and not isinstance(r["slip_m"], bool)]
    good_clip = next((p for p in videos if "success" in Path(p).name), None)
    bad_clip = next((p for p in videos if "failure" in Path(p).name or "fail" in Path(p).name), None)
    if dry_run:
        good_clip = good_clip or str(out_dir / "clips" / "good.mp4")
        bad_clip = bad_clip or str(out_dir / "clips" / "bad.mp4")
    return {
        "tries": int(decision.get("tries_done", len(records))),
        "total": int(decision.get("tries_total", len(records))),
        "successes": int(decision.get("successes", 0)),
        "failures": int(decision.get("failures", 0)),
        "report": str(decision.get("report", "")),
        "status": str(decision.get("status", "")),
        "fail_reasons": dict(fail_reasons),
        "hold_depth": {
            "n": len(depths), "min_m": min(depths) if depths else None,
            "median_m": statistics.median(depths) if depths else None,
            "max_m": max(depths) if depths else None,
            "per_try": [
                {"seed": r.get("seed"), "hold_depth_m": r.get("hold_depth_m"),
                 "hold_depth_possible_m": r.get("hold_depth_possible_m"),
                 "slip_m": r.get("slip_m"), "deep": r.get("deep")}
                for r in records
            ],
        },
        "slip": {
            "n": len(slips),
            "median_m": statistics.median(slips) if slips else None,
        },
        "position_map": {"rows": rows, "text": "\n".join(rows)},
        "clips": {"good": good_clip or "", "bad": bad_clip or ""},
        "deep_holds": sum(1 for r in records if bool(r.get("success")) and bool(r.get("deep"))),
        "records": list(records),
        "out": str(out_dir),
    }


def run_step_internal(args: argparse.Namespace, config: Mapping[str, Any], step: str,
                      skills: Sequence[str], bodies: Sequence[dict[str, str]], out: Path,
                      *, phase_b: bool = False, gate_required: bool = True,
                      state_path: Path | None = None, persist_state: bool = True) -> dict[str, Any]:
    dry_run = bool(getattr(args, "dry_run", False))
    simulate = getattr(args, "simulate", None) if dry_run else None
    state_path = state_path or _repo_path(config.get("state_file", "outputs/s27_status/ladder/state.json"))
    state = _load_state(state_path)
    report: dict[str, Any] = {
        "step": str(step), "dry_run": dry_run,
        "settings": {
            "weight_estimator": "on", "command_guard": "on",
            "robot_usd": str(_repo_path(config["robot_usd"])),
            "robot_usd_env": str(config["robot_usd_env"]),
            "same_for_both_bodies": True,
        },
        "bodies": [dict(b) for b in bodies], "skills": {}, "refused": [],
    }
    tasks: list[tuple[str, Any]] = []
    task_meta: dict[str, dict[str, Any]] = {}
    for body in bodies:
        card = body["card"]
        for skill in skills:
            key = f"{skill}|{card}"
            if skill not in config["skills"]:
                reason = f"unknown skill {skill!r}"
                report["skills"][key] = {"refused": reason}
                report["refused"].append({"skill": skill, "body": card, "reason": reason})
                continue
            if gate_required and step != s27_rules.STEP_GRIP:
                allowed, reason = (True, "") if (step == s27_rules.STEP_SCORED and phase_b) \
                    else s27_rules.step_gate(step, _passed_steps(state, card, skill))
                if not allowed:
                    report["skills"][key] = {"refused": reason}
                    report["refused"].append({"skill": skill, "body": card, "reason": reason})
                    continue
            settings = _step_settings(skill, step, config, dry_run=dry_run)
            rules = _rules_for(step, settings, config)
            out_dir = out / f"step_{step}" / skill / card
            task_meta[key] = {"skill": skill, "card": card, "out_dir": out_dir, "rules": rules,
                              "settings": settings}
            tasks.append((key, lambda settings=settings, rules=rules, out_dir=out_dir, body=body: _run_launch(
                args, config, settings, rules, out_dir, body, dry_run=dry_run, simulate=simulate,
                cache_suffix=_slot_cache_suffix())))
    stagger = 0.0 if dry_run else float(config.get("launch_stagger_s", 0.0))
    parallel = int(getattr(args, "parallel", None) or config.get("parallel", 2))
    outcomes = _run_parallel(tasks, parallel, stagger)
    for key, (ok, result) in outcomes.items():
        meta = task_meta[key]
        if not ok:
            report["skills"][key] = {"error": str(result), "out": str(meta["out_dir"])}
            continue
        records = result["records"]
        total = int(meta["rules"][0]["total"])
        decision = s27_rules.evaluate_step(step, records, config, total)
        skill_rep = _skill_report(step, records, decision, result["videos"], meta["out_dir"], dry_run=dry_run)
        if result.get("skipped"):
            skill_rep["skipped_settings"] = result["skipped"]
        if result.get("error"):
            skill_rep["error"] = str(result["error"])
        if result.get("partial"):
            skill_rep["partial"] = True
        step_passed = (
            decision["status"] == "passed" and not result.get("error")
            and not result.get("partial") and len(records) >= total
        )
        skill_rep["all_tries_present"] = len(records) >= total
        skill_rep["passed"] = step_passed
        if step == s27_rules.STEP_GRIP:
            skill_rep["friction_pairs"] = _friction_pairs(records, config)
        report["skills"][key] = skill_rep
        if step_passed and persist_state and not dry_run:
            # Read again just before writing: another ladder run may have recorded passes meanwhile.
            state = _load_state(state_path)
            _record_passed(state, meta["card"], meta["skill"], step)
            _write_json(state_path, state)
    if persist_state and not dry_run and not state_path.is_file():
        _write_json(state_path, state)
    report["passed"] = bool(report["skills"]) and not report["refused"] and all(
        isinstance(v, Mapping) and v.get("status") == "passed" and v.get("passed") is True
        for v in report["skills"].values()
    )
    return report


def cmd_run(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    try:
        bodies = parse_bodies(args.bodies)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    assert_robot_env(config, dry_run=bool(args.dry_run))
    skills = [s.strip() for s in str(args.skills).split(",") if s.strip()]
    if not skills:
        raise SystemExit("--skills must list at least one skill")
    step = str(args.step)
    if step == s27_rules.STEP_SCORED and os.environ.get("CERBERUS_PHASE_B_RUN") != "1":
        report = {"step": step, "dry_run": bool(args.dry_run),
                  "refused": [{"reason": "scored seeds run only through the phase B path"}],
                  "skills": {}, "passed": False}
        print(json.dumps(report, indent=2, sort_keys=True))
        return 2
    if step not in s27_rules.STEPS:
        raise SystemExit(f"unknown step {step!r}")
    if args.parallel < 1:
        raise SystemExit("--parallel must be >= 1")
    out = Path(str(args.out))
    report = run_step_internal(
        args, config, step, skills, bodies, out,
        phase_b=(step == s27_rules.STEP_SCORED and os.environ.get("CERBERUS_PHASE_B_RUN") == "1"),
        gate_required=True,
        state_path=_repo_path(args.state_file) if args.state_file else None,
        persist_state=True,
    )
    out.mkdir(parents=True, exist_ok=True)
    report_path = out / "report.json"
    _write_json(report_path, report)
    if step in (s27_rules.STEP_GRIP, s27_rules.STEP_QUICK, s27_rules.STEP_HARD):
        _print_step_summary(report, report_path)
    else:
        print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if (report.get("passed") or all("refused" in v for v in report["skills"].values())) else 1


def _print_step_summary(report: Mapping[str, Any], report_path: Path) -> None:
    for key, entry in (report.get("skills") or {}).items():
        if not isinstance(entry, Mapping):
            continue
        if "refused" in entry:
            print(f"{key}: refused: {entry['refused']}")
            continue
        if "tries" not in entry:
            print(f"{key}: error: {entry.get('error', 'no result')}")
            continue
        fails = ", ".join(f"{name}:{count}" for name, count in sorted(
            (entry.get("fail_reasons") or {}).items())) or "none"
        depth = (entry.get("hold_depth") or {}).get("median_m")
        slip = (entry.get("slip") or {}).get("median_m")
        clips = entry.get("clips") or {}
        print(f"{key}: {entry.get('report')} | tries={entry.get('tries')} successes={entry.get('successes')} "
              f"fails={fails} median_depth_m={None if depth is None else round(float(depth), 5)} "
              f"median_slip_m={None if slip is None else round(float(slip), 5)}")
        print(f"  clips good={clips.get('good', '')} bad={clips.get('bad', '')}")
    print(f"full report: {report_path}")


def cmd_fix(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    fix_path = Path(args.fix_file) if args.fix_file else _repo_path(config.get("fix_file", "outputs/s27_status/ladder/fixes.json"))
    doc = _read_json(fix_path)
    if not isinstance(doc, dict):
        doc = {"schema": 1, "fixes": {}}
    fixes = doc.setdefault("fixes", {})
    entries = list(fixes.get(args.skill) or [])
    max_fixes = int(config["max_fixes_per_skill"])
    if not s27_rules.fix_allowed(len(entries), max_fixes):
        print(json.dumps({
            "ok": False, "skill": args.skill, "count": len(entries), "max": max_fixes,
            "error": f"fix refused: skill {args.skill} already has {len(entries)} of {max_fixes} fixes",
        }, sort_keys=True))
        return 1
    entries.append({"note": str(args.note), "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    fixes[args.skill] = entries
    _write_json(fix_path, doc)
    print(json.dumps({"ok": True, "skill": args.skill, "count": len(entries), "max": max_fixes},
                     sort_keys=True))
    return 0


# ---- phase A ------------------------------------------------------------------------------------
def training_env(base_env: Mapping[str, str]) -> dict[str, str]:
    """Trainer environment always removes the skill robot override."""
    env = dict(base_env)
    env.pop("CERBERUS_GO2_ARX5_USD", None)
    return env


def _phase_a_lane_commands(args: argparse.Namespace, config: Mapping[str, Any]) -> list[dict[str, Any]]:
    cfg = config["training"]
    hours = float(getattr(args, "time_limit_h", None) or cfg["time_limit_h"])
    max_min = hours * 60.0
    work = Path(args.work_dir)
    data = Path(args.data_dir)
    num_envs = int(getattr(args, "num_envs", None) or cfg.get("num_envs") or 0)
    lanes = []
    for kind in s27_rules.BODY_KINDS:
        lane = cfg["lanes"][kind]
        job_id = f"A_{kind}"
        prefix = f"cerberus_ladder_{kind}"
        cmd = [
            sys.executable, str(_REPO_ROOT / "scripts/box/box_jobs.py"), "train",
            "--work-dir", str(work), "--data-dir", str(data),
            "--result", str(work / "results" / f"{job_id}.json"), "--job-id", job_id,
            "--config", str(lane["config"]), "--stage", "long", "--seed", str(lane["seed"]),
            "--max-minutes", format(max_min, "g"),
            "--save-interval", str(int(cfg["save_interval"])), "--quick-test-minutes", "99999",
        ]
        if num_envs > 0:
            cmd += ["--num-envs", str(num_envs)]
        lanes.append({
            "kind": kind, "job_id": job_id, "card": lane["card"],
            "container_prefix": prefix, "container": f"{prefix}_1",
            "lane_state": str(work / "state" / f"{kind}_lane.json"),
            "log": str(work / "logs" / f"{job_id}.log"),
            "result": str(work / "results" / f"{job_id}.json"), "command": cmd,
        })
    return lanes


def cmd_phase_a_train(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    lanes = _phase_a_lane_commands(args, config)
    work = Path(args.work_dir)
    start_path = work / "state" / "training_start.json"
    if args.dry_run:
        print(json.dumps({
            "dry_run": True, "detached": True, "lanes": lanes,
            "training_start": str(start_path),
            "env_excludes": ["CERBERUS_GO2_ARX5_USD"],
            "time_limit_h": float(getattr(args, "time_limit_h", None) or config["training"]["time_limit_h"]),
            "save_interval": int(config["training"]["save_interval"]),
            "loss_limit_fraction": float(config["training"]["speed_loss_pause_fraction"]),
        }, indent=2, sort_keys=True))
        return 0
    started = []
    start_epoch = time.time()
    _write_json(start_path, {"epoch": start_epoch, "iso": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(start_epoch))})
    for lane in lanes:
        log = Path(lane["log"])
        log.parent.mkdir(parents=True, exist_ok=True)
        env = training_env(os.environ)
        env["QUEUE_CONTAINER_NAME"] = lane["container_prefix"]
        env["CERBERUS_CACHE_SUFFIX"] = {"joint": "-lane1", "separate": "-lane2"}[lane["kind"]]
        with log.open("a", encoding="utf-8") as fh:
            proc = subprocess.Popen(lane["command"], cwd=str(_REPO_ROOT), env=env,
                                    stdin=subprocess.DEVNULL, stdout=fh, stderr=subprocess.STDOUT,
                                    start_new_session=True)
        lane_state = Path(lane["lane_state"])
        _write_json(lane_state, {"schema": 1, "pid": int(proc.pid), "container": lane["container"],
                                 "container_prefix": lane["container_prefix"],
                                 "card": lane["card"], "started_epoch": start_epoch})
        started.append({"kind": lane["kind"], "pid": int(proc.pid), "log": str(log),
                        "lane_state": str(lane_state), "command": lane["command"]})
    print(json.dumps({"lanes": started, "training_start": str(start_path)}, sort_keys=True))
    return 0


def _newest_checkpoint(run_dir: Path) -> Path | None:
    if not run_dir.is_dir():
        return None
    files = [p for p in run_dir.glob("model_*.pt") if p.is_file()]
    if not files:
        return None

    def step_num(path: Path) -> int:
        import re
        m = re.search(r"model_(\d+)\.pt$", path.name)
        return int(m.group(1)) if m else -1

    return max(files, key=step_num)


def _read_throughput(metrics_path: Path, skip: int = 10) -> float | None:
    if not metrics_path.is_file():
        return None
    val = None
    with metrics_path.open(encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            if idx < skip:
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, Mapping) and "updates_per_hour" in row:
                try:
                    val = float(row["updates_per_hour"])
                except (TypeError, ValueError):
                    pass
    return val


def _running_lane_containers(work: Path, kind: str, second_lane: Any, docker_bin: str) -> list[str]:
    lane_state = _read_json(work / "state" / f"{kind}_lane.json") or {}
    prefix = str(lane_state.get("container_prefix") or f"cerberus_ladder_{kind}")
    return list(second_lane.list_lane_containers(prefix, docker_bin=docker_bin))


def _watch_speed_argv(config: Mapping[str, Any], lane_cfg: Mapping[str, Any], ckpt: Path,
                      data: Path, speed_path: Path, device: str) -> list[str]:
    from scripts.box import box_jobs

    return [
        "--body", str(lane_cfg["card"]),
        "--checkpoint", f"{lane_cfg['card']}={box_jobs.to_container(ckpt, data)}",
        "--robots-per-cell", str(int(config["training"]["watch_robots_per_cell"])),
        "--out", box_jobs.to_container(speed_path, data),
        "--device", str(device),
    ]


def cmd_phase_a_watch(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    cfg = config["training"]
    work = Path(args.work_dir)
    data = Path(args.data_dir)
    start_doc = _read_json(work / "state" / "training_start.json") or {}
    start_epoch = float(start_doc.get("epoch") or 0.0)
    now = time.time()
    elapsed_h = (now - start_epoch) / 3600.0 if start_epoch > 0 else 0.0
    ladder_state = _repo_path(args.ladder_state) if args.ladder_state else _repo_path(config.get("state_file"))
    state_doc = _load_state(ladder_state)
    state_path = work / "state" / "watch_state.json"
    watch_state = _read_json(state_path)
    if not isinstance(watch_state, dict):
        watch_state = {"schema": 1, "lanes": {}, "paused": [], "throughput_baseline": None}
    dry_run = bool(args.dry_run)
    from scripts.box import second_lane

    docker_bin = os.environ.get("DOCKER_BIN", "docker")
    results: dict[str, Any] = {}
    for kind in s27_rules.BODY_KINDS:
        lane_cfg = cfg["lanes"][kind]
        lane_entry = (watch_state.get("lanes") or {}).get(kind) or {}
        if lane_entry.get("stopped"):
            results[kind] = {"action": "already_stopped", "stopped": lane_entry["stopped"],
                             "keep_last_good_checkpoint": lane_entry.get("last_good_checkpoint"),
                             "checkpoint": lane_entry.get("last_checkpoint")}
            continue
        if kind in watch_state.get("paused", []):
            results[kind] = {"action": "paused", "checkpoint": lane_entry.get("last_checkpoint"),
                             "keep_last_good_checkpoint": lane_entry.get("last_good_checkpoint"),
                             "reason": "paused until ladder steps 1 and 2 are done"}
            continue
        lane_state = _read_json(work / "state" / f"{kind}_lane.json") or {}
        container = str(lane_state.get("container") or f"cerberus_ladder_{kind}_1")
        prefix = str(lane_state.get("container_prefix") or f"cerberus_ladder_{kind}")
        run_dir = work / "runs" / f"A_{kind}" / "train"
        ckpt = _newest_checkpoint(run_dir)
        history = list(lane_entry.get("history") or [])
        if ckpt is None:
            results[kind] = {"action": "go_on", "reason": "no checkpoint yet", "checkpoint": None}
            continue
        speed_path = work / "runs" / "watch" / f"speed_{kind}.json"
        if not dry_run:
            from scripts.box import box_jobs

            speed_path.parent.mkdir(parents=True, exist_ok=True)
            argv = _watch_speed_argv(config, lane_cfg, ckpt, data, speed_path, str(args.device))
            inner = box_jobs.container_inner("policy/locomotion/eval/speed_test.py", argv,
                                             data_dir=data, extra_env=_robot_extra_env(data))
            rc, _ = box_jobs.run_inner(f"watch_{kind}", inner, work / "logs" / f"watch_{kind}.log",
                                       retries=1, cache_suffix="-watch")
            if rc != 0:
                results[kind] = {"action": "go_on", "reason": f"speed test rc={rc}",
                                 "checkpoint": str(ckpt)}
                continue
        doc = _read_json(speed_path) if not dry_run else None
        cells = (doc or {}).get("cells") or {}
        cell = cells.get(str(config["b1"]["speed_forward_key"])) if isinstance(cells, Mapping) else None
        speed_val = float(cell["mean"]) if isinstance(cell, Mapping) and isinstance(cell.get("mean"), (int, float)) else None
        if speed_val is None and getattr(args, "fake_speed", None) is not None:
            speed_val = float(args.fake_speed)
        reach = (doc or {}).get("reach") if isinstance(doc, Mapping) else None
        reach_rate = reach.get("share") if isinstance(reach, Mapping) else None
        falls_rate = None
        if isinstance(reach, Mapping) and isinstance(reach.get("falls"), (int, float)) \
                and isinstance(reach.get("n"), (int, float)) and reach.get("n"):
            falls_rate = float(reach["falls"]) / float(reach["n"])
        history.append({"elapsed_h": elapsed_h, "checkpoint": str(ckpt), "speed_mps": speed_val,
                        "reach_normal_rate": reach_rate, "fall_rate": falls_rate})
        decision = s27_rules.training_decision(history, elapsed_h, float(cfg["time_limit_h"]), config)
        last_good = lane_entry.get("last_good_checkpoint")
        if decision["action"] in ("go_on", "goal_met"):
            last_good = str(ckpt)
        # Throughput pause rule: more than half the start speed lost pauses the other lane.
        loss_paused = False
        if kind == "joint":
            through = _read_throughput(run_dir / "metrics.jsonl")
            if watch_state.get("throughput_baseline") is None and through is not None:
                watch_state["throughput_baseline"] = through
            base = watch_state.get("throughput_baseline")
            if through is not None and s27_rules.speed_loss_pauses(
                    base, through, float(cfg["speed_loss_pause_fraction"])):
                loss_paused = True
                if "separate" not in watch_state.get("paused", []):
                    watch_state.setdefault("paused", []).append("separate")
                    names = _running_lane_containers(work, "separate", second_lane, docker_bin)
                    if names and not dry_run:
                        second_lane.docker_pause_names(names, docker_bin=docker_bin)
                    watch_state["paused_containers"] = names
            if "separate" in watch_state.get("paused", []) and s27_rules.ladder_steps_ready(
                    state_doc, list(config["skills"]), list(config.get("phase_a_ladder_bodies") or [])):
                names = _running_lane_containers(work, "separate", second_lane, docker_bin) \
                    or list(watch_state.get("paused_containers") or [])
                if names and not dry_run:
                    second_lane.docker_unpause_names(names, docker_bin=docker_bin)
                watch_state["paused"] = [v for v in watch_state.get("paused", []) if v != "separate"]
                watch_state.pop("paused_containers", None)
                loss_paused = False
        stopped = decision["action"] in ("stop_lane", "goal_met")
        if stopped:
            if not dry_run:
                second_lane.stop_lane(int(lane_state.get("pid") or 0), lane_prefix=prefix,
                                      docker_bin=docker_bin)
            lane_entry["stopped"] = decision["action"]
        lane_entry.update({
            "history": history, "last_checkpoint": str(ckpt), "last_speed_mps": speed_val,
            "last_good_checkpoint": last_good, "container": container,
        })
        watch_state.setdefault("lanes", {})[kind] = lane_entry
        results[kind] = {
            **decision, "checkpoint": str(ckpt), "speed_mps": speed_val,
            "reach_normal_rate": reach_rate, "fall_rate": falls_rate,
            "keep_last_good_checkpoint": last_good, "speed_loss_paused": loss_paused,
        }
        print(f"[watch] {kind} elapsed_h={elapsed_h:.2f} checkpoint={ckpt.name} speed={speed_val} "
              f"reach={reach_rate} falls={falls_rate} action={decision['action']} "
              f"keep_last_good={last_good}", flush=True)
    if not dry_run:
        _write_json(state_path, watch_state)
    print(json.dumps({"results": results, "watch_state": str(state_path)}, indent=2, sort_keys=True))
    return 0


# ---- phase B ------------------------------------------------------------------------------------
def _robot_extra_env(data: Path) -> dict[str, str]:
    from scripts.box import box_jobs

    return box_jobs._robot_usd_extra_env(data)


def _load_go_file(args: argparse.Namespace, config: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    raw_path = getattr(args, "go_file", None) or config["phase_b"]["go_file"]
    path = Path(str(raw_path))
    if not path.is_absolute():
        path = (_REPO_ROOT / path) if not path.exists() else path.resolve()
    defaults: dict[str, Any] = {}
    for kind in s27_rules.BODY_KINDS:
        lane = config["training"]["lanes"][kind]
        defaults[kind] = {"card": lane["card"], "fallback_card": lane.get("fallback_card"),
                          "fallback_checkpoint": lane.get("fallback_checkpoint")}
    if not path.is_file():
        return {}, {"valid": False, "errors": [f"go file missing: {path}"], "skills": [], "bodies": {}}
    try:
        doc = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as exc:
        return {}, {"valid": False, "errors": [f"go file unreadable: {exc}"], "skills": [], "bodies": {}}
    return doc, s27_rules.validate_go_file(doc, config["skills"], defaults)


def _write_job_result(result: Path, out: dict[str, Any]) -> None:
    """Phase B result file; the queue runner accepts it only with its own run id and a status."""
    out["run_id"] = os.environ.get("QUEUE_RUN_ID")
    out["status"] = "OK" if out.get("ok") else "FAILED"
    _write_json(result, out)


def _run_speed_test(args: argparse.Namespace, config: Mapping[str, Any], work: Path, data: Path,
                    logs: Path, job_id: str, kind: str, lane: Mapping[str, Any],
                    ckpt_host: Path, out_path: Path, cache_suffix: str | None = None) -> dict[str, Any]:
    from scripts.box import box_jobs

    ckpt = box_jobs.to_container(ckpt_host, data)
    done = _read_json(out_path)
    if (isinstance(done, dict) and done.get("status") == "MEASURED"
            and done.get("body") == str(lane["card"]) and done.get("checkpoint") == ckpt
            and done.get("robots_per_cell") == int(config["b1"]["robots_per_cell"])):
        return {"rc": 0, "doc": done, "reused": True}  # a retried job keeps the finished test
    argv = [
        "--body", str(lane["card"]),
        "--checkpoint", f"{lane['card']}={ckpt}",
        "--robots-per-cell", str(int(config["b1"]["robots_per_cell"])),
        "--out", box_jobs.to_container(out_path, data),
        "--device", str(getattr(args, "device", "cuda:0")),
    ]
    inner = box_jobs.container_inner("policy/locomotion/eval/speed_test.py", argv, data_dir=data,
                                     extra_env=_robot_extra_env(data))
    rc, _ = box_jobs.run_inner(f"{job_id}_speed_{kind}", inner, logs / f"{job_id}_speed_{kind}.log",
                               container_prefix=_launch_prefix(f"{job_id}_speed_{kind}"),
                               dry_run=bool(getattr(args, "dry_run", False)),
                               cache_suffix=cache_suffix)
    return {"rc": rc, "doc": _read_json(out_path) if not getattr(args, "dry_run", False) else None}


def _time_limit_s(hours: float) -> float:
    seconds = float(hours) * 3600.0
    env_max = os.environ.get("QUEUE_MAX_MINUTES")
    if env_max:
        try:
            seconds = min(seconds, float(env_max) * 60.0)
        except ValueError:
            pass
    return seconds


def cmd_phase_b_b1(args: argparse.Namespace) -> int:
    """Speed first, then flat, weight/delay/guard, then stairs for both bodies together."""
    from scripts.box import box_jobs

    config = load_config(args.config)
    assert_robot_env(config, dry_run=bool(getattr(args, "dry_run", False)))
    work = Path(args.work_dir)
    data = Path(args.data_dir)
    result = Path(args.result) if args.result else work / "results" / "B1.json"
    logs = work / "logs"
    go_doc, go_val = _load_go_file(args, config)
    if not go_val["valid"]:
        out = {"schema": 1, "job": "B1", "ok": False, "refused": True,
               "reason": "go file missing or invalid: " + "; ".join(go_val["errors"])}
        _write_job_result(result, out)
        print(json.dumps(out, sort_keys=True))
        return 2
    box = argparse.Namespace(
        dry_run=bool(getattr(args, "dry_run", False)),
        work_dir=str(args.work_dir), data_dir=str(args.data_dir),
        replay_arm=None, device=str(getattr(args, "device", "cuda:0")),
        max_minutes=getattr(args, "max_minutes", None),
    )
    dry_run = bool(getattr(args, "dry_run", False))
    parallel = int(config.get("parallel", 2))
    stagger = 0.0 if dry_run else float(config.get("launch_stagger_s", 0.0))
    deadline = time.monotonic() + _time_limit_s(config["b1"]["time_limit_h"])
    body_candidates: dict[str, dict[str, Any]] = {}
    for kind in s27_rules.BODY_KINDS:
        candidate = go_val["bodies"][kind]["candidate"]
        card = str(candidate["card"])
        ckpt_spec = str(candidate["checkpoint"])
        ckpt_host = box_jobs.resolve_data_path(ckpt_spec, data)
        ckpt_container = ckpt_host.as_posix() if ckpt_spec.startswith("/workspace/") else box_jobs.to_container(ckpt_host, data)
        base = work / "runs" / "B1" / kind
        body_candidates[kind] = {
            "card": card, "checkpoint": ckpt_host.as_posix(), "container": ckpt_container,
            "base": base, "speed_path": base / "speed.json",
            "body_dir": base / "body_test", "weight_dir": base / "weight_delay",
            "terrain_dir": base / "terrain_test",
        }
        if not dry_run:
            # Made here, before any container runs: folders a container makes belong to root and block the next test.
            base.mkdir(parents=True, exist_ok=True)
    stage_results: dict[str, Any] = {"speed": {}, "flat": {}, "weight_delay": {}, "stairs": {}}

    def stage_tasks(stage: str, builders: dict[str, Any]) -> None:
        tasks = [(kind, fn) for kind, fn in builders.items()]
        out = _run_parallel(tasks, parallel, stagger)
        for kind, (ok, value) in out.items():
            stage_results[stage][kind] = value if ok else {"error": str(value)}

    stage_tasks("speed", {
        kind: (lambda kind=kind: {**_run_speed_test(
            args, config, work, data, logs, "B1", kind, go_val["bodies"][kind]["candidate"],
            Path(body_candidates[kind]["checkpoint"]), body_candidates[kind]["speed_path"],
            cache_suffix=_slot_cache_suffix()),
            "ok": True})
        for kind in s27_rules.BODY_KINDS
    })
    stage_tasks("flat", {
        kind: (lambda kind=kind: {
            "rc": box_jobs._run_body_test(
                box, work, data, logs, f"B1_{kind}", body_candidates[kind]["body_dir"],
                [body_candidates[kind]["card"]],
                {body_candidates[kind]["card"]: body_candidates[kind]["container"]},
                replay_raw=f"data:{box_jobs.S24_REPLAY_ARM_REL}",
                label=f"B1_{kind}_body", container_prefix=_launch_prefix(f"B1_{kind}_body"),
                cache_suffix=_slot_cache_suffix(),
            )[0]})
        for kind in s27_rules.BODY_KINDS
    })
    # Separate staggered launches so a slow or failed body does not hold the other.
    stage_tasks("weight_delay", {
        kind: (lambda kind=kind: {
            "rc": box_jobs._run_weight_delay(
                box, work, data, logs, f"B1_{kind}", body_candidates[kind]["weight_dir"],
                [body_candidates[kind]["card"]],
                {body_candidates[kind]["card"]: body_candidates[kind]["container"]},
                checks="all", weight_estimator="off", command_guard="off",
                label=f"B1_{kind}_weight_delay",
                container_prefix=_launch_prefix(f"B1_{kind}_weight"),
                cache_suffix=_slot_cache_suffix(),
            )[0]})
        for kind in s27_rules.BODY_KINDS
    })
    stairs_min_s = float(config["b1"]["stairs_min_minutes"]) * 60.0
    stairs_skipped = None
    if deadline - time.monotonic() < stairs_min_s:
        stairs_skipped = {
            "test": "stairs",
            "reason": f"skipped: {max(0.0, (deadline - time.monotonic()) / 60.0):.1f} min left "
                      f"(< {stairs_min_s / 60.0:g} min needed)",
        }
    else:
        stage_tasks("stairs", {
            kind: (lambda kind=kind: {
                "rc": box_jobs._run_terrain_test(
                    box, work, data, logs, f"B1_{kind}", body_candidates[kind]["terrain_dir"],
                    [body_candidates[kind]["card"]],
                    {body_candidates[kind]["card"]: body_candidates[kind]["container"]},
                    label=f"B1_{kind}_terrain",
                    container_prefix=_launch_prefix(f"B1_{kind}_terrain"),
                    cache_suffix=_slot_cache_suffix(),
                )[0]})
            for kind in s27_rules.BODY_KINDS
        })
    bodies: dict[str, Any] = {}
    for kind in s27_rules.BODY_KINDS:
        info = body_candidates[kind]
        card = info["card"]
        body_doc = _read_json(info["body_dir"] / f"body_test_{card}.json") or {}
        terrain_doc = _read_json(info["terrain_dir"] / f"terrain_test_{card}.json") or {}
        weight_doc = _read_json(info["weight_dir"] / f"weight_delay_test_{card}.json") or {}
        try:
            scenarios = box_jobs._summarize_body_doc(body_doc, card).get("scenarios", {})
        except Exception:  # noqa: BLE001
            scenarios = {}
        try:
            terrain_cells = box_jobs._terrain_cells(terrain_doc, card) if stairs_skipped is None else {}
        except Exception:  # noqa: BLE001
            terrain_cells = {}
        speed_doc = (_read_json(info["speed_path"]) if not dry_run else None) or {}
        evaluation = s27_rules.evaluate_b1_body(
            kind, scenarios, terrain_cells, speed_doc, config,
            skipped_tests=["stairs"] if stairs_skipped else (),
        )
        from scripts.box import s26_rules
        bodies[kind] = {
            "card": card, "checkpoint": info["checkpoint"],
            "rc": {
                "speed": (stage_results["speed"].get(kind) or {}).get("rc"),
                "body": (stage_results["flat"].get(kind) or {}).get("rc"),
                "weight_delay": (stage_results["weight_delay"].get(kind) or {}).get("rc"),
                "terrain": None if stairs_skipped else (stage_results["stairs"].get(kind) or {}).get("rc"),
            },
            "evaluation": evaluation, "goals_met": bool(evaluation["goals_met"]),
            "weight_summary": s26_rules.weight_delay_summary(weight_doc),
        }
    speed_ok = all((stage_results["speed"].get(k) or {}).get("rc") == 0 for k in s27_rules.BODY_KINDS)
    out = {
        "schema": 1, "job": "B1", "ok": bool(speed_ok or dry_run),
        "go_file_valid": True, "bodies": bodies,
        "bodies_goals_met": {k: bool(v["goals_met"]) for k, v in bodies.items()},
        "stairs_skipped": stairs_skipped, "stage_results": stage_results,
        "dry_run": dry_run,
    }
    _write_job_result(result, out)
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0 if out["ok"] else 1


def _b2_rules(config: Mapping[str, Any], *, step2_gates: bool = True) -> list[dict[str, Any]]:
    return [
        {"start_setting": 0, "step": s27_rules.STEP_QUICK, "total": int(config["step2"]["tries"]),
         "gate": step2_gates, "report_only": not step2_gates},
        {"start_setting": 1, "step": s27_rules.STEP_SCORED, "total": int(config["scored"]["tries"]), "gate": False},
    ]


def _b2_launch_task(args: argparse.Namespace, config: Mapping[str, Any], work: Path,
                    kind: str, skill: str, body: Mapping[str, Any], *, dry_run: bool,
                    simulate: str | None) -> dict[str, Any]:
    out_dir = work / "runs" / "B2" / kind / skill
    step2_settings = _step_settings(skill, s27_rules.STEP_QUICK, config, dry_run=dry_run)
    scored_settings = _step_settings(skill, s27_rules.STEP_SCORED, config, dry_run=dry_run)
    for i, s in enumerate(scored_settings):
        s["out"] = f"scored_{i:02d}.hdf5"
    step2_settings[0]["out"] = "step2.hdf5"
    settings = step2_settings + scored_settings
    # Step 2 guards the scored seeds against untested weights. The fallback body already passed the whole ladder,
    # so its repeat of step 2 is reported but does not block the scored run.
    step2_gates = bool(body.get("used_candidate", True))
    rules = _b2_rules(config, step2_gates=step2_gates)
    body_spec = {"card": str(body["card"]), "checkpoint": str(body["checkpoint"])}
    launch = _run_launch(args, config, settings, rules, out_dir, body_spec,
                         dry_run=dry_run, simulate=simulate,
                         cache_suffix=_slot_cache_suffix())
    launch_error = launch.get("error")
    partial = bool(launch.get("partial"))
    records = launch["records"]
    step2_records: list[dict[str, Any]] = []
    scored_records: list[dict[str, Any]] = []
    if dry_run:
        # Reconstruct rule boundaries from the executed settings.
        per_setting_n = [len(s.get("seeds") or []) for s in settings]
        executed_indices = []
        skipped_indices = {int(k) for k in (launch.get("skipped") or {})}
        for idx in range(len(settings)):
            if idx not in skipped_indices:
                executed_indices.append(idx)
        offset = 0
        for idx, n in enumerate(per_setting_n):
            if idx not in executed_indices:
                continue
            chunk = records[offset:offset + n]
            offset += n
            if idx == 0:
                step2_records = chunk
            else:
                scored_records.extend(chunk)
    else:
        for setting in settings:
            summary = _read_json((out_dir / Path(str(setting["out"]))).with_suffix(".summary.json"))
            if not isinstance(summary, dict) or summary.get("status") == "SKIPPED":
                continue
            if summary.get("status") == "RUNNING":
                partial = True
            from policy.manipulation.demo_collection import skill_runner
            recs = skill_runner.summary_try_records(summary, setting, config)
            if str(setting["out"]) == "step2.hdf5":
                step2_records = recs
            else:
                scored_records.extend(recs)
    step2_decision = s27_rules.evaluate_step(
        s27_rules.STEP_QUICK, step2_records, config, int(config["step2"]["tries"]))
    step2_rep = _skill_report(s27_rules.STEP_QUICK, step2_records, step2_decision,
                              launch.get("videos") or [], out_dir, dry_run=dry_run)
    if step2_gates and step2_decision["status"] != "passed":
        skipped_reason = launch.get("skipped") or {}
        first_scored_skip = skipped_reason.get("1") or next(iter(skipped_reason.values()), None)
        scored_rep = {"skipped": "step 2 did not pass",
                      "reason": first_scored_skip or step2_decision["report"]}
    else:
        scored_decision = s27_rules.evaluate_step(
            s27_rules.STEP_SCORED, scored_records, config, int(config["scored"]["tries"]))
        scored_rep = _skill_report(s27_rules.STEP_SCORED, scored_records, scored_decision,
                                   launch.get("videos") or [], out_dir, dry_run=dry_run)
        if launch.get("skipped"):
            scored_rep["skipped_settings"] = launch["skipped"]
    step2_total = int(config["step2"]["tries"])
    scored_total = int(config["scored"]["tries"])
    step2_rep["all_tries_present"] = len(step2_records) >= step2_total
    step2_rep["passed"] = (
        step2_decision["status"] == "passed" and not launch_error and not partial
        and step2_rep["all_tries_present"]
    )
    if partial:
        step2_rep["partial"] = True
    if isinstance(scored_rep, Mapping) and "status" in scored_rep:
        scored_rep["all_tries_present"] = len(scored_records) >= scored_total
        scored_rep["passed"] = (
            scored_rep["status"] == "passed" and not launch_error and not partial
            and scored_rep["all_tries_present"]
        )
        if partial:
            scored_rep["partial"] = True
    if launch_error:
        step2_rep["error"] = str(launch_error)
        if isinstance(scored_rep, dict):
            scored_rep["error"] = str(launch_error)
    return {"step2": step2_rep, "scored": scored_rep, "partial": partial}


def cmd_phase_b_b2(args: argparse.Namespace) -> int:
    """One launch per skill and body: step 2 gate then scored batches, in parallel."""
    config = load_config(args.config)
    assert_robot_env(config, dry_run=bool(getattr(args, "dry_run", False)))
    work = Path(args.work_dir)
    result = Path(args.result) if args.result else work / "results" / "B2.json"
    go_doc, go_val = _load_go_file(args, config)
    if not go_val["valid"]:
        out = {"schema": 1, "job": "B2", "ok": False, "refused": True,
               "reason": "go file missing or invalid: " + "; ".join(go_val["errors"])}
        _write_job_result(result, out)
        print(json.dumps(out, sort_keys=True))
        return 2
    requested = [s.strip() for s in str(getattr(args, "skills", "") or "").split(",") if s.strip()]
    skills = requested or list(go_val["skills"])
    refused = [s for s in skills if s not in go_val["skills"]]
    if refused:
        out = {"schema": 1, "job": "B2", "ok": False, "refused": True,
               "reason": f"skills not in go file: {', '.join(refused)}",
               "go_skills": go_val["skills"], "requested": skills}
        _write_job_result(result, out)
        print(json.dumps(out, sort_keys=True))
        return 2
    b1_doc = _read_json(work / "results" / "B1.json")
    dry_run = bool(getattr(args, "dry_run", False))
    simulate = getattr(args, "simulate", None) if dry_run else None
    state_path = work / "runs" / "B2" / "ladder_state.json"
    state = _load_state(state_path)
    chosen_by_kind = {kind: s27_rules.select_b2_body(b1_doc, kind, go_val["bodies"])
                      for kind in s27_rules.BODY_KINDS}
    tasks: list[tuple[str, Any]] = []
    meta: dict[str, tuple[str, str]] = {}
    for kind in s27_rules.BODY_KINDS:
        chosen = chosen_by_kind[kind]
        for skill in skills:
            key = f"{kind}|{skill}"
            meta[key] = (kind, skill)
            tasks.append((key, lambda kind=kind, skill=skill, chosen=chosen: _b2_launch_task(
                args, config, work, kind, skill, chosen, dry_run=dry_run, simulate=simulate)))
    stagger = 0.0 if dry_run else float(config.get("launch_stagger_s", 0.0))
    parallel = int(getattr(args, "parallel", None) or config.get("parallel", 2))
    outcomes = _run_parallel(tasks, parallel, stagger)
    out_report: dict[str, Any] = {
        "schema": 1, "job": "B2", "go_skills": go_val["skills"],
        "parallel": parallel, "launch_stagger_s": stagger, "bodies": {},
    }
    for kind in s27_rules.BODY_KINDS:
        chosen = chosen_by_kind[kind]
        out_report["bodies"][kind] = {
            "card": str(chosen["card"]), "checkpoint": str(chosen["checkpoint"]),
            "used_candidate": bool(chosen.get("used_candidate")),
            "not_measured": list(chosen.get("not_measured") or []),
            "decision_basis": str(chosen.get("decision_basis") or "all goals"),
            "skills": {},
        }
    for key, (ok, value) in outcomes.items():
        kind, skill = meta[key]
        if ok:
            out_report["bodies"][kind]["skills"][skill] = value
            step2 = value.get("step2") or {}
            if step2.get("passed") is True and not dry_run:
                _record_passed(state, str(chosen_by_kind[kind]["card"]), skill, s27_rules.STEP_QUICK)
        else:
            out_report["bodies"][kind]["skills"][skill] = {"error": str(value)}
    if not dry_run:
        _write_json(state_path, state)
    out_report["ok"] = True
    out_report["errors"] = {k: v for k, v in (
        (f"{kind}|{skill}", entry.get("error"))
        for kind, body in out_report["bodies"].items()
        for skill, entry in (body.get("skills") or {}).items()
        if isinstance(entry, Mapping) and entry.get("error")
    )}
    out_report["dry_run"] = dry_run
    _write_job_result(result, out_report)
    print(json.dumps(out_report, indent=2, sort_keys=True))
    return 0


def _run_lerobot_check(args: argparse.Namespace, config: Mapping[str, Any], work: Path, data: Path,
                       logs: Path, job_id: str, kind: str, hdf5_paths: list[Path],
                       dataset_root: Path, proof_path: Path,
                       cache_suffix: str | None = None) -> dict[str, Any]:
    from scripts.box import box_jobs

    argv = ["lerobot-check", "--hdf5", *[box_jobs.to_container(p, data) for p in hdf5_paths],
            "--dataset-root", box_jobs.to_container(dataset_root, data),
            "--out", box_jobs.to_container(proof_path, data)]
    inner = box_jobs.container_inner("scripts/box/ladder.py", argv, data_dir=data,
                                     python_exe=box_jobs.ISAACLAB_SH)
    rc, _ = box_jobs.run_inner(f"B3_lerobot_{kind}_{job_id}", inner,
                               logs / f"B3_lerobot_{kind}.log",
                               container_prefix=_launch_prefix(f"B3_lerobot_{kind}"),
                               cache_suffix=cache_suffix)
    proof = _read_json(proof_path) or {}
    return {"ok": bool(rc == 0 and proof.get("ok")), "rc": rc, "proof": proof}


def _run_floor_pick_demo_task(args: argparse.Namespace, config: Mapping[str, Any], work: Path,
                              kind: str, chosen: Mapping[str, Any], *, dry_run: bool,
                              simulate: str | None) -> dict[str, Any]:
    """Five successful floor-pick tries per body: dev_quick then dev_hard until five succeed."""
    body = {"card": str(chosen["card"]), "checkpoint": str(chosen["checkpoint"])}
    base = work / "runs" / "B3" / kind / "floor_pick_demos"
    target = int(config["phase_b"]["floor_pick_demos_per_body"])
    seed_lists = [config["seed_lists"]["step2"], config["seed_lists"]["step3"]]
    collected_files: list[str] = []
    successes = 0
    attempts = []
    dev_quick = _dev_seeds(seed_lists[0], 5, dry_run=dry_run)
    dev_hard = _dev_seeds(seed_lists[1], 10, dry_run=dry_run)
    batches = [("dev_quick", dev_quick)] + [("dev_hard", dev_hard)]
    for label, seeds in batches:
        pos = 0
        while successes < target and pos < len(seeds):
            need = target - successes
            chunk = seeds[pos:pos + need]
            pos += need
            if not chunk:
                break
            out_dir = base / f"{label}_{len(collected_files) + len(attempts):02d}"
            setting = {
                "skill": "floor_pick", "layout_skill": "floor_pick", "variant": "default",
                "seed_list": label, "seeds": chunk, "out": "demos.hdf5",
            }
            try:
                launch = _run_launch(args, config, [setting], [], out_dir, body,
                                     dry_run=dry_run, simulate=simulate,
                                     cache_suffix=_slot_cache_suffix())
                recs = launch["records"]
                if launch.get("error"):
                    attempts.append({"seeds": chunk, "error": str(launch["error"]),
                                     "records": len(recs)})
            except Exception as exc:  # noqa: BLE001
                attempts.append({"seeds": chunk, "error": f"{type(exc).__name__}: {exc}"})
                break
            got = sum(1 for r in recs if r.get("success"))
            successes += got
            attempts.append({"seeds": chunk, "successes": got})
            if got > 0 and not dry_run:
                collected_files.append(str(out_dir / "demos.hdf5"))
            if dry_run and got > 0:
                collected_files.append(str(out_dir / "demos.hdf5"))
    lerobot = {"ok": None, "reason": "dry-run"} if dry_run else None
    if not dry_run and successes >= target and collected_files:
        paths = [Path(p) for p in collected_files if Path(p).is_file()]
        lerobot = _run_lerobot_check(args, config, work, Path(args.data_dir), work / "logs",
                                     "B3", kind, paths, base / "lerobot_floor_pick",
                                     base / "lerobot_proof.json",
                                     cache_suffix=_slot_cache_suffix())
    elif not dry_run:
        lerobot = {"ok": False, "reason": f"only {successes} of {target} successful demos"}
    return {"hdf5": collected_files, "successes": successes, "attempts": attempts,
            "lerobot_load": lerobot}


def _run_skill_video_task(args: argparse.Namespace, work: Path, kind: str, skill: str,
                          chosen: Mapping[str, Any], *, dry_run: bool) -> dict[str, Any]:
    out_dir = work / "runs" / "B3" / kind / "videos" / skill
    seed = _dev_seeds("dev_quick", 1, dry_run=dry_run)[0]
    if dry_run:
        return {"rc": 0, "dry_run": True, "out_dir": str(out_dir),
                "videos": [str(out_dir / "videos" / f"{kind}_{skill}.mp4")]}
    data = Path(args.data_dir)
    argv = [
        sys.executable, "-m", "policy.manipulation.demo_collection.skill_videos",
        "--skill", skill, "--body", str(chosen["card"]),
        "--checkpoint", _ckpt_container(str(chosen["checkpoint"]), data),
        "--seeds", str(seed), "--out-dir", str(out_dir),
        "--device", str(getattr(args, "device", "cuda:0")),
        "--work-dir", str(work), "--data-dir", str(data),
    ]
    env = dict(os.environ)
    env["QUEUE_CONTAINER_NAME"] = _launch_prefix(f"B3_video_{kind}_{skill}")
    if _slot_cache_suffix() is not None:
        env["CERBERUS_CACHE_SUFFIX"] = _slot_cache_suffix()
    proc = subprocess.run(argv, cwd=str(_REPO_ROOT), env=env, capture_output=True, text=True,
                          check=False, timeout=float(args.b3_video_timeout_s))
    log = work / "logs" / f"B3_video_{kind}_{skill}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(proc.stdout + proc.stderr, encoding="utf-8")
    videos = sorted(str(p) for p in out_dir.rglob("*.mp4")) if out_dir.is_dir() else []
    return {"rc": proc.returncode, "videos": videos, "log": str(log), "out_dir": str(out_dir)}


def cmd_phase_b_b3(args: argparse.Namespace) -> int:
    """Demos + LeRobot proof, then videos, coverage, and camera check last when time remains."""
    from scripts.box import box_jobs

    config = load_config(args.config)
    assert_robot_env(config, dry_run=bool(getattr(args, "dry_run", False)))
    work = Path(args.work_dir)
    data = Path(args.data_dir)
    result = Path(args.result) if args.result else work / "results" / "B3.json"
    logs = work / "logs"
    go_doc, go_val = _load_go_file(args, config)
    if not go_val["valid"]:
        out = {"schema": 1, "job": "B3", "ok": False, "refused": True,
               "reason": "go file missing or invalid: " + "; ".join(go_val["errors"])}
        _write_job_result(result, out)
        print(json.dumps(out, sort_keys=True))
        return 2
    dry_run = bool(getattr(args, "dry_run", False))
    simulate = getattr(args, "simulate", None) if dry_run else None
    b1_doc = _read_json(work / "results" / "B1.json")
    b2_doc = _read_json(work / "results" / "B2.json")
    chosen_by_kind = {kind: s27_rules.select_b2_body(b1_doc, kind, go_val["bodies"])
                      for kind in s27_rules.BODY_KINDS}
    deadline = time.monotonic() + _time_limit_s(config["phase_b"]["time_limits_h"]["b3"])
    stagger = 0.0 if dry_run else float(config.get("launch_stagger_s", 0.0))
    parallel = int(config.get("parallel", 2))
    out: dict[str, Any] = {
        "schema": 1, "job": "B3", "bodies": {}, "videos": [], "coverage": {},
        "dropped": [],
    }
    # 1. Demos and LeRobot proof.
    demo_tasks = [(kind, lambda kind=kind: _run_floor_pick_demo_task(
        args, config, work, kind, chosen_by_kind[kind], dry_run=dry_run, simulate=simulate))
        for kind in s27_rules.BODY_KINDS]
    for kind, (ok, value) in _run_parallel(demo_tasks, parallel, stagger).items():
        out["bodies"][kind] = {
            "card": str(chosen_by_kind[kind]["card"]),
            "checkpoint": str(chosen_by_kind[kind]["checkpoint"]),
            "demos": value if ok else {"error": str(value)},
        }
    # 2. Videos: one per skill and body.
    video_tasks = []
    video_meta = {}
    for kind in s27_rules.BODY_KINDS:
        for skill in go_val["skills"]:
            key = f"{kind}|{skill}"
            video_meta[key] = (kind, skill)
            video_tasks.append((key, lambda kind=kind, skill=skill: _run_skill_video_task(
                args, work, kind, skill, chosen_by_kind[kind], dry_run=dry_run)))
    for key, (ok, value) in _run_parallel(video_tasks, parallel, stagger).items():
        kind, skill = video_meta[key]
        entry = value if ok else {"error": str(value)}
        entry["skill"] = skill
        out["videos"].append({"kind": kind, **entry,
                              "videos": list(entry.get("videos") or [])})
    # 3. Coverage map from B2 scored records.
    for skill in go_val["skills"]:
        rows = []
        for kind in s27_rules.BODY_KINDS:
            entry = (((b2_doc or {}).get("bodies") or {}).get(kind) or {}).get("skills", {}).get(skill) or {}
            scored = entry.get("scored") if isinstance(entry, Mapping) else None
            for rec in (scored or {}).get("records") or []:
                cell = rec.get("cell")
                if cell and len(cell) == 2:
                    rows.append({"cell": (int(cell[0]), int(cell[1])),
                                 "success": bool(rec.get("success")), "body": kind,
                                 "seed": rec.get("seed")})
        try:
            from experiments.few_demo_skills import coverage as coverage_mod
            out["coverage"][skill] = coverage_mod.skill_coverage(skill, rows) if rows else {"rows": []}
        except Exception as exc:  # noqa: BLE001
            out["coverage"][skill] = {"error": f"{type(exc).__name__}: {exc}", "rows": rows}
    # 4. Arm camera check last, dropped first when time is short.
    camera_min_s = float(config["phase_b"]["camera_check_min_minutes"]) * 60.0
    runs_dirs = [work / "runs" / "B2" / k for k in s27_rules.BODY_KINDS if (work / "runs" / "B2" / k).is_dir()]
    if deadline - time.monotonic() < camera_min_s:
        reason = f"dropped: {max(0.0, (deadline - time.monotonic()) / 60.0):.1f} min left"
        out["camera_check"] = {"skipped": True, "reason": reason}
        out["dropped"].append({"test": "camera_check", "reason": reason})
    else:
        try:
            out["camera_check"] = box_jobs._run_camera_check_s26(
                argparse.Namespace(dry_run=dry_run), work, logs, "B3", runs_dirs,
                work / "runs" / "B3" / "camera_check",
                [out["bodies"][k]["card"] for k in s27_rules.BODY_KINDS],
            )
        except Exception as exc:  # noqa: BLE001
            out["camera_check"] = {"rc": 1, "error": f"{type(exc).__name__}: {exc}"}
    out["ok"] = True
    out["dry_run"] = dry_run
    _write_job_result(result, out)
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0


def cmd_phase_a(args: argparse.Namespace) -> int:
    if args.phase_a_command == "train":
        return cmd_phase_a_train(args)
    return cmd_phase_a_watch(args)


def cmd_phase_b(args: argparse.Namespace) -> int:
    if args.phase_b_command == "b1":
        return cmd_phase_b_b1(args)
    if args.phase_b_command == "b2":
        return cmd_phase_b_b2(args)
    return cmd_phase_b_b3(args)


def cmd_lerobot_check(args: argparse.Namespace) -> int:
    out = Path(args.out)
    try:
        from policy.manipulation.datasets.hdf5_to_lerobot import (
            convert_skill_hdf5_to_lerobot,
        )

        paths = list(args.hdf5)
        conv = convert_skill_hdf5_to_lerobot(
            paths if len(paths) > 1 else paths[0], Path(args.dataset_root),
            repo_id=str(args.repo_id), skill=str(args.skill),
        )
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        ds = LeRobotDataset(repo_id=str(args.repo_id), root=str(args.dataset_root))
        doc = {"ok": bool(len(ds) > 0), "length": len(ds), "converted": conv,
               "hdf5": paths}
    except Exception as exc:  # noqa: BLE001
        doc = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    _write_json(out, doc)
    print(json.dumps(doc, sort_keys=True))
    return 0 if doc.get("ok") else 1


def _add_common(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--config", default=None)
    ap.add_argument("--work-dir", default="outputs/s27_status/queue")
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--result", default=None)
    ap.add_argument("--job-id", default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--device", default="cuda:0")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    run.add_argument("--step", required=True, choices=list(s27_rules.STEPS))
    run.add_argument("--skills", required=True)
    run.add_argument("--bodies", required=True)
    run.add_argument("--out", required=True)
    run.add_argument("--config", default=None)
    run.add_argument("--state-file", default=None)
    run.add_argument("--device", default="cuda:0")
    run.add_argument("--work-dir", default="outputs/s27_status/queue")
    run.add_argument("--data-dir", default=None)
    run.add_argument("--parallel", type=int, default=2)
    run.add_argument("--dry-run", action="store_true")
    run.add_argument("--simulate", choices=("pass", "fail", "early-stop"), default=None)
    run.set_defaults(func=cmd_run)
    fix = sub.add_parser("fix")
    fix.add_argument("--skill", required=True)
    fix.add_argument("--note", required=True)
    fix.add_argument("--config", default=None)
    fix.add_argument("--fix-file", default=None)
    fix.set_defaults(func=cmd_fix)
    pa = sub.add_parser("phase-a")
    pa_sub = pa.add_subparsers(dest="phase_a_command", required=True)
    pa_train = pa_sub.add_parser("train")
    _add_common(pa_train)
    pa_train.add_argument("--time-limit-h", type=float, default=None)
    pa_train.add_argument("--num-envs", type=int, default=None)
    pa_train.set_defaults(func=cmd_phase_a)
    pa_watch = pa_sub.add_parser("watch")
    _add_common(pa_watch)
    pa_watch.add_argument("--ladder-state", default=None)
    pa_watch.add_argument("--fake-speed", type=float, default=None)
    pa_watch.add_argument("--loop", action="store_true")
    pa_watch.add_argument("--interval-min", type=float, default=20.0)
    pa_watch.add_argument("--max-hours", type=float, default=None)
    pa_watch.set_defaults(func=cmd_phase_a)
    lc = sub.add_parser("lerobot-check")
    lc.add_argument("--hdf5", nargs="+", required=True)
    lc.add_argument("--dataset-root", required=True)
    lc.add_argument("--out", required=True)
    lc.add_argument("--repo-id", default="local/ladder_floor_pick")
    lc.add_argument("--skill", default="floor_pick")
    lc.set_defaults(func=cmd_lerobot_check)
    pb = sub.add_parser("phase-b")
    pb_sub = pb.add_subparsers(dest="phase_b_command", required=True)
    for name in ("b1", "b2"):
        sp = pb_sub.add_parser(name)
        _add_common(sp)
        sp.add_argument("--go-file", default=None)
        sp.add_argument("--skill", dest="skills", default=None)
        sp.add_argument("--parallel", type=int, default=None)
        sp.add_argument("--simulate", choices=("pass", "fail", "early-stop"), default=None)
        sp.set_defaults(func=cmd_phase_b)
    sp3 = pb_sub.add_parser("b3")
    _add_common(sp3)
    sp3.add_argument("--go-file", default=None)
    sp3.add_argument("--simulate", choices=("pass", "fail", "early-stop"), default=None)
    sp3.add_argument("--b3-video-timeout-s", type=float, default=300.0)
    sp3.set_defaults(func=cmd_phase_b)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not getattr(args, "data_dir", None):
        args.data_dir = os.environ.get("CERBERUS_HOST_DATA", str(Path.home() / "cerberus-data"))
    if getattr(args, "loop", False) and args.func is cmd_phase_a:
        config = load_config(args.config)
        max_hours = float(getattr(args, "max_hours", None) or config["training"]["time_limit_h"])
        deadline = time.time() + max_hours * 3600.0
        while True:
            rc = int(cmd_phase_a_watch(args))
            if rc != 0 or time.time() >= deadline:
                return rc
            time.sleep(max(1.0, float(args.interval_min) * 60.0))
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
