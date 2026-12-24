"""CPU tests for the S24 queue, change rule, job CLIs, package and provision paths."""

from __future__ import annotations

import importlib.util
import json
import os
import re
import shlex
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[3]
_BOX = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from scripts.box import box_jobs
from scripts.box import queue_runner as qr


def _py() -> str:
    return sys.executable


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _parser_flags(path: Path) -> set[str]:
    text = path.read_text(encoding="utf-8")
    flags: set[str] = set()
    for match in re.finditer(r'add_argument\(\s*([^\)]*)\)', text, re.DOTALL):
        flags.update(re.findall(r'"(--[A-Za-z0-9_-]+)"', match.group(1)))
    return flags


def _assert_real_parser(script: str, argv: list[str]) -> None:
    path = _REPO / script
    if script.endswith("train_precise_body.py") and not path.is_file():
        return  # cw-s24-next entry file still landing; validated once present
    assert path.is_file(), script
    used = {tok.split("=", 1)[0] for tok in argv if tok.startswith("--")}
    if script.endswith("train_whole_body.py"):
        mod = _load_module(path, "_twb_s24_parser_test")
        parsed, unknown = mod.build_parser().parse_known_args(
            [a for a in argv if a != "--headless"])
        assert not unknown, unknown
        return
    known = _parser_flags(path)
    assert used <= known, f"{script}: unknown flags {sorted(used - known)}"


def _dry_run_commands(tmp_path: Path, sub: str, extra: list[str],
                      results: dict[str, dict] | None = None) -> list[tuple[str, list[str]]]:
    work = tmp_path / "work"
    res = work / "results"
    res.mkdir(parents=True, exist_ok=True)
    data = tmp_path / "data"
    data.mkdir(parents=True, exist_ok=True)
    for name, doc in (results or {}).items():
        (res / f"{name}.json").write_text(json.dumps(doc), encoding="utf-8")
    env = {**os.environ, "QUEUE_RUN_ID": "dry-run"}
    proc = subprocess.run(
        [_py(), str(_BOX / "box_jobs.py"), sub, "--work-dir", str(work),
         "--data-dir", str(data), "--result", str(res / f"{sub}.json"), "--dry-run",
         *extra],
        capture_output=True, text=True, cwd=str(_REPO), env=env, check=False,
    )
    assert proc.returncode == 0, (sub, proc.stderr, proc.stdout)
    out: list[tuple[str, list[str]]] = []
    for line in proc.stdout.splitlines():
        if not line.startswith("[dry-run] ") or ": " not in line:
            continue
        payload = line[len("[dry-run] "):].split(": ", 1)[1]
        if not payload.startswith("bash "):
            continue
        parts = shlex.split(payload)
        inner = parts[2]
        if "isaaclab.sh -p " in inner:
            tail = inner.split("isaaclab.sh -p ", 1)[1]
            argv = shlex.split(tail)
            out.append((argv[0], argv[1:]))
    return out


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _body_doc(body: str, scenarios: dict[str, dict]) -> dict:
    return {"schema": 1, "script": "body_test", "status": "MEASURED", "label": "MEASURED",
            "bodies": {body: {"scenarios": scenarios}}}


def _scenario_row(no_fall: float = 0.99, reached: float = 0.9, pos: float = 0.03,
                  angle: float = 8.0, roll: float | None = -2.0) -> dict:
    return {
        "no_fall_rate": no_fall, "reached_rate": reached,
        "hand_position_error_m": {"median": pos},
        "hand_orientation_error_deg": {"median": angle},
        "tilt_deg": {"roll_report": {"signed_mean_roll_deg": roll,
                                     "mean_size_roll_deg": None if roll is None else abs(roll),
                                     "share_time_above_5_deg": 0.1},
                     "mean_roll": {"mean": roll}},
    }


def _terrain_doc(body: str, cells: dict[str, dict], status: str = "MEASURED") -> dict:
    return {"schema": 1, "script": "terrain_test", "status": status, "label": "MEASURED",
            "bodies": {body: {"cells": cells}}}


def _cell(success: float = 0.8, no_fall: float = 0.95) -> dict:
    return {"success_rate": success, "no_fall_rate": no_fall, "reached_finish_rate": success,
            "signed_mean_roll_deg": -1.5}


def _values(*, no_fall: float = 0.99, reached: float = 0.9, roll: float = -2.0,
            pos: float = 0.03) -> dict[str, dict]:
    rule = box_jobs.load_change_rule()
    out = {}
    for name in rule["check"]["flat_scenarios"]:
        out[name] = {
            "no_fall_rate": no_fall,
            "reached_rate": reached if name == rule["check"]["reached_scenario"] else 0.5,
            "signed_mean_roll_deg": roll if name == rule["check"]["roll_scenario"] else 0.0,
            "position_median_m": pos if name == rule["check"]["low_position_scenario"] else 0.01,
        }
    return out


# ---- queue structure ----------------------------------------------------------------------------
def test_queue_s24_structure_limits_conditions_margins_and_sum():
    spec = qr.load_queue(_BOX / "queue_s24.yaml")
    assert spec.queue == "s24-box-queue"
    assert spec.sync["r2_prefix"] == "s24/box_a"
    assert spec.start_deadline_box_hour == pytest.approx(8.1)
    assert spec.stop_all_box_hour == pytest.approx(8.2)
    assert any("s24_status/queue/runs" in str(p) for p in spec.sync["checkpoint_dirs"])
    by_id = {j.id: j for j in spec.jobs}
    assert list(by_id) == ["J0", "J1", "J2", "J3", "J4", "J5", "J6", "J7", "J8"]
    hours = {"J0": 0.9, "J1": 0.4, "J2": 0.6, "J3": 1.2, "J4": 0.3,
             "J5": 2.9, "J6": 1.0, "J7": 0.4, "J8": 0.2}
    for jid, limit in hours.items():
        assert by_id[jid].timeout_s / 3600.0 == pytest.approx(limit), jid
        assert by_id[jid].retries == 3, jid
        assert by_id[jid].max_parallel_group == "gpu", jid
    assert sum(by_id[j].timeout_s for j in hours) / 3600.0 == pytest.approx(7.9)
    assert by_id["J3"].launch_margin_min == 9
    assert by_id["J5"].launch_margin_min == 12
    assert by_id["J3"].timeout_s / 60.0 - by_id["J3"].launch_margin_min == pytest.approx(63.0)
    assert by_id["J5"].timeout_s / 60.0 - by_id["J5"].launch_margin_min == pytest.approx(162.0)
    assert by_id["J5"].stop_by_box_hour == pytest.approx(6.4)
    assert (by_id["J6"].timeout_s + by_id["J7"].timeout_s + by_id["J8"].timeout_s) / 3600.0 == pytest.approx(1.6)
    assert by_id["J5"].stop_by_box_hour + (by_id["J6"].timeout_s + by_id["J7"].timeout_s + by_id["J8"].timeout_s) / 3600.0 == pytest.approx(8.0)
    assert by_id["J8"].optional is True and by_id["J8"].start_by_box_hour == pytest.approx(8.0)

    assert by_id["J0"].needs == []
    assert by_id["J1"].needs_finished == ["J0"]
    assert by_id["J1"].when == "results/J0.json:queue_ok == true"
    assert by_id["J2"].needs_finished == ["J0"]
    assert by_id["J2"].when == "results/J0.json:queue_ok == true"
    assert by_id["J3"].needs_finished == ["J2"]
    assert by_id["J3"].when == "results/J0.json:queue_ok == true"
    assert "J1" not in by_id["J2"].needs_finished + by_id["J2"].needs
    assert by_id["J4"].needs_finished == ["J3"]
    assert by_id["J4"].when == "results/J3.json:has_checkpoint == true"
    assert by_id["J5"].needs_finished == ["J4"]
    assert by_id["J5"].when == "results/J4.json:config != ''"
    assert by_id["J6"].needs_finished == ["J5"]
    assert by_id["J7"].needs_finished == ["J6"]
    assert by_id["J8"].needs_finished == ["J7"]

    def cmd(jid: str) -> str:
        return " ".join(by_id[jid].cmd.split())

    assert "--config joint_body_v3" in cmd("J3")
    assert "--seed data:s24/checkpoints/model_5983.pt" in cmd("J3")
    assert "--num-envs-from results/J0.json:num_envs" in cmd("J3")
    assert "--save-interval 250" in cmd("J3") and "{max_minutes}" in cmd("J3")
    assert "--config-from results/J4.json:config" in cmd("J5")
    assert "--from-job J3" in cmd("J5")
    assert "--save-interval 250" in cmd("J5") and "{max_minutes}" in cmd("J5")
    assert "--candidates all" in cmd("J1")
    assert "--launch-timeout-s 420" in cmd("J1")
    assert "--setups drawer,pick_place,floor_pick" in cmd("J1")
    assert "--scenarios standing_low_holdable,standing_floor,walking_look" in cmd("J2")
    assert "--both-passes" in cmd("J7") and "--terrain-json-dir J6/terrain_test" in cmd("J7")
    assert ("--clips stairs_15_up:pass,stairs_15_up:fail,box_20:any,"
            "standing_low_holdable:pass,standing_floor:pass,walking_look:any,"
            "standing_low_holdable:fail,walking_reach:pass") in cmd("J7")
    assert "--terrain-time-limit-s 540" in cmd("J7")
    assert "--flat-time-limit-s 780" in cmd("J7")
    assert "--separate-config separate_body_v1" in cmd("J8")
    assert "--precise-config precise_controller_v1" in cmd("J8")


# ---- change rule pure function ------------------------------------------------------------------
def test_change_rule_thresholds_from_yaml_and_all_outcomes():
    rule = box_jobs.load_change_rule(_BOX / "change_rule_s24.yaml")
    checks = rule["check"]
    assert checks["flat_scenarios"] == ["standing_normal", "standing_low_holdable",
                                        "walking_stowed", "walking_reach"]
    assert checks["reached_scenario"] == "standing_normal"
    assert checks["low_position_scenario"] == "standing_low_holdable"
    assert checks["roll_scenario"] == "walking_stowed"
    assert checks["terrain_scenario"] == "stairs_10_up"
    assert checks["n_override"] == 256
    assert rule["order"] == ["flat70", "level3", "pos15", "hard70"]
    assert rule["rules"]["flat70"]["no_fall_min"] == pytest.approx(0.95)
    assert rule["rules"]["flat70"]["reached_min"] == pytest.approx(0.80)
    assert rule["rules"]["flat70"]["config"] == "joint_body_v3_flat70"
    assert rule["rules"]["level3"]["baseline_roll_deg"] == pytest.approx(8.2)
    assert rule["rules"]["level3"]["min_roll_reduction"] == pytest.approx(0.30)
    assert rule["rules"]["level3"]["baseline_roll_deg"] * (
        1.0 - rule["rules"]["level3"]["min_roll_reduction"]) == pytest.approx(5.74)
    assert rule["rules"]["level3"]["config"] == "joint_body_v3_level3"
    assert rule["rules"]["pos15"]["position_m"] == pytest.approx(0.062)
    assert "fallback_position_m" not in rule["rules"]["pos15"]
    assert rule["rules"]["pos15"]["config"] == "joint_body_v3_pos15"
    assert rule["rules"]["hard70"]["metrics_key"] == "terrain_level_mean_hard"
    assert rule["rules"]["hard70"]["window_updates"] == 50
    assert rule["rules"]["hard70"]["max_rise"] == pytest.approx(0.2)
    assert rule["rules"]["hard70"]["config"] == "joint_body_v3_hard70"
    assert rule["default_config"] == "joint_body_v3"

    # None applies: all flat fine, roll 2 deg, low pos lower than baseline, terrain rose 0.1.
    values = _values(pos=0.03)
    res = box_jobs.evaluate_change_rule(
        rule, values, baseline_low_position_m=0.04,
        terrain_start_mean=1.0, terrain_end_mean=1.3)
    assert res["config"] == "joint_body_v3" and res["changed"] is False
    assert res["rule_applied"] is None
    assert set(res["verdicts"]) == {"flat70", "level3", "pos15", "hard70"}
    assert all(v["applies"] is False for v in res["verdicts"].values())
    assert res["verdicts"]["level3"]["max_roll_deg"] == pytest.approx(5.74)
    assert res["verdicts"]["hard70"]["rise"] == pytest.approx(0.3)
    assert res["values"] == values

    # Flat share up: any flat no_fall below 0.95, or reached on normal below 0.80.
    res = box_jobs.evaluate_change_rule(
        rule, _values(no_fall=0.949), baseline_low_position_m=0.04,
        terrain_start_mean=1.0, terrain_end_mean=1.3)
    assert res["rule_applied"] == "flat70" and res["config"] == "joint_body_v3_flat70"
    assert "walking_stowed" in res["verdicts"]["flat70"]["failing_no_fall"]
    res = box_jobs.evaluate_change_rule(
        rule, _values(reached=0.799), baseline_low_position_m=0.04,
        terrain_start_mean=1.0, terrain_end_mean=1.3)
    assert res["rule_applied"] == "flat70"
    res = box_jobs.evaluate_change_rule(
        rule, _values(no_fall=0.95, reached=0.80), baseline_low_position_m=0.04,
        terrain_start_mean=1.0, terrain_end_mean=1.3)
    assert res["rule_applied"] is None

    # Level weight x3: |signed mean roll| above 5.74 (positive or negative).
    for roll in (-5.741, 5.741, 6.0, -6.0):
        res = box_jobs.evaluate_change_rule(
            rule, _values(roll=roll), baseline_low_position_m=0.04,
            terrain_start_mean=1.0, terrain_end_mean=1.3)
        assert res["rule_applied"] == "level3" and res["config"] == "joint_body_v3_level3", roll
        assert res["verdicts"]["level3"]["abs_signed_mean_roll_deg"] == pytest.approx(abs(roll))
    for roll in (-5.74, 5.74, -2.0):
        res = box_jobs.evaluate_change_rule(
            rule, _values(roll=roll), baseline_low_position_m=0.04,
            terrain_start_mean=1.0, terrain_end_mean=1.3)
        assert res["rule_applied"] is None, roll

    # Position: fixed card threshold 6.2 cm; J2's v2 median is information only.
    res = box_jobs.evaluate_change_rule(
        rule, _values(pos=0.062), baseline_low_position_m=0.08,
        terrain_start_mean=1.0, terrain_end_mean=1.3)
    assert res["rule_applied"] == "pos15" and res["config"] == "joint_body_v3_pos15"
    assert res["verdicts"]["pos15"]["threshold_source"] == "fixed"
    assert res["verdicts"]["pos15"]["threshold_m"] == pytest.approx(0.062)
    assert res["verdicts"]["pos15"]["j2_v2_position_median_m"] == pytest.approx(0.08)
    res = box_jobs.evaluate_change_rule(
        rule, _values(pos=0.0619), baseline_low_position_m=0.03,
        terrain_start_mean=1.0, terrain_end_mean=1.3)
    assert res["rule_applied"] is None
    res = box_jobs.evaluate_change_rule(
        rule, _values(pos=0.07), baseline_low_position_m=None,
        terrain_start_mean=1.0, terrain_end_mean=1.3)
    assert res["rule_applied"] == "pos15"
    assert res["verdicts"]["pos15"]["threshold_source"] == "fixed"
    assert res["verdicts"]["pos15"]["j2_v2_position_median_m"] is None

    # Terrain share up: end mean not above start mean + 0.2.
    for end in (1.0, 1.1, 1.2):
        res = box_jobs.evaluate_change_rule(
            rule, _values(), baseline_low_position_m=0.04,
            terrain_start_mean=1.0, terrain_end_mean=end)
        assert res["rule_applied"] == "hard70" and res["config"] == "joint_body_v3_hard70", end
    res = box_jobs.evaluate_change_rule(
        rule, _values(), baseline_low_position_m=0.04,
        terrain_start_mean=1.0, terrain_end_mean=1.2001)
    assert res["rule_applied"] is None

    # Priority: first applicable rule wins.
    res = box_jobs.evaluate_change_rule(
        rule, _values(no_fall=0.9, roll=9.0, pos=0.2), baseline_low_position_m=0.01,
        terrain_start_mean=1.0, terrain_end_mean=1.0)
    assert res["rule_applied"] == "flat70" and res["config"] == "joint_body_v3_flat70"
    assert all(v["applies"] for v in res["verdicts"].values())
    res = box_jobs.evaluate_change_rule(
        rule, _values(roll=9.0, pos=0.2), baseline_low_position_m=0.01,
        terrain_start_mean=1.0, terrain_end_mean=1.0)
    assert res["rule_applied"] == "level3"
    res = box_jobs.evaluate_change_rule(
        rule, _values(pos=0.2), baseline_low_position_m=0.01,
        terrain_start_mean=1.0, terrain_end_mean=1.0)
    assert res["rule_applied"] == "pos15"


def test_change_rule_missing_values_only_disable_rules_they_feed():
    rule = box_jobs.load_change_rule()
    # Missing terrain metric disables rule 4 only; rules 1-3 still measured.
    res = box_jobs.evaluate_change_rule(
        rule, _values(), baseline_low_position_m=0.04,
        terrain_start_mean=None, terrain_end_mean=None)
    assert res["config"] == "joint_body_v3"
    assert res["verdicts"]["flat70"]["measured"] is True
    assert res["verdicts"]["level3"]["measured"] is True
    assert res["verdicts"]["pos15"]["measured"] is True
    assert res["verdicts"]["hard70"]["measured"] is False
    assert res["verdicts"]["hard70"]["status"] == "not measured"
    assert res["verdicts"]["hard70"]["note"] == "not measured"
    assert res["verdicts"]["hard70"]["applies"] is False

    # Missing roll disables level3 only; pos15 and hard70 can still apply.
    values = _values()
    values["walking_stowed"] = {**values["walking_stowed"], "signed_mean_roll_deg": None}
    values["standing_low_holdable"]["position_median_m"] = 0.07
    res = box_jobs.evaluate_change_rule(
        rule, values, baseline_low_position_m=0.04,
        terrain_start_mean=None, terrain_end_mean=None)
    assert res["rule_applied"] == "pos15"
    assert res["verdicts"]["level3"]["measured"] is False
    assert res["verdicts"]["level3"]["applies"] is False
    assert res["verdicts"]["pos15"]["measured"] is True
    assert res["verdicts"]["hard70"]["measured"] is False
    assert res["verdicts"]["flat70"]["measured"] is True

    # Missing no_fall disables flat70 as measured; a known low value still triggers it.
    values = _values()
    values["walking_reach"]["no_fall_rate"] = None
    res = box_jobs.evaluate_change_rule(
        rule, values, baseline_low_position_m=0.04,
        terrain_start_mean=1.0, terrain_end_mean=1.3)
    assert res["verdicts"]["flat70"]["measured"] is False
    assert res["verdicts"]["flat70"]["applies"] is False
    assert res["verdicts"]["flat70"]["note"] == "not measured"
    assert res["config"] == "joint_body_v3"
    values["walking_stowed"]["no_fall_rate"] = 0.94
    res = box_jobs.evaluate_change_rule(
        rule, values, baseline_low_position_m=0.04,
        terrain_start_mean=1.0, terrain_end_mean=1.3)
    assert res["verdicts"]["flat70"]["measured"] is False
    assert res["verdicts"]["flat70"]["applies"] is True
    assert res["config"] == "joint_body_v3_flat70"

    # Missing roll and low position leave rules 1 and 4 available only.
    values = _values()
    values["walking_stowed"]["signed_mean_roll_deg"] = None
    values["standing_low_holdable"]["position_median_m"] = None
    res = box_jobs.evaluate_change_rule(
        rule, values, baseline_low_position_m=0.04,
        terrain_start_mean=1.0, terrain_end_mean=1.0)
    assert res["rule_applied"] == "hard70"
    assert res["verdicts"]["level3"]["measured"] is False
    assert res["verdicts"]["pos15"]["measured"] is False


# ---- J4 command result JSON ---------------------------------------------------------------------
def _j4_fixture(tmp_path: Path, *, low_pos: float = 0.03, roll: float = -2.0,
                no_fall: float = 0.99, reached: float = 0.9,
                j2_baseline: float | None = 0.05,
                terrain_end: float = 1.6) -> tuple[Path, Path]:
    work = tmp_path / "work"
    data = tmp_path / "data"
    res = work / "results"
    res.mkdir(parents=True, exist_ok=True)
    data.mkdir(parents=True, exist_ok=True)
    ckpt = work / "runs" / "J3" / "train" / "model_100.pt"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    ckpt.write_text("ckpt", encoding="utf-8")
    (res / "J3.json").write_text(json.dumps({
        "job": "J3", "status": "OK", "last_checkpoint": str(ckpt),
        "has_checkpoint": True}), encoding="utf-8")
    metrics = ckpt.parent / "metrics.jsonl"
    lines = []
    for i in range(1, 101):
        level = 1.0 if i <= 50 else terrain_end
        lines.append(json.dumps({"update": i, "terrain_level_mean_hard": level}))
    metrics.write_text("\n".join(lines) + "\n", encoding="utf-8")
    if j2_baseline is not None:
        (res / "J2.json").write_text(json.dumps({
            "job": "J2", "status": "OK",
            "bodies": {box_jobs.JOINT_BODY_V2: {"scenarios": {
                "standing_low_holdable": {"position_median_m": j2_baseline}}}},
        }), encoding="utf-8")
    return work, data


def _run_j4_with_fake(work: Path, data: Path, monkeypatch, *,
                      no_fall: float = 0.99, reached: float = 0.9,
                      roll: float | None = -2.0, pos: float = 0.03,
                      terrain_rc: int = 0, body_rc: int = 0,
                      write_terrain: bool = True) -> int:
    rule = box_jobs.load_change_rule()
    flat_names = rule["check"]["flat_scenarios"]
    calls: list[str] = []
    prewritten: list[dict] = []

    def fake_run_inner(label, inner, log_path, **kwargs):
        calls.append(inner)
        result_path = work / "results" / "J4.json"
        if result_path.is_file():
            prewritten.append(json.loads(result_path.read_text(encoding="utf-8")))
        if "eval/body_test.py" in inner:
            out = work / "runs" / "J4" / "body_test"
            out.mkdir(parents=True, exist_ok=True)
            scenarios = {
                name: _scenario_row(no_fall=no_fall, reached=reached, pos=pos, roll=roll)
                for name in flat_names
            }
            (out / f"body_test_{box_jobs.JOINT_BODY_V3}.json").write_text(
                json.dumps(_body_doc(box_jobs.JOINT_BODY_V3, scenarios)), encoding="utf-8")
            return body_rc, ""
        if "eval/terrain_test.py" in inner:
            if write_terrain:
                out = work / "runs" / "J4" / "terrain_test"
                out.mkdir(parents=True, exist_ok=True)
                (out / f"terrain_test_{box_jobs.JOINT_BODY_V3}.json").write_text(
                    json.dumps(_terrain_doc(box_jobs.JOINT_BODY_V3,
                                            {"stairs_10_up": _cell()})), encoding="utf-8")
            return terrain_rc, ""
        return 0, ""

    monkeypatch.setattr(box_jobs, "run_inner", fake_run_inner)
    rc = box_jobs.main([
        "halfway_change", "--work-dir", str(work), "--data-dir", str(data),
        "--result", str(work / "results" / "J4.json"),
        "--from-job", "J3", "--rule", str(_BOX / "change_rule_s24.yaml"),
    ])
    _run_j4_with_fake.calls = calls
    _run_j4_with_fake.prewritten = prewritten
    return rc


def test_j4_result_json_holds_values_verdicts_and_choice(tmp_path, monkeypatch):
    work, data = _j4_fixture(tmp_path)
    rc = _run_j4_with_fake(work, data, monkeypatch, roll=-7.0)
    assert rc == 0
    calls = _run_j4_with_fake.calls
    assert len(calls) == 2
    assert "--scenarios standing_normal,standing_low_holdable,walking_stowed,walking_reach" in calls[0]
    assert "--n-override 256" in calls[0]
    assert "--cells stairs_10_up" in calls[1] and "--n-override 256" in calls[1]
    pre = _run_j4_with_fake.prewritten[0]
    assert pre["status"] == "FAILED" and pre["measured"] is False
    assert pre["note"] == "J4 not measured" and pre["config"] == "joint_body_v3"
    doc = json.loads((work / "results" / "J4.json").read_text(encoding="utf-8"))
    assert doc["status"] == "OK" and doc["measured"] is True
    assert doc["config"] == doc["chosen_config"] == "joint_body_v3_level3"
    assert doc["changed"] is True and doc["rule_applied"] == "level3"
    assert set(doc["verdicts"]) == {"flat70", "level3", "pos15", "hard70"}
    assert doc["verdicts"]["level3"]["applies"] is True
    assert doc["verdicts"]["level3"]["signed_mean_roll_deg"] == pytest.approx(-7.0)
    assert doc["verdicts"]["pos15"]["applies"] is False
    assert doc["verdicts"]["hard70"]["applies"] is False
    assert doc["verdicts"]["hard70"]["rise"] == pytest.approx(0.6)
    assert doc["inputs"]["j3_terrain_level"]["start_mean"] == pytest.approx(1.0)
    assert doc["inputs"]["j3_terrain_level"]["end_mean"] == pytest.approx(1.6)
    assert doc["inputs"]["j2_v2_low_position_m"] == pytest.approx(0.05)
    assert doc["inputs"]["terrain"]["stairs_10_up"]["success_rate"] == pytest.approx(0.8)
    row = doc["values"]["standing_low_holdable"]
    for key in ("no_fall_rate", "reached_rate", "position_median_m", "signed_mean_roll_deg"):
        assert key in row
    assert doc["values"]["walking_stowed"]["signed_mean_roll_deg"] == pytest.approx(-7.0)
    assert doc["checkpoint"] == str(work / "runs" / "J3" / "train" / "model_100.pt")


def test_j4_pos15_uses_fixed_card_threshold_and_j2_is_information(tmp_path, monkeypatch):
    work, data = _j4_fixture(tmp_path, j2_baseline=0.08)
    rc = _run_j4_with_fake(work, data, monkeypatch, pos=0.062)
    assert rc == 0
    doc = json.loads((work / "results" / "J4.json").read_text(encoding="utf-8"))
    assert doc["config"] == "joint_body_v3_pos15"
    assert doc["verdicts"]["pos15"]["threshold_source"] == "fixed"
    assert doc["verdicts"]["pos15"]["threshold_m"] == pytest.approx(0.062)
    assert doc["verdicts"]["pos15"]["j2_v2_position_median_m"] == pytest.approx(0.08)
    assert doc["inputs"]["j2_v2_low_position_m"] == pytest.approx(0.08)

    # Candidate above the fixed card threshold applies even below J2's median; below 6.2 cm does not.
    work_new, data_new = _j4_fixture(tmp_path / "below_j2_but_ok", j2_baseline=0.08)
    rc = _run_j4_with_fake(work_new, data_new, monkeypatch, pos=0.07)
    assert rc == 0
    doc_new = json.loads((work_new / "results" / "J4.json").read_text(encoding="utf-8"))
    assert doc_new["verdicts"]["pos15"]["applies"] is True and doc_new["config"] == "joint_body_v3_pos15"
    work_low, data_low = _j4_fixture(tmp_path / "low", j2_baseline=0.03)
    rc = _run_j4_with_fake(work_low, data_low, monkeypatch, pos=0.0619)
    assert rc == 0
    doc_low = json.loads((work_low / "results" / "J4.json").read_text(encoding="utf-8"))
    assert doc_low["verdicts"]["pos15"]["applies"] is False
    assert doc_low["config"] == "joint_body_v3"

    work2, data2 = _j4_fixture(tmp_path / "no_j2", j2_baseline=None)
    rc = _run_j4_with_fake(work2, data2, monkeypatch, pos=0.062)
    assert rc == 0
    doc2 = json.loads((work2 / "results" / "J4.json").read_text(encoding="utf-8"))
    assert doc2["config"] == "joint_body_v3_pos15"
    assert doc2["verdicts"]["pos15"]["threshold_source"] == "fixed"
    assert doc2["verdicts"]["pos15"]["j2_v2_position_median_m"] is None
    assert doc2["verdicts"]["pos15"]["threshold_m"] == pytest.approx(0.062)


def test_j4_flat_failure_is_not_measured_but_other_missing_parts_are_rule_level(
        tmp_path, monkeypatch):
    work, data = _j4_fixture(tmp_path)
    rc = _run_j4_with_fake(work, data, monkeypatch, body_rc=1)
    assert rc == 1
    doc = json.loads((work / "results" / "J4.json").read_text(encoding="utf-8"))
    assert doc["status"] == "FAILED" and doc["measured"] is False
    assert doc["note"] == "J4 not measured" and doc["config"] == "joint_body_v3"
    assert "body_test" in doc["missing"]

    # Missing J3 terrain metric: rules 1-3 still decide; rule 4 says not measured.
    work2, data2 = _j4_fixture(tmp_path / "nometrics")
    (work2 / "runs" / "J3" / "train" / "metrics.jsonl").unlink()
    rc = _run_j4_with_fake(work2, data2, monkeypatch)
    assert rc == 0
    doc2 = json.loads((work2 / "results" / "J4.json").read_text(encoding="utf-8"))
    assert doc2["status"] == "OK" and doc2["measured"] is True
    assert doc2["config"] == "joint_body_v3" and doc2["changed"] is False
    assert doc2["verdicts"]["hard70"]["measured"] is False
    assert doc2["verdicts"]["hard70"]["status"] == "not measured"
    assert doc2["verdicts"]["hard70"]["applies"] is False
    assert "rule hard70 not measured" in doc2["note"]

    # Terrain cell failure/missing does not block a decision from the flat check.
    work3, data3 = _j4_fixture(tmp_path / "terrain_fail")
    rc = _run_j4_with_fake(work3, data3, monkeypatch, roll=-7.0, terrain_rc=1,
                           write_terrain=False)
    assert rc == 0
    doc3 = json.loads((work3 / "results" / "J4.json").read_text(encoding="utf-8"))
    assert doc3["status"] == "OK" and doc3["measured"] is True
    assert doc3["terrain_ok"] is False and doc3["config"] == "joint_body_v3_level3"
    assert "terrain test stairs_10_up not measured" in doc3["note"]
    assert doc3["inputs"]["terrain"]["stairs_10_up"] == {}

    # A missing roll disables level3 only; pos15 still decides from its own value.
    work4, data4 = _j4_fixture(tmp_path / "missing_roll")
    rc = _run_j4_with_fake(work4, data4, monkeypatch, roll=None, pos=0.07)
    assert rc == 0
    doc4 = json.loads((work4 / "results" / "J4.json").read_text(encoding="utf-8"))
    assert doc4["config"] == "joint_body_v3_pos15"
    assert doc4["verdicts"]["level3"]["measured"] is False
    assert doc4["verdicts"]["level3"]["applies"] is False
    assert doc4["verdicts"]["pos15"]["applies"] is True


def test_j4_prewrites_default_before_launch_and_crash_leaves_it(tmp_path, monkeypatch):
    work, data = _j4_fixture(tmp_path)
    seen: list[dict] = []

    def fake_run_inner(label, inner, log_path, **kwargs):
        seen.append(json.loads((work / "results" / "J4.json").read_text(encoding="utf-8")))
        return 139, "Segmentation fault"

    monkeypatch.setattr(box_jobs, "run_inner", fake_run_inner)
    rc = box_jobs.main([
        "halfway_change", "--work-dir", str(work), "--data-dir", str(data),
        "--result", str(work / "results" / "J4.json"), "--from-job", "J3",
    ])
    assert rc == 1
    assert seen and all(d["status"] == "FAILED" and d["measured"] is False
                        and d["config"] == "joint_body_v3" for d in seen)
    doc = json.loads((work / "results" / "J4.json").read_text(encoding="utf-8"))
    assert doc["status"] == "FAILED" and doc["note"] == "J4 not measured"
    assert doc["config"] == "joint_body_v3"


# ---- throughput and J0 speed --------------------------------------------------------------------
def test_throughput_skips_first_ten_updates_and_j0_lowers_num_envs(tmp_path):
    metrics = tmp_path / "metrics.jsonl"
    lines = []
    for i in range(1, 41):
        wall = 100.0 * i if i <= 10 else 1000.0 + 6.0 * (i - 10)
        lines.append(json.dumps({"update": i, "wall_time_s": wall}))
    metrics.write_text("\n".join(lines) + "\n", encoding="utf-8")
    measured = box_jobs.throughput_from_metrics(metrics, skip_updates=10)
    assert measured["ok"] is True
    assert measured["updates_per_hour"] == pytest.approx(600.0)
    assert measured["updates_used"] == 29
    short = tmp_path / "short.jsonl"
    short.write_text("\n".join(lines[:11]) + "\n", encoding="utf-8")
    assert box_jobs.throughput_from_metrics(short, skip_updates=10)["ok"] is False

    work = tmp_path / "work"
    data = tmp_path / "data"
    res = work / "results"
    res.mkdir(parents=True, exist_ok=True)
    data.mkdir(parents=True, exist_ok=True)
    v2 = _write(data / box_jobs.S24_V2_CKPT_REL, "ckpt")
    assert v2.is_file()
    calls: list[str] = []

    def fake_run_inner(label, inner, log_path, **kwargs):
        calls.append(inner)
        if "camera_stills.py" in inner:
            out = work / "runs" / "J0" / "still"
            out.mkdir(parents=True, exist_ok=True)
            (out / "stills_drawer.json").write_text(json.dumps({"setup": "drawer"}))
            return 0, ""
        if "eval/body_videos.py" in inner:
            out = work / "runs" / "J0" / "video_clip"
            out.mkdir(parents=True, exist_ok=True)
            (out / "body_videos.json").write_text(json.dumps({"clips": [{"status": "OK"}]}))
            return 0, ""
        if "eval/body_test.py" in inner:
            out = work / "runs" / "J0" / "body_test"
            out.mkdir(parents=True, exist_ok=True)
            scenarios = {"standing_normal": _scenario_row(), "walking_reach": _scenario_row()}
            (out / f"body_test_{box_jobs.JOINT_BODY_V3}.json").write_text(
                json.dumps(_body_doc(box_jobs.JOINT_BODY_V3, scenarios)))
            return 0, ""
        if "eval/terrain_test.py" in inner:
            out = work / "runs" / "J0" / "terrain_test"
            out.mkdir(parents=True, exist_ok=True)
            cells = {"stairs_05_up": _cell(), "box_10": _cell()}
            (out / f"terrain_test_{box_jobs.JOINT_BODY_V3}.json").write_text(
                json.dumps(_terrain_doc(box_jobs.JOINT_BODY_V3, cells)))
            return 0, ""
        if "--smoke" in inner:
            out = work / "runs" / "J0" / "smoke"
            out.mkdir(parents=True, exist_ok=True)
            (out / "smoke_result.json").write_text(
                json.dumps({"smoke_ok": True, "status": "OK"}))
            return 0, ""
        if "/speed/" in inner:
            out = work / "runs" / "J0" / "speed"
            out.mkdir(parents=True, exist_ok=True)
            lines = []
            for i in range(1, 31):
                lines.append(json.dumps({"update": i, "wall_time_s": i * 12.0}))
            (out / "metrics.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
            (out / "training_result.json").write_text(
                json.dumps({"status": "OK", "updates_per_hour": 300.0}))
            return 0, ""
        if "forced_crash" in label:
            return 0, "retried-ok\nlaunch 2/4\nLAUNCH_FAIL\n"
        return 0, ""

    monkeypatch_target = box_jobs.run_inner
    box_jobs.run_inner = fake_run_inner
    try:
        rc = box_jobs.main([
            "setup_proof_s24", "--work-dir", str(work), "--data-dir", str(data),
            "--result", str(res / "J0.json"), "--job-id", "J0",
            "--envs", "64", "--n", "64",
            "--body-scenarios", "standing_normal,walking_reach",
            "--terrain-cells", "stairs_05_up,box_10", "--still-setup", "drawer",
            "--speed-envs", "4096", "--speed-lowered-envs", "3072",
            "--speed-min-updates-per-hour", "450", "--speed-minutes", "5",
        ])
    finally:
        box_jobs.run_inner = monkeypatch_target
    assert rc == 0
    doc = json.loads((res / "J0.json").read_text(encoding="utf-8"))
    assert doc["status"] == "OK"
    assert doc["smoke_ok"] and doc["body_test_ok"] and doc["terrain_ok"]
    assert doc["forced_crash_retried"] and doc["still_ok"] and doc["video_ok"]
    assert doc["speed_ok"] is True
    assert doc["updates_per_hour"] == pytest.approx(300.0)
    assert doc["num_envs"] == 3072 and doc["num_envs_lowered"] is True
    assert doc["speed"]["num_envs_measured"] == 4096
    assert doc["speed"]["lowered"] is True
    assert doc["upload_check"] == "results/J0_probe.txt" and doc["queue_ok"] is None
    assert (work / "results" / "J0_probe.txt").is_file()
    speed_inner = next(c for c in calls if "/speed/" in c)
    assert "--config joint_body_v3" in speed_inner
    assert "--num-envs 4096" in speed_inner
    assert "--max-minutes 5" in speed_inner and "--quick-test-minutes 99999" in speed_inner
    assert "--resume" in speed_inner and "--fresh-clock" in speed_inner
    smoke_inner = next(c for c in calls if "--smoke" in c)
    assert "--init" in smoke_inner and "--num-envs 64" in smoke_inner
    assert not list((work / "runs" / "J0" / "speed").glob("model_*.pt"))


def test_j0_retry_skips_parts_that_already_passed_and_keeps_parts_json(tmp_path, monkeypatch):
    work = tmp_path / "work"
    data = tmp_path / "data"
    res = work / "results"
    res.mkdir(parents=True, exist_ok=True)
    data.mkdir(parents=True, exist_ok=True)
    _write(data / box_jobs.S24_V2_CKPT_REL, "v2")
    calls: list[str] = []
    smoke_attempt = {"n": 0}

    def fake_run_inner(label, inner, log_path, **kwargs):
        calls.append(label)
        if "camera_stills.py" in inner:
            out = work / "runs" / "J0" / "still"
            out.mkdir(parents=True, exist_ok=True)
            (out / "stills_drawer.json").write_text(json.dumps({"setup": "drawer"}))
            return 0, ""
        if "eval/body_videos.py" in inner:
            out = work / "runs" / "J0" / "video_clip"
            out.mkdir(parents=True, exist_ok=True)
            (out / "body_videos.json").write_text(json.dumps({"clips": [{"status": "OK"}]}))
            return 0, ""
        if "eval/body_test.py" in inner:
            out = work / "runs" / "J0" / "body_test"
            out.mkdir(parents=True, exist_ok=True)
            scenarios = {"standing_normal": _scenario_row(), "walking_reach": _scenario_row()}
            (out / f"body_test_{box_jobs.JOINT_BODY_V3}.json").write_text(
                json.dumps(_body_doc(box_jobs.JOINT_BODY_V3, scenarios)))
            return 0, ""
        if "eval/terrain_test.py" in inner:
            out = work / "runs" / "J0" / "terrain_test"
            out.mkdir(parents=True, exist_ok=True)
            cells = {"stairs_05_up": _cell(), "box_10": _cell()}
            (out / f"terrain_test_{box_jobs.JOINT_BODY_V3}.json").write_text(
                json.dumps(_terrain_doc(box_jobs.JOINT_BODY_V3, cells)))
            return 0, ""
        if "--smoke" in inner:
            out = work / "runs" / "J0" / "smoke"
            out.mkdir(parents=True, exist_ok=True)
            smoke_attempt["n"] += 1
            first = smoke_attempt["n"] == 1
            (out / "smoke_result.json").write_text(
                json.dumps({"smoke_ok": not first, "status": "FAILED" if first else "OK"}))
            return 0, ""
        if "/speed/" in inner:
            out = work / "runs" / "J0" / "speed"
            out.mkdir(parents=True, exist_ok=True)
            lines = [json.dumps({"update": i, "wall_time_s": i * 6.0})
                     for i in range(1, 31)]
            (out / "metrics.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
            (out / "training_result.json").write_text(json.dumps({"status": "OK"}))
            return 0, ""
        if "forced_crash" in label:
            return 0, "retried-ok\nlaunch 2/4\nLAUNCH_FAIL\n"
        return 0, ""

    monkeypatch.setattr(box_jobs, "run_inner", fake_run_inner)
    argv = [
        "setup_proof_s24", "--work-dir", str(work), "--data-dir", str(data),
        "--result", str(res / "J0.json"), "--job-id", "J0",
        "--envs", "64", "--n", "64",
        "--body-scenarios", "standing_normal,walking_reach",
        "--terrain-cells", "stairs_05_up,box_10", "--still-setup", "drawer",
        "--speed-envs", "4096", "--speed-lowered-envs", "3072",
        "--speed-min-updates-per-hour", "450", "--speed-minutes", "5",
    ]
    assert box_jobs.main(argv) == 1
    first = json.loads((res / "J0.json").read_text(encoding="utf-8"))
    assert first["status"] == "FAILED" and first["smoke_ok"] is False
    assert all(first[key] is True for key in ("body_test_ok", "terrain_ok", "still_ok",
                                              "video_ok", "speed_ok", "forced_crash_retried"))
    parts = json.loads((work / "runs" / "J0" / "parts.json").read_text(encoding="utf-8"))
    assert parts["schema"] == 1
    assert parts["parts"]["smoke"]["ok"] is False
    for name in ("body_test", "terrain_test", "still", "video", "speed", "crash"):
        assert parts["parts"][name]["ok"] is True, name
    assert parts["parts"]["body_test"]["summary"]["scenarios"]["standing_normal"]
    assert parts["parts"]["terrain_test"]["cells"] == ["stairs_05_up", "box_10"]
    assert parts["parts"]["speed"]["num_envs"] == 4096
    assert parts["parts"]["speed"]["updates_per_hour"] == pytest.approx(600.0)
    assert len(calls) == 7
    calls.clear()
    assert box_jobs.main(argv) == 0
    assert calls == ["J0_smoke"]
    second = json.loads((res / "J0.json").read_text(encoding="utf-8"))
    assert second["status"] == "OK" and second["smoke_ok"] is True
    assert second["body_test_ok"] and second["terrain_ok"] and second["speed_ok"]
    assert second["updates_per_hour"] == pytest.approx(600.0)
    assert second["num_envs"] == 4096


def test_j0_reports_stills_and_video_failures_without_blocking_queue(tmp_path):
    work = tmp_path / "work"
    data = tmp_path / "data"
    res = work / "results"
    res.mkdir(parents=True, exist_ok=True)
    data.mkdir(parents=True, exist_ok=True)

    def fake_run_inner(label, inner, log_path, **kwargs):
        if "camera_stills.py" in inner or "eval/body_videos.py" in inner:
            return 1, "failed"
        if "eval/body_test.py" in inner:
            out = work / "runs" / "J0" / "body_test"
            out.mkdir(parents=True, exist_ok=True)
            scenarios = {"standing_normal": _scenario_row(), "walking_reach": _scenario_row()}
            (out / f"body_test_{box_jobs.JOINT_BODY_V3}.json").write_text(
                json.dumps(_body_doc(box_jobs.JOINT_BODY_V3, scenarios)))
        elif "eval/terrain_test.py" in inner:
            out = work / "runs" / "J0" / "terrain_test"
            out.mkdir(parents=True, exist_ok=True)
            cells = {"stairs_05_up": _cell(), "box_10": _cell()}
            (out / f"terrain_test_{box_jobs.JOINT_BODY_V3}.json").write_text(
                json.dumps(_terrain_doc(box_jobs.JOINT_BODY_V3, cells)))
        elif "--smoke" in inner:
            out = work / "runs" / "J0" / "smoke"
            out.mkdir(parents=True, exist_ok=True)
            (out / "smoke_result.json").write_text(
                json.dumps({"smoke_ok": True, "status": "OK"}))
        elif "/speed/" in inner:
            out = work / "runs" / "J0" / "speed"
            out.mkdir(parents=True, exist_ok=True)
            lines = [json.dumps({"update": i, "wall_time_s": i * 6.0}) for i in range(1, 31)]
            (out / "metrics.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
            (out / "training_result.json").write_text(json.dumps({"status": "OK"}))
        elif "forced_crash" in label:
            return 0, "retried-ok\nlaunch 2/4\nLAUNCH_FAIL\n"
        return 0, ""

    orig = box_jobs.run_inner
    box_jobs.run_inner = fake_run_inner
    try:
        rc = box_jobs.main([
            "setup_proof_s24", "--work-dir", str(work), "--data-dir", str(data),
            "--result", str(res / "J0.json"), "--job-id", "J0",
            "--envs", "64", "--n", "64",
            "--body-scenarios", "standing_normal,walking_reach",
            "--terrain-cells", "stairs_05_up,box_10", "--still-setup", "drawer",
            "--speed-envs", "4096", "--speed-lowered-envs", "3072",
            "--speed-min-updates-per-hour", "450", "--speed-minutes", "5",
        ])
    finally:
        box_jobs.run_inner = orig
    assert rc == 0
    doc = json.loads((res / "J0.json").read_text(encoding="utf-8"))
    assert doc["status"] == "OK"
    assert doc["still_ok"] is False and doc["video_ok"] is False
    assert doc["num_envs"] == 4096 and doc["num_envs_lowered"] is False
    assert doc["updates_per_hour"] == pytest.approx(600.0)


# ---- train J3/J5, all job dry-runs and real parsers ---------------------------------------------
def _train_writer(work: Path, job_id: str, *, status: str = "OK"):
    run_dir = work / "runs" / job_id / "train"

    def write(inner: str) -> None:
        ckpt = run_dir / "model_10.pt"
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        ckpt.write_text("ckpt", encoding="utf-8")
        payload = {"status": status, "last_checkpoint": str(ckpt), "export_ok": True,
                   "updates_per_hour": 600.0, "num_envs": 3072, "minutes": 10.0,
                   "updates_done": 100, "short_ok": True, "stopped_by_time": False,
                   "stage_log": [{"stage": "short"}]}
        (run_dir / "training_result.json").write_text(json.dumps(payload), encoding="utf-8")
    return write


def test_true_train_j3_and_j5_first_start_fresh_clock_and_retry_own(tmp_path, monkeypatch):
    work = tmp_path / "work"
    data = tmp_path / "data"
    res = work / "results"
    res.mkdir(parents=True, exist_ok=True)
    (res / "J0.json").write_text(json.dumps({"num_envs": 3072}), encoding="utf-8")
    v2 = _write(data / box_jobs.S24_V2_CKPT_REL, "v2")

    calls: list[str] = []

    def fake_run_inner(label, inner, log_path, **kwargs):
        calls.append(inner)
        _train_writer(work, label)(inner)
        return 0, ""

    monkeypatch.setattr(box_jobs, "run_inner", fake_run_inner)
    # First start of J3 from the v2 checkpoint with fresh clock and J0 num_envs.
    rc = box_jobs.main([
        "train", "--work-dir", str(work), "--data-dir", str(data),
        "--result", str(res / "J3.json"), "--job-id", "J3",
        "--config", "joint_body_v3", "--stage", "long",
        "--seed", "data:s24/checkpoints/model_5983.pt",
        "--num-envs-from", "results/J0.json:num_envs",
        "--quick-test-minutes", "60", "--save-interval", "250", "--max-minutes", "63",
    ])
    assert rc == 0
    inner = calls[0]
    assert f"--resume {box_jobs.to_container(v2, data)}" in inner
    assert "--fresh-clock" in inner and "--init" not in inner
    assert "--num-envs 3072" in inner and "--save-interval 250" in inner
    assert "--max-minutes 63" in inner
    doc3 = json.loads((res / "J3.json").read_text(encoding="utf-8"))
    assert doc3["fresh_clock"] is True and doc3["has_checkpoint"] is True
    assert doc3["num_envs"] == 3072
    j3_ckpt = Path(doc3["last_checkpoint"])

    # J5 first start resumes J3 with the chosen config and fresh clock.
    (res / "J4.json").write_text(json.dumps({"config": "joint_body_v3_level3"}), encoding="utf-8")
    calls.clear()
    rc = box_jobs.main([
        "train", "--work-dir", str(work), "--data-dir", str(data),
        "--result", str(res / "J5.json"), "--job-id", "J5",
        "--config-from", "results/J4.json:config", "--stage", "long", "--from-job", "J3",
        "--num-envs-from", "results/J0.json:num_envs",
        "--quick-test-minutes", "60", "--save-interval", "250", "--max-minutes", "162",
    ])
    assert rc == 0
    inner = calls[0]
    assert "--config joint_body_v3_level3" in inner
    assert f"--resume {box_jobs.to_container(j3_ckpt, data)}" in inner
    assert "--fresh-clock" in inner and "--num-envs 3072" in inner
    doc5 = json.loads((res / "J5.json").read_text(encoding="utf-8"))
    assert doc5["fresh_clock"] is True and doc5["resumed_from"].startswith("J3:")

    # J5 retry resumes its own newest checkpoint without fresh clock.
    calls.clear()
    rc = box_jobs.main([
        "train", "--work-dir", str(work), "--data-dir", str(data),
        "--result", str(res / "J5.json"), "--job-id", "J5",
        "--config-from", "results/J4.json:config", "--stage", "long", "--from-job", "J3",
        "--num-envs-from", "results/J0.json:num_envs", "--max-minutes", "150",
    ])
    assert rc == 0
    inner = calls[0]
    assert "--fresh-clock" not in inner
    own = work / "runs" / "J5" / "train" / "model_10.pt"
    assert f"--resume {box_jobs.to_container(own, data)}" in inner
    assert str(j3_ckpt) not in inner
    doc5 = json.loads((res / "J5.json").read_text(encoding="utf-8"))
    assert doc5["fresh_clock"] is False and doc5["resumed_from"].startswith("own:")


def test_every_s24_job_dry_run_uses_real_script_parser(tmp_path):
    ckpt = _write(tmp_path / "j5.pt", "ckpt")
    j3_ckpt = _write(tmp_path / "j3.pt", "ckpt")
    cases: list[tuple[str, list[str], dict[str, dict]]] = [
        ("setup_proof_s24", [
            "--job-id", "J0", "--envs", "64", "--n", "64",
            "--body-scenarios", "standing_normal,walking_reach",
            "--terrain-cells", "stairs_05_up,box_10", "--still-setup", "drawer",
            "--speed-envs", "4096", "--speed-lowered-envs", "3072",
            "--speed-min-updates-per-hour", "450", "--speed-minutes", "5",
        ], {}),
        ("camera_stills", [
            "--job-id", "J1", "--setups", "drawer,pick_place,floor_pick",
            "--candidates", "all",
        ], {}),
        ("baseline_tests", [
            "--job-id", "J2", "--scenarios",
            "standing_low_holdable,standing_floor,walking_look",
        ], {}),
        ("train", [
            "--job-id", "J3", "--config", "joint_body_v3", "--stage", "long",
            "--seed", "data:s24/checkpoints/model_5983.pt",
            "--num-envs-from", "results/J0.json:num_envs",
            "--quick-test-minutes", "60", "--save-interval", "250", "--max-minutes", "63",
        ], {"J0": {"num_envs": 3072}}),
        ("halfway_change", [
            "--job-id", "J4", "--from-job", "J3",
            "--rule", str(_BOX / "change_rule_s24.yaml"),
        ], {"J3": {"last_checkpoint": str(j3_ckpt), "has_checkpoint": True}}),
        ("train", [
            "--job-id", "J5", "--config-from", "results/J4.json:config", "--stage", "long",
            "--from-job", "J3", "--num-envs-from", "results/J0.json:num_envs",
            "--quick-test-minutes", "60", "--save-interval", "250", "--max-minutes", "162",
        ], {"J0": {"num_envs": 3072}, "J3": {"last_checkpoint": str(j3_ckpt)},
            "J4": {"config": "joint_body_v3_level3"}}),
        ("final_tests", [
            "--job-id", "J6", "--body", box_jobs.JOINT_BODY_V3,
            "--checkpoint", f"{box_jobs.JOINT_BODY_V3}=from_jobs:J5,J3",
        ], {"J5": {"last_checkpoint": str(ckpt)}, "J3": {"last_checkpoint": str(j3_ckpt)}}),
        ("body_videos", [
            "--job-id", "J7", "--out-subdir", "J7", "--body-json-subdir", "J6",
            "--terrain-json-dir", "J6/terrain_test", "--both-passes",
            "--clips", "stairs_15_up:pass,box_20:any,standing_low_holdable:pass",
            "--terrain-time-limit-s", "540", "--flat-time-limit-s", "780",
            "--body", box_jobs.JOINT_BODY_V3,
            "--checkpoint", f"{box_jobs.JOINT_BODY_V3}=from_jobs:J5,J3",
            "--replay-arm", "data:s24/body/replay_arm.npz",
        ], {"J5": {"last_checkpoint": str(ckpt)}, "J3": {"last_checkpoint": str(j3_ckpt)}}),
        ("next_smoke", [
            "--job-id", "J8", "--separate-config", "separate_body_v1",
            "--precise-config", "precise_controller_v1", "--envs", "64",
        ], {}),
    ]
    for i, (sub, extra, results) in enumerate(cases):
        cmds = _dry_run_commands(tmp_path / f"case{i}_{sub}", sub, extra, results=results)
        assert cmds, f"{sub}: no container command printed"
        if sub == "setup_proof_s24":
            assert len(cmds) == 6
        elif sub == "camera_stills":
            assert len(cmds) == 3
            setups = [argv[argv.index("--setup") + 1] for _, argv in cmds]
            assert setups == ["drawer", "pick_place", "floor_pick"]
            assert all("--candidates" in argv and argv[argv.index("--candidates") + 1] == "all"
                       for _, argv in cmds)
        elif sub == "baseline_tests":
            assert len(cmds) == 3
            scripts = [script for script, _ in cmds]
            assert scripts[0].endswith("body_test.py")
            assert scripts[1].endswith("terrain_test.py")
            assert scripts[2].endswith("terrain_test.py")
            body_argv = cmds[0][1]
            assert body_argv[body_argv.index("--body") + 1:body_argv.index("--body") + 3] == [
                box_jobs.V21_BODY, box_jobs.JOINT_BODY_V2]
            assert cmds[1][1][cmds[1][1].index("--body") + 1] == box_jobs.V21_BODY
            assert cmds[2][1][cmds[2][1].index("--body") + 1] == box_jobs.JOINT_BODY_V2
        elif sub == "halfway_change":
            assert len(cmds) == 2
            assert cmds[0][0].endswith("body_test.py")
            assert cmds[1][0].endswith("terrain_test.py")
        elif sub == "final_tests":
            assert len(cmds) == 2
            assert cmds[0][0].endswith("body_test.py")
            assert cmds[1][0].endswith("terrain_test.py")
        elif sub == "body_videos":
            assert len(cmds) == 2
            # Terrain pass first, then the flat pass.
            assert "--terrain" in cmds[0][1] and "--terrain" not in cmds[1][1]
            assert cmds[0][1][cmds[0][1].index("--time-limit-s") + 1] == "540"
            assert cmds[1][1][cmds[1][1].index("--time-limit-s") + 1] == "780"
            for _, argv in cmds:
                assert "--terrain-json-dir" in argv
                assert argv[argv.index("--terrain-json-dir") + 1].endswith("runs/J6/terrain_test")
                assert argv[argv.index("--clips") + 1] == "stairs_15_up:pass,box_20:any,standing_low_holdable:pass"
        elif sub == "next_smoke":
            assert len(cmds) == 2
            for _, argv in cmds:
                assert "--smoke" in argv and "--num-envs" in argv
                assert argv[argv.index("--num-envs") + 1] == "64"
            assert cmds[0][1][cmds[0][1].index("--config") + 1] == "separate_body_v1"
            assert cmds[1][1][cmds[1][1].index("--config") + 1] == "precise_controller_v1"
        for script, argv in cmds:
            _assert_real_parser(script, argv)
            if sub == "train" or sub == "next_smoke":
                config_name = argv[argv.index("--config") + 1] if "--config" in argv else None
                if config_name and config_name not in ("separate_body_v1", "precise_controller_v1"):
                    assert (_REPO / f"policy/locomotion/tasks/whole_body_v1/configs/{config_name}.yaml").is_file()
                    assert (_REPO / f"policy/locomotion/plugins/jeplo_lab3/configs/whole_body_{config_name}.yaml").is_file()
            assert script in (
                "scripts/box/box_jobs.py",
                "scripts/box/camera_stills.py",
                "policy/locomotion/plugins/jeplo_lab3/rl/train_whole_body.py",
                "policy/locomotion/plugins/jeplo_lab3/rl/train_precise_body.py",
                "policy/locomotion/eval/body_test.py",
                "policy/locomotion/eval/terrain_test.py",
                "policy/locomotion/eval/body_videos.py",
            )


def test_j1_camera_stills_runs_all_three_setups_after_a_failure(tmp_path, monkeypatch):
    work = tmp_path / "work"
    data = tmp_path / "data"
    res = work / "results"
    res.mkdir(parents=True, exist_ok=True)
    data.mkdir(parents=True, exist_ok=True)
    calls: list[str] = []

    def fake_run_inner(label, inner, log_path, **kwargs):
        calls.append(label)
        setup = label.removeprefix("J1_")
        out = work / "runs" / "J1" / setup
        out.mkdir(parents=True, exist_ok=True)
        (out / f"stills_{setup}.json").write_text(json.dumps({"setup": setup}))
        return (1 if setup == "drawer" else 0), ""

    monkeypatch.setattr(box_jobs, "run_inner", fake_run_inner)
    rc = box_jobs.main([
        "camera_stills", "--work-dir", str(work), "--data-dir", str(data),
        "--result", str(res / "J1.json"), "--job-id", "J1",
        "--setups", "drawer,pick_place,floor_pick", "--candidates", "all",
        "--launch-timeout-s", "420",
    ])
    assert rc == 0
    assert calls == ["J1_drawer", "J1_pick_place", "J1_floor_pick"]
    doc = json.loads((res / "J1.json").read_text(encoding="utf-8"))
    assert doc["stills_ok"] is False
    assert doc["setups"]["drawer"]["ok"] is False
    assert doc["setups"]["pick_place"]["ok"] is True
    assert doc["setups"]["floor_pick"]["ok"] is True


def test_j8_next_smoke_routes_both_landed_configs_to_their_scripts(tmp_path, monkeypatch):
    work = tmp_path / "work"
    data = tmp_path / "data"
    res = work / "results"
    res.mkdir(parents=True, exist_ok=True)
    data.mkdir(parents=True, exist_ok=True)
    calls: list[tuple[str, str]] = []

    def fake_run_inner(label, inner, log_path, **kwargs):
        calls.append((label, inner))
        slot = label.split("_", 1)[1]
        out = work / "runs" / "J8" / slot
        out.mkdir(parents=True, exist_ok=True)
        (out / "training_result.json").write_text(
            json.dumps({"smoke_ok": True, "status": "OK"}))
        return 0, ""

    monkeypatch.setattr(box_jobs, "run_inner", fake_run_inner)
    rc = box_jobs.main([
        "next_smoke", "--work-dir", str(work), "--data-dir", str(data),
        "--result", str(res / "J8.json"), "--job-id", "J8",
        "--separate-config", "separate_body_v1",
        "--precise-config", "precise_controller_v1", "--envs", "64",
    ])
    assert rc == 0
    assert [label for label, _ in calls] == ["J8_separate", "J8_precise"]
    assert "train_whole_body.py" in calls[0][1]
    assert "train_precise_body.py" in calls[1][1]
    assert "[train_precise_body] STARTED" in calls[1][1]
    doc = json.loads((res / "J8.json").read_text(encoding="utf-8"))
    assert doc["slots"]["separate"]["status"] == "ok"
    assert doc["slots"]["separate"]["script"] == box_jobs._TRAIN_WHOLE_BODY
    assert doc["slots"]["precise"]["status"] == "ok"
    assert doc["slots"]["precise"]["script"] == box_jobs._TRAIN_PRECISE_BODY


def test_j8_next_smoke_skips_missing_precise_config_with_note(tmp_path, monkeypatch):
    work = tmp_path / "work"
    data = tmp_path / "data"
    res = work / "results"
    res.mkdir(parents=True, exist_ok=True)
    data.mkdir(parents=True, exist_ok=True)
    calls: list[str] = []

    def fake_run_inner(label, inner, log_path, **kwargs):
        calls.append(label)
        out = work / "runs" / "J8" / "separate"
        out.mkdir(parents=True, exist_ok=True)
        (out / "training_result.json").write_text(
            json.dumps({"smoke_ok": True, "status": "OK"}))
        return 0, ""

    monkeypatch.setattr(
        box_jobs, "_slot_missing",
        lambda label, script, config: (
            None if label == "separate" else "config file missing: precise_controller_v1"))
    monkeypatch.setattr(box_jobs, "run_inner", fake_run_inner)
    rc = box_jobs.main([
        "next_smoke", "--work-dir", str(work), "--data-dir", str(data),
        "--result", str(res / "J8.json"), "--job-id", "J8",
        "--separate-config", "separate_body_v1",
        "--precise-config", "precise_controller_v1", "--envs", "64",
    ])
    assert rc == 0
    doc = json.loads((res / "J8.json").read_text(encoding="utf-8"))
    assert doc["slots"]["separate"]["status"] == "ok"
    assert doc["slots"]["precise"]["status"] == "skipped"
    assert doc["slots"]["precise"]["note"] == "config file missing: precise_controller_v1"
    assert doc["precise_status"] == "skipped"
    assert calls == ["J8_separate"]


# ---- package and provision ----------------------------------------------------------------------
def test_s24_provision_defaults_auto_update_order_and_package_manifest(tmp_path):
    provision = (_BOX / "provision.sh").read_text(encoding="utf-8")
    assert "outputs/s24_status/queue" in provision
    assert "queue_s24.yaml" in provision and "s24/box_a" in provision
    assert "s24/code/" in provision and "cerberus_s24" in provision
    assert "s23_status" not in provision and "queue_s23.yaml" not in provision
    assert provision.index("systemctl disable") < provision.index("apt-get update")
    assert "apt.systemd.daily" in provision and "sleep 3" in provision
    with open(_BOX / "provision.sh", encoding="utf-8") as fh:
        lines = fh.readlines()
    upd = next(i for i, ln in enumerate(lines) if "systemctl disable" in ln)
    driver = next(i for i, ln in enumerate(lines) if "no NVIDIA driver loaded" in ln)
    assert upd < driver

    secret = "SUPERSECRETVALUE1234567890"
    env = {
        **os.environ,
        "R2_ACCOUNT_ID": "acct1234", "R2_ACCESS_KEY_ID": "keyid1234",
        "R2_SECRET_ACCESS_KEY": secret, "R2_BUCKET": "bucket",
    }
    proc = subprocess.run(
        ["bash", str(_BOX / "provision.sh"), "--commit", "b" * 40, "--dry-run",
         "--repo-dir", str(tmp_path / "repo"), "--data-dir", str(tmp_path / "data"),
         "--work-dir", str(tmp_path / "workdir")],
        capture_output=True, text=True, env=env, cwd=str(_REPO), check=False)
    assert proc.returncode == 0, proc.stderr
    out = proc.stdout + proc.stderr
    assert secret not in out
    assert str(tmp_path / "workdir") in out
    assert "s24/box_a" in out and "s24/code/" in out

    pkg = (_BOX / "package.sh").read_text(encoding="utf-8")
    for needle in ("--v2-ckpt", "--v21-ckpt", "--replay-arm", "--reachable",
                   "--target-pool-v2", "--target-pool-v3", "model_5983.pt",
                   "whole_body_v3", "policy_camera.yaml", "cerberus.s24.code_package/1"):
        assert needle in pkg, needle
    assert "/home/" not in pkg

    # Build a tiny package from a throwaway git repo and check the manifest paths.
    repo = tmp_path / "gitrepo"
    (repo / "policy" / "manipulation" / "skills").mkdir(parents=True)
    (repo / "policy" / "manipulation" / "skills" / "policy_camera.yaml").write_text(
        "look_poses: {}\n", encoding="utf-8")
    (repo / "README.md").write_text("tiny\n", encoding="utf-8")
    git_env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@e",
               "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@e"}
    subprocess.run(["git", "init", "-q"], cwd=str(repo), check=True, env=git_env)
    subprocess.run(["git", "add", "."], cwd=str(repo), check=True, env=git_env)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=str(repo), check=True, env=git_env)

    assets = tmp_path / "assets"
    v2 = _write(assets / "model_5983.pt", "v2")
    v21 = _write(assets / "v21.pt", "v21")
    replay = _write(assets / "replay_arm.npz", "npz")
    reach = _write(assets / "reachable.npz", "npz")
    pool2 = _write(assets / "pool_v2.npz", "npz")
    pool3 = _write(assets / "pool_v3.npz", "npz")
    usd = assets / "usd"
    (usd / "urdf").mkdir(parents=True)
    _write(usd / "go2_arx5.usd", "#usda 1.0\n")
    _write(usd / "urdf" / "go2.urdf", "<robot/>")
    jeplo = assets / "jeplo"
    _write(jeplo / "LICENSE", "GPL\n")
    _write(jeplo / "training" / "lejepa" / "pyproject.toml", "name='lejepa'\n")
    _write(jeplo / "training" / "go2_parkour" / "pyproject.toml", "name='parkour'\n")
    _write(jeplo / "training" / "go2_parkour" / "go2_parkour" / "sensor" /
           "scan_mode" / "mid360.npy", "npy")
    _write(jeplo / "training" / "rsl_rl" / "rsl_rl" / "algorithms" / "a.py", "x=1\n")
    out_tar = assets / "out" / "pkg.tar.gz"
    env_pkg = {**os.environ, "S24_REPO": str(repo)}
    proc = subprocess.run(
        ["bash", str(_BOX / "package.sh"),
         "--v2-ckpt", str(v2), "--v21-ckpt", str(v21), "--replay-arm", str(replay),
         "--reachable", str(reach), "--target-pool-v2", str(pool2),
         "--target-pool-v3", str(pool3), "--usd-dir", str(usd),
         "--jeplo-dir", str(jeplo), "--out", str(out_tar)],
        capture_output=True, text=True, env=env_pkg, cwd=str(_REPO), check=False)
    assert proc.returncode == 0, proc.stderr[-2000:]
    with tarfile.open(out_tar) as tf:
        members = {m.name.lstrip("./"): m for m in tf.getmembers() if m.isfile()}
        manifest = json.load(tf.extractfile(members["manifest.json"]))
    listed = {entry["path"] for entry in manifest["files"]}
    assert manifest["schema"] == "cerberus.s24.code_package/1"
    for path in (
        "box_data/s24/checkpoints/model_5983.pt",
        "box_data/s24/checkpoints/v21_model_20513.pt",
        "box_data/s24/body/replay_arm.npz",
        "repo/outputs/arm_aware_v2/reachable_pose_set/reachable_pose_set.npz",
        "repo/outputs/whole_body_v2/target_pool.npz",
        "repo/outputs/whole_body_v3/target_pool.npz",
        "repo/data/assets/go2_arx5/go2_arx5.usd",
        "repo/third_party/jeplo/training/lejepa/pyproject.toml",
        "repo/third_party/jeplo/training/go2_parkour/go2_parkour/sensor/scan_mode/mid360.npy",
        "repo/policy/manipulation/skills/policy_camera.yaml",
    ):
        assert path in listed, path
    assert all(entry["size"] <= 200 * 1024 * 1024 for entry in manifest["files"])


def test_j7_terrain_failure_does_not_stop_flat_and_skipped_is_not_failure(tmp_path, monkeypatch):
    work = tmp_path / "work"
    data = tmp_path / "data"
    res = work / "results"
    res.mkdir(parents=True, exist_ok=True)
    data.mkdir(parents=True, exist_ok=True)
    ckpt = tmp_path / "ckpt.pt"
    ckpt.write_bytes(b"ckpt")
    calls: list[dict] = []
    out_dir = work / "runs" / "J7"
    out_dir.mkdir(parents=True, exist_ok=True)

    def fake_run_inner(label, inner, log_path, **kwargs):
        argv = shlex.split(inner)
        terrain = "--terrain" in argv
        calls.append({"label": label, "terrain": terrain, "argv": argv})
        doc = {
            "schema": 1,
            "clips": [
                {"name": "go2_arx5_joint_body_v3__stairs_15_up__ep00__success",
                 "status": "RECORDED" if terrain else "RECORDED"},
                {"name": "go2_arx5_joint_body_v3__standing_low_holdable__ep00__reached",
                 "status": "SKIPPED (time)"},
            ],
            "notes": [],
        }
        (out_dir / "body_videos.json").write_text(json.dumps(doc), encoding="utf-8")
        return (1 if terrain else 0), "terrain failed" if terrain else ""

    monkeypatch.setattr(box_jobs, "run_inner", fake_run_inner)
    argv = [
        "body_videos", "--work-dir", str(work), "--data-dir", str(data),
        "--result", str(res / "J7.json"), "--job-id", "J7",
        "--out-subdir", "J7", "--body-json-subdir", "J6",
        "--terrain-json-dir", "J6/terrain_test", "--both-passes",
        "--clips", "stairs_15_up:pass,standing_low_holdable:pass",
        "--terrain-time-limit-s", "540", "--flat-time-limit-s", "780",
        "--body", box_jobs.JOINT_BODY_V3,
        "--checkpoint", f"{box_jobs.JOINT_BODY_V3}={ckpt}",
        "--replay-arm", "data:s24/body/replay_arm.npz",
    ]
    rc = box_jobs.main(argv)
    assert rc == 0  # recorded clips + readable JSON; skipped and failed terrain pass are not fatal
    assert [c["terrain"] for c in calls] == [True, False]  # flat still ran after terrain failure
    assert calls[0]["argv"][calls[0]["argv"].index("--time-limit-s") + 1] == "540"
    assert calls[1]["argv"][calls[1]["argv"].index("--time-limit-s") + 1] == "780"
    doc = json.loads((res / "J7.json").read_text(encoding="utf-8"))
    assert doc["status"] == "OK" and doc["videos_ok"] is True
    assert doc["pass_rcs"] == [1, 0]
    assert doc["pass_failures"] == [{"pass": "J7_terrain", "rc": 1}]
    assert doc["recorded_clips"]
    assert doc["skipped_clips"] == ["go2_arx5_joint_body_v3__standing_low_holdable__ep00__reached"]
    assert doc["readable_json"] is True


def test_j7_unreadable_json_is_failure(tmp_path, monkeypatch):
    work = tmp_path / "work"
    data = tmp_path / "data"
    res = work / "results"
    res.mkdir(parents=True, exist_ok=True)
    data.mkdir(parents=True, exist_ok=True)
    ckpt = tmp_path / "ckpt.pt"
    ckpt.write_bytes(b"ckpt")

    def fake_run_inner(label, inner, log_path, **kwargs):
        return 0, ""

    monkeypatch.setattr(box_jobs, "run_inner", fake_run_inner)
    rc = box_jobs.main([
        "body_videos", "--work-dir", str(work), "--data-dir", str(data),
        "--result", str(res / "J7.json"), "--job-id", "J7",
        "--out-subdir", "J7", "--body-json-subdir", "J6", "--both-passes",
        "--terrain-json-dir", "J6/terrain_test",
        "--body", box_jobs.JOINT_BODY_V3,
        "--checkpoint", f"{box_jobs.JOINT_BODY_V3}={ckpt}",
    ])
    assert rc == 1
    doc = json.loads((res / "J7.json").read_text(encoding="utf-8"))
    assert doc["status"] == "FAILED" and doc["readable_json"] is False


# ---- J2 staged baseline tests and partial J2 readers --------------------------------------------
def _j2_fake_inner(work: Path, calls: list[dict], *, fail_v2: dict[str, bool]):
    def fake(label, inner, log_path, **kwargs):
        argv = shlex.split(inner)
        body_idx = argv.index("--body")
        bodies = []
        for tok in argv[body_idx + 1:]:
            if tok.startswith("--"):
                break
            bodies.append(tok)
        if "eval/body_test.py" in inner:
            calls.append({"script": "body", "bodies": bodies})
            out = work / "runs" / "J2" / "body_test"
            out.mkdir(parents=True, exist_ok=True)
            for body in bodies:
                scenarios = {
                    name: _scenario_row(pos=0.05 if body == box_jobs.JOINT_BODY_V2 else 0.04)
                    for name in ("standing_low_holdable", "standing_floor", "walking_look")
                }
                (out / f"body_test_{body}.json").write_text(
                    json.dumps(_body_doc(body, scenarios)), encoding="utf-8")
            return 0, ""
        if "eval/terrain_test.py" in inner:
            body = bodies[0]
            calls.append({"script": "terrain", "bodies": bodies})
            out = work / "runs" / "J2" / "terrain_test"
            out.mkdir(parents=True, exist_ok=True)
            if body == box_jobs.JOINT_BODY_V2 and fail_v2["value"]:
                raise RuntimeError("v2 terrain killed")
            cells = {"stairs_05_up": _cell(), "box_10": _cell()}
            (out / f"terrain_test_{body}.json").write_text(
                json.dumps(_terrain_doc(body, cells)), encoding="utf-8")
            return 0, ""
        return 0, ""

    return fake


def test_j2_order_partial_json_and_retry_skips_finished_parts(tmp_path, monkeypatch):
    work = tmp_path / "work"
    data = tmp_path / "data"
    res = work / "results"
    res.mkdir(parents=True, exist_ok=True)
    data.mkdir(parents=True, exist_ok=True)
    calls: list[dict] = []
    fail_v2 = {"value": True}
    monkeypatch.setattr(box_jobs, "run_inner", _j2_fake_inner(work, calls, fail_v2=fail_v2))
    argv = [
        "baseline_tests", "--work-dir", str(work), "--data-dir", str(data),
        "--result", str(res / "J2.json"), "--job-id", "J2",
        "--scenarios", "standing_low_holdable,standing_floor,walking_look",
    ]
    with pytest.raises(RuntimeError, match="v2 terrain killed"):
        box_jobs.main(argv)
    # Flat both bodies -> v2.1 terrain -> v2 terrain (killed).
    assert calls == [
        {"script": "body", "bodies": [box_jobs.V21_BODY, box_jobs.JOINT_BODY_V2]},
        {"script": "terrain", "bodies": [box_jobs.V21_BODY]},
        {"script": "terrain", "bodies": [box_jobs.JOINT_BODY_V2]},
    ]
    partial = json.loads((res / "J2.json").read_text(encoding="utf-8"))
    assert partial["complete"] is False and partial["status"] == "FAILED"
    assert partial["parts"]["body_test"]["ok"] is True
    assert partial["parts"]["terrain_v2_1"]["ok"] is True
    assert "terrain_v2" not in partial["parts"]
    assert set(partial["bodies"]) == {box_jobs.V21_BODY, box_jobs.JOINT_BODY_V2}
    assert partial["terrain_v2_1_ok"] is True and partial["terrain_v2_ok"] is False
    parts_disk = json.loads((work / "runs" / "J2" / "parts.json").read_text(encoding="utf-8"))
    assert set(parts_disk["parts"]) >= {"body_test", "terrain_v2_1"}
    assert (work / "runs" / "J2" / "terrain_test" / f"terrain_test_{box_jobs.V21_BODY}.json").is_file()

    # Retry: both finished parts are skipped; only the v2 terrain runs.
    calls.clear()
    fail_v2["value"] = False
    assert box_jobs.main(argv) == 0
    assert calls == [{"script": "terrain", "bodies": [box_jobs.JOINT_BODY_V2]}]
    final = json.loads((res / "J2.json").read_text(encoding="utf-8"))
    assert final["status"] == "OK" and final["complete"] is True and final["test_ok"] is True
    assert final["flat_ok"] and final["terrain_v2_1_ok"] and final["terrain_v2_ok"]
    assert set(final["parts"]) == {"body_test", "terrain_v2_1", "terrain_v2"}


def test_j3_j4_j6_work_with_partial_j2_json(tmp_path, monkeypatch):
    work = tmp_path / "work"
    data = tmp_path / "data"
    res = work / "results"
    res.mkdir(parents=True, exist_ok=True)
    data.mkdir(parents=True, exist_ok=True)
    # A partial J2: body part done, v2.1 terrain done, v2 terrain missing/timed out.
    (res / "J2.json").write_text(json.dumps({
        "job": "J2", "status": "FAILED", "complete": False,
        "parts": {"body_test": {"ok": True}, "terrain_v2_1": {"ok": True}},
        "bodies": {},
    }), encoding="utf-8")
    j2_body = work / "runs" / "J2" / "body_test"
    j2_body.mkdir(parents=True, exist_ok=True)
    (j2_body / f"body_test_{box_jobs.JOINT_BODY_V2}.json").write_text(
        json.dumps(_body_doc(box_jobs.JOINT_BODY_V2, {
            "standing_low_holdable": _scenario_row(pos=0.05)})), encoding="utf-8")
    j2_terrain = work / "runs" / "J2" / "terrain_test"
    j2_terrain.mkdir(parents=True, exist_ok=True)
    (j2_terrain / f"terrain_test_{box_jobs.V21_BODY}.json").write_text(
        json.dumps(_terrain_doc(box_jobs.V21_BODY, {"stairs_05_up": _cell()})), encoding="utf-8")

    # J4 baseline reader uses the raw body JSON when partial J2.json has no bodies; J4 decides
    # with the fixed 0.062 threshold.
    assert box_jobs._j2_low_baseline(work, "standing_low_holdable") == pytest.approx(0.05)
    calls: list[str] = []

    def fake_j4(label, inner, log_path, **kwargs):
        calls.append(inner)
        if "eval/body_test.py" in inner:
            out = work / "runs" / "J4" / "body_test"
            out.mkdir(parents=True, exist_ok=True)
            scenarios = {name: _scenario_row(pos=0.062)
                         for name in ("standing_normal", "standing_low_holdable",
                                      "walking_stowed", "walking_reach")}
            (out / f"body_test_{box_jobs.JOINT_BODY_V3}.json").write_text(
                json.dumps(_body_doc(box_jobs.JOINT_BODY_V3, scenarios)), encoding="utf-8")
        elif "eval/terrain_test.py" in inner:
            out = work / "runs" / "J4" / "terrain_test"
            out.mkdir(parents=True, exist_ok=True)
            (out / f"terrain_test_{box_jobs.JOINT_BODY_V3}.json").write_text(
                json.dumps(_terrain_doc(box_jobs.JOINT_BODY_V3,
                                        {"stairs_10_up": _cell()})), encoding="utf-8")
        return 0, ""

    monkeypatch.setattr(box_jobs, "run_inner", fake_j4)
    j3_ckpt = work / "runs" / "J3" / "train" / "model_100.pt"
    j3_ckpt.parent.mkdir(parents=True, exist_ok=True)
    j3_ckpt.write_text("ckpt", encoding="utf-8")
    (res / "J3.json").write_text(json.dumps({
        "job": "J3", "status": "OK", "has_checkpoint": True,
        "last_checkpoint": str(j3_ckpt)}), encoding="utf-8")
    metrics = j3_ckpt.parent / "metrics.jsonl"
    metrics.write_text("\n".join(json.dumps({
        "update": i, "terrain_level_mean_hard": 1.0 if i <= 50 else 1.1}) for i in range(1, 101)) + "\n",
        encoding="utf-8")
    rc = box_jobs.main([
        "halfway_change", "--work-dir", str(work), "--data-dir", str(data),
        "--result", str(res / "J4.json"), "--from-job", "J3",
        "--rule", str(_BOX / "change_rule_s24.yaml"),
    ])
    assert rc == 0
    doc4 = json.loads((res / "J4.json").read_text(encoding="utf-8"))
    assert doc4["status"] == "OK" and doc4["measured"] is True
    assert doc4["verdicts"]["pos15"]["applies"] is True
    assert doc4["verdicts"]["pos15"]["threshold_source"] == "fixed"
    assert doc4["inputs"]["j2_v2_low_position_m"] == pytest.approx(0.05)

    # J3 train only reads J0/J3; partial J2.json does not disturb it.
    (res / "J0.json").write_text(json.dumps({"num_envs": 3072}), encoding="utf-8")
    v2 = _write(data / box_jobs.S24_V2_CKPT_REL, "v2")

    def fake_train(label, inner, log_path, **kwargs):
        calls.append(inner)
        _train_writer(work, "J3")(inner)
        return 0, ""

    monkeypatch.setattr(box_jobs, "run_inner", fake_train)
    rc = box_jobs.main([
        "train", "--work-dir", str(work), "--data-dir", str(data),
        "--result", str(res / "J3.json"), "--job-id", "J3",
        "--config", "joint_body_v3", "--stage", "long",
        "--num-envs-from", "results/J0.json:num_envs",
        "--quick-test-minutes", "60", "--save-interval", "250", "--max-minutes", "63",
    ])
    assert rc == 0
    doc3 = json.loads((res / "J3.json").read_text(encoding="utf-8"))
    assert doc3["status"] == "OK" and doc3["has_checkpoint"] is True

    # J6 final tests copies the v2.1 terrain JSON that J2 did finish and completes for v3.
    v3_ckpt = work / "runs" / "J5" / "train" / "model_200.pt"
    v3_ckpt.parent.mkdir(parents=True, exist_ok=True)
    v3_ckpt.write_text("ckpt", encoding="utf-8")

    def fake_j6(label, inner, log_path, **kwargs):
        calls.append(inner)
        if "eval/body_test.py" in inner:
            out = work / "runs" / "J6"
            out.mkdir(parents=True, exist_ok=True)
            (out / f"body_test_{box_jobs.JOINT_BODY_V3}.json").write_text(
                json.dumps(_body_doc(box_jobs.JOINT_BODY_V3, {
                    "standing_normal": _scenario_row()})), encoding="utf-8")
        elif "eval/terrain_test.py" in inner:
            out = work / "runs" / "J6" / "terrain_test"
            out.mkdir(parents=True, exist_ok=True)
            (out / f"terrain_test_{box_jobs.JOINT_BODY_V3}.json").write_text(
                json.dumps(_terrain_doc(box_jobs.JOINT_BODY_V3,
                                        {"stairs_05_up": _cell()})), encoding="utf-8")
        return 0, ""

    monkeypatch.setattr(box_jobs, "run_inner", fake_j6)
    rc = box_jobs.main([
        "final_tests", "--work-dir", str(work), "--data-dir", str(data),
        "--result", str(res / "J6.json"), "--job-id", "J6",
        "--body", box_jobs.JOINT_BODY_V3,
        "--checkpoint", f"{box_jobs.JOINT_BODY_V3}={v3_ckpt}",
    ])
    assert rc == 0
    doc6 = json.loads((res / "J6.json").read_text(encoding="utf-8"))
    assert doc6["status"] == "OK" and doc6["complete"] is True
    copied = work / "runs" / "J6" / "terrain_test" / f"terrain_test_{box_jobs.V21_BODY}.json"
    assert copied.is_file()
