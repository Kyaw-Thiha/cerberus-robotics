"""CPU plan/dry-run tests for scripts/box_g/il_phase.py (no simulator, no dataset files)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[3]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from scripts.box_g import il_phase as il


def test_g1_commands_cover_both_variants_and_checks(tmp_path):
    data = tmp_path / "data"
    work = tmp_path / "work"
    cmds = il.build_g1_commands(data, work)
    assert len(cmds) == 4
    joined = [" ".join(c) for c in cmds]
    assert any("--obs-variant vision" in s and "convert_pick_place_vision.py" in s for s in joined)
    assert any("--obs-variant privileged" in s and "convert_pick_place_vision.py" in s for s in joined)
    assert sum("dataset_check.py" in s for s in joined) == 2
    assert any("pick_place_scripted_vision" in s and "dataset_check.py" in s for s in joined)
    assert any("pick_place_scripted_privileged" in s and "dataset_check.py" in s for s in joined)
    assert il.dataset_root(data, "vision").name == "pick_place_scripted_vision"
    assert il.hdf5_path(data).name == "pick_place_scripted.hdf5"


def test_train_commands_use_configs_and_kit_retry_eval(tmp_path):
    data = tmp_path / "data"
    train_out = tmp_path / "train" / "j1_act_vision"
    j1 = il.build_train_command(il.J1_CONFIG, data, train_out, steps=80000, save_freq=10000)
    s1 = " ".join(j1)
    assert "lerobot.scripts.lerobot_train" in s1
    assert "--policy.type=act" in s1
    assert "--steps=80000" in s1
    assert "--save_freq=10000" in s1
    assert "--policy.chunk_size=40" in s1
    assert "--policy.n_action_steps=40" in s1
    assert "--dataset.episodes=[0,1,2" in s1
    assert "--dataset.video_backend=pyav" in s1
    assert "--trackio.enable=false" in s1
    assert "pick_place_scripted_vision" in s1
    j2 = il.build_train_command(il.J2_CONFIG, data, tmp_path / "train" / "j2", steps=80000, save_freq=10000)
    s2 = " ".join(j2)
    assert "--policy.type=act" in s2 and "pick_place_scripted_privileged" in s2

    ev = il.build_eval_command(
        dataset=il.dataset_root(data, "vision"), obs_variant="vision",
        output_dir=tmp_path / "eval", cell_id="j1_final", episodes=50, policy="learned",
        checkpoint=tmp_path / "ckpt", algo="act", n_demos=100, steps=80000,
    )
    evs = " ".join(ev)
    assert "scripts/host/kit_retry.sh" in evs
    assert "--episodes 50" in evs and "--seed-base 1000" in evs
    assert "--policy learned" in evs and "--checkpoint" in evs
    assert "--max-episode-steps 600" in evs


def test_il_phase_dry_runs(tmp_path, capsys):
    data = tmp_path / "data"
    work = tmp_path / "work"
    assert il.main(["g1", "--data-dir", str(data), "--work-dir", str(work), "--dry-run"]) == 0
    out1 = capsys.readouterr().out
    assert "convert_pick_place_vision.py" in out1 and "dataset_check.py" in out1
    assert il.main(["smoke", "--data-dir", str(data), "--work-dir", str(work),
                    "--steps", "200", "--dry-run"]) == 0
    assert "lerobot_train" in capsys.readouterr().out
    assert il.main(["train", "--variant", "j1", "--data-dir", str(data), "--work-dir", str(work),
                    "--steps", "100000", "--dry-run"]) == 0
    out_train = capsys.readouterr().out
    assert "online eval at 30000 steps" in out_train and "online eval at 60000 steps" in out_train
    assert il.main(["g5", "--data-dir", str(data), "--work-dir", str(work),
                    "--steps", "100000", "--dry-run"]) == 0
    out_g5 = capsys.readouterr().out
    assert "scripted_expert" in out_g5 and "j2_act_privileged" in out_g5


def test_plan_steps_decision(tmp_path, capsys):
    smoke = tmp_path / "smoke.json"
    smoke.write_text(json.dumps({"steps_per_second": 4.0}))
    rc = il.main(["plan-steps", "--work-dir", str(tmp_path), "--smoke-json", str(smoke)])
    assert rc == 0
    decision = json.loads((tmp_path / "step_decision.json").read_text())
    assert decision["steps"] == 50400 and decision["deviation"] is True
    smoke.write_text(json.dumps({"steps_per_second": 25.0}))
    assert il.main(["plan-steps", "--work-dir", str(tmp_path), "--smoke-json", str(smoke)]) == 0
    assert json.loads((tmp_path / "step_decision.json").read_text())["steps"] == 100000
    # explicit override is always logged as a deviation
    assert il.main(["plan-steps", "--work-dir", str(tmp_path), "--smoke-json", str(smoke),
                    "--steps", "60000"]) == 0
    d = json.loads((tmp_path / "step_decision.json").read_text())
    assert d["steps"] == 60000 and d["deviation"] is True


def test_run_treats_traceback_with_rc0_as_failure(tmp_path, capsys):
    log = tmp_path / "sub.log"
    log.write_text("Traceback (most recent call last):\nold failure\n")
    # Old traceback in the log must not poison a later successful command.
    assert il._run([sys.executable, "-c", "print('fine')"], log) == 0
    rc = il._run(
        [sys.executable, "-c", "print('Traceback (most recent call last):'); print('boom')"], log
    )
    assert rc == 1
    assert "traceback detected" in capsys.readouterr().err
