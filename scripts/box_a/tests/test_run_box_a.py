"""CPU tests for the Box A orchestrator (bash -n + dry-run plan; nothing is executed)."""

from __future__ import annotations

import subprocess
from pathlib import Path

_SCRIPT = Path(__file__).resolve().parents[1] / "run_box_a.sh"
_REPO = Path(__file__).resolve().parents[3]


def test_bash_syntax():
    proc = subprocess.run(["bash", "-n", str(_SCRIPT)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_dry_run_prints_plan_without_executing():
    proc = subprocess.run(
        ["bash", str(_SCRIPT), "--dry-run"],
        cwd=_REPO,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    out = proc.stdout
    for step in range(1, 8):
        assert f"[dry-run] step {step}:" in out
    assert "r2_transfer.py upload" in out
    assert "kit_retry" in out and "vm_container" in out
    assert "frozen_policy_in_skill_env.py" in out
    assert "box_b_projection.py" in out


def test_unknown_argument_is_rejected():
    proc = subprocess.run(
        ["bash", str(_SCRIPT), "--bogus"],
        cwd=_REPO,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 2


def test_script_uses_retry_wrapper_and_env_only_r2_helper():
    text = _SCRIPT.read_text(encoding="utf-8")
    assert "scripts/host/kit_retry.sh" in text
    assert "scripts/host/vm_container.sh" in text
    assert "scripts/box_a/r2_transfer.py" in text
    assert "outputs/s18_status/box_a" in text
    # The orchestrator itself must not print R2 variables.
    for secret_name in ("R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY", "R2_ACCOUNT_ID"):
        assert f"echo ${secret_name}" not in text
        assert f"echo \"${secret_name}\"" not in text


def test_orchestrator_fixes_static():
    text = _SCRIPT.read_text(encoding="utf-8")
    # B5/B7/B8: interpreter + marker + export flag
    assert '/workspace/isaaclab/isaaclab.sh -p' in text
    assert '[frozen-skill] stage=register_and_cfg' in text
    assert '--output-dir outputs/s18_status/box_a/untrained_v2_onnx' in text
    # B9: no doubled _usd scene suffix
    assert '${SCENE_ID}_usd' not in text
    # B10/S8: flat/documented warm-start checkpoint keys and iteration semantics
    assert 'ckpt_model_16199.pt' in text and 's12/b/jeplo/ckpt_model_16199.pt' in text
    assert 's12/b/jeplo/checkpoints' in text  # only as a second documented key in the tried list
    # S4/S5/S6: nested timeout, exit status from step rc, launch_probe not double-wrapped
    assert 'timeout --kill-after=30s ${timeout_s}s' in text
    assert 'exit "$(( FAILS > 0 ? 1 : 0 ))"' in text
    assert 'container_exec "$logf" 1500 "python3 scripts/host/launch_probe.py' in text
    assert 'launch_probe.py' in text and 'kit_retry.sh -- /workspace/isaaclab/isaaclab.sh -p policy' not in text.split('step1()')[1].split('step2()')[0]
    # step7 treats a failed warm-start check / scratch route as non-passing
    assert 'requires approval' in text or 'needs_approval' in text


def test_item3_wiring_static():
    text = _SCRIPT.read_text(encoding="utf-8")
    assert "step6_reachable_pose_set.npz" in text
    assert "contact_check" in text and "RUN" in text
    assert "make_phase0_baseline.py" in text


def test_steps_3b_3c_wired_static():
    text = _SCRIPT.read_text(encoding="utf-8")
    assert "smoke_arm_aware.py" in text
    assert "$smoke --task $task --num-envs $nenv" in text
    assert "$smoke --headless" not in text
    assert "ArmAware-v2-JointTargets" in text and "--num-envs $nenv" in text and "|256|" in text
    assert "check_env_sanity.py" in text
    assert "step3b_env_overhead.json" in text
    assert "--env-overhead-json" in text


_MARKER = "declare -a STEPS"


def _load_orchestrator(tmp_path):
    """Extract the script up to the main loop so functions can be sourced with stubs."""
    prefix = _SCRIPT.read_text(encoding="utf-8")
    prefix = prefix[: prefix.index(_MARKER)]
    dest = tmp_path / "scripts/box_a/run_box_a.sh"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(prefix, encoding="utf-8")
    return dest


def test_step_order_generates_pose_set_before_arm_aware_smoke():
    text = _SCRIPT.read_text(encoding="utf-8")
    assert "declare -a STEPS=(1 2 3 6 3b 3c 4 5 7)" in text
    proc = subprocess.run(["bash", str(_SCRIPT), "--dry-run"], cwd=_REPO, capture_output=True, text=True, check=False)
    assert proc.returncode == 0
    order = []
    for line in proc.stdout.splitlines():
        if line.startswith("[dry-run] step "):
            order.append(line.split()[2].rstrip(":"))
    assert order == ["1", "2", "3", "6", "3b", "3c", "4", "5", "7"], order
    runbook = (_REPO / "docs/jeplo_box_runbook.md").read_text(encoding="utf-8")
    assert runbook.index("### Step 6 —") < runbook.index("### Step 3b —")
    assert "1, 2, 3, 6, 3b, 3c, 4, 5, 7" in runbook


def test_step3b_preflight_fails_before_kit_when_npz_missing(tmp_path):
    script = _load_orchestrator(tmp_path)
    smoke = tmp_path / "policy/locomotion/plugins/jeplo_lab3/env/smoke_arm_aware.py"
    smoke.parent.mkdir(parents=True, exist_ok=True)
    smoke.write_text("# stub\n", encoding="utf-8")
    calls = tmp_path / "calls.txt"
    cmd = (
        f'source "{script}"; '
        f'container_run() {{ echo CALLED >> "{calls}"; return 0; }}; '
        'step3b; echo RC=$?'
    )
    proc = subprocess.run(["bash", "-c", cmd], cwd=tmp_path, capture_output=True, text=True, check=False)
    assert "RC=1" in proc.stdout, proc.stdout + proc.stderr
    assert not calls.exists()
    log = (tmp_path / "outputs/s18_status/box_a/step3b_env_smoke.log").read_text(encoding="utf-8")
    assert "preflight FAILED" in log and "step 6" in log
    import json

    result = json.loads((tmp_path / "outputs/s18_status/box_a/step3b_env_smoke.json").read_text())
    assert result["status"] == "failed" and result["ok"] is False


def test_step3b_per_task_timeboxes_sum_and_failure_does_not_skip_others(tmp_path):
    script = _load_orchestrator(tmp_path)
    smoke = tmp_path / "policy/locomotion/plugins/jeplo_lab3/env/smoke_arm_aware.py"
    smoke.parent.mkdir(parents=True, exist_ok=True)
    smoke.write_text("# stub\n", encoding="utf-8")
    npz = tmp_path / "outputs/arm_aware_v2/reachable_pose_set/reachable_pose_set.npz"
    npz.parent.mkdir(parents=True, exist_ok=True)
    npz.write_bytes(b"npz")
    calls = tmp_path / "calls.txt"
    cmd = (
        f'source "{script}"; '
        'container_run() { echo "$2 :: $4" >> "' + str(calls) + '"; '
        '  case "$4" in *JointTargets*) return 7 ;; esac; return 0; }; '
        'step3b; echo RC=$?'
    )
    proc = subprocess.run(["bash", "-c", cmd], cwd=tmp_path, capture_output=True, text=True, check=False)
    assert "RC=1" in proc.stdout, proc.stdout + proc.stderr
    lines = calls.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 4, lines
    timeouts = [int(line.split(" :: ")[0]) for line in lines]
    assert timeouts == [300, 300, 300, 900]
    assert sum(timeouts) <= 1800
    joined = "\n".join(lines)
    for task in (
        "Isaac-Go2-Arx5-JeploLab3-v1",
        "Isaac-Go2-Arx5-JeploLab3-ArmAware-v2",
        "Isaac-Go2-Arx5-JeploLab3-ArmAware-v2-JointTargets",
    ):
        assert task in joined
    assert "--num-envs 256" in joined
    log = (tmp_path / "outputs/s18_status/box_a/step3b_env_smoke.log").read_text(encoding="utf-8")
    assert "continuing with remaining tasks" in log


def test_sf4_stack_probe_and_phase0_baseline_recorded_in_steps():
    proc = subprocess.run(["bash", str(_SCRIPT), "--dry-run"], cwd=_REPO, capture_output=True, text=True, check=False)
    assert proc.returncode == 0
    assert "env_report.py" in proc.stdout and "stack_probe.json" in proc.stdout
    text = _SCRIPT.read_text(encoding="utf-8")
    assert 'write_result 1 stack_probe' in text
    step7 = text.split("step7()", 1)[1]
    assert "make_phase0_baseline.py" in step7
    assert "phase0_baseline.json" in step7


def test_step7_fails_when_phase0_baseline_generation_fails(tmp_path):
    script = _load_orchestrator(tmp_path)
    cmd = f'''
source "{script}"
upload_as() {{ return 0; }}
container_exec() {{
  local logfile="$1"; : > "$logfile"
  printf '{{"loads": true}}\\n' > "$OUT_DIR/step7_warm_start_check.json"
  return 0
}}
python3() {{
  case "$*" in
    *make_phase0_baseline.py*) echo "baseline boom" >&2; return 1 ;;
    *box_b_projection.py*) printf '{{"decision": {{"route": "warm_start"}}}}\\n' > "$OUT_DIR/step7_box_b_projection.json"; printf '# md\\n' > "$OUT_DIR/step7_box_b_projection.md"; return 0 ;;
    *) command python3 "$@" ;;
  esac
}}
step7; echo RC=$?
'''
    proc = subprocess.run(["bash", "-c", cmd], cwd=tmp_path, capture_output=True, text=True, check=False)
    assert "RC=1" in proc.stdout, proc.stdout + proc.stderr
    import json

    result = json.loads((tmp_path / "outputs/s18_status/box_a/step7_projection_result.json").read_text())
    assert result["status"] == "failed" and result["ok"] is False
    log = (tmp_path / "outputs/s18_status/box_a/step7_projection.log").read_text(encoding="utf-8")
    assert "phase0 baseline generation/upload failed" in log


def test_container_exec_traceback_guard_checks_only_new_log_bytes(tmp_path):
    script = _load_orchestrator(tmp_path)
    fake_vc = tmp_path / "scripts/host/vm_container.sh"
    fake_vc.parent.mkdir(parents=True, exist_ok=True)
    fake_vc.write_text(
        "#!/usr/bin/env bash\n"
        'case "$1" in\n'
        '  *MODE_TRACEBACK*) echo "Traceback (most recent call last)"; echo "benign"; exit 0 ;;\n'
        '  *MODE_CLEAN*) echo "clean output"; exit 0 ;;\n'
        '  *MODE_FAIL*) echo "Traceback (most recent call last)"; exit 1 ;;\n'
        "esac\n"
        "exit 0\n",
        encoding="utf-8",
    )
    logf = tmp_path / "step.log"
    logf.write_text("", encoding="utf-8")
    cmd = f'''
source "{script}"
container_exec "{logf}" 5 "MODE_TRACEBACK"; echo RC1=$?
container_exec "{logf}" 5 "MODE_CLEAN"; echo RC2=$?
container_exec "{logf}" 5 "MODE_FAIL"; echo RC3=$?
'''
    proc = subprocess.run(["bash", "-c", cmd], cwd=tmp_path, capture_output=True, text=True, check=False)
    assert "RC1=1" in proc.stdout, proc.stdout + proc.stderr
    assert "RC2=0" in proc.stdout, proc.stdout + proc.stderr
    assert "RC3=1" in proc.stdout, proc.stdout + proc.stderr
