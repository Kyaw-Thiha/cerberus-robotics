"""CPU checks for the shell provisioning helpers (bash -n + safe dry-runs; no network)."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

BOX_A = Path(__file__).resolve().parents[1]
REPO = BOX_A.parents[1]


def test_bash_syntax_and_dry_run_package_code():
    script = BOX_A / "package_code.sh"
    assert subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True, check=False).returncode == 0
    proc = subprocess.run(
        ["bash", str(script), "--dry-run", "--repo", str(REPO), "--commit", "HEAD"],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=False,
    )
    # In a worktree without local data/third_party the assets root resolves to the main checkout via
    # git-common-dir; when even that is absent the script must fail loudly naming the missing asset.
    if proc.returncode == 0:
        assert "dry-run: commit" in proc.stdout
        assert "s18/code/" in proc.stdout
    else:
        assert "missing asset" in proc.stderr


def test_bootstrap_requires_commit_and_r2_env_names_only(tmp_path):
    script = BOX_A / "bootstrap_box.sh"
    assert subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True, check=False).returncode == 0
    env = {k: v for k, v in os.environ.items() if not k.startswith("R2_")}
    proc = subprocess.run(
        ["bash", str(script), "--commit", "0" * 40, "--repo-dir", str(tmp_path / "repo")],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 2
    assert "missing environment variable R2_ACCOUNT_ID" in proc.stderr
    # Dry-run with dummy values prints the plan only (never creates files).
    env2 = dict(env)
    env2.update({"R2_ACCOUNT_ID": "acct", "R2_ACCESS_KEY_ID": "key", "R2_SECRET_ACCESS_KEY": "secret", "R2_BUCKET": "bucket"})
    proc2 = subprocess.run(
        ["bash", str(script), "--commit", "a" * 40, "--box", "b", "--dry-run",
         "--repo-dir", str(tmp_path / "repo")],
        env=env2,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc2.returncode == 0, proc2.stderr
    assert "s18/code/" + "a" * 40 in proc2.stdout
    assert "step6_reachable_pose_set.npz" in proc2.stdout
    assert "secret" not in proc2.stdout + proc2.stderr
    assert not (tmp_path / "repo").exists()


def test_hyperstack_up_refuses_world_open_cidr_without_network():
    src = (REPO / "scripts/host/hyperstack_up.sh").read_text(encoding="utf-8")
    assert "0.0.0.0/0" in src and "refusing CIDR" in src
    assert "HYPERSTACK_SSH_KEY" in (REPO / "scripts/host/hyperstack_lib.sh").read_text(encoding="utf-8")


def test_box_b_train_launcher_resolves_projection_and_refuses_scratch(tmp_path):
    import json
    import subprocess as sp

    script = BOX_A / "run_box_b_train.sh"
    assert sp.run(["bash", "-n", str(script)], capture_output=True, text=True, check=False).returncode == 0
    warm = {
        "decision": {"route": "warm_start", "stop_and_report": False},
        "box_b": {"updates_that_fit": 1200, "train_max_minutes": 495},
    }
    proj = tmp_path / "proj.json"
    proj.write_text(json.dumps(warm), encoding="utf-8")
    proc = sp.run(["bash", str(script), "--projection", str(proj), "--dry-run"],
                  cwd=REPO, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    assert "--iterations 1200" in proc.stdout and "--max-minutes 495" in proc.stdout
    assert "--resume-checkpoint /workspace/cerberus-data/s12b/jeplo/ckpt_model_16199.pt" in proc.stdout
    assert "--task Isaac-Go2-Arx5-JeploLab3-ArmAware-v2" in proc.stdout

    scratch = {
        "decision": {"route": "scratch", "stop_and_report": True},
        "box_b": {"updates_that_fit": 2000, "train_max_minutes": 825},
    }
    proj.write_text(json.dumps(scratch), encoding="utf-8")
    refused = sp.run(["bash", str(script), "--projection", str(proj), "--dry-run"],
                     cwd=REPO, capture_output=True, text=True, check=False)
    assert refused.returncode == 4 and "REFUSED" in refused.stderr
    approved = sp.run(["bash", str(script), "--projection", str(proj), "--dry-run", "--approved-scratch"],
                      cwd=REPO, capture_output=True, text=True, check=False)
    assert approved.returncode == 0
    assert "--resume-checkpoint" not in approved.stdout


def test_container_env_exports_container_mdl_system_path_not_host_env_sh():
    wanted = "MDL_SYSTEM_PATH=/workspace/cerberus-data/scenes/grscenes/home/Materials"
    for script in (BOX_A / "run_box_a.sh", BOX_A / "run_box_b_train.sh"):
        text = script.read_text(encoding="utf-8")
        env_lines = [ln for ln in text.splitlines() if "export TERM=xterm" in ln]
        assert env_lines and all(wanted in ln for ln in env_lines), (script, env_lines)
    runbook = (REPO / "docs/jeplo_box_runbook.md").read_text(encoding="utf-8")
    env_lines = [ln for ln in runbook.splitlines() if "export TERM=xterm" in ln]
    assert env_lines and all(wanted in ln for ln in env_lines)
    assert "do NOT source the host env.sh" in runbook


def test_runbook_scipy_install_uses_no_deps_and_verifies_numpy_not_shadowed():
    runbook = (REPO / "docs/jeplo_box_runbook.md").read_text(encoding="utf-8")
    assert "pip install -q --no-deps --target /workspace/cerberus-data/pydeps scipy" in runbook
    assert 'assert \\"pydeps/numpy\\" not in numpy.__file__' in runbook


def test_package_code_refuses_env_but_allows_tracked_example():
    source = (BOX_A / "package_code.sh").read_text(encoding="utf-8")
    assert "! -name '.env.example'" in source
    assert "refusing: a .env file landed in the package" in source
