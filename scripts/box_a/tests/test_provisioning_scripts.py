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
