"""The .env inspector must print NAMES only (Track Q3 security fix)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.host.host_doctor import env_names, env_names_report

SECRET = "sk-do-not-print-this-value"


def test_names_only(tmp_path):
    env = tmp_path / ".env"
    env.write_text(f"R2_BUCKET=somebucket\nR2_SECRET_ACCESS_KEY={SECRET}\nexport R2_ACCOUNT_ID=abc\n# comment\n")
    names = env_names(env)
    assert names == ["R2_ACCOUNT_ID", "R2_BUCKET", "R2_SECRET_ACCESS_KEY"]
    report = env_names_report(env)
    assert "R2_SECRET_ACCESS_KEY" in report
    assert SECRET not in report
    assert "somebucket" not in report
    assert "abc" not in report
