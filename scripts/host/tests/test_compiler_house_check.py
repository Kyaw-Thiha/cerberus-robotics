"""Argument handling of the compiled-house reference check (CPU only)."""

import pytest

from scripts.host import compiler_house_check as chc


def test_reference_argument_is_required(tmp_path):
    with pytest.raises(SystemExit) as exc:
        chc.main(["--package", str(tmp_path)])
    assert exc.value.code == 2
