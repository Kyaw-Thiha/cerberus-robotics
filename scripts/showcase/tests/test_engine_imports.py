"""The engine must not import the Cerberus-side code (or the repo around it)."""
from pathlib import Path

ENGINE = Path(__file__).resolve().parents[1] / "engine"
FORBIDDEN = ("from ..cerberus", "from showcase.cerberus", "import cerberus", "from ..readers")


def test_engine_does_not_import_cerberus():
    offenders = []
    for path in sorted(ENGINE.rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        for needle in FORBIDDEN:
            if needle in text:
                offenders.append(f"{path.relative_to(ENGINE)}: {needle}")
    assert offenders == []
