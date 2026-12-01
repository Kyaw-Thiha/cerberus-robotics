"""Every script that starts Kit must print its own traceback before the app closes.

``SimulationApp.close()`` exits the process with code 0 and swallows the traceback in its ``finally`` handler. A
script that does ``try: return run(args) / finally: app.close()`` therefore dies as "rc=0, no traceback, log ends on
whatever it printed last" — which is exactly how session 16 lost three jobs and session 17 lost the PPO dump: the job
looked like a clean run that produced nothing. ``scripts/jeplo_nav.py``, ``house_tour.py`` and a few others already
carry the guard (``except Exception: traceback.print_exc(); flush; os._exit(3)``); this test keeps every entry point
honest, including the ones written later.

The check is textual on purpose: importing these modules needs Isaac Sim, and the pattern is what matters.
"""

import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def scripts_with_app_close() -> list[Path]:
    """Scripts that close the Kit app in a ``finally`` block: the shape that eats a traceback and exits 0."""
    out = []
    for path in (REPO / "scripts").rglob("*.py"):
        if path.name == Path(__file__).name:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        if re.search(r"finally:\s*\n\s*app\.close\(\)", text):
            out.append(path)
    return sorted(out)


def test_every_app_close_script_guards_its_traceback():
    missing = []
    for path in scripts_with_app_close():
        text = path.read_text(encoding="utf-8")
        if "os._exit(3)" not in text:
            missing.append(str(path.relative_to(REPO)))
    assert not missing, (
        "these scripts call app.close() without the traceback guard, so a failure after Kit starts exits 0 with no "
        f"traceback and no artifact: {missing}")


def test_the_guard_flushes_before_exiting():
    """A bare os._exit would drop the traceback it was called to preserve."""
    for path in scripts_with_app_close():
        text = path.read_text(encoding="utf-8")
        if "os._exit(3)" not in text:
            continue
        block = text[text.index("traceback.print_exc()"):text.index("os._exit(3)")]
        assert "sys.stdout.flush()" in block, f"{path} exits before flushing stdout"
        assert "sys.stderr.flush()" in block, f"{path} exits before flushing stderr"


def test_scripts_that_call_app_close_import_os_and_sys():
    for path in scripts_with_app_close():
        text = path.read_text(encoding="utf-8")
        assert re.search(r"^import os\b", text, re.MULTILINE), f"{path}: missing `import os`"
        assert re.search(r"^import sys\b", text, re.MULTILINE), f"{path}: missing `import sys`"
