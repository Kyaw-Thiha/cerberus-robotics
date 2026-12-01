"""Dash and forbidden-phrase checks for on-screen copy."""
from __future__ import annotations

from pathlib import Path

DASHES = ("\u2014", "\u2013")
#: phrases that must never appear in on-screen text (kept out of every card and caption)
FORBIDDEN = ("off in this run",)


def scan_dashes(path: Path | str) -> list[str]:
    """Every line of the copy file that contains an em dash or an en dash (the build fails if any)."""
    bad = []
    path = Path(path)
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if any(dash in line for dash in DASHES):
            bad.append(f"{path.name}:{number}: {line.strip()}")
    return bad


def scan_forbidden(path: Path | str) -> list[str]:
    """Every line that contains a phrase on the forbidden list (the build fails if any)."""
    bad = []
    path = Path(path)
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        low = line.lower()
        for phrase in FORBIDDEN:
            if phrase in low:
                bad.append(f"{path.name}:{number}: forbidden {phrase!r}: {line.strip()}")
    return bad


def scan_copy(path: Path | str) -> list[str]:
    """Dashes plus forbidden phrases: everything the on-screen text must never contain."""
    return scan_dashes(path) + scan_forbidden(path)
