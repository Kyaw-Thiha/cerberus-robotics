#!/usr/bin/env python3
"""Mask secret-looking values before anything is logged.

Any key matching ``KEY|SECRET|TOKEN|PASS`` (case-insensitive) has its value replaced by a masked form that keeps only
a 4-character prefix and suffix. Used everywhere a request body, env dict or instance config is logged.
"""
from __future__ import annotations

import re
from typing import Any

SECRET_KEY = re.compile(r"KEY|SECRET|TOKEN|PASS", re.IGNORECASE)


def mask_value(value: Any) -> str:
    text = str(value)
    if len(text) <= 10:
        return "***"
    return f"{text[:4]}…{text[-4:]}"


def redact(data: Any) -> Any:
    """Recursively mask values whose key looks secret; leaves other values untouched."""
    if isinstance(data, dict):
        return {k: (mask_value(v) if isinstance(k, str) and SECRET_KEY.search(k) else redact(v))
                for k, v in data.items()}
    if isinstance(data, (list, tuple)):
        return [redact(v) for v in data]
    return data


def masked_json(data: Any) -> str:
    import json

    return json.dumps(redact(data), default=str)


_SECRET_JSON = re.compile(r'(?i)"([A-Z0-9_]*(?:KEY|SECRET|TOKEN|PASS)[A-Z0-9_]*)"\s*:\s*"([^"]*)"')
_SECRET_ASSIGN = re.compile(r"(?i)\b([A-Z0-9_]*(?:KEY|SECRET|TOKEN|PASS)[A-Z0-9_]*)\s*[=:]\s*[^\s,;\"']+")
_LONG_HEX = re.compile(r"\b[0-9a-fA-F]{32,}\b")
# Provider token shapes seen in this project's transcripts: Cloudflare R2 (cfat_), Runpod (rpa_), Hugging Face,
# OpenAI-style and GitHub tokens, plus plain UUID keys.
_PREFIXED_TOKEN = re.compile(r"\b(?:cfat|rpa|hf|sk|sk-proj|ghp|gho|ghs|xoxb|xoxp)_[A-Za-z0-9_\-]{12,}\b")
_UUID = re.compile(r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b")


def mask_text(text: str, extra_values: tuple[str, ...] | list[str] = ()) -> str:
    """Mask assignments to secret-looking names, long hex, provider tokens and known literal secrets.

    ``extra_values`` are exact strings (for example the values a command was given) replaced everywhere; values
    shorter than 6 characters are ignored so a short flag value cannot shred the log.
    """
    for value in sorted((v for v in extra_values if len(v) >= 6), key=len, reverse=True):
        text = text.replace(value, "***")
    text = _SECRET_JSON.sub(lambda m: f'"{m.group(1)}":"***"', text)
    text = _SECRET_ASSIGN.sub(lambda m: f"{m.group(1)}=***", text)
    text = _PREFIXED_TOKEN.sub(lambda m: mask_value(m.group(0)), text)
    text = _UUID.sub(lambda m: mask_value(m.group(0)), text)
    return _LONG_HEX.sub(lambda m: mask_value(m.group(0)), text)


def main() -> int:
    """stdin -> stdout filter: ``cmd | python3 scripts/redact.py``."""
    import os
    import sys
    from pathlib import Path

    data = sys.stdin.buffer.read().decode("utf-8", "replace")
    extra = [v for v in os.environ.get("REDACT_EXTRA_VALUES", "").split("\x1f") if v]
    values_file = os.environ.get("REDACT_VALUES_FILE")
    if values_file and Path(values_file).is_file():
        extra += [v for v in Path(values_file).read_text().split("\x00") if v]
    sys.stdout.write(mask_text(data, extra))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
