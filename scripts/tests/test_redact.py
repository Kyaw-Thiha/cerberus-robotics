"""Redaction masks secret-looking values and nothing else."""

import json

import redact


def test_masks_key_secret_token_pass_case_insensitively():
    data = {"R2_ACCESS_KEY_ID": "abcd1234567890wxyz", "R2_SECRET_ACCESS_KEY": "supersecretvalue123",
            "VAST_API_KEY": "keykeykeykey12345", "HF_TOKEN": "hf_abcdefghijkl", "PASSWORD": "hunter2hunter2",
            "R2_ACCOUNT_ID": "account-is-not-secret", "image": "img:v1"}
    out = redact.redact(data)
    assert out["R2_ACCESS_KEY_ID"] == "abcd…wxyz"
    assert out["R2_SECRET_ACCESS_KEY"].startswith("supe") and out["R2_SECRET_ACCESS_KEY"].endswith("e123")
    assert out["VAST_API_KEY"] == "keyk…2345"
    assert out["HF_TOKEN"] == "hf_a…ijkl"
    assert out["PASSWORD"] == "hunt…ter2"
    assert out["R2_ACCOUNT_ID"] == "account-is-not-secret" and out["image"] == "img:v1"


def test_short_values_are_fully_masked():
    assert redact.redact({"token": "short"})["token"] == "***"


def test_nested_and_masked_json_contains_no_secret():
    payload = {"env": {"R2_SECRET_ACCESS_KEY": "topsecretvalue"}, "args": ["bash"], "n": 1}
    text = redact.masked_json(payload)
    assert "topsecretvalue" not in text
    parsed = json.loads(text)
    assert parsed["env"]["R2_SECRET_ACCESS_KEY"] == "tops…alue"
    assert parsed["args"] == ["bash"] and parsed["n"] == 1


def test_a_job_body_with_env_is_masked():
    body = ('{"id":"job1","env":{"R2_SECRET_ACCESS_KEY":"abcdef0123456789abcdef",'
            '"GITHUB_TOKEN":"rpa_1234567890abcdef"},"apiKey":"rpa_1234567890abcdef"}')
    masked = redact.mask_text(body)
    assert "abcdef0123456789abcdef" not in masked
    assert "rpa_1234567890abcdef" not in masked
    assert '"R2_SECRET_ACCESS_KEY":"***"' in masked


def test_provider_tokens_and_uuids_are_masked():
    text = ("r2 token cfat_abcdefghijklmnopqrst and runpod rpa_1234567890abcdef "
            "key 4f2a9c1e-8b7d-4c3a-9e1f-2d5b6c7a8e9f end")
    masked = redact.mask_text(text)
    assert "cfat_abcdefghijklmnopqrst" not in masked
    assert "rpa_1234567890abcdef" not in masked
    assert "4f2a9c1e-8b7d-4c3a-9e1f-2d5b6c7a8e9f" not in masked
    assert "end" in masked


def test_extra_values_are_replaced_exactly_and_short_ones_ignored():
    masked = redact.mask_text("token=Zx9QwErTyUiOp and a lone 7", extra_values=["Zx9QwErTyUiOp", "7"])
    assert "Zx9QwErTyUiOp" not in masked
    assert "lone 7" in masked
