#!/usr/bin/env python3
"""Verify that the keypair the account holds under a name is the one this run generated.

Compares SHA256 fingerprints (never prints key material): the account's ``public_key`` blob against the local
``.pub``. A mismatch means the account still holds a rotated-out key -- the session-5/9 failure where a VM is
created and then refuses SSH.

Usage: scripts/host/verify_keypair.py --name cerberus-s11-train-<ts> --pub ~/.ssh/cerberus_s11_train.pub
                                      [--env-file .env]

Exit 0 on MATCH, 4 on MISMATCH, 3 when the name is not in the account.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import sys
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def md5_fingerprint(raw: bytes) -> str:
    """The account reports MD5 colon-hex (``ssh-keygen -E md5``), so compare in the same form."""
    digest = hashlib.md5(raw).hexdigest()
    return ":".join(digest[i:i + 2] for i in range(0, len(digest), 2))


def local_blob(pub_path: Path) -> str:
    parts = pub_path.read_text(encoding="utf-8").split()
    if len(parts) < 2:
        raise SystemExit(f"{pub_path} is not a public key line")
    return parts[1]


def fetch_keypairs(base: str, key: str) -> list[dict]:
    req = urllib.request.Request(f"{base.rstrip('/')}/core/keypairs", headers={"api_key": key})
    with urllib.request.urlopen(req, timeout=30) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    rows = payload.get("keypairs") or []
    if isinstance(rows, str):  # the API answers this one as a stringified Python list
        import ast
        rows = ast.literal_eval(rows)
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--pub", required=True)
    parser.add_argument("--env-file", default=str(REPO_ROOT / ".env"))
    args = parser.parse_args(argv)

    values: dict[str, str] = {}
    for line in Path(args.env_file).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        values[k.strip()] = v.strip().strip("'\"")
    key = values.get("HYPERSTACK_API_KEY", "")
    if not key:
        print("verify_keypair: HYPERSTACK_API_KEY missing from the env file", file=sys.stderr)
        return 2
    base = values.get("HYPERSTACK_API_BASE") or "https://infrahub-api.nexgencloud.com/v1"

    rows = fetch_keypairs(base, key)
    row = next((r for r in rows if r.get("name") == args.name), None)
    if row is None:
        print(f"verify_keypair: {args.name} is not in the account")
        return 3
    mine = md5_fingerprint(base64.b64decode(local_blob(Path(os.path.expanduser(args.pub)))))
    theirs = str(row.get("fingerprint") or "")
    if not theirs:
        theirs = md5_fingerprint(base64.b64decode(str(row.get("public_key") or "").split()[1]))
    ok = mine.lower() == theirs.lower()
    print(f"verify_keypair: name={args.name} id={row.get('id')} fingerprint={mine} "
          f"{'MATCH' if ok else 'MISMATCH (account holds ' + theirs + ')'}")
    return 0 if ok else 4


if __name__ == "__main__":
    raise SystemExit(main())
