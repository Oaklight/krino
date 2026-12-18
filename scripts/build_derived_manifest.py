#!/usr/bin/env python3
"""Generate the complete derived manifest and the separate lock-scope manifest.

``data/derived.manifest.json`` covers every ``derived/*`` entry in
``data/hf.lock`` with its sha256 and byte size.  ``data/lock.scope.json`` is the
separate lock-scope manifest: it records the full set of locked files, the lock
file hash, and the remote files that are deliberately outside the lock.  Neither
manifest changes the lock or any data file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LOCK = REPO_ROOT / "data" / "hf.lock"
DEFAULT_INVENTORY = REPO_ROOT / "research" / "54-dataset-inventory.json"
DEFAULT_DERIVED_OUT = REPO_ROOT / "data" / "derived.manifest.json"
DEFAULT_SCOPE_OUT = REPO_ROOT / "data" / "lock.scope.json"
DERIVED_SCHEMA = "krino-derived-manifest/v1"
SCOPE_SCHEMA = "krino-lock-scope/v1"


def _canonical_sha(pairs: list[tuple[str, str, int]]) -> str:
    payload = "\n".join(f"{remote}\t{sha}\t{size}" for remote, sha, size in sorted(pairs))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_derived_manifest(lock: dict[str, Any], lock_sha256: str) -> dict[str, Any]:
    files = lock["files"]
    derived = []
    for remote in sorted(files):
        if not remote.startswith("derived/"):
            continue
        spec = files[remote]
        derived.append(
            {
                "remote": remote,
                "local": spec["local"],
                "sha256": spec["sha256"],
                "bytes": int(spec["bytes"]),
            }
        )
    return {
        "schema": DERIVED_SCHEMA,
        "repo": lock["repo"],
        "repo_type": lock["repo_type"],
        "revision": lock["revision"],
        "lock": "data/hf.lock",
        "lock_sha256": lock_sha256,
        "scope": "derived/*",
        "complete": True,
        "entries": len(derived),
        "files": derived,
    }


def build_lock_scope(lock: dict[str, Any], lock_sha256: str, extras: list[dict]) -> dict[str, Any]:
    files = lock["files"]
    entries = [
        {
            "remote": remote,
            "local": spec["local"],
            "sha256": spec["sha256"],
            "bytes": int(spec["bytes"]),
        }
        for remote, spec in sorted(files.items())
    ]
    pairs = [(e["remote"], e["sha256"], e["bytes"]) for e in entries]
    by_prefix: dict[str, int] = {}
    for e in entries:
        prefix = e["remote"].split("/", 1)[0] if "/" in e["remote"] else "(root)"
        by_prefix[prefix] = by_prefix.get(prefix, 0) + 1
    return {
        "schema": SCOPE_SCHEMA,
        "repo": lock["repo"],
        "repo_type": lock["repo_type"],
        "revision": lock["revision"],
        "lock": "data/hf.lock",
        "lock_sha256": lock_sha256,
        "entries": len(entries),
        "entries_sha256": _canonical_sha(pairs),
        "by_prefix": dict(sorted(by_prefix.items())),
        "files": entries,
        "remote_not_locked": extras,
        "remote_not_locked_count": len(extras),
        "policy": (
            "data/hf.lock is the only fetch scope; remote_not_locked entries are "
            "documented and preserved but never locked or deleted"
        ),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, default=DEFAULT_LOCK)
    parser.add_argument("--inventory", type=Path, default=DEFAULT_INVENTORY)
    parser.add_argument("--derived-out", type=Path, default=DEFAULT_DERIVED_OUT)
    parser.add_argument("--scope-out", type=Path, default=DEFAULT_SCOPE_OUT)
    args = parser.parse_args(argv)

    raw_lock = args.lock.read_bytes()
    lock = json.loads(raw_lock)
    lock_sha = hashlib.sha256(raw_lock).hexdigest()
    inventory = json.loads(args.inventory.read_text(encoding="utf-8"))
    extras = inventory.get("source_of_truth", {}).get(
        "hf_lock_remote_files_not_in_lock", []
    )
    derived = build_derived_manifest(lock, lock_sha)
    scope = build_lock_scope(lock, lock_sha, extras)
    args.derived_out.write_text(
        json.dumps(derived, indent=1, sort_keys=True) + "\n", encoding="utf-8"
    )
    args.scope_out.write_text(
        json.dumps(scope, indent=1, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "derived_entries": derived["entries"],
                "lock_entries": scope["entries"],
                "remote_not_locked": scope["remote_not_locked_count"],
                "entries_sha256": scope["entries_sha256"],
            },
            indent=1,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
